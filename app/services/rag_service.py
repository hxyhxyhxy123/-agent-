"""RAG 服务 — 商品描述、客服手册、营销文案、聊天记录共用一套介面

策略：
- 启用 Milvus 时走真正的向量检索
- 未启用时降级为 SQLite knowledge_chunks 表的 LIKE 模糊搜索（离线可用）
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime
from typing import Any

from loguru import logger

from app.config import config
from app.core.milvus_client import milvus_manager
from app.db.connection import get_connection

# 预设集合 (collection) 分区
COLLECTIONS = {
    "product_descriptions": "商品描述（从 order.csv 抽取）",
    "customer_service_manual": "客服指导手册",
    "marketing_copy": "营销推荐文案",
    "chat_history": "历史聊天记录",
}


def _ensure_fallback_table():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            chunk_id    TEXT PRIMARY KEY,
            collection  TEXT NOT NULL,
            content     TEXT NOT NULL,
            metadata    TEXT,
            created_at  TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_coll ON knowledge_chunks(collection);")
    conn.commit()


_ensure_fallback_table()


def _chunk_id(collection: str, text: str) -> str:
    return collection + "_" + hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


_QUERY_VARIANTS = {
    "发货": ["發貨"],
    "联系": ["聯繫"],
    "小时": ["小時"],
    "无": ["無"],
    "补发": ["補發"],
    "退货": ["退貨"],
    "换货": ["換貨"],
    "投诉": ["投訴"],
    "升级": ["升級"],
    "承诺": ["承諾"],
    "优惠": ["優惠"],
    "发票": ["發票"],
}


def _expand_keywords(keywords: list[str]) -> list[str]:
    """Add a small set of simplified/traditional variants for SQLite fallback."""
    expanded: list[str] = []
    for kw in keywords:
        if kw not in expanded:
            expanded.append(kw)
        for src, variants in _QUERY_VARIANTS.items():
            if src in kw:
                for variant in variants:
                    new_kw = kw.replace(src, variant)
                    if new_kw not in expanded:
                        expanded.append(new_kw)
    return expanded


class RAGService:
    """统一的索引/检索接口。"""

    def __init__(self):
        self._embeddings = None
        self._initialized = False

    def _ensure_milvus_collections(self):
        if not milvus_manager.is_ready:
            return
        client = milvus_manager.get_client()
        for name in COLLECTIONS:
            if not client.has_collection(name):
                client.create_collection(
                    collection_name=name,
                    dimension=config.embedding_dim,
                    metric_type="COSINE",
                )
                logger.info(f"[RAG] created Milvus collection: {name}")

    def _get_embeddings(self):
        if self._embeddings is not None:
            return self._embeddings
        try:
            from langchain_openai import OpenAIEmbeddings
            self._embeddings = OpenAIEmbeddings(
                model=config.dashscope_embedding_model,
                base_url=config.dashscope_api_base,
                api_key=config.dashscope_api_key,
                dimensions=config.embedding_dim,
            )
            return self._embeddings
        except Exception as e:
            logger.warning(f"[RAG] embedding init failed: {e}")
            return None

    def index_texts(
        self,
        collection: str,
        texts: list[str],
        metadatas: list[dict] | None = None,
    ) -> int:
        if not texts:
            return 0
        metadatas = metadatas or [{} for _ in texts]

        # 写入 SQLite fallback 表（永远写，作为离线兜底）
        self._index_to_sqlite(collection, texts, metadatas)

        # 若 Milvus 可用，再写一份向量
        if milvus_manager.is_ready:
            try:
                self._ensure_milvus_collections()
                emb = self._get_embeddings()
                if emb is None:
                    return len(texts)
                vectors = emb.embed_documents(texts)
                client = milvus_manager.get_client()
                rows = [
                    {
                        "id": _chunk_id(collection, t),
                        "vector": v,
                        "text": t,
                        "metadata": str(m),
                    }
                    for t, v, m in zip(texts, vectors, metadatas)
                ]
                client.upsert(collection_name=collection, data=rows)
                logger.info(f"[RAG] indexed {len(texts)} to Milvus/{collection}")
            except Exception as e:
                logger.warning(f"[RAG] Milvus index failed (fallback OK): {e}")

        return len(texts)

    def _index_to_sqlite(self, collection: str, texts: list[str], metadatas: list[dict]) -> None:
        import json
        conn = get_connection()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for text, meta in zip(texts, metadatas):
            conn.execute(
                """INSERT INTO knowledge_chunks (chunk_id, collection, content, metadata, created_at)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(chunk_id) DO UPDATE SET
                     content=excluded.content, metadata=excluded.metadata""",
                (_chunk_id(collection, text), collection, text,
                 json.dumps(meta, ensure_ascii=False), now),
            )
        conn.commit()

    def search(
        self,
        collection: str,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        top_k = top_k or config.rag_top_k

        if milvus_manager.is_ready:
            try:
                emb = self._get_embeddings()
                if emb is not None:
                    qvec = emb.embed_query(query)
                    client = milvus_manager.get_client()
                    res = client.search(
                        collection_name=collection,
                        data=[qvec],
                        limit=top_k,
                        output_fields=["text", "metadata"],
                    )
                    hits = res[0] if res else []
                    return [
                        {"content": h.get("entity", {}).get("text", ""),
                         "score": h.get("distance", 0),
                         "metadata": h.get("entity", {}).get("metadata", "")}
                        for h in hits
                    ]
            except Exception as e:
                logger.warning(f"[RAG] Milvus search failed, fallback to LIKE: {e}")

        # SQLite LIKE fallback：对 query 切词作 OR LIKE
        return self._sqlite_search(collection, query, top_k)

    def _sqlite_search(self, collection: str, query: str, top_k: int) -> list[dict]:
        # 1) 先按空格 / 标点分词
        raw = query.replace("，", " ").replace("。", " ").replace("？", " ").replace("?", " ")
        keywords = [w for w in raw.split() if len(w.strip()) >= 2]
        # 2) 中文短查询时按 bigram 切（"退货" → ["退货"]；"我要退货" → ["我要","要退","退货"]）
        #    避免空格分词漏掉「我想退货怎么办」这类自然提问
        cjk = [c for c in query if "\u4e00" <= c <= "\u9fff"]
        if len(cjk) >= 2:
            for i in range(len(cjk) - 1):
                bg = cjk[i] + cjk[i + 1]
                if bg not in keywords:
                    keywords.append(bg)
        if not keywords:
            keywords = [query]
        keywords = _expand_keywords(keywords)
        conn = get_connection()
        # 简单分数：命中 keyword 数量
        sql = "SELECT content, metadata FROM knowledge_chunks WHERE collection = ? AND ("
        sql += " OR ".join(["content LIKE ?"] * len(keywords))
        sql += ") LIMIT ?"
        params: list = [collection]
        params.extend([f"%{k}%" for k in keywords])
        params.append(top_k * 3)
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            # SQLite LIKE can be brittle for some CJK inputs depending on the
            # underlying build/collation. Collections are small in fallback
            # mode, so do a Python-side scan as a robust second pass.
            rows = conn.execute(
                "SELECT content, metadata FROM knowledge_chunks WHERE collection = ?",
                (collection,),
            ).fetchall()

        # 计算粗略分数
        scored = []
        for r in rows:
            text = r["content"]
            score = sum(1 for k in keywords if k in text)
            if score > 0:
                scored.append({"content": text, "score": score, "metadata": r["metadata"]})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def list_collections_info(self) -> list[dict]:
        conn = get_connection()
        rows = conn.execute(
            "SELECT collection, COUNT(*) as cnt FROM knowledge_chunks GROUP BY collection"
        ).fetchall()
        sqlite_counts = {r["collection"]: r["cnt"] for r in rows}
        return [
            {
                "name": name,
                "description": desc,
                "doc_count": sqlite_counts.get(name, 0),
                "milvus_ready": milvus_manager.is_ready,
            }
            for name, desc in COLLECTIONS.items()
        ]


rag_service = RAGService()
