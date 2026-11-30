"""知识库 API — 文档上传、索引、检索"""

from __future__ import annotations

from uuid import uuid4
from pathlib import Path

import aiofiles
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.services.rag_service import COLLECTIONS, rag_service

router = APIRouter()
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@router.get("/knowledge/collections")
async def list_collections():
    return {"items": rag_service.list_collections_info()}


@router.post("/knowledge/upload")
async def upload(file: UploadFile = File(...), collection: str = Form("customer_service_manual")):
    if collection not in COLLECTIONS:
        raise HTTPException(400, f"unknown collection: {collection}")

    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in {".md", ".txt"}:
        raise HTTPException(422, "请上传 Markdown 或文本文件")
    limit = 2 * 1024 * 1024
    payload = await file.read(limit + 1)
    if len(payload) > limit:
        raise HTTPException(413, "单个文档上限为 2 MiB")
    target = UPLOAD_DIR / (uuid4().hex + ".txt")
    async with aiofiles.open(target, "wb") as f:
        await f.write(payload)

    text = payload.decode("utf-8", errors="replace")
    chunks = _chunk(text, max_size=600, overlap=80)
    if not chunks:
        return {"ok": False, "message": "文档为空"}

    rag_service.index_texts(
        collection=collection,
        texts=chunks,
        metadatas=[{"source": filename} for _ in chunks],
    )
    return {"ok": True, "filename": filename, "collection": collection, "chunks": len(chunks)}


@router.post("/knowledge/search")
async def search(collection: str, query: str, top_k: int = 4):
    if collection not in COLLECTIONS:
        raise HTTPException(400, f"unknown collection: {collection}")
    hits = rag_service.search(collection, query, top_k=top_k)
    # 即便 0 结果也告诉前端目标集合到底有多少文档，方便区分
    # 「集合本身是空的」 vs 「集合有内容但关键词没命中」
    info = next(
        (c for c in rag_service.list_collections_info() if c["name"] == collection),
        None,
    )
    return {
        "items": hits,
        "collection": collection,
        "collection_size": (info or {}).get("doc_count", 0),
        "query": query,
    }


def _chunk(text: str, max_size: int = 600, overlap: int = 80) -> list[str]:
    """简单切分：按段落 + 字元数。"""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) + 2 <= max_size:
            buf = (buf + "\n\n" + p) if buf else p
        else:
            if buf:
                chunks.append(buf)
            if len(p) > max_size:
                # 对超长段落硬切
                for i in range(0, len(p), max_size - overlap):
                    chunks.append(p[i:i + max_size])
                buf = ""
            else:
                buf = p
    if buf:
        chunks.append(buf)
    return chunks
