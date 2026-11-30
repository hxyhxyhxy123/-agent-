"""客服工作台服务 — 会话/消息持久化 + AI 辅助回复

数据流：
- 顾客通过 /api/csr/customer/{user_id}/message 创建/接续会话并留言
- 客服在 B 端拉取列表 /api/csr/conversations，进入会话后查看消息流
- 客服可手动回复（manual=true）或调用 AI 草稿（draft）
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from loguru import logger

from app.db.connection import get_connection


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _row(r) -> dict:
    return {k: r[k] for k in r.keys()} if r else {}


class CsrService:
    # ---------- 会话 ----------
    def create_conversation(
        self,
        customer_id: str,
        customer_name: str | None = None,
        topic: str | None = None,
        priority: str = "normal",
    ) -> dict:
        conv_id = f"csr_{uuid.uuid4().hex[:10]}"
        now = _now()
        conn = get_connection()
        conn.execute(
            """INSERT INTO csr_conversations
               (conv_id, customer_id, customer_name, topic, status, priority, created_at, last_active)
               VALUES (?,?,?,?,?,?,?,?)""",
            (conv_id, customer_id, customer_name, topic, "open", priority, now, now),
        )
        conn.commit()
        return self.get_conversation(conv_id)

    def get_conversation(self, conv_id: str) -> dict | None:
        row = get_connection().execute(
            "SELECT * FROM csr_conversations WHERE conv_id = ?", (conv_id,)
        ).fetchone()
        return _row(row) if row else None

    def list_conversations(
        self, status: str | None = None, limit: int = 50
    ) -> list[dict]:
        sql = "SELECT * FROM csr_conversations"
        params: list = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY last_active DESC LIMIT ?"
        params.append(limit)
        rows = get_connection().execute(sql, params).fetchall()
        out: list[dict] = []
        for r in rows:
            d = _row(r)
            # 附加最后一条消息预览
            last = get_connection().execute(
                "SELECT sender, content FROM csr_messages WHERE conv_id = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (d["conv_id"],),
            ).fetchone()
            if last:
                d["last_sender"] = last["sender"]
                d["last_content"] = (last["content"] or "")[:80]
            d["unread_from_customer"] = self._unread_from_customer(d["conv_id"])
            out.append(d)
        return out

    def _unread_from_customer(self, conv_id: str) -> int:
        # 简化：客户最后一条消息之后没有客服回复就视为未读
        row = get_connection().execute(
            "SELECT sender FROM csr_messages WHERE conv_id = ? ORDER BY created_at DESC LIMIT 1",
            (conv_id,),
        ).fetchone()
        return 1 if row and row["sender"] == "customer" else 0

    def update_status(self, conv_id: str, status: str) -> bool:
        conn = get_connection()
        conn.execute(
            "UPDATE csr_conversations SET status = ?, last_active = ? WHERE conv_id = ?",
            (status, _now(), conv_id),
        )
        conn.commit()
        return True

    # ---------- 消息 ----------
    def list_messages(self, conv_id: str, limit: int = 100) -> list[dict]:
        rows = get_connection().execute(
            "SELECT * FROM csr_messages WHERE conv_id = ? ORDER BY created_at ASC LIMIT ?",
            (conv_id, limit),
        ).fetchall()
        return [_row(r) for r in rows]

    def append_message(
        self,
        conv_id: str,
        sender: str,
        content: str,
        ai_assisted: bool = False,
    ) -> dict:
        if sender not in ("customer", "csr", "ai"):
            sender = "csr"
        conn = get_connection()
        conn.execute(
            """INSERT INTO csr_messages (conv_id, sender, content, ai_assisted, created_at)
               VALUES (?,?,?,?,?)""",
            (conv_id, sender, content, 1 if ai_assisted else 0, _now()),
        )
        conn.execute(
            "UPDATE csr_conversations SET last_active = ?, status = CASE WHEN status='closed' THEN 'open' ELSE status END "
            "WHERE conv_id = ?",
            (_now(), conv_id),
        )
        conn.commit()
        return {"conv_id": conv_id, "sender": sender, "content": content,
                "ai_assisted": ai_assisted, "created_at": _now()}

    # ---------- 顾客侧入口 ----------
    def customer_send(self, customer_id: str, content: str,
                      customer_name: str | None = None,
                      topic: str | None = None) -> dict:
        # 找正在 open 的会话，没有就新建
        row = get_connection().execute(
            "SELECT conv_id FROM csr_conversations WHERE customer_id = ? AND status = 'open' "
            "ORDER BY last_active DESC LIMIT 1",
            (customer_id,),
        ).fetchone()
        if row:
            conv_id = row["conv_id"]
        else:
            conv = self.create_conversation(customer_id, customer_name, topic)
            conv_id = conv["conv_id"]
        msg = self.append_message(conv_id, "customer", content)
        return {"conv_id": conv_id, "message": msg}

    # ---------- AI 草稿 ----------
    async def ai_draft(self, conv_id: str, instruction: str | None = None) -> str:
        """让 AI 基于会话上下文给出建议回复。"""
        from app.core.llm_factory import make_llm
        from langchain_core.messages import HumanMessage, SystemMessage

        conv = self.get_conversation(conv_id)
        if not conv:
            return "（会话不存在）"
        msgs = self.list_messages(conv_id, limit=20)

        history_lines = []
        for m in msgs:
            tag = {"customer": "顾客", "csr": "客服", "ai": "AI"}.get(m["sender"], m["sender"])
            history_lines.append(f"{tag}: {m['content']}")

        sys_prompt = (
            "你是 SuperBiz 客服助理，基于历史对话为人工客服起草一段建议回复。"
            "要求：1) 简体中文 2) 礼貌、共情、给出明确下一步 3) 长度 2-4 句 4) 不要署名。"
        )
        user_prompt = (
            f"顾客 ID：{conv['customer_id']}\n"
            f"主题：{conv.get('topic') or '未填写'}\n\n"
            f"对话历史：\n" + "\n".join(history_lines) +
            (f"\n\n额外指引：{instruction}" if instruction else "")
            + "\n\n请给出建议回复正文："
        )

        llm = make_llm(temperature=0.4, streaming=False)
        try:
            resp = await llm.ainvoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=user_prompt),
            ])
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip()
        except Exception as e:
            logger.warning(f"[csr.ai_draft] {e}")
            return "（AI 草稿生成失败，请手动回复）"

    # ---------- 演示数据 ----------
    def seed_demo_if_empty(self) -> None:
        conn = get_connection()
        cnt = conn.execute("SELECT COUNT(*) FROM csr_conversations").fetchone()[0]
        if cnt > 0:
            return
        demos = [
            ("103018", "赵女士", "退货咨询", "high",
             [("customer", "我昨天买的口红色号不对，能退吗？"),
              ("customer", "订单号是 3000123，麻烦帮我看下")]),
            ("191752", "李先生", "物流催促", "normal",
             [("customer", "下单 3 天了还没发货，怎么回事？")]),
            ("154121", "钱先生", "发票问题", "low",
             [("customer", "请问发票什么时候能开出来？")]),
        ]
        for cid, name, topic, prio, msgs in demos:
            conv = self.create_conversation(cid, name, topic, prio)
            for sender, content in msgs:
                self.append_message(conv["conv_id"], sender, content)
        logger.info("[csr] 演示客服会话已生成")


csr_service = CsrService()
