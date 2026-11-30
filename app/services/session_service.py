"""会话状态服务 — 持久化到 SQLite。

注意：自 v2.1 起，会话历史改为存入追加式行表 `chat_messages`（取代原先
重写整段 `chat_sessions.context_json` 的 O(n) 写放大方案）。本类保留原有
公开 API（get_or_create / append_message / get_history / clear / get_role）
以向后兼容，内部全部委托到行表。
"""

from __future__ import annotations

import json
from datetime import datetime

from app.core.token_counter import token_counter
from app.db.connection import get_connection


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class SessionService:
    def get_or_create(self, session_id: str, role: str = "customer") -> dict:
        conn = get_connection()
        row = conn.execute(
            "SELECT * FROM chat_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row:
            return {
                "session_id": session_id,
                "created_at": row["created_at"],
                "last_active": row["last_active"],
                "message_count": row["message_count"],
                "context": {"role": self._role_of(conn, session_id, role),
                            "history": self.get_history(session_id, limit=30)},
            }
        now = _now()
        conn.execute(
            """INSERT INTO chat_sessions (session_id, created_at, last_active, message_count, context_json)
               VALUES (?,?,?,0,?)""",
            (session_id, now, now, json.dumps({"role": role}, ensure_ascii=False)),
        )
        conn.commit()
        return {
            "session_id": session_id, "created_at": now, "last_active": now,
            "message_count": 0, "context": {"role": role, "history": []},
        }

    def append_message(self, session_id: str, role: str, content: str,
                       meta: dict | None = None) -> None:
        conn = get_connection()
        self.get_or_create(session_id)
        conn.execute(
            """INSERT INTO chat_messages
               (session_id, role, content, meta_json, token_count, summarized, created_at)
               VALUES (?,?,?,?,?,0,?)""",
            (session_id, role, content, json.dumps(meta or {}, ensure_ascii=False),
             token_counter.count(content), _now()),
        )
        cnt = conn.execute(
            "SELECT COUNT(*) FROM chat_messages WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        conn.execute(
            "UPDATE chat_sessions SET message_count = ?, last_active = ? WHERE session_id = ?",
            (cnt, _now(), session_id),
        )
        conn.commit()

    def get_history(self, session_id: str, limit: int = 10) -> list[dict]:
        conn = get_connection()
        rows = conn.execute(
            """SELECT role, content, meta_json, created_at FROM chat_messages
               WHERE session_id = ? ORDER BY msg_id DESC LIMIT ?""",
            (session_id, limit),
        ).fetchall()
        return [
            {"role": r["role"], "content": r["content"],
             "meta": json.loads(r["meta_json"] or "{}"), "ts": r["created_at"]}
            for r in reversed(rows)
        ]

    def clear(self, session_id: str) -> bool:
        conn = get_connection()
        conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM chat_summaries WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
        conn.commit()
        return True

    def get_role(self, session_id: str) -> str:
        conn = get_connection()
        return self._role_of(conn, session_id, "customer")

    @staticmethod
    def _role_of(conn, session_id: str, default: str) -> str:
        row = conn.execute(
            "SELECT context_json FROM chat_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row or not row["context_json"]:
            return default
        try:
            return json.loads(row["context_json"]).get("role", default)
        except Exception:
            return default


session_service = SessionService()
