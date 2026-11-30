"""分层记忆服务 (Layered Memory) — L1 工作记忆 / L2 会话摘要 / L3 跨会话长期记忆。

动机
----
原 SessionService 只有「最近 N 条硬截断」一层，存在三个问题：
1. 按条数而非 token 截断 —— 长消息撑爆上下文窗口，短消息浪费预算；
2. 超窗的旧对话被直接丢弃 —— 多轮场景丢失关键事实（订单号、诉求、结论）；
3. 会话之间完全隔离 —— 无法形成跨会话的用户画像。

本模块用三层记忆解决：
- **L1 工作记忆**：最近原文对话，进 LLM 前按 *token 预算 + 轮数* 双重裁剪。
- **L2 会话摘要**：超出 L1 预算的旧对话，滚动压缩成一段摘要（LLM，可降级为抽取式）。
- **L3 长期记忆**：按 user_id 持久化的画像 / 事实，跨会话注入。

工程化要点
----------
- 依赖注入（conn_factory / token_counter / summarize_fn），便于单测与替换。
- 摘要全链路可降级：LLM 不可用时退回抽取式压缩，永不因缺 Key / 离线而报错或丢数据。
- 所有 DB 操作走追加式 chat_messages 行表，避免重写整段 JSON 的写放大。
- record_turn 内部所有失败都被捕获并降级，绝不影响主对话返回。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from loguru import logger

from app.config import config
from app.core.token_counter import token_counter as _default_token_counter


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class MemoryContext:
    """assemble_context 的返回：组装好的、预算内的上下文。"""

    l1_messages: list[dict] = field(default_factory=list)  # [{role, content}] 最近原文
    l2_summary: str = ""                                   # 本会话历史摘要
    l3_profile: str = ""                                   # 跨会话用户画像
    token_estimate: int = 0                                # 组装后的总 token 估算

    def render_context_block(self) -> str:
        """把 L2/L3 渲染成注入 system 的文本块（L1 走 history 参数，不在这里）。"""
        parts: list[str] = []
        if self.l3_profile:
            parts.append(f"【用户长期记忆】\n{self.l3_profile}")
        if self.l2_summary:
            parts.append(f"【本会话早前摘要】\n{self.l2_summary}")
        return "\n\n".join(parts)


# 摘要器签名：(待压缩的消息列表, 已有的旧摘要) -> 新摘要文本
SummarizeFn = Callable[[list[dict], str], str]


class MemoryService:
    def __init__(
        self,
        conn_factory: Optional[Callable[[], Any]] = None,
        counter: Any = None,
        summarize_fn: Optional[SummarizeFn] = None,
    ):
        self._conn_factory = conn_factory
        self._counter = counter or _default_token_counter
        self._summarize_fn = summarize_fn  # None 时用内置（LLM + 抽取式降级）

    # ---- 基础设施 ----
    def _conn(self):
        if self._conn_factory is not None:
            return self._conn_factory()
        from app.db.connection import get_connection
        return get_connection()

    # ==================================================================
    # 写入侧：记录一回合 + 触发压缩 + 更新 L3
    # ==================================================================
    def record_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_answer: str,
        *,
        role: str = "customer",
        user_id: str | None = None,
        meta: dict | None = None,
    ) -> None:
        """记录一回合对话（user + assistant），并按需触发 L2 压缩与 L3 更新。

        任何子步骤失败都会被捕获降级，保证不影响主流程。
        """
        conn = self._conn()
        try:
            self._ensure_session(conn, session_id, role)
            if user_query:
                self._append_message(conn, session_id, "user", user_query, {})
            if assistant_answer:
                self._append_message(conn, session_id, "assistant", assistant_answer, meta or {})
            self._touch_session(conn, session_id)
        except Exception as e:
            logger.error(f"[Memory] record_turn append failed: {e}")
            return

        # L2 滚动压缩（失败不影响主流程）
        try:
            self._maybe_compress(conn, session_id)
        except Exception as e:
            logger.warning(f"[Memory] compress skipped: {e}")

        # L3 长期记忆更新
        if user_id and config.memory_l3_enabled:
            try:
                self._update_l3(conn, user_id, user_query, assistant_answer, meta or {})
            except Exception as e:
                logger.warning(f"[Memory] L3 update skipped: {e}")

        # 物理上限裁剪（归档式删除最旧、且已摘要的消息）
        try:
            self._enforce_cap(conn, session_id)
        except Exception as e:
            logger.warning(f"[Memory] cap enforcement skipped: {e}")

    def _ensure_session(self, conn, session_id: str, role: str) -> None:
        row = conn.execute(
            "SELECT session_id FROM chat_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            now = _now()
            conn.execute(
                """INSERT INTO chat_sessions (session_id, created_at, last_active, message_count, context_json)
                   VALUES (?,?,?,0,?)""",
                (session_id, now, now, json.dumps({"role": role}, ensure_ascii=False)),
            )
            conn.commit()

    def _append_message(self, conn, session_id: str, role: str, content: str, meta: dict) -> None:
        tk = self._counter.count(content)
        conn.execute(
            """INSERT INTO chat_messages
               (session_id, role, content, meta_json, token_count, summarized, created_at)
               VALUES (?,?,?,?,?,0,?)""",
            (session_id, role, content, json.dumps(meta, ensure_ascii=False), tk, _now()),
        )
        conn.commit()

    def _touch_session(self, conn, session_id: str) -> None:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM chat_messages WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        conn.execute(
            "UPDATE chat_sessions SET last_active = ?, message_count = ? WHERE session_id = ?",
            (_now(), cnt, session_id),
        )
        conn.commit()

    # ==================================================================
    # L2：滚动摘要压缩
    # ==================================================================
    def _maybe_compress(self, conn, session_id: str) -> None:
        """当未摘要的原文 token 超过触发阈值时，把较旧的部分压缩进 L2 摘要。"""
        rows = conn.execute(
            """SELECT msg_id, role, content, token_count FROM chat_messages
               WHERE session_id = ? AND summarized = 0 ORDER BY msg_id ASC""",
            (session_id,),
        ).fetchall()
        if not rows:
            return

        total = sum(r["token_count"] for r in rows)
        if total <= config.memory_summary_trigger_tokens:
            return

        keep = config.memory_recent_raw_keep
        if len(rows) <= keep:
            return

        # 待压缩 = 除最近 keep 条之外的旧消息
        to_compress = rows[:-keep] if keep > 0 else rows
        if not to_compress:
            return

        old_summary = self._get_summary(conn, session_id)
        msgs = [{"role": r["role"], "content": r["content"]} for r in to_compress]
        new_summary = self._summarize(msgs, old_summary)

        max_msg_id = to_compress[-1]["msg_id"]
        tk = self._counter.count(new_summary)
        now = _now()
        conn.execute(
            """INSERT INTO chat_summaries (session_id, summary, covered_until_msg, token_count, updated_at)
               VALUES (?,?,?,?,?)
               ON CONFLICT(session_id) DO UPDATE SET
                 summary=excluded.summary, covered_until_msg=excluded.covered_until_msg,
                 token_count=excluded.token_count, updated_at=excluded.updated_at""",
            (session_id, new_summary, max_msg_id, tk, now),
        )
        ids = [r["msg_id"] for r in to_compress]
        conn.executemany(
            "UPDATE chat_messages SET summarized = 1 WHERE msg_id = ?",
            [(i,) for i in ids],
        )
        conn.commit()
        logger.info(
            f"[Memory] session={session_id} compressed {len(ids)} msgs into L2 "
            f"(summary≈{tk} tok)"
        )

    def _get_summary(self, conn, session_id: str) -> str:
        row = conn.execute(
            "SELECT summary FROM chat_summaries WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row["summary"] if row else ""

    def _summarize(self, messages: list[dict], old_summary: str) -> str:
        """生成新摘要：优先注入的 summarize_fn / LLM，失败降级为抽取式。"""
        if self._summarize_fn is not None:
            try:
                return self._summarize_fn(messages, old_summary).strip()
            except Exception as e:
                logger.warning(f"[Memory] injected summarizer failed: {e}")

        if config.memory_summary_enabled:
            try:
                return self._llm_summarize(messages, old_summary).strip()
            except Exception as e:
                logger.warning(f"[Memory] LLM summarize failed, use extractive: {e}")

        return self._extractive_summarize(messages, old_summary)

    def _llm_summarize(self, messages: list[dict], old_summary: str) -> str:
        from app.core.llm_factory import make_llm
        from langchain_core.messages import HumanMessage, SystemMessage

        model = config.memory_summary_model or None
        llm = make_llm(temperature=0.0, streaming=False, model=model, timeout=30)

        dialogue = "\n".join(
            f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}" for m in messages
        )
        sys = (
            "你是对话记忆压缩器。请把下面的对话压缩成简洁的中文要点摘要，"
            "务必保留：用户身份/订单号/诉求、已确认的事实、给出的结论或承诺、未决事项。"
            f"摘要控制在 {config.memory_summary_max_tokens} token 以内，不要寒暄。"
        )
        user = ""
        if old_summary:
            user += f"【已有摘要，请在其基础上合并更新】\n{old_summary}\n\n"
        user += f"【新增对话】\n{dialogue}\n\n请输出合并后的最新摘要："
        resp = llm.invoke([SystemMessage(content=sys), HumanMessage(content=user)])
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text

    def _extractive_summarize(self, messages: list[dict], old_summary: str) -> str:
        """无 LLM 时的兜底：抽取式压缩——逐条截断拼接，保证压缩且不丢主干。"""
        lines: list[str] = []
        if old_summary:
            lines.append(old_summary.strip())
        for m in messages:
            who = "用户" if m["role"] == "user" else "助手"
            snippet = m["content"].strip().replace("\n", " ")
            if len(snippet) > 60:
                snippet = snippet[:60] + "…"
            lines.append(f"- {who}：{snippet}")
        merged = "\n".join(lines)
        # 控制总长度
        budget_chars = config.memory_summary_max_tokens * 3
        if len(merged) > budget_chars:
            merged = merged[-budget_chars:]
        return merged

    # ==================================================================
    # L3：跨会话长期记忆（用户画像）
    # ==================================================================
    def _update_l3(self, conn, user_id: str, user_query: str, answer: str, meta: dict) -> None:
        row = conn.execute(
            "SELECT profile_json, summary FROM user_memory WHERE user_id = ?", (user_id,)
        ).fetchone()
        profile = json.loads(row["profile_json"]) if row else {}

        # 轻量结构化画像：累计意图频次、记录最近诉求时间
        intent = meta.get("intent")
        if intent:
            intents = profile.setdefault("intent_counts", {})
            intents[intent] = intents.get(intent, 0) + 1
        profile["last_query"] = (user_query or "")[:120]
        profile["last_active"] = _now()
        profile["interactions"] = profile.get("interactions", 0) + 1

        summary = row["summary"] if row else ""
        tk = self._counter.count(summary)
        now = _now()
        conn.execute(
            """INSERT INTO user_memory (user_id, profile_json, summary, token_count, updated_at)
               VALUES (?,?,?,?,?)
               ON CONFLICT(user_id) DO UPDATE SET
                 profile_json=excluded.profile_json, summary=excluded.summary,
                 token_count=excluded.token_count, updated_at=excluded.updated_at""",
            (user_id, json.dumps(profile, ensure_ascii=False), summary, tk, now),
        )
        conn.commit()

    def _render_l3(self, conn, user_id: str) -> str:
        row = conn.execute(
            "SELECT profile_json, summary FROM user_memory WHERE user_id = ?", (user_id,)
        ).fetchone()
        if not row:
            return ""
        parts: list[str] = []
        try:
            profile = json.loads(row["profile_json"] or "{}")
        except Exception:
            profile = {}
        intents = profile.get("intent_counts") or {}
        if intents:
            top = sorted(intents.items(), key=lambda x: x[1], reverse=True)[:3]
            parts.append("历史关注：" + "、".join(f"{k}×{v}" for k, v in top))
        if profile.get("interactions"):
            parts.append(f"累计互动 {profile['interactions']} 次")
        if row["summary"]:
            parts.append(row["summary"])
        text = "；".join(parts)
        # 预算裁剪
        budget_chars = config.memory_l3_token_budget * 3
        if len(text) > budget_chars:
            text = text[:budget_chars] + "…"
        return text

    # ==================================================================
    # 读取侧：按预算组装上下文
    # ==================================================================
    def assemble_context(
        self,
        session_id: str,
        query: str = "",
        *,
        user_id: str | None = None,
        role: str = "customer",
    ) -> MemoryContext:
        """组装预算内的分层上下文：L1 最近原文 + L2 会话摘要 + L3 用户画像。"""
        conn = self._conn()

        # L2 摘要
        l2 = self._get_summary(conn, session_id)

        # L1 最近原文：取未摘要消息，按 token 预算 + 轮数从新到旧回收
        rows = conn.execute(
            """SELECT role, content, token_count FROM chat_messages
               WHERE session_id = ? AND summarized = 0 ORDER BY msg_id DESC""",
            (session_id,),
        ).fetchall()

        budget = config.memory_l1_token_budget
        max_turns = config.memory_l1_max_turns
        l1_rev: list[dict] = []
        used = 0
        for r in rows:
            if len(l1_rev) >= max_turns:
                break
            tk = r["token_count"] or self._counter.count(r["content"])
            if used + tk > budget and l1_rev:
                break  # 预算用尽（至少保留 1 条）
            l1_rev.append({"role": r["role"], "content": r["content"]})
            used += tk
        l1 = list(reversed(l1_rev))

        # L3 画像
        l3 = ""
        if user_id and config.memory_l3_enabled:
            l3 = self._render_l3(conn, user_id)

        ctx = MemoryContext(l1_messages=l1, l2_summary=l2, l3_profile=l3)
        ctx.token_estimate = (
            self._counter.count_messages(l1)
            + self._counter.count(l2)
            + self._counter.count(l3)
        )
        return ctx

    # 兼容旧接口：仅返回最近 history（供尚未迁移的调用方使用）
    def get_recent_history(self, session_id: str, limit: int = 6) -> list[dict]:
        conn = self._conn()
        rows = conn.execute(
            """SELECT role, content FROM chat_messages
               WHERE session_id = ? ORDER BY msg_id DESC LIMIT ?""",
            (session_id, limit),
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def _enforce_cap(self, conn, session_id: str) -> None:
        cap = config.memory_max_stored_messages
        cnt = conn.execute(
            "SELECT COUNT(*) FROM chat_messages WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        if cnt <= cap:
            return
        # 只删除最旧、且已纳入摘要的消息，保证 L1/L2 信息不丢
        overflow = cnt - cap
        conn.execute(
            """DELETE FROM chat_messages WHERE msg_id IN (
                   SELECT msg_id FROM chat_messages
                   WHERE session_id = ? AND summarized = 1
                   ORDER BY msg_id ASC LIMIT ?
               )""",
            (session_id, overflow),
        )
        conn.commit()


# 进程内单例（生产用）
memory_service = MemoryService()
