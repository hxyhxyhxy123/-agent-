"""分层记忆服务单测 — 不依赖 LLM / Milvus / 网络。

注入内存 sqlite 连接与假摘要器，覆盖：
  L1 追加/读取、L2 滚动压缩、assemble_context 预算分层、
  L1 token 硬约束、L3 跨会话画像、无 LLM 抽取式降级。

运行：
  python scripts/test_memory_service.py
"""
from __future__ import annotations

import json
import sqlite3
import sys

from app.config import config
from app.core.token_counter import token_counter
from app.db.schema import SCHEMA_STATEMENTS
from app.services.memory_service import MemoryService

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, cond: bool) -> None:
    (PASS if cond else FAIL).append(name)
    print(("  PASS " if cond else "  FAIL ") + name)


_conn = sqlite3.connect(":memory:", check_same_thread=False)
_conn.row_factory = sqlite3.Row
for ddl in SCHEMA_STATEMENTS:
    try:
        _conn.execute(ddl)
    except sqlite3.OperationalError:
        pass  # 仅需要 chat_*/user_memory 等表，其余忽略
_conn.commit()


def conn_factory():
    return _conn


def fake_summarizer(messages, old_summary):
    body = " | ".join(m["content"][:10] for m in messages)
    return (old_summary + " || " if old_summary else "") + f"[摘要:{len(messages)}条] {body}"


def main() -> int:
    print("== token_counter ==")
    check("中文计数>0", token_counter.count("你好世界") > 0)
    check("空串为0", token_counter.count("") == 0)
    check("长文本 token 更多", token_counter.count("a" * 400) > token_counter.count("ab"))

    print("\n== L1 追加 + 读取 ==")
    mem = MemoryService(conn_factory=conn_factory, summarize_fn=fake_summarizer)
    sid = "s1"
    mem.record_turn(sid, "我要查订单 A100", "您的订单 A100 已发货",
                    role="customer", user_id="u1", meta={"intent": "order_query"})
    hist = mem.get_recent_history(sid, limit=10)
    check("记录了 user+assistant 两条", len(hist) == 2)
    check("顺序正确(user 在前)", hist[0]["role"] == "user" and hist[1]["role"] == "assistant")

    print("\n== L2 滚动压缩触发 ==")
    config.memory_summary_trigger_tokens = 15
    config.memory_recent_raw_keep = 2
    for i in range(4):
        mem.record_turn(sid, f"第{i}个问题内容比较长一些以累积token",
                        f"第{i}个较长的回答内容用于累积token",
                        role="customer", user_id="u1", meta={"intent": "after_sales"})
    srow = _conn.execute(
        "SELECT summary FROM chat_summaries WHERE session_id=?", (sid,)).fetchone()
    check("L2 摘要已生成", srow is not None and "[摘要:" in srow["summary"])
    n_sum = _conn.execute(
        "SELECT COUNT(*) FROM chat_messages WHERE session_id=? AND summarized=1",
        (sid,)).fetchone()[0]
    check("部分旧消息被标记 summarized=1", n_sum > 0)

    print("\n== assemble_context 预算与分层 ==")
    ctx = mem.assemble_context(sid, "下一个问题", user_id="u1", role="customer")
    check("L1 不超过 max_turns", len(ctx.l1_messages) <= config.memory_l1_max_turns)
    check("返回了 L2 摘要", bool(ctx.l2_summary))
    check("返回了 L3 画像", bool(ctx.l3_profile))
    block = ctx.render_context_block()
    check("context_block 含两层标记", "本会话早前摘要" in block and "用户长期记忆" in block)

    print("\n== L1 token 预算硬约束 ==")
    config.memory_l1_token_budget = 12
    config.memory_l1_max_turns = 99
    ctx2 = mem.assemble_context(sid, "x", user_id="u1")
    budget_ok = token_counter.count_messages(ctx2.l1_messages) <= config.memory_l1_token_budget + 30
    check("L1 受 token 预算约束(至少保留1条)", 1 <= len(ctx2.l1_messages) and budget_ok)

    print("\n== L3 跨会话画像 ==")
    prow = _conn.execute(
        "SELECT profile_json FROM user_memory WHERE user_id=?", ("u1",)).fetchone()
    profile = json.loads(prow["profile_json"])
    check("画像累计了 interactions", profile.get("interactions", 0) >= 5)
    check("画像记录了 intent 频次", bool(profile.get("intent_counts")))
    ctx3 = mem.assemble_context("s2", "新会话第一句", user_id="u1")
    check("新会话能读到跨会话 L3", bool(ctx3.l3_profile) and len(ctx3.l1_messages) == 0)

    print("\n== 抽取式降级(无 LLM) ==")
    mem2 = MemoryService(conn_factory=conn_factory)
    config.memory_summary_enabled = False
    config.memory_summary_trigger_tokens = 10
    for i in range(4):
        mem2.record_turn("s3", f"问题{i}内容用来累积一些token长度",
                         f"回答{i}内容也累积一些token长度",
                         role="customer", meta={"intent": "chitchat"})
    srow3 = _conn.execute(
        "SELECT summary FROM chat_summaries WHERE session_id=?", ("s3",)).fetchone()
    check("无 LLM 时仍完成抽取式压缩", srow3 is not None and len(srow3["summary"]) > 0)

    print(f"\n========== PASS={len(PASS)}  FAIL={len(FAIL)} ==========")
    if FAIL:
        print("FAILED:", FAIL)
        return 1
    print("ALL GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
