"""统一聊天入口 — 走 Supervisor 多 Agent 编排，SSE 流式输出"""

from __future__ import annotations

import json
from time import monotonic
from uuid import uuid4

from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse
from loguru import logger

from app.agents import supervisor
from app.models.chat import ChatRequest, ClearRequest
from app.services.session_service import session_service

router = APIRouter()


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE 流式对话 — 前端会收到 router/agent_start/thought/tool_call/tool_result/answer/complete 等事件。"""
    run_id = uuid4().hex

    async def gen():
        started = monotonic()
        seq = 0
        try:
            async for ev in supervisor.stream(
                query=req.query, session_id=req.session_id,
                role=req.role, user_id=req.user_id,
            ):
                seq += 1
                elapsed = round((monotonic() - started) * 1000)
                envelope = {**ev, "run_id": run_id, "seq": seq, "elapsed_ms": elapsed}
                logger.info("run={} seq={} event={} elapsed_ms={}", run_id, seq, ev.get("type"), elapsed)
                yield {"event": "message", "data": json.dumps(envelope, ensure_ascii=False)}
        except Exception as e:
            logger.error(f"[chat] stream error: {e}")
            yield {"event": "message",
                   "data": json.dumps({"type": "error", "message": str(e), "run_id": run_id, "seq": seq + 1}, ensure_ascii=False)}

    # ping_interval 让 sse-starlette 在事件之间发心跳注释行 ":\n\n"，
    # 避免长时间 LLM 调用期间被中间代理判定为空闲连接而切断。
    return EventSourceResponse(gen(), ping=15, headers={"X-Run-ID": run_id, "X-Accel-Buffering": "no"})


@router.post("/chat")
async def chat(req: ChatRequest):
    """非流式 — 一次性返回最终答案。"""
    full_answer = ""
    intent = "chitchat"
    tool_calls: list = []
    async for ev in supervisor.stream(
        query=req.query, session_id=req.session_id,
        role=req.role, user_id=req.user_id,
    ):
        if ev.get("type") == "answer":
            full_answer = ev.get("content", "")
        elif ev.get("type") == "router":
            intent = ev.get("intent", "chitchat")
        elif ev.get("type") == "tool_call":
            tool_calls.append({"agent": ev.get("agent"), "tool": ev.get("tool"), "args": ev.get("args")})

    return {"session_id": req.session_id, "answer": full_answer,
            "intent": intent, "tool_calls": tool_calls}


@router.post("/chat/clear")
async def clear(req: ClearRequest):
    session_service.clear(req.session_id)
    return {"ok": True}


@router.get("/chat/{session_id}/history")
async def get_history(session_id: str, limit: int = 30):
    return {"session_id": session_id,
            "history": session_service.get_history(session_id, limit=limit)}
