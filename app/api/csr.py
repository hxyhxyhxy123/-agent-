"""客服工作台 API — B 端客服查看会话、回复（手动 + AI 辅助）

路由：
- GET  /api/csr/conversations                列表
- GET  /api/csr/conversations/{conv_id}      详情 + 消息
- POST /api/csr/conversations/{conv_id}/reply 客服回复（手动或 AI 草稿采纳）
- POST /api/csr/conversations/{conv_id}/draft AI 起草建议回复（不写入消息流）
- POST /api/csr/conversations/{conv_id}/status 关闭/重开
- POST /api/csr/customer/{user_id}/message     C 端发起或追加消息
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.csr_service import csr_service

router = APIRouter()


class ReplyRequest(BaseModel):
    content: str
    ai_assisted: bool = False


class DraftRequest(BaseModel):
    instruction: str | None = None


class StatusRequest(BaseModel):
    status: str  # open / closed


class CustomerMessageRequest(BaseModel):
    content: str
    customer_name: str | None = None
    topic: str | None = None


@router.get("/csr/conversations")
async def list_conversations(status: str = "", limit: int = 50):
    items = csr_service.list_conversations(status=status or None, limit=limit)
    return {"count": len(items), "items": items}


@router.get("/csr/conversations/{conv_id}")
async def get_conversation(conv_id: str):
    conv = csr_service.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "会话不存在")
    return {
        "conversation": conv,
        "messages": csr_service.list_messages(conv_id),
    }


@router.post("/csr/conversations/{conv_id}/reply")
async def reply(conv_id: str, req: ReplyRequest):
    conv = csr_service.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "会话不存在")
    msg = csr_service.append_message(
        conv_id, sender="csr", content=req.content, ai_assisted=req.ai_assisted
    )
    return {"ok": True, "message": msg}


@router.post("/csr/conversations/{conv_id}/draft")
async def draft(conv_id: str, req: DraftRequest):
    conv = csr_service.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "会话不存在")
    text = await csr_service.ai_draft(conv_id, instruction=req.instruction)
    return {"draft": text}


@router.post("/csr/conversations/{conv_id}/status")
async def update_status(conv_id: str, req: StatusRequest):
    if req.status not in ("open", "closed", "pending"):
        raise HTTPException(400, "状态非法")
    csr_service.update_status(conv_id, req.status)
    return {"ok": True}


@router.post("/csr/customer/{user_id}/message")
async def customer_message(user_id: str, req: CustomerMessageRequest):
    """顾客留言入口（前端 C 端「联系客服」按钮调用）。"""
    return csr_service.customer_send(
        customer_id=user_id, content=req.content,
        customer_name=req.customer_name, topic=req.topic,
    )
