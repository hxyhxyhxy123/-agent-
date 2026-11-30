"""统一 API 模型"""

from typing import Optional, Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="会话 ID")
    query: str = Field(..., description="用户问题")
    role: str = Field("customer", description="customer / merchant")
    user_id: Optional[str] = Field(None, description="用户 ID（用于推荐/查历史单）")


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: str
    tool_calls: list[dict] = []


class ClearRequest(BaseModel):
    session_id: str
