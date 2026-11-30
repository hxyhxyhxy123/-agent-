"""Supervisor — 统一编排所有 Agent，并维护 A2A peer_directory

流程：
1. RouterAgent 判定 intent
2. 将请求分发给对应 Agent
3. 流式 yield 所有事件给 API 层

事件规范：
- {"type": "router", "intent": "xxx", "confidence": 0.9, "reasoning": "..."}
- {"type": "agent_start", "agent": "...", "description": "..."}
- {"type": "thought", "agent": "...", "content": "..."}
- {"type": "tool_call", "agent": "...", "tool": "...", "args": {...}}
- {"type": "tool_result", "agent": "...", "tool": "...", "preview": "..."}
- {"type": "agent_call", "agent": "...", "target": "...", "query": "..."}     # A2A 委托
- {"type": "agent_response", "agent": "...", "target": "...", "preview": "..."} # A2A 返回
- {"type": "preference", ...} (推荐专用)
- {"type": "recommendations", ...} (推荐专用)
- {"type": "answer", "agent": "...", "content": "完整答复"}
- {"type": "agent_end", ...}
- {"type": "complete", ...}
- {"type": "error", "message": "..."}
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncGenerator

from loguru import logger

from app.agents import peer_directory
from app.agents.after_sales import after_sales_agent
from app.agents.anomaly import anomaly_agent
from app.agents.base import reset_delegation_stack
from app.agents.chitchat import chitchat_agent
from app.agents.data_analysis import data_analysis_agent
from app.agents.ops_insight import ops_insight_agent
from app.agents.order_service import order_service_agent
from app.agents.recommend import recommend_agent
from app.agents.router import router_agent
from app.services.session_service import session_service


# ---- A2A peer_directory 注册 ----
peer_directory.register(order_service_agent)
peer_directory.register(after_sales_agent)
peer_directory.register(data_analysis_agent)
peer_directory.register(ops_insight_agent)
peer_directory.register(anomaly_agent)
peer_directory.register(recommend_agent)
peer_directory.register(chitchat_agent)


class Supervisor:
    """多 Agent 编排器。"""

    AGENT_MAP = {
        "order_query": order_service_agent,
        "after_sales": after_sales_agent,
        "data_analysis": data_analysis_agent,
        "ops_insight": ops_insight_agent,
        "anomaly": anomaly_agent,
        "chitchat": chitchat_agent,
    }

    async def stream(
        self,
        query: str,
        session_id: str,
        role: str = "customer",
        user_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        # 每次入口重置 A2A 调用栈，避免请求间状态污染
        reset_delegation_stack()

        # 立即返回首个事件，让前端 / 反向代理知道连接是活的
        # （否则 router LLM 调用 3-5s，浏览器/Nginx 可能误判为无响应）
        yield {"type": "thought", "agent": "supervisor",
               "content": "已接收请求，正在判定意图…"}

        # 确保 session 存在
        session_service.get_or_create(session_id, role=role)
        history = session_service.get_history(session_id, limit=6)

        # ---- Step 1: Route ----
        try:
            route = await asyncio.wait_for(
                router_agent.route(query, role=role), timeout=20,
            )
        except asyncio.TimeoutError:
            logger.warning("[supervisor] router timeout, fallback to rule-based")
            route = router_agent._fallback(query, role)
        except Exception as e:
            logger.error(f"[supervisor] router error: {e}")
            route = {"intent": "chitchat", "confidence": 0.3, "reasoning": "router error"}

        yield {"type": "router", **route}

        intent = route["intent"]
        extra_context = self._build_context(role, user_id)

        # ---- Step 2: Dispatch ----
        full_answer = ""
        try:
            if intent == "recommend":
                async for ev in recommend_agent.stream(
                    query, user_id=user_id, history=history, extra_context=extra_context,
                ):
                    if ev["type"] == "answer":
                        full_answer = ev["content"]
                    yield ev
            else:
                agent = self.AGENT_MAP.get(intent, chitchat_agent)
                async for ev in agent.stream(query, history=history, extra_context=extra_context):
                    if ev["type"] == "answer":
                        full_answer = ev["content"]
                    yield ev
        except Exception as e:
            logger.error(f"[supervisor] agent error: {e}")
            yield {"type": "error", "message": str(e)}
            full_answer = f"处理失败：{e}"

        # ---- Step 3: Persist ----
        session_service.append_message(session_id, "user", query)
        if full_answer:
            session_service.append_message(
                session_id, "assistant", full_answer,
                meta={"intent": intent, "agent": route.get("intent")},
            )

        yield {
            "type": "complete",
            "intent": intent,
            "session_id": session_id,
        }

    def _build_context(self, role: str, user_id: str | None) -> str:
        parts = [f"当前角色：{role}"]
        if user_id:
            parts.append(f"当前用户 ID：{user_id}")
        from datetime import datetime
        parts.append(f"当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
        return "\n".join(parts)


supervisor = Supervisor()
