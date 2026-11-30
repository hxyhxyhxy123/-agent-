"""LangGraph Supervisor — graph-based orchestration for all Agents.

This module keeps the public Supervisor API compatible with the original
`app.agents.supervisor.Supervisor`: callers still use `supervisor.stream(...)`
and receive the same event shapes. The difference is that the orchestration
steps are modeled as a LangGraph StateGraph:

load_history -> route -> selected agent -> persist -> END
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncGenerator, Literal, TypedDict

from langgraph.graph import END, StateGraph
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
from app.services.memory_service import memory_service
from app.services.session_service import session_service


# ---- A2A peer_directory 注册 ----
# Kept here as well so importing the LangGraph supervisor is enough to make A2A
# peers discoverable. `register` is idempotent because it writes by agent name.
peer_directory.register(order_service_agent)
peer_directory.register(after_sales_agent)
peer_directory.register(data_analysis_agent)
peer_directory.register(ops_insight_agent)
peer_directory.register(anomaly_agent)
peer_directory.register(recommend_agent)
peer_directory.register(chitchat_agent)


Intent = Literal[
    "order_query",
    "after_sales",
    "recommend",
    "data_analysis",
    "ops_insight",
    "anomaly",
    "chitchat",
]


class SupervisorState(TypedDict, total=False):
    query: str
    session_id: str
    role: str
    user_id: str | None
    history: list[dict[str, Any]]
    route: dict[str, Any]
    intent: Intent
    extra_context: str
    full_answer: str
    events: list[dict[str, Any]]
    persisted: bool


class LangGraphSupervisor:
    """多 Agent LangGraph 编排器。"""

    AGENT_MAP = {
        "order_query": order_service_agent,
        "after_sales": after_sales_agent,
        "data_analysis": data_analysis_agent,
        "ops_insight": ops_insight_agent,
        "anomaly": anomaly_agent,
        "chitchat": chitchat_agent,
    }

    def __init__(self):
        self.graph = self._build_graph()

    async def stream(
        self,
        query: str,
        session_id: str,
        role: str = "customer",
        user_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Run the LangGraph workflow and yield compatible SSE events."""
        reset_delegation_stack()

        initial_state: SupervisorState = {
            "query": query,
            "session_id": session_id,
            "role": role,
            "user_id": user_id,
            "history": [],
            "route": {},
            "intent": "chitchat",
            "extra_context": "",
            "full_answer": "",
            "events": [
                {
                    "type": "thought",
                    "agent": "supervisor",
                    "content": "已接收请求，正在判定意图…",
                }
            ],
            "persisted": False,
        }

        emitted = 0
        final_state: SupervisorState | None = None

        try:
            async for state in self.graph.astream(initial_state, stream_mode="values"):
                final_state = state
                events = state.get("events", [])
                for ev in events[emitted:]:
                    yield ev
                emitted = len(events)
        except Exception as e:
            logger.error(f"[langgraph-supervisor] graph error: {e}")
            yield {"type": "error", "message": str(e)}

        if final_state:
            events = final_state.get("events", [])
            for ev in events[emitted:]:
                yield ev

    def _build_graph(self):
        graph = StateGraph(SupervisorState)

        graph.add_node("load_history", self._load_history_node)
        graph.add_node("route", self._route_node)
        graph.add_node("order_query", self._agent_node("order_query"))
        graph.add_node("after_sales", self._agent_node("after_sales"))
        graph.add_node("recommend", self._recommend_node)
        graph.add_node("data_analysis", self._agent_node("data_analysis"))
        graph.add_node("ops_insight", self._agent_node("ops_insight"))
        graph.add_node("anomaly", self._agent_node("anomaly"))
        graph.add_node("chitchat", self._agent_node("chitchat"))
        graph.add_node("persist", self._persist_node)

        graph.set_entry_point("load_history")
        graph.add_edge("load_history", "route")
        graph.add_conditional_edges(
            "route",
            self._route_to_node,
            {
                "order_query": "order_query",
                "after_sales": "after_sales",
                "recommend": "recommend",
                "data_analysis": "data_analysis",
                "ops_insight": "ops_insight",
                "anomaly": "anomaly",
                "chitchat": "chitchat",
            },
        )
        for name in (
            "order_query",
            "after_sales",
            "recommend",
            "data_analysis",
            "ops_insight",
            "anomaly",
            "chitchat",
        ):
            graph.add_edge(name, "persist")
        graph.add_edge("persist", END)

        return graph.compile()

    async def _load_history_node(self, state: SupervisorState) -> SupervisorState:
        role = state.get("role", "customer")
        user_id = state.get("user_id")
        session_service.get_or_create(state["session_id"], role=role)

        # 分层记忆：L1 最近原文（按 token 预算裁剪）+ L2 会话摘要 + L3 跨会话画像。
        # DB/可能的摘要器是同步的，放线程池避免阻塞事件循环。
        mem = await asyncio.to_thread(
            memory_service.assemble_context,
            state["session_id"], state["query"], user_id=user_id, role=role,
        )

        base_ctx = self._build_context(role, user_id)
        mem_block = mem.render_context_block()
        extra_context = f"{base_ctx}\n\n{mem_block}" if mem_block else base_ctx

        return {
            **state,
            "history": mem.l1_messages,
            "extra_context": extra_context,
        }

    async def _route_node(self, state: SupervisorState) -> SupervisorState:
        try:
            route = await asyncio.wait_for(
                router_agent.route(state["query"], role=state.get("role", "customer")),
                timeout=20,
            )
        except asyncio.TimeoutError:
            logger.warning("[langgraph-supervisor] router timeout, fallback to rule-based")
            route = router_agent._fallback(state["query"], state.get("role", "customer"))
        except Exception as e:
            logger.error(f"[langgraph-supervisor] router error: {e}")
            route = {"intent": "chitchat", "confidence": 0.3, "reasoning": "router error"}

        intent = route.get("intent", "chitchat")
        if intent not in (
            "order_query",
            "after_sales",
            "recommend",
            "data_analysis",
            "ops_insight",
            "anomaly",
            "chitchat",
        ):
            intent = "chitchat"
            route = {**route, "intent": intent}

        events = state.get("events", []) + [{"type": "router", **route}]
        return {**state, "route": route, "intent": intent, "events": events}

    def _route_to_node(self, state: SupervisorState) -> str:
        return state.get("intent", "chitchat")

    def _agent_node(self, intent: Intent):
        async def node(state: SupervisorState) -> SupervisorState:
            agent = self.AGENT_MAP.get(intent, chitchat_agent)
            return await self._run_agent_stream(state, agent)

        return node

    async def _recommend_node(self, state: SupervisorState) -> SupervisorState:
        events = list(state.get("events", []))
        full_answer = ""
        try:
            async for ev in recommend_agent.stream(
                state["query"],
                user_id=state.get("user_id"),
                history=state.get("history", []),
                extra_context=state.get("extra_context", ""),
            ):
                events.append(ev)
                if ev.get("type") == "answer":
                    full_answer = ev.get("content", "")
        except Exception as e:
            logger.error(f"[langgraph-supervisor] recommend error: {e}")
            events.append({"type": "error", "message": str(e)})
            full_answer = f"处理失败：{e}"
        return {**state, "events": events, "full_answer": full_answer}

    async def _run_agent_stream(self, state: SupervisorState, agent: Any) -> SupervisorState:
        events = list(state.get("events", []))
        full_answer = ""
        try:
            async for ev in agent.stream(
                state["query"],
                history=state.get("history", []),
                extra_context=state.get("extra_context", ""),
            ):
                events.append(ev)
                if ev.get("type") == "answer":
                    full_answer = ev.get("content", "")
        except Exception as e:
            logger.error(f"[langgraph-supervisor] agent error: {e}")
            events.append({"type": "error", "message": str(e)})
            full_answer = f"处理失败：{e}"
        return {**state, "events": events, "full_answer": full_answer}

    async def _persist_node(self, state: SupervisorState) -> SupervisorState:
        if state.get("persisted"):
            return state

        intent = state.get("intent", "chitchat")
        full_answer = state.get("full_answer", "")
        try:
            # 通过分层记忆服务记录回合：追加 L1 行表、触发 L2 滚动压缩、更新 L3 画像。
            # 同步 DB + 可能的摘要 LLM 调用放线程池，避免阻塞 SSE 事件循环。
            await asyncio.to_thread(
                memory_service.record_turn,
                state["session_id"], state["query"], full_answer,
                role=state.get("role", "customer"),
                user_id=state.get("user_id"),
                meta={"intent": intent, "agent": intent},
            )
        except Exception as e:
            logger.error(f"[langgraph-supervisor] persist error: {e}")
            events = state.get("events", []) + [{"type": "error", "message": f"会话保存失败：{e}"}]
            return {**state, "events": events, "persisted": False}

        events = state.get("events", []) + [
            {
                "type": "complete",
                "intent": intent,
                "session_id": state["session_id"],
            }
        ]
        return {**state, "events": events, "persisted": True}

    @staticmethod
    def _build_context(role: str, user_id: str | None) -> str:
        parts = [f"当前角色：{role}"]
        if user_id:
            parts.append(f"当前用户 ID：{user_id}")
        from datetime import datetime

        parts.append(f"当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
        return "\n".join(parts)


supervisor = LangGraphSupervisor()
