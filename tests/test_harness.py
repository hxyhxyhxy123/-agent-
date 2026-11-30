import asyncio

import pytest
from langgraph.graph import END, StateGraph

from app.agents import peer_directory
from app.agents.base import BaseAgent
from app.agents.supervisor_langgraph import LangGraphSupervisor, SupervisorState


@pytest.mark.asyncio
async def test_progress_arrives_while_tool_is_waiting():
    gate = asyncio.Event()

    class SlowTool:
        async def stream(self, *args, **kwargs):
            yield {"type": "tool_call", "tool": "get_order"}
            await gate.wait()
            yield {"type": "answer", "content": "ok"}

    runner = LangGraphSupervisor()
    graph = StateGraph(SupervisorState)
    async def node(state):
        return await runner._run_agent_stream(state, SlowTool())

    graph.add_node("slow", node)
    graph.set_entry_point("slow")
    graph.add_edge("slow", END)
    runner.graph = graph.compile()
    events = runner.stream("test", "synthetic")
    assert (await anext(events))["type"] == "thought"
    assert (await asyncio.wait_for(anext(events), timeout=2))["type"] == "tool_call"
    gate.set()
    assert [e["type"] async for e in events] == ["answer"]


@pytest.mark.asyncio
async def test_parallel_delegations_are_isolated(monkeypatch):
    ready = asyncio.Event()
    first = asyncio.Event()

    class Peer:
        async def run(self, query):
            if query == "one":
                first.set()
                await ready.wait()
            return {"answer": query}

    monkeypatch.setattr(peer_directory, "get", lambda _: Peer())

    async def delegate(name, target, query):
        class Host:
            pass
        host = Host()
        host.name = name
        return [event async for event in BaseAgent._delegate_to(host, target, query, [])]

    one = asyncio.create_task(delegate("A", "B", "one"))
    await asyncio.wait_for(first.wait(), 2)
    try:
        other = await delegate("B", "A", "two")
        assert other[-1]["preview"] == "two"
    finally:
        ready.set()
        await one


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy,prefetch", [
    ("direct", ["tool_call", "tool_result"]),
    ("react", []),
    ("delegate", ["agent_call", "agent_response"]),
])
async def test_order_lookup_strategies(strategy, prefetch, monkeypatch):
    from app.agents.after_sales import AfterSalesAgent, order_service_agent

    class FakeTool:
        def invoke(self, args):
            assert args["order_id"] == "3000001"
            return "测试订单已送达"

    async def fake_peer(*args, **kwargs):
        return {"answer": "测试订单已送达"}

    async def fake_answer(self, query, history=None, extra_context=""):
        if strategy != "react":
            assert "测试订单已送达" in extra_context
        yield {"type": "answer", "content": "测试"}

    monkeypatch.setattr("app.agents.after_sales.get_order", FakeTool())
    monkeypatch.setattr(order_service_agent, "run", fake_peer)
    monkeypatch.setattr(BaseAgent, "stream", fake_answer)
    agent = AfterSalesAgent(strategy)
    events = [e async for e in agent.stream("订单3000001到哪了")]
    assert [e["type"] for e in events] == [*prefetch, "answer"]
    events = [e async for e in agent.stream("订单3000001和3000002要退一笔")]
    assert events[0]["type"] == "answer" and "确认" in events[0]["content"]
