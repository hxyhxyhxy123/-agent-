"""Agent 基类 — 定义流式 trace、工具注册、ReAct 执行循环、A2A 委托

设计参考 NVIDIA Retail Agentic Commerce blueprint：每个 Agent 是独立可审计单元，
输出包含 thought / tool_call / tool_result / agent_call / agent_response / answer 事件。

A2A 委托（轻量版）:
- 通过 supervisor.AGENT_MAP 查找其他 Agent 实例
- 调用 target.run() 拿到结果，作为当前对话的工具消息插入
- 全过程产生 agent_call / agent_response 事件，前端可视化
- 自带循环检测：禁止 A 委托回 A，最大委托深度 = 2
"""

from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from loguru import logger

from app.core.llm_factory import make_llm

AgentEvent = dict[str, Any]

# A2A 防止循环用：每次 supervisor 入口会重置
_DELEGATION_STACK: ContextVar[tuple[str, ...]] = ContextVar("delegation_stack", default=())
_MAX_DELEGATION_DEPTH = 2


class BaseAgent(ABC):
    """所有专业 Agent 的基类。

    子类需要：
    - 设置 name / description / system_prompt
    - 提供 tools 列表
    - 视情况覆写 max_iterations
    - 视情况声明 peer_agents（可委托的对端 Agent 名字列表）
    """

    name: str = "base"
    description: str = ""
    system_prompt: str = "你是一个有用的助手。"
    max_iterations: int = 5
    temperature: float = 0.3

    # A2A: 该 Agent 可以委托的对端
    peer_agents: list[str] = []

    def __init__(self):
        self.tools = self.get_tools()
        self._tool_map = {t.name: t for t in self.tools}
        # 注：DashScope OpenAI 兼容模式在 streaming + bind_tools + ainvoke 组合下
        # 会偶发 "Connection error"（流式 chunk 中 tool_call delta 合并异常）。
        # 这里统一关掉 streaming —— 我们对 LLM 是一次性 ainvoke，由上层把每一步
        # 包装成 SSE 事件；不需要 token 级流式。
        self._llm = make_llm(temperature=self.temperature, streaming=False)
        if self.tools:
            self._llm = self._llm.bind_tools(self.tools)

    @abstractmethod
    def get_tools(self) -> list:
        """子类返回 LangChain @tool 函数列表。"""
        ...

    def build_messages(self, query: str, history: list[dict] | None = None,
                       extra_context: str = "") -> list[BaseMessage]:
        """构建输入消息：SystemPrompt + 历史 + 上下文 + 用户问题"""
        prompt = self.system_prompt
        if self.peer_agents:
            from app.agents import peer_directory  # 延迟引入避免循环
            peers_desc = peer_directory.describe(self.peer_agents)
            if peers_desc:
                prompt += (
                    "\n\n## A2A 协作（重要）\n"
                    "当你需要其他专业 Agent 协助时，**请在回答中显式调用** 形如：\n"
                    "`<delegate agent=\"agent_name\">需要对方做什么的具体描述</delegate>`\n\n"
                    "可委托的对端 Agent：\n" + peers_desc +
                    "\n规则：每个回合最多委托 1 次；委托后等对方返回，再综合输出最终答案。"
                )

        msgs: list[BaseMessage] = [SystemMessage(content=prompt)]
        if extra_context:
            msgs.append(SystemMessage(content=f"[上下文]\n{extra_context}"))
        for h in (history or [])[-6:]:
            if h["role"] == "user":
                msgs.append(HumanMessage(content=h["content"]))
            elif h["role"] == "assistant":
                msgs.append(AIMessage(content=h["content"]))
        msgs.append(HumanMessage(content=query))
        return msgs

    async def stream(
        self,
        query: str,
        history: list[dict] | None = None,
        extra_context: str = "",
    ) -> AsyncGenerator[AgentEvent, None]:
        """流式执行 — 自实现的 ReAct loop，可控、可审计。"""
        yield {"type": "agent_start", "agent": self.name, "description": self.description}

        messages = self.build_messages(query, history, extra_context)

        for iteration in range(self.max_iterations):
            try:
                ai_msg = await asyncio.wait_for(
                    self._llm.ainvoke(messages), timeout=90,
                )
            except asyncio.TimeoutError:
                logger.error(f"[{self.name}] LLM timeout after 90s")
                yield {"type": "error", "agent": self.name,
                       "message": "AI 模型调用超时（90s），请稍后重试"}
                return
            except Exception as e:
                logger.error(f"[{self.name}] LLM error: {e}")
                yield {"type": "error", "agent": self.name,
                       "message": f"AI 模型调用失败：{e}"}
                return

            messages.append(ai_msg)

            content_text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content or "")
            tool_calls = getattr(ai_msg, "tool_calls", None) or []

            # A2A: 解析回答中的 <delegate agent="x">...</delegate>
            delegation = self._parse_delegate(content_text)

            if delegation and self.peer_agents:
                target_name, sub_query = delegation
                if target_name not in self.peer_agents:
                    logger.warning(f"[{self.name}] 试图委托未声明的对端 {target_name}")
                else:
                    async for ev in self._delegate_to(target_name, sub_query, messages):
                        yield ev
                    continue  # 继续下一轮 LLM，让它综合委托结果

            if not tool_calls:
                yield {"type": "answer", "agent": self.name, "content": content_text}
                yield {"type": "agent_end", "agent": self.name}
                return

            for tc in tool_calls:
                tool_name = tc.get("name") or tc.get("function", {}).get("name", "unknown")
                tool_args = tc.get("args") or tc.get("function", {}).get("arguments", {})
                if isinstance(tool_args, str):
                    try:
                        tool_args = json.loads(tool_args)
                    except Exception:
                        tool_args = {"raw": tool_args}

                yield {
                    "type": "tool_call", "agent": self.name,
                    "tool": tool_name, "args": tool_args,
                }

                tool_fn = self._tool_map.get(tool_name)
                if not tool_fn:
                    result = f"工具 {tool_name} 不存在"
                else:
                    try:
                        # 工具内部全部是同步 SQLite/RAG 查询；放到线程池
                        # 执行，避免阻塞 SSE 事件循环（否则并发请求会卡）。
                        result = await asyncio.to_thread(tool_fn.invoke, tool_args)
                    except Exception as e:
                        result = f"工具执行失败: {e}"

                preview = result if len(str(result)) < 300 else str(result)[:300] + "..."
                yield {
                    "type": "tool_result", "agent": self.name,
                    "tool": tool_name, "preview": preview,
                }

                messages.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tc.get("id", tool_name),
                ))

        yield {
            "type": "answer", "agent": self.name,
            "content": "已达最大迭代次数，请补充信息后重试。",
        }
        yield {"type": "agent_end", "agent": self.name}

    @staticmethod
    def _parse_delegate(content: str) -> tuple[str, str] | None:
        """从 LLM 回答中解析 <delegate agent="x">query</delegate>"""
        import re
        m = re.search(r'<delegate\s+agent="([^"]+)"\s*>(.*?)</delegate>', content, re.DOTALL)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return None

    async def _delegate_to(self, target_name: str, sub_query: str,
                           messages: list) -> AsyncGenerator[AgentEvent, None]:
        """A2A 委托执行：调用对端 agent.run，把结果作为 SystemMessage 注入当前对话。"""
        stack = _DELEGATION_STACK.get()

        if target_name == self.name or target_name in stack:
            err = f"检测到 A2A 循环：{' → '.join(stack)} → {target_name}"
            logger.warning(err)
            messages.append(SystemMessage(content=f"[A2A 失败] {err}"))
            yield {"type": "agent_response", "agent": self.name, "target": target_name,
                   "error": err}
            return

        if len(stack) >= _MAX_DELEGATION_DEPTH:
            err = f"A2A 委托深度已达上限 {_MAX_DELEGATION_DEPTH}"
            logger.warning(err)
            messages.append(SystemMessage(content=f"[A2A 失败] {err}"))
            yield {"type": "agent_response", "agent": self.name, "target": target_name,
                   "error": err}
            return

        from app.agents import peer_directory
        target = peer_directory.get(target_name)
        if target is None:
            err = f"未找到对端 Agent: {target_name}"
            messages.append(SystemMessage(content=f"[A2A 失败] {err}"))
            yield {"type": "agent_response", "agent": self.name, "target": target_name,
                   "error": err}
            return

        yield {"type": "agent_call", "agent": self.name, "target": target_name,
               "query": sub_query}

        token = _DELEGATION_STACK.set((*stack, self.name))
        try:
            sub_result = await target.run(sub_query)
            sub_answer = sub_result.get("answer", "")
        except Exception as e:
            sub_answer = f"对端执行失败: {e}"
            logger.error(f"[A2A] {self.name} → {target_name} 失败: {e}")
        finally:
            _DELEGATION_STACK.reset(token)

        preview = sub_answer if len(sub_answer) < 300 else sub_answer[:300] + "..."
        yield {"type": "agent_response", "agent": self.name, "target": target_name,
               "preview": preview}

        # 把对端答案以 SystemMessage 注入当前 LLM 上下文
        messages.append(SystemMessage(
            content=f"[A2A 协作结果] 你委托 {target_name} 处理了「{sub_query}」，对方回复:\n{sub_answer}\n\n"
                    f"请基于上述协作结果，综合给出最终答案（不再使用 <delegate>）。"
        ))

    async def run(self, query: str, history: list[dict] | None = None, extra_context: str = "") -> dict:
        """非流式执行，返回最终结果。"""
        answer = ""
        tool_calls: list[dict] = []
        delegations: list[dict] = []
        async for ev in self.stream(query, history, extra_context):
            if ev["type"] == "answer":
                answer = ev["content"]
            elif ev["type"] == "tool_call":
                tool_calls.append({"tool": ev["tool"], "args": ev["args"]})
            elif ev["type"] == "agent_call":
                delegations.append({"target": ev["target"], "query": ev["query"]})
        return {"agent": self.name, "answer": answer,
                "tool_calls": tool_calls, "delegations": delegations}


def reset_delegation_stack():
    """每次 supervisor 入口调用，避免请求间状态污染。"""
    _DELEGATION_STACK.set(())
