"""AfterSalesAgent — 售后处理，结合订单事实 + 客服手册 RAG

A2A: 涉及订单事实查询时，委托 OrderServiceAgent 拿到「派生状态」，避免重复实作。
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, AsyncGenerator, Literal

from app.agents.base import BaseAgent
from app.agents.order_service import order_service_agent
from app.config import config
from app.tools.sql_tools import get_order
from app.tools import CUSTOMER_RAG_TOOLS, CUSTOMER_TOOLS


class AfterSalesAgent(BaseAgent):
    name = "after_sales"
    description = "售后处理专家：退换、退款、投诉受理"
    temperature = 0.2
    max_iterations = 5

    # A2A: 委托订单 Agent 做事实查询
    peer_agents = ["order_service"]

    system_prompt = """你是 SuperBiz 售后客服 Agent。处理退换、退款、投诉、商品问题。

## 工作流程（必须按顺序）
1. 回答具体订单前先取得订单事实。若上下文已有本轮核对结果则直接使用，否则查询订单工具。
2. 涉及政策（退款多久、能否换货、保修等）→ search_customer_service_manual(query)
3. 商品本身有疑问 → search_product_descriptions(query)
4. 用户需要实际申请退货时，引导打开「售后申请与进度」，由本人核对订单并确认。聊天仅提供咨询。
5. 给出清晰的处理方案：是否可退/换、需要的材料、预计时长

## 规则
- 已 Cancelled 的订单：告知原订单已取消，引导查退款进度
- Delivered 订单：核对是否在 7 天无理由内 / 是否属于可退品类（生鲜通常不可退）
- 涉及赔偿金额、补发承诺等高风险动作只能给「建议」，并明确「最终以人工审核为准」
- 不要承诺你做不了的事；查不到证据就说查不到

## 输出风格
- 中文简体，先共情一句，再给解决方案
- 用 markdown 列出步骤
- 不要啰嗦的客套
"""

    def __init__(self, strategy: Literal["delegate", "direct", "react"] = "delegate"):
        self.strategy = strategy
        self.peer_agents = ["order_service"] if strategy == "delegate" else []
        super().__init__()

    def get_tools(self):
        return CUSTOMER_TOOLS + CUSTOMER_RAG_TOOLS

    async def stream(
        self,
        query: str,
        history: list[dict] | None = None,
        extra_context: str = "",
    ) -> AsyncGenerator[dict[str, Any], None]:
        """售后场景先做订单事实 A2A 查询，再进入本 Agent 的 ReAct 流程。

        这样可以把「订单事实判断」和「售后政策解释」拆开，前端也能看到
        agent_call / agent_response 事件。
        """
        order_ids = re.findall(r"(?<![0-9])[0-9]{7}(?![0-9])", query)
        if len(set(order_ids)) > 1:
            yield {"type": "answer", "agent": self.name, "content": "看到多个订单号，请确认本次要处理哪一笔。"}
            yield {"type": "agent_end", "agent": self.name}
            return
        if order_ids and self.strategy == "direct":
            args = {"order_id": order_ids[0]}
            yield {"type": "tool_call", "agent": self.name, "tool": "get_order", "args": args}
            facts = await asyncio.to_thread(get_order.invoke, args)
            yield {"type": "tool_result", "agent": self.name, "tool": "get_order", "preview": facts[:300]}
            extra_context += f"\n[本轮订单查询结果]\n{facts}"
        elif order_ids and self.strategy == "delegate":
            sub_query = f"查询订单 {order_ids[0]} 的状态、履约情况以及是否适合售后处理"
            yield {
                "type": "agent_call",
                "agent": self.name,
                "target": "order_service",
                "query": sub_query,
            }
            try:
                sub_result = await order_service_agent.run(sub_query, history=history, extra_context=extra_context)
                sub_answer = sub_result.get("answer", "")
            except Exception as e:
                sub_answer = f"订单事实查询失败：{e}"
            preview = sub_answer if len(sub_answer) < 300 else sub_answer[:300] + "..."
            yield {
                "type": "agent_response",
                "agent": self.name,
                "target": "order_service",
                "preview": preview,
            }
            extra_context = (
                f"{extra_context}\n\n"
                f"[A2A order_service 订单事实]\n{sub_answer}"
            ).strip()

        async for ev in super().stream(query, history=history, extra_context=extra_context):
            yield ev


after_sales_agent = AfterSalesAgent(config.after_sales_strategy)
