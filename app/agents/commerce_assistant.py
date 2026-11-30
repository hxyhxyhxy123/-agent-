"""Request-local tool closures bind identity before the model sees a schema."""

import json
from typing import Literal
from urllib.parse import quote

from langchain_core.tools import tool

from app.agents.base import BaseAgent
from app.services.commerce_gateway import call
from app.services.commerce_skills import SALES
from app.services.returns import Principal


class CommerceAssistant(BaseAgent):
    name = "commerce_assistant"
    description = "订单事实与经营证据查询"
    max_iterations = 4
    temperature = 0
    system_prompt = (
        "用工具查询订单后再回答。只能使用本轮查到的数据。经营查询需附统计维度、"
        "金额口径与样例单号。遇到退款写入请求时引导用户进入待确认工单。"
    )

    def __init__(self, actor: Principal):
        self.actor = actor
        super().__init__()

    def get_tools(self):
        actor = self.actor

        @tool("lookupOrder")
        def lookup_order(orderId: str) -> str:
            """Look up one order visible to the authenticated user by exact order ID."""
            return json.dumps(
                call(actor, "GET", "orders/" + quote(orderId, safe="")), ensure_ascii=False
            )

        @tool
        def sales_breakdown(dimension: Literal["category", "status"]) -> str:
            """Look up grouped gross order amounts, order counts and a supporting order for each group."""
            result = call(actor, "GET", SALES.tools[0], params={"dimension": dimension})
            return json.dumps(result, ensure_ascii=False)

        return [lookup_order, sales_breakdown] if actor.role == SALES.role else [lookup_order]
