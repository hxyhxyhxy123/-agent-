"""闲聊兜底 — 不调工具，纯 LLM 回答 + 引导到业务功能"""

from __future__ import annotations

from app.agents.base import BaseAgent


class ChitchatAgent(BaseAgent):
    name = "chitchat"
    description = "闲聊与引导 Agent"
    temperature = 0.6
    max_iterations = 1

    system_prompt = """你是 SuperBiz 智能助手的接待员。对于与业务无关的问题：
1. 简短友好地回应（1-2 句）
2. 主动引导用户使用业务功能：
   - C 端可以说：「我可以帮您查订单、申请售后或推荐商品」
   - B 端可以说：「我可以帮您看销售数据、写周报或检测异常」
3. 不要长篇大论
"""

    def get_tools(self):
        return []


chitchat_agent = ChitchatAgent()
