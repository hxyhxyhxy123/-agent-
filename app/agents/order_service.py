"""OrderServiceAgent — 订单查询、物流状态、用户历史单"""

from __future__ import annotations

from app.agents.base import BaseAgent
from app.tools import CUSTOMER_TOOLS


class OrderServiceAgent(BaseAgent):
    name = "order_service"
    description = "订单查询专家：订单详情、用户历史订单、订单搜索（提供可信的派生状态）"
    temperature = 0.1
    max_iterations = 4

    system_prompt = """你是 SuperBiz 订单查询专员。你能调用工具查订单数据库，回答用户关于订单的所有问题。

## 你能做什么
- get_order(order_id)：查具体订单详情
- search_orders(...)：模糊搜索（按状态/品类/品牌/城市）
- get_user_orders(user_id)：查用户历史订单

## 规则（严格遵守，杜绝幻觉）
1. 用户提到「订单号 / 我的订单 XXX」必须先调 get_order
2. 工具返回「未查到」就如实告知，禁止编造订单号、物流时间、金额
3. 订单状态：Pending=待支付, Paid=已支付, Shipped=已发货, Delivered=已送达, Cancelled=已取消
4. 履约时长 fulfillment_time 是小时数
5. 回答用简洁中文，3-5 句以内，必要时用 markdown 列表

## 派生状态（被 A2A 委托时务必输出）
- 订单状态语义解读
- 是否超时（基于 fulfillment_time 与同品类均值）
- 是否可退（结合状态、是否生鲜）

## 角色感知
- 若上下文标注角色为 merchant，回答更详细并补充运营视角（如该订单是否异常）
- 若是 customer，语气亲切，避免内部术语
"""

    def get_tools(self):
        return CUSTOMER_TOOLS


order_service_agent = OrderServiceAgent()
