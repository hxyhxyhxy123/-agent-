"""RouterAgent — 第一道：意图分类 + 路由决策

不调工具，纯 LLM 分类。输出 JSON：{ intent, confidence, reasoning }
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.core.llm_factory import make_llm

INTENTS = [
    "order_query",      # 查订单/物流/状态
    "after_sales",      # 退换、售后、投诉
    "recommend",        # 推荐、找商品、买什么
    "data_analysis",    # B 端：销量、品类、城市分布等具体数据查询
    "ops_insight",      # B 端：周报、洞察、给建议
    "anomaly",          # B 端：异常检测、风险预警
    "chitchat",         # 闲聊、无关问题
]

ROUTER_PROMPT = """你是 SuperBiz 多 Agent 系统的路由器。任务：根据用户角色和问题，判断应该交给哪个 Agent 处理。

## 角色说明
- customer (C 端顾客)：个人购物、查自己的订单、找商品、申请售后
- merchant (B 端商家/运营)：看销量数据、分析品类、查异常、写周报

## Intent 选择
- order_query：客户查订单号/物流/状态 / 商家查具体某张单
- after_sales：退换货、退款、投诉、商品有问题（仅 customer）
- recommend：推荐商品、找东西买、不知道买什么（仅 customer）
- data_analysis：商家问具体数据，例如「上周服装品类卖多少」「Apple 订单有几笔」
- ops_insight：商家要洞察报告、周报、运营建议、趋势解读
- anomaly：商家问异常、退单高的品类、风险预警
- chitchat：问候、闲聊、与业务无关

## 规则
1. customer 角色不会触发 data_analysis / ops_insight / anomaly
2. 含订单号（纯数字 7 位）优先 order_query
3. 带「为什么/分析/趋势」+ 商家角色 → ops_insight
4. C 端含「退/退款/投诉/坏了/故障/不能用」→ after_sales
5. B 端含「异常/风险/预警/退款变多/投诉变多」→ anomaly

只输出严格 JSON：{"intent": "xxx", "confidence": 0.xx, "reasoning": "简短原因"}
"""


class RouterAgent:
    name = "router"

    def __init__(self):
        self._llm = make_llm(temperature=0.0, streaming=False)

    async def route(self, query: str, role: str = "customer") -> dict:
        msgs = [
            SystemMessage(content=ROUTER_PROMPT),
            HumanMessage(content=f"角色: {role}\n问题: {query}"),
        ]
        try:
            resp = await self._llm.ainvoke(msgs)
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                intent = data.get("intent", "chitchat")
                if intent not in INTENTS:
                    intent = "chitchat"
                # 角色强约束
                if role == "customer" and intent in ("data_analysis", "ops_insight", "anomaly"):
                    intent = "chitchat"
                return {
                    "intent": intent,
                    "confidence": float(data.get("confidence", 0.7)),
                    "reasoning": data.get("reasoning", ""),
                }
        except Exception as e:
            logger.warning(f"[router] parse failed: {e}")
        return self._fallback(query, role)

    @staticmethod
    def _fallback(query: str, role: str) -> dict:
        after_sales_words = [
            "退", "退款", "退货", "换货", "投诉", "赔",
            "坏", "坏了", "故障", "不能用", "没声音", "没有声音", "无法使用",
            "质量问题", "不合适", "色号不对",
        ]
        anomaly_words = [
            "异常", "风险", "预警", "告警", "退款变多", "投诉变多",
            "退单", "取消率", "集中度", "可疑",
        ]
        if re.search(r"\b\d{7}\b", query):
            intent = "order_query"
        elif role == "merchant" and any(k in query for k in anomaly_words):
            intent = "anomaly"
        elif any(k in query for k in after_sales_words):
            intent = "after_sales" if role == "customer" else "anomaly"
        elif any(k in query for k in ["推荐", "买什么"]):
            intent = "recommend"
        elif role == "merchant" and any(k in query for k in ["趋势", "周报", "建议", "洞察", "分析"]):
            intent = "ops_insight"
        elif role == "merchant":
            intent = "data_analysis"
        else:
            intent = "chitchat"
        return {"intent": intent, "confidence": 0.5, "reasoning": "规则匹配回退"}


router_agent = RouterAgent()
