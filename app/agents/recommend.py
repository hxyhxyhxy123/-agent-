"""RecommendAgent — DualAgent-Rec 模式：理解 Agent + 生成 Agent

阶段一（Understand）：分析用户历史订单与画像，输出偏好向量
阶段二（Generate）：基于偏好 + 商品描述 RAG + 热门商品，生成 3-5 个推荐并解释理由

A2A：Generate 阶段可调用 data_analysis 拿当前热销趋势，让推荐理由更有说服力。
"""

from __future__ import annotations

import json
from typing import Any, AsyncGenerator

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.core.llm_factory import make_llm
from app.db import order_repo
from app.services.rag_service import rag_service

UNDERSTAND_PROMPT = """你是用户偏好分析师。任务：分析用户最近的订单，输出他的偏好画像。

只输出严格 JSON：
{
  "preferred_categories": ["品类1", "品类2"],
  "preferred_brands": ["品牌1"],
  "price_range": "low|mid|high",
  "promotion_sensitive": true/false,
  "summary": "一句话描述"
}
"""

GENERATE_PROMPT = """你是商品推荐专家。基于用户偏好、候选商品库与当前热销趋势，推荐 3-5 个商品并解释理由。

只输出严格 JSON 列表（不要任何其他文字）：
[
  {"product_name": "商品名", "brand": "品牌", "category": "品类", "reason": "推荐理由（结合用户偏好+商品特点+热销趋势，1-2 句）"},
  ...
]
"""


class RecommendAgent:
    name = "recommend"
    description = "双智能体推荐系统（Understand + Generate，可对接 data_analysis）"

    # A2A 声明
    peer_agents: list[str] = ["data_analysis"]

    def __init__(self):
        self._understand_llm = make_llm(temperature=0.0, streaming=False)
        self._generate_llm = make_llm(temperature=0.7, streaming=False)

    async def stream(
        self,
        query: str,
        user_id: str | None = None,
        history: list[dict] | None = None,
        extra_context: str = "",
    ) -> AsyncGenerator[dict[str, Any], None]:
        yield {"type": "agent_start", "agent": self.name, "description": self.description}

        # ---- Step 1: Understand ----
        yield {"type": "thought", "agent": self.name,
               "content": "启动 Understand Agent — 分析使用者偏好"}
        profile = order_repo.user_profile(user_id) if user_id else None
        recent_orders = order_repo.user_orders(user_id, limit=10) if user_id else []

        if profile:
            yield {
                "type": "tool_result", "agent": "understand",
                "tool": "get_user_profile",
                "preview": f"用户 {user_id}：{profile.get('total_orders')} 单，"
                           f"消费 ¥{profile.get('total_spent', 0):.0f}",
            }

        understand_input = {
            "user_query": query,
            "profile": profile or {"note": "新用户，无历史"},
            "recent_orders": [
                {"category": o.get("category"), "brand": o.get("brand"),
                 "amount": o.get("amount"), "promo": o.get("promotion_type")}
                for o in recent_orders
            ],
        }
        try:
            understand_resp = await self._understand_llm.ainvoke([
                SystemMessage(content=UNDERSTAND_PROMPT),
                HumanMessage(content=json.dumps(understand_input, ensure_ascii=False)),
            ])
            preferences = self._parse_json(understand_resp.content, default={
                "preferred_categories": [], "preferred_brands": [],
                "price_range": "mid", "promotion_sensitive": False,
                "summary": "新用户，缺乏历史数据",
            })
        except Exception as e:
            logger.warning(f"[recommend.understand] {e}")
            preferences = {"preferred_categories": [], "preferred_brands": [],
                           "price_range": "mid", "promotion_sensitive": False,
                           "summary": query}

        yield {"type": "preference", "agent": "understand", "data": preferences}

        # ---- Step 2: 取候选 ----
        yield {"type": "thought", "agent": self.name,
               "content": "Generate Agent 启动 — 从商品描述库和热门商品中挑候选"}

        candidates: list[dict] = []
        seen_products = set()
        for cat in (preferences.get("preferred_categories") or [None])[:3]:
            try:
                hot = order_repo.search(category=cat, limit=10) if cat else order_repo.search(limit=10)
                for o in hot:
                    key = (o["product_name"], o["brand"])
                    if key in seen_products:
                        continue
                    seen_products.add(key)
                    candidates.append({
                        "product_name": o["product_name"],
                        "brand": o["brand"],
                        "category": o["category"],
                        "price": o["price"],
                        "is_hot": bool(o.get("is_hot")),
                        "description": (o.get("description") or "")[:200],
                    })
            except Exception as e:
                logger.warning(f"[recommend] candidate fetch failed: {e}")

        rag_hits = rag_service.search("product_descriptions", query, top_k=5)
        for h in rag_hits:
            yield {"type": "tool_result", "agent": "generate",
                   "tool": "search_product_descriptions",
                   "preview": h["content"][:120]}

        # ---- Step 2.5: A2A 委托 data_analysis 拿热销趋势 ----
        trend_summary = ""
        try:
            from app.agents import peer_directory
            data_agent = peer_directory.get("data_analysis")
            if data_agent is not None:
                fav_cats = preferences.get("preferred_categories") or []
                cat_hint = "、".join(fav_cats[:2]) if fav_cats else "全平台"
                sub_query = f"请用 category_analysis 给出 {cat_hint} 品类的销量与营收概览，3 行以内"
                yield {"type": "agent_call", "agent": self.name,
                       "target": "data_analysis", "query": sub_query}
                sub_result = await data_agent.run(sub_query)
                trend_summary = sub_result.get("answer", "")
                yield {"type": "agent_response", "agent": self.name,
                       "target": "data_analysis",
                       "preview": trend_summary[:200]}
        except Exception as e:
            logger.warning(f"[recommend] A2A → data_analysis failed: {e}")

        if not candidates:
            yield {"type": "answer", "agent": self.name,
                   "content": "暂时没有足够数据生成个性化推荐，请先有几笔订单后再试。"}
            yield {"type": "agent_end", "agent": self.name}
            return

        # ---- Step 3: Generate ----
        gen_input = {
            "user_query": query,
            "preferences": preferences,
            "candidates": candidates[:15],
            "rag_context": [h["content"][:200] for h in rag_hits[:3]],
            "current_trend": trend_summary[:500],
        }
        try:
            gen_resp = await self._generate_llm.ainvoke([
                SystemMessage(content=GENERATE_PROMPT),
                HumanMessage(content=json.dumps(gen_input, ensure_ascii=False)),
            ])
            recs = self._parse_json(gen_resp.content, default=[])
            if not isinstance(recs, list):
                recs = []
        except Exception as e:
            logger.warning(f"[recommend.generate] {e}")
            recs = []

        if not recs:
            recs = [{
                "product_name": c["product_name"],
                "brand": c["brand"],
                "category": c["category"],
                "reason": f"热门商品，符合您的{c['category']}偏好",
            } for c in candidates[:3]]

        yield {"type": "recommendations", "agent": self.name, "data": recs}

        lines = ["为您推荐以下商品："]
        for i, r in enumerate(recs[:5], 1):
            lines.append(f"{i}. **{r.get('brand', '')} {r.get('product_name', '')}** — {r.get('reason', '')}")
        answer_text = "\n".join(lines)

        yield {"type": "answer", "agent": self.name, "content": answer_text}
        yield {"type": "agent_end", "agent": self.name}

    @staticmethod
    def _parse_json(text, default):
        if not isinstance(text, str):
            text = str(text)
        import re
        m = re.search(r"\[.*\]|\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return default
        return default

    async def run(self, query: str, user_id: str | None = None,
                  history: list[dict] | None = None) -> dict:
        recs: list = []
        prefs: dict = {}
        answer = ""
        async for ev in self.stream(query, user_id=user_id, history=history):
            if ev["type"] == "preference":
                prefs = ev["data"]
            elif ev["type"] == "recommendations":
                recs = ev["data"]
            elif ev["type"] == "answer":
                answer = ev["content"]
        return {"agent": self.name, "preferences": prefs, "recommendations": recs, "answer": answer}


recommend_agent = RecommendAgent()
