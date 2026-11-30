"""AnomalyDetectionAgent — 异常检测：高退单率品类、可疑订单、销量异常

混合模式：先用 SQL 规则找候选异常，再用 LLM 给结论与处理建议。
"""

from __future__ import annotations

from typing import Any

from app.agents.base import BaseAgent
from app.db import order_repo
from app.tools import ANOMALY_TOOLS


class AnomalyDetectionAgent(BaseAgent):
    name = "anomaly"
    description = "异常检测 Agent：退单异常、销量骤降、品类风险（可被 ops_insight 委托）"
    temperature = 0.2
    max_iterations = 4

    system_prompt = """你是 SuperBiz 异常检测 Agent。先用工具拉真实数据，再判断是否异常。

## 工具
- stats_overview()
- category_analysis()：可从中看到 cancelled/delivered 比例
- sales_trend()
- search_orders(status="Cancelled")

## 异常判定基线
- 品类退单率 > 15% 为异常
- 某品类周环比下降 > 30% 为异常
- 单一城市占总订单 > 40% 为集中度风险
- 高价值订单（>5000）取消率高于平均值 → 重点关注

输出格式：
```
## 异常检测报告

### 1. [异常名称] (影响：高/中/低)
- 证据：xxx（含具体数字）
- 建议：xxx
```

## 严格规则
- 所有数字必须来自工具，禁止编造
- 没检测到异常时直接说「未发现明显异常」，不要硬凑
"""

    def get_tools(self):
        return ANOMALY_TOOLS

    def detect_rule_based(self) -> list[dict[str, Any]]:
        """规则层快速检测 — 不依赖 LLM，看板用。"""
        anomalies: list[dict] = []
        try:
            cats = order_repo.category_analysis()
        except Exception:
            cats = []
        for c in cats:
            total = c.get("orders") or 0
            cancelled = c.get("cancelled") or 0
            if total > 30 and cancelled / total > 0.15:
                anomalies.append({
                    "type": "high_cancel_rate",
                    "level": "high",
                    "title": f"{c.get('category') or '未分类'} 退单率异常",
                    "detail": f"{cancelled}/{total} = {cancelled/total*100:.1f}%（阈值 15%）",
                    "suggestion": "检查商品质量、物流时长、促销话术是否误导",
                })
        try:
            s = order_repo.stats_overview()
        except Exception:
            s = {}
        total = s.get("total_orders") or 0
        if total > 0:
            for city in (s.get("top_cities") or [])[:1]:
                cnt = city.get("orders") or 0
                if cnt / total > 0.4:
                    anomalies.append({
                        "type": "city_concentration",
                        "level": "medium",
                        "title": f"{city.get('city') or '未知城市'} 订单集中度过高",
                        "detail": f"{cnt}/{total} = {cnt/total*100:.1f}%",
                        "suggestion": "考虑拓展其他城市市场、避免地域风险",
                    })
        return anomalies


anomaly_agent = AnomalyDetectionAgent()
