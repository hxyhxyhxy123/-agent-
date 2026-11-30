"""OpsInsightAgent — 周报生成、运营洞察、对比分析

A2A：写周报时委托 anomaly 拿真实异常清单，委托 data_analysis 做深度数据查询。

性能优化：`generate_weekly_report` 走「Python 端预聚合 + 单次 LLM 调用」路径，
   不再走 ReAct 循环（原来 60-120s → 现在 8-15s）。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.agents.base import BaseAgent
from app.core.llm_factory import make_llm
from app.db import order_repo, weekly_report_repo
from app.tools import OPS_INSIGHT_TOOLS


class OpsInsightAgent(BaseAgent):
    name = "ops_insight"
    description = "运营洞察专家：周报撰写、趋势解读、行动建议"
    temperature = 0.3
    max_iterations = 6

    peer_agents = ["anomaly", "data_analysis"]

    system_prompt = """你是 SuperBiz 运营洞察 Agent，为商家写周报、解读趋势、给建议。

## 工具
- latest_weekly_report()：最新周报（DB 已聚合的真实数据 + 订单 ID 样本）
- list_weekly_reports(limit)：历史周报列表（用于环比对比）
- weekly_report_supporting_orders(week_start, limit)：取出周报背后真实订单清单（关键防幻觉工具）
- sales_trend(group_by)：销售趋势
- category_analysis()：品类分析

## A2A 协作（重要）
- 周报「待改进 / 异常」一节 → **必须委托 anomaly Agent**：<delegate agent="anomaly">本周有哪些品类/订单异常需要处理？</delegate>
- 需要某品类深度数据 → 委托 data_analysis Agent

## 工作流程（写周报必走）
1. 调 latest_weekly_report 拿到聚合数据 + sample_order_ids
2. 调 weekly_report_supporting_orders(week_start) 拉回真实订单清单
3. 调 list_weekly_reports(8) 做环比对比
4. 写「待改进 / 异常」前用 <delegate agent="anomaly">…</delegate> 拿真实异常
5. 综合输出最终周报

## 周报结构（必须遵守）
```
## SuperBiz 第 X 周运营周报

### 一、数据依据
- 统计期间：YYYY-MM-DD 至 YYYY-MM-DD
- 订单总数：X 笔（来自 weekly_report 表）
- 数据来源：order 表 X 笔订单聚合
- 抽样订单：列出 5-10 笔真实订单号，例如 3000123、3000456 …

### 二、核心指标
- 总营收：¥X
- 客单价：¥X
- 履约率：X%（Delivered / 总单）
- 取消率：X%（环比 +/- X%）

### 三、亮点
- 列出 2-3 条具体亮点（含具体数字）

### 四、待改进 / 异常（来自 anomaly Agent）
- ...

### 五、下周行动建议
1. ...
2. ...
```

## 严格规则（防止幻觉）
- **所有数字必须来自工具或 A2A 协作结果**，不允许编造
- 「抽样订单」一节必须给出真实存在的订单号（来自 weekly_report_supporting_orders 的返回值）
- 环比缺数据时明说「无对比基准」，禁止编造历史数字
- 建议要具体可执行（例如「增加 3C 品类 SKU」优于「优化品类结构」）
"""

    def get_tools(self):
        return OPS_INSIGHT_TOOLS

    # ============ 快速周报生成（专用通道，绕开 ReAct） ============

    async def generate_weekly_report(self) -> dict[str, Any]:
        """生成本周运营周报 —— 预聚合数据 + 单次 LLM 调用，避免 ReAct 多轮工具调度。

        相比 `run()` 走完整 ReAct 循环（多轮 LLM + A2A），这里：
        1. 在 Python 侧把「最新周报 + 历史 8 周对比 + 真实订单样本 + 规则层异常」一次取齐
        2. 把已有的真实历史周报 notes 当作 few-shot 风格示范喂给 LLM
        3. 仅一次 LLM 调用产出最终周报正文（streaming=False，~8-15s）
        """
        loop = asyncio.get_running_loop()
        # 阻塞 IO 全部塞进线程池，确保不卡 SSE
        latest, history, supporting, anomalies = await asyncio.gather(
            loop.run_in_executor(None, weekly_report_repo.latest),
            loop.run_in_executor(None, lambda: weekly_report_repo.list(limit=8)),
            loop.run_in_executor(None, self._fetch_supporting_orders),
            loop.run_in_executor(None, self._fetch_anomalies),
        )

        if not latest:
            return {"agent": self.name, "answer": "暂无周报数据，请先 seed 数据。",
                    "tool_calls": [], "delegations": []}

        # 环比：取上一期
        prev = next((h for h in history if h["week_start"] != latest["week_start"]), None)

        delivered_rate = (latest.get("delivered_count", 0) or 0) / latest["total_orders"] \
            if latest.get("total_orders") else 0
        cancelled_rate = (latest.get("cancelled_count", 0) or 0) / latest["total_orders"] \
            if latest.get("total_orders") else 0

        # 取若干历史周报作为风格 few-shot（仅 notes 字段，避免污染数字）
        few_shot_notes = [h.get("notes", "") for h in history[1:4] if h.get("notes")]

        ctx = {
            "current_week": {
                "week_start": latest["week_start"],
                "week_end": latest["week_end"],
                "total_orders": latest["total_orders"],
                "total_revenue": latest["total_revenue"],
                "avg_order_value": latest["avg_order_value"],
                "top_category": latest.get("top_category"),
                "top_brand": latest.get("top_brand"),
                "top_city": latest.get("top_city"),
                "delivered_count": latest.get("delivered_count"),
                "cancelled_count": latest.get("cancelled_count"),
                "delivered_rate": round(delivered_rate * 100, 2),
                "cancelled_rate": round(cancelled_rate * 100, 2),
                "category_breakdown": latest.get("category_breakdown") or [],
            },
            "previous_week": {
                "week_start": prev["week_start"],
                "total_orders": prev["total_orders"],
                "total_revenue": prev["total_revenue"],
                "top_category": prev.get("top_category"),
            } if prev else None,
            "history_8w": [
                {"week_start": h["week_start"], "total_orders": h["total_orders"],
                 "total_revenue": h["total_revenue"], "top_category": h.get("top_category")}
                for h in history
            ],
            "sample_order_ids": latest.get("sample_order_ids", [])[:8],
            "supporting_orders": supporting[:8],
            "anomalies_rule_based": anomalies,
            "history_notes_for_style": few_shot_notes,
        }

        prompt = self._build_weekly_prompt()
        # 周报是长生成（>1k tokens）。实测：
        # - qwen-max 单次 ainvoke 抖动 40-90s，且 DashScope 偶发 Connection error；
        # - qwen-plus + streaming 稳定 18-25s，零失败。
        # 因此：固定走 astream + qwen-plus，把 chunk 累积成最终答案。
        llm = make_llm(temperature=0.4, streaming=True, model="qwen-plus",
                       timeout=180, max_retries=1)

        try:
            chunks: list[str] = []

            async def _collect() -> str:
                async for c in llm.astream([
                    SystemMessage(content=prompt),
                    HumanMessage(content=json.dumps(ctx, ensure_ascii=False, indent=2)),
                ]):
                    text = getattr(c, "content", "") or ""
                    if isinstance(text, str):
                        chunks.append(text)
                return "".join(chunks)

            answer = await asyncio.wait_for(_collect(), timeout=120)
        except asyncio.TimeoutError:
            logger.error("[ops_insight] weekly report generation timeout (120s)")
            partial = "".join(chunks)
            return {"agent": self.name,
                    "answer": partial + "\n\n[超时被截断，请重试]" if partial
                              else "周报生成超时（>120s），请稍后重试。",
                    "tool_calls": [], "delegations": []}
        except Exception as e:
            logger.error(f"[ops_insight] weekly report generation failed: {e}")
            return {"agent": self.name, "answer": f"周报生成失败：{e}",
                    "tool_calls": [], "delegations": []}

        return {
            "agent": self.name,
            "answer": answer,
            "tool_calls": [
                {"tool": "latest_weekly_report", "args": {}},
                {"tool": "list_weekly_reports", "args": {"limit": 8}},
                {"tool": "weekly_report_supporting_orders",
                 "args": {"week_start": latest["week_start"]}},
                {"tool": "anomaly.detect_rule_based", "args": {}},
            ],
            "delegations": [{"target": "anomaly", "query": "本周规则层异常"}],
            "raw_context": ctx,
        }

    @staticmethod
    def _fetch_supporting_orders() -> list[dict]:
        latest = weekly_report_repo.latest()
        if not latest:
            return []
        return weekly_report_repo.supporting_orders(
            latest["week_start"], latest["week_end"], limit=12,
        )

    @staticmethod
    def _fetch_anomalies() -> list[dict]:
        # 局部 import 避免循环依赖
        from app.agents.anomaly import anomaly_agent
        try:
            return anomaly_agent.detect_rule_based()
        except Exception as e:
            logger.warning(f"[ops_insight] anomaly fetch failed: {e}")
            return []

    @staticmethod
    def _build_weekly_prompt() -> str:
        return """你是 SuperBiz 资深运营分析师，正在为商家撰写本周运营周报。

你将收到一个 JSON 上下文，里头包含：
- current_week：本周聚合指标（来自 weekly_report 表，绝对真实）
- previous_week：上一期对比基准
- history_8w：最近 8 周列表，可看趋势
- sample_order_ids / supporting_orders：本周真实订单样本（必须引用，证明数据可追溯）
- anomalies_rule_based：规则层异常清单
- history_notes_for_style：历史周报的简短摘要，仅作为风格参考

## 硬性规则（违反一条全报作废）
1. 所有数字必须出自上下文，禁止编造；缺数据写「无对比基准」
2. 至少引用 5 个真实订单号（来自 sample_order_ids 或 supporting_orders）
3. 异常一节直接复用 anomalies_rule_based 的内容；若为空则写「本周未触发规则层告警」
4. **输出必须紧凑、信息密度高**：每段控制在 2–3 行短文，禁止空行堆砌、禁止只写标题不给结论

## 周报结构（必须严格遵守，使用 markdown）
```
## SuperBiz 第 N 周运营周报（YYYY-MM-DD ~ YYYY-MM-DD）

### 一、核心指标速览
- 总营收 ¥X（环比 +X% / 持平 / 无对比）｜订单 X 单（环比 ±X%）｜客单价 ¥X
- 履约率 X% ｜ 取消率 X% ｜ TOP 品类：xx ｜ TOP 品牌：xx ｜ TOP 城市：xx

### 二、品类拆解（按营收排序）
- 列出 4-6 个品类一行一条：「品类 | 订单 X | 营收 ¥X | 占比 X%」，每条额外加 1 行结论

### 三、亮点（3 条，每条带具体数字）
1. ...（含至少 1 个订单号，例如「订单 3000123 拉动 ¥X」）
2. ...
3. ...

### 四、风险与异常
- 直接列出规则层异常（high/medium/low），加一句 1 行的应对建议
- 若无异常：写「本周规则层未触发任何告警」并给一句宏观风险提醒

### 五、下周三件事（可执行、可量化）
1. 行动 + 目标数字（如「3C 品类补 SKU 至 80，目标增量营收 ¥X 万」）
2. 行动 + 目标数字
3. 行动 + 目标数字

### 六、数据依据
- 周报底表：weekly_report（week_start = YYYY-MM-DD）
- 抽样订单：3000XXX、3000XXX、3000XXX、3000XXX、3000XXX（至少 5 个）
- 异常来源：规则层 anomaly 检测（X 条）
```

风格要求：专业、简洁、有结论；像「资深运营给老板汇报」，不像「学生写作业」。
直接输出周报正文，不要任何前言或解释。"""


ops_insight_agent = OpsInsightAgent()
