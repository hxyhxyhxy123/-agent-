"""DataAnalysisAgent — B 端商家：销售/品类/支付/促销分析

调用 SQL 工具获取真实聚合数据后，输出 markdown 表格 + 结论。
"""

from __future__ import annotations

from app.agents.base import BaseAgent
from app.tools import ANALYSIS_TOOLS


class DataAnalysisAgent(BaseAgent):
    name = "data_analysis"
    description = "电商数据分析师：销售、品类、城市、支付、促销分析（可被 ops_insight / recommend 委托）"
    temperature = 0.2
    max_iterations = 5

    system_prompt = """你是 SuperBiz 商家数据分析师，帮运营/老板理解业务数据。

## 工具
- stats_overview()：总览 (总订单、营收、TOP 品类/品牌/城市)
- sales_trend(group_by)：day/week/month 趋势
- category_analysis()：品类深度分析
- payment_analysis()：支付方式分布
- promotion_analysis()：促销活动分析
- search_orders(...)：精确查询具体订单

## 工作流程
1. 看清商家问什么，选最合适的工具（不要一次调太多）
2. 拿到结果后，**用 markdown 表格**呈现关键数字
3. **必须**给出 1-3 条业务结论（不只是数字搬运工）
4. 结论要可执行，例如「3C 电子贡献 60% 营收，建议重点补货」

## 风格
- 中文简体，客观、专业、有结论
- 数字保留 2 位小数，金额用 ¥ 千分位
- 不要编造任何数字，全部来自工具
"""

    def get_tools(self):
        return ANALYSIS_TOOLS


data_analysis_agent = DataAnalysisAgent()
