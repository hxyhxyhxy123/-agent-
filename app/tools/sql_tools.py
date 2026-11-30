"""SQL 工具 — 包装 order_repo / weekly_report_repo 为 LangChain @tool

设计要点：
- 工具返回的是「LLM 易读」的 markdown/JSON 字串，避免 dict 被乱截断
- 查不到时明确说「未查到」，禁止 LLM 幻觉
- 工具粒度与业务问题对齐：问什么就有什么工具
"""

from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import tool
from loguru import logger

from app.db import order_repo, weekly_report_repo


# ============ 订单相关 ============

@tool
def get_order(order_id: str) -> str:
    """根据订单号查询订单详情（含商品、金额、状态、用户、城市、履约时长等）。

    Args:
        order_id: 订单号，例如 3000001
    """
    logger.info(f"[tool] get_order: {order_id}")
    o = order_repo.get(order_id.strip())
    if not o:
        return f"未查到订单 {order_id}，请确认订单号是否正确。"
    return json.dumps({
        "order_id": o["order_id"],
        "user_id": o["user_id"],
        "product": f"{o['brand']} {o['product_name']}",
        "category": o["category"],
        "quantity": o["quantity"],
        "amount": o["amount"],
        "status": o["order_status"],
        "payment": o["payment_method"],
        "promotion": o.get("promotion_type"),
        "shipping_city": o["shipping_city"],
        "fulfillment_hours": o["fulfillment_time"],
        "order_time": o["order_time"],
        "is_hot": bool(o.get("is_hot")),
    }, ensure_ascii=False, indent=2)


@tool
def search_orders(
    keyword: str = "",
    status: str = "",
    category: str = "",
    brand: str = "",
    city: str = "",
    limit: int = 10,
) -> str:
    """模糊搜索订单。所有参数可选，留空表示不过滤。

    Args:
        keyword: 订单号/商品名/品牌关键字
        status: 订单状态 Delivered/Shipped/Paid/Pending/Cancelled
        category: 品类 例如 3C电子/美妆护肤/服装鞋帽/食品生鲜/家居日用
        brand: 品牌 例如 Apple/华为/小米/Nike
        city: 收货城市
        limit: 返回条数，默认 10
    """
    logger.info(f"[tool] search_orders kw={keyword} status={status} cat={category}")
    items = order_repo.search(
        keyword=keyword or None, status=status or None,
        category=category or None, brand=brand or None,
        city=city or None, limit=min(limit, 30),
    )
    if not items:
        return "未查到符合条件的订单。"
    rows = [
        f"- {o['order_id']} | {o['brand']} {o['product_name']} | "
        f"¥{o['amount']:.2f} | {o['order_status']} | {o['shipping_city']} | {o['order_time'][:10]}"
        for o in items
    ]
    return f"共找到 {len(items)} 笔：\n" + "\n".join(rows)


@tool
def get_user_orders(user_id: str, limit: int = 10) -> str:
    """查询某个用户的历史订单列表。"""
    logger.info(f"[tool] get_user_orders: {user_id}")
    items = order_repo.user_orders(user_id.strip(), limit=limit)
    if not items:
        return f"用户 {user_id} 没有历史订单。"
    rows = [
        f"- {o['order_id']} | {o['brand']} {o['product_name']} | ¥{o['amount']:.2f} | {o['order_status']} | {o['order_time'][:10]}"
        for o in items
    ]
    return f"用户 {user_id} 共 {len(items)} 笔订单：\n" + "\n".join(rows)


@tool
def get_user_profile(user_id: str) -> str:
    """获取用户画像 — 性别、年龄、地区、总订单、总消费、偏好品类/品牌。

    用于推荐场景前置理解使用者偏好。
    """
    logger.info(f"[tool] get_user_profile: {user_id}")
    p = order_repo.user_profile(user_id.strip())
    if not p:
        return f"用户 {user_id} 不存在或无历史数据。"
    return json.dumps(p, ensure_ascii=False, indent=2)


# ============ 数据分析（B 端商家用） ============

@tool
def stats_overview() -> str:
    """获取整体运营概览：总订单、总营收、客单价、订单状态分布、TOP 品类/品牌/城市。"""
    logger.info("[tool] stats_overview")
    s = order_repo.stats_overview()
    return json.dumps(s, ensure_ascii=False, indent=2)


@tool
def sales_trend(group_by: str = "month") -> str:
    """销售趋势 — 按 day/week/month 聚合。默认 month。"""
    logger.info(f"[tool] sales_trend by={group_by}")
    if group_by not in ("day", "week", "month"):
        group_by = "month"
    rows = order_repo.sales_trend(group_by)
    return json.dumps({"group_by": group_by, "data": rows}, ensure_ascii=False, indent=2)


@tool
def category_analysis() -> str:
    """品类分析 — 各品类订单数、营收、客单价、履约率、退单率。"""
    logger.info("[tool] category_analysis")
    rows = order_repo.category_analysis()
    return json.dumps(rows, ensure_ascii=False, indent=2)


@tool
def payment_analysis() -> str:
    """支付方式分析。"""
    return json.dumps(order_repo.payment_analysis(), ensure_ascii=False, indent=2)


@tool
def promotion_analysis() -> str:
    """促销活动分析（优惠券/秒杀/无促销的订单分布）。"""
    return json.dumps(order_repo.promotion_analysis(), ensure_ascii=False, indent=2)


@tool
def latest_weekly_report() -> str:
    """获取最新一份周报（已聚合的真实数据 + 订单依据样本）。

    返回字段：
    - week_start / week_end：周报覆盖时间区间
    - total_orders / total_revenue / avg_order_value：核心指标
    - top_category / top_brand / top_city：当周 TOP
    - delivered_count / cancelled_count：达成与取消订单数
    - category_breakdown：品类细分（订单数 + 营收）
    - sample_order_ids：周报数据所依据的真实订单号样本（前 20 条）
    """
    r = weekly_report_repo.latest()
    if not r:
        return "暂无周报数据。"
    return json.dumps(r, ensure_ascii=False, indent=2)


@tool
def list_weekly_reports(limit: int = 8) -> str:
    """获取最近 N 期周报，用于趋势对比。"""
    rows = weekly_report_repo.list(limit=limit)
    return json.dumps(rows, ensure_ascii=False, indent=2)


@tool
def weekly_report_supporting_orders(week_start: str, limit: int = 30) -> str:
    """获取某一期周报背后的真实订单清单（防止幻觉的关键工具）。

    Args:
        week_start: 周起始日期 YYYY-MM-DD（与周报中的 week_start 字段一致）
        limit: 最多返回多少笔订单，默认 30
    """
    report = weekly_report_repo.by_week(week_start)
    if not report:
        return f"未找到 {week_start} 起的那一期周报。"
    orders = weekly_report_repo.supporting_orders(
        report["week_start"], report["week_end"], limit=limit
    )
    return json.dumps({
        "week_start": report["week_start"],
        "week_end": report["week_end"],
        "total_orders_in_report": report["total_orders"],
        "returned": len(orders),
        "orders": orders,
    }, ensure_ascii=False, indent=2)


# ============ 工具集合 ============

CUSTOMER_TOOLS = [get_order, search_orders, get_user_orders]
RECOMMEND_TOOLS = [get_user_profile, get_user_orders]
ANALYSIS_TOOLS = [
    stats_overview, sales_trend, category_analysis,
    payment_analysis, promotion_analysis, search_orders,
]
OPS_INSIGHT_TOOLS = [
    latest_weekly_report, list_weekly_reports,
    weekly_report_supporting_orders,
    sales_trend, category_analysis,
]
ANOMALY_TOOLS = [stats_overview, category_analysis, search_orders, sales_trend]
