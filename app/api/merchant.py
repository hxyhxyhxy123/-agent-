"""B 端商家 API — 看板、周报、异常检测"""

from __future__ import annotations

from fastapi import APIRouter

from app.agents import anomaly_agent, ops_insight_agent
from app.db import order_repo, weekly_report_repo

router = APIRouter()


@router.get("/merchant/dashboard")
async def dashboard():
    """看板首屏：总览 + 趋势 + 品类 + 支付 + 促销 + 异常。"""
    overview = order_repo.stats_overview()
    # 月度趋势数据可能很多，限制最近 12 个月
    trend = order_repo.sales_trend("month")[-12:]
    return {
        "overview": overview,
        "trend_month": trend,
        "category": order_repo.category_analysis(),
        "payment": order_repo.payment_analysis(),
        "promotion": order_repo.promotion_analysis(),
        "anomalies": anomaly_agent.detect_rule_based(),
    }


@router.get("/merchant/orders")
async def list_orders(
    keyword: str = "",
    status: str = "",
    category: str = "",
    brand: str = "",
    city: str = "",
    limit: int = 30,
    offset: int = 0,
):
    items = order_repo.search(
        keyword=keyword or None, status=status or None,
        category=category or None, brand=brand or None,
        city=city or None, limit=limit, offset=offset,
    )
    total = order_repo.count(status=status or None) if not (keyword or category or brand or city) else len(items)
    return {"count": len(items), "total": total, "items": items}


@router.get("/merchant/orders/{order_id}")
async def order_detail(order_id: str):
    o = order_repo.get(order_id)
    if not o:
        return {"order": None}
    return {"order": o}


@router.get("/merchant/weekly-reports")
async def weekly_reports(limit: int = 12):
    return {"items": weekly_report_repo.list(limit=limit)}


@router.get("/merchant/weekly-reports/{week_start}/orders")
async def weekly_report_orders(week_start: str, limit: int = 50):
    """返回某周周报背后的真实订单依据，前端「查看依据」按钮用。"""
    rep = weekly_report_repo.by_week(week_start)
    if not rep:
        return {"report": None, "orders": []}
    orders = weekly_report_repo.supporting_orders(
        rep["week_start"], rep["week_end"], limit=limit
    )
    return {"report": rep, "orders": orders}


@router.post("/merchant/weekly-report/generate")
async def generate_weekly():
    """让 AI 写一份新周报（已走预聚合 + 单次 LLM 通道，~8-15s）。"""
    return await ops_insight_agent.generate_weekly_report()


@router.get("/merchant/anomalies")
async def anomalies():
    """规则层快速异常检测（看板用）。"""
    return {"items": anomaly_agent.detect_rule_based()}
