"""SuperBiz MCP server.

Run with:
    python -m app.mcp.server

The server uses the standard MCP stdio transport and exposes the same business
capabilities that local Agents use internally: order lookup, business metrics,
weekly-report evidence, and RAG search.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Literal

from loguru import logger
from mcp.server.fastmcp import FastMCP

from app.db import init_database, order_repo, weekly_report_repo
from app.services.product_indexer import (
    index_default_chat_history,
    index_default_marketing_copy,
    index_default_service_manual,
    index_product_descriptions,
)
from app.services.rag_service import COLLECTIONS, rag_service


mcp = FastMCP(
    name="superbiz-mcp",
    instructions=(
        "SuperBiz ecommerce operations and customer-service tools. "
        "Use these tools to retrieve grounded order facts, business metrics, "
        "weekly report evidence, and RAG knowledge snippets."
    ),
)


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def bootstrap_runtime() -> None:
    """Initialize SQLite data and fallback RAG indexes for standalone MCP runs."""
    init_database(seed_if_empty=True)
    index_product_descriptions()
    index_default_service_manual()
    index_default_marketing_copy()
    index_default_chat_history()


@mcp.tool()
def get_order(order_id: str) -> str:
    """Get a single order by order_id, including product, amount, status, and delivery facts."""
    order = order_repo.get(order_id.strip())
    if not order:
        return f"未查到订单 {order_id}，请确认订单号是否正确。"
    return _json(order)


@mcp.tool()
def search_orders(
    keyword: str = "",
    status: str = "",
    category: str = "",
    brand: str = "",
    city: str = "",
    limit: int = 10,
) -> str:
    """Search orders by keyword/status/category/brand/city."""
    rows = order_repo.search(
        keyword=keyword or None,
        status=status or None,
        category=category or None,
        brand=brand or None,
        city=city or None,
        limit=min(max(limit, 1), 30),
    )
    return _json({"count": len(rows), "items": rows})


@mcp.tool()
def get_user_orders(user_id: str, limit: int = 10) -> str:
    """List recent orders for a user."""
    rows = order_repo.user_orders(user_id.strip(), limit=min(max(limit, 1), 30))
    return _json({"user_id": user_id, "count": len(rows), "items": rows})


@mcp.tool()
def get_user_profile(user_id: str) -> str:
    """Get aggregated user profile from order history."""
    profile = order_repo.user_profile(user_id.strip())
    if not profile:
        return f"用户 {user_id} 不存在或无历史数据。"
    return _json(profile)


@mcp.tool()
def stats_overview() -> str:
    """Get total orders, revenue, average order value, status distribution, and top dimensions."""
    return _json(order_repo.stats_overview())


@mcp.tool()
def sales_trend(group_by: Literal["day", "week", "month"] = "month") -> str:
    """Get sales trend aggregated by day, week, or month."""
    return _json({"group_by": group_by, "data": order_repo.sales_trend(group_by)})


@mcp.tool()
def category_analysis() -> str:
    """Analyze orders, revenue, delivery, and cancellation by category."""
    return _json(order_repo.category_analysis())


@mcp.tool()
def payment_analysis() -> str:
    """Analyze orders and revenue by payment method."""
    return _json(order_repo.payment_analysis())


@mcp.tool()
def promotion_analysis() -> str:
    """Analyze orders and revenue by promotion type."""
    return _json(order_repo.promotion_analysis())


@mcp.tool()
def latest_weekly_report() -> str:
    """Get the latest weekly report with aggregated metrics and sample order ids."""
    report = weekly_report_repo.latest()
    if not report:
        return "暂无周报数据。"
    return _json(report)


@mcp.tool()
def list_weekly_reports(limit: int = 8) -> str:
    """List recent weekly reports for trend comparison."""
    rows = weekly_report_repo.list(limit=min(max(limit, 1), 30))
    return _json({"count": len(rows), "items": rows})


@mcp.tool()
def weekly_report_supporting_orders(week_start: str, limit: int = 30) -> str:
    """Get real orders behind a weekly report. This is used to prevent hallucinated reports."""
    report = weekly_report_repo.by_week(week_start)
    if not report:
        return f"未找到 {week_start} 起的那一期周报。"
    orders = weekly_report_repo.supporting_orders(
        report["week_start"],
        report["week_end"],
        limit=min(max(limit, 1), 100),
    )
    return _json({
        "week_start": report["week_start"],
        "week_end": report["week_end"],
        "total_orders_in_report": report["total_orders"],
        "returned": len(orders),
        "orders": orders,
    })


@mcp.tool()
def rag_search(
    collection: Literal[
        "product_descriptions",
        "customer_service_manual",
        "marketing_copy",
        "chat_history",
    ],
    query: str,
    top_k: int = 4,
) -> str:
    """Search one RAG collection and return grounded snippets."""
    if collection not in COLLECTIONS:
        return f"unknown collection: {collection}"
    hits = rag_service.search(collection, query, top_k=min(max(top_k, 1), 10))
    return _json({
        "collection": collection,
        "query": query,
        "count": len(hits),
        "items": hits,
    })


@mcp.tool()
def list_rag_collections() -> str:
    """List RAG collections and document counts."""
    return _json(rag_service.list_collections_info())


def main() -> None:
    # MCP stdio reserves stdout for JSON-RPC frames. The app-wide logger writes
    # to stdout for the FastAPI server, so remove those sinks here to avoid
    # corrupting the MCP protocol stream.
    logger.remove()
    logger.add(sys.stderr, level="WARNING", format="{level} | {message}")
    bootstrap_runtime()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
