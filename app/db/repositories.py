"""Repository 层：面向真实订单数据的查询接口"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.db.connection import get_connection


def _row_to_dict(row) -> Dict[str, Any]:
    return {key: row[key] for key in row.keys()} if row else {}


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class OrderRepository:
    def get(self, order_id: str) -> Optional[Dict[str, Any]]:
        row = get_connection().execute(
            "SELECT * FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None

    def search(
        self,
        keyword: str | None = None,
        status: str | None = None,
        category: str | None = None,
        brand: str | None = None,
        city: str | None = None,
        user_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM orders WHERE 1=1"
        params: list = []
        if keyword:
            sql += " AND (order_id LIKE ? OR product_name LIKE ? OR brand LIKE ?)"
            kw = f"%{keyword}%"
            params.extend([kw, kw, kw])
        if status:
            sql += " AND order_status = ?"
            params.append(status)
        if category:
            sql += " AND category = ?"
            params.append(category)
        if brand:
            sql += " AND brand = ?"
            params.append(brand)
        if city:
            sql += " AND shipping_city = ?"
            params.append(city)
        if user_id:
            sql += " AND user_id = ?"
            params.append(user_id)
        sql += " ORDER BY order_time DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        rows = get_connection().execute(sql, params).fetchall()
        return [_row_to_dict(r) for r in rows]

    def count(self, status: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM orders"
        params: list = []
        if status:
            sql += " WHERE order_status = ?"
            params.append(status)
        return get_connection().execute(sql, params).fetchone()[0]

    def user_orders(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        rows = get_connection().execute(
            "SELECT * FROM orders WHERE user_id = ? ORDER BY order_time DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def stats_overview(self) -> Dict[str, Any]:
        conn = get_connection()
        total = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        revenue = conn.execute("SELECT COALESCE(SUM(amount),0) FROM orders").fetchone()[0]
        avg_val = conn.execute("SELECT COALESCE(AVG(amount),0) FROM orders").fetchone()[0]

        status_rows = conn.execute(
            "SELECT order_status, COUNT(*) as cnt FROM orders GROUP BY order_status"
        ).fetchall()
        by_status = {r["order_status"]: r["cnt"] for r in status_rows}

        cat_rows = conn.execute(
            "SELECT category, COUNT(*) as cnt, SUM(amount) as rev "
            "FROM orders GROUP BY category ORDER BY rev DESC LIMIT 10"
        ).fetchall()
        top_categories = [
            {"category": r["category"], "orders": r["cnt"], "revenue": round(r["rev"], 2)}
            for r in cat_rows
        ]

        brand_rows = conn.execute(
            "SELECT brand, COUNT(*) as cnt, SUM(amount) as rev "
            "FROM orders GROUP BY brand ORDER BY rev DESC LIMIT 10"
        ).fetchall()
        top_brands = [
            {"brand": r["brand"], "orders": r["cnt"], "revenue": round(r["rev"], 2)}
            for r in brand_rows
        ]

        city_rows = conn.execute(
            "SELECT shipping_city, COUNT(*) as cnt, SUM(amount) as rev "
            "FROM orders GROUP BY shipping_city ORDER BY cnt DESC LIMIT 10"
        ).fetchall()
        top_cities = [
            {"city": r["shipping_city"], "orders": r["cnt"], "revenue": round(r["rev"], 2)}
            for r in city_rows
        ]

        return {
            "total_orders": total,
            "total_revenue": round(revenue, 2),
            "avg_order_value": round(avg_val, 2),
            "by_status": by_status,
            "top_categories": top_categories,
            "top_brands": top_brands,
            "top_cities": top_cities,
        }

    def sales_trend(self, group_by: str = "month") -> List[Dict[str, Any]]:
        if group_by == "day":
            expr = "SUBSTR(order_time, 1, 10)"
        elif group_by == "week":
            expr = "SUBSTR(order_time, 1, 4) || '-W' || CAST((CAST(SUBSTR(order_time,6,2) AS INT)*4 + CAST(SUBSTR(order_time,9,2) AS INT)/7) AS TEXT)"
        else:
            expr = "SUBSTR(order_time, 1, 7)"

        rows = get_connection().execute(f"""
            SELECT {expr} as period, COUNT(*) as orders, SUM(amount) as revenue,
                   AVG(amount) as avg_value
            FROM orders GROUP BY period ORDER BY period
        """).fetchall()
        return [
            {"period": r["period"], "orders": r["orders"],
             "revenue": round(r["revenue"], 2), "avg_value": round(r["avg_value"], 2)}
            for r in rows
        ]

    def category_analysis(self) -> List[Dict[str, Any]]:
        rows = get_connection().execute("""
            SELECT category, COUNT(*) as orders, SUM(amount) as revenue,
                   AVG(amount) as avg_value, SUM(quantity) as total_qty,
                   SUM(CASE WHEN order_status='Delivered' THEN 1 ELSE 0 END) as delivered,
                   SUM(CASE WHEN order_status='Cancelled' THEN 1 ELSE 0 END) as cancelled
            FROM orders GROUP BY category ORDER BY revenue DESC
        """).fetchall()
        return [_row_to_dict(r) for r in rows]

    def payment_analysis(self) -> List[Dict[str, Any]]:
        rows = get_connection().execute("""
            SELECT payment_method, COUNT(*) as orders, SUM(amount) as revenue,
                   AVG(amount) as avg_value
            FROM orders GROUP BY payment_method ORDER BY orders DESC
        """).fetchall()
        return [_row_to_dict(r) for r in rows]

    def user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        row = get_connection().execute("""
            SELECT user_id, gender, age, user_province,
                   COUNT(*) as total_orders, SUM(amount) as total_spent,
                   AVG(amount) as avg_order_value,
                   MIN(order_time) as first_order, MAX(order_time) as last_order,
                   GROUP_CONCAT(DISTINCT category) as categories,
                   GROUP_CONCAT(DISTINCT brand) as brands
            FROM orders WHERE user_id = ? GROUP BY user_id
        """, (user_id,)).fetchone()
        if not row:
            return None
        d = _row_to_dict(row)
        d["categories"] = d.get("categories", "").split(",") if d.get("categories") else []
        d["brands"] = d.get("brands", "").split(",") if d.get("brands") else []
        return d

    def promotion_analysis(self) -> List[Dict[str, Any]]:
        rows = get_connection().execute("""
            SELECT COALESCE(promotion_type, 'None') as promo, COUNT(*) as orders,
                   SUM(amount) as revenue, AVG(amount) as avg_value
            FROM orders GROUP BY promo ORDER BY orders DESC
        """).fetchall()
        return [_row_to_dict(r) for r in rows]


def _hydrate_weekly(row: Dict[str, Any]) -> Dict[str, Any]:
    if not row:
        return row
    for key in ("category_breakdown", "sample_order_ids"):
        raw = row.get(key)
        if isinstance(raw, str) and raw:
            try:
                row[key] = json.loads(raw)
            except Exception:
                row[key] = []
        elif raw is None:
            row[key] = []
    return row


class WeeklyReportRepository:
    def list(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = get_connection().execute(
            "SELECT * FROM weekly_report ORDER BY week_start DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_hydrate_weekly(_row_to_dict(r)) for r in rows]

    def latest(self) -> Optional[Dict[str, Any]]:
        row = get_connection().execute(
            "SELECT * FROM weekly_report ORDER BY week_start DESC LIMIT 1"
        ).fetchone()
        return _hydrate_weekly(_row_to_dict(row)) if row else None

    def by_week(self, week_start: str) -> Optional[Dict[str, Any]]:
        row = get_connection().execute(
            "SELECT * FROM weekly_report WHERE week_start = ? LIMIT 1", (week_start,)
        ).fetchone()
        return _hydrate_weekly(_row_to_dict(row)) if row else None

    def supporting_orders(self, week_start: str, week_end: str,
                          limit: int = 50) -> List[Dict[str, Any]]:
        """返回该周区间内的真实订单作为周报依据。"""
        rows = get_connection().execute(
            "SELECT order_id, order_time, amount, category, brand, "
            "shipping_city, order_status, product_name "
            "FROM orders WHERE order_time >= ? AND order_time < datetime(?, '+1 day') "
            "ORDER BY order_time DESC LIMIT ?",
            (week_start, week_end, limit),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


order_repo = OrderRepository()
weekly_report_repo = WeeklyReportRepository()
