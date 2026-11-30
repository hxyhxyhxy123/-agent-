"""从 data/order.csv 导入真实订单数据 + 生成周报数据"""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import date, timedelta
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from loguru import logger

from app.config import config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "order.csv"

INSERT_ORDER = """INSERT INTO orders (
        order_id, user_id, product_id, order_time, quantity, amount,
        payment_method, promotion_type, order_status, shipping_city,
        fulfillment_time, gender, age, user_province, product_name,
        brand, category, price, is_hot, launch_date,
        product_province, product_region_level, description
    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    ON CONFLICT(order_id) DO NOTHING"""


def _order_values(row):
    required = ("order_id", "user_id", "product_id", "order_time", "order_status", "product_name")
    if any(not row.get(key) for key in required):
        raise ValueError("缺少订单必填字段")
    return (
        row["order_id"], row["user_id"], row["product_id"],
        row["order_time"], int(row.get("quantity") or 1),
        float(row.get("amount") or 0),
        row.get("payment_method"), row.get("promotion_type") or None,
        row["order_status"], row.get("shipping_city"),
        int(row.get("fulfillment_time") or 0),
        row.get("gender"), int(row.get("age") or 0),
        row.get("user_province_name"), row["product_name"],
        row.get("brand"), row.get("category"),
        float(row.get("price") or 0),
        int(row.get("is_hot") or 0), row.get("launch_date"),
        row.get("product_province_name"),
        row.get("product_region_level"), row.get("description"),
    )


def _import_orders(conn: sqlite3.Connection) -> int:
    if not CSV_PATH.exists():
        logger.warning(f"[Seed] order.csv not found: {CSV_PATH}")
        return 0
    batch = []
    skipped = accepted = 0
    before = conn.total_changes
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if config.order_import_limit and accepted >= config.order_import_limit:
                break
            try:
                batch.append(_order_values(row))
            except (ValueError, TypeError, KeyError) as exc:
                skipped += 1
                if skipped > 100:
                    raise ValueError("订单数据格式异常过多，已撤销本次导入") from exc
                continue
            accepted += 1
            if len(batch) == 1000:
                conn.executemany(INSERT_ORDER, batch)
                batch.clear()
        if batch:
            conn.executemany(INSERT_ORDER, batch)
    inserted = conn.total_changes - before
    logger.info(f"[Seed] inserted {inserted}, duplicate {accepted - inserted}, invalid {skipped}")
    return inserted


def seed_orders(conn: sqlite3.Connection) -> int:
    with conn:
        return _import_orders(conn)


@lru_cache(maxsize=64)
def _week_start(day: str):
    try:
        parsed = date(*map(int, day.split("-")))
    except (ValueError, TypeError):
        return None
    return (parsed - timedelta(days=parsed.weekday())).isoformat()


def _rebuild_weekly_reports(conn: sqlite3.Connection) -> int:
    conn.execute("DELETE FROM weekly_report")
    conn.create_function("order_week", 1, _week_start, deterministic=True)
    rows = conn.execute("""SELECT order_id,order_time,amount,category,brand,order_status,shipping_city,
                                  order_week(substr(order_time,1,10)) AS week_start
                           FROM orders ORDER BY week_start,order_time,rowid""")
    count = 0
    for week, group in groupby(rows, key=lambda row: row[7]):
        if week is None:
            continue
        start = date.fromisoformat(week)
        cats = defaultdict(lambda: {"orders": 0, "revenue": 0.0})
        brands, cities = Counter(), Counter()
        sample_ids = []
        total = delivered = cancelled = 0
        revenue = 0.0
        for order_id, _, amount, category, brand, status, city, _ in group:
            total += 1
            revenue += amount
            delivered += status == "Delivered"
            cancelled += status == "Cancelled"
            if category:
                cats[category]["orders"] += 1
                cats[category]["revenue"] += amount
            if brand:
                brands[brand] += 1
            if city:
                cities[city] += 1
            if len(sample_ids) < 20:
                sample_ids.append(order_id)
        top_categories = sorted(cats.items(), key=lambda item: -item[1]["orders"])[:8]
        breakdown = [{"category": k, "orders": v["orders"], "revenue": round(v["revenue"], 2)}
                     for k, v in top_categories]
        conn.execute("""INSERT INTO weekly_report (
                week_start, week_end, total_orders, total_revenue, avg_order_value,
                top_category, top_brand, top_city, delivered_count, cancelled_count,
                delivered_rate, cancelled_rate, category_breakdown, sample_order_ids, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (start.isoformat(), (start + timedelta(days=6)).isoformat(), total,
             round(revenue, 2), round(revenue / total, 2),
             breakdown[0]["category"] if breakdown else None,
             max(brands, key=brands.get) if brands else None,
             max(cities, key=cities.get) if cities else None,
             delivered, cancelled, round(delivered / total, 4), round(cancelled / total, 4),
             json.dumps(breakdown, ensure_ascii=False), json.dumps(sample_ids, ensure_ascii=False),
             f"自动汇总：{total} 单，营收 ¥{revenue:,.0f}"))
        count += 1
    return count


def seed_weekly_reports(conn: sqlite3.Connection) -> int:
    with conn:
        return _rebuild_weekly_reports(conn)


def seed_all(conn: sqlite3.Connection) -> dict[str, int]:
    with conn:
        return {"orders": _import_orders(conn), "weekly_reports": _rebuild_weekly_reports(conn)}
