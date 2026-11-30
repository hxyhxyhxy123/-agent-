"""从 data/order.csv 导入真实订单数据 + 生成周报数据"""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "order.csv"

MAX_SEED_ROWS = 5000  # 导入前 5000 条作为演示集，足以支撑分析


def seed_orders(conn: sqlite3.Connection) -> int:
    if not CSV_PATH.exists():
        logger.warning(f"[Seed] order.csv not found: {CSV_PATH}")
        return 0

    count = 0
    skipped = 0
    with CSV_PATH.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if count >= MAX_SEED_ROWS:
                break
            try:
                conn.execute(
                    """INSERT INTO orders (
                        order_id, user_id, product_id, order_time, quantity, amount,
                        payment_method, promotion_type, order_status, shipping_city,
                        fulfillment_time, gender, age, user_province, product_name,
                        brand, category, price, is_hot, launch_date,
                        product_province, product_region_level, description
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(order_id) DO NOTHING""",
                    (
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
                    ),
                )
                count += 1
            except Exception as e:
                skipped += 1
                if skipped <= 3:
                    logger.warning(f"[Seed] skip row: {e}")
                if skipped > 100:
                    logger.error(f"[Seed] too many failures ({skipped}), aborting")
                    break
    conn.commit()
    logger.info(f"[Seed] imported {count} orders, skipped {skipped}")
    return count


def seed_weekly_reports(conn: sqlite3.Connection) -> int:
    """从已导入的订单数据自动生成周报（包含订单依据，杜绝幻觉）。"""
    # 先清空旧周报，确保每次刷新数据都重算
    conn.execute("DELETE FROM weekly_report")

    rows = conn.execute(
        "SELECT order_id, order_time, amount, category, brand, order_status, shipping_city "
        "FROM orders ORDER BY order_time"
    ).fetchall()
    if not rows:
        return 0

    weeks: dict[str, list] = defaultdict(list)
    for r in rows:
        order_id = r[0]
        order_time = (r[1] or "")[:10]
        if not order_time or "-" not in order_time:
            continue
        try:
            year, month, day = order_time.split("-")
            from datetime import date
            d = date(int(year), int(month), int(day))
        except Exception:
            continue
        iso = d.isocalendar()
        week_key = f"{iso[0]}-W{iso[1]:02d}"
        weeks[week_key].append({
            "order_id": order_id, "amount": r[2] or 0,
            "category": r[3], "brand": r[4],
            "status": r[5], "city": r[6],
        })

    count = 0
    for week_key, items in sorted(weeks.items()):
        total = len(items)
        revenue = sum(i["amount"] for i in items)
        cats: dict[str, dict] = defaultdict(lambda: {"orders": 0, "revenue": 0.0})
        brands: dict[str, int] = defaultdict(int)
        cities: dict[str, int] = defaultdict(int)
        delivered = sum(1 for i in items if i["status"] == "Delivered")
        cancelled = sum(1 for i in items if i["status"] == "Cancelled")
        for i in items:
            if i["category"]:
                cats[i["category"]]["orders"] += 1
                cats[i["category"]]["revenue"] += i["amount"]
            if i["brand"]:
                brands[i["brand"]] += 1
            if i["city"]:
                cities[i["city"]] += 1

        top_cat = max(cats, key=lambda k: cats[k]["orders"]) if cats else None
        top_brand = max(brands, key=brands.get) if brands else None
        top_city = max(cities, key=cities.get) if cities else None

        year_str, week_str = week_key.split("-W")
        from datetime import date, timedelta
        d = date.fromisocalendar(int(year_str), int(week_str), 1)
        week_start = d.isoformat()
        week_end = (d + timedelta(days=6)).isoformat()

        category_breakdown = json.dumps(
            [
                {"category": k, "orders": v["orders"], "revenue": round(v["revenue"], 2)}
                for k, v in sorted(cats.items(), key=lambda x: -x[1]["orders"])[:8]
            ],
            ensure_ascii=False,
        )

        # 取前 20 个订单 ID 作为依据样本
        sample_ids = [i["order_id"] for i in items[:20]]
        sample_json = json.dumps(sample_ids, ensure_ascii=False)

        conn.execute(
            """INSERT INTO weekly_report (
                week_start, week_end, total_orders, total_revenue, avg_order_value,
                top_category, top_brand, top_city,
                delivered_count, cancelled_count, delivered_rate, cancelled_rate,
                category_breakdown, sample_order_ids, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                week_start, week_end, total, round(revenue, 2),
                round(revenue / total, 2) if total else 0,
                top_cat, top_brand, top_city,
                delivered, cancelled,
                round(delivered / total, 4) if total else 0,
                round(cancelled / total, 4) if total else 0,
                category_breakdown, sample_json,
                f"自动汇总：{total} 单，营收 ¥{revenue:,.0f}",
            ),
        )
        count += 1
    conn.commit()
    logger.info(f"[Seed] generated {count} weekly reports")
    return count


def seed_all(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        "orders": seed_orders(conn),
        "weekly_reports": seed_weekly_reports(conn),
    }
