"""End-to-end capacity check against generated public-format orders and an isolated database."""
import argparse
import csv
from datetime import date, timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def benchmark(directory: Path, count: int) -> dict:
    os.environ["SUPERBIZ_DB_PATH"] = str(directory / "benchmark.db")
    from app.config import config
    from app.db import get_connection, init_database, seed

    with (seed.PROJECT_ROOT / "data/order.example.csv").open(encoding="utf-8-sig") as source:
        templates = list(csv.DictReader(source))
    seed.CSV_PATH = directory / "synthetic.csv"
    config.order_import_limit = 0
    days = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(365)]
    expected_revenue = 0
    with seed.CSV_PATH.open("w", newline="", encoding="utf-8") as source:
        writer = csv.DictWriter(source, fieldnames=list(templates[0]))
        writer.writeheader()
        for i in range(count):
            template = templates[i % len(templates)]
            writer.writerow(dict(template, order_id=str(1000000 + i), user_id=str(100000 + i % 16001),
                                 order_time=days[i % len(days)] + " 09:00:00"))
            expected_revenue += float(template["amount"])
    started = perf_counter()
    init_database(seed_if_empty=True)
    elapsed = perf_counter() - started
    conn = get_connection()
    try:
        stored = conn.execute("SELECT count(*) FROM orders").fetchone()[0]
        summary = conn.execute("SELECT count(*),sum(total_orders),sum(total_revenue) FROM weekly_report").fetchone()
        if stored != count or summary[1] != count or summary[2] != expected_revenue:
            raise RuntimeError("订单行数或周报金额未通过核对")
        return {"dataset": "synthetic expansion of 6 public order templates",
                "unique_orders": stored, "weekly_reports": summary[0], "orders_in_reports": summary[1],
                "total_revenue": summary[2], "wall_seconds_init_import_and_aggregate": round(elapsed, 3),
                "engine": "SQLite WAL", "batch_size": 1000}
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=380000)
    parser.add_argument("--output", type=Path, default=Path("reports/order_capacity.json"))
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    with TemporaryDirectory() as tmp:
        report = benchmark(Path(tmp), args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    args.output.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
