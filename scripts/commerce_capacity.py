"""Expand six public fixtures inside the disposable MySQL integration database."""

from decimal import Decimal
from time import perf_counter


def check_capacity(sql, fetch_sales, total):
    if not 6 <= total <= 1_000_000 or sql("SELECT COUNT(*) FROM orders") != "6":
        raise ValueError("This benchmark needs six fixture orders and a target of 6..1000000")
    amounts = [Decimal(x) for x in sql("SELECT amount FROM orders ORDER BY order_id").splitlines()]
    template_rows = sql(
        "SELECT p.category,o.order_status,o.amount FROM orders o JOIN products p USING(product_id) ORDER BY o.order_id"
    ).splitlines()
    expected_groups = {"category": {}, "status": {}}
    for i, line in enumerate(template_rows):
        category, status, amount = line.split("\t")
        copies = total // 6 + int(i < total % 6)
        for dimension, label in (("category", category), ("status", status)):
            count, subtotal = expected_groups[dimension].get(label, (0, Decimal(0)))
            expected_groups[dimension][label] = (
                count + copies,
                subtotal + copies * Decimal(amount),
            )
    start = perf_counter()
    # The first six orders already live in the schema. Each generated line uses its order as the key.
    for offset in range(6, total, 5000):
        size = min(5000, total - offset)
        sql(f"""SET SESSION cte_max_recursion_depth=5000;
            START TRANSACTION;
            INSERT INTO orders(order_id,user_id,product_id,order_status,amount,quantity)
            WITH RECURSIVE nums(i) AS (SELECT 0 UNION ALL SELECT i+1 FROM nums WHERE i+1<{size})
            SELECT CONCAT('bench-',LPAD({offset}+i,9,'0')),o.user_id,o.product_id,o.order_status,o.amount,o.quantity
            FROM nums JOIN orders o ON o.order_id=CAST(3000001+MOD({offset}+i,6) AS CHAR);
            INSERT INTO order_items(order_id,product_id,quantity,line_amount)
            SELECT order_id,product_id,quantity,amount FROM orders
            WHERE order_id BETWEEN 'bench-{offset:09}' AND 'bench-{offset + size - 1:09}';
            COMMIT;""")
    loaded = perf_counter()
    assert int(sql("SELECT COUNT(*) FROM order_items")) == total
    expected = sum(amounts) * (total // 6) + sum(amounts[: total % 6])
    timings = {}
    for dimension in ("category", "status"):
        started = perf_counter()
        rows = fetch_sales(dimension)["rows"]
        timings[dimension] = round(1000 * (perf_counter() - started))
        assert {
            r["segment"]: (r["orders_count"], Decimal(str(r["gross_order_amount"]))) for r in rows
        } == expected_groups[dimension]
        assert sum(r["orders_count"] for r in rows) == total
        assert sum(Decimal(str(r["gross_order_amount"])) for r in rows) == expected
    return {
        "unique_synthetic_orders": total,
        "matching_line_items": total,
        "gross_order_amount_including_cancelled": str(expected),
        "load_seconds": round(loaded - start, 2),
        "single_local_http_request_ms": timings,
    }
