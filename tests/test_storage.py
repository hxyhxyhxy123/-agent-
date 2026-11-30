import json
from threading import local

import pytest

from app.db import connection, seed
from app.services.rag_service import rag_service


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(connection, "DB_PATH", tmp_path / "storage.db")
    monkeypatch.setattr(connection, "_local", local())
    monkeypatch.setattr(seed, "CSV_PATH", seed.PROJECT_ROOT / "data/order.example.csv")
    connection.init_database(seed_if_empty=False)
    yield connection.get_connection()
    connection.get_connection().close()


def test_reimport_preserves_weekly_evidence(db):
    assert seed.seed_all(db) == {"orders": 6, "weekly_reports": 2}
    assert seed.seed_all(db) == {"orders": 0, "weekly_reports": 2}
    weeks = db.execute("SELECT * FROM weekly_report ORDER BY week_start").fetchall()
    assert sum(w["total_orders"] for w in weeks) == 6
    assert sum(w["total_revenue"] for w in weeks) == 543
    assert json.loads(weeks[0]["sample_order_ids"]) == ["3000001", "3000002", "3000003"]


def test_rebuild_failure_rolls_back_import(db):
    db.execute("""CREATE TRIGGER stop_rebuild BEFORE INSERT ON weekly_report
                  BEGIN SELECT RAISE(ABORT, 'simulated failure'); END""")
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
        seed.seed_all(db)
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 0


def test_fts_backfill_updates_and_collection_filter(db):
    if not rag_service.has_fts:
        pytest.skip("SQLite build lacks FTS5")
    db.execute("""INSERT INTO knowledge_chunks VALUES ('old','customer_service_manual',
                  '物流停滞可以催单','{}',CURRENT_TIMESTAMP)""")
    db.commit()
    rag_service.initialize_sqlite()
    rag_service.index_texts("marketing_copy", ["物流停滞营销活动"])
    rag_service.index_texts("customer_service_manual", ["收到商品可以申请退货"], [{"version": 1}])
    rag_service.index_texts("customer_service_manual", ["收到商品可以申请退货"], [{"version": 2}])
    assert db.execute("SELECT count(*) FROM knowledge_fts").fetchone()[0] == 3
    hits = rag_service.search_sqlite("customer_service_manual", "物流停滞", 4)
    assert [hit["content"] for hit in hits] == ["物流停滞可以催单"]
    hits = rag_service.search_sqlite("customer_service_manual", "申请退货", 4)
    assert json.loads(hits[0]["metadata"]) == {"version": 2}
