"""HTTP contract and committed database state, using isolated synthetic orders."""
from concurrent.futures import ThreadPoolExecutor
from threading import local

import pytest
from fastapi.testclient import TestClient

from app.db import connection, seed
from app.main import app
from app.services import returns


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(connection, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(connection, "_local", local())
    monkeypatch.setattr(seed, "CSV_PATH", seed.PROJECT_ROOT / "data/order.example.csv")
    connection.init_database()
    creds = {}
    for role, subject in [("customer", "103018"), ("customer", "154121"), ("reviewer", "desk-1")]:
        creds[subject] = {"Authorization": "Bearer " + returns.issue_token(subject, role)}
    with TestClient(app) as client:
        yield client, creds
    connection.get_connection().close()


def draft(desk):
    client, creds = desk
    response = client.post("/api/returns/cases", headers=creds["103018"],
                           json={"order_id": "3000001", "reason": "quality"})
    assert response.status_code == 200
    return response.json()["run_id"]


@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_lifecycle_and_replay(desk, decision):
    client, creds = desk
    run = draft(desk)
    assert draft(desk) == run
    path = "/api/returns/cases/" + run
    assert client.get(path, headers=creds["desk-1"]).status_code == 404
    assert client.get("/api/returns/workspace", headers=creds["desk-1"]).json()["cases"] == []
    for _ in range(2):
        assert client.post(path + "/confirm", headers=creds["103018"]).json()["status"] == "submitted"
    assert client.get("/api/returns/workspace", headers=creds["desk-1"]).json()["cases"][0]["run_id"] == run
    for _ in range(2):
        assert client.post(path + "/review", headers=creds["desk-1"], json={"decision": decision}).status_code == 200
    case = client.post(path + "/confirm", headers=creds["103018"]).json()
    assert case["status"] == decision
    assert [e["stage"] for e in case["events"]] == ["order_verified", "draft", "submitted", decision]


@pytest.mark.parametrize("subject,status", [("103018", 200), ("154121", 404), ("desk-1", 403)])
def test_owner_and_role(desk, subject, status):
    client, creds = desk
    response = client.post("/api/returns/cases", headers=creds[subject],
                           json={"order_id": "3000001", "reason": "quality", "user_id": "103018"})
    assert response.status_code == status


def test_confirmation_rechecks_order(desk):
    client, creds = desk
    run = draft(desk)
    db = connection.get_connection()
    with db:
        db.execute("UPDATE orders SET order_status='Cancelled' WHERE order_id='3000001'")
    assert client.post(f"/api/returns/cases/{run}/confirm", headers=creds["103018"]).status_code == 409
    assert db.execute("SELECT status FROM return_cases").fetchone()[0] == "draft"


def test_denied_actions_leave_no_event(desk):
    client, creds = desk
    run = draft(desk)
    path = "/api/returns/cases/" + run
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.get(path, headers=creds["154121"]).status_code == 404
    assert client.post(path + "/confirm", headers=creds["154121"]).status_code == 404
    assert client.post(path + "/confirm", headers=creds["desk-1"]).status_code == 403
    assert client.post(path + "/review", headers=creds["103018"], json={"decision": "approved"}).status_code == 403
    case = client.get(path, headers=creds["103018"]).json()
    assert [e["stage"] for e in case["events"]] == ["order_verified", "draft"]


def test_conflicting_reason_and_invalid_input(desk):
    client, creds = desk
    draft(desk)
    for order, reason, expected in [
        ("3000001", "unwanted", 409), ("3000001", "unknown", 422), ("unknown", "quality", 404),
    ]:
        response = client.post("/api/returns/cases", headers=creds["103018"],
                               json={"order_id": order, "reason": reason})
        assert response.status_code == expected
    assert connection.get_connection().execute("SELECT count(*) FROM return_cases").fetchone()[0] == 1


def test_parallel_prepare_and_conflicting_reviews(desk):
    client, creds = desk
    with ThreadPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(lambda _: draft(desk), range(16)))
        assert len(set(runs)) == 1
        path = "/api/returns/cases/" + runs[0]
        confirmations = list(pool.map(lambda _: client.post(path + "/confirm", headers=creds["103018"]),
                                      range(16)))
        assert all(r.status_code == 200 for r in confirmations)
        outcomes = list(pool.map(lambda result: client.post(path + "/review", headers=creds["desk-1"],
                                                             json={"decision": result}),
                                 ["approved", "rejected"]))
    assert sorted(r.status_code for r in outcomes) == [200, 409]
    db = connection.get_connection()
    assert db.execute("SELECT count(*) FROM return_cases").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM return_events").fetchone()[0] == 4


def test_reviewer_cannot_approve_own_case(desk):
    client, creds = desk
    path = "/api/returns/cases/" + draft(desk)
    assert client.post(path + "/confirm", headers=creds["103018"]).status_code == 200
    reviewer = {"Authorization": "Bearer " + returns.issue_token("103018", "reviewer")}
    assert client.post(path + "/review", headers=reviewer, json={"decision": "approved"}).status_code == 403
    assert client.get(path, headers=reviewer).json()["status"] == "submitted"
