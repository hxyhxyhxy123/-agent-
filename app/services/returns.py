"""售后受理：预审、本人确认和单次人工裁决。同一订单只受理一笔退货工单。"""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
from dataclasses import dataclass
from uuid import uuid4

from app.db import get_connection

POLICY = "return-intake-v1"
REASONS = {"quality": "商品质量问题", "unwanted": "不再需要"}
STATUSES = {"draft": "待顾客确认", "submitted": "待人工审核", "approved": "审核通过", "rejected": "审核未通过"}

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS return_credentials (
        digest TEXT PRIMARY KEY, subject TEXT NOT NULL, role TEXT NOT NULL
        CHECK(role IN ('customer','reviewer')))""",
    """CREATE TABLE IF NOT EXISTS return_cases (
        run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, order_id TEXT NOT NULL,
        reason TEXT NOT NULL, policy TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('draft','submitted','approved','rejected')),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(owner,order_id))""",
    """CREATE TABLE IF NOT EXISTS return_events (
        seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL, stage TEXT NOT NULL,
        actor TEXT NOT NULL, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    "CREATE INDEX IF NOT EXISTS idx_return_events ON return_events(run_id,seq)",
    "CREATE INDEX IF NOT EXISTS idx_return_queue ON return_cases(status,created_at)",
]


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str


class CaseError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def issue_token(subject: str, role: str) -> str:
    token = secrets.token_urlsafe(32)
    conn = get_connection()
    with conn:
        conn.execute("INSERT INTO return_credentials VALUES (?,?,?)",
                     (hashlib.sha256(token.encode()).hexdigest(), subject, role))
    return token


def identity(token: str) -> Principal:
    row = get_connection().execute(
        "SELECT subject,role FROM return_credentials WHERE digest=?",
        (hashlib.sha256(token.encode()).hexdigest(),),
    ).fetchone()
    if row is None:
        raise CaseError(401, "访问凭证无效")
    return Principal(**dict(row))


def require_role(actor: Principal, role: str):
    if actor.role != role:
        raise CaseError(403, "当前身份无权执行此操作")


def check_order(conn: sqlite3.Connection, owner: str, order_id: str):
    order = conn.execute("SELECT order_status FROM orders WHERE user_id=? AND order_id=?",
                         (owner, order_id)).fetchone()
    if not order:
        raise CaseError(404, "当前账号下未找到订单")
    if order["order_status"] != "Delivered":
        raise CaseError(409, "退货工单仅受理已送达订单；其他情况请联系订单客服")


def record(conn, run_id: str, stage: str, actor: Principal):
    conn.execute("INSERT INTO return_events(run_id,stage,actor) VALUES (?,?,?)",
                 (run_id, stage, actor.subject))


def case_detail(actor: Principal, run_id: str) -> dict:
    conn = get_connection()
    rows = conn.execute(
        """SELECT c.*, e.seq, e.stage, e.at, o.product_name, o.category, o.order_status
           FROM return_cases c LEFT JOIN return_events e USING(run_id)
           LEFT JOIN orders o ON o.order_id=c.order_id AND o.user_id=c.owner
           WHERE c.run_id=? AND (c.owner=? OR (?='reviewer' AND c.status!='draft'))
           ORDER BY e.seq""",
        (run_id, actor.subject if actor.role == "customer" else None, actor.role),
    ).fetchall()
    if not rows:
        raise CaseError(404, "未找到工单")
    case = {k: rows[0][k] for k in rows[0].keys() if k not in {"seq", "stage", "at"}}
    case["events"] = [{"seq": r["seq"], "stage": r["stage"], "at": r["at"]} for r in rows if r["seq"]]
    return case


def prepare(actor: Principal, order_id: str, reason: str) -> dict:
    require_role(actor, "customer")
    if reason not in REASONS:
        raise CaseError(422, "请选择退货原因")
    conn = get_connection()
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute("SELECT * FROM return_cases WHERE owner=? AND order_id=?",
                                (actor.subject, order_id)).fetchone()
        if existing:
            if existing["reason"] != reason:
                raise CaseError(409, "该订单已有其他原因的申请，请查看原工单")
            return case_detail(actor, existing["run_id"])
        check_order(conn, actor.subject, order_id)
        run_id = uuid4().hex
        conn.execute("""INSERT INTO return_cases(run_id,owner,order_id,reason,policy,status)
                        VALUES (?,?,?,?,?,'draft')""", (run_id, actor.subject, order_id, reason, POLICY))
        record(conn, run_id, "order_verified", actor)
        record(conn, run_id, "draft", actor)
        return case_detail(actor, run_id)


def transition(actor: Principal, run_id: str, target: str) -> dict:
    confirming = target == "submitted"
    require_role(actor, "customer" if confirming else "reviewer")
    if target not in {"submitted", "approved", "rejected"}:
        raise CaseError(422, "未知审核结果")
    conn = get_connection()
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        case = case_detail(actor, run_id)
        if not confirming and case["owner"] == actor.subject:
            raise CaseError(403, "本人不能审核自己的申请")
        if case["status"] == target or (confirming and case["status"] != "draft"):
            return case
        expected = "draft" if confirming else "submitted"
        if case["status"] != expected:
            raise CaseError(409, "工单状态已变化，请刷新")
        if confirming:
            check_order(conn, actor.subject, case["order_id"])
        conn.execute("UPDATE return_cases SET status=? WHERE run_id=?", (target, run_id))
        record(conn, run_id, target, actor)
        return case_detail(actor, run_id)


def list_cases(actor: Principal) -> list[dict]:
    rows = get_connection().execute(
        """SELECT run_id, order_id, reason, status, created_at FROM return_cases
           WHERE (owner=? AND ?='customer') OR (?='reviewer' AND status!='draft')
           ORDER BY created_at DESC,rowid DESC LIMIT 100""",
        (actor.subject, actor.role, actor.role))
    return [dict(row) for row in rows]
