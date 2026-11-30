"""Authenticated transport and a resumable LangGraph for Java-backed returns."""

from __future__ import annotations

import json
from time import sleep, time
from typing import TypedDict
from urllib.parse import quote
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
import jwt
from langgraph.graph import END, StateGraph
from opentelemetry import propagate, trace
from opentelemetry.trace import SpanKind

from app.config import config
from app.db import get_connection
from app.services.commerce_skills import INTAKE, compact_pairs
from app.services.returns import CaseError, Principal

tracer = trace.get_tracer("superbiz.commerce")
CHECKPOINT_DDL = """CREATE TABLE IF NOT EXISTS commerce_tasks(
    run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, order_id TEXT NOT NULL,
    reason TEXT NOT NULL, phase TEXT NOT NULL, refund_id TEXT, skill TEXT NOT NULL
)"""
STEPS_DDL = """CREATE TABLE IF NOT EXISTS commerce_steps(
    run_id TEXT NOT NULL, seq INTEGER NOT NULL, tool TEXT NOT NULL, observation TEXT NOT NULL,
    PRIMARY KEY(run_id,seq))"""
SKILL = INTAKE.key


def call(actor: Principal, method: str, path: str, *, body=None, key=None, params=None):
    secret = config.superbiz_jwt_secret.get_secret_value()
    if len(secret.encode()) < 32:
        raise CaseError(503, "Java 业务服务的签名配置未就绪")
    now = int(time())
    signed = jwt.encode(
        {
            "sub": actor.subject,
            "role": actor.role,
            "iss": "superbiz-gateway",
            "aud": "superbiz-commerce",
            "iat": now,
            "exp": now + 90,
        },
        secret,
        algorithm="HS256",
    )
    headers = {"Authorization": "Bearer " + signed}
    if key:
        headers["Idempotency-Key"] = key
    with tracer.start_as_current_span("commerce.http", kind=SpanKind.CLIENT) as span:
        span.set_attribute("http.request.method", method)
        propagate.inject(headers)
        retryable = method == "GET" or bool(key) or path == "refunds/eligibility"
        for attempt in range(2):
            if attempt:
                span.set_attribute("http.request.resend_count", attempt)
                sleep(0.1)
            try:
                response = httpx.request(
                    method,
                    config.commerce_url.rstrip("/") + "/api/v1/" + path,
                    headers=headers,
                    json=body,
                    params=params,
                    timeout=12,
                )
            except httpx.TransportError as exc:
                if retryable and attempt == 0:
                    continue
                raise CaseError(503, "业务服务暂不可用，重试可从已保存阶段继续") from exc
            if not retryable or attempt or response.status_code not in (502, 503, 504):
                break
        span.set_attribute("http.response.status_code", response.status_code)
        if response.is_error:
            messages = {
                403: "当前身份无权执行此操作",
                404: "未找到订单或工单",
                409: "申请状态或幂等键冲突",
            }
            raise CaseError(
                response.status_code, messages.get(response.status_code, "业务服务未完成请求")
            )
        return response.json()


class IntakeState(TypedDict, total=False):
    run_id: str
    owner: str
    order_id: str
    reason: str
    phase: str
    refund_id: str


def advance(state, phase, refund_id=None):
    conn = get_connection()
    expected = {"checked": "new", "eligible": "checked", "prepared": "eligible"}[phase]
    with conn:
        updated = conn.execute(
            """UPDATE commerce_tasks SET phase=?,refund_id=COALESCE(?,refund_id)
                        WHERE run_id=? AND phase=?""",
            (phase, refund_id, state["run_id"], expected),
        )
        if updated.rowcount == 1:
            seq = {"checked": 0, "eligible": 1, "prepared": 2}[phase]
            conn.execute(
                "INSERT INTO commerce_steps VALUES (?,?,?,?)",
                (state["run_id"], seq, INTAKE.tools[seq], phase),
            )
    return dict(
        conn.execute("SELECT * FROM commerce_tasks WHERE run_id=?", (state["run_id"],)).fetchone()
    )


def inspect_order(s):
    with tracer.start_as_current_span("intake.lookup"):
        call(Principal(s["owner"], "customer"), "GET", "orders/" + quote(s["order_id"], safe=""))
        return advance(s, "checked")


def check_policy(s):
    with tracer.start_as_current_span("intake.policy"):
        eligible = call(
            Principal(s["owner"], "customer"),
            "POST",
            "refunds/eligibility",
            body={"order_id": s["order_id"]},
        )
        if not eligible["eligible"]:
            raise CaseError(409, "订单未签收，暂不能提交退货申请")
        return advance(s, "eligible")


def create_draft(s):
    with tracer.start_as_current_span("intake.prepare"):
        result = call(
            Principal(s["owner"], "customer"),
            "POST",
            "refunds",
            key=s["run_id"],
            body={"order_id": s["order_id"], "reason": s["reason"]},
        )
        return advance(s, "prepared", result["run_id"])


def next_node(s):
    return {"new": "lookup", "checked": "policy", "eligible": "draft", "prepared": END}[s["phase"]]


def build_graph():
    graph = StateGraph(IntakeState)
    for name, fn in [("lookup", inspect_order), ("policy", check_policy), ("draft", create_draft)]:
        graph.add_node(name, fn)
        graph.add_conditional_edges(name, next_node)
    graph.set_conditional_entry_point(next_node)
    return graph.compile()


intake_graph = build_graph()


def run_intake(actor: Principal, order_id: str, reason: str, run_id: UUID | None = None):
    if actor.role != "customer":
        raise CaseError(403, "仅顾客可创建售后工单")
    run = str(run_id or uuid5(NAMESPACE_URL, json.dumps([SKILL, actor.subject, order_id, reason])))
    conn = get_connection()
    with conn:
        conn.execute(
            """INSERT INTO commerce_tasks(run_id,owner,order_id,reason,phase,skill)
                        VALUES (?,?,?,?,'new',?) ON CONFLICT(run_id) DO NOTHING""",
            (run, actor.subject, order_id, reason, SKILL),
        )
    state = dict(conn.execute("SELECT * FROM commerce_tasks WHERE run_id=?", (run,)).fetchone())
    if (state["owner"], state["order_id"], state["reason"], state["skill"]) != (
        actor.subject,
        order_id,
        reason,
        SKILL,
    ):
        raise CaseError(409, "任务编号与原始请求不一致")
    with tracer.start_as_current_span("returns.intake") as span:
        span.set_attribute("superbiz.run_id", run)
        end = intake_graph.invoke(state)
        case = call(actor, "GET", "refunds/" + end["refund_id"])
        return {
            **case,
            "task_id": run,
            "skill": SKILL,
            "trace_id": format(span.get_span_context().trace_id, "032x"),
        }


def trajectory(actor: Principal, run_id: UUID):
    conn = get_connection()
    run = str(run_id)
    row = conn.execute(
        "SELECT owner,skill,phase FROM commerce_tasks WHERE run_id=?", (run,)
    ).fetchone()
    if not row or row["owner"] != actor.subject or actor.role != "customer":
        raise CaseError(404, "未找到该用户的任务")
    rows = conn.execute(
        "SELECT seq,tool,observation FROM commerce_steps WHERE run_id=? ORDER BY seq", (run,)
    )
    return {
        "task_id": run,
        "skill": row["skill"],
        "phase": row["phase"],
        **compact_pairs([dict(r) for r in rows]),
    }
