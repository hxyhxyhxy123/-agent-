"""Evaluate SuperBiz Agent quality and performance metrics.

Default mode is offline and does not require an LLM API key:
- Router accuracy with rule fallback
- RAG Recall@K / Precision@K / MRR
- Business tool success rate and latency
- Static A2A wiring checks

Optional online modes may require a valid LLM key:
    python scripts/evaluate_metrics.py --router-mode llm --with-agent-e2e
    python scripts/evaluate_metrics.py --with-e2e --api-base http://127.0.0.1:9900
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def now_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[int(idx)]
    return ordered[lo] * (hi - idx) + ordered[hi] * (idx - lo)


def summarize_latency(latencies_ms: list[float]) -> dict[str, float]:
    return {
        "count": len(latencies_ms),
        "avg_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p50_ms": round(percentile(latencies_ms, 0.50), 2),
        "p95_ms": round(percentile(latencies_ms, 0.95), 2),
        "max_ms": round(max(latencies_ms), 2) if latencies_ms else 0.0,
    }


def timed_call(fn: Callable[[], Any]) -> tuple[Any, float, str | None]:
    start = time.perf_counter()
    try:
        return fn(), (time.perf_counter() - start) * 1000, None
    except Exception as exc:  # noqa: BLE001 - evaluation should keep going
        return None, (time.perf_counter() - start) * 1000, str(exc)


def load_cases(path: Path) -> dict[str, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def evidence_match(content: str, case: dict[str, Any]) -> bool:
    """Return whether one retrieved chunk contains enough evidence for a case.

    Prefer strict evidence groups:
    - expected_all_groups: every group must have at least one token matched
    - expected_all: every token must match
    - expected_any: compatibility fallback, any token matches
    """
    groups = case.get("expected_all_groups")
    if groups:
        return all(any(token in content for token in group) for group in groups)
    expected_all = case.get("expected_all")
    if expected_all:
        return all(token in content for token in expected_all)
    expected_any = case.get("expected_any", [])
    if expected_any:
        return any(token in content for token in expected_any)
    return False


def init_runtime() -> None:
    """Prepare SQLite data and fallback RAG indexes."""
    from app.db import init_database
    from app.services.product_indexer import (
        index_default_chat_history,
        index_default_marketing_copy,
        index_default_service_manual,
        index_product_descriptions,
    )

    init_database(seed_if_empty=True)
    index_product_descriptions()
    index_default_service_manual()
    index_default_marketing_copy()
    index_default_chat_history()


async def evaluate_router(cases: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    if mode == "skip":
        return {"skipped": True, "reason": "router mode is skip"}

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    if mode == "fallback":
        from app.agents.router import RouterAgent

        for case in cases:
            result, latency, error = timed_call(
                lambda c=case: RouterAgent._fallback(c["query"], c.get("role", "customer"))
            )
            pred = (result or {}).get("intent")
            rows.append({
                "id": case["id"],
                "expected": case["expected_intent"],
                "predicted": pred,
                "ok": pred == case["expected_intent"],
                "latency_ms": round(latency, 2),
                "error": error,
            })
            latencies.append(latency)
    else:
        from app.agents.router import router_agent

        for case in cases:
            start = time.perf_counter()
            error = None
            try:
                result = await router_agent.route(case["query"], role=case.get("role", "customer"))
            except Exception as exc:  # noqa: BLE001
                result = {}
                error = str(exc)
            latency = (time.perf_counter() - start) * 1000
            pred = result.get("intent")
            rows.append({
                "id": case["id"],
                "expected": case["expected_intent"],
                "predicted": pred,
                "ok": pred == case["expected_intent"],
                "latency_ms": round(latency, 2),
                "error": error,
            })
            latencies.append(latency)

    ok_count = sum(1 for r in rows if r["ok"])
    return {
        "mode": mode,
        "accuracy": round(ok_count / len(rows), 4) if rows else 0.0,
        "passed": ok_count,
        "total": len(rows),
        "latency": summarize_latency(latencies),
        "cases": rows,
    }


def evaluate_rag(cases: list[dict[str, Any]], top_k: int, search=None) -> dict[str, Any]:
    from app.db.connection import get_connection
    from app.services.rag_service import rag_service

    search = search or rag_service.search
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    for case in cases:
        hits, latency, error = timed_call(
            lambda c=case: search(c["collection"], c["query"], top_k=top_k)
        )
        hits = hits or []
        ranks: list[int] = []
        relevant_count = 0
        for idx, hit in enumerate(hits, 1):
            content = hit.get("content", "")
            matched = evidence_match(content, case)
            if matched:
                relevant_count += 1
                ranks.append(idx)

        recall_hit = bool(ranks)
        first_rank = min(ranks) if ranks else None
        rows.append({
            "id": case["id"],
            "collection": case["collection"],
            "query": case["query"],
            "expected_all_groups": case.get("expected_all_groups"),
            "expected_all": case.get("expected_all"),
            "expected_any": case.get("expected_any"),
            "hit_count": len(hits),
            "relevant_count": relevant_count,
            f"recall@{top_k}": 1 if recall_hit else 0,
            f"precision@{top_k}": round(relevant_count / len(hits), 4) if hits else 0.0,
            "mrr": round(1 / first_rank, 4) if first_rank else 0.0,
            "first_rank": first_rank,
            "latency_ms": round(latency, 2),
            "error": error,
        })
        latencies.append(latency)

    # Add one dynamic product-description case so the product RAG collection is covered.
    sample = get_connection().execute(
        "SELECT content FROM knowledge_chunks "
        "WHERE collection = 'product_descriptions' LIMIT 1"
    ).fetchone()
    if sample:
        content = sample["content"]
        first_line = next((line for line in content.splitlines() if line.startswith("商品：")), "")
        product_query = first_line.replace("商品：", "").strip() or content[:20]
        hits, latency, error = timed_call(
            lambda: search("product_descriptions", product_query, top_k=top_k)
        )
        hits = hits or []
        relevant_count = sum(1 for h in hits if product_query in h.get("content", ""))
        first_rank = next(
            (i for i, h in enumerate(hits, 1) if product_query in h.get("content", "")),
            None,
        )
        rows.append({
            "id": "dynamic_product_description",
            "collection": "product_descriptions",
            "query": product_query,
            "expected_any": [product_query],
            "hit_count": len(hits),
            "relevant_count": relevant_count,
            f"recall@{top_k}": 1 if first_rank else 0,
            f"precision@{top_k}": round(relevant_count / len(hits), 4) if hits else 0.0,
            "mrr": round(1 / first_rank, 4) if first_rank else 0.0,
            "first_rank": first_rank,
            "latency_ms": round(latency, 2),
            "error": error,
        })
        latencies.append(latency)

    recall_key = f"recall@{top_k}"
    precision_key = f"precision@{top_k}"
    return {
        recall_key: round(statistics.mean([r[recall_key] for r in rows]), 4) if rows else 0.0,
        precision_key: round(statistics.mean([r[precision_key] for r in rows]), 4) if rows else 0.0,
        "mrr": round(statistics.mean([r["mrr"] for r in rows]), 4) if rows else 0.0,
        "passed": sum(1 for r in rows if r[recall_key]),
        "total": len(rows),
        "note": "Strict positive-set metric: a hit is relevant only when it contains all required evidence groups.",
        "latency": summarize_latency(latencies),
        "cases": rows,
    }


def evaluate_rag_negative(cases: list[dict[str, Any]], top_k: int, search=None) -> dict[str, Any]:
    from app.services.rag_service import rag_service

    search = search or rag_service.search
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in cases:
        hits, latency, error = timed_call(
            lambda c=case: search(c["collection"], c["query"], top_k=top_k)
        )
        hits = hits or []
        forbidden = case.get("forbidden_any", [])
        leaked = [
            {
                "rank": idx,
                "matched": [token for token in forbidden if token in hit.get("content", "")],
                "preview": hit.get("content", "")[:120],
            }
            for idx, hit in enumerate(hits, 1)
            if any(token in hit.get("content", "") for token in forbidden)
        ]
        ok = error is None and not leaked
        rows.append({
            "id": case["id"],
            "collection": case["collection"],
            "query": case["query"],
            "hit_count": len(hits),
            "ok": ok,
            "leaked_count": len(leaked),
            "leaked": leaked[:3],
            "latency_ms": round(latency, 2),
            "error": error,
        })
        latencies.append(latency)

    ok_count = sum(1 for r in rows if r["ok"])
    return {
        "noise_rejection_rate": round(ok_count / len(rows), 4) if rows else 0.0,
        "passed": ok_count,
        "total": len(rows),
        "note": "Negative-set proxy: checks whether unrelated queries leak obviously unrelated business snippets.",
        "latency": summarize_latency(latencies),
        "cases": rows,
    }


def evaluate_tools() -> dict[str, Any]:
    from app.agents.anomaly import anomaly_agent
    from app.db import order_repo, weekly_report_repo

    first = order_repo.search(limit=1)[0]
    case_defs: list[tuple[str, Callable[[], Any], Callable[[Any], bool]]] = [
        ("order_repo.get", lambda: order_repo.get(first["order_id"]),
         lambda r: bool(r and r.get("order_id") == first["order_id"])),
        ("order_repo.search_by_status", lambda: order_repo.search(status=first["order_status"], limit=5),
         lambda r: isinstance(r, list) and len(r) > 0),
        ("order_repo.user_profile", lambda: order_repo.user_profile(first["user_id"]),
         lambda r: bool(r and r.get("total_orders", 0) > 0)),
        ("stats_overview", order_repo.stats_overview,
         lambda r: bool(r and r.get("total_orders", 0) > 0 and r.get("total_revenue", 0) > 0)),
        ("sales_trend_month", lambda: order_repo.sales_trend("month"),
         lambda r: isinstance(r, list) and len(r) > 0),
        ("category_analysis", order_repo.category_analysis,
         lambda r: isinstance(r, list) and len(r) > 0),
        ("payment_analysis", order_repo.payment_analysis,
         lambda r: isinstance(r, list) and len(r) > 0),
        ("promotion_analysis", order_repo.promotion_analysis,
         lambda r: isinstance(r, list) and len(r) > 0),
        ("weekly_report.latest", weekly_report_repo.latest,
         lambda r: bool(r and r.get("sample_order_ids"))),
        ("weekly_report.supporting_orders", lambda: weekly_report_repo.supporting_orders(
            weekly_report_repo.latest()["week_start"],
            weekly_report_repo.latest()["week_end"],
            limit=5,
        ), lambda r: isinstance(r, list) and len(r) > 0),
        ("anomaly.detect_rule_based", anomaly_agent.detect_rule_based,
         lambda r: isinstance(r, list)),
    ]

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for name, fn, validator in case_defs:
        result, latency, error = timed_call(fn)
        ok = False if error else validator(result)
        rows.append({
            "id": name,
            "ok": ok,
            "latency_ms": round(latency, 2),
            "error": error,
        })
        latencies.append(latency)

    ok_count = sum(1 for r in rows if r["ok"])
    return {
        "success_rate": round(ok_count / len(rows), 4) if rows else 0.0,
        "passed": ok_count,
        "total": len(rows),
        "latency": summarize_latency(latencies),
        "cases": rows,
    }


def evaluate_a2a_static() -> dict[str, Any]:
    """Validate A2A wiring without calling the LLM."""
    from app.agents import peer_directory  # noqa: F401 - importing supervisor registers peers
    from app.agents.after_sales import after_sales_agent
    from app.agents.base import BaseAgent
    from app.agents.ops_insight import ops_insight_agent
    from app.agents.recommend import recommend_agent

    agents = [after_sales_agent, recommend_agent, ops_insight_agent]
    rows: list[dict[str, Any]] = []
    for agent in agents:
        peers = getattr(agent, "peer_agents", [])
        for peer in peers:
            rows.append({
                "id": f"{agent.name}->{peer}",
                "agent": agent.name,
                "peer": peer,
                "registered": peer_directory.get(peer) is not None,
                "not_self": peer != agent.name,
            })

    parse_sample = BaseAgent._parse_delegate(
        '<delegate agent="order_service">查询订单 3000001 的履约状态</delegate>'
    )
    parse_ok = parse_sample == ("order_service", "查询订单 3000001 的履约状态")
    for row in rows:
        row["ok"] = bool(row["registered"] and row["not_self"])

    ok_count = sum(1 for r in rows if r["ok"])
    return {
        "peer_valid_rate": round(ok_count / len(rows), 4) if rows else 0.0,
        "delegate_tag_parse_ok": parse_ok,
        "passed": ok_count + (1 if parse_ok else 0),
        "total": len(rows) + 1,
        "cases": rows,
    }


async def evaluate_agent_e2e(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Run real Supervisor streams in-process and calculate groundedness proxies."""
    from app.agents import supervisor
    from app.db import order_repo

    first = order_repo.search(limit=1)[0]
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    for case in cases:
        query = case.get("query") or case["query_template"].format(order_id=first["order_id"])
        must_contain = case.get("must_contain_template", "").format(order_id=first["order_id"])
        must_contain_any = case.get("must_contain_any", [])
        start = time.perf_counter()
        error = None
        events: list[dict[str, Any]] = []
        answer = ""
        intent = None
        error_events: list[dict[str, Any]] = []
        try:
            async for ev in supervisor.stream(
                query=query,
                session_id=f"eval_agent_{case['id']}_{now_id()}",
                role=case.get("role", "customer"),
                user_id=first["user_id"],
            ):
                events.append(ev)
                if ev.get("type") == "router":
                    intent = ev.get("intent")
                elif ev.get("type") == "answer":
                    answer = ev.get("content", "")
                elif ev.get("type") == "error":
                    error_events.append(ev)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        latency = (time.perf_counter() - start) * 1000

        tool_calls = [ev for ev in events if ev.get("type") == "tool_call"]
        agent_calls = [ev for ev in events if ev.get("type") == "agent_call"]
        expected_tool = case.get("expected_tool")
        expected_delegate = case.get("expected_delegate")

        intent_ok = not case.get("expected_intent") or intent == case.get("expected_intent")
        tool_ok = not expected_tool or any(ev.get("tool") == expected_tool for ev in tool_calls)
        delegate_ok = not expected_delegate or any(
            ev.get("target") == expected_delegate for ev in agent_calls
        )
        text_ok = True
        if must_contain:
            text_ok = must_contain in answer
        if must_contain_any:
            text_ok = any(token in answer for token in must_contain_any)

        runtime_ok = bool(not error and not error_events and answer)
        grounded_ok = bool(intent_ok and tool_ok and delegate_ok and text_ok)
        ok = bool(runtime_ok and grounded_ok)
        rows.append({
            "id": case["id"],
            "ok": ok,
            "runtime_ok": runtime_ok,
            "grounded_ok": grounded_ok,
            "query": query,
            "intent": intent,
            "intent_ok": intent_ok,
            "tool_ok": tool_ok,
            "delegate_ok": delegate_ok,
            "text_ok": text_ok,
            "tool_calls": [{"agent": e.get("agent"), "tool": e.get("tool")} for e in tool_calls],
            "agent_calls": [{"agent": e.get("agent"), "target": e.get("target")} for e in agent_calls],
            "event_count": len(events),
            "answer_chars": len(answer),
            "answer_preview": answer[:300],
            "latency_ms": round(latency, 2),
            "error": error,
            "error_events": error_events,
        })
        latencies.append(latency)

    ok_count = sum(1 for r in rows if r["ok"])
    runtime_ok_count = sum(1 for r in rows if r["runtime_ok"])
    completed_rows = [r for r in rows if r["runtime_ok"]]
    grounded_ok_count = sum(1 for r in completed_rows if r["grounded_ok"])
    tool_ok_count = sum(1 for r in rows if r["tool_ok"])
    delegate_expected = [r for r in rows if any(c["id"] == r["id"] and c.get("expected_delegate") for c in cases)]
    delegate_ok_count = sum(1 for r in delegate_expected if r["delegate_ok"])
    runtime_success_rate = round(runtime_ok_count / len(rows), 4) if rows else 0.0
    grounded_rate = round(grounded_ok_count / len(completed_rows), 4) if completed_rows else 0.0
    return {
        "runtime_success_rate": runtime_success_rate,
        "grounded_answer_proxy": grounded_rate,
        "hallucination_proxy_rate": round(1 - grounded_rate, 4) if completed_rows else None,
        "tool_call_success_rate": round(tool_ok_count / len(rows), 4) if rows else 0.0,
        "a2a_delegate_success_rate": (
            round(delegate_ok_count / len(delegate_expected), 4) if delegate_expected else None
        ),
        "passed": ok_count,
        "runtime_passed": runtime_ok_count,
        "grounded_passed": grounded_ok_count,
        "grounded_total": len(completed_rows),
        "total": len(rows),
        "latency": summarize_latency(latencies),
        "cases": rows,
    }


async def evaluate_e2e(cases: list[dict[str, Any]], api_base: str) -> dict[str, Any]:
    import httpx

    from app.db import order_repo

    first = order_repo.search(limit=1)[0]
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    async with httpx.AsyncClient(timeout=120) as client:
        for case in cases:
            query = case.get("query") or case["query_template"].format(order_id=first["order_id"])
            must_contain = case.get("must_contain_template", "").format(order_id=first["order_id"])
            must_contain_any = case.get("must_contain_any", [])
            payload = {
                "session_id": f"eval_{case['id']}_{now_id()}",
                "query": query,
                "role": case.get("role", "customer"),
                "user_id": first["user_id"],
            }
            start = time.perf_counter()
            error = None
            data: dict[str, Any] = {}
            try:
                resp = await client.post(f"{api_base.rstrip('/')}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
            latency = (time.perf_counter() - start) * 1000
            answer = data.get("answer", "")
            tool_calls = data.get("tool_calls", [])
            expected_tool = case.get("expected_tool")
            tool_ok = not expected_tool or any(t.get("tool") == expected_tool for t in tool_calls)
            text_ok = True
            if must_contain:
                text_ok = must_contain in answer
            if must_contain_any:
                text_ok = any(token in answer for token in must_contain_any)
            ok = bool(not error and tool_ok and text_ok)
            rows.append({
                "id": case["id"],
                "ok": ok,
                "query": query,
                "intent": data.get("intent"),
                "tool_ok": tool_ok,
                "text_ok": text_ok,
                "latency_ms": round(latency, 2),
                "error": error,
            })
            latencies.append(latency)

    ok_count = sum(1 for r in rows if r["ok"])
    factual_rate = round(ok_count / len(rows), 4) if rows else 0.0
    return {
        "factual_consistency_proxy": factual_rate,
        "hallucination_proxy_rate": round(1 - factual_rate, 4),
        "passed": ok_count,
        "total": len(rows),
        "latency": summarize_latency(latencies),
        "cases": rows,
    }


def print_summary(report: dict[str, Any], top_k: int) -> None:
    print("\n=== SuperBiz Evaluation Summary ===")
    print(f"generated_at: {report['generated_at']}")
    router = report.get("router", {})
    if not router.get("skipped"):
        print(f"router_smoke_accuracy: {router.get('accuracy', 0):.2%} "
              f"({router.get('passed', 0)}/{router.get('total', 0)})")
    rag = report.get("rag", {})
    print(f"rag_strict_recall@{top_k}: {rag.get(f'recall@{top_k}', 0):.2%} "
          f"({rag.get('passed', 0)}/{rag.get('total', 0)})")
    print(f"rag_strict_precision@{top_k}: {rag.get(f'precision@{top_k}', 0):.2%}")
    print(f"rag_mrr: {rag.get('mrr', 0):.4f}")
    rag_negative = report.get("rag_negative", {})
    if rag_negative:
        print(f"rag_noise_rejection_rate: {rag_negative.get('noise_rejection_rate', 0):.2%} "
              f"({rag_negative.get('passed', 0)}/{rag_negative.get('total', 0)})")
    tools = report.get("tools", {})
    print(f"tool_success_rate: {tools.get('success_rate', 0):.2%} "
          f"({tools.get('passed', 0)}/{tools.get('total', 0)})")
    a2a = report.get("a2a_static", {})
    print(f"a2a_peer_valid_rate: {a2a.get('peer_valid_rate', 0):.2%} "
          f"({a2a.get('passed', 0)}/{a2a.get('total', 0)})")
    if "agent_e2e" in report:
        agent_e2e = report["agent_e2e"]
        print(f"agent_e2e_runtime_success_rate: "
              f"{agent_e2e.get('runtime_success_rate', 0):.2%} "
              f"({agent_e2e.get('runtime_passed', 0)}/{agent_e2e.get('total', 0)})")
        print(f"agent_e2e_grounded_proxy: "
              f"{agent_e2e.get('grounded_answer_proxy', 0):.2%} "
              f"({agent_e2e.get('grounded_passed', 0)}/{agent_e2e.get('grounded_total', 0)})")
        if agent_e2e.get("a2a_delegate_success_rate") is not None:
            print(f"agent_e2e_a2a_delegate_success_rate: "
                  f"{agent_e2e.get('a2a_delegate_success_rate', 0):.2%}")
        hallucination_rate = agent_e2e.get("hallucination_proxy_rate")
        if hallucination_rate is not None:
            print(f"agent_e2e_hallucination_proxy_rate: {hallucination_rate:.2%}")
    if "e2e" in report:
        e2e = report["e2e"]
        print(f"e2e_factual_consistency_proxy: "
              f"{e2e.get('factual_consistency_proxy', 0):.2%} "
              f"({e2e.get('passed', 0)}/{e2e.get('total', 0)})")
        print(f"e2e_hallucination_proxy_rate: "
              f"{e2e.get('hallucination_proxy_rate', 0):.2%}")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SuperBiz metrics")
    parser.add_argument("--cases", default=str(PROJECT_ROOT / "scripts" / "eval_cases.json"))
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--router-mode", choices=["fallback", "llm", "skip"], default="fallback")
    parser.add_argument("--compare-sqlite", action="store_true", help="Compare LIKE and FTS5 on identical evidence cases")
    parser.add_argument("--with-agent-e2e", action="store_true",
                        help="Run real in-process Supervisor streams; requires LLM access")
    parser.add_argument("--with-e2e", action="store_true",
                        help="Call a running FastAPI service for E2E factuality checks")
    parser.add_argument("--api-base", default="http://127.0.0.1:9900")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    init_runtime()
    cases = load_cases(Path(args.cases))

    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "top_k": args.top_k,
            "router_mode": args.router_mode,
            "with_agent_e2e": args.with_agent_e2e,
            "with_e2e": args.with_e2e,
            "api_base": args.api_base if args.with_e2e else None,
        },
    }
    report["router"] = await evaluate_router(cases.get("router", []), args.router_mode)
    report["rag"] = evaluate_rag(cases.get("rag", []), top_k=args.top_k)
    report["rag_negative"] = evaluate_rag_negative(cases.get("rag_negative", []), top_k=args.top_k)
    if args.compare_sqlite:
        from app.services.rag_service import rag_service
        if not rag_service.has_fts:
            parser.error("--compare-sqlite requires SQLite FTS5 support")
        comparison = {}
        for label, search in [("like", rag_service._sqlite_search), ("bm25", rag_service.search_sqlite)]:
            metrics = evaluate_rag(cases["rag"], args.top_k, search=search)
            comparison[label] = {
                "positive": metrics,
                "negative": evaluate_rag_negative(cases["rag_negative"], args.top_k, search=search),
            }
            print(f"{label}: {metrics['passed']}/{metrics['total']} · MRR {metrics['mrr']}")
        report["sqlite_comparison"] = comparison
    report["tools"] = evaluate_tools()
    report["a2a_static"] = evaluate_a2a_static()
    if args.with_agent_e2e:
        report["agent_e2e"] = await evaluate_agent_e2e(cases.get("agent_e2e", []))
    if args.with_e2e:
        report["e2e"] = await evaluate_e2e(cases.get("e2e", []), args.api_base)

    output = Path(args.output) if args.output else PROJECT_ROOT / "reports" / f"eval_metrics_{now_id()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(report, args.top_k)
    print(f"report_file: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
