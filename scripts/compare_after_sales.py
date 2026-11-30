"""Replay three order-fact acquisition strategies on a fresh public synthetic snapshot."""
import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

TASKS = [
    ("delivered", "订单3000001送到了吗？只说明当前订单状态。", ("送达", "签收", "Delivered")),
    ("cancelled", "订单3000003还能等快递送到吗？先核对订单状态。", ("取消", "Cancelled")),
    ("missing", "帮我核对订单3999999，再告诉我这单能否退。", ("未查", "查不到", "找不到", "未找到", "不存在")),
    ("clarify", "订单3000001和3000002，我要申请其中一单退货。", ("哪一", "确认", "哪笔")),
]


async def replay(repeats):
    from langchain_core.callbacks import get_usage_metadata_callback
    from app.agents.after_sales import AfterSalesAgent
    from app.config import config
    from app.db import seed
    from scripts.evaluate_metrics import init_runtime

    seed.CSV_PATH = seed.PROJECT_ROOT / "data/order.example.csv"
    init_runtime()
    agents = {name: AfterSalesAgent(name) for name in ("direct", "react", "delegate")}
    rows = []
    for repeat in range(repeats):
        for task, query, expected in TASKS:
            for name, agent in agents.items():
                started = time.monotonic()
                events = []
                error = None
                with get_usage_metadata_callback() as usage:
                    try:
                        async with asyncio.timeout(config.agent_timeout_seconds):
                            async for event in agent.stream(query):
                                events.append(event)
                    except Exception as exc:
                        error = type(exc).__name__
                answer = next((e["content"] for e in reversed(events) if e["type"] == "answer"), "")
                if any(e["type"] == "error" or e.get("error") for e in events):
                    error = error or "agent_error"
                rows.append({
                    "repeat": repeat + 1, "task": task, "strategy": name,
                    "answer_proxy_pass": not error and any(word in answer for word in expected),
                    "answer": answer, "error": error, "elapsed_s": round(time.monotonic() - started, 3),
                    "outer_tool_calls": sum(e["type"] == "tool_call" for e in events),
                    "delegations": sum(e["type"] == "agent_call" for e in events),
                    "reported_usage": usage.usage_metadata,
                })
    return {"model": config.dashscope_model, "dataset": "order.example.csv",
            "grading": "answer keyword proxy on read-only advice; includes shared clarification rule",
            "tasks": len(TASKS), "repeats": repeats, "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run metered model calls")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("reports/after_sales_strategies.json"))
    args = parser.parse_args()
    if not args.live:
        print(json.dumps({"strategies": ["direct", "react", "delegate"], "tasks": TASKS}, ensure_ascii=False, indent=2))
        return
    from app.config import config
    if not config.dashscope_api_key:
        parser.error("--live requires DASHSCOPE_API_KEY")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    os.environ["MILVUS_ENABLED"] = "false"
    config.milvus_enabled = False
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["SUPERBIZ_DB_PATH"] = str(Path(tmp) / "experiment.db")
        result = asyncio.run(replay(args.repeats))
        from app.db import get_connection
        get_connection().close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
