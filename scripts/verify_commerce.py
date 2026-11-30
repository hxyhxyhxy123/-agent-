"""Check a running Java service, embedded LangGraph gateway and native MCP with public fixtures.

Use an empty disposable commerce database for the first run. Set COMMERCE_URL and SUPERBIZ_JWT_SECRET.
"""

import asyncio
import json
import os
from pathlib import Path
from time import time
from unittest.mock import patch
from uuid import uuid4

import httpx
import jwt
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from app.config import config
from app.main import app
from app.services import commerce_gateway
from app.services.returns import CaseError, issue_token


def signed(subject, role):
    now = int(time())
    return {
        "Authorization": "Bearer "
        + jwt.encode(
            {
                "sub": subject,
                "role": role,
                "iat": now,
                "exp": now + 120,
                "iss": "superbiz-gateway",
                "aud": "superbiz-commerce",
            },
            config.superbiz_jwt_secret.get_secret_value(),
            algorithm="HS256",
        )
    }


async def check_mcp(base, headers):
    async with httpx.AsyncClient(headers=headers) as client:
        async with streamable_http_client(base + "/mcp", http_client=client) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                names = {t.name for t in tools}
                assert {
                    "checkInventory",
                    "searchProducts",
                    "getOrder",
                    "checkRefundEligibility",
                    "createRefundRequest",
                } <= names, names
                stock = await session.call_tool("checkInventory", {"productId": "DEMO001"})
                assert not stock.isError and "available" in str(stock.content), stock
                own = await session.call_tool("getOrder", {"orderId": "3000001"})
                other = await session.call_tool("getOrder", {"orderId": "3000002"})
                assert not own.isError and "Delivered" in str(own.content), own
                assert other.isError, other
                policy = await session.call_tool("checkRefundEligibility", {"orderId": "3000001"})
                assert not policy.isError and "eligible" in str(policy.content), policy
                denied = await session.call_tool(
                    "createRefundRequest",
                    {"orderId": "3000002", "reason": "quality", "requestId": str(uuid4())},
                )
                assert denied.isError, denied
                return sorted(names)


def main():
    if not config.commerce_url:
        raise SystemExit("COMMERCE_URL is required")
    base = config.commerce_url.rstrip("/")
    buyer = signed("103018", "customer")
    staff = signed("support-1", "reviewer")
    api = base + "/api/v1"
    assert httpx.get(api + "/orders/3000001").status_code == 401
    assert httpx.get(api + "/orders/3000002", headers=buyer).status_code == 404
    assert httpx.get(api + "/orders/3000001", headers=buyer).json()["order_status"] == "Delivered"
    assert httpx.get(api + "/analytics/sales", headers=buyer).status_code == 403
    sales = httpx.get(api + "/analytics/sales", headers=staff).json()
    assert sum(r["orders_count"] for r in sales["rows"]) == 6, sales
    tools = asyncio.run(check_mcp(base, buyer))
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer " + issue_token("103018", "customer")}
        review = {"Authorization": "Bearer " + issue_token("support-1", "reviewer")}
        runtime_results = {}
        if os.getenv("COMMERCE_FIXTURE_COMPARISON") == "1":
            from time import perf_counter

            for runtime in ("python", "java"):
                tests = []
                for order, expected in [("3000001", "Delivered"), ("3000002", "unavailable")]:
                    start = perf_counter()
                    answer = client.post(
                        "/api/returns/assistant",
                        headers=headers,
                        json={"runtime": runtime, "question": f"查询订单 {order} 的状态"},
                    ).json()
                    assert expected in answer.get("answer", ""), (runtime, order, answer)
                    tests.append(
                        {
                            "order": order,
                            "expected": expected,
                            "latency_ms": round((perf_counter() - start) * 1000),
                        }
                    )
                runtime_results[runtime] = tests
        task = str(uuid4())
        body = {"task_id": task, "order_id": "3000001", "reason": "quality"}

        def lose_response(actor, method, path, **kwargs):
            response = real_call(actor, method, path, **kwargs)
            if (method, path) == ("POST", "refunds"):
                raise CaseError(503, "模拟 Java 提交后网关未收到回执")
            return response

        real_call = commerce_gateway.call
        with patch.object(commerce_gateway, "call", lose_response):
            first = client.post("/api/returns/cases", headers=headers, json=body)
        assert first.status_code == 503, first.text
        track = f"/api/returns/tasks/{task}/trajectory"
        assert client.get(track, headers=headers).json()["phase"] == "eligible"
        result = client.post("/api/returns/cases", headers=headers, json=body)
        assert result.status_code == 200, result.text
        assert client.get(track, headers=headers).json()["phase"] == "prepared"
        assert client.get(track, headers=review).status_code == 404
        case = result.json()
        assert case["trace_id"] != "0" * 32
        run = case["run_id"]
        assert client.post("/api/returns/cases", headers=headers, json=body).json()["run_id"] == run
        conflict = client.post(
            "/api/returns/cases", headers=headers, json={**body, "reason": "unwanted"}
        )
        assert conflict.status_code == 409
        assert client.post(f"/api/returns/cases/{run}/confirm", headers=headers).json()[
            "status"
        ] in ("submitted", "approved")
        final = client.post(
            f"/api/returns/cases/{run}/review", headers=review, json={"decision": "approved"}
        ).json()
        assert final["status"] == "approved", final
        assert [e["stage"] for e in final["events"]] == [
            "order_verified",
            "draft",
            "submitted",
            "approved",
        ]
        conflict = httpx.post(
            api + "/refunds",
            headers={**buyer, "Idempotency-Key": task},
            json={"order_id": "3000006", "reason": "quality"},
        )
        assert conflict.status_code == 409, conflict.text
    result = {
        "backend": base,
        "runtime_fixture_comparison": runtime_results,
        "synthetic_orders": 6,
        "mcp_tools": tools,
        "final_state": final["status"],
        "recovered_after_commit": True,
        "event_count": len(final["events"]),
        "task_id": task,
        "trace_id": case["trace_id"],
    }
    path = Path("reports/commerce-integration.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
