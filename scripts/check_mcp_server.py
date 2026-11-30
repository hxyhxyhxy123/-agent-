"""Smoke-test the SuperBiz MCP server over stdio."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _content_text(result) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


async def main() -> int:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp.server"],
        cwd=str(PROJECT_ROOT),
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = sorted(tool.name for tool in tools.tools)
            required = {
                "get_order",
                "search_orders",
                "stats_overview",
                "category_analysis",
                "latest_weekly_report",
                "weekly_report_supporting_orders",
                "rag_search",
                "list_rag_collections",
            }
            missing = sorted(required - set(names))
            print(f"MCP tools ({len(names)}): {', '.join(names)}")
            if missing:
                print(f"Missing required tools: {', '.join(missing)}")
                return 1

            overview = await session.call_tool("stats_overview", {})
            overview_text = _content_text(overview)
            print("stats_overview preview:", overview_text[:200].replace("\n", " "))
            if "total_orders" not in overview_text:
                print("stats_overview did not return expected total_orders field")
                return 1

            rag = await session.call_tool(
                "rag_search",
                {
                    "collection": "customer_service_manual",
                    "query": "退款多久能到账",
                    "top_k": 2,
                },
            )
            rag_text = _content_text(rag)
            print("rag_search preview:", rag_text[:200].replace("\n", " "))
            if not any(token in rag_text for token in ("退款", "原路", "1-3", "3-7")):
                print("rag_search did not return expected refund evidence")
                return 1

    print("MCP smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

