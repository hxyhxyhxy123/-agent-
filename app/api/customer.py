"""C 端 API — 订单浏览、推荐、用户 Demo 数据"""

from __future__ import annotations

from fastapi import APIRouter
from loguru import logger

from app.agents import recommend_agent
from app.db import order_repo

router = APIRouter()


# Demo 用户池（从真实 order.csv 抽取，挑订单较多的活跃用户）
DEMO_USERS = [
    {"user_id": "103018", "name": "赵女士", "tag": "3C+美妆+服装"},
    {"user_id": "154121", "name": "钱先生", "tag": "食品+美妆+服装"},
    {"user_id": "154245", "name": "孙女士", "tag": "服装+食品+美妆"},
    {"user_id": "191752", "name": "李先生", "tag": "3C+美妆+家居"},
    {"user_id": "101470", "name": "周女士", "tag": "食品+家居"},
]


@router.get("/customer/users")
async def list_demo_users():
    """提供前端身份切换下拉。"""
    items = []
    for u in DEMO_USERS:
        p = order_repo.user_profile(u["user_id"])
        items.append({
            **u,
            "total_orders": p.get("total_orders", 0) if p else 0,
            "total_spent": round(p.get("total_spent", 0), 2) if p else 0,
        })
    return {"items": items}


@router.get("/customer/{user_id}/orders")
async def my_orders(user_id: str, limit: int = 20):
    return {"items": order_repo.user_orders(user_id, limit=limit)}


@router.get("/customer/{user_id}/profile")
async def my_profile(user_id: str):
    p = order_repo.user_profile(user_id)
    if not p:
        return {"profile": None}
    return {"profile": p}


@router.post("/customer/{user_id}/recommend")
async def recommend(user_id: str, query: str = "推荐商品"):
    """同步触发推荐（一次性返回）— 前端首页进入时用"""
    logger.info(f"[customer] recommend user={user_id} q={query}")
    result = await recommend_agent.run(query=query, user_id=user_id)
    return result


@router.get("/customer/orders/{order_id}")
async def order_detail(order_id: str):
    o = order_repo.get(order_id)
    if not o:
        return {"order": None}
    return {"order": o}
