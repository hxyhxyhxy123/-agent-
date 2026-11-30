"""健康检查"""

import sqlite3

import httpx

from fastapi import APIRouter, HTTPException

from app.config import config
from app.core.milvus_client import milvus_manager
from app.db import get_connection, order_repo
from app.services.rag_service import rag_service

router = APIRouter()


@router.get("/health")
async def health_check():
    if config.commerce_url:
        return {
            "service": config.app_name,
            "version": config.app_version,
            "mode": "commerce",
            "status": "alive",
        }
    return {
        "service": config.app_name,
        "version": config.app_version,
        "status": "healthy",
        "model": config.dashscope_model,
        "milvus": {
            "enabled": milvus_manager.enabled,
            "connected": milvus_manager.is_ready,
        },
        "data": {
            "total_orders": order_repo.count(),
        },
    }


@router.get("/ready")
def readiness():
    try:
        conn = get_connection()
        tables = (
            ("commerce_tasks", "commerce_steps", "return_credentials")
            if config.commerce_url
            else ("orders", "return_cases", "knowledge_chunks")
        )
        for table in tables:
            conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
    except sqlite3.Error as exc:
        raise HTTPException(503, "业务数据存储暂不可用") from exc
    if config.commerce_url:
        try:
            httpx.get(
                config.commerce_url.rstrip("/") + "/actuator/health", timeout=3
            ).raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Java 业务服务尚未就绪") from exc
        return {"ready": True, "commerce": "available"}
    return {
        "ready": True,
        "retrieval": "milvus"
        if milvus_manager.is_ready
        else ("sqlite_fts5" if rag_service.has_fts else "sqlite_like"),
    }
