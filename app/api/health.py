"""健康检查"""

from fastapi import APIRouter

from app.config import config
from app.core.milvus_client import milvus_manager
from app.db import order_repo

router = APIRouter()


@router.get("/health")
async def health_check():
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
