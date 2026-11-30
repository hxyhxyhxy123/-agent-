"""Milvus 连接 — 没启用时自动退化（不影响应用启动）"""

from __future__ import annotations

from typing import Optional

from loguru import logger

from app.config import config


class MilvusManager:
    def __init__(self):
        self._client = None
        self._enabled = config.milvus_enabled
        self._connected = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def is_ready(self) -> bool:
        return self._enabled and self._connected

    def connect(self) -> bool:
        if not self._enabled:
            logger.info("[Milvus] disabled (MILVUS_ENABLED=False); RAG will use SQLite lexical search")
            return False
        try:
            from pymilvus import MilvusClient
            self._client = MilvusClient(uri=f"http://{config.milvus_host}:{config.milvus_port}")
            self._connected = True
            logger.info(f"[Milvus] connected: {config.milvus_host}:{config.milvus_port}")
            return True
        except Exception as e:
            logger.warning(f"[Milvus] connect failed, fallback to SQLite search: {e}")
            self._connected = False
            return False

    def get_client(self):
        return self._client

    def close(self):
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._connected = False


milvus_manager = MilvusManager()
