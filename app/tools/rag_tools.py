"""RAG 工具 — 按 collection 分区检索"""

from __future__ import annotations

from langchain_core.tools import tool
from loguru import logger

from app.services.rag_service import rag_service


@tool
def search_product_descriptions(query: str, top_k: int = 4) -> str:
    """检索商品描述库（从订单数据抽取的商品文案）。
    用于：商品推荐、商品答疑、商品对比。"""
    logger.info(f"[tool] search_product_descriptions: {query}")
    hits = rag_service.search("product_descriptions", query, top_k=top_k)
    if not hits:
        return "未检索到相关商品描述。"
    return "\n\n".join([f"[{i+1}] {h['content']}" for i, h in enumerate(hits)])


@tool
def search_customer_service_manual(query: str, top_k: int = 4) -> str:
    """检索客服指导手册（退换货政策、售后流程、处理话术）。"""
    logger.info(f"[tool] search_customer_service_manual: {query}")
    hits = rag_service.search("customer_service_manual", query, top_k=top_k)
    if not hits:
        return "未在客服手册中查到相关内容。"
    return "\n\n".join([f"[{i+1}] {h['content']}" for i, h in enumerate(hits)])


@tool
def search_marketing_copy(query: str, top_k: int = 3) -> str:
    """检索营销推荐文案，用于生成个性化推荐理由。"""
    hits = rag_service.search("marketing_copy", query, top_k=top_k)
    if not hits:
        return "未找到相关营销文案。"
    return "\n\n".join([f"[{i+1}] {h['content']}" for i, h in enumerate(hits)])


@tool
def search_chat_history(query: str, top_k: int = 3) -> str:
    """检索历史聊天记录中相似的问题与处理方式。"""
    hits = rag_service.search("chat_history", query, top_k=top_k)
    if not hits:
        return "历史对话中无相似记录。"
    return "\n\n".join([f"[{i+1}] {h['content']}" for i, h in enumerate(hits)])


CUSTOMER_RAG_TOOLS = [search_customer_service_manual, search_product_descriptions]
RECOMMEND_RAG_TOOLS = [search_product_descriptions, search_marketing_copy]
