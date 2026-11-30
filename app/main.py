"""SuperBiz Multi-Agent 应用入口"""

import os

from app.config import config

# 在导入 LangChain 前设置环境变量
os.environ["DASHSCOPE_API_KEY"] = config.dashscope_api_key or ""
os.environ["DASHSCOPE_API_BASE"] = config.dashscope_api_base

from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from loguru import logger  # noqa: E402

from app.api import chat, csr, customer, health, knowledge, merchant, returns  # noqa: E402
from app.core.milvus_client import milvus_manager  # noqa: E402
from app.db import init_database  # noqa: E402
from app.services.returns import CaseError  # noqa: E402
from app.utils.logger import setup_logger  # noqa: E402,F401


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.services.telemetry import configure
    configure()
    access_host = "127.0.0.1" if config.host in ("0.0.0.0", "::") else config.host
    base_url = f"http://{access_host}:{config.port}"
    logger.info("=" * 60)
    logger.info(f"{config.app_name} v{config.app_version} 启动中")
    logger.info(f"监听地址: {config.host}:{config.port}")
    logger.info(f"  顾客端 → {base_url}/")
    logger.info(f"  商家端 → {base_url}/admin")
    logger.info(f"  接口文档 → {base_url}/docs")

    if config.commerce_url:
        init_database(seed_if_empty=False)
        logger.info("Java 负责业务数据，SQLite 保存访问凭证与工作流断点")
        yield
        return

    logger.info("初始化本地演示数据库")
    init_database(seed_if_empty=True)

    logger.info("连接 Milvus（如未启用会自动降级）")
    milvus_manager.connect()

    # 索引商品描述 + 默认客服手册 + 营销文案 + 客服历史对话（离线可用，不需要 Milvus）
    try:
        from app.services.product_indexer import (
            index_default_chat_history,
            index_default_marketing_copy,
            index_default_service_manual,
            index_product_descriptions,
        )
        index_product_descriptions()
        index_default_service_manual()
        index_default_marketing_copy()
        index_default_chat_history()
    except Exception as e:
        logger.warning(f"index init failed: {e}")

    # 演示客服会话种子数据
    try:
        from app.services.csr_service import csr_service
        csr_service.seed_demo_if_empty()
    except Exception as e:
        logger.warning(f"csr seed failed: {e}")

    logger.info("=" * 60)
    yield
    milvus_manager.close()


app = FastAPI(
    title=config.app_name,
    version=config.app_version,
    description="SuperBiz Multi-Agent 电商运营与客服系统 — C 端顾客 + B 端商家双视角",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

@app.exception_handler(CaseError)
async def return_error(request, exc: CaseError):
    headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else {}
    return JSONResponse({"detail": str(exc)}, status_code=exc.status, headers=headers)


@app.get("/returns", include_in_schema=False)
async def returns_workspace():
    return FileResponse("static/returns.html")


@app.middleware("http")
async def scope_commerce_deployment(request, call_next):
    if config.commerce_url:
        path = request.url.path
        if path in {"/", "/admin"}:
            return FileResponse("static/returns.html")
        if path.startswith("/api/") and not path.startswith("/api/returns/"):
            return JSONResponse({"detail":"请通过已认证的商务工作台访问"},status_code=404)
    return await call_next(request)


app.include_router(returns.router, prefix="/api", tags=["售后工单"])
app.include_router(health.router, tags=["健康检查"])
app.include_router(chat.router, prefix="/api", tags=["统一 Agent 对话"])
app.include_router(customer.router, prefix="/api", tags=["C 端顾客"])
app.include_router(merchant.router, prefix="/api", tags=["B 端商家"])
app.include_router(csr.router, prefix="/api", tags=["B 端客服工作台"])
app.include_router(knowledge.router, prefix="/api", tags=["知识库"])

STATIC_DIR = "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/admin", include_in_schema=False)
async def admin():
    return FileResponse(os.path.join(STATIC_DIR, "admin.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=config.host, port=config.port, reload=config.debug)
