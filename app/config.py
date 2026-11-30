"""统一配置"""

from typing import Literal
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore",
    )

    app_name: str = "SuperBizAgent"
    app_version: str = "3.0.0"
    debug: bool = False
    host: str = "127.0.0.1"  # 本地开发用 127.0.0.1；如需局域网访问改为 0.0.0.0
    port: int = 9900

    # LLM
    dashscope_api_key: str = ""
    dashscope_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    dashscope_model: str = "qwen-max"
    dashscope_embedding_model: str = "text-embedding-v4"

    order_import_limit: int = Field(5000, ge=0, description="启动导入上限，0 表示全量")
    commerce_url: str = ""
    superbiz_jwt_secret: SecretStr = SecretStr("")
    after_sales_strategy: Literal["delegate", "direct", "react"] = "delegate"
    agent_timeout_seconds: float = Field(120.0, gt=0)

    # Milvus / RAG
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_enabled: bool = False
    rag_top_k: int = 4
    embedding_dim: int = 1024

    # ---- 分层记忆 (Layered Memory) ----
    # L1 工作记忆：进入 LLM 的最近原文对话，按 token 预算 + 轮数双重约束
    memory_l1_token_budget: int = 1500      # L1 原文上下文的 token 预算
    memory_l1_max_turns: int = 8            # L1 最多保留的对话消息条数上限
    memory_recent_raw_keep: int = 4         # 触发压缩时至少保留最近 N 条原文不被摘要
    # L2 会话摘要：超出 L1 预算的旧对话滚动压缩成摘要
    memory_summary_enabled: bool = True     # 关掉则退化为纯截断（无 LLM 依赖）
    memory_summary_model: str = ""          # 留空则用 dashscope_model；可指定更便宜的小模型
    memory_summary_max_tokens: int = 400    # 摘要本身的 token 上限
    memory_summary_trigger_tokens: int = 1500  # L1 累计超过该 token 数触发压缩
    # L3 长期记忆：跨会话的用户画像 / 持久事实（按 user_id 存）
    memory_l3_enabled: bool = True
    memory_l3_token_budget: int = 300       # 注入上下文的 L3 画像 token 上限
    # 物理上限：单会话保留的原始消息条数（防止行表无限增长）
    memory_max_stored_messages: int = 200
    # token 计数模型（tiktoken 编码名）；qwen 无官方编码，用 cl100k_base 近似
    token_encoding: str = "cl100k_base"


config = Settings()
