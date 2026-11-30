"""LLM 工厂 — DashScope OpenAI 兼容模式"""

from langchain_openai import ChatOpenAI

from app.config import config


def make_llm(
    temperature: float = 0.3,
    streaming: bool = False,
    model: str | None = None,
    timeout: int = 60,
    max_retries: int = 2,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or config.dashscope_model,
        temperature=temperature,
        streaming=streaming,
        base_url=config.dashscope_api_base,
        api_key=config.dashscope_api_key,
        timeout=timeout,
        max_retries=max_retries,
    )
