"""Token 计数工具 — 统一所有上下文/记忆的 token 预算口径。

设计要点（企业级）：
- 懒加载并缓存 tiktoken 编码器，避免每次调用的初始化开销。
- tiktoken 不可用 / 编码名非法时，自动降级为「字符启发式」估算，保证
  整个记忆系统在任何环境（CI、离线、最小依赖）下都能运行，永不抛错。
- qwen / DashScope 无官方公开编码，这里用 cl100k_base 作近似；统计用途
  （预算裁剪）对绝对精度不敏感，量级一致即可。
"""

from __future__ import annotations

import threading
from typing import Any

from loguru import logger

from app.config import config

# 字符级降级时的经验系数：
# 中文 ≈ 1 token/字，英文 ≈ 1 token/4 字符。混合文本取折中。
_CJK_PER_TOKEN = 1.0
_LATIN_CHARS_PER_TOKEN = 4.0


class TokenCounter:
    """线程安全的懒加载 token 计数器。"""

    def __init__(self, encoding_name: str | None = None):
        self._encoding_name = encoding_name or config.token_encoding
        self._encoder: Any = None
        self._tried = False
        self._lock = threading.Lock()

    def _get_encoder(self) -> Any:
        if self._tried:
            return self._encoder
        with self._lock:
            if self._tried:
                return self._encoder
            self._tried = True
            try:
                import tiktoken

                self._encoder = tiktoken.get_encoding(self._encoding_name)
                logger.info(f"[TokenCounter] using tiktoken/{self._encoding_name}")
            except Exception as e:  # tiktoken 缺失 / 编码非法 / 离线下载失败
                self._encoder = None
                logger.warning(
                    f"[TokenCounter] tiktoken unavailable ({e}); "
                    f"falling back to heuristic char estimate"
                )
        return self._encoder

    def count(self, text: str | None) -> int:
        """返回文本的 token 数。空文本返回 0；永不抛错。"""
        if not text:
            return 0
        enc = self._get_encoder()
        if enc is not None:
            try:
                return len(enc.encode(text))
            except Exception:
                pass  # 落到启发式
        return self._heuristic(text)

    @staticmethod
    def _heuristic(text: str) -> int:
        cjk = 0
        latin = 0
        for ch in text:
            if "一" <= ch <= "鿿":
                cjk += 1
            else:
                latin += 1
        est = cjk / _CJK_PER_TOKEN + latin / _LATIN_CHARS_PER_TOKEN
        return max(1, int(est + 0.5))

    def count_messages(self, messages: list[dict]) -> int:
        """统计一组 {role, content} 消息的总 token（含每条的角色/分隔开销近似）。"""
        total = 0
        for m in messages:
            # 每条消息 OpenAI 体系约有 ~4 token 的结构性开销
            total += 4 + self.count(m.get("content", ""))
        return total


# 进程内单例
token_counter = TokenCounter()
