"""A2A Peer Directory — 提供 Agent 名 → 实例的查找服务

设计要点：
- 延迟注册：避免和 BaseAgent 的循环导入
- 描述生成：给 LLM 看的对端能力清单
"""

from __future__ import annotations

from typing import Any

_REGISTRY: dict[str, Any] = {}
_DESCRIPTIONS: dict[str, str] = {}


def register(agent: Any, description: str = "") -> None:
    _REGISTRY[agent.name] = agent
    _DESCRIPTIONS[agent.name] = description or agent.description


def get(name: str):
    return _REGISTRY.get(name)


def describe(names: list[str]) -> str:
    """生成给 LLM prompt 的对端能力描述。"""
    lines: list[str] = []
    for n in names:
        desc = _DESCRIPTIONS.get(n)
        if desc:
            lines.append(f"- `{n}`: {desc}")
    return "\n".join(lines)
