"""
role_id/llm_adapters/base.py — LLM 适配器 Protocol

所有 LLM 适配器实现此接口，classifier 通过接口调用，不依赖具体实现。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMAdapter(Protocol):
    """通用 LLM 适配器接口。"""

    adapter_name: str

    def chat(self, system: str, user: str, **kwargs) -> str:
        """发送 system + user 消息，返回模型文本回复。"""
        ...
