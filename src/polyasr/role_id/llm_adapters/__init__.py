"""
role_id/llm_adapters/__init__.py — LLM 适配器注册表

用法：
    from polyasr.role_id.llm_adapters import get_llm_adapter
    adapter = get_llm_adapter("deepseek")           # 使用 DeepSeek（默认）
    adapter = get_llm_adapter("qwen")               # 使用 Qwen
    adapter = get_llm_adapter("gemini")             # 使用 Gemini
    adapter = get_llm_adapter("claude")             # 使用 Claude
    adapter = get_llm_adapter("ppinfra")            # 使用 ppinfra
"""
from __future__ import annotations

from polyasr.role_id.llm_adapters.base import LLMAdapter
from polyasr.role_id.llm_adapters.openai_compat import OpenAICompatAdapter
from polyasr.role_id.llm_adapters.gemini import GeminiAdapter
from polyasr.role_id.llm_adapters.claude import ClaudeAdapter

# OpenAI 兼容系列通过 from_preset 创建
_OPENAI_PRESETS = {"deepseek", "qwen", "aliyun_deepseek", "ppinfra", "deepseek_reasoner"}
_NATIVE_ADAPTERS = {"gemini", "claude"}


def get_llm_adapter(name: str = "deepseek") -> LLMAdapter:
    """工厂函数：根据名称返回对应的 LLM 适配器实例。

    支持的名称：
      deepseek          — DeepSeek 官方 API
      deepseek_reasoner — DeepSeek R1 推理模型（不支持 json_object）
      qwen              — 阿里云 DashScope Qwen
      aliyun_deepseek   — 阿里云 DashScope 托管 DeepSeek
      ppinfra           — ppinfra 聚合 API
      gemini            — Google Gemini
      claude            — Anthropic Claude
    """
    n = name.lower()
    if n == "gemini":
        return GeminiAdapter()
    if n == "claude":
        return ClaudeAdapter()
    if n in _OPENAI_PRESETS:
        return OpenAICompatAdapter.from_preset(n)
    try:
        return OpenAICompatAdapter.from_preset(n)
    except ValueError:
        raise ValueError(
            f"未知 LLM 适配器: {name!r}，"
            f"可选: {sorted(_OPENAI_PRESETS | _NATIVE_ADAPTERS)}"
        )


__all__ = [
    "LLMAdapter",
    "OpenAICompatAdapter",
    "GeminiAdapter",
    "ClaudeAdapter",
    "get_llm_adapter",
]
