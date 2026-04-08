"""
role_id/llm_adapters/claude.py — Anthropic Claude 适配器

使用 anthropic SDK 调用 Claude 系列模型。

环境变量：
  ANTHROPIC_API_KEY  — Anthropic API Key
  CLAUDE_MODEL       — 模型名称，默认 claude-sonnet-4-6

注意：Anthropic Messages API 与 OpenAI 不同：
  - system 作为顶级参数传入，不放在 messages 列表中
  - 响应体为 response.content[0].text

用法：
    from polyasr.role_id.llm_adapters.claude import ClaudeAdapter
    adapter = ClaudeAdapter()
    text = adapter.chat(system="...", user="...")
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "claude-sonnet-4-6"
_DEFAULT_MAX_TOKENS = 1024


class ClaudeAdapter:
    """Anthropic Claude 适配器。"""

    adapter_name = "claude"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
    ) -> None:
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._model = model or os.environ.get("CLAUDE_MODEL", _DEFAULT_MODEL)
        self._temperature = temperature
        self._max_tokens = max_tokens
        if not self._api_key:
            logger.warning("环境变量 ANTHROPIC_API_KEY 未设置")

    def chat(self, system: str, user: str, **kwargs) -> str:
        """发送 system + user 消息，返回模型文本回复。"""
        import anthropic
        client = anthropic.Anthropic(api_key=self._api_key)
        message = client.messages.create(
            model=self._model,
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
            temperature=kwargs.get("temperature", self._temperature),
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return message.content[0].text
