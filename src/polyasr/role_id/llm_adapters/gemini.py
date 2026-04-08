"""
role_id/llm_adapters/gemini.py — Google Gemini 适配器

使用 google-generativeai 库调用 Gemini 系列模型。

环境变量：
  GEMINI_API_KEY   — Google AI Studio API Key
  GEMINI_MODEL     — 模型名称，默认 gemini-2.0-flash

用法：
    from polyasr.role_id.llm_adapters.gemini import GeminiAdapter
    adapter = GeminiAdapter()
    text = adapter.chat(system="...", user="...")
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gemini-2.0-flash"


class GeminiAdapter:
    """Google Gemini 适配器。"""

    adapter_name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> None:
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._model = model or os.environ.get("GEMINI_MODEL", _DEFAULT_MODEL)
        self._temperature = temperature
        if not self._api_key:
            logger.warning("环境变量 GEMINI_API_KEY 未设置")

    def chat(self, system: str, user: str, **kwargs) -> str:
        """发送 system + user 消息，返回模型文本回复。"""
        import google.generativeai as genai
        genai.configure(api_key=self._api_key)

        gen_config = genai.GenerationConfig(
            temperature=kwargs.get("temperature", self._temperature),
            response_mime_type="application/json",
        )
        model = genai.GenerativeModel(
            model_name=self._model,
            generation_config=gen_config,
            system_instruction=system,
        )
        response = model.generate_content(user)
        return response.text or ""
