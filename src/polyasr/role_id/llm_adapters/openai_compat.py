"""
role_id/llm_adapters/openai_compat.py — OpenAI 兼容 API 适配器

支持所有实现 OpenAI Chat Completions 接口的服务：
  - DeepSeek 官方 API
  - 阿里云 DashScope（Qwen 系列 / 阿里云托管 DeepSeek）
  - ppinfra 聚合 API
  - 任意自定义 base_url

预设名称（通过 OpenAICompatAdapter.from_preset("name") 创建）：
  deepseek        — api.deepseek.com, 模型 deepseek-chat
  qwen            — DashScope，模型 qwen-plus
  aliyun_deepseek — DashScope，模型 deepseek-chat（阿里云托管）
  ppinfra         — api.ppinfra.com，模型 deepseek/deepseek-v3-0324

用法：
    from polyasr.role_id.llm_adapters.openai_compat import OpenAICompatAdapter
    adapter = OpenAICompatAdapter.from_preset("deepseek")
    text = adapter.chat(system="...", user="...")
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# 预设配置                                                              #
# ------------------------------------------------------------------ #

_PRESETS: dict[str, dict] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
        "temperature": 0.1,
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "model": "qwen-plus",
        "temperature": 0.1,
    },
    "aliyun_deepseek": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DEEPSEEK_API_KEY_ALIYUN",
        "model": "deepseek-chat",
        "temperature": 0.1,
    },
    "ppinfra": {
        "base_url": "https://api.ppinfra.com/v3/openai",
        "api_key_env": "DEEPSEEK_API_KEY_PPINFRA",
        "model": "deepseek/deepseek-v3-0324",
        "temperature": 0.1,
    },
    # deepseek-reasoner 不支持 json_object 格式，response_json 必须为 False
    "deepseek_reasoner": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-reasoner",
        "temperature": 0.6,
        "response_json": False,
    },
}


@dataclass
class OpenAICompatAdapter:
    """OpenAI 兼容 API 适配器。"""

    adapter_name: str
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.1
    response_json: bool = True        # 是否使用 json_object 格式
    extra_kwargs: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # 工厂方法                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_preset(cls, name: str) -> "OpenAICompatAdapter":
        """从内置预设创建适配器。"""
        cfg = _PRESETS.get(name.lower())
        if cfg is None:
            raise ValueError(f"未知预设: {name!r}，可选: {list(_PRESETS)}")
        api_key = os.environ.get(cfg["api_key_env"], "")
        if not api_key:
            logger.warning("环境变量 %s 未设置", cfg["api_key_env"])
        return cls(
            adapter_name=name,
            base_url=cfg["base_url"],
            api_key=api_key,
            model=cfg["model"],
            temperature=cfg.get("temperature", 0.1),
            response_json=cfg.get("response_json", True),
        )

    @classmethod
    def from_settings(cls) -> "OpenAICompatAdapter":
        """从 polyasr.config.settings 读取 deepseek 配置创建适配器（默认）。"""
        from polyasr.config.settings import get_settings
        s = get_settings().deepseek
        return cls(
            adapter_name="deepseek",
            base_url=s.base_url,
            api_key=s.api_key,
            model=s.model,
            temperature=s.temperature,
        )

    # ------------------------------------------------------------------ #
    # 接口实现                                                              #
    # ------------------------------------------------------------------ #

    def chat(self, system: str, user: str, **kwargs) -> str:
        """发送 system + user 消息，返回模型文本回复。"""
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        call_kwargs: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": kwargs.get("temperature", self.temperature),
        }
        if self.response_json:
            call_kwargs["response_format"] = {"type": "json_object"}
        call_kwargs.update(self.extra_kwargs)
        call_kwargs.update({k: v for k, v in kwargs.items() if k != "temperature"})

        completion = client.chat.completions.create(**call_kwargs)
        return completion.choices[0].message.content or ""
