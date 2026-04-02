"""
providers/__init__.py — 提供商注册表与工厂函数
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from polyasr.providers.base import ASRProvider, ASRResult, Utterance, ProviderError, ProviderTimeoutError
from polyasr.providers.volcano import VolcanoProvider
from polyasr.providers.xunfei import XunfeiProvider
from polyasr.providers.tencent import TencentProvider
from polyasr.providers.aliyun import AliyunProvider

if TYPE_CHECKING:
    from polyasr.config.settings import Settings

REGISTRY: dict[str, type] = {
    "volcano": VolcanoProvider,
    "xunfei": XunfeiProvider,
    "tencent": TencentProvider,
    "aliyun": AliyunProvider,
}


def get_provider(name: str, settings: "Settings | None" = None) -> ASRProvider:
    """按名称实例化提供商。"""
    cls = REGISTRY.get(name.lower())
    if cls is None:
        raise ValueError(f"未知提供商: {name!r}，可选值: {list(REGISTRY)}")
    if settings is None:
        from polyasr.config.settings import get_settings
        settings = get_settings()
    provider_settings = getattr(settings, name.lower(), None)
    return cls(provider_settings)


__all__ = [
    "ASRProvider", "ASRResult", "Utterance",
    "ProviderError", "ProviderTimeoutError",
    "VolcanoProvider", "XunfeiProvider", "TencentProvider", "AliyunProvider",
    "REGISTRY", "get_provider",
]
