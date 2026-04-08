"""
realtime/base.py — 实时 ASR Protocol 与数据模型

RealtimeProvider 是比 providers.ASRProvider 更简单的同步接口：
  - 不分 submit/poll，直接 transcribe() 返回结果
  - 支持 URL 和本地文件路径
  - 结果复用 ASRResult（保持与批量接口一致）
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from polyasr.providers.base import ASRResult

# RealtimeResult 即 ASRResult，统一数据模型
RealtimeResult = ASRResult


@runtime_checkable
class RealtimeProvider(Protocol):
    """实时 ASR 提供商协议（同步接口）。"""

    provider_name: str

    def transcribe(self, audio_url_or_path: str, **kwargs) -> RealtimeResult:
        """识别音频文件/URL，同步返回结果。"""
        ...
