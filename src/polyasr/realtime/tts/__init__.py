"""
realtime/tts/__init__.py — TTS 子包
"""
from __future__ import annotations

from polyasr.realtime.tts.aliyun_tts import AliyunStreamingTTS

__all__ = ["AliyunStreamingTTS"]
