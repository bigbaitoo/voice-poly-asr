"""
realtime/__init__.py — 实时 ASR 与端到端语音对话

模块说明：
  aliyun_stream.py  — 阿里云 paraformer-realtime（文件/URL → 快速识别）
  volcano_direct.py — 火山引擎 v3 直连（文件/URL → 低延迟轮询识别）
  pipeline.py       — 端到端语音对话原始实现（麦克风→ASR→LLM→TTS）
  bot.py            — 端到端语音对话封装版（ConversationBot 类）
  tts/              — TTS 子包（AliyunStreamingTTS）

用法：
    # 文件识别
    from polyasr.realtime import get_realtime_provider
    p = get_realtime_provider("aliyun")
    result = p.transcribe("https://oss.../audio.mp4")

    # 实时对话（封装版）
    from polyasr.realtime.bot import ConversationBot, BotConfig
    ConversationBot(BotConfig(tts_voice="longxiaoxia")).run()

    # 实时对话（命令行）
    python -m polyasr.realtime.pipeline
    python -m polyasr.realtime.bot
"""
from __future__ import annotations

from polyasr.realtime.base import RealtimeProvider, RealtimeResult
from polyasr.realtime.aliyun_stream import AliyunRealtimeProvider
from polyasr.realtime.volcano_direct import VolcanoDirectProvider
from polyasr.realtime.bot import ConversationBot, BotConfig
from polyasr.realtime.tts.aliyun_tts import AliyunStreamingTTS

REGISTRY: dict[str, type] = {
    "aliyun":  AliyunRealtimeProvider,
    "volcano": VolcanoDirectProvider,
}


def get_realtime_provider(name: str) -> RealtimeProvider:
    cls = REGISTRY.get(name.lower())
    if cls is None:
        raise ValueError(f"未知实时提供商: {name!r}，可选: {list(REGISTRY)}")
    return cls()


__all__ = [
    "RealtimeProvider", "RealtimeResult",
    "AliyunRealtimeProvider", "VolcanoDirectProvider",
    "ConversationBot", "BotConfig",
    "AliyunStreamingTTS",
    "REGISTRY", "get_realtime_provider",
]
