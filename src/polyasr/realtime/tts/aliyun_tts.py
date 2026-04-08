"""
realtime/tts/aliyun_tts.py — 阿里云 CosyVoice-v2 流式语音合成封装

支持模型：
  cosyvoice-v2   — 自然、低延迟，推荐默认
  cosyvoice-v1   — 旧版
  qwen-tts       — 情感更丰富（非流式接口，此处仍走 streaming_call）

内置声音（cosyvoice-v2 常用）：
  longxiaochun  男，标准，清晰
  longxiaoxia   女，标准
  longmiaomiao  女，温柔
  longshu       男，浑厚
  longxiaobai   女，活泼
  loongstella   女，英文场景

用法：
    from polyasr.realtime.tts.aliyun_tts import AliyunStreamingTTS

    tts = AliyunStreamingTTS(voice="longxiaoxia")
    tts.stream_tokens(tokens_iter, on_audio=lambda chunk: speaker.write(chunk))

    # 同步全量合成（用于测试）
    pcm = tts.synthesize("你好，世界")
"""
from __future__ import annotations

import logging
import os
import queue
import threading
from typing import Callable, Iterable

logger = logging.getLogger(__name__)

# 按标点断句推送给 TTS，平衡延迟与韵律
_PUNCT = frozenset("，。？！,!?.")
_MIN_FLUSH_LEN = 4     # 最短推送长度（避免单字 TTS 质量差）
_MAX_FLUSH_LEN = 50    # 超过此长度强制推送（防止 LLM 长句积压）


class AliyunStreamingTTS:
    """
    DashScope CosyVoice-v2 流式 TTS 封装。

    设计原则：
    - stream_tokens() 在调用方线程中运行，消费 LLM token 迭代器
    - DashScope SDK 在内部线程调用 on_data 回调，音频 chunk 通过队列传出
    - synthesize() 是阻塞版，适合单次全量合成
    """

    def __init__(
        self,
        model:       str = "cosyvoice-v2",
        voice:       str = "longxiaochun",
        sample_rate: int = 24_000,
    ) -> None:
        self.model       = model
        self.voice       = voice
        self.sample_rate = sample_rate
        self._api_key    = os.environ.get("DASHSCOPE_API_KEY", "")

    # ─────────────────────────────────────────────────────────────────
    # 主接口
    # ─────────────────────────────────────────────────────────────────

    def stream_tokens(
        self,
        tokens:   Iterable[str],
        on_audio: Callable[[bytes], None],
        cancel:   threading.Event | None = None,
    ) -> None:
        """
        消费 token 迭代器，将合成音频 chunk 实时传给 on_audio。

        Args:
            tokens:   LLM 生成的 token 迭代器（字符串序列）
            on_audio: 每次收到音频 chunk 时调用，参数为 PCM bytes
            cancel:   设置后停止推送（用于打断）
        """
        from dashscope.audio.tts_v2 import (
            SpeechSynthesizer, ResultCallback, AudioFormat
        )
        import dashscope
        dashscope.api_key = self._api_key

        audio_q:   queue.Queue[bytes | None] = queue.Queue()
        done_event = threading.Event()

        class _Cb(ResultCallback):
            def on_data(self, data: bytes) -> None:
                audio_q.put(data)

            def on_complete(self) -> None:
                audio_q.put(None)    # sentinel

            def on_error(self, message: str) -> None:
                logger.error("[TTS] 错误: %s", message)
                audio_q.put(None)

        fmt = (
            AudioFormat.PCM_24000HZ_MONO_16BIT
            if self.sample_rate == 24_000
            else AudioFormat.PCM_16000HZ_MONO_16BIT
        )
        synth = SpeechSynthesizer(
            model=self.model,
            voice=self.voice,
            format=fmt,
            callback=_Cb(),
        )

        # ── 消费线程：边 TTS 回调输出边播放 ──
        def _drain() -> None:
            while True:
                chunk = audio_q.get()
                if chunk is None:
                    break
                if cancel is None or not cancel.is_set():
                    on_audio(chunk)
            done_event.set()

        drain_t = threading.Thread(target=_drain, daemon=True)
        drain_t.start()

        # ── 推送 token 给 TTS ──
        buf = ""
        for token in tokens:
            if cancel and cancel.is_set():
                break
            buf += token
            if (
                (any(c in buf for c in _PUNCT) and len(buf) >= _MIN_FLUSH_LEN)
                or len(buf) >= _MAX_FLUSH_LEN
            ):
                synth.streaming_call(buf)
                buf = ""

        if buf and (cancel is None or not cancel.is_set()):
            synth.streaming_call(buf)

        synth.streaming_complete()
        # 打断时最多等 2s，避免挂起；正常结束时 on_complete 立即触发
        done_event.wait(timeout=2.0)

    def synthesize(self, text: str) -> bytes:
        """同步全量合成，返回完整 PCM bytes（测试用）。"""
        chunks: list[bytes] = []
        self.stream_tokens(iter([text]), on_audio=chunks.append)
        return b"".join(chunks)
