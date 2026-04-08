"""
realtime/bot.py — 端到端语音对话机器人（封装版）

将 pipeline.py 的逻辑拆分成职责单一的类：

  BotConfig         — 所有参数，支持从 .env 默认读取
  ConversationBot   — 对话状态管理、事件钩子、生命周期控制

对比 pipeline.py（原始实现）的改进：
  ✓ BotConfig 统一管理参数，支持动态修改
  ✓ 钩子方法 on_user_speech / on_bot_reply 便于子类扩展（录音、日志、UI）
  ✓ start() / stop() 支持后台运行，不阻塞主线程
  ✓ clear_history() 支持多轮会话管理
  ✓ TTS 换成 AliyunStreamingTTS（与 pipeline.py 解耦）

用法：
    from polyasr.realtime.bot import ConversationBot, BotConfig

    bot = ConversationBot(BotConfig(tts_voice="longxiaoxia"))
    bot.run()                     # 阻塞，Ctrl+C 退出

    # 后台运行
    bot.start()
    ...
    bot.stop()
"""
from __future__ import annotations

import logging
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterator

from polyasr.realtime.tts.aliyun_tts import AliyunStreamingTTS

logger = logging.getLogger(__name__)

# ─────────────────────────── 音频常量 ───────────────────────────
_MIC_RATE    = 16_000
_FRAME_MS    = 30
_FRAME_BYTES = _MIC_RATE * _FRAME_MS // 1000 * 2   # 960 bytes / 30ms
_TTS_RATE    = 24_000


class _State(Enum):
    IDLE      = auto()
    LISTENING = auto()
    THINKING  = auto()
    SPEAKING  = auto()


# ─────────────────────────────────────────────────────────────────
@dataclass
class BotConfig:
    """ConversationBot 全部配置。所有字段有合理默认值，只填需要覆盖的。"""

    # 对话人设
    system_prompt: str = (
        "你是一个友好、简洁的语音助手。"
        "用简短自然的口语回答，不要使用 Markdown 格式或列举符号。"
    )

    # ASR
    asr_model: str = "paraformer-realtime-v2"

    # LLM（默认用 DashScope qwen-turbo，与 ASR/TTS 共用同一 API Key）
    llm_model:    str = "qwen-turbo"
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # TTS
    tts_model: str = "cosyvoice-v2"
    tts_voice: str = "longxiaochun"

    # VAD 灵敏度（数值越小越灵敏）
    energy_thresh:    float = 500.0
    speech_start_cnt: int   = 4     # 连续有声帧数 → 判定开始说话
    speech_end_cnt:   int   = 25    # 连续无声帧数 → 判定结束（≈750ms）
    pre_roll_cnt:     int   = 5     # 预卷帧数

    # 最长对话轮次（超出则从头删除旧轮次，0 = 不限）
    max_history_turns: int = 20


# ─────────────────────────────────────────────────────────────────
class ConversationBot:
    """
    端到端实时语音对话机器人。

    生命周期：
        bot = ConversationBot(config)
        bot.run()               # 阻塞版（等同 start() + join()）

        bot.start()             # 后台启动
        bot.stop()              # 请求停止（等待当前轮对话结束）

    钩子（子类覆盖）：
        on_user_speech(text)    — 用户说话识别完成后调用
        on_bot_reply(text)      — 机器人回复文本完成后调用
        on_bot_audio(chunk)     — 每个 TTS 音频 chunk 就绪时调用（可用于录制）
    """

    def __init__(self, config: BotConfig | None = None) -> None:
        self.cfg   = config or BotConfig()
        self._tts  = AliyunStreamingTTS(
            model=self.cfg.tts_model,
            voice=self.cfg.tts_voice,
        )
        self._history: list[dict]    = []
        self._state                  = _State.IDLE
        self._cancel                 = threading.Event()
        self._stop                   = threading.Event()
        self._audio_out_q: queue.Queue[bytes | None] = queue.Queue()
        self._main_thread: threading.Thread | None   = None
        self._api_key                = self._load_api_key()

    @staticmethod
    def _load_api_key() -> str:
        import os
        key = os.environ.get("DASHSCOPE_API_KEY", "")
        if not key:
            logger.warning("DASHSCOPE_API_KEY 未设置")
        return key

    # ──────────────────────────── 公共接口 ────────────────────────────

    def run(self) -> None:
        """阻塞启动，Ctrl+C 退出。"""
        self._stop.clear()
        self._main_loop()

    def start(self) -> None:
        """后台线程启动。"""
        self._stop.clear()
        self._main_thread = threading.Thread(
            target=self._main_loop, daemon=True
        )
        self._main_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """请求停止，等待当前轮对话结束。"""
        self._stop.set()
        self._cancel.set()
        if self._main_thread:
            self._main_thread.join(timeout=timeout)

    def clear_history(self) -> None:
        """清空多轮对话历史。"""
        self._history.clear()

    # ──────────────────────────── 钩子 ─────────────────────────────

    def on_user_speech(self, text: str) -> None:
        """用户语音识别完成（可覆盖用于日志、UI 刷新等）。"""

    def on_bot_reply(self, text: str) -> None:
        """机器人完整回复文本（可覆盖）。"""

    def on_bot_audio(self, chunk: bytes) -> None:
        """每帧 TTS 音频 chunk（可覆盖用于录制输出）。"""

    # ──────────────────────────── 主循环 ─────────────────────────────

    def _main_loop(self) -> None:
        import pyaudio
        pa = pyaudio.PyAudio()

        out_stream = pa.open(
            format=pyaudio.paInt16, channels=1,
            rate=_TTS_RATE, output=True, frames_per_buffer=4096,
        )
        in_stream = pa.open(
            format=pyaudio.paInt16, channels=1,
            rate=_MIC_RATE, input=True,
            frames_per_buffer=_FRAME_BYTES // 2,
        )
        playback_t = threading.Thread(
            target=self._playback_worker, args=(out_stream,), daemon=True
        )
        playback_t.start()

        print(f"🎤 [{self.cfg.tts_voice}] 开始监听（Ctrl+C 退出）\n")
        try:
            self._capture_loop(in_stream)
        except KeyboardInterrupt:
            print("\n\n👋 退出")
        finally:
            in_stream.stop_stream()
            in_stream.close()
            self._audio_out_q.put(None)
            playback_t.join(timeout=2)
            out_stream.stop_stream()
            out_stream.close()
            pa.terminate()

    # ─────────────────────── VAD 捕获 ────────────────────────────────

    def _capture_loop(self, in_stream) -> None:
        cfg         = self.cfg
        pre_roll:   list[bytes] = []
        frames:     list[bytes] = []
        silent_cnt  = loud_cnt  = 0
        in_speech   = False

        while not self._stop.is_set():
            chunk  = in_stream.read(_FRAME_BYTES // 2, exception_on_overflow=False)
            energy = _rms(chunk)

            pre_roll.append(chunk)
            if len(pre_roll) > cfg.pre_roll_cnt:
                pre_roll.pop(0)

            # 打断检测
            if self._state in (_State.THINKING, _State.SPEAKING):
                if energy > cfg.energy_thresh * 2:
                    self._interrupt()
                    in_speech = False
                    frames.clear()
                    loud_cnt = silent_cnt = 0
                continue

            if energy > cfg.energy_thresh:
                loud_cnt  += 1
                silent_cnt = 0
                if not in_speech and loud_cnt >= cfg.speech_start_cnt:
                    in_speech = True
                    frames    = list(pre_roll)
                if in_speech:
                    frames.append(chunk)
            else:
                loud_cnt = 0
                if in_speech:
                    silent_cnt += 1
                    frames.append(chunk)
                    if silent_cnt >= cfg.speech_end_cnt:
                        audio = b"".join(frames)
                        self._cancel.clear()
                        self._state = _State.THINKING
                        threading.Thread(
                            target=self._turn,
                            args=(audio,),
                            daemon=True,
                        ).start()
                        in_speech  = False
                        frames.clear()
                        silent_cnt = loud_cnt = 0

    def _interrupt(self) -> None:
        logger.info("[VAD] 打断")
        self._cancel.set()
        while not self._audio_out_q.empty():
            try:
                self._audio_out_q.get_nowait()
            except queue.Empty:
                break
        self._state = _State.IDLE

    # ─────────────────────── 一轮对话 ────────────────────────────────

    def _turn(self, pcm: bytes) -> None:
        t0 = time.monotonic()
        try:
            transcript = self._asr(pcm)
            if not transcript or self._cancel.is_set():
                return
            print(f"[用户] {transcript}  ({(time.monotonic()-t0)*1000:.0f}ms)")
            self.on_user_speech(transcript)

            self._add_history("user", transcript)
            self._state = _State.SPEAKING

            def _on_audio(chunk: bytes) -> None:
                self._audio_out_q.put(chunk)
                self.on_bot_audio(chunk)

            # _llm_stream 内部完成：逐 token 打印 + 历史追加 + on_bot_reply 回调
            self._tts.stream_tokens(
                tokens=self._llm_stream(),
                on_audio=_on_audio,
                cancel=self._cancel,
            )

        except Exception:
            logger.exception("[turn] 异常")
        finally:
            self._state = _State.IDLE

    # ─────────────────────── ASR / LLM ───────────────────────────────

    def _asr(self, pcm: bytes) -> str:
        import dashscope
        from dashscope.audio.asr import (
            Recognition, RecognitionCallback, RecognitionResult
        )
        dashscope.api_key = self._api_key
        sentences: list[str] = []

        class _Cb(RecognitionCallback):
            def on_event(self, result: RecognitionResult) -> None:
                s = result.output.sentence
                if s.get("is_end") and s.get("text", "").strip():
                    sentences.append(s["text"].strip())

            def on_error(self, result: RecognitionResult) -> None:
                logger.error("[ASR] %s", result)

        rec = Recognition(
            model=self.cfg.asr_model, format="pcm",
            sample_rate=_MIC_RATE, language_hints=["zh", "en"],
            callback=_Cb(),
        )
        rec.start()
        frame = _MIC_RATE * 20 // 1000 * 2
        for i in range(0, len(pcm), frame):
            rec.send_audio_frame(pcm[i: i + frame])
        rec.stop()
        return "".join(sentences)

    def _llm_stream(self) -> Iterator[str]:
        from openai import OpenAI
        client   = OpenAI(api_key=self._api_key, base_url=self.cfg.llm_base_url)
        messages = [
            {"role": "system", "content": self.cfg.system_prompt},
            *self._history,
        ]
        stream = client.chat.completions.create(
            model=self.cfg.llm_model, messages=messages,
            stream=True, temperature=0.7,
        )
        reply_parts: list[str] = []
        print("[AI]  ", end="", flush=True)
        for chunk in stream:
            if self._cancel.is_set():
                break
            delta = chunk.choices[0].delta.content if chunk.choices else ""
            if delta:
                print(delta, end="", flush=True)
                reply_parts.append(delta)
                yield delta
        print()
        if reply_parts:
            reply = "".join(reply_parts)
            self._add_history("assistant", reply)
            self.on_bot_reply(reply)

    # ─────────────────────── 历史管理 ────────────────────────────────

    def _add_history(self, role: str, content: str) -> None:
        self._history.append({"role": role, "content": content})
        if self.cfg.max_history_turns > 0:
            max_msgs = self.cfg.max_history_turns * 2
            if len(self._history) > max_msgs:
                self._history = self._history[-max_msgs:]

    # ─────────────────────── 播放线程 ────────────────────────────────

    def _playback_worker(self, out_stream) -> None:
        while True:
            chunk = self._audio_out_q.get()
            if chunk is None:
                break
            if not self._cancel.is_set():
                out_stream.write(chunk)


# ─────────────────────────────────────────────────────────────────

def _rms(data: bytes) -> float:
    if not data:
        return 0.0
    n       = len(data) // 2
    samples = struct.unpack_from(f"<{n}h", data)
    return sum(abs(s) for s in samples) / n


def main() -> None:
    import argparse
    from dotenv import load_dotenv
    load_dotenv()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    p = argparse.ArgumentParser(description="语音对话机器人（封装版）")
    p.add_argument("--system", default=BotConfig.system_prompt)
    p.add_argument("--model",     default="qwen-turbo")
    p.add_argument("--voice",     default="longxiaochun")
    p.add_argument("--tts-model", default="cosyvoice-v2", dest="tts_model")
    p.add_argument("--debug",     action="store_true")
    args = p.parse_args()

    if args.debug:
        logging.getLogger("polyasr").setLevel(logging.DEBUG)

    cfg = BotConfig(
        system_prompt=args.system,
        llm_model=args.model,
        tts_voice=args.voice,
        tts_model=args.tts_model,
    )
    ConversationBot(cfg).run()


if __name__ == "__main__":
    main()
