"""
realtime/pipeline.py — 端到端实时语音对话（原始实现）

流水线：麦克风 PCM → 能量 VAD → 阿里云流式 ASR → qwen-turbo(stream=True)
        → CosyVoice-v2 流式 TTS → 扬声器

并发模型（三个线程同时运行，靠队列/Event 协调）：
  主线程    : PyAudio 麦克风捕获 + 能量 VAD
  worker线程: ASR → LLM(stream) → TTS(streaming_call) — 由 VAD 静音触发
  playback  : 消费 _audio_out_q，写入 PyAudio 输出流
  TTS回调   : DashScope 内部线程，on_data → _audio_out_q.put(chunk)

延迟估算（用户停止说话 → 听到回应）：
  ASR  ~150ms | LLM 首 token ~80ms | TTS 首帧 ~200ms | 总计 ≈ 430ms

运行：
    python -m polyasr.realtime.pipeline
    python -m polyasr.realtime.pipeline --voice longxiaoxia --model qwen-plus
    python -m polyasr.realtime.pipeline --system "你是销售助手小美"

依赖：
    pip install pyaudio dashscope openai python-dotenv
"""
from __future__ import annotations

import argparse
import logging
import queue
import struct
import threading
import time
from enum import Enum, auto
from typing import Iterator

logger = logging.getLogger(__name__)

# ─────────────────────────── 音频参数 ───────────────────────────
SAMPLE_RATE   = 16_000          # 麦克风采样率 (Hz)
CHANNELS      = 1               # 单声道
FRAME_MS      = 30              # VAD 帧时长 (ms)
FRAME_BYTES   = SAMPLE_RATE * FRAME_MS // 1000 * 2  # PCM16 字节数 = 960

TTS_RATE      = 24_000          # CosyVoice-v2 输出采样率

# ─────────────────────────── VAD 参数 ───────────────────────────
ENERGY_THRESH     = 500         # RMS 能量阈值（可按麦克风增益调整）
SPEECH_START_CNT  = 4           # 连续 N 帧有声 → 判定为开始说话
SPEECH_END_CNT    = 25          # 连续 N 帧无声 → 判定为说话结束（≈750ms）
PRE_ROLL_CNT      = 5           # 语音开始前保留的预卷帧数（避免丢失起首音节）
BARGE_IN_THRESH   = ENERGY_THRESH * 2  # 打断检测阈值（更高，避免误触发）


class State(Enum):
    IDLE      = auto()
    LISTENING = auto()   # 用户正在说话
    THINKING  = auto()   # ASR + LLM 生成中
    SPEAKING  = auto()   # TTS 播放中


# ─────────────────────────────────────────────────────────────────
class ConversationPipeline:
    """端到端语音对话流水线（原始实现，所有逻辑在一个类中）。"""

    def __init__(
        self,
        system_prompt: str = (
            "你是一个友好、简洁的语音助手。"
            "用简短自然的口语回答，不要使用 Markdown 格式或列举符号。"
        ),
        llm_model:  str = "qwen-turbo",
        llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        tts_model:  str = "cosyvoice-v2",
        tts_voice:  str = "longxiaochun",
        asr_model:  str = "paraformer-realtime-v2",
    ) -> None:
        self.system_prompt = system_prompt
        self.llm_model     = llm_model
        self.llm_base_url  = llm_base_url
        self.tts_model     = tts_model
        self.tts_voice     = tts_voice
        self.asr_model     = asr_model

        self._history: list[dict]           = []
        self._state                         = State.IDLE
        self._cancel                        = threading.Event()
        self._audio_out_q: queue.Queue[bytes | None] = queue.Queue()

        self._init_env()

    def _init_env(self) -> None:
        import os
        import dashscope
        self._dashscope_key = os.environ.get("DASHSCOPE_API_KEY", "")
        dashscope.api_key   = self._dashscope_key
        if not self._dashscope_key:
            logger.warning("DASHSCOPE_API_KEY 未设置，ASR/TTS/LLM 调用将失败")

    # ──────────────────────────── 主循环 ────────────────────────────

    def run(self) -> None:
        """启动流水线，Ctrl+C 退出。"""
        import pyaudio
        pa = pyaudio.PyAudio()

        out_stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=TTS_RATE,
            output=True,
            frames_per_buffer=4096,
        )
        in_stream = pa.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=FRAME_BYTES // 2,
        )

        playback_t = threading.Thread(
            target=self._playback_worker, args=(out_stream,), daemon=True
        )
        playback_t.start()

        print("🎤 开始监听，说话即可对话（Ctrl+C 退出）\n")
        try:
            self._capture_loop(in_stream)
        except KeyboardInterrupt:
            print("\n\n👋 退出")
        finally:
            in_stream.stop_stream()
            in_stream.close()
            self._audio_out_q.put(None)   # 通知 playback 退出
            playback_t.join(timeout=2)
            out_stream.stop_stream()
            out_stream.close()
            pa.terminate()

    # ──────────────────────── 麦克风捕获 + VAD ─────────────────────────

    def _capture_loop(self, in_stream) -> None:
        pre_roll:      list[bytes] = []
        speech_frames: list[bytes] = []
        silent_cnt   = 0
        loud_cnt     = 0
        in_speech    = False

        while True:
            chunk  = in_stream.read(FRAME_BYTES // 2, exception_on_overflow=False)
            energy = _rms(chunk)

            # 维护预卷缓冲
            pre_roll.append(chunk)
            if len(pre_roll) > PRE_ROLL_CNT:
                pre_roll.pop(0)

            # 打断检测（机器人说话时用户插话）
            if self._state in (State.THINKING, State.SPEAKING):
                if energy > BARGE_IN_THRESH:
                    logger.info("[VAD] 检测到打断，能量=%.0f", energy)
                    self._cancel.set()
                    self._drain_audio_queue()
                    self._state = State.IDLE
                    in_speech   = False
                    speech_frames.clear()
                    loud_cnt = silent_cnt = 0
                continue

            if energy > ENERGY_THRESH:
                loud_cnt  += 1
                silent_cnt = 0
                if not in_speech and loud_cnt >= SPEECH_START_CNT:
                    in_speech     = True
                    speech_frames = list(pre_roll)
                    logger.debug("[VAD] 语音开始")
                if in_speech:
                    speech_frames.append(chunk)
            else:
                loud_cnt = 0
                if in_speech:
                    silent_cnt    += 1
                    speech_frames.append(chunk)
                    if silent_cnt >= SPEECH_END_CNT:
                        # ── 说话结束，启动 ASR → LLM → TTS ──
                        audio = b"".join(speech_frames)
                        logger.info(
                            "[VAD] 语音结束，送入 ASR（帧数=%d，时长=%.1fs）",
                            len(speech_frames),
                            len(speech_frames) * FRAME_MS / 1000,
                        )
                        self._cancel.clear()
                        self._state = State.THINKING
                        threading.Thread(
                            target=self._asr_llm_tts,
                            args=(audio,),
                            daemon=True,
                        ).start()
                        in_speech  = False
                        speech_frames.clear()
                        silent_cnt = loud_cnt = 0

    def _drain_audio_queue(self) -> None:
        while not self._audio_out_q.empty():
            try:
                self._audio_out_q.get_nowait()
            except queue.Empty:
                break

    # ─────────────────── ASR → LLM → TTS 工作线程 ───────────────────

    def _asr_llm_tts(self, pcm: bytes) -> None:
        t0 = time.monotonic()
        try:
            # ── 步骤1：流式 ASR ──
            transcript = self._asr(pcm)
            if not transcript:
                logger.info("[ASR] 未识别到有效文本")
                return
            if self._cancel.is_set():
                return

            t1 = time.monotonic()
            print(f"[用户] {transcript}  ({(t1-t0)*1000:.0f}ms)")

            # ── 步骤2+3：LLM stream → TTS stream ──
            self._history.append({"role": "user", "content": transcript})
            self._state = State.SPEAKING

            reply_parts: list[str] = []
            synth = self._make_tts_synth()
            buf   = ""

            print("[AI]  ", end="", flush=True)
            for token in self._llm_stream():
                if self._cancel.is_set():
                    break
                print(token, end="", flush=True)
                reply_parts.append(token)
                buf += token
                # 按标点断句后推送，平衡延迟与韵律质量
                if any(c in buf for c in "，。？！,!?.") and len(buf) >= 4:
                    synth.streaming_call(buf)
                    buf = ""

            if buf and not self._cancel.is_set():
                synth.streaming_call(buf)

            synth.streaming_complete()    # 通知 TTS 文本已全部发送

            if reply_parts:
                self._history.append(
                    {"role": "assistant", "content": "".join(reply_parts)}
                )
            print()  # 换行

            t2 = time.monotonic()
            logger.info("[流水线] 全程 %.1fs", t2 - t0)

        except Exception:
            logger.exception("[流水线] 异常")
        finally:
            self._state = State.IDLE

    # ─────────────────────────── ASR ────────────────────────────────

    def _asr(self, pcm: bytes) -> str:
        """同步调用 DashScope 流式 ASR，返回完整识别文本。"""
        import dashscope
        from dashscope.audio.asr import (
            Recognition, RecognitionCallback, RecognitionResult
        )
        dashscope.api_key = self._dashscope_key
        sentences: list[str] = []

        class _Cb(RecognitionCallback):
            def on_event(self, result: RecognitionResult) -> None:
                s = result.output.sentence
                if s.get("is_end") and s.get("text", "").strip():
                    sentences.append(s["text"].strip())

            def on_error(self, result: RecognitionResult) -> None:
                logger.error("[ASR] 错误: %s", result)

        rec = Recognition(
            model=self.asr_model,
            format="pcm",
            sample_rate=SAMPLE_RATE,
            language_hints=["zh", "en"],
            callback=_Cb(),
        )
        rec.start()
        # 分 20ms 帧发送，模拟流式麦克风输入
        frame = SAMPLE_RATE * 20 // 1000 * 2
        for i in range(0, len(pcm), frame):
            rec.send_audio_frame(pcm[i: i + frame])
        rec.stop()
        return "".join(sentences)

    # ─────────────────────────── LLM ────────────────────────────────

    def _llm_stream(self) -> Iterator[str]:
        """调用 qwen-turbo（或指定模型），逐 token yield。"""
        from openai import OpenAI
        client = OpenAI(api_key=self._dashscope_key, base_url=self.llm_base_url)
        messages = [
            {"role": "system", "content": self.system_prompt},
            *self._history,
        ]
        stream = client.chat.completions.create(
            model=self.llm_model,
            messages=messages,
            stream=True,
            temperature=0.7,
        )
        for chunk in stream:
            if self._cancel.is_set():
                break
            delta = chunk.choices[0].delta.content if chunk.choices else ""
            if delta:
                yield delta

    # ─────────────────────────── TTS ────────────────────────────────

    def _make_tts_synth(self):
        """创建 CosyVoice-v2 流式合成器，音频通过回调写入 _audio_out_q。"""
        import dashscope
        from dashscope.audio.tts_v2 import (
            SpeechSynthesizer, ResultCallback, AudioFormat
        )
        dashscope.api_key = self._dashscope_key
        audio_q = self._audio_out_q
        cancel  = self._cancel

        class _Cb(ResultCallback):
            def on_data(self, data: bytes) -> None:
                if not cancel.is_set():
                    audio_q.put(data)

            def on_error(self, message: str) -> None:
                logger.error("[TTS] 错误: %s", message)

        return SpeechSynthesizer(
            model=self.tts_model,
            voice=self.tts_voice,
            format=AudioFormat.PCM_24000HZ_MONO_16BIT,
            callback=_Cb(),
        )

    # ─────────────────────────── 播放线程 ────────────────────────────

    def _playback_worker(self, out_stream) -> None:
        """消费 _audio_out_q，向扬声器写入 PCM。"""
        while True:
            chunk = self._audio_out_q.get()
            if chunk is None:
                break
            if not self._cancel.is_set():
                out_stream.write(chunk)


# ─────────────────────────────────────────────────────────────────

def _rms(data: bytes) -> float:
    """计算 PCM16 音频 RMS 能量（均值绝对值近似）。"""
    if not data:
        return 0.0
    n       = len(data) // 2
    samples = struct.unpack_from(f"<{n}h", data)
    return sum(abs(s) for s in samples) / n


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()

    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    p = argparse.ArgumentParser(description="端到端实时语音对话")
    p.add_argument("--system", default=(
        "你是一个友好、简洁的语音助手。"
        "用简短自然的口语回答，不要使用 Markdown 格式或列举符号。"
    ))
    p.add_argument("--model",     default="qwen-turbo",    help="LLM 模型")
    p.add_argument("--voice",     default="longxiaochun",  help="TTS 声音")
    p.add_argument("--tts-model", default="cosyvoice-v2",  dest="tts_model")
    p.add_argument("--asr-model", default="paraformer-realtime-v2", dest="asr_model")
    p.add_argument("--debug",     action="store_true")
    args = p.parse_args()

    if args.debug:
        logging.getLogger("polyasr").setLevel(logging.DEBUG)

    ConversationPipeline(
        system_prompt=args.system,
        llm_model=args.model,
        tts_voice=args.voice,
        tts_model=args.tts_model,
        asr_model=args.asr_model,
    ).run()


if __name__ == "__main__":
    main()
