"""
providers/aliyun.py — 阿里云 ASR（DashScope）

支持 paraformer-v2（标准）和 qwen3-asr-flash-filetrans（大模型），
自动检测音频声道数（需要 ffmpeg 或 soundfile）。
"""
from __future__ import annotations

import logging
import time
from http import HTTPStatus
from typing import Any

import requests

from polyasr.config.settings import AliyunSettings, get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)


class AliyunProvider:
    """阿里云 / DashScope ASR 提供商。"""

    provider_name = "aliyun"

    def __init__(self, settings: AliyunSettings | None = None) -> None:
        self._s = settings or get_settings().aliyun
        self._init_dashscope()

    def _init_dashscope(self) -> None:
        import dashscope
        dashscope.api_key = self._s.api_key

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def submit(self, audio_url: str, channels: int = 1, **_: Any) -> str:
        """提交转录任务，返回 task_id。"""
        if self._s.model.startswith("qwen3"):
            return self._submit_qwen3(audio_url, channels)
        return self._submit_paraformer(audio_url, channels)

    def poll(
        self,
        task_id: str,
        max_seconds: float | None = None,
        audio_url: str = "",
        **_: Any,
    ) -> ASRResult:
        import dashscope
        limit = max_seconds or get_settings().max_poll_seconds
        start = time.monotonic()
        model = self._s.model

        while True:
            resp = dashscope.audio.asr.Transcription.wait(task=task_id)
            if resp.status_code == HTTPStatus.OK:
                return self._build_result(task_id, audio_url, resp, model)
            if time.monotonic() - start > limit:
                raise ProviderTimeoutError(f"阿里云超时 {limit}s task_id={task_id}")
            time.sleep(get_settings().poll_interval_seconds)

    def recognize(self, audio_url: str, **kwargs: Any) -> ASRResult:
        channels = self._detect_channels(audio_url)
        task_id = self.submit(audio_url, channels=channels, **kwargs)
        return self.poll(task_id, audio_url=audio_url, **kwargs)

    # ------------------------------------------------------------------
    # 提交实现
    # ------------------------------------------------------------------

    def _submit_paraformer(self, audio_url: str, channels: int) -> str:
        import dashscope
        is_dual = channels > 1
        common_kwargs: dict[str, Any] = {
            "model": self._s.model,
            "file_urls": [audio_url],
            "disfluency_removal_enabled": True,
        }
        if is_dual:
            common_kwargs.update({
                "channel_id": [0, 1],
                "diarization_enabled": False,
            })
        else:
            common_kwargs.update({
                "channel_id": [0],
                "diarization_enabled": True,
                "speaker_count": 2,
            })
        if self._s.model in ("paraformer-v2", "paraformer-realtime-v2", "fun-asr"):
            common_kwargs["language_hints"] = ["zh"]

        resp = dashscope.audio.asr.Transcription.async_call(**common_kwargs)
        task_id = resp.output.task_id
        logger.info("阿里云 paraformer 任务已提交 task_id=%s model=%s", task_id, self._s.model)
        return task_id

    def _submit_qwen3(self, audio_url: str, channels: int) -> str:
        from dashscope.audio.qwen_asr import QwenTranscription
        resp = QwenTranscription.async_call(
            model=self._s.model,
            file_url=audio_url,
            channel_id=[0, 1] if channels > 1 else None,
            enable_itn=False,
            enable_words=True,
            language="zh",
        )
        task_id = resp.output.task_id
        logger.info("阿里云 Qwen3 任务已提交 task_id=%s", task_id)
        return task_id

    # ------------------------------------------------------------------
    # 结果解析
    # ------------------------------------------------------------------

    def _build_result(self, task_id: str, audio_url: str, resp: Any, model: str) -> ASRResult:
        results = getattr(resp.output, "results", None) or []
        conversation_parts: list[str] = []
        all_utterances: list[Utterance] = []

        for r in results:
            transcription_url = r.get("transcription_url") if isinstance(r, dict) else None
            if not transcription_url:
                continue
            try:
                json_data = requests.get(transcription_url, timeout=30).json()
            except Exception as exc:
                logger.warning("阿里云获取转录 URL 失败: %s", exc)
                continue
            utterances = self._parse_transcripts(json_data, model)
            all_utterances.extend(utterances)

        all_utterances.sort(key=lambda u: u.begin_ms)
        return ASRResult(
            provider=self.provider_name,
            audio_url=audio_url,
            utterances=all_utterances,
            full_text=build_full_text(all_utterances),
            conversation_text=build_conversation_text(all_utterances),
            task_id=task_id,
        )

    def _parse_transcripts(self, json_data: dict, model: str) -> list[Utterance]:
        transcripts = json_data.get("transcripts", [])
        if not transcripts:
            return []
        is_dual = len(transcripts) > 1 or any(t.get("channel_id", 0) > 0 for t in transcripts)
        utterances: list[Utterance] = []

        for transcript in transcripts:
            channel_id = transcript.get("channel_id", 0)
            for sentence in transcript.get("sentences", []):
                if is_dual or model.startswith("qwen3"):
                    spk = str(channel_id + 1)
                    ch = channel_id
                else:
                    spk_id = sentence.get("speaker_id", 0)
                    spk = str(spk_id + 1)
                    ch = None
                text = sentence.get("text", "").strip()
                if not text:
                    continue
                utterances.append(
                    Utterance(
                        text=text,
                        speaker_id=spk,
                        channel_id=ch,
                        begin_ms=int(sentence.get("begin_time", 0)),
                        end_ms=int(sentence.get("end_time", 0)),
                        raw=sentence,
                    )
                )
        utterances.sort(key=lambda u: u.begin_ms)
        return utterances

    # ------------------------------------------------------------------
    # 声道检测
    # ------------------------------------------------------------------

    def _detect_channels(self, audio_url: str) -> int:
        """尝试通过 ffprobe 检测声道数，失败则返回 1。"""
        try:
            import subprocess, json as _json
            result = subprocess.run(
                [
                    "ffprobe", "-v", "quiet", "-print_format", "json",
                    "-show_streams", audio_url,
                ],
                capture_output=True, text=True, timeout=20,
            )
            if result.returncode == 0:
                data = _json.loads(result.stdout)
                for stream in data.get("streams", []):
                    if stream.get("codec_type") == "audio":
                        return int(stream.get("channels", 1))
        except Exception:
            pass
        return 1
