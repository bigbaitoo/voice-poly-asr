"""
realtime/aliyun_stream.py — 阿里云 paraformer-realtime-v2

流程：
  1. 若输入是 URL，下载到临时文件
  2. ffmpeg 转换为 16kHz 单声道 WAV
  3. 调用 dashscope Recognition.call() 同步识别
  4. 解析 sentences 返回 ASRResult

优点：比异步 paraformer-v2 延迟更低，适合短音频快速识别。
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from http import HTTPStatus
from pathlib import Path
from typing import Any

import requests

from polyasr.config.settings import get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)


class AliyunRealtimeProvider:
    """阿里云 paraformer-realtime-v2 实时识别。"""

    provider_name = "aliyun_realtime"

    def __init__(self) -> None:
        s = get_settings().aliyun
        import dashscope
        dashscope.api_key = s.api_key

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def transcribe(self, audio_url_or_path: str, **kwargs: Any) -> ASRResult:
        """识别 URL 或本地文件，同步返回结果。"""
        local_path: str | None = None
        wav_path: str | None = None
        try:
            # Step 1: 下载（如果是 URL）
            if audio_url_or_path.startswith(("http://", "https://")):
                local_path = self._download(audio_url_or_path)
                src = local_path
            else:
                src = audio_url_or_path

            # Step 2: 转换为 16kHz 单声道 WAV
            wav_path = self._to_wav(src)

            # Step 3: 调用 Recognition
            return self._call_recognition(wav_path, audio_url_or_path)

        finally:
            for p in (local_path, wav_path):
                if p and p != audio_url_or_path:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _download(self, url: str) -> str:
        """下载 URL 到临时文件，返回本地路径。"""
        suffix = "." + url.rsplit(".", 1)[-1].split("?")[0]
        if suffix not in (".mp3", ".wav", ".mp4", ".m4a", ".aac", ".flac", ".ogg"):
            suffix = ".audio"
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            fd, path = tempfile.mkstemp(suffix=suffix)
            with os.fdopen(fd, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        logger.debug("已下载 %s -> %s", url, path)
        return path

    def _to_wav(self, src: str) -> str:
        """用 ffmpeg 转换为 16kHz 单声道 WAV，返回临时 WAV 路径。"""
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", src,
                    "-ac", "1", "-ar", "16000",
                    wav_path,
                ],
                check=True,
                capture_output=True,
                timeout=120,
            )
        except subprocess.CalledProcessError as exc:
            raise ProviderError(f"ffmpeg 转换失败: {exc.stderr.decode()[:200]}") from exc
        except FileNotFoundError as exc:
            raise ProviderError("ffmpeg 未安装") from exc
        return wav_path

    def _call_recognition(self, wav_path: str, original_url: str) -> ASRResult:
        """调用 dashscope Recognition，解析结果。"""
        from dashscope.audio.asr import Recognition
        recognition = Recognition(
            model="paraformer-realtime-v2",
            format="wav",
            sample_rate=16000,
            language_hints=["zh", "en"],
            callback=None,
        )
        result = recognition.call(wav_path)

        if result.status_code != HTTPStatus.OK:
            raise ProviderError(f"阿里云实时识别失败: {result.message}")

        logger.info(
            "阿里云实时识别完成 request_id=%s first_delay=%sms last_delay=%sms",
            recognition.get_last_request_id(),
            recognition.get_first_package_delay(),
            recognition.get_last_package_delay(),
        )

        utterances = self._parse_sentences(result.get_sentence() or [])
        return ASRResult(
            provider=self.provider_name,
            audio_url=original_url,
            utterances=utterances,
            full_text=build_full_text(utterances),
            conversation_text=build_conversation_text(utterances),
            task_id=recognition.get_last_request_id(),
        )

    def _parse_sentences(self, sentences: list[dict]) -> list[Utterance]:
        utterances: list[Utterance] = []
        for i, s in enumerate(sentences):
            text = s.get("text", "").strip()
            if not text:
                continue
            utterances.append(
                Utterance(
                    text=text,
                    speaker_id=str(s.get("speaker_id", i)),
                    channel_id=None,
                    begin_ms=int(s.get("begin_time", 0)),
                    end_ms=int(s.get("end_time", 0)),
                    raw=s,
                )
            )
        return utterances
