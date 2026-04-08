"""
providers/azure.py — Azure Speech Service ASR（Batch REST v3.2）

支持中文、阿拉伯语等多语言批量转录。
密钥通过 AzureSettings 注入，代码中无硬编码值。
"""
from __future__ import annotations

import logging
import time
from typing import Any

import requests

from polyasr.config.settings import AzureSettings, get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)

_API_VERSION = "v3.2"
_POLL_INTERVAL = 10.0  # Azure 任务通常需要较长时间，间隔稍大


class AzureProvider:
    """Azure Speech Service Batch Transcription 提供商。"""

    provider_name = "azure"

    def __init__(self, settings: AzureSettings | None = None) -> None:
        self._s = settings or get_settings().azure

    def _base_url(self) -> str:
        return f"https://{self._s.speech_region}.api.cognitive.microsoft.com/speechtotext/{_API_VERSION}"

    def _headers(self) -> dict[str, str]:
        return {
            "Ocp-Apim-Subscription-Key": self._s.speech_key,
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def submit(self, audio_url: str, locale: str | None = None, **_: Any) -> str:
        """提交批量转录任务，返回 transcription_id。"""
        lang = locale or self._s.locale
        body = {
            "contentUrls": [audio_url],
            "locale": lang,
            "displayName": f"polyasr_{int(time.time())}",
            "properties": {
                "diarizationEnabled": False,
                "wordLevelTimestampsEnabled": False,
                "profanityFilterMode": "None",
                "punctuationMode": "DictatedAndAutomatic",
            },
        }
        r = requests.post(
            f"{self._base_url()}/transcriptions",
            headers=self._headers(),
            json=body,
            timeout=30,
            verify=False,
        )
        if not r.ok:
            raise ProviderError(f"Azure 提交失败: {r.status_code} {r.text[:200]}")
        transcription_id = r.json()["self"].split("/")[-1]
        logger.info("Azure 任务已提交 id=%s locale=%s", transcription_id, lang)
        return transcription_id

    def poll(
        self,
        task_id: str,
        max_seconds: float | None = None,
        audio_url: str = "",
        **_: Any,
    ) -> ASRResult:
        limit = max_seconds or get_settings().max_poll_seconds
        start = time.monotonic()

        while True:
            time.sleep(_POLL_INTERVAL)
            r = requests.get(
                f"{self._base_url()}/transcriptions/{task_id}",
                headers=self._headers(),
                timeout=30,
                verify=False,
            )
            r.raise_for_status()
            data = r.json()
            status = data.get("status", "")
            logger.debug("Azure 轮询 id=%s status=%s", task_id, status)

            if status == "Succeeded":
                utterances = self._fetch_utterances(task_id)
                return ASRResult(
                    provider=self.provider_name,
                    audio_url=audio_url,
                    utterances=utterances,
                    full_text=build_full_text(utterances),
                    conversation_text=build_conversation_text(utterances),
                    task_id=task_id,
                )
            if status == "Failed":
                raise ProviderError(f"Azure 识别失败: {data.get('properties', {}).get('error', {})}")
            if time.monotonic() - start > limit:
                # 清理未完成的任务
                try:
                    requests.delete(
                        f"{self._base_url()}/transcriptions/{task_id}",
                        headers=self._headers(),
                        timeout=10,
                        verify=False,
                    )
                except Exception:
                    pass
                raise ProviderTimeoutError(f"Azure 超时 {limit}s id={task_id}")

    def recognize(self, audio_url: str, **kwargs: Any) -> ASRResult:
        task_id = self.submit(audio_url, **kwargs)
        try:
            return self.poll(task_id, audio_url=audio_url, **kwargs)
        except Exception:
            # 出错时清理任务
            try:
                requests.delete(
                    f"{self._base_url()}/transcriptions/{task_id}",
                    headers=self._headers(),
                    timeout=10,
                    verify=False,
                )
            except Exception:
                pass
            raise

    # ------------------------------------------------------------------
    # 结果解析
    # ------------------------------------------------------------------

    def _fetch_utterances(self, task_id: str) -> list[Utterance]:
        """获取转录文件列表并下载结果，解析为 Utterance 列表。"""
        r = requests.get(
            f"{self._base_url()}/transcriptions/{task_id}/files",
            headers=self._headers(),
            timeout=30,
            verify=False,
        )
        r.raise_for_status()
        files = r.json().get("values", [])

        utterances: list[Utterance] = []
        for f in files:
            content_url = f.get("links", {}).get("contentUrl")
            if not content_url:
                continue
            try:
                resp = requests.get(content_url, timeout=30, verify=False)
                resp.raise_for_status()
                utterances.extend(self._parse_transcript(resp.json()))
            except Exception as exc:
                logger.warning("Azure 下载结果失败: %s", exc)

        # 删除已完成的任务（节省 Azure 存储配额）
        try:
            requests.delete(
                f"{self._base_url()}/transcriptions/{task_id}",
                headers=self._headers(),
                timeout=10,
                verify=False,
            )
        except Exception:
            pass

        utterances.sort(key=lambda u: u.begin_ms)
        return utterances

    def _parse_transcript(self, data: dict) -> list[Utterance]:
        """解析 Azure recognizedPhrases 为 Utterance 列表。"""
        utterances: list[Utterance] = []
        for phrase in data.get("recognizedPhrases", []):
            n_best = phrase.get("nBest", [])
            if not n_best:
                continue
            text = n_best[0].get("display", "").strip()
            if not text:
                continue
            # Azure 用 channel（0-based）区分说话人
            channel = phrase.get("channel", 0)
            speaker_id = str(channel + 1)
            # offsetInTicks / durationInTicks 是 100ns 单位，转为 ms
            begin_ms = int(phrase.get("offsetInTicks", 0) / 10000)
            dur_ms = int(phrase.get("durationInTicks", 0) / 10000)
            utterances.append(
                Utterance(
                    text=text,
                    speaker_id=speaker_id,
                    channel_id=channel,
                    begin_ms=begin_ms,
                    end_ms=begin_ms + dur_ms,
                    raw=phrase,
                )
            )
        return utterances


# ====================================================================
# Azure OpenAI Whisper 提供商（与 Batch REST 独立的接口）
# ====================================================================

class AzureWhisperProvider:
    """Azure OpenAI Whisper 语音转录提供商。

    使用 Azure OpenAI 部署的 Whisper 模型，支持本地文件和 URL（自动下载）。
    与 AzureProvider（Batch REST v3.2）是两套独立接口。

    所需环境变量：
      AZURE_OPENAI_API_KEY          — Azure OpenAI 订阅密钥
      AZURE_OPENAI_ENDPOINT         — Azure OpenAI 端点，如 https://xxx.openai.azure.com
      AZURE_OPENAI_WHISPER_DEPLOY   — Whisper 部署名称，默认 whisper
    """

    provider_name = "azure_whisper"

    def __init__(self) -> None:
        import os
        self._api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
        self._endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        self._deployment = os.environ.get("AZURE_OPENAI_WHISPER_DEPLOY", "whisper")
        if not self._api_key or not self._endpoint:
            logger.warning(
                "AZURE_OPENAI_API_KEY 或 AZURE_OPENAI_ENDPOINT 未设置"
            )

    def _make_client(self):
        from openai import AzureOpenAI
        return AzureOpenAI(
            api_key=self._api_key,
            azure_endpoint=self._endpoint,
            api_version="2024-02-01",
        )

    def transcribe(self, audio_url_or_path: str, **_) -> ASRResult:
        """转录本地文件或远程 URL，返回 ASRResult。"""
        import os, tempfile
        local: str | None = None
        try:
            if audio_url_or_path.startswith(("http://", "https://")):
                local = self._download(audio_url_or_path)
                src = local
            else:
                src = audio_url_or_path

            client = self._make_client()
            with open(src, "rb") as f:
                transcript = client.audio.transcriptions.create(
                    file=f,
                    model=self._deployment,
                    timestamp_granularities=["segment"],
                    response_format="verbose_json",
                )

            utterances = self._parse_segments(transcript)
            return ASRResult(
                provider=self.provider_name,
                audio_url=audio_url_or_path,
                utterances=utterances,
                full_text=build_full_text(utterances),
                conversation_text=build_conversation_text(utterances),
            )
        finally:
            if local:
                try:
                    os.unlink(local)
                except OSError:
                    pass

    def _download(self, url: str) -> str:
        import tempfile, os
        suffix = "." + url.rsplit(".", 1)[-1].split("?")[0]
        if suffix not in (".mp3", ".wav", ".mp4", ".m4a", ".ogg", ".flac"):
            suffix = ".audio"
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
        return path

    def _parse_segments(self, transcript) -> list[Utterance]:
        """将 Whisper segments 转为 Utterance 列表（无说话人区分，统一 speaker_id=1）。"""
        utterances: list[Utterance] = []
        segments = getattr(transcript, "segments", []) or []
        for seg in segments:
            text = (getattr(seg, "text", "") or "").strip()
            if not text:
                continue
            begin_ms = int(getattr(seg, "start", 0) * 1000)
            end_ms = int(getattr(seg, "end", 0) * 1000)
            utterances.append(
                Utterance(
                    text=text,
                    speaker_id="1",
                    channel_id=None,
                    begin_ms=begin_ms,
                    end_ms=end_ms,
                    raw=seg,
                )
            )
        return utterances
