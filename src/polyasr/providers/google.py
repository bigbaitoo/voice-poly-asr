"""
providers/google.py — Google Cloud Speech-to-Text V2

流程：
  1. 若 audio_url 不是 gs:// URI，先上传到 Google Cloud Storage
  2. 调用 BatchRecognize（支持多声道分离）
  3. 等待 LRO 完成，解析 InlineResponse 结果

需要：
  - GOOGLE_CLOUD_PROJECT: GCP 项目 ID
  - GOOGLE_CLOUD_CREDENTIALS: service account JSON 文件路径
  - GOOGLE_GCS_BUCKET: 上传用的 GCS bucket（默认 polyasr-uploads）
  - GOOGLE_PROXY: 可选 HTTP 代理（如 http://127.0.0.1:10809）
"""
from __future__ import annotations

import logging
import os
import uuid
from typing import Any

import requests

from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)


class GoogleSettings:
    def __init__(self) -> None:
        self.project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.credentials = os.environ.get("GOOGLE_CLOUD_CREDENTIALS", "")
        self.gcs_bucket = os.environ.get("GOOGLE_GCS_BUCKET", "polyasr-uploads")
        self.proxy = os.environ.get("GOOGLE_PROXY", "")
        self.locale = os.environ.get("GOOGLE_ASR_LOCALE", "zh-CN")


class GoogleProvider:
    """Google Cloud Speech-to-Text V2 提供商。"""

    provider_name = "google"

    def __init__(self, settings: GoogleSettings | None = None) -> None:
        self._s = settings or GoogleSettings()
        if self._s.credentials:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self._s.credentials
        if self._s.proxy:
            os.environ.setdefault("HTTP_PROXY", self._s.proxy)
            os.environ.setdefault("HTTPS_PROXY", self._s.proxy)

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def submit(self, audio_url: str, locale: str | None = None, **_: Any) -> str:
        """上传音频（如需）并提交 BatchRecognize，返回 operation name。"""
        lang = locale or self._s.locale
        gcs_uri = self._ensure_gcs_uri(audio_url)

        from google.cloud import speech_v2
        client = speech_v2.SpeechClient()
        request = speech_v2.BatchRecognizeRequest(
            recognizer=f"projects/{self._s.project_id}/locations/global/recognizers/_",
            files=[speech_v2.BatchRecognizeFileMetadata(uri=gcs_uri)],
            config=speech_v2.RecognitionConfig(
                auto_decoding_config=speech_v2.AutoDetectDecodingConfig(),
                language_codes=[lang],
                model="long",
                features=speech_v2.RecognitionFeatures(
                    enable_automatic_punctuation=True,
                    multi_channel_mode=(
                        speech_v2.RecognitionFeatures.MultiChannelMode
                        .SEPARATE_RECOGNITION_PER_CHANNEL
                    ),
                ),
            ),
            recognition_output_config=speech_v2.RecognitionOutputConfig(
                inline_response_config=speech_v2.InlineOutputConfig()
            ),
        )
        operation = client.batch_recognize(request=request)
        op_name = operation.operation.name
        logger.info("Google 任务已提交 operation=%s gcs_uri=%s", op_name, gcs_uri)
        # 把 gcs_uri 附在 op_name 上，方便 poll 时清理
        return f"{op_name}|{gcs_uri}"

    def poll(
        self,
        task_id: str,
        max_seconds: float | None = None,
        audio_url: str = "",
        **_: Any,
    ) -> ASRResult:
        from polyasr.config.settings import get_settings
        limit = max_seconds or get_settings().max_poll_seconds

        op_name, _, gcs_uri = task_id.partition("|")

        from google.cloud import speech_v2
        client = speech_v2.SpeechClient()
        op = client.batch_recognize.__func__  # just need the transport
        # 直接用 LRO result()，内部会轮询
        from google.api_core.operations_v1 import AbstractOperationsClient
        from google.longrunning import operations_pb2

        # 用原始操作对象等待完成
        from google.cloud.speech_v2 import SpeechClient
        speech_client = SpeechClient()
        # 重新获取 operation 对象并等待
        operations_client = speech_client.transport._operations_client
        response = operations_client.get_operation(
            operations_pb2.GetOperationRequest(name=op_name)
        )
        # 用 operation.result() 等待（阻塞）
        from google.api_core.future.polling import PollingFuture
        import time
        start = time.monotonic()
        while not response.done:
            if time.monotonic() - start > limit:
                raise ProviderTimeoutError(f"Google 超时 {limit}s op={op_name}")
            time.sleep(5)
            response = operations_client.get_operation(
                operations_pb2.GetOperationRequest(name=op_name)
            )

        if response.error.code:
            raise ProviderError(f"Google 识别失败: {response.error.message}")

        from google.cloud.speech_v2.types import BatchRecognizeResponse
        result = BatchRecognizeResponse.deserialize(response.response.value)
        utterances = self._parse_response(result)

        # 清理临时 GCS 文件
        if gcs_uri and gcs_uri.startswith("gs://polyasr-uploads/"):
            self._delete_gcs(gcs_uri)

        return ASRResult(
            provider=self.provider_name,
            audio_url=audio_url,
            utterances=utterances,
            full_text=build_full_text(utterances),
            conversation_text=build_conversation_text(utterances),
            task_id=op_name,
        )

    def recognize(self, audio_url: str, **kwargs: Any) -> ASRResult:
        task_id = self.submit(audio_url, **kwargs)
        return self.poll(task_id, audio_url=audio_url, **kwargs)

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _ensure_gcs_uri(self, url: str) -> str:
        """如果已经是 gs:// URI 直接返回，否则先下载再上传。"""
        if url.startswith("gs://"):
            return url
        return self._upload_to_gcs(url)

    def _upload_to_gcs(self, source_url: str) -> str:
        """下载音频并上传到 GCS，返回 gs:// URI。"""
        proxies = {"http": self._s.proxy, "https": self._s.proxy} if self._s.proxy else None
        resp = requests.get(source_url, proxies=proxies, timeout=60, verify=False)
        resp.raise_for_status()

        filename = source_url.rsplit("/", 1)[-1].split("?")[0] or "audio.wav"
        object_name = f"polyasr-uploads/{uuid.uuid4()}-{filename}"

        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(self._s.gcs_bucket)
        blob = bucket.blob(object_name)
        blob.upload_from_string(resp.content, content_type=resp.headers.get("Content-Type", "audio/wav"))
        gcs_uri = f"gs://{self._s.gcs_bucket}/{object_name}"
        logger.info("音频已上传到 GCS: %s", gcs_uri)
        return gcs_uri

    def _delete_gcs(self, gcs_uri: str) -> None:
        """删除临时上传的 GCS 对象。"""
        try:
            _, _, path = gcs_uri[5:].partition("/")
            bucket_name, _, object_name = path.partition("/")
            from google.cloud import storage
            client = storage.Client()
            client.bucket(bucket_name).blob(object_name).delete()
            logger.debug("GCS 临时文件已删除: %s", gcs_uri)
        except Exception as exc:
            logger.warning("GCS 临时文件删除失败: %s", exc)

    def _parse_response(self, result: Any) -> list[Utterance]:
        """解析 BatchRecognizeResponse 为 Utterance 列表。"""
        utterances: list[Utterance] = []
        for uri, file_result in result.results.items():
            transcript = getattr(file_result, "transcript", None)
            if not transcript:
                continue
            for res_item in transcript.results:
                channel_tag = getattr(res_item, "channel_tag", 0)
                speaker_id = str(channel_tag + 1)
                for alt in res_item.alternatives:
                    words = getattr(alt, "words", [])
                    if words:
                        text = " ".join(w.word for w in words)
                        begin_ms = int(words[0].start_offset.total_seconds() * 1000)
                        end_ms = int(words[-1].end_offset.total_seconds() * 1000)
                    else:
                        text = alt.transcript.strip()
                        begin_ms = end_ms = 0
                    if not text:
                        continue
                    utterances.append(
                        Utterance(
                            text=text,
                            speaker_id=speaker_id,
                            channel_id=channel_tag,
                            begin_ms=begin_ms,
                            end_ms=end_ms,
                        )
                    )
        utterances.sort(key=lambda u: u.begin_ms)
        return utterances
