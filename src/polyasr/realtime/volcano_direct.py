"""
realtime/volcano_direct.py — 火山引擎 v3 直连（zijieapi.com）

与 providers/volcano.py 的区别：
- 使用 openspeech-direct.zijieapi.com 直连域名（低延迟）
- 只支持 v3 API
- 通过 get_settings().volcano 读取密钥，无需重复配置

适用：对延迟敏感、希望绕开 CDN 的场景。
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

import requests

from polyasr.config.settings import get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)

_DIRECT_SUBMIT = "https://openspeech-direct.zijieapi.com/api/v3/auc/bigmodel/submit"
_DIRECT_QUERY = "https://openspeech-direct.zijieapi.com/api/v3/auc/bigmodel/query"
_RESOURCE_ID = "volc.bigasr.auc"


class VolcanoDirectProvider:
    """火山引擎 v3 直连提供商（低延迟域名）。"""

    provider_name = "volcano_direct"

    def __init__(self) -> None:
        self._s = get_settings().volcano

    def _headers(self, request_id: str) -> dict[str, str]:
        return {
            "X-Api-App-Key": self._s.app_id,
            "X-Api-Access-Key": self._s.token,
            "X-Api-Resource-Id": _RESOURCE_ID,
            "X-Api-Request-Id": request_id,
            "X-Api-Sequence": "-1",
            "Content-Type": "application/json",
        }

    def transcribe(self, audio_url_or_path: str, audio_format: str = "mp3", **kwargs: Any) -> ASRResult:
        """提交任务并轮询，同步返回结果。"""
        request_id = str(uuid.uuid4())
        body = {
            "user": {"uid": "polyasr"},
            "audio": {"format": audio_format, "url": audio_url_or_path},
            "request": {
                "model_name": "bigmodel",
                "enable_itn": True,
                "enable_punc": True,
                "enable_speaker_info": True,
                "enable_channel_split": True,
                "show_utterances": True,
                "vad_segment": True,
                "corpus": {"correct_table_name": "", "context": ""},
            },
        }
        r = requests.post(
            _DIRECT_SUBMIT,
            data=json.dumps(body),
            headers=self._headers(request_id),
            timeout=30,
        )
        status_code = r.headers.get("X-Api-Status-Code")
        if status_code != "20000000":
            raise ProviderError(
                f"火山直连提交失败: status={status_code} msg={r.headers.get('X-Api-Message')}"
            )
        logger.info("火山直连任务已提交 request_id=%s", request_id)

        # 轮询
        settings = get_settings()
        limit = settings.max_poll_seconds
        interval = settings.poll_interval_seconds
        start = time.monotonic()

        while True:
            time.sleep(interval)
            query_headers = {
                "X-Api-App-Key": self._s.app_id,
                "X-Api-Access-Key": self._s.token,
                "X-Api-Resource-Id": _RESOURCE_ID,
                "X-Api-Request-Id": request_id,
                "Content-Type": "application/json",
            }
            resp = requests.post(_DIRECT_QUERY, json={}, headers=query_headers, timeout=30)
            code = resp.headers.get("X-Api-Status-Code")
            logger.debug("火山直连轮询 request_id=%s status=%s", request_id, code)

            if code == "20000000" and resp.text:
                data = resp.json()
                result = data.get("result")
                if result:
                    utterances = self._build_utterances(result.get("utterances", []))
                    return ASRResult(
                        provider=self.provider_name,
                        audio_url=audio_url_or_path,
                        utterances=utterances,
                        full_text=build_full_text(utterances),
                        conversation_text=build_conversation_text(utterances),
                        task_id=request_id,
                    )
            elif code not in ("20000001", "20000002"):
                raise ProviderError(
                    f"火山直连识别失败: status={code} msg={resp.headers.get('X-Api-Message')}"
                )
            if time.monotonic() - start > limit:
                raise ProviderTimeoutError(f"火山直连超时 {limit}s request_id={request_id}")

    def _build_utterances(self, utterances_raw: list[dict]) -> list[Utterance]:
        channels = {
            u.get("additions", {}).get("channel_id")
            for u in utterances_raw
            if u.get("additions", {}).get("channel_id") is not None
        }
        is_dual = len(channels) > 1
        result: list[Utterance] = []
        for u in sorted(utterances_raw, key=lambda x: float(x.get("start_time", 0))):
            additions = u.get("additions", {})
            if is_dual:
                ch = additions.get("channel_id", 0)
                spk = str(ch)
            else:
                spk = str(additions.get("speaker", 1))
                ch = None
            result.append(
                Utterance(
                    text=u.get("text", ""),
                    speaker_id=spk,
                    channel_id=int(ch) if ch is not None else None,
                    begin_ms=int(float(u.get("start_time", 0)) * 1000),
                    end_ms=int(float(u.get("end_time", 0)) * 1000),
                    raw=u,
                )
            )
        return result
