"""
providers/volcano.py — 火山引擎 ASR（ByteDance）

支持 v1（HTTP Bearer）和 v3（X-Api-* headers）两个 API 版本。
所有密钥通过 VolcanoSettings 注入，代码中无硬编码值。
"""
from __future__ import annotations

import json
import time
import uuid
import logging
from typing import Any

import requests

from polyasr.config.settings import VolcanoSettings, get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)

_V1_BASE = "https://openspeech.bytedance.com/api/v1/auc"
_V3_SUBMIT = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit"
_V3_QUERY = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/query"
_V3_RESOURCE_ID = "volc.bigasr.auc"


class VolcanoProvider:
    """火山引擎 ASR 提供商（支持 v1 / v3）。"""

    provider_name = "volcano"

    def __init__(self, settings: VolcanoSettings | None = None) -> None:
        self._s = settings or get_settings().volcano

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def submit(self, audio_url: str, audio_format: str = "mp3", **_: Any) -> str:
        if self._s.api_version.lower() == "v3":
            return self._submit_v3(audio_url, audio_format)
        return self._submit_v1(audio_url, audio_format)

    def poll(
        self,
        task_id: str,
        max_seconds: float | None = None,
        audio_url: str = "",
        **_: Any,
    ) -> ASRResult:
        limit = max_seconds or get_settings().max_poll_seconds
        if self._s.api_version.lower() == "v3":
            return self._poll_v3(task_id, limit, audio_url)
        return self._poll_v1(task_id, limit, audio_url)

    def recognize(self, audio_url: str, **kwargs: Any) -> ASRResult:
        task_id = self.submit(audio_url, **kwargs)
        return self.poll(task_id, audio_url=audio_url, **kwargs)

    # ------------------------------------------------------------------
    # v1 实现
    # ------------------------------------------------------------------

    def _v1_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer; {self._s.token}"}

    def _submit_v1(self, audio_url: str, audio_format: str) -> str:
        body = {
            "app": {
                "appid": self._s.app_id,
                "token": self._s.token,
                "cluster": self._s.cluster,
            },
            "user": {"uid": "polyasr"},
            "audio": {"format": audio_format, "url": audio_url},
            "additions": {
                "channel_split": "True",
                "enable_query": "True",
                "language": "zh-CN",
                "use_itn": "True",
                "use_punc": "True",
                "with_speaker_info": "True",
            },
        }
        r = requests.post(
            f"{_V1_BASE}/submit",
            data=json.dumps(body),
            headers=self._v1_headers(),
            timeout=30,
        )
        r.raise_for_status()
        resp = r.json().get("resp", {})
        task_id = resp.get("id")
        if not task_id:
            raise ProviderError(f"Volcano v1 submit: 未返回 task_id，响应={resp}")
        logger.info("Volcano v1 任务已提交 task_id=%s", task_id)
        return task_id

    def _poll_v1(self, task_id: str, max_seconds: float, audio_url: str) -> ASRResult:
        start = time.monotonic()
        interval = get_settings().poll_interval_seconds
        while True:
            time.sleep(interval)
            body = {
                "appid": self._s.app_id,
                "token": self._s.token,
                "id": task_id,
                "cluster": self._s.cluster,
            }
            r = requests.post(
                f"{_V1_BASE}/query",
                data=json.dumps(body),
                headers=self._v1_headers(),
                timeout=30,
            )
            r.raise_for_status()
            resp = r.json().get("resp", {})
            code = str(resp.get("code", ""))
            logger.debug("Volcano v1 轮询 task_id=%s code=%s", task_id, code)
            if code == "1000":
                utterances_raw = resp.get("utterances", [])
                return self._build_result(task_id, audio_url, utterances_raw, "v1")
            if int(code) < 2000:
                raise ProviderError(f"Volcano v1 识别失败: {resp.get('message')}")
            if time.monotonic() - start > max_seconds:
                raise ProviderTimeoutError(f"Volcano v1 超时 {max_seconds}s task_id={task_id}")

    # ------------------------------------------------------------------
    # v3 实现
    # ------------------------------------------------------------------

    def _v3_headers(self, request_id: str) -> dict[str, str]:
        return {
            "X-Api-App-Key": self._s.app_id,
            "X-Api-Access-Key": self._s.token,
            "X-Api-Resource-Id": _V3_RESOURCE_ID,
            "X-Api-Request-Id": request_id,
            "X-Api-Sequence": "-1",
            "Content-Type": "application/json",
        }

    def _submit_v3(self, audio_url: str, audio_format: str) -> str:
        request_id = str(uuid.uuid4())
        body = {
            "user": {"uid": "polyasr"},
            "audio": {"format": audio_format, "url": audio_url},
            "request": {
                "model_name": "bigmodel",
                "enable_itn": True,
                "enable_punc": True,
                "enable_speaker_info": True,
                "enable_channel_split": True,
                "show_utterances": True,
                "vad_segment": True,
            },
        }
        r = requests.post(
            _V3_SUBMIT,
            json=body,
            headers=self._v3_headers(request_id),
            timeout=30,
        )
        status_code = r.headers.get("X-Api-Status-Code")
        if status_code != "20000000":
            raise ProviderError(
                f"Volcano v3 提交失败: status={status_code} msg={r.headers.get('X-Api-Message')}"
            )
        logger.info("Volcano v3 任务已提交 request_id=%s", request_id)
        return request_id

    def _poll_v3(self, task_id: str, max_seconds: float, audio_url: str) -> ASRResult:
        start = time.monotonic()
        interval = get_settings().poll_interval_seconds
        while True:
            time.sleep(interval)
            headers = {
                "X-Api-App-Key": self._s.app_id,
                "X-Api-Access-Key": self._s.token,
                "X-Api-Resource-Id": _V3_RESOURCE_ID,
                "X-Api-Request-Id": task_id,
                "Content-Type": "application/json",
            }
            r = requests.post(_V3_QUERY, json={}, headers=headers, timeout=30)
            status_code = r.headers.get("X-Api-Status-Code")
            logger.debug("Volcano v3 轮询 task_id=%s status=%s", task_id, status_code)
            if status_code == "20000000" and r.text:
                data = r.json()
                result = data.get("result")
                if result:
                    utterances_raw = result.get("utterances", [])
                    return self._build_result(task_id, audio_url, utterances_raw, "v3")
            elif status_code not in ("20000001", "20000002"):
                raise ProviderError(
                    f"Volcano v3 识别失败: status={status_code} msg={r.headers.get('X-Api-Message')}"
                )
            if time.monotonic() - start > max_seconds:
                raise ProviderTimeoutError(f"Volcano v3 超时 {max_seconds}s task_id={task_id}")

    # ------------------------------------------------------------------
    # 结果格式化
    # ------------------------------------------------------------------

    def _build_result(
        self,
        task_id: str,
        audio_url: str,
        utterances_raw: list[dict],
        api_ver: str,
    ) -> ASRResult:
        # 判断是否双声道
        channels = {
            u.get("additions", {}).get("channel_id")
            for u in utterances_raw
            if u.get("additions", {}).get("channel_id") is not None
        }
        is_dual = len(channels) > 1

        utterances: list[Utterance] = []
        for u in sorted(utterances_raw, key=lambda x: float(x.get("start_time", 0))):
            additions = u.get("additions", {})
            if is_dual:
                ch = additions.get("channel_id", 0)
                spk = str(ch)
            else:
                spk = str(additions.get("speaker", 1))
                ch = None

            utterances.append(
                Utterance(
                    text=u.get("text", ""),
                    speaker_id=spk,
                    channel_id=int(ch) if ch is not None else None,
                    begin_ms=int(float(u.get("start_time", 0)) * 1000),
                    end_ms=int(float(u.get("end_time", 0)) * 1000),
                    raw=u,
                )
            )

        return ASRResult(
            provider=self.provider_name,
            audio_url=audio_url,
            utterances=utterances,
            full_text=build_full_text(utterances),
            conversation_text=build_conversation_text(utterances),
            task_id=task_id,
        )
