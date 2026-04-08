"""
providers/biaobei.py — 标贝科技 ASR（data-baker.com）

OAuth2 client_credentials 认证，token 2h 缓存。
左右声道结果合并按时间排序返回。
密钥通过 BiaobeiSettings 注入。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from polyasr.config.settings import get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)

_TOKEN_URL = "https://openapi.data-baker.com/oauth/2.0/token"
_TASK_URL = "https://asr.data-baker.com/asr/starttask"
_RESULT_URL = "https://asr.data-baker.com/asr/taskresult"

# 任务状态码
_STATUS_DONE = 20000
_STATUS_PROCESSING = {20001, 20005}


@dataclass
class BiaobeiSettings:
    client_id: str = field(default="")
    client_secret: str = field(default="")


class BiaobeiProvider:
    """标贝科技 ASR 提供商。"""

    provider_name = "biaobei"

    def __init__(self, settings: BiaobeiSettings | None = None) -> None:
        if settings is None:
            import os
            self._s = BiaobeiSettings(
                client_id=os.environ.get("BIAOBEI_CLIENT_ID", ""),
                client_secret=os.environ.get("BIAOBEI_CLIENT_SECRET", ""),
            )
        else:
            self._s = settings
        self._access_token: str | None = None
        self._token_time: float = 0.0
        self._token_ttl: float = 7200.0

    # ------------------------------------------------------------------
    # Token 管理
    # ------------------------------------------------------------------

    def _get_token(self) -> str:
        """获取 access_token，带 2h 缓存。"""
        if self._access_token and time.time() - self._token_time < self._token_ttl - 60:
            return self._access_token
        url = (
            f"{_TOKEN_URL}?grant_type=client_credentials"
            f"&client_id={self._s.client_id}"
            f"&client_secret={self._s.client_secret}"
        )
        r = requests.post(url, timeout=15, verify=False)
        r.raise_for_status()
        data = r.json()
        token = data.get("access_token")
        if not token:
            raise ProviderError(f"标贝获取 token 失败: {data}")
        self._access_token = token
        self._token_time = time.time()
        expires_in = data.get("expires_in")
        if expires_in:
            self._token_ttl = float(expires_in)
        logger.info("标贝 access_token 已刷新")
        return self._access_token

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def submit(
        self,
        audio_url: str,
        audio_format: str = "wav",
        sample_rate: str = "16000",
        domain: str = "general",
        **_: Any,
    ) -> str:
        """提交识别任务，返回 task_id。"""
        headers = {
            "access_token": self._get_token(),
            "audio_format": audio_format,
            "sample_rate": sample_rate,
            "domain": domain,
            "file_url": audio_url,
            "auto_split": "true",
            "enable_itn": "true",
        }
        for attempt in range(3):
            r = requests.post(_TASK_URL, headers=headers, timeout=30, verify=False)
            r.raise_for_status()
            data = r.json()
            code = data.get("code")
            if code == 20000:
                task_id = data.get("taskid", "")
                logger.info("标贝任务已提交 task_id=%s", task_id)
                return task_id
            if code == 40001:  # 认证超限，刷新 token 重试
                self._access_token = None
                headers["access_token"] = self._get_token()
                time.sleep(2 ** attempt)
                continue
            raise ProviderError(f"标贝提交失败 code={code}: {data}")
        raise ProviderError("标贝提交达到最大重试次数")

    def poll(
        self,
        task_id: str,
        max_seconds: float | None = None,
        audio_url: str = "",
        **_: Any,
    ) -> ASRResult:
        limit = max_seconds or get_settings().max_poll_seconds
        start = time.monotonic()
        interval = get_settings().poll_interval_seconds

        while True:
            time.sleep(interval)
            headers = {"access_token": self._get_token(), "taskid": task_id}
            r = requests.post(_RESULT_URL, headers=headers, timeout=30, verify=False)
            r.raise_for_status()
            data = r.json()
            code = data.get("code")
            logger.debug("标贝轮询 task_id=%s code=%s", task_id, code)

            if code == _STATUS_DONE:
                utterances = self._parse_result(data)
                return ASRResult(
                    provider=self.provider_name,
                    audio_url=audio_url,
                    utterances=utterances,
                    full_text=build_full_text(utterances),
                    conversation_text=build_conversation_text(utterances),
                    task_id=task_id,
                )
            if code == 40001:  # token 过期，刷新
                self._access_token = None
                continue
            if code not in _STATUS_PROCESSING:
                raise ProviderError(f"标贝识别失败 code={code}: {data}")
            if time.monotonic() - start > limit:
                raise ProviderTimeoutError(f"标贝超时 {limit}s task_id={task_id}")

    def recognize(self, audio_url: str, **kwargs: Any) -> ASRResult:
        # 自动检测采样率和格式
        fmt = audio_url.rsplit(".", 1)[-1].lower().split("?")[0]
        if fmt not in ("wav", "mp3", "m4a", "aac", "ogg", "flac"):
            fmt = "wav"
        kwargs.setdefault("audio_format", fmt)
        task_id = self.submit(audio_url, **kwargs)
        return self.poll(task_id, audio_url=audio_url, **kwargs)

    # ------------------------------------------------------------------
    # 结果解析
    # ------------------------------------------------------------------

    def _parse_result(self, data: dict) -> list[Utterance]:
        """合并左右声道结果，按时间排序。"""
        left = data.get("left_result") or []
        right = data.get("right_result") or []

        utterances: list[Utterance] = []
        for channel_id, items in ((0, left), (1, right)):
            for item in items:
                if not item:
                    continue
                text = str(item.get("result", "")).strip()
                if not text:
                    continue
                begin_ms = int(float(item.get("sos", 0)) * 1000)
                end_ms = int(float(item.get("eos", 0)) * 1000)
                utterances.append(
                    Utterance(
                        text=text,
                        speaker_id=str(channel_id + 1),
                        channel_id=channel_id,
                        begin_ms=begin_ms,
                        end_ms=end_ms,
                        raw=item,
                    )
                )
        utterances.sort(key=lambda u: u.begin_ms)
        return utterances
