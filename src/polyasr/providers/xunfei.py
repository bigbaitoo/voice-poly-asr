"""
providers/xunfei.py — 讯飞 ASR

使用 HMAC-SHA1 签名认证，HTTP 提交 URL 链接，轮询获取结果。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
import urllib.parse
from typing import Any

import requests

from polyasr.config.settings import XunfeiSettings, get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)

_API_UPLOAD = "/upload"
_API_RESULT = "/getResult"

# 任务状态码（0-3 = 处理中，4 = 完成，5 = 失败）
_STATUS_DONE = 4
_STATUS_IN_PROGRESS = frozenset({0, 1, 2, 3})


class XunfeiProvider:
    """讯飞 ASR 提供商。"""

    provider_name = "xunfei"

    def __init__(self, settings: XunfeiSettings | None = None) -> None:
        self._s = settings or get_settings().xunfei

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def submit(self, audio_url: str, role_separation: bool = False, **kwargs: Any) -> str:
        """上传音频 URL，返回 orderId。role_separation=True 启用角色分离（需付费套餐）。"""
        ts = str(int(time.time()))
        signa = self._generate_signa(ts)
        params: dict[str, Any] = {
            "appId": self._s.app_id,
            "signa": signa,
            "ts": ts,
            "fileName": audio_url.split("/")[-1].split("?")[0] or "audio.mp3",
            "fileSize": "10000",
            "duration": "200",
            "language": "cn",
            "audioMode": "urlLink",
            "languageType": 2,
            "audioUrl": urllib.parse.quote(audio_url, safe=""),
            "eng_vad_mdn": 2,
        }
        if role_separation:
            params.update({"roleType": 1, "roleNum": 2, "trackMode": 2})
        url = self._s.host + _API_UPLOAD + "?" + urllib.parse.urlencode(params)
        r = requests.post(
            url,
            headers={"Content-Type": "application/json; charset=UTF-8"},
            timeout=30,
        )
        result = r.json()
        if str(result.get("code", "")) != "000000":
            raise ProviderError(f"讯飞上传失败: {result.get('descInfo')}")
        order_id = result["content"]["orderId"]
        logger.info("讯飞任务已提交 orderId=%s", order_id)
        return order_id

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
            # 每次轮询重新生成签名，避免 ts 过期导致静默失败
            ts = str(int(time.time()))
            signa = self._generate_signa(ts)
            params = {
                "appId": self._s.app_id,
                "signa": signa,
                "ts": ts,
                "orderId": task_id,
                "resultType": "transfer",
            }
            url = self._s.host + _API_RESULT + "?" + urllib.parse.urlencode(params)
            r = requests.post(
                url,
                headers={"Content-Type": "application/json; charset=UTF-8"},
                timeout=30,
            )
            result = r.json()
            if str(result.get("code", "")) != "000000":
                raise ProviderError(f"讯飞查询失败: {result.get('descInfo')}")
            status = result["content"]["orderInfo"]["status"]
            logger.debug("讯飞轮询 orderId=%s status=%s", task_id, status)
            if status == _STATUS_DONE:
                order_result = result["content"]["orderResult"]
                utterances = self._parse_order_result(order_result)
                return ASRResult(
                    provider=self.provider_name,
                    audio_url=audio_url,
                    utterances=utterances,
                    full_text=build_full_text(utterances),
                    conversation_text=build_conversation_text(utterances),
                    task_id=task_id,
                )
            if status not in _STATUS_IN_PROGRESS and status != _STATUS_DONE:
                raise ProviderError(f"讯飞识别失败 status={status}")
            if time.monotonic() - start > limit:
                raise ProviderTimeoutError(f"讯飞超时 {limit}s orderId={task_id}")

    def recognize(self, audio_url: str, **kwargs: Any) -> ASRResult:
        task_id = self.submit(audio_url, **kwargs)
        return self.poll(task_id, audio_url=audio_url, **kwargs)

    # ------------------------------------------------------------------
    # 私有方法
    # ------------------------------------------------------------------

    def _generate_signa(self, ts: str) -> str:
        base = self._s.app_id + ts
        md5 = hashlib.md5(base.encode("utf-8")).hexdigest()
        h = hmac.new(
            self._s.api_secret.encode("utf-8"),
            md5.encode("utf-8"),
            hashlib.sha1,
        )
        return base64.b64encode(h.digest()).decode("utf-8")

    def _parse_order_result(self, order_result: str | list) -> list[Utterance]:
        if isinstance(order_result, list):
            raw_list = order_result
        else:
            try:
                raw_list = json.loads(order_result)
            except (json.JSONDecodeError, TypeError):
                return []

        items: list[dict] = []
        # 尝试 lattice2，再 lattice
        for key in ("lattice2", "lattice"):
            if key in raw_list if isinstance(raw_list, dict) else False:
                items = raw_list[key]  # type: ignore[assignment]
                break
        if not items and isinstance(raw_list, dict):
            items = raw_list.get("lattice2") or raw_list.get("lattice") or []

        utterances: list[Utterance] = []
        for item in items:
            j1b = item.get("json_1best", "{}")
            if isinstance(j1b, str):
                try:
                    j1b = json.loads(j1b)
                except json.JSONDecodeError:
                    continue
            st = j1b.get("st", {})
            if not st:
                continue
            text = "".join(
                cw.get("w", "")
                for rt in st.get("rt", [])
                for ws in rt.get("ws", [])
                for cw in ws.get("cw", [])
            )
            if not text:
                continue
            role = str(st.get("rl", "1"))
            utterances.append(
                Utterance(
                    text=text,
                    speaker_id=role,
                    channel_id=None,
                    begin_ms=int(st.get("bg", 0)),
                    end_ms=int(st.get("ed", 0)),
                    raw=item,
                )
            )
        utterances.sort(key=lambda u: u.begin_ms)
        return utterances
