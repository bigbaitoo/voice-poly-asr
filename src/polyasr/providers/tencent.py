"""
providers/tencent.py — 腾讯云 ASR

基于 tencentcloud-sdk-python，支持单声道（说话人分离）和双声道识别。
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from polyasr.config.settings import TencentSettings, get_settings
from polyasr.providers.base import (
    ASRResult, Utterance,
    ProviderError, ProviderTimeoutError,
    build_conversation_text, build_full_text,
)

logger = logging.getLogger(__name__)

_STATUS_DONE = 2
_STATUS_FAILED = 3


class TencentProvider:
    """腾讯云 ASR 提供商。"""

    provider_name = "tencent"

    def __init__(self, settings: TencentSettings | None = None) -> None:
        self._s = settings or get_settings().tencent

    def _make_client(self):
        from tencentcloud.common import credential
        from tencentcloud.common.profile.client_profile import ClientProfile
        from tencentcloud.common.profile.http_profile import HttpProfile
        from tencentcloud.asr.v20190614 import asr_client

        cred = credential.Credential(self._s.secret_id, self._s.secret_key)
        cp = ClientProfile()
        hp = HttpProfile()
        hp.endpoint = "asr.tencentcloudapi.com"
        cp.httpProfile = hp
        return asr_client.AsrClient(cred, self._s.region, cp)

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def submit(self, audio_url: str, channel_num: int = 1, **_: Any) -> str:
        from tencentcloud.asr.v20190614 import models

        client = self._make_client()
        req = models.CreateRecTaskRequest()
        params: dict[str, Any] = {
            "EngineModelType": self._s.engine_model,
            "ChannelNum": channel_num,
            "ResTextFormat": 3,
            "SourceType": 0,
            "Url": audio_url,
        }
        if self._s.hotword_list:
            params["HotwordList"] = self._s.hotword_list
        if channel_num == 1:
            params.update({"SpeakerDiarization": 1, "SpeakerNumber": 2})
        req.from_json_string(json.dumps(params))

        resp = client.CreateRecTask(req)
        result = json.loads(resp.to_json_string())
        task_id = result.get("Data", {}).get("TaskId")
        if not task_id:
            raise ProviderError(f"腾讯云创建任务失败: {result}")
        logger.info("腾讯云任务已提交 TaskId=%s", task_id)
        return str(task_id)

    def poll(
        self,
        task_id: str,
        max_seconds: float | None = None,
        audio_url: str = "",
        **_: Any,
    ) -> ASRResult:
        from tencentcloud.asr.v20190614 import models
        from tencentcloud.common.exception.tencent_cloud_sdk_exception import TencentCloudSDKException

        limit = max_seconds or get_settings().max_poll_seconds
        interval = get_settings().poll_interval_seconds
        client = self._make_client()
        req = models.DescribeTaskStatusRequest()
        req.from_json_string(json.dumps({"TaskId": int(task_id)}))
        start = time.monotonic()

        while True:
            time.sleep(interval)
            try:
                resp = client.DescribeTaskStatus(req)
            except TencentCloudSDKException as exc:
                raise ProviderError(f"腾讯云查询异常: {exc}") from exc

            result = json.loads(resp.to_json_string())
            status = result.get("Data", {}).get("Status")
            logger.debug("腾讯云轮询 TaskId=%s status=%s", task_id, status)
            if status == _STATUS_DONE:
                utterances = self._parse_result(result)
                return ASRResult(
                    provider=self.provider_name,
                    audio_url=audio_url,
                    utterances=utterances,
                    full_text=build_full_text(utterances),
                    conversation_text=build_conversation_text(utterances),
                    task_id=task_id,
                )
            if status == _STATUS_FAILED:
                raise ProviderError(
                    f"腾讯云识别失败: {result.get('Data', {}).get('ErrorMessage')}"
                )
            if time.monotonic() - start > limit:
                raise ProviderTimeoutError(f"腾讯云超时 {limit}s TaskId={task_id}")

    def recognize(self, audio_url: str, **kwargs: Any) -> ASRResult:
        task_id = self.submit(audio_url, **kwargs)
        return self.poll(task_id, audio_url=audio_url, **kwargs)

    # ------------------------------------------------------------------
    # 结果解析
    # ------------------------------------------------------------------

    def _parse_result(self, result: dict) -> list[Utterance]:
        data = result.get("Data", {})
        details = data.get("ResultDetail")
        if not details:
            # 降级：使用纯文本
            text = data.get("Result", "")
            if text:
                return [Utterance(text=text, speaker_id="1", channel_id=None, begin_ms=0, end_ms=0)]
            return []

        utterances: list[Utterance] = []
        for d in details:
            spk = d.get("SpeakerId")
            spk_str = str(spk + 1) if spk is not None else "1"
            utterances.append(
                Utterance(
                    text=d.get("FinalSentence", ""),
                    speaker_id=spk_str,
                    channel_id=int(spk) if spk is not None else None,
                    begin_ms=d.get("StartMs", 0),
                    end_ms=d.get("EndMs", 0),
                    raw=d,
                )
            )
        utterances.sort(key=lambda u: u.begin_ms)
        return utterances
