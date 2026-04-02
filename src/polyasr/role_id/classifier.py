"""
role_id/classifier.py — 基于 DeepSeek 的说话人角色识别

将 ASRResult 的 conversation_text 发给 DeepSeek，返回每个说话人是销售还是客户。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from polyasr.config.settings import DeepSeekSettings, get_settings
from polyasr.config.prompts import ROLE_CONFIRM
from polyasr.providers.base import ASRResult

logger = logging.getLogger(__name__)


@dataclass
class SpeakerRole:
    speaker_label: str   # "说话人1"、"说话人0" 等
    role: str            # "销售" 或 "客户"


@dataclass
class RoleClassificationResult:
    audio_url: str
    roles: list[SpeakerRole]
    labeled_text: str        # 替换说话人标签后的对话文本
    raw_output: str          # LLM 原始输出
    error: str | None = None


class DeepSeekClassifier:
    """使用 DeepSeek 大模型识别通话中的销售/客户角色。"""

    def __init__(self, settings: DeepSeekSettings | None = None) -> None:
        self._s = settings or get_settings().deepseek

    def _make_client(self):
        from openai import OpenAI
        return OpenAI(api_key=self._s.api_key, base_url=self._s.base_url)

    def classify(self, asr_result: ASRResult, prompt: str = ROLE_CONFIRM) -> RoleClassificationResult:
        """对单条 ASRResult 进行角色识别。"""
        text = asr_result.conversation_text
        if not text or not text.strip():
            return RoleClassificationResult(
                audio_url=asr_result.audio_url,
                roles=[],
                labeled_text="",
                raw_output="",
                error="对话文本为空",
            )
        try:
            client = self._make_client()
            completion = client.chat.completions.create(
                model=self._s.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ],
                temperature=self._s.temperature,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or ""
            roles = self._parse_roles(raw)
            labeled = self._apply_labels(text, roles)
            return RoleClassificationResult(
                audio_url=asr_result.audio_url,
                roles=roles,
                labeled_text=labeled,
                raw_output=raw,
            )
        except Exception as exc:
            logger.exception("DeepSeek 角色识别失败: %s", exc)
            return RoleClassificationResult(
                audio_url=asr_result.audio_url,
                roles=[],
                labeled_text=text,
                raw_output="",
                error=str(exc),
            )

    def classify_batch(
        self, asr_results: list[ASRResult], prompt: str = ROLE_CONFIRM
    ) -> list[RoleClassificationResult]:
        return [self.classify(r, prompt) for r in asr_results]

    # ------------------------------------------------------------------
    # 解析 LLM 输出
    # ------------------------------------------------------------------

    def _parse_roles(self, raw: str) -> list[SpeakerRole]:
        """从 JSON 输出中提取角色映射。"""
        roles: list[SpeakerRole] = []
        try:
            # 尝试提取 JSON（有时 LLM 会在 JSON 外加文字）
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return roles
            data: dict = json.loads(match.group())
            for key, value in data.items():
                if key in ("置信度", "依据"):
                    continue
                if isinstance(value, str) and value in ("销售", "客户"):
                    roles.append(SpeakerRole(speaker_label=key, role=value))
        except Exception:
            pass
        return roles

    def _apply_labels(self, text: str, roles: list[SpeakerRole]) -> str:
        """将文本中的说话人X 替换为 销售/客户。"""
        if not roles:
            return text
        role_map = {r.speaker_label: r.role for r in roles}
        lines: list[str] = []
        for line in text.splitlines():
            replaced = line
            for spk, role in role_map.items():
                replaced = replaced.replace(spk, role)
            lines.append(replaced)
        return "\n".join(lines)
