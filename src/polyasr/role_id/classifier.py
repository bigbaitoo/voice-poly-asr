"""
role_id/classifier.py — 说话人角色识别

将 ASRResult 的 conversation_text 发给 LLM，返回每个说话人是销售还是客户。
支持任意 LLMAdapter（DeepSeek / Qwen / Gemini / ppinfra 等）。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from polyasr.config.prompts import ROLE_CONFIRM
from polyasr.providers.base import ASRResult
from polyasr.role_id.llm_adapters.base import LLMAdapter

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


class RoleClassifier:
    """使用 LLM 识别通话中的销售/客户角色（适配器无关）。"""

    def __init__(self, adapter: LLMAdapter | None = None) -> None:
        if adapter is None:
            from polyasr.role_id.llm_adapters.openai_compat import OpenAICompatAdapter
            adapter = OpenAICompatAdapter.from_settings()
        self._adapter = adapter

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
            raw = self._adapter.chat(system=prompt, user=text)
            roles = self._parse_roles(raw)
            labeled = self._apply_labels(text, roles)
            return RoleClassificationResult(
                audio_url=asr_result.audio_url,
                roles=roles,
                labeled_text=labeled,
                raw_output=raw,
            )
        except Exception as exc:
            logger.exception("角色识别失败 adapter=%s: %s", self._adapter.adapter_name, exc)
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


# 向后兼容别名
DeepSeekClassifier = RoleClassifier
