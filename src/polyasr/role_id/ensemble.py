"""
role_id/ensemble.py — 多 LLM 适配器并行角色识别

将同一段对话文本并行发给多个 LLM，对比各家的角色识别结果，
输出统一的 EnsembleResult（含每个模型的原始输出和解析后的角色映射）。

原始文件：model/role_anay_comb_model.py

用法：
    from polyasr.role_id.ensemble import RoleEnsemble
    ensemble = RoleEnsemble(["deepseek", "qwen", "claude"])
    result = ensemble.classify(asr_result)
    print(result.majority_roles)   # 多数表决结果
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from polyasr.config.prompts import ROLE_CONFIRM
from polyasr.providers.base import ASRResult
from polyasr.role_id.classifier import RoleClassifier, RoleClassificationResult, SpeakerRole
from polyasr.role_id.llm_adapters import get_llm_adapter

logger = logging.getLogger(__name__)


@dataclass
class EnsembleResult:
    audio_url: str
    results: dict[str, RoleClassificationResult]   # adapter_name → 单模型结果
    majority_roles: list[SpeakerRole]               # 多数表决角色
    error: str | None = None


class RoleEnsemble:
    """多 LLM 并行角色识别，结果取多数表决。

    Args:
        adapter_names: 适配器名称列表，如 ["deepseek", "qwen", "claude"]
        max_workers: 并发线程数（默认与适配器数量相同）
    """

    def __init__(
        self,
        adapter_names: list[str] | None = None,
        max_workers: int | None = None,
    ) -> None:
        if adapter_names is None:
            adapter_names = ["deepseek"]
        self._classifiers: dict[str, RoleClassifier] = {
            name: RoleClassifier(get_llm_adapter(name))
            for name in adapter_names
        }
        self._max_workers = max_workers or len(adapter_names)

    # ------------------------------------------------------------------ #
    # 公共接口                                                              #
    # ------------------------------------------------------------------ #

    def classify(
        self,
        asr_result: ASRResult,
        prompt: str = ROLE_CONFIRM,
    ) -> EnsembleResult:
        """并行识别，返回各模型结果及多数表决角色。"""
        results: dict[str, RoleClassificationResult] = {}

        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {
                pool.submit(clf.classify, asr_result, prompt): name
                for name, clf in self._classifiers.items()
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as exc:
                    logger.error("适配器 %s 识别失败: %s", name, exc)

        majority = self._majority_vote(results)
        return EnsembleResult(
            audio_url=asr_result.audio_url,
            results=results,
            majority_roles=majority,
        )

    def classify_batch(
        self,
        asr_results: list[ASRResult],
        prompt: str = ROLE_CONFIRM,
    ) -> list[EnsembleResult]:
        return [self.classify(r, prompt) for r in asr_results]

    # ------------------------------------------------------------------ #
    # 多数表决                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _majority_vote(
        results: dict[str, RoleClassificationResult],
    ) -> list[SpeakerRole]:
        """对所有模型结果按 speaker_label 投票，取得票最多的 role。"""
        # votes[speaker_label][role] = 票数
        votes: dict[str, dict[str, int]] = {}
        for res in results.values():
            for sr in res.roles:
                votes.setdefault(sr.speaker_label, {})
                votes[sr.speaker_label][sr.role] = (
                    votes[sr.speaker_label].get(sr.role, 0) + 1
                )
        majority: list[SpeakerRole] = []
        for label, role_counts in votes.items():
            best_role = max(role_counts, key=role_counts.get)  # type: ignore[arg-type]
            majority.append(SpeakerRole(speaker_label=label, role=best_role))
        return majority
