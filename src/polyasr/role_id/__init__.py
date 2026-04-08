"""
role_id/__init__.py — 角色识别模块入口

用法：
    from polyasr.role_id import RoleClassifier, RoleEnsemble, get_llm_adapter
    classifier = RoleClassifier(get_llm_adapter("deepseek"))
    result = classifier.classify(asr_result)

    ensemble = RoleEnsemble(["deepseek", "qwen", "claude"])
    result = ensemble.classify(asr_result)
"""
from polyasr.role_id.classifier import (
    RoleClassifier,
    DeepSeekClassifier,   # 向后兼容别名
    SpeakerRole,
    RoleClassificationResult,
)
from polyasr.role_id.ensemble import RoleEnsemble, EnsembleResult
from polyasr.role_id.llm_adapters import get_llm_adapter

__all__ = [
    "RoleClassifier",
    "DeepSeekClassifier",
    "SpeakerRole",
    "RoleClassificationResult",
    "RoleEnsemble",
    "EnsembleResult",
    "get_llm_adapter",
]
