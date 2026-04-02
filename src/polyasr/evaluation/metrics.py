"""
evaluation/metrics.py — 准确率指标计算

指标：
- similarity: TF-IDF 余弦相似度（0-1）
- coverage:   ASR 字符数 / 参考字符数（衡量漏识别率）
- cer:        字符错误率（jiwer）
- wer:        词错误率（jiwer，基于 jieba 分词）
- composite:  综合分（sim*0.5 + cov*0.2 + (1-cer)*0.15 + (1-wer)*0.15）
"""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from polyasr.evaluation.text_utils import (
    preprocess_chinese_text,
    strip_speaker_labels,
    normalize_for_cer,
)


@dataclass
class ProviderMetrics:
    provider: str
    similarity: float | None = None
    coverage: float | None = None
    cer: float | None = None
    wer: float | None = None
    duration_seconds: float | None = None
    composite_score: float | None = None
    error: str | None = None


def compute_similarity(asr_text: str, ref_text: str) -> float:
    """TF-IDF 余弦相似度。"""
    p1 = preprocess_chinese_text(strip_speaker_labels(asr_text))
    p2 = preprocess_chinese_text(strip_speaker_labels(ref_text))
    if not p1 or not p2:
        return 0.0
    try:
        vec = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"[^\s]+",
            max_features=5000,
            norm="l2",
        )
        mat = vec.fit_transform([p1, p2])
        return float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except Exception:
        return 0.0


def compute_coverage(asr_text: str, ref_text: str) -> float:
    """覆盖率 = len(asr_chars) / len(ref_chars)，上限 1.0。"""
    asr_clean = re.sub(r"\s+", "", strip_speaker_labels(asr_text)) if asr_text else ""
    ref_clean = re.sub(r"\s+", "", strip_speaker_labels(ref_text)) if ref_text else ""
    if not ref_clean:
        return 0.0
    return min(1.0, len(asr_clean) / len(ref_clean))


def compute_cer(asr_text: str, ref_text: str) -> float:
    """字符错误率（jiwer）。"""
    try:
        import jiwer
        ref_norm = normalize_for_cer(ref_text)
        asr_norm = normalize_for_cer(asr_text)
        if not ref_norm:
            return 1.0
        return float(jiwer.cer(ref_norm, asr_norm))
    except Exception:
        return 1.0


def compute_wer(asr_text: str, ref_text: str) -> float:
    """词错误率（jiwer，基于 jieba 分词）。"""
    try:
        import jiwer
        from polyasr.evaluation.text_utils import preprocess_chinese_text, strip_speaker_labels
        ref_words = preprocess_chinese_text(strip_speaker_labels(ref_text))
        asr_words = preprocess_chinese_text(strip_speaker_labels(asr_text))
        if not ref_words:
            return 1.0
        return float(jiwer.wer(ref_words, asr_words))
    except Exception:
        return 1.0


def compute_composite(
    similarity: float | None,
    coverage: float | None,
    cer: float | None,
    wer: float | None,
) -> float | None:
    """综合分（需要所有指标非 None）。"""
    if any(v is None for v in (similarity, coverage, cer, wer)):
        return None
    return (
        (similarity or 0.0) * 0.5
        + (coverage or 0.0) * 0.2
        + (1.0 - min(1.0, cer or 1.0)) * 0.15
        + (1.0 - min(1.0, wer or 1.0)) * 0.15
    )


def compute_metrics(
    asr_text: str,
    ref_text: str,
    provider: str,
    duration_seconds: float | None = None,
) -> ProviderMetrics:
    """一次性计算所有指标。"""
    if not asr_text or not ref_text:
        return ProviderMetrics(provider=provider, error="文本为空")
    try:
        sim = compute_similarity(asr_text, ref_text)
        cov = compute_coverage(asr_text, ref_text)
        cer = compute_cer(asr_text, ref_text)
        wer = compute_wer(asr_text, ref_text)
        comp = compute_composite(sim, cov, cer, wer)
        return ProviderMetrics(
            provider=provider,
            similarity=sim,
            coverage=cov,
            cer=cer,
            wer=wer,
            duration_seconds=duration_seconds,
            composite_score=comp,
        )
    except Exception as exc:
        return ProviderMetrics(provider=provider, error=str(exc))


import re  # noqa: E402 — 放在文件末尾避免循环导入警告
