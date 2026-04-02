"""
evaluation/pipeline.py — ASR 评测完整流程

将并行执行结果 + 参考文本 + 指标计算整合为 ReportRow 列表。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from polyasr.evaluation.metrics import compute_metrics
from polyasr.executor.parallel import ParallelResult
from polyasr.output.excel_writer import ReportRow

logger = logging.getLogger(__name__)


@dataclass
class AudioRecord:
    audio_url: str
    record_id: str | None = None
    reference_text: str | None = None    # 已知参考文本（可选）


class EvaluationPipeline:
    """
    将 ParallelResult 列表转换为 ReportRow 列表（含指标）。

    用法：
        pipeline = EvaluationPipeline()
        report_rows = pipeline.run(parallel_results, audio_records)
    """

    def run(
        self,
        parallel_results: list[ParallelResult],
        audio_records: list[AudioRecord] | None = None,
    ) -> list[ReportRow]:
        # 建立 url -> AudioRecord 映射
        record_map: dict[str, AudioRecord] = {}
        if audio_records:
            record_map = {r.audio_url: r for r in audio_records}

        report_rows: list[ReportRow] = []
        for pr in parallel_results:
            record = record_map.get(pr.audio_url)
            ref_text = record.reference_text if record else None
            record_id = record.record_id if record else None

            metrics = {}
            if ref_text:
                for pname, asr_result in pr.results.items():
                    if asr_result.error:
                        continue
                    start = time.monotonic()
                    m = compute_metrics(
                        asr_result.conversation_text,
                        ref_text,
                        provider=pname,
                        duration_seconds=time.monotonic() - start,
                    )
                    metrics[pname] = m

            # 选出综合分最高的提供商
            best = None
            best_score = -1.0
            for pname, m in metrics.items():
                if m.composite_score is not None and m.composite_score > best_score:
                    best_score = m.composite_score
                    best = pname

            report_rows.append(
                ReportRow(
                    audio_url=pr.audio_url,
                    record_id=record_id,
                    reference_text=ref_text,
                    asr_results=pr.results,
                    metrics=metrics,
                    best_provider=best,
                )
            )
        return report_rows
