"""
output/excel_writer.py — 多 sheet Excel 报告生成器

Sheet 布局：
  1. "ASR对比结果"     — 每行一个 URL，列为各厂商对话文本
  2. "评测结果"        — CER/WER/相似度/覆盖度/综合分（有参考文本时）
  3. "综合评测汇总"    — 各厂商平均指标 + 最优厂商推荐
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

from polyasr.providers.base import ASRResult
from polyasr.evaluation.metrics import ProviderMetrics

logger = logging.getLogger(__name__)

_HEADER_FILL = PatternFill("solid", fgColor="4472C4")
_HEADER_FONT = Font(bold=True, color="FFFFFF")
_BEST_FILL = PatternFill("solid", fgColor="E2EFDA")


@dataclass
class ReportRow:
    audio_url: str
    record_id: str | None = None
    reference_text: str | None = None
    asr_results: dict[str, ASRResult] = field(default_factory=dict)
    metrics: dict[str, ProviderMetrics] = field(default_factory=dict)
    best_provider: str | None = None


def write_report(
    rows: list[ReportRow],
    output_path: str | Path | None = None,
    providers: list[str] | None = None,
) -> Path:
    """
    生成 Excel 报告，返回文件路径。

    Args:
        rows: 待写入的数据行
        output_path: 输出路径，默认生成时间戳文件名
        providers: 提供商名称列表（决定列顺序）
    """
    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(f"asr_compare_{ts}.xlsx")
    output_path = Path(output_path)

    # 推断提供商列表
    if providers is None:
        seen: set[str] = set()
        providers = []
        for row in rows:
            for p in row.asr_results:
                if p not in seen:
                    providers.append(p)
                    seen.add(p)

    wb = openpyxl.Workbook()

    _write_asr_sheet(wb, rows, providers)
    if any(row.metrics for row in rows):
        _write_metrics_sheet(wb, rows, providers)
        _write_summary_sheet(wb, rows, providers)

    # 删除默认 Sheet
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]

    wb.save(output_path)
    logger.info("报告已保存: %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# 各 Sheet 写入
# ---------------------------------------------------------------------------

def _write_asr_sheet(wb: openpyxl.Workbook, rows: list[ReportRow], providers: list[str]) -> None:
    ws = wb.create_sheet("ASR对比结果")
    # 每个厂商生成两列：说话人1=客服 / 说话人1=客户
    provider_cols = []
    for p in providers:
        provider_cols.append(f"{p}(说话人1=客服)")
        provider_cols.append(f"{p}(说话人1=客户)")
    headers = ["录音URL", "record_id"] + provider_cols
    _write_header(ws, headers)
    for row in rows:
        cells: list[Any] = [row.audio_url, row.record_id or ""]
        for p in providers:
            result = row.asr_results.get(p)
            if result and not result.error:
                cells.append(_render_roles(result, spk1_is_kefu=True))
                cells.append(_render_roles(result, spk1_is_kefu=False))
            elif result and result.error:
                err = f"[错误] {result.error}"
                cells.extend([err, err])
            else:
                cells.extend(["", ""])
        ws.append(cells)
    _auto_width(ws)


def _write_metrics_sheet(wb: openpyxl.Workbook, rows: list[ReportRow], providers: list[str]) -> None:
    ws = wb.create_sheet("评测结果")
    sub_cols = ["相似度", "覆盖度", "CER", "WER", "综合分", "耗时(秒)"]
    headers = ["录音URL"] + [f"{p}-{c}" for p in providers for c in sub_cols]
    _write_header(ws, headers)
    for row in rows:
        cells: list[Any] = [row.audio_url]
        for p in providers:
            m = row.metrics.get(p)
            if m and not m.error:
                cells.extend([
                    _fmt(m.similarity), _fmt(m.coverage),
                    _fmt(m.cer), _fmt(m.wer),
                    _fmt(m.composite_score),
                    _fmt(m.duration_seconds, 1),
                ])
            else:
                cells.extend([""] * len(sub_cols))
        ws.append(cells)
    _auto_width(ws)


def _write_summary_sheet(wb: openpyxl.Workbook, rows: list[ReportRow], providers: list[str]) -> None:
    ws = wb.create_sheet("综合评测汇总")
    headers = ["厂商", "平均相似度", "平均覆盖度", "平均CER", "平均WER", "平均综合分", "有效样本数"]
    _write_header(ws, headers)

    best_score = -1.0
    best_provider = ""
    for p in providers:
        vals = [r.metrics[p] for r in rows if p in r.metrics and not r.metrics[p].error]
        n = len(vals)
        if n == 0:
            ws.append([p, "", "", "", "", "", 0])
            continue
        avg_sim = sum(m.similarity or 0 for m in vals) / n
        avg_cov = sum(m.coverage or 0 for m in vals) / n
        avg_cer = sum(m.cer or 1 for m in vals) / n
        avg_wer = sum(m.wer or 1 for m in vals) / n
        avg_comp = sum(m.composite_score or 0 for m in vals) / n
        ws.append([p, _fmt(avg_sim), _fmt(avg_cov), _fmt(avg_cer), _fmt(avg_wer), _fmt(avg_comp), n])
        if avg_comp > best_score:
            best_score = avg_comp
            best_provider = p

    ws.append([])
    ws.append(["推荐最优厂商", best_provider, f"综合分={_fmt(best_score)}"])
    _auto_width(ws)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _render_roles(result: ASRResult, spk1_is_kefu: bool = True) -> str:
    """
    将 utterances 按角色映射重新格式化。

    spk1_is_kefu=True  → 说话人1/0 → 客服，其余 → 客户
    spk1_is_kefu=False → 说话人1/0 → 客户，其余 → 客服

    没有 utterances 时退回字符串替换 conversation_text。
    """
    if result.utterances:
        # 取所有说话人 ID，排序后按序分配角色
        spk_ids = sorted({u.speaker_id for u in result.utterances},
                         key=lambda x: (len(x), x))
        if len(spk_ids) >= 2:
            first, second = spk_ids[0], spk_ids[1]
            if spk1_is_kefu:
                role_map = {first: "客服", second: "客户"}
            else:
                role_map = {first: "客户", second: "客服"}
        elif len(spk_ids) == 1:
            role_map = {spk_ids[0]: "客服" if spk1_is_kefu else "客户"}
        else:
            return result.conversation_text or ""

        lines = []
        for u in result.utterances:
            role = role_map.get(u.speaker_id, f"说话人{u.speaker_id}")
            lines.append(f"{role}: {u.text}")
        return "\n".join(lines)

    # fallback：直接做字符串替换
    text = result.conversation_text or ""
    if spk1_is_kefu:
        text = text.replace("说话人1:", "客服:").replace("说话人0:", "客服:")
        text = text.replace("说话人2:", "客户:").replace("说话人3:", "客户:")
    else:
        text = text.replace("说话人1:", "客户:").replace("说话人0:", "客户:")
        text = text.replace("说话人2:", "客服:").replace("说话人3:", "客服:")
    return text

def _write_header(ws, headers: list[str]) -> None:
    ws.append(headers)
    for cell in ws[1]:
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center")


def _auto_width(ws, max_width: int = 60) -> None:
    for col in ws.columns:
        width = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_width, width + 4)


def _fmt(v: float | None, ndigits: int = 4) -> str | float:
    if v is None:
        return ""
    return round(v, ndigits)
