"""
cli/compare.py — polyasr compare 命令行入口

用法：
    polyasr compare --url https://... --providers volcano,aliyun
    polyasr compare --input records.xlsx --providers all --with-metrics
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from polyasr.config.settings import get_settings
from polyasr.providers import REGISTRY, get_provider
from polyasr.executor.parallel import recognize_parallel
from polyasr.evaluation.pipeline import EvaluationPipeline, AudioRecord
from polyasr.output.excel_writer import write_report

logger = logging.getLogger(__name__)


def _setup_logging(level: str = "INFO") -> None:
    settings = get_settings()
    log_dir = Path(settings.log_dir)
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "polyasr.log", encoding="utf-8"),
        ],
    )


def _parse_providers(arg: str) -> list[str]:
    if arg.lower() == "all":
        return list(REGISTRY.keys())
    return [p.strip() for p in arg.split(",") if p.strip()]


def _load_urls_from_excel(
    path: str,
    url_column: int = 0,
    sheet: str | None = None,
    limit: int | None = None,
) -> list[str]:
    import pandas as pd
    df = pd.read_excel(path, sheet_name=sheet or 0)
    col = df.iloc[:, url_column]
    urls = [str(v) for v in col if v and str(v).startswith("http")]
    return urls[:limit] if limit else urls


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="polyasr",
        description="多厂商 ASR 并行识别与评测",
    )
    sub = parser.add_subparsers(dest="command")

    # --- compare 子命令 ---
    cp = sub.add_parser("compare", help="并行识别并可选评测")
    group = cp.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="单个音频 URL")
    group.add_argument("--input", help="Excel 文件路径（批量）")
    cp.add_argument("--url-column", type=int, default=0, help="Excel 中 URL 所在列（从 0 开始）")
    cp.add_argument("--sheet", help="Excel Sheet 名称")
    cp.add_argument("--limit", type=int, default=None, help="只处理前 N 条 URL（测试用）")
    cp.add_argument("--providers", default="volcano,aliyun", help="逗号分隔，或 all")
    cp.add_argument("--with-metrics", action="store_true", help="计算 CER/WER/相似度")
    cp.add_argument("--output", help="输出 Excel 路径")
    cp.add_argument("--log-level", default="INFO")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    _setup_logging(args.log_level)

    # 加载 URL
    if args.url:
        audio_urls = [args.url]
    else:
        audio_urls = _load_urls_from_excel(args.input, args.url_column, args.sheet, args.limit)
        if not audio_urls:
            print("[错误] Excel 中未找到有效 URL")
            sys.exit(1)

    provider_names = _parse_providers(args.providers)
    providers = [get_provider(name) for name in provider_names]
    print(f"提供商: {provider_names}，URL 数: {len(audio_urls)}")

    # 并行识别
    parallel_results = recognize_parallel(audio_urls, providers)

    # 评测（可选）
    audio_records = [AudioRecord(audio_url=url) for url in audio_urls]
    pipeline = EvaluationPipeline()
    report_rows = pipeline.run(parallel_results, audio_records)

    # 写报告
    output_path = write_report(report_rows, args.output, provider_names)
    print(f"报告已生成: {output_path}")


if __name__ == "__main__":
    main()
