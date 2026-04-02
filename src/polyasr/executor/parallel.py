"""
executor/parallel.py — 并行 ASR 执行器 + 指数退避重试

核心功能：
- 对同一批 URL 并发调用多个提供商
- 单次调用失败自动重试（指数退避 + 随机抖动）
"""
from __future__ import annotations

import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from polyasr.config.settings import get_settings
from polyasr.providers.base import ASRProvider, ASRResult, ProviderError, ProviderTimeoutError

logger = logging.getLogger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 重试工具
# ---------------------------------------------------------------------------

def call_with_retry(
    fn: Callable[[], T],
    max_attempts: int | None = None,
    base_delay: float | None = None,
    label: str = "",
) -> T:
    """
    带指数退避重试的函数调用。

    Args:
        fn: 无参可调用对象
        max_attempts: 最大尝试次数，默认从 settings 读取
        base_delay: 基础等待秒数，实际延迟 = base * 2^attempt + jitter
        label: 日志标签
    """
    s = get_settings()
    attempts = max_attempts or s.retry_max_attempts
    delay = base_delay or s.retry_base_delay_seconds

    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except (ProviderError, ProviderTimeoutError, OSError) as exc:
            last_exc = exc
            if attempt == attempts - 1:
                break
            wait = delay * (2 ** attempt) + random.uniform(0, 0.5)
            logger.warning("%s 第%d次失败，%.1fs 后重试: %s", label, attempt + 1, wait, exc)
            time.sleep(wait)
    raise last_exc or RuntimeError(f"{label} 所有重试均失败")


# ---------------------------------------------------------------------------
# 批量并行执行
# ---------------------------------------------------------------------------

@dataclass
class ParallelResult:
    """单条 URL 的多厂商识别结果汇总。"""
    audio_url: str
    results: dict[str, ASRResult] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def recognize_parallel(
    audio_urls: list[str],
    providers: list[ASRProvider],
    max_workers: int | None = None,
) -> list[ParallelResult]:
    """
    对所有 URL × 所有提供商并行识别。

    Args:
        audio_urls: 音频 URL 列表
        providers: ASRProvider 实例列表
        max_workers: 线程池大小，默认从 settings 读取
    Returns:
        每个 URL 对应一个 ParallelResult
    """
    workers = max_workers or get_settings().max_workers
    url_map: dict[str, ParallelResult] = {url: ParallelResult(audio_url=url) for url in audio_urls}

    tasks: list[tuple[str, str, ASRProvider]] = [
        (url, p.provider_name, p)
        for url in audio_urls
        for p in providers
    ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                call_with_retry,
                lambda u=url, pr=provider: pr.recognize(u),
                label=f"{provider.provider_name}:{url[-20:]}",
            ): (url, provider.provider_name)
            for url, _, provider in tasks
        }

        for future in as_completed(future_map):
            url, pname = future_map[future]
            try:
                asr_result: ASRResult = future.result()
                url_map[url].results[pname] = asr_result
                logger.info("完成 provider=%s url=...%s", pname, url[-20:])
            except Exception as exc:
                url_map[url].errors[pname] = str(exc)
                logger.error("失败 provider=%s url=...%s err=%s", pname, url[-20:], exc)

    return list(url_map.values())
