# test_all_providers.py -- 逐一测试每个 ASR 提供商
#
# 用法：
#   cd D:/workspace/python/polyasr
#   python test_all_providers.py
#   python test_all_providers.py volcano
#   python test_all_providers.py volcano aliyun

from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from pathlib import Path

# ---------- 日志：同时输出控制台 + 文件 ----------
_LOG_DIR = Path(__file__).parent / "logs"
_LOG_DIR.mkdir(exist_ok=True)
_LOG_FILE = _LOG_DIR / "test_providers.log"

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(_LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("test_all_providers")
logger.info("日志文件: %s", _LOG_FILE)

# ---------- 测试录音 ----------
# 主 URL：公司 OSS wav（双声道）
TEST_URL = (
    "https://yiliang-ly.oss-cn-shanghai.aliyuncs.com"
    "/xsb/client/upload/1150336"
    "/1760407310199ms467682C75FAC968F515ED4678EAA0817.wav"
)
# 备用公开 URL（如主 URL 某些厂商无法访问时使用）
TEST_URL_PUBLIC_MP3 = (
    "https://dashscope.oss-cn-beijing.aliyuncs.com"
    "/samples/audio/paraformer/hello_world_female2.wav"
)

PROVIDERS = ["volcano", "xunfei", "tencent", "aliyun"]


def test_provider(name: str, url: str = TEST_URL) -> None:
    fmt = url.rsplit(".", 1)[-1].lower().split("?")[0]
    logger.info("=== 开始测试: %s  url=%s  fmt=%s ===", name.upper(), url, fmt)
    t0 = time.monotonic()
    try:
        from polyasr.providers import get_provider
        provider = get_provider(name)
        result = provider.recognize(url, audio_format=fmt)
        elapsed = time.monotonic() - t0

        if result.error:
            logger.error("[%s] FAIL error=%s", name, result.error)
            print(f"\n[FAIL] {name}: {result.error}")
            return

        logger.info("[%s] OK  %.1fs  utterances=%d", name, elapsed, len(result.utterances))
        print(f"\n[OK] {name}  {elapsed:.1f}s  utterances={len(result.utterances)}")
        text = result.conversation_text or result.full_text or "(空)"
        print(text[:600])
        if len(text) > 600:
            print("... (已截断)")

    except Exception as exc:
        elapsed = time.monotonic() - t0
        logger.exception("[%s] FAIL  %.1fs  %s", name, elapsed, exc)
        print(f"\n[FAIL] {name}  {elapsed:.1f}s")
        traceback.print_exc()


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else PROVIDERS
    unknown = [p for p in targets if p not in PROVIDERS]
    if unknown:
        print(f"未知提供商: {unknown}，可选: {PROVIDERS}")
        sys.exit(1)

    print(f"测试 URL: {TEST_URL}")
    print(f"待测: {targets}\n")

    for name in targets:
        print(f"\n{'='*55}\n  {name.upper()}\n{'='*55}")
        test_provider(name)

    print(f"\n{'='*55}\n  全部完成\n{'='*55}\n")
    print(f"详细日志: {_LOG_FILE}")


if __name__ == "__main__":
    main()
