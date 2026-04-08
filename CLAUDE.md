# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Use the `asr` conda environment (Python 3.11):

```bash
# Install
/d/anaconda3/envs/asr/python.exe -m pip install -e ".[audio,dev]"

# Run CLI
/d/anaconda3/envs/asr/python.exe -m polyasr.cli.compare compare --url https://...
# or after conda activate asr:
polyasr compare --url https://... --providers volcano,aliyun
```

## Common Commands

```bash
# Lint
/d/anaconda3/envs/asr/python.exe -m ruff check src/

# Type check
/d/anaconda3/envs/asr/python.exe -m mypy src/

# Run tests
/d/anaconda3/envs/asr/python.exe -m pytest tests/

# Run a single test file
/d/anaconda3/envs/asr/python.exe -m pytest tests/evaluation/test_metrics.py -v
```

## Architecture

This is a pure ASR SDK (no business logic). A companion private repo `polyasr-biz` builds on top of it.

**Data flow:**

```
audio URL(s)
  → executor/parallel.py (ThreadPoolExecutor, retry)
      → providers/{volcano,xunfei,tencent,aliyun}.py
          → ASRResult (utterances, full_text, conversation_text)
  → evaluation/pipeline.py
      → evaluation/metrics.py (CER, WER, TF-IDF similarity, coverage, composite score)
  → output/excel_writer.py (multi-sheet Excel report)

ASRResult → role_id/classifier.py (DeepSeek) → SpeakerRole (销售/客户)
```

**Provider interface** (`providers/base.py`): Structural Protocol — no inheritance required. Any class with `provider_name: str`, `submit()`, `poll()`, and `recognize()` satisfies `ASRProvider`. Registered in `providers/__init__.py` via `REGISTRY` dict; accessed via `get_provider("volcano")`.

**Key types:**
- `Utterance` — single timestamped segment with `speaker_id`, `channel_id`, `begin_ms`, `end_ms`
- `ASRResult` — normalized output: `utterances`, `full_text`, `conversation_text` ("说话人X: ..." format)
- `ParallelResult` — per-URL dict of `{provider_name: ASRResult}` plus errors
- `ReportRow` — output unit combining ASR results + metrics + best provider

**Config** (`config/settings.py`): Pydantic Settings, reads from `.env`. Copy `.env.example` → `.env` and fill in keys. Providers with missing keys will raise at call time, not at import time.

**Composite score formula** (used to pick best provider):
`similarity×0.5 + coverage×0.2 + (1−CER)×0.15 + (1−WER)×0.15`

## Adding a New Provider

1. Create `src/polyasr/providers/{name}.py` with `provider_name = "{name}"` and implement `submit`, `poll`, `recognize`
2. Add settings dataclass to `config/settings.py`
3. Register in `providers/__init__.py` REGISTRY
