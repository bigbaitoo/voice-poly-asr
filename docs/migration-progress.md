# polyasr 迁移进度

> 原项目：`D:\workspace\python\asr`（94 个 Python 文件）
> 目标：迁移到 `polyasr`（纯 SDK）和 `polyasr-biz`（业务层）

---

## 阶段 1：跑通当前代码 ✅ 完成（2026-04-02）

**已验证**：火山 / 腾讯 / 阿里云 / 讯飞 四个提供商均可正常识别。

**已知问题（待后续修复）：**
- 讯飞 speaker_id 全为 `0`（未区分说话人）— 原因：`trackMode=2` 角色分离为付费功能，已暂时关闭，后续接入付费套餐后再启用

当前已实现的模块：

| 模块 | 文件 | 状态 |
|------|------|------|
| 配置 / 密钥管理 | `polyasr/config/settings.py` | ✅ |
| 提供商接口 Protocol | `polyasr/providers/base.py` | ✅ |
| 火山引擎（v1 + v3） | `polyasr/providers/volcano.py` | ✅ |
| 讯飞 | `polyasr/providers/xunfei.py` | ✅ |
| 腾讯云 | `polyasr/providers/tencent.py` | ✅ |
| 阿里云（paraformer + qwen3） | `polyasr/providers/aliyun.py` | ✅ |
| 并行执行 + 重试 | `polyasr/executor/parallel.py` | ✅ |
| 评测指标（CER/WER/相似度） | `polyasr/evaluation/metrics.py` | ✅ |
| 中文文本预处理 | `polyasr/evaluation/text_utils.py` | ✅ |
| 评测流水线 | `polyasr/evaluation/pipeline.py` | ✅ |
| DeepSeek 角色识别 | `polyasr/role_id/classifier.py` | ✅ |
| Excel 报告生成 | `polyasr/output/excel_writer.py` | ✅ |
| 命令行工具 | `polyasr/cli/compare.py` | ✅ |
| ES 参考文本拉取 | `polyasr-biz/crm/es_client.py` | ✅ |
| MySQL 连接 | `polyasr-biz/crm/db.py` | ✅ |
| 企业微信 CRM 分析 | `polyasr-biz/crm/wechat_analyzer.py` | ✅ |
| 完整业务流水线 | `polyasr-biz/pipeline/full_compare.py` | ✅ |

**验证步骤：**
- [ ] `pip install -e ".[audio,dev]"` 在 polyasr 目录成功
- [ ] 填写 `.env` 火山引擎密钥
- [ ] `polyasr compare --url <测试录音> --providers volcano` 能跑通
- [ ] `polyasr compare --providers volcano,aliyun --input test.xlsx` 能生成 Excel

---

## 阶段 2：迁移剩余功能

### 优先级 HIGH — 核心 ASR 提供商补全

| 原文件 | 目标 | 状态 |
|--------|------|------|
| `azure_speech_to_text.py` + 3 个相关文件 | `polyasr/providers/azure.py` | ✅ |
| `language/vendor/google_asr.py` | `polyasr/providers/google.py` | ✅ |
| `language/vendor/biaobei_asr.py` | `polyasr/providers/biaobei.py` | ✅ |
| `language/vendor/ali_realtime_asr.py` | `polyasr/realtime/aliyun_stream.py` | ✅ |
| `language/vendor/hs_auc_websocket_demo.py` | `polyasr/realtime/volcano_direct.py` | ✅ |
| `rec.py` + `universal_audio_reader.py` | `polyasr/executor/audio_probe.py`（完整版） | ✅ |

### 优先级 MEDIUM — LLM 适配层

| 原文件 | 目标 | 状态 |
|--------|------|------|
| `model/qwen_model.py` | `polyasr/role_id/llm_adapters/openai_compat.py`（qwen 预设） | ✅ |
| `model/gemini_model.py` | `polyasr/role_id/llm_adapters/gemini.py` | ✅ |
| `model/openai_api.py` | `polyasr/role_id/llm_adapters/openai_compat.py`（deepseek 预设） | ✅ |
| `model/ali_deepseek.py` | `polyasr/role_id/llm_adapters/openai_compat.py`（aliyun_deepseek / ppinfra 预设） | ✅ |
| `model/role_anay_comb_model.py` | `polyasr/role_id/ensemble.py` | ✅ |

### 优先级 MEDIUM — 业务层补全

| 原文件 | 目标 | 状态 |
|--------|------|------|
| `crm_biz/privacy_data_fetcher.py` | `polyasr-biz/crm/privacy_fetcher.py` | ✅ |
| `crm_biz/BizWechatData.py`（批量逻辑） | 完善 `polyasr-biz/crm/wechat_analyzer.py` | ✅ |
| `crm_biz/RoleAnalysis.py` / `role_es.py` | `polyasr-biz/crm/role_analysis.py` | ✅ |

### 优先级 LOW — 工具 / 服务

| 原文件 | 目标 | 状态 |
|--------|------|------|
| `extract_result.py` / `src/asr/utils/text_extractor.py` | `polyasr/utils/llm_utils.py` | ✅ |
| `config/flask/app.py` | `polyasr-biz/webapi/app.py` | ✅ |
| `language/vendor/ali_funasr_file.py` | `aliyun.py` 已内置 `fun-asr` 模型，设 `ALIYUN_MODEL=fun-asr` 即可 | ✅ |
| `language/vendor/douban_asr.py` | 功能已由火山引擎 + 并行比较覆盖 | ❌ 跳过 |
| `language/vendor/hs_version_compare.py` | 全文注释，废弃脚本 | ❌ 跳过 |
| `hotword.py` | 一次性管理脚本（腾讯热词 API），无需迁移 | ❌ 跳过 |
| `utils/report_*.py` 等报告脚本 | 视需求决定是否迁移 | ❌ 原项目不存在，跳过 |

### 补充迁移（原评估遗漏）

| 原文件 | 目标 | 状态 |
|--------|------|------|
| `language/vendor/azure_whisper.py` | `polyasr/providers/azure.py`（`AzureWhisperProvider`） | ✅ |
| `model/audio_anyz.py` | `polyasr/providers/aliyun.py`（`AliyunAudioAnalyzer`） | ✅ |
| `model/deepseek2.py`（deepseek-reasoner） | `polyasr/role_id/llm_adapters/openai_compat.py`（`deepseek_reasoner` 预设） | ✅ |
| `crm_biz/get_recordId_xunfei_taskId.py` | `polyasr-biz/crm/db.py`（`get_record_id_by_task_ids()`） | ✅ |
| `language/vendor/azure_call_center.py` | 仅包装现有 `AzureProvider`，无独立逻辑 | ❌ 跳过 |

| 符号 | 含义 |
|------|------|
| ✅ | 已完成 |
| 🔄 | 进行中 |
| ⬜ | 待开始 |
| ❌ | 跳过/不迁移 |
