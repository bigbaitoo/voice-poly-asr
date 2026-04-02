# polyasr

多厂商语音识别（ASR）聚合 SDK，支持火山、讯飞、腾讯云、阿里云，内置准确率评测与 DeepSeek 角色识别。

## 特性

- **四大 ASR 提供商**：火山引擎（v1/v3）、讯飞、腾讯云、阿里云（paraformer-v2 / qwen3）
- **并行执行**：ThreadPoolExecutor 多厂商同时识别，指数退避自动重试
- **准确率评测**：CER、WER、TF-IDF 相似度、覆盖率、综合得分
- **角色识别**：基于 DeepSeek 大模型将对话中的说话人分类为销售/客户
- **Excel 报告**：一键生成多 sheet 对比报告
- **安全**：所有密钥通过 `.env` 环境变量管理，代码中无硬编码

## 快速开始

```bash
cp .env.example .env
# 填入对应厂商的密钥
pip install -e ".[audio,dev]"
```

## 使用

```bash
# 单 URL 多厂商识别
polyasr compare --url https://example.com/audio.mp3 --providers volcano,aliyun

# 批量 Excel 识别 + 评测
polyasr compare --input records.xlsx --providers volcano,xunfei,tencent,aliyun --with-metrics
```

## 密钥配置

复制 `.env.example` 为 `.env`，填入对应值：

| 变量 | 说明 |
|------|------|
| `VOLCANO_APP_ID` | 火山引擎应用 ID |
| `VOLCANO_TOKEN` | 火山引擎 Access Token |
| `XUNFEI_APP_ID` | 讯飞应用 ID |
| `XUNFEI_API_SECRET` | 讯飞 API Secret |
| `TENCENT_SECRET_ID` | 腾讯云 SecretId |
| `TENCENT_SECRET_KEY` | 腾讯云 SecretKey |
| `ALIYUN_API_KEY` | 阿里云 DashScope API Key |
| `DEEPSEEK_API_KEY` | DeepSeek API Key（角色识别） |

## 项目结构

```
src/polyasr/
├── config/          # Pydantic Settings 配置
├── providers/       # 各厂商 ASR 接入（base + volcano/xunfei/tencent/aliyun）
├── executor/        # 并行执行 + 音频信息探测
├── evaluation/      # CER/WER/相似度指标计算
├── role_id/         # DeepSeek 角色识别
├── output/          # Excel 报告生成
└── cli/             # 命令行入口
```
