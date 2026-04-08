# polyasr 功能命令手册

## 目录

1. [安装与配置](#1-安装与配置)
2. [批量 ASR 识别（Excel）](#2-批量-asr-识别excel)
3. [单条 URL 快速识别](#3-单条-url-快速识别)
4. [实时语音对话机器人](#4-实时语音对话机器人)
5. [角色识别（通话角色分类）](#5-角色识别通话角色分类)
6. [代码调用示例](#6-代码调用示例)

---

## 1 安装与配置

```bash
# 安装基础包
pip install -e .

# 安装实时对话附加依赖（麦克风/扬声器）
# Windows
pip install pipwin && pipwin install pyaudio
# macOS
brew install portaudio && pip install pyaudio
# Linux
sudo apt install portaudio19-dev && pip install pyaudio
```

复制 `.env.example` 为 `.env`，填入所需密钥（只需填要用的服务）：

| 功能         | 必填变量                                          |
|--------------|---------------------------------------------------|
| 火山 ASR     | `VOLCANO_APP_ID` `VOLCANO_TOKEN`                  |
| 腾讯 ASR     | `TENCENT_SECRET_ID` `TENCENT_SECRET_KEY`          |
| 讯飞 ASR     | `XUNFEI_APP_ID` `XUNFEI_API_SECRET`               |
| 阿里云 ASR   | `ALIYUN_API_KEY`                                  |
| Azure Speech | `AZURE_SPEECH_KEY` `AZURE_SPEECH_REGION`          |
| Azure Whisper| `AZURE_OPENAI_API_KEY` `AZURE_OPENAI_ENDPOINT`    |
| 标贝 ASR     | `BIAOBEI_CLIENT_ID` `BIAOBEI_CLIENT_SECRET`       |
| Google ASR   | `GOOGLE_CLOUD_PROJECT` `GOOGLE_CLOUD_CREDENTIALS` |
| 实时对话     | `DASHSCOPE_API_KEY`（ASR + LLM + TTS 三合一）     |
| DeepSeek LLM | `DEEPSEEK_API_KEY`                                |
| Gemini LLM   | `GEMINI_API_KEY`                                  |
| Claude LLM   | `ANTHROPIC_API_KEY`                               |

---

## 2 批量 ASR 识别（Excel）

Excel 文件需要有一列音频 URL（以 `http` 开头），其他列可以存在但会被忽略。

### 基本用法

```bash
# URL 在第 0 列（默认），单个厂商
polyasr compare --input 录音清单.xlsx --providers tencent --output 结果.xlsx

# URL 在第 2 列
polyasr compare --input 录音清单.xlsx --url-column 2 --providers tencent --output 结果.xlsx

# 只跑前 N 条（测试用）
polyasr compare --input 录音清单.xlsx --url-column 2 --providers tencent --limit 5 --output 测试结果.xlsx
```

### 多厂商对比

```bash
# 火山 + 腾讯 同时跑，结果并排对比
polyasr compare --input 录音清单.xlsx --url-column 2 \
  --providers volcano,tencent --output 对比结果.xlsx

# 所有已配置厂商
polyasr compare --input 录音清单.xlsx --url-column 2 \
  --providers all --output 全量对比.xlsx
```

### 可用厂商名称

| 名称            | 服务               |
|-----------------|--------------------|
| `volcano`       | 火山引擎           |
| `tencent`       | 腾讯云             |
| `xunfei`        | 科大讯飞           |
| `aliyun`        | 阿里云 paraformer  |
| `azure`         | Azure Speech       |
| `azure_whisper` | Azure OpenAI Whisper |
| `biaobei`       | 标贝科技           |
| `google`        | Google Cloud Speech|

### 输出格式

Excel 输出每行对应一条 URL，列为：

```
录音URL | record_id | {厂商名}识别结果 | {厂商名}识别结果 | ...
```

---

## 3 单条 URL 快速识别

```bash
# 单条 URL，指定厂商
polyasr compare --url https://oss.../call_001.mp3 --providers tencent

# 单条 URL，多厂商对比
polyasr compare --url https://oss.../call_001.mp3 --providers volcano,tencent,aliyun
```

---

## 4 实时语音对话机器人

依赖 `DASHSCOPE_API_KEY`，用阿里云一套（ASR + LLM + TTS）完成整个对话链路。

### 快速启动

```bash
# 默认（男声 longxiaochun，qwen-turbo 推理）
polyasr-talk

# 指定声音
polyasr-talk --voice longxiaoxia      # 女声标准
polyasr-talk --voice longmiaomiao     # 女声温柔
polyasr-talk --voice longshu          # 男声浑厚

# 指定人设
polyasr-talk --system "你是销售助手小美，帮用户解答健康产品问题"

# 指定 LLM 模型（更强推理）
polyasr-talk --model qwen-plus --voice longxiaoxia

# 封装版（支持代码扩展）
polyasr-bot --voice longxiaoxia --system "你是客服助手"
```

### 可用声音

| 名称           | 性别 | 风格     |
|----------------|------|----------|
| `longxiaochun` | 男   | 标准清晰 |
| `longxiaoxia`  | 女   | 标准     |
| `longmiaomiao` | 女   | 温柔     |
| `longshu`      | 男   | 浑厚     |
| `longxiaobai`  | 女   | 活泼     |
| `loongstella`  | 女   | 英文场景 |

### 操作说明

- **开始说话**：直接对着麦克风说，停顿 ~750ms 后自动发送
- **打断机器人**：说话时音量超过阈值，自动停止播放并重新监听
- **退出**：`Ctrl+C`

---

## 5 角色识别（通话角色分类）

将 ASR 结果（多轮对话文本）用 LLM 判断每个说话人的身份（客服/客户/...）。

### 单 LLM 角色识别

```bash
# Python 代码（无单独 CLI，通过 API 或脚本调用）
python - <<'EOF'
from polyasr.role_id import RoleClassifier, get_llm_adapter

# 使用 DeepSeek
clf = RoleClassifier(get_llm_adapter("deepseek"))
result = clf.classify("""
说话人1: 您好，请问有什么可以帮您？
说话人2: 我想咨询一下产品价格
说话人1: 好的，我来为您介绍
""")
print(result.roles)   # {"说话人1": "客服", "说话人2": "客户"}
EOF
```

### 多 LLM 集成（投票）

```bash
python - <<'EOF'
from polyasr.role_id import RoleEnsemble

# 三个模型投票，多数获胜
ensemble = RoleEnsemble(adapter_names=["deepseek", "qwen", "claude"])
result = ensemble.classify(conversation_text)
print(result.majority_roles)   # 最终结果
print(result.results)          # 每个模型的独立结果
EOF
```

### 可用 LLM 适配器

| 名称               | 服务                      | 所需变量              |
|--------------------|---------------------------|-----------------------|
| `deepseek`         | DeepSeek 官方             | `DEEPSEEK_API_KEY`    |
| `deepseek_reasoner`| DeepSeek R1（推理模型）   | `DEEPSEEK_API_KEY`    |
| `qwen`             | 阿里云 qwen-plus          | `DASHSCOPE_API_KEY`   |
| `aliyun_deepseek`  | 阿里云托管 DeepSeek       | `DEEPSEEK_API_KEY_ALIYUN` |
| `ppinfra`          | ppinfra 聚合 API          | `DEEPSEEK_API_KEY_PPINFRA` |
| `gemini`           | Google Gemini             | `GEMINI_API_KEY`      |
| `claude`           | Anthropic Claude          | `ANTHROPIC_API_KEY`   |

---

## 6 代码调用示例

### 批量识别（代码调用）

```python
from polyasr.providers import get_provider
from polyasr.executor.parallel import recognize_parallel

urls = [
    "https://oss.../call_001.mp3",
    "https://oss.../call_002.mp3",
]
providers = [get_provider("tencent"), get_provider("volcano")]
results = recognize_parallel(urls, providers)

for r in results:
    print(r.audio_url)
    for name, asr in r.results.items():
        print(f"  [{name}] {asr.conversation_text[:100]}")
```

### 实时对话（代码扩展）

```python
from polyasr.realtime.bot import ConversationBot, BotConfig

class MyBot(ConversationBot):
    def on_user_speech(self, text: str) -> None:
        print(f"[记录] 用户: {text}")

    def on_bot_reply(self, text: str) -> None:
        print(f"[记录] AI: {text}")

cfg = BotConfig(
    system_prompt="你是客服助手小美",
    tts_voice="longxiaoxia",
    llm_model="qwen-plus",
    max_history_turns=10,
)
MyBot(cfg).run()
```

### TTS 单独调用（流式合成）

```python
from polyasr.realtime.tts.aliyun_tts import AliyunStreamingTTS

tts = AliyunStreamingTTS(voice="longxiaoxia")

# 流式（配合 LLM token 输出）
tts.stream_tokens(iter(["你好，", "有什么", "可以帮你？"]),
                  on_audio=lambda chunk: speaker.write(chunk))

# 同步全量合成
pcm_bytes = tts.synthesize("你好，有什么可以帮你？")
```

### 实时识别（快速文件模式）

```python
from polyasr.realtime import get_realtime_provider

p = get_realtime_provider("aliyun")   # 或 "volcano"
result = p.transcribe("https://oss.../call.mp3")
print(result.conversation_text)
```
