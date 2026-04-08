"""
Pydantic v2 Settings — 所有配置从环境变量 / .env 读取，代码中无硬编码值。

使用方式：
    from polyasr.config.settings import get_settings
    s = get_settings()
    print(s.volcano.app_id)
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# 固定指向 polyasr 包所在目录，不依赖运行时 cwd
_ENV_FILE = Path(__file__).parents[3] / ".env"


class VolcanoSettings(BaseModel):
    app_id: str = Field("", description="火山引擎 AppID")
    token: str = Field("", description="火山引擎 Access Token")
    cluster: str = Field("volc_auc_tele", description="集群名称（v1 使用）")
    api_version: str = Field("v1", description="API 版本：v1 或 v3")


class XunfeiSettings(BaseModel):
    app_id: str = Field("", description="讯飞 AppID")
    api_secret: str = Field("", description="讯飞 API Secret")
    host: str = Field("https://raasr.xfyun.cn/v2/api")


class TencentSettings(BaseModel):
    secret_id: str = Field("", description="腾讯云 SecretId")
    secret_key: str = Field("", description="腾讯云 SecretKey")
    region: str = Field("ap-guangzhou")
    engine_model: str = Field("16k_zh_en")
    hotword_list: str = Field("", description="热词，竖线分隔")


class AliyunSettings(BaseModel):
    api_key: str = Field("", description="DashScope API Key")
    model: str = Field("paraformer-v2", description="ASR 模型名称")


class AzureSettings(BaseModel):
    speech_key: str = Field("", description="Azure Speech 订阅密钥")
    speech_region: str = Field("eastasia", description="Azure 区域，如 eastasia")
    locale: str = Field("zh-CN", description="默认识别语言")


class AzureOpenAISettings(BaseModel):
    api_key: str = Field("", description="Azure OpenAI 订阅密钥")
    endpoint: str = Field("", description="Azure OpenAI 端点 URL")
    whisper_deployment: str = Field("whisper", description="Whisper 部署名称")


class DeepSeekSettings(BaseModel):
    api_key: str = Field("", description="DeepSeek API Key")
    base_url: str = Field("https://api.deepseek.com/v1")
    model: str = Field("deepseek-chat")
    temperature: float = Field(0.1)


class QwenSettings(BaseModel):
    api_key: str = Field("", description="DashScope API Key（与 aliyun 共用或单独配置）")
    model: str = Field("qwen-plus")
    temperature: float = Field(0.1)


class GeminiSettings(BaseModel):
    api_key: str = Field("", description="Google AI Studio API Key")
    model: str = Field("gemini-2.0-flash")
    temperature: float = Field(0.1)


class ClaudeSettings(BaseModel):
    api_key: str = Field("", description="Anthropic API Key")
    model: str = Field("claude-sonnet-4-6")
    max_tokens: int = Field(1024)
    temperature: float = Field(0.1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    log_level: str = Field("INFO")
    log_dir: str = Field("logs")
    max_workers: int = Field(4, description="并发线程数")
    poll_interval_seconds: float = Field(2.0, description="轮询间隔（秒）")
    max_poll_seconds: float = Field(300.0, description="最大等待时间（秒）")
    retry_max_attempts: int = Field(3)
    retry_base_delay_seconds: float = Field(1.0)

    # 嵌套模型通过 env_nested_delimiter 读取，如 VOLCANO__APP_ID
    # 但 .env 里用的是 VOLCANO_APP_ID（单下划线前缀），需手动映射
    volcano: VolcanoSettings = Field(default_factory=VolcanoSettings)
    xunfei: XunfeiSettings = Field(default_factory=XunfeiSettings)
    tencent: TencentSettings = Field(default_factory=TencentSettings)
    aliyun: AliyunSettings = Field(default_factory=AliyunSettings)
    azure: AzureSettings = Field(default_factory=AzureSettings)
    azure_openai: AzureOpenAISettings = Field(default_factory=AzureOpenAISettings)
    deepseek: DeepSeekSettings = Field(default_factory=DeepSeekSettings)
    qwen: QwenSettings = Field(default_factory=QwenSettings)
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    claude: ClaudeSettings = Field(default_factory=ClaudeSettings)

    def model_post_init(self, __context: object) -> None:
        """从已加载的环境变量（VOLCANO_APP_ID 等）手动填充嵌套模型。"""
        import os
        def _env(key: str, default: str = "") -> str:
            return os.environ.get(key, default)

        self.volcano = VolcanoSettings(
            app_id=_env("VOLCANO_APP_ID"),
            token=_env("VOLCANO_TOKEN"),
            cluster=_env("VOLCANO_CLUSTER", "volc_auc_tele"),
            api_version=_env("VOLCANO_API_VERSION", "v1"),
        )
        self.xunfei = XunfeiSettings(
            app_id=_env("XUNFEI_APP_ID"),
            api_secret=_env("XUNFEI_API_SECRET"),
        )
        self.tencent = TencentSettings(
            secret_id=_env("TENCENT_SECRET_ID"),
            secret_key=_env("TENCENT_SECRET_KEY"),
            region=_env("TENCENT_REGION", "ap-guangzhou"),
            engine_model=_env("TENCENT_ENGINE_MODEL", "16k_zh_en"),
        )
        self.aliyun = AliyunSettings(
            api_key=_env("ALIYUN_API_KEY"),
            model=_env("ALIYUN_MODEL", "paraformer-v2"),
        )
        self.azure = AzureSettings(
            speech_key=_env("AZURE_SPEECH_KEY"),
            speech_region=_env("AZURE_SPEECH_REGION", "eastasia"),
            locale=_env("AZURE_SPEECH_LOCALE", "zh-CN"),
        )
        self.azure_openai = AzureOpenAISettings(
            api_key=_env("AZURE_OPENAI_API_KEY"),
            endpoint=_env("AZURE_OPENAI_ENDPOINT"),
            whisper_deployment=_env("AZURE_OPENAI_WHISPER_DEPLOY", "whisper"),
        )
        self.deepseek = DeepSeekSettings(
            api_key=_env("DEEPSEEK_API_KEY"),
            base_url=_env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            model=_env("DEEPSEEK_MODEL", "deepseek-chat"),
        )
        self.qwen = QwenSettings(
            api_key=_env("DASHSCOPE_API_KEY") or _env("QWEN_API_KEY"),
            model=_env("QWEN_MODEL", "qwen-plus"),
        )
        self.gemini = GeminiSettings(
            api_key=_env("GEMINI_API_KEY"),
            model=_env("GEMINI_MODEL", "gemini-2.0-flash"),
        )
        self.claude = ClaudeSettings(
            api_key=_env("ANTHROPIC_API_KEY"),
            model=_env("CLAUDE_MODEL", "claude-sonnet-4-6"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回全局单例 Settings 对象。先把 .env 注入 os.environ，再创建 Settings。"""
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=_ENV_FILE, override=False)
    return Settings()
