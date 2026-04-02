"""
Pydantic v2 Settings — 所有配置从环境变量 / .env 读取，代码中无硬编码值。

使用方式：
    from polyasr.config.settings import get_settings
    s = get_settings()
    print(s.volcano.app_id)
"""
from __future__ import annotations
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class VolcanoSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOLCANO_", extra="ignore")
    app_id: str = Field("", description="火山引擎 AppID")
    token: str = Field("", description="火山引擎 Access Token")
    cluster: str = Field("volc_auc_tele", description="集群名称（v1 使用）")
    api_version: str = Field("v1", description="API 版本：v1 或 v3")


class XunfeiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="XUNFEI_", extra="ignore")
    app_id: str = Field("", description="讯飞 AppID")
    api_secret: str = Field("", description="讯飞 API Secret")
    host: str = Field("https://raasr.xfyun.cn/v2/api")


class TencentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TENCENT_", extra="ignore")
    secret_id: str = Field("", description="腾讯云 SecretId")
    secret_key: str = Field("", description="腾讯云 SecretKey")
    region: str = Field("ap-guangzhou")
    engine_model: str = Field("16k_zh_en")
    hotword_list: str = Field("", description="热词，竖线分隔")


class AliyunSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALIYUN_", extra="ignore")
    api_key: str = Field("", description="DashScope API Key")
    model: str = Field("paraformer-v2", description="ASR 模型名称")


class DeepSeekSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DEEPSEEK_", extra="ignore")
    api_key: str = Field("", description="DeepSeek API Key")
    base_url: str = Field("https://api.deepseek.com/v1")
    model: str = Field("deepseek-chat")
    temperature: float = Field(0.1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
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

    volcano: VolcanoSettings = Field(default_factory=VolcanoSettings)
    xunfei: XunfeiSettings = Field(default_factory=XunfeiSettings)
    tencent: TencentSettings = Field(default_factory=TencentSettings)
    aliyun: AliyunSettings = Field(default_factory=AliyunSettings)
    deepseek: DeepSeekSettings = Field(default_factory=DeepSeekSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回全局单例 Settings 对象。"""
    return Settings()
