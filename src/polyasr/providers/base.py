"""
providers/base.py — 核心数据模型与 ASRProvider 接口协议

所有提供商实现必须满足 ASRProvider Protocol（结构子类型，无需继承）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------

@dataclass
class Utterance:
    """单条带时间戳的语音片段。"""
    text: str
    speaker_id: str           # 说话人标识，如 "0"、"1"、"说话人1"
    channel_id: int | None    # 双声道：0=左/客服，1=右/客户；单声道：None
    begin_ms: int             # 毫秒
    end_ms: int
    raw: dict = field(default_factory=dict, repr=False)  # 原始厂商字段


@dataclass
class ASRResult:
    """任意厂商识别结果的标准化输出。"""
    provider: str             # "volcano" | "xunfei" | "tencent" | "aliyun"
    audio_url: str
    utterances: list[Utterance]
    full_text: str            # 纯文本，无说话人标记
    conversation_text: str    # "说话人X: ..." 多行格式，用于显示和 LLM 分析
    task_id: str | None = None
    error: str | None = None  # 非 None 表示识别失败


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------

class ProviderError(RuntimeError):
    """提供商返回错误码或非预期响应。"""


class ProviderTimeoutError(TimeoutError):
    """轮询超过最大等待时间。"""


# ---------------------------------------------------------------------------
# 协议接口
# ---------------------------------------------------------------------------

@runtime_checkable
class ASRProvider(Protocol):
    """
    所有 ASR 提供商适配器必须满足的结构协议。
    无需继承，只需实现这三个方法即可通过 isinstance 检查。
    """

    provider_name: str  # 类级别字符串常量，如 "volcano"

    def submit(self, audio_url: str, **kwargs: object) -> str:
        """
        提交异步识别任务，返回 task_id（供后续 poll 使用）。
        失败时抛出 ProviderError。
        """
        ...

    def poll(self, task_id: str, **kwargs: object) -> ASRResult:
        """
        阻塞轮询直到任务完成，返回 ASRResult。
        超时抛出 ProviderTimeoutError，失败抛出 ProviderError。
        """
        ...

    def recognize(self, audio_url: str, **kwargs: object) -> ASRResult:
        """
        便捷方法：submit + poll 合并调用。
        绝大多数调用方使用此方法。
        """
        ...


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def build_conversation_text(utterances: list[Utterance]) -> str:
    """将 utterances 列表转换为多行对话文本。"""
    return "\n".join(f"说话人{u.speaker_id}: {u.text}" for u in utterances)


def build_full_text(utterances: list[Utterance]) -> str:
    """将 utterances 合并为纯文本（无说话人标记）。"""
    return " ".join(u.text for u in utterances if u.text.strip())
