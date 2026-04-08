"""
executor/audio_probe.py — 音频探测工具

优先使用 ffprobe（支持所有格式、URL 直接探测，无需下载）；
ffprobe 不可用时降级为 librosa（需下载到临时文件）。

主要接口：
    probe(url_or_path) -> AudioInfo    完整音频信息
    detect_channels(url_or_path) -> int  仅返回声道数，失败返回 1
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any

import requests

logger = logging.getLogger(__name__)


@dataclass
class AudioInfo:
    url: str
    channels: int = 1
    sample_rate: int = 0
    duration: float = 0.0
    format: str = ""
    codec: str = ""
    bit_rate: int = 0
    error: str | None = None
    raw: dict = field(default_factory=dict, repr=False)


# ------------------------------------------------------------------
# ffprobe 实现
# ------------------------------------------------------------------

def _find_ffprobe() -> str | None:
    """返回可用的 ffprobe 路径，找不到返回 None。"""
    candidates = [
        "ffprobe",
        r"C:\ffmpeg\bin\ffprobe.exe",
        r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
        "/usr/bin/ffprobe",
        "/usr/local/bin/ffprobe",
    ]
    for path in candidates:
        try:
            r = subprocess.run(
                [path, "-version"], capture_output=True, text=True, timeout=5
            )
            if r.returncode == 0:
                return path
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            continue
    return None


_FFPROBE: str | None = _find_ffprobe()


def _probe_ffprobe(url_or_path: str) -> AudioInfo:
    if _FFPROBE is None:
        raise RuntimeError("ffprobe 未安装")
    cmd = [
        _FFPROBE, "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        url_or_path,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return AudioInfo(url=url_or_path, error="ffprobe 超时")
    if r.returncode != 0:
        return AudioInfo(url=url_or_path, error=f"ffprobe 失败: {r.stderr[:200]}")
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        return AudioInfo(url=url_or_path, error=f"ffprobe JSON 解析失败: {exc}")

    fmt = data.get("format", {})
    audio_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        return AudioInfo(url=url_or_path, error="未找到音频流", raw=data)

    s = audio_streams[0]
    sample_rate_raw = s.get("sample_rate", "0")
    bit_rate_raw = fmt.get("bit_rate") or s.get("bit_rate", "0")
    duration_raw = fmt.get("duration") or s.get("duration", "0")

    return AudioInfo(
        url=url_or_path,
        channels=int(s.get("channels", 1)),
        sample_rate=int(sample_rate_raw) if str(sample_rate_raw).isdigit() else 0,
        duration=float(duration_raw) if duration_raw else 0.0,
        format=fmt.get("format_name", ""),
        codec=s.get("codec_name", ""),
        bit_rate=int(bit_rate_raw) if str(bit_rate_raw).isdigit() else 0,
        raw=data,
    )


# ------------------------------------------------------------------
# librosa 降级实现（需要下载音频到临时文件）
# ------------------------------------------------------------------

_CONTENT_TYPE_EXT: dict[str, str] = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "video/mp4": ".mp4",
}


def _ext_from_url(url: str, content_type: str | None = None) -> str:
    import mimetypes
    from urllib.parse import urlparse
    path = urlparse(url).path.split("?")[0]
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".mp4", ".flac"):
        return ext
    if content_type:
        e = _CONTENT_TYPE_EXT.get(content_type.split(";")[0].strip().lower())
        if e:
            return e
    guessed, _ = mimetypes.guess_type(url)
    if guessed:
        e = _CONTENT_TYPE_EXT.get(guessed.lower())
        if e:
            return e
    return ".audio"


def _probe_librosa(url: str) -> AudioInfo:
    try:
        import librosa
    except ImportError:
        return AudioInfo(url=url, error="librosa 未安装，且 ffprobe 不可用")
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        ext = _ext_from_url(url, resp.headers.get("Content-Type"))
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        try:
            y, sr = librosa.load(tmp_path, sr=None, mono=False)
            channels = 2 if len(y.shape) > 1 else 1
            duration = float(y.shape[-1]) / sr if sr else 0.0
            return AudioInfo(url=url, channels=channels, sample_rate=int(sr), duration=duration)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except Exception as exc:
        return AudioInfo(url=url, error=str(exc))


# ------------------------------------------------------------------
# 公共接口
# ------------------------------------------------------------------

def probe(url_or_path: str) -> AudioInfo:
    """
    探测音频元信息（声道数、采样率、时长等）。

    优先用 ffprobe（无需下载），ffprobe 不可用时用 librosa（需下载）。
    永远不抛异常，失败时 AudioInfo.error 有说明，channels 降级为 1。
    """
    if _FFPROBE:
        info = _probe_ffprobe(url_or_path)
        if not info.error:
            logger.debug("ffprobe 探测成功 channels=%d url=%s", info.channels, url_or_path)
            return info
        logger.warning("ffprobe 探测失败，降级 librosa: %s", info.error)

    # 降级：librosa 只支持 URL，不支持本地文件路径（librosa.load 也支持，但不如 ffprobe 可靠）
    info = _probe_librosa(url_or_path)
    if info.error:
        logger.warning("librosa 也失败: %s，默认声道数=1", info.error)
    return info


def detect_channels(url_or_path: str) -> int:
    """返回音频声道数，探测失败时返回 1（保守值）。"""
    return probe(url_or_path).channels or 1
