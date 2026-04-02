"""
evaluation/text_utils.py — 中文文本预处理工具

用于 CER/WER/相似度计算前的文本归一化。
"""
from __future__ import annotations

import re
import string

import jieba
from zhon import hanzi


def merge_adjacent_speakers(text: str) -> str:
    """合并相邻同一说话人的连续行。"""
    if not isinstance(text, str) or not text.strip():
        return ""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    merged: list[str] = []
    cur_speaker = ""
    cur_content = ""
    for line in lines:
        parts = line.split("：", 1)
        if len(parts) == 2:
            spk, content = parts
            if spk == cur_speaker:
                cur_content += " " + content
            else:
                if cur_speaker:
                    merged.append(f"{cur_speaker}：{cur_content}")
                cur_speaker, cur_content = spk, content
        else:
            if cur_speaker:
                cur_content += " " + line
            else:
                merged.append(line)
    if cur_speaker and cur_content:
        merged.append(f"{cur_speaker}：{cur_content}")
    return "\n".join(merged)


def strip_speaker_labels(text: str) -> str:
    """
    去掉说话人标记（说话人X：、客服：、销售：、客户：）及英文单词，
    返回纯中文内容，用于相似度计算。
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # 去掉 "说话人X：" 或 "客服：" 等前缀（支持中文冒号和英文冒号）
        parts = line.split("：：", 1)
        content = parts[1] if len(parts) == 2 else line.split("：", 1)[-1]
        # 过滤 ASCII 字母
        filtered = "".join(" " if c.isascii() and c.isalpha() else c for c in content)
        cleaned = " ".join(filtered.split())
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def preprocess_chinese_text(text: str) -> str:
    """
    中文文本预处理：
    1. 去标点（中英文）
    2. 去空白字符
    3. jieba 分词，空格连接
    返回的字符串可直接送入 TF-IDF 向量化。
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    # 去标点
    text = re.sub(f"[{re.escape(string.punctuation)}{hanzi.punctuation}]", "", text)
    # 去空白
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[\r\n\t]", "", text)
    # 分词
    return " ".join(jieba.cut(text))


def normalize_for_cer(text: str) -> str:
    """
    为 jiwer CER/WER 准备：
    - 去掉说话人标记
    - 去标点、空白
    - 字符逐个空格分隔（CER 需要字符级）
    """
    stripped = strip_speaker_labels(text)
    stripped = re.sub(f"[{re.escape(string.punctuation)}{hanzi.punctuation}]", "", stripped)
    stripped = re.sub(r"\s+", "", stripped)
    return " ".join(list(stripped))
