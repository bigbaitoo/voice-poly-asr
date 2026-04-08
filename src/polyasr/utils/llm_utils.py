"""
utils/llm_utils.py — LLM 输出处理工具

提供对推理模型（DeepSeek R1 等）输出的解析工具，
主要处理 <think>...</think> 思维链标签。

原始文件：extract_result.py / src/asr/utils/text_extractor.py

用法：
    from polyasr.utils.llm_utils import extract_think_chain
    think, answer = extract_think_chain(raw_output)
"""
from __future__ import annotations

import re


def extract_think_chain(text: str) -> tuple[str, str]:
    """从推理模型输出中分离思维链和最终答案。

    兼容两种格式：
      - <think>...</think> answer
      - <think><think>...</think> answer（双层嵌套，部分模型会输出）

    Args:
        text: 模型原始输出文本

    Returns:
        (think_content, answer_content)
        - think_content: <think> 标签内的推理过程，无标签时为空字符串
        - answer_content: </think> 之后的最终答案，无 </think> 时为空字符串
    """
    pattern = r"<think>(.*?)</think>|<think><think>(.*?)</think>"
    matches = re.findall(pattern, text, re.DOTALL)
    think_content = "\n".join(
        "".join(filter(None, m)) for m in matches
    ).strip()

    match_end = re.search(r"</think>(.*)", text, re.DOTALL)
    answer_content = match_end.group(1).strip() if match_end else ""

    return think_content, answer_content


def strip_think_chain(text: str) -> str:
    """返回去掉 <think>...</think> 后的纯答案文本。

    若无思维链标签则原样返回。
    """
    _, answer = extract_think_chain(text)
    return answer if answer else text
