"""统一的 token 计数：优先真实 tokenizer，缺失时降级到字符启发式。

真实 tokenizer 采用 tiktoken（OpenAI 开源的 BPE 分词实现），它对中英文都能给出
比"3.5 字符/token"准确得多的计数——尤其中文，一个汉字在 BPE 下通常对应 1 个以上
token，字符启发式会严重低估。tiktoken 是可选依赖：未安装或编码加载失败时自动
降级到字符启发式，保证核心功能在最小依赖下仍可运行。
"""

from __future__ import annotations

import threading

# 降级用的字符/token 比率，与历史启发式一致
FALLBACK_CHARS_PER_TOKEN = 3.5
# tiktoken 通用 BPE 编码：cl100k_base 覆盖 GPT-4/3.5 系列，
# 对其他厂商模型也作为比字符启发式好得多的近似
DEFAULT_ENCODING = "cl100k_base"

_encoder = None
_encoder_lock = threading.Lock()
_encoder_tried = False


def _get_encoder():
    """懒加载 tiktoken 编码器；任何失败都缓存为 None，避免反复尝试。"""
    global _encoder, _encoder_tried
    if _encoder is not None:
        return _encoder
    if _encoder_tried:
        return None
    with _encoder_lock:
        if _encoder is None and not _encoder_tried:
            try:
                import tiktoken

                _encoder = tiktoken.get_encoding(DEFAULT_ENCODING)
            except Exception:
                _encoder = None
            _encoder_tried = True
    return _encoder


def tokenizer_available() -> bool:
    """当前是否成功启用真实 tokenizer。"""
    return _get_encoder() is not None


def count_tokens(text: str) -> int:
    """对一段文本计数 token；无 tokenizer 时降级到字符启发式。

    `disallowed_special=()` 让工具内容里出现的特殊字符也按普通文本编码，
    不会因命中特殊 token 而报错。
    """
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return int(len(text) / FALLBACK_CHARS_PER_TOKEN)
