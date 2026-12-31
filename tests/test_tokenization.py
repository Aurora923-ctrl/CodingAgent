"""统一 token 计数模块测试。

覆盖真实 tokenizer 路径、字符启发式降级、空文本与中文低估问题；通过 monkeypatch
强制两条路径，使测试不依赖环境里是否安装 tiktoken。
"""

from __future__ import annotations

from mewcode import tokenization
from mewcode.tokenization import FALLBACK_CHARS_PER_TOKEN, count_tokens


class _FakeEncoder:
    def encode(self, text: str, disallowed_special=None):
        # 用确定性长度模拟 BPE 输出
        return [1] * max(1, len(text))


def test_empty_text_is_zero() -> None:
    assert count_tokens("") == 0


def test_real_tokenizer_uses_encoder(monkeypatch) -> None:
    class _Three:
        def encode(self, text, disallowed_special=None):
            return [1, 2, 3]

    monkeypatch.setattr(tokenization, "_get_encoder", lambda: _Three())
    assert count_tokens("hello") == 3


def test_fallback_uses_char_heuristic(monkeypatch) -> None:
    monkeypatch.setattr(tokenization, "_get_encoder", lambda: None)
    text = "abcdefg"  # 7 字符
    assert count_tokens(text) == int(len(text) / FALLBACK_CHARS_PER_TOKEN)


def test_tokenizer_available_reflects_encoder(monkeypatch) -> None:
    monkeypatch.setattr(tokenization, "_get_encoder", lambda: object())
    assert tokenization.tokenizer_available() is True
    monkeypatch.setattr(tokenization, "_get_encoder", lambda: None)
    assert tokenization.tokenizer_available() is False


def test_chinese_real_count_exceeds_heuristic(monkeypatch) -> None:
    # 不依赖 tiktoken 是否安装：用真实编码器（若有）或模拟一个"不低估"的编码器
    if tokenization.tokenizer_available():
        text = "决策日志在压缩后保留关键信息"
        assert count_tokens(text) > int(len(text) / FALLBACK_CHARS_PER_TOKEN)
    else:
        monkeypatch.setattr(tokenization, "_get_encoder", lambda: _FakeEncoder())
        text = "决策日志在压缩后保留关键信息"
        assert count_tokens(text) > int(len(text) / FALLBACK_CHARS_PER_TOKEN)
