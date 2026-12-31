"""pricing 价格表与成本估算的单元测试。"""

from __future__ import annotations

import pytest

from mewcode.observability.pricing import estimate_cost, get_pricing


def test_estimate_cost_basic():
    # 1000 输入 * 3.0 + 500 输出 * 15.0 = 10500 / 1M
    cost = estimate_cost("claude-sonnet-4", input_tokens=1000, output_tokens=500)
    assert cost == pytest.approx(0.0105)


def test_estimate_cost_cache_read_uses_discount():
    # 1000 缓存读取 * 0.30 = 300 / 1M
    cost = estimate_cost(
        "claude", input_tokens=0, output_tokens=0, cache_read_tokens=1000
    )
    assert cost == pytest.approx(0.0003)


def test_estimate_cost_cache_creation_uses_input_price():
    # 1000 缓存写入按输入价 3.0 = 3000 / 1M
    cost = estimate_cost(
        "claude", input_tokens=0, output_tokens=0, cache_creation_tokens=1000
    )
    assert cost == pytest.approx(0.003)


def test_estimate_cost_unknown_model_returns_zero():
    assert estimate_cost("some-future-model", 1000, 1000) == 0.0


def test_get_pricing_substring_match():
    prices = get_pricing("gpt-4o-2024-08-06")
    assert prices is not None
    assert prices[0] == 2.5


def test_get_pricing_unknown_returns_none():
    assert get_pricing("nonexistent-model") is None


def test_estimate_cost_with_pricing_override():
    custom = {"custom-model": (1.0, 2.0, 0.1)}
    cost = estimate_cost(
        "custom-model-x",
        input_tokens=1_000_000,
        output_tokens=0,
        pricing=custom,
    )
    assert cost == pytest.approx(1.0)
