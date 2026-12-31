"""模型价格表与成本估算。

价格口径：每个三元组表示 (每百万 token 输入价, 每百万 token 输出价,
每百万 token 缓存读取价)，单位美元。缓存写入（cache creation）按正常输入价计。

注意：模型价格与具体版本强绑定且会随官方调整，下表中的数值仅用于离线估算，
可能已经过时，真实计费请以模型厂商官方报价为准。运行时可通过 pricing 参数
传入自定义价格表进行覆盖。
"""

from __future__ import annotations

from typing import TypeAlias

# (输入价/M, 输出价/M, 缓存读取价/M)，单位美元
PriceTriple: TypeAlias = tuple[float, float, float]

MODEL_PRICING: dict[str, PriceTriple] = {
    # 更具体的模型名放在前面，匹配时按字典顺序首个命中
    "claude": (3.0, 15.0, 0.30),
    "gpt-4.1": (2.0, 8.0, 0.50),
    "gpt-4o": (2.5, 10.0, 1.25),
    # qwen3.8-max：官方人民币 输入12 / 输出36 / 缓存读1.5 元每百万 token，
    # 按 7.2 汇率换算为美元（2026-11 离线估算，实际以官方报价为准）
    "qwen3.8-max": (1.6667, 5.0, 0.2083),
}


def get_pricing(
    model: str,
    pricing: dict[str, PriceTriple] | None = None,
) -> PriceTriple | None:
    """按模型名做小写子串匹配，返回价格三元组；未命中返回 None。"""
    table = MODEL_PRICING if pricing is None else pricing
    name = model.lower()
    for key, prices in table.items():
        if key.lower() in name:
            return prices
    return None


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
    pricing: dict[str, PriceTriple] | None = None,
) -> float:
    """估算单次 LLM 调用成本（美元）。

    参数语义：
    - input_tokens：未命中缓存的正常输入 token（不含缓存部分）；
    - cache_read_tokens：命中缓存读取的 token，按缓存读取折扣价；
    - cache_creation_tokens：写入缓存的 token，按正常输入价；
    - output_tokens：生成的输出 token。

    未知模型无法估算，返回 0.0 而不是抛错，保证分析链路不中断。
    """
    prices = get_pricing(model, pricing)
    if prices is None:
        return 0.0

    input_price, output_price, cache_read_price = prices
    total = (
        input_tokens * input_price
        + output_tokens * output_price
        + cache_read_tokens * cache_read_price
        + cache_creation_tokens * input_price
    )
    return round(total / 1_000_000.0, 8)
