"""时间工具：统一使用墙钟时间（UTC），可跨进程对齐。"""

from __future__ import annotations

import time


def unix_nano_now() -> int:
    """返回当前墙钟时间的 Unix 纳秒时间戳。"""
    return time.time_ns()


def duration_ms(start_ns: int, end_ns: int) -> float:
    """根据起止墙钟纳秒计算毫秒时长。"""
    return (end_ns - start_ns) / 1_000_000.0
