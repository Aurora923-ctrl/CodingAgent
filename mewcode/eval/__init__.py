"""MewCode 离线评测：隔离执行、Trace 采集、客观/主观判定与报告。"""

from mewcode.eval.metrics import aggregate
from mewcode.eval.report import render_html
from mewcode.eval.runner import EvalResult, EvalRunner
from mewcode.eval.schema import EvalTask

__all__ = [
    "EvalResult",
    "EvalRunner",
    "EvalTask",
    "aggregate",
    "render_html",
]
