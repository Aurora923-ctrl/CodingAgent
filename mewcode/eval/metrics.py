"""评测指标聚合：把一批 EvalResult 汇总为 6.2 节的北极星指标。

数据来源是每个任务的 ``check_report`` / ``judge_report`` 与其独立 Trace。
这里不依赖 DuckDB，直接读取 JSONL，保证评测层自包含、易测试；trace 层
的交互式 SQL 分析仍由 ``observability.analytics`` 负责。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TaskMetrics:
    task_id: str
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_creation: int = 0
    cost_usd: float = 0.0
    wall_time_ms: float = 0.0
    tool_failures: int = 0
    tool_outcomes: dict[str, int] = field(default_factory=lambda: {
        "succeeded": 0, "not_started": 0, "failed": 0, "unknown": 0,
        "interrupted": 0, "legacy": 0,
    })
    retries: int = 0
    compacted: bool = False
    ttft_ms: list[float] = field(default_factory=list)
    tool_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def total_input_processed(self) -> int:
        """模型实际处理的全部输入：未缓存部分 + 缓存命中部分。"""
        return self.input_tokens + self.cache_read

    @property
    def tool_calls(self) -> int:
        return sum(b["calls"] for b in self.tool_breakdown.values())


def _read_spans(trace_dir: str) -> list[dict[str, Any]]:
    path = Path(trace_dir) / "trace.jsonl"
    if not trace_dir or not path.exists():
        return []
    spans: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            spans.append(json.loads(line))
    return spans


def load_efficiency(trace_dir: str, task_id: str = "") -> dict:
    """在 Worktree 清理前提取效率摘要，供 EvalResult 持久携带。"""
    return asdict(_load_from_trace(task_id, trace_dir))


def _load_task_metrics(result: Any) -> TaskMetrics:
    # Worktree 已在 run_single 结束时清理，优先使用结果中携带的效率快照。
    if getattr(result, "efficiency", None):
        return TaskMetrics(**result.efficiency)
    return _load_from_trace(result.task_id, result.trace_dir)


def _load_from_trace(task_id: str, trace_dir: str) -> TaskMetrics:
    metrics = TaskMetrics(task_id=task_id)
    for span in _read_spans(trace_dir):
        kind = span.get("kind")
        attrs = span.get("attributes") or {}

        if kind == "session":
            metrics.turns = int(attrs.get("session.turns") or 0)
            metrics.input_tokens = int(
                attrs.get("session.total_input_tokens") or 0
            )
            metrics.output_tokens = int(
                attrs.get("session.total_output_tokens") or 0
            )
            metrics.cache_read = int(
                attrs.get("session.total_cache_read_tokens") or 0
            )
            metrics.cache_creation = int(
                attrs.get("session.total_cache_creation_tokens") or 0
            )
            metrics.cost_usd = float(
                attrs.get("session.total_cost_usd") or 0.0
            )
            metrics.wall_time_ms = float(span.get("duration_ms") or 0.0)
        elif kind == "tool":
            if "tool.name" not in attrs:
                continue
            name = attrs.get("tool.name", "unknown")
            bucket = metrics.tool_breakdown.setdefault(
                name, {
                    "calls": 0, "failures": 0, "succeeded": 0,
                    "not_started": 0, "failed": 0, "unknown": 0,
                    "interrupted": 0, "legacy": 0,
                }
            )
            bucket["calls"] += 1
            outcome = attrs.get("tool.outcome")
            if outcome in {"succeeded", "not_started", "failed", "unknown"}:
                bucket[outcome] += 1
                metrics.tool_outcomes[outcome] += 1
            elif attrs.get("tool.interrupted"):
                bucket["interrupted"] += 1
                metrics.tool_outcomes["interrupted"] += 1
            else:
                bucket["legacy"] += 1
                metrics.tool_outcomes["legacy"] += 1
            if bool(attrs.get("tool.is_error")):
                bucket["failures"] += 1
                metrics.tool_failures += 1
        elif kind == "compact":
            metrics.compacted = True
        elif kind == "llm":
            ttft = attrs.get("gen_ai.time_to_first_token_ms")
            if ttft is not None:
                metrics.ttft_ms.append(float(ttft))
            for event in span.get("events") or []:
                if event.get("name") == "retry":
                    metrics.retries += 1
    return metrics


def _task_succeeded(result: Any) -> bool:
    """客观通过 且（配置 Judge 时）Judge 综合分过阈值。"""
    check = result.check_report or {}
    if not check.get("passed"):
        return False
    judge = result.judge_report
    if judge is not None and not judge.get("passed"):
        return False
    return True


# ----------------------------------------------------------------------
# 统计工具
# ----------------------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _percentile(values: list[float], p: float) -> float:
    """线性插值分位数，p 取 0~100。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (p / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(ordered[low])
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _success_rate(pairs: list[tuple[Any, TaskMetrics]]) -> float | None:
    if not pairs:
        return None
    wins = sum(1 for result, _ in pairs if _task_succeeded(result))
    return round(wins / len(pairs), 4)


def aggregate(results: list[Any]) -> dict[str, Any]:
    """计算全部北极星指标并附带每任务明细，供报告渲染与下钻。"""
    pairs = [(result, _load_task_metrics(result)) for result in results]
    total = len(results)

    success_count = sum(
        1 for result, _ in pairs if _task_succeeded(result)
    )
    turns = [m.turns for _, m in pairs]
    tokens = [m.total_tokens for _, m in pairs]
    costs = [m.cost_usd for _, m in pairs]
    walls = [m.wall_time_ms for _, m in pairs]
    ttfts = [value for _, m in pairs for value in m.ttft_ms]

    total_tool_calls = sum(m.tool_calls for _, m in pairs)
    total_tool_failures = sum(m.tool_failures for _, m in pairs)
    total_retries = sum(m.retries for _, m in pairs)
    total_cache_read = sum(m.cache_read for _, m in pairs)
    total_input_processed = sum(m.total_input_processed for _, m in pairs)

    merged_tools: dict[str, dict[str, int]] = {}
    for _, m in pairs:
        for name, bucket in m.tool_breakdown.items():
            target = merged_tools.setdefault(
                name, {
                    "calls": 0, "failures": 0, "succeeded": 0,
                    "not_started": 0, "failed": 0, "unknown": 0,
                    "interrupted": 0, "legacy": 0,
                }
            )
            for key in target:
                target[key] += bucket.get(key, 0)
    tool_breakdown = [
        {
            "tool": name,
            "calls": bucket["calls"],
            "failures": bucket["failures"],
            "succeeded": bucket["succeeded"],
            "not_started": bucket["not_started"],
            "failed": bucket["failed"],
            "unknown": bucket["unknown"],
            "interrupted": bucket["interrupted"],
            "legacy": bucket["legacy"],
            "failure_rate_pct": (
                round(100.0 * bucket["failures"] / bucket["calls"], 2)
                if bucket["calls"]
                else 0.0
            ),
        }
        for name, bucket in sorted(
            merged_tools.items(),
            key=lambda kv: (-kv[1]["failures"], -kv[1]["calls"]),
        )
    ]

    # 压缩质量损失：触发压缩任务的成功率 - 未触发任务的成功率。
    compacted = [(r, m) for r, m in pairs if m.compacted]
    normal = [(r, m) for r, m in pairs if not m.compacted]
    rate_compacted = _success_rate(compacted)
    rate_normal = _success_rate(normal)
    if rate_compacted is None or rate_normal is None:
        compact_quality_loss = None
    else:
        compact_quality_loss = round(rate_compacted - rate_normal, 4)

    error_count = sum(
        1
        for result, _ in pairs
        if (result.check_report or {}).get("end_status") != "completed"
    )

    per_task = [
        {
            "task_id": result.task_id,
            "success": _task_succeeded(result),
            "end_status": (result.check_report or {}).get("end_status"),
            "turns": m.turns,
            "tokens": m.total_tokens,
            "cost_usd": round(m.cost_usd, 6),
            "wall_time_ms": round(m.wall_time_ms, 2),
            "compacted": m.compacted,
            "tool_calls": m.tool_calls,
            "tool_failures": m.tool_failures,
            "tool_outcomes": dict(m.tool_outcomes),
            "cache_read": m.cache_read,
            "cache_creation": m.cache_creation,
            "cache_hit_rate": (
                round(m.cache_read / m.total_input_processed, 4)
                if m.total_input_processed
                else None
            ),
            "judge_weighted": (result.judge_report or {}).get(
                "weighted_score"
            ),
        }
        for result, m in pairs
    ]

    # 裁判团明细：单裁判为扁平结构，多裁判带 panel_agreement，这里仅收集
    # 多裁判 panel，供报告渲染一致性校准区块。
    judge_panels = []
    for result, _ in pairs:
        report = result.judge_report
        if not report or "panel_agreement" not in report:
            continue
        judge_panels.append(
            {
                "task_id": result.task_id,
                "judge_model": report["judge_model"],
                "mean_weighted_score": report["mean_weighted_score"],
                "panel_agreement": report["panel_agreement"],
                "judges": report["judges"],
            }
        )

    return {
        "task_count": total,
        "success_count": success_count,
        "success_rate": (
            round(success_count / total, 4) if total else 0.0
        ),
        "avg_turns": round(_mean(turns), 2),
        "median_turns": round(_median(turns), 2),
        "avg_tokens": round(_mean(tokens), 2),
        "median_tokens": round(_median(tokens), 2),
        "avg_cost_usd": round(_mean(costs), 6),
        "total_cost_usd": round(sum(costs), 6),
        "tool_calls": total_tool_calls,
        "tool_failures": total_tool_failures,
        "tool_outcomes": {
            key: sum(m.tool_outcomes[key] for _, m in pairs)
            for key in ("succeeded", "not_started", "failed", "unknown", "interrupted", "legacy")
        },
        "tool_failure_rate": (
            round(total_tool_failures / total_tool_calls, 4)
            if total_tool_calls
            else 0.0
        ),
        "tool_breakdown": tool_breakdown,
        "compacted_count": len(compacted),
        "compact_quality_loss": compact_quality_loss,
        # 命中率 = 缓存命中输入 / 模型实际处理的全部输入（未缓存+缓存）。
        # 有输入但无命中时为 0.0；完全没有输入才是 None。
        "cache_hit_rate": (
            round(total_cache_read / total_input_processed, 4)
            if total_input_processed
            else None
        ),
        "ttft_p50": round(_percentile(ttfts, 50), 2),
        "ttft_p95": round(_percentile(ttfts, 95), 2),
        "wall_time_p50": round(_percentile(walls, 50), 2),
        "wall_time_p95": round(_percentile(walls, 95), 2),
        "error_rate": (
            round(error_count / total, 4) if total else 0.0
        ),
        "retry_rate": round(total_retries / total, 4) if total else 0.0,
        "per_task": per_task,
        "judge_panels": judge_panels,
    }
