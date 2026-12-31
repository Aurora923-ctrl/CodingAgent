"""metrics 指标聚合的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

from mewcode.eval.metrics import aggregate
from mewcode.eval.runner import EvalResult


def _span(kind: str, attributes: dict, duration_ms=None, events=None) -> dict:
    return {
        "span_id": "s",
        "trace_id": "t",
        "parent_span_id": None,
        "name": kind,
        "kind": kind,
        "start_time_unix_ns": 0,
        "end_time_unix_ns": 0,
        "duration_ms": duration_ms,
        "status": "ok",
        "status_message": "",
        "attributes": attributes,
        "events": events or [],
    }


def _write_trace(trace_dir: Path, spans: list[dict]) -> str:
    trace_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(span) for span in spans),
        encoding="utf-8",
    )
    return str(trace_dir)


def _success_result(tmp_path: Path) -> EvalResult:
    spans = [
        _span(
            "session",
            {
                "session.id": "task1",
                "session.turns": 3,
                "session.total_input_tokens": 1000,
                "session.total_output_tokens": 500,
                "session.total_tool_calls": 2,
                "session.total_cost_usd": 0.01,
            },
            duration_ms=1500,
        ),
        _span("tool", {"tool.name": "bash", "tool.is_error": True}),
        _span("tool", {"tool.name": "read", "tool.is_error": False}),
        _span("compact", {"compact.before_tokens": 100}),
        _span("llm", {"gen_ai.time_to_first_token_ms": 120.0}),
    ]
    trace_dir = _write_trace(tmp_path / "trace1", spans)
    return EvalResult(
        task_id="task1",
        success=True,
        output_text="done",
        trace_dir=trace_dir,
        check_report={"passed": True, "end_status": "completed"},
        judge_report={
            "passed": True,
            "weighted_score": 4.2,
            "pass_threshold": 4,
        },
    )


def _failed_result(tmp_path: Path) -> EvalResult:
    spans = [
        _span(
            "session",
            {
                "session.id": "task2",
                "session.turns": 2,
                "session.total_input_tokens": 800,
                "session.total_output_tokens": 200,
                "session.total_tool_calls": 1,
                "session.total_cost_usd": 0.005,
            },
            duration_ms=900,
        ),
        _span("tool", {"tool.name": "read", "tool.is_error": False}),
        _span("llm", {"gen_ai.time_to_first_token_ms": 80.0}),
    ]
    trace_dir = _write_trace(tmp_path / "trace2", spans)
    return EvalResult(
        task_id="task2",
        success=True,
        output_text="done",
        trace_dir=trace_dir,
        check_report={"passed": False, "end_status": "completed"},
        judge_report=None,
    )


def test_aggregate_success_rate(tmp_path: Path):
    metrics = aggregate(
        [_success_result(tmp_path), _failed_result(tmp_path)]
    )

    assert metrics["task_count"] == 2
    assert metrics["success_count"] == 1
    assert metrics["success_rate"] == 0.5


def test_aggregate_efficiency_means(tmp_path: Path):
    metrics = aggregate(
        [_success_result(tmp_path), _failed_result(tmp_path)]
    )

    # turns: 3 与 2 -> 均值 2.5
    assert metrics["avg_turns"] == 2.5
    # tokens: 1500 与 1000 -> 均值 1250
    assert metrics["avg_tokens"] == 1250
    # cost: 0.01 与 0.005 -> 均值 0.0075
    assert metrics["avg_cost_usd"] == 0.0075


def test_tool_failure_and_breakdown(tmp_path: Path):
    metrics = aggregate(
        [_success_result(tmp_path), _failed_result(tmp_path)]
    )

    # 工具调用共 3 次（bash/read/read），失败 1 次（bash）
    assert metrics["tool_calls"] == 3
    assert metrics["tool_failures"] == 1
    assert metrics["tool_failure_rate"] == round(1 / 3, 4)

    bash = next(
        row for row in metrics["tool_breakdown"]
        if row["tool"] == "bash"
    )
    assert bash["failures"] == 1
    assert bash["failure_rate_pct"] == 100.0


def test_interrupted_tool_is_separate_from_legacy_and_failures(tmp_path: Path):
    spans = [
        _span("tool", {"tool.name": "Bash", "tool.interrupted": True}),
        _span("tool", {"tool.name": "ReadFile"}),
        _span("tool", {
            "tool.name": "MCP", "tool.outcome": "unknown",
            "tool.is_error": True,
        }),
    ]
    trace_dir = _write_trace(tmp_path / "trace-interrupted", spans)
    result = EvalResult(
        task_id="interrupted",
        success=True,
        output_text="",
        trace_dir=trace_dir,
        check_report={"passed": True, "end_status": "completed"},
        judge_report=None,
    )

    metrics = aggregate([result])

    assert metrics["tool_outcomes"] == {
        "succeeded": 0, "not_started": 0, "failed": 0,
        "unknown": 1, "interrupted": 1, "legacy": 1,
    }
    assert metrics["tool_failures"] == 1


def test_compact_quality_loss(tmp_path: Path):
    metrics = aggregate(
        [_success_result(tmp_path), _failed_result(tmp_path)]
    )

    # 仅 task1 触发压缩且成功（1.0），未压缩组 task2 失败（0.0）
    assert metrics["compacted_count"] == 1
    assert metrics["compact_quality_loss"] == 1.0


def test_percentiles(tmp_path: Path):
    metrics = aggregate(
        [_success_result(tmp_path), _failed_result(tmp_path)]
    )

    # wall_time: 1500 与 900
    assert metrics["wall_time_p50"] == 1200.0
    assert metrics["wall_time_p95"] == 1470.0
    # ttft: 120 与 80
    assert metrics["ttft_p50"] == 100.0


def test_cache_hit_rate_zero_when_input_but_no_hit(tmp_path: Path):
    # 有输入但无缓存命中：是真实的 0 命中率，而不是 N/A。
    metrics = aggregate([_success_result(tmp_path)])
    assert metrics["cache_hit_rate"] == 0.0


def test_cache_hit_rate_none_when_no_input(tmp_path: Path):
    # 完全没有输入 token：命中率无法定义，降级 None。
    spans = [
        _span(
            "session",
            {
                "session.id": "empty",
                "session.turns": 0,
                "session.total_input_tokens": 0,
                "session.total_output_tokens": 0,
            },
            duration_ms=0,
        )
    ]
    trace_dir = _write_trace(tmp_path / "trace-empty", spans)
    result = EvalResult(
        task_id="empty",
        success=True,
        output_text="",
        trace_dir=trace_dir,
        check_report={"passed": True, "end_status": "completed"},
        judge_report=None,
    )
    assert aggregate([result])["cache_hit_rate"] is None


def test_cache_hit_rate_computed(tmp_path: Path):
    # 未缓存输入 411 + 缓存命中 2048 = 总处理 2459，命中率 2048/2459。
    spans = [
        _span(
            "session",
            {
                "session.id": "cached",
                "session.turns": 1,
                "session.total_input_tokens": 411,
                "session.total_output_tokens": 30,
                "session.total_cache_read_tokens": 2048,
                "session.total_cache_creation_tokens": 0,
            },
            duration_ms=1000,
        )
    ]
    trace_dir = _write_trace(tmp_path / "trace-cached", spans)
    result = EvalResult(
        task_id="cached",
        success=True,
        output_text="ok",
        trace_dir=trace_dir,
        check_report={"passed": True, "end_status": "completed"},
        judge_report=None,
    )
    metrics = aggregate([result])
    assert metrics["cache_hit_rate"] == round(2048 / 2459, 4)
    assert metrics["per_task"][0]["cache_read"] == 2048


def test_aggregate_empty_results():
    metrics = aggregate([])

    assert metrics["task_count"] == 0
    assert metrics["success_rate"] == 0.0
    assert metrics["tool_breakdown"] == []
