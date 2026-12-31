"""analytics DuckDB 分析层的单元测试。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mewcode.agent import (
    LoopComplete,
    StreamText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
)
from mewcode.observability import (
    JsonlExporter,
    ObservationRecorder,
    Resource,
    TraceAnalytics,
)


def _resource(work_dir: str, model: str) -> Resource:
    return Resource(
        mewcode_version="0.2.0",
        python_version="3.12.13",
        os_name="Windows",
        os_version="11",
        architecture="AMD64",
        provider_name="anthropic",
        protocol="anthropic",
        model=model,
        work_dir=work_dir,
    )


async def _build_session(
    work_dir: str, session_id: str, model: str, tool_error: bool
) -> None:
    resource = _resource(work_dir, model)
    exporter = JsonlExporter(
        session_id=session_id, work_dir=work_dir, resource=resource
    )
    recorder = ObservationRecorder(exporter)
    recorder.start(session_id, resource)

    recorder.on_event(StreamText(text="working"))
    recorder.on_event(
        ToolUseEvent(
            tool_name="Bash", tool_id="t1", arguments={"command": "ls"}
        )
    )
    recorder.on_event(UsageEvent(input_tokens=1000, output_tokens=500))
    recorder.on_event(
        ToolResultEvent(
            tool_id="t1",
            tool_name="Bash",
            output="error" if tool_error else "ok",
            outcome="failed" if tool_error else "succeeded",
            error_code="execution_failed" if tool_error else None,
            elapsed=0.12,
        )
    )
    recorder.on_event(TurnComplete(turn=1))
    recorder.on_event(LoopComplete(total_turns=1))
    await recorder.aclose()


@pytest.fixture
def traces_root(tmp_path: Path) -> Path:
    async def _build() -> None:
        await _build_session(
            str(tmp_path), "s1", "claude-sonnet-4", tool_error=False
        )
        await _build_session(
            str(tmp_path), "s2", "claude-sonnet-4", tool_error=True
        )

    asyncio.run(_build())
    return tmp_path / ".mewcode" / "traces"


@pytest.mark.asyncio
async def test_tool_failure_rate(traces_root: Path):
    with TraceAnalytics(traces_root) as analytics:
        rows = analytics.tool_failure_rate()

    assert len(rows) == 1
    row = rows[0]
    assert row["tool_name"] == "Bash"
    assert row["calls"] == 2
    assert row["failures"] == 1
    assert row["failure_rate_pct"] == pytest.approx(50.0)


@pytest.mark.asyncio
async def test_session_summary(traces_root: Path):
    with TraceAnalytics(traces_root) as analytics:
        rows = analytics.session_summary()

    assert len(rows) == 2
    ids = {row["session_id"] for row in rows}
    assert ids == {"s1", "s2"}
    for row in rows:
        assert row["turns"] == 1
        assert row["input_tokens"] == 1000
        assert row["output_tokens"] == 500
        assert row["cost_usd"] == pytest.approx(0.0105)


@pytest.mark.asyncio
async def test_llm_summary(traces_root: Path):
    with TraceAnalytics(traces_root) as analytics:
        summary = analytics.llm_summary()

    assert summary["calls"] == 2
    assert summary["input_tokens"] == 2000
    assert summary["output_tokens"] == 1000
    assert summary["cost_usd"] == pytest.approx(0.021)


@pytest.mark.asyncio
async def test_overall_metrics(traces_root: Path):
    with TraceAnalytics(traces_root) as analytics:
        metrics = analytics.overall_metrics()

    assert metrics["session_count"] == 2
    assert metrics["avg_turns"] == pytest.approx(1.0)
    assert metrics["tool_calls"] == 2
    assert metrics["tool_failures"] == 1
    assert metrics["total_cost_usd"] == pytest.approx(0.021)


@pytest.mark.asyncio
async def test_accepts_single_trace_file(traces_root: Path):
    single = traces_root / "s1" / "trace.jsonl"
    with TraceAnalytics(single) as analytics:
        assert analytics.session_summary()[0]["session_id"] == "s1"


def test_missing_path_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        TraceAnalytics(tmp_path / "does-not-exist")
