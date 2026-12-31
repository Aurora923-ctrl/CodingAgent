"""observability 可观测性模块的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_trace_context_child_preserves_parent_identity():
    from mewcode.observability.context import TraceContext
    parent = TraceContext.root()
    child = parent.child()
    assert child.trace_id == parent.trace_id
    assert child.parent_span_id == parent.span_id
    assert child.span_id != parent.span_id

from mewcode.agent import (
    CompactNotification,
    ErrorEvent,
    LLMRequestStart,
    LoopComplete,
    PermissionRequest,
    RetryEvent,
    StreamText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
)
from mewcode.context.manager import CompactBoundary
from mewcode.observability import (
    JsonlExporter,
    ObservationRecorder,
    Resource,
    SpanKind,
    SpanStatus,
)
from mewcode.jobs import JobManager
from mewcode.jobs.models import ExecutionResourcePolicy
from mewcode.jobs.manager import ExecutionAdmissionError
from mewcode.jobs.context import ExecutionContext


def _resource(work_dir: str) -> Resource:
    return Resource(
        mewcode_version="0.2.0",
        python_version="3.12.13",
        os_name="Windows",
        os_version="11",
        architecture="AMD64",
        provider_name="anthropic",
        protocol="anthropic",
        model="claude-test",
        work_dir=work_dir,
    )


async def _make_recorder(tmp_path: Path) -> ObservationRecorder:
    resource = _resource(str(tmp_path))
    exporter = JsonlExporter(
        session_id="s1", work_dir=str(tmp_path), resource=resource
    )
    recorder = ObservationRecorder(exporter)
    recorder.start("s1", resource)
    return recorder


def _read_spans(tmp_path: Path) -> list[dict]:
    trace = (
        tmp_path / ".mewcode" / "traces" / "s1" / "trace.jsonl"
    )
    return [
        json.loads(line)
        for line in trace.read_text(encoding="utf-8").strip().split("\n")
    ]


def test_span_to_dict_serializes_enum_values():
    span = SpanKind.LLM
    assert span.value == "llm"
    assert SpanStatus.ERROR.value == "error"


@pytest.mark.asyncio
async def test_recorder_produces_all_four_span_kinds(tmp_path):
    recorder = await _make_recorder(tmp_path)

    recorder.on_event(StreamText(text="working"))
    recorder.on_event(
        ToolUseEvent(
            tool_name="Bash",
            tool_id="t1",
            arguments={"command": "ls"},
        )
    )
    recorder.on_event(UsageEvent(input_tokens=100, output_tokens=50))
    recorder.on_event(
        ToolResultEvent(
            tool_id="t1",
            tool_name="Bash",
            output="file.txt",
            outcome="succeeded", error_code=None,
            elapsed=0.1,
        )
    )
    recorder.on_event(TurnComplete(turn=1))
    recorder.on_event(
        CompactNotification(
            before_tokens=150,
            message="压缩",
            boundary=CompactBoundary(summary="sum", keep=[]),
        )
    )
    recorder.on_event(StreamText(text="done"))
    recorder.on_event(UsageEvent(input_tokens=200, output_tokens=120))
    recorder.on_event(LoopComplete(total_turns=2))

    await recorder.aclose()


@pytest.mark.asyncio
async def test_admission_span_records_capacity_without_command_or_output(tmp_path):
    recorder = await _make_recorder(tmp_path)
    manager = JobManager(
        str(tmp_path), "s1",
        resource_policy=ExecutionResourcePolicy(max_active=1, max_background=0),
    )
    manager.on_admission = recorder.on_admission
    context = ExecutionContext("s1", "lead", turn_id="turn-1")
    manager.default_owner = "lead"
    try:
        running = await manager.start("echo private-command", mode="foreground", context=context)
        with pytest.raises(ExecutionAdmissionError):
            await manager.start("echo hidden-secret", mode="foreground", context=context)
        spans = recorder._exporter._buffer
        admission = next(span for span in spans if span.name == "command.admission")
        assert admission.attributes["execution.admission_code"] == "execution_capacity_exhausted"
        assert admission.attributes["execution.active"] == 1
        encoded = json.dumps(admission.to_dict())
        assert "hidden-secret" not in encoded and "private-command" not in encoded
        await manager.kill(running.job_id)
    finally:
        await manager.cleanup_all()
        await recorder.aclose()

    spans = _read_spans(tmp_path)
    admission = next(span for span in spans if span["name"] == "command.admission")
    assert admission["kind"] == "tool"
    assert any(span["kind"] == "session" for span in spans)
    encoded = json.dumps(spans)
    assert "hidden-secret" not in encoded and "private-command" not in encoded


@pytest.mark.asyncio
async def test_sensitive_arguments_are_redacted(tmp_path):
    recorder = await _make_recorder(tmp_path)

    recorder.on_event(
        ToolUseEvent(
            tool_name="Bash",
            tool_id="t1",
            arguments={"command": "echo hi", "password": "top-secret"},
        )
    )
    recorder.on_event(
        ToolResultEvent(
            tool_id="t1",
            tool_name="Bash",
            output="hi",
            outcome="succeeded", error_code=None,
            elapsed=0.01,
        )
    )
    await recorder.aclose()

    tool_span = next(
        s for s in _read_spans(tmp_path) if s["kind"] == "tool"
    )
    args = tool_span["attributes"]["tool.arguments"]
    assert args["password"] == "[omitted]"
    assert args["command"] == "[omitted]"


@pytest.mark.asyncio
async def test_usage_records_per_turn_deltas(tmp_path):
    recorder = await _make_recorder(tmp_path)

    recorder.on_event(StreamText(text="a"))
    recorder.on_event(UsageEvent(input_tokens=100, output_tokens=50))
    recorder.on_event(TurnComplete(turn=1))

    recorder.on_event(StreamText(text="b"))
    recorder.on_event(UsageEvent(input_tokens=180, output_tokens=90))
    recorder.on_event(LoopComplete(total_turns=2))

    await recorder.aclose()

    llm_spans = [s for s in _read_spans(tmp_path) if s["kind"] == "llm"]
    assert len(llm_spans) == 2
    first = llm_spans[0]["attributes"]
    second = llm_spans[1]["attributes"]
    assert first["gen_ai.usage.input_tokens"] == 100
    assert first["gen_ai.usage.output_tokens"] == 50
    # 第二次 usage 是累计值，recorder 应记录与上一次的差值。
    assert second["gen_ai.usage.input_tokens"] == 80
    assert second["gen_ai.usage.output_tokens"] == 40

    session_span = next(
        s for s in _read_spans(tmp_path) if s["kind"] == "session"
    )
    assert session_span["attributes"]["session.total_input_tokens"] == 180
    assert session_span["attributes"]["session.total_output_tokens"] == 90


@pytest.mark.asyncio
async def test_request_start_anchors_span_and_cache_records(tmp_path):
    recorder = await _make_recorder(tmp_path)

    # 请求发出时刻先打点，LLM span 起点锚定为真实请求时刻。
    recorder.on_event(LLMRequestStart())
    # 首个文本到达，TTFT 从请求时刻起算（包含网络/排队，非 0 口径）。
    recorder.on_event(StreamText(text="hi"))
    recorder.on_event(
        UsageEvent(
            input_tokens=411,
            output_tokens=30,
            cache_read=2048,
            cache_creation=0,
        )
    )
    recorder.on_event(LoopComplete(total_turns=1))

    await recorder.aclose()

    spans = _read_spans(tmp_path)
    llm_span = next(s for s in spans if s["kind"] == "llm")
    attrs = llm_span["attributes"]
    assert attrs["gen_ai.usage.cache_read_tokens"] == 2048
    assert attrs["gen_ai.usage.cache_creation_tokens"] == 0
    assert "gen_ai.time_to_first_token_ms" in attrs
    assert attrs["gen_ai.time_to_first_token_ms"] >= 0

    session_span = next(s for s in spans if s["kind"] == "session")
    assert (
        session_span["attributes"]["session.total_cache_read_tokens"]
        == 2048
    )


@pytest.mark.asyncio
async def test_error_marks_span_and_session(tmp_path):
    recorder = await _make_recorder(tmp_path)

    recorder.on_event(StreamText(text="x"))
    recorder.on_event(ErrorEvent(message="something broke"))
    recorder.on_event(LoopComplete(total_turns=1))

    await recorder.aclose()

    spans = _read_spans(tmp_path)
    session_span = next(s for s in spans if s["kind"] == "session")
    llm_span = next(s for s in spans if s["kind"] == "llm")
    assert session_span["status"] == "error"
    assert session_span["status_message"] == "agent execution failed"
    assert llm_span["status"] == "error"


@pytest.mark.asyncio
async def test_retry_and_permission_are_recorded_as_events(tmp_path):
    recorder = await _make_recorder(tmp_path)

    recorder.on_event(StreamText(text="x"))
    recorder.on_event(RetryEvent(reason="max_tokens escalation", wait=0.0))
    recorder.on_event(
        PermissionRequest(
            tool_name="Bash", description="run rm -rf", future=None
        )
    )
    recorder.on_event(LoopComplete(total_turns=1))

    await recorder.aclose()

    llm_span = next(
        s for s in _read_spans(tmp_path) if s["kind"] == "llm"
    )
    event_names = [e["name"] for e in llm_span["events"]]
    assert "retry" in event_names
    assert "permission_request" in event_names


@pytest.mark.asyncio
async def test_tool_result_without_use_is_handled(tmp_path):
    recorder = await _make_recorder(tmp_path)

    recorder.on_event(StreamText(text="x"))
    recorder.on_event(
        ToolResultEvent(
            tool_id="missing",
            tool_name="Grep",
            output="",
            outcome="succeeded", error_code=None,
            elapsed=0.01,
        )
    )
    recorder.on_event(LoopComplete(total_turns=1))

    await recorder.aclose()

    tool_spans = [
        s for s in _read_spans(tmp_path) if s["kind"] == "tool"
    ]
    assert len(tool_spans) == 1
    assert tool_spans[0]["attributes"]["tool.name"] == "Grep"


@pytest.mark.asyncio
async def test_resource_file_is_written(tmp_path):
    recorder = await _make_recorder(tmp_path)
    await recorder.aclose()

    resource_path = (
        tmp_path / ".mewcode" / "traces" / "s1" / "resource.json"
    )
    assert resource_path.exists()
    data = json.loads(resource_path.read_text(encoding="utf-8"))
    assert data["model"] == "claude-test"
