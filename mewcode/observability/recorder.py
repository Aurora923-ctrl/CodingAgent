"""ObservationRecorder：把 AgentEvent 旁路映射为结构化 Span。

设计要点：
- on_event 为同步方法，仅做内存操作，实际写盘由 exporter 后台完成。
- 不另起事件消费者，由 app/remote 在现有事件循环内调用 on_event。
- 任何异常都由调用方兜底，观测逻辑不得影响主对话。
"""

from __future__ import annotations

from typing import Any

from mewcode.agent import (
    CompactNotification,
    ErrorEvent,
    HookEvent,
    LLMRequestStart,
    LoopComplete,
    PermissionRequest,
    RetryEvent,
    StreamText,
    ThinkingText,
    ToolResultEvent,
    TurnComplete,
    UsageEvent,
    ToolUseEvent,
)
from mewcode.observability.clock import duration_ms, unix_nano_now
from mewcode.observability.context import new_span_id, new_trace_id
from mewcode.observability.exporter import JsonlExporter
from mewcode.observability.pricing import estimate_cost
from mewcode.observability.models import (
    Resource,
    Span,
    SpanEvent,
    SpanKind,
    SpanStatus,
)

MAX_ARG_LENGTH = 2000
_SENSITIVE_KEYS = {
    "api_key",
    "token",
    "password",
    "secret",
    "authorization",
}


def _sanitize_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    keys = sorted(str(key)[:128] for key in arguments)[:32]
    return {key: "[omitted]" for key in keys}


class ObservationRecorder:
    def __init__(self, exporter: JsonlExporter) -> None:
        self._exporter = exporter
        self._trace_id: str = ""
        self._session_span: Span | None = None
        self._current_llm_span: Span | None = None
        self._tool_spans: dict[str, Span] = {}
        self._llm_first_text_ns: int | None = None

        self._last_input_total = 0
        self._last_output_total = 0
        self._total_input = 0
        self._total_output = 0
        self._total_cache_read = 0
        self._total_cache_creation = 0
        self._tool_call_count = 0
        self._model = ""
        self._total_cost = 0.0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self, session_id: str, resource: Resource) -> None:
        self._trace_id = new_trace_id()
        self._session_span = Span(
            span_id=new_span_id(),
            trace_id=self._trace_id,
            parent_span_id=None,
            name="session",
            kind=SpanKind.SESSION,
            start_time_unix_ns=unix_nano_now(),
            attributes={
                "session.id": session_id,
                "gen_ai.system": resource.provider_name,
                "gen_ai.model": resource.model,
            },
        )
        self._model = resource.model
        self._exporter.start()

    async def aclose(self) -> None:
        self._close_incomplete()
        await self._exporter.close()

    async def flush(self) -> None:
        await self._exporter.flush()

    def on_execution(self, job) -> None:
        """Terminal process facts, independent from a UI/tool waiter span.

        Do not export command, environment or stdout: shell strings can contain
        secrets that key-based argument redaction cannot reliably recognize.
        """
        attributes = {
            "execution.id": job.job_id,
            "execution.session": job.context.session_id,
            "execution.owner": job.context.agent_id,
            "execution.turn": job.context.turn_id,
            "execution.task": job.context.task_id,
            "execution.origin": job.context.origin,
            "execution.cwd": job.cwd,
            "execution.mode": job.mode,
            "execution.backend": job.backend,
            "execution.exit_code": job.exit_code,
            "execution.finish_reason": job.finish_reason,
            "execution.cleanup_status": job.cleanup_status,
            "execution.output_truncated": job.output_truncated,
            "execution.log_truncated": job.log_truncated,
            "execution.capture_failed": bool(job.capture_error),
            "execution.cleanup_failed": bool(job.cleanup_error),
            "execution.capture_error_stage": next((stage for stage in ("log open", "log write", "output read")
                if job.capture_error.startswith(stage + ":")), "execution" if job.capture_error else ""),
            "execution.cleanup_error_type": job.cleanup_error.partition(":")[0],
            "execution.admission_state": job.admission_state,
            "execution.resource_limit_kind": job.resource_limit_kind,
            "execution.resource_limit_evidence": job.resource_limit_evidence,
            "execution.resource_observation_failed": bool(job.resource_observation_error),
            "execution.peak_job_committed_bytes": job.peak_job_committed_bytes,
            "execution.job_cpu_time_seconds": job.job_cpu_time_seconds,
            "execution.output_evicted": job.output_evicted,
            "execution.resource_limits_enabled": bool(job.effective_resource_limits.get("enabled", False)),
        }
        self._exporter.enqueue(Span(
            span_id=new_span_id(), trace_id=self._trace_id,
            parent_span_id=self._session_span.span_id if self._session_span else None,
            name="command.execution", kind=SpanKind.TOOL,
            start_time_unix_ns=int((job.started_at or job.created_at) * 1e9),
            end_time_unix_ns=int(job.ended_at * 1e9),
            duration_ms=(job.ended_at - (job.started_at or job.created_at)) * 1000,
            status=SpanStatus.OK if job.finish_reason == "exited" and job.exit_code == 0
                and job.cleanup_status == "succeeded" and not job.capture_error else SpanStatus.ERROR,
            attributes=attributes,
        ))

    def on_admission(self, error, context, mode: str) -> None:
        """Record capacity decisions without command text or environment values."""
        details = getattr(error, "details", {})
        attributes = {
            "execution.session": context.session_id,
            "execution.owner": context.agent_id,
            "execution.turn": context.turn_id,
            "execution.origin": context.origin,
            "execution.mode": mode,
            "execution.admission_code": error.code,
            "execution.retryable": error.retryable,
        }
        for key in ("active", "background", "limit"):
            if key in details:
                attributes[f"execution.{key}"] = details[key]
        now = unix_nano_now()
        self._exporter.enqueue(Span(
            span_id=new_span_id(), trace_id=self._trace_id,
            parent_span_id=self._session_span.span_id if self._session_span else None,
            name="command.admission", kind=SpanKind.TOOL,
            start_time_unix_ns=now, end_time_unix_ns=now,
            duration_ms=0, status=SpanStatus.ERROR,
            status_message=error.code, attributes=attributes,
        ))

    # ------------------------------------------------------------------
    # 事件分发
    # ------------------------------------------------------------------

    def on_event(self, event: Any) -> None:
        if isinstance(event, LLMRequestStart):
            # 请求发出即创建 LLM span，起点是真实请求时刻，TTFT 才准确。
            self._ensure_llm_span()
        elif isinstance(event, StreamText):
            self._on_stream_text()
        elif isinstance(event, ThinkingText):
            self._ensure_llm_span()
        elif isinstance(event, ToolUseEvent):
            self._on_tool_use(event)
        elif isinstance(event, ToolResultEvent):
            self._on_tool_result(event)
        elif isinstance(event, UsageEvent):
            self._on_usage(event)
        elif isinstance(event, RetryEvent):
            self._on_retry(event)
        elif isinstance(event, CompactNotification):
            self._on_compact(event)
        elif isinstance(event, HookEvent):
            self._on_hook(event)
        elif isinstance(event, ErrorEvent):
            self._on_error(event)
        elif isinstance(event, PermissionRequest):
            self._on_permission(event)
        elif isinstance(event, TurnComplete):
            self._on_turn_complete()
        elif isinstance(event, LoopComplete):
            self._on_loop_complete(event)

    # ------------------------------------------------------------------
    # LLM span
    # ------------------------------------------------------------------

    def _ensure_llm_span(self) -> Span:
        if self._current_llm_span is None:
            assert self._session_span is not None
            self._current_llm_span = Span(
                span_id=new_span_id(),
                trace_id=self._trace_id,
                parent_span_id=self._session_span.span_id,
                name="llm.call",
                kind=SpanKind.LLM,
                start_time_unix_ns=unix_nano_now(),
                attributes={
                    "gen_ai.is_streaming": True,
                    "gen_ai.model": self._model,
                },
            )
            self._llm_first_text_ns = None
        return self._current_llm_span

    def _on_stream_text(self) -> None:
        llm_span = self._ensure_llm_span()
        if self._llm_first_text_ns is None:
            self._llm_first_text_ns = unix_nano_now()
            # span 起点由 LLMRequestStart 锚定为请求发出时刻，故 TTFT 包含
            # 网络往返与模型排队，是真实的首 token 延迟。
            llm_span.attributes["gen_ai.time_to_first_token_ms"] = duration_ms(
                llm_span.start_time_unix_ns, self._llm_first_text_ns
            )

    def _on_usage(self, event: UsageEvent) -> None:
        llm_span = self._ensure_llm_span()
        delta_in = event.input_tokens - self._last_input_total
        delta_out = event.output_tokens - self._last_output_total
        self._last_input_total = event.input_tokens
        self._last_output_total = event.output_tokens
        self._total_input = event.input_tokens
        self._total_output = event.output_tokens
        # cache 字段为单轮值（与 input/output 的累计口径不同），直接记录并累加。
        self._total_cache_read += event.cache_read
        self._total_cache_creation += event.cache_creation
        llm_span.attributes["gen_ai.usage.input_tokens"] = delta_in
        llm_span.attributes["gen_ai.usage.output_tokens"] = delta_out
        llm_span.attributes[
            "gen_ai.usage.cache_read_tokens"
        ] = event.cache_read
        llm_span.attributes[
            "gen_ai.usage.cache_creation_tokens"
        ] = event.cache_creation

        call_cost = estimate_cost(
            self._model,
            delta_in,
            delta_out,
            event.cache_read,
            event.cache_creation,
        )
        llm_span.attributes["gen_ai.cost_usd"] = call_cost
        self._total_cost += call_cost

    def _on_retry(self, event: RetryEvent) -> None:
        llm_span = self._ensure_llm_span()
        llm_span.events.append(
            SpanEvent(
                name="retry",
                timestamp_unix_ns=unix_nano_now(),
                attributes={"reason": event.reason, "wait": event.wait},
            )
        )

    # ------------------------------------------------------------------
    # Tool span
    # ------------------------------------------------------------------

    def _on_tool_use(self, event: ToolUseEvent) -> None:
        llm_span = self._ensure_llm_span()
        self._tool_call_count += 1
        tool_span = Span(
            span_id=new_span_id(),
            trace_id=self._trace_id,
            parent_span_id=llm_span.span_id,
            name=f"tool.{event.tool_name}",
            kind=SpanKind.TOOL,
            start_time_unix_ns=unix_nano_now(),
            attributes={
                "tool.name": event.tool_name,
                "tool.call_id": event.tool_id,
                "tool.arguments": _sanitize_arguments(event.arguments),
            },
        )
        self._tool_spans[event.tool_id] = tool_span

    def _on_tool_result(self, event: ToolResultEvent) -> None:
        tool_span = self._tool_spans.pop(event.tool_id, None)
        end_ns = unix_nano_now()
        if tool_span is None:
            # 兜底：未观测到 use 事件时补建，保证结果不丢。
            assert self._session_span is not None
            tool_span = Span(
                span_id=new_span_id(),
                trace_id=self._trace_id,
                parent_span_id=self._session_span.span_id,
                name=f"tool.{event.tool_name}",
                kind=SpanKind.TOOL,
                start_time_unix_ns=end_ns,
                attributes={"tool.name": event.tool_name},
            )
        tool_span.end_time_unix_ns = end_ns
        # event.elapsed 单位为秒，转换为毫秒。
        tool_span.duration_ms = event.elapsed * 1000.0
        tool_span.attributes["tool.is_error"] = event.is_error
        tool_span.attributes["tool.outcome"] = event.outcome.value
        if event.error_code is not None:
            tool_span.attributes["tool.error_code"] = event.error_code.value
        tool_span.attributes["tool.output_length_chars"] = len(event.output)
        tool_span.attributes["tool.attempts"] = event.attempts
        if event.original_tool_use_id:
            tool_span.attributes["tool.original_call_id"] = event.original_tool_use_id
        tool_span.status = (
            SpanStatus.ERROR if event.is_error else SpanStatus.OK
        )
        self._exporter.enqueue(tool_span)

    # ------------------------------------------------------------------
    # Compact span
    # ------------------------------------------------------------------

    def _on_compact(self, event: CompactNotification) -> None:
        assert self._session_span is not None
        now_ns = unix_nano_now()
        keep_count = len(event.boundary.keep) if event.boundary else 0
        compact_span = Span(
            span_id=new_span_id(),
            trace_id=self._trace_id,
            parent_span_id=self._session_span.span_id,
            name="context.compact",
            kind=SpanKind.COMPACT,
            start_time_unix_ns=now_ns,
            end_time_unix_ns=now_ns,
            duration_ms=0.0,
            status=SpanStatus.OK,
            attributes={
                "compact.trigger": "auto",
                "compact.before_tokens": event.before_tokens,
                "compact.keep_tail_messages": keep_count,
                "compact.has_summary": event.boundary is not None,
            },
        )
        self._exporter.enqueue(compact_span)

    # ------------------------------------------------------------------
    # 其他可靠性事件
    # ------------------------------------------------------------------

    def _on_hook(self, event: HookEvent) -> None:
        target = self._current_llm_span or self._ensure_llm_span()
        target.events.append(
            SpanEvent(
                name="hook",
                timestamp_unix_ns=unix_nano_now(),
                attributes={
                    "hook_id": event.hook_id,
                    "event": event.event,
                    "success": event.success,
                },
            )
        )

    def _on_error(self, event: ErrorEvent) -> None:
        if self._current_llm_span is not None:
            self._current_llm_span.status = SpanStatus.ERROR
            self._current_llm_span.status_message = "agent execution failed"
        if self._session_span is not None:
            self._session_span.status = SpanStatus.ERROR
            self._session_span.status_message = "agent execution failed"
        self._close_incomplete()

    def _on_permission(self, event: PermissionRequest) -> None:
        llm_span = self._ensure_llm_span()
        llm_span.events.append(
            SpanEvent(
                name="permission_request",
                timestamp_unix_ns=unix_nano_now(),
                attributes={
                    "tool_name": event.tool_name,
                },
            )
        )

    # ------------------------------------------------------------------
    # 闭合
    # ------------------------------------------------------------------

    def _on_turn_complete(self) -> None:
        if self._current_llm_span is None:
            return
        end_ns = unix_nano_now()
        self._current_llm_span.end_time_unix_ns = end_ns
        self._current_llm_span.duration_ms = duration_ms(
            self._current_llm_span.start_time_unix_ns, end_ns
        )
        if self._current_llm_span.status == SpanStatus.UNSET:
            self._current_llm_span.status = SpanStatus.OK
        self._exporter.enqueue(self._current_llm_span)
        self._current_llm_span = None

    def _close_incomplete(self) -> None:
        now_ns = unix_nano_now()
        spans = list(self._tool_spans.values())
        self._tool_spans.clear()
        if self._current_llm_span is not None:
            spans.append(self._current_llm_span)
            self._current_llm_span = None
        if self._session_span is not None:
            spans.append(self._session_span)
            self._session_span = None
        for span in spans:
            if span.end_time_unix_ns is not None:
                continue
            span.end_time_unix_ns = now_ns
            span.duration_ms = duration_ms(span.start_time_unix_ns, now_ns)
            span.events.append(SpanEvent(
                name="interrupted",
                timestamp_unix_ns=now_ns,
                attributes={"reason": "trace closed before normal completion"},
            ))
            if span.kind is SpanKind.TOOL:
                span.attributes["tool.interrupted"] = True
            self._exporter.enqueue(span)

    def _close_interrupted_tools(self) -> None:
        if not self._tool_spans:
            return
        now_ns = unix_nano_now()
        pending = list(self._tool_spans.values())
        self._tool_spans.clear()
        for span in pending:
            span.end_time_unix_ns = now_ns
            span.duration_ms = duration_ms(span.start_time_unix_ns, now_ns)
            span.events.append(SpanEvent(
                name="interrupted",
                timestamp_unix_ns=now_ns,
                attributes={"reason": "tool call ended without a result"},
            ))
            span.attributes["tool.interrupted"] = True
            self._exporter.enqueue(span)

    def _on_loop_complete(self, event: LoopComplete) -> None:
        self._close_interrupted_tools()
        # 兜底：闭合可能残留的未闭合 LLM span（正常流程已由 TurnComplete 处理）。
        if self._current_llm_span is not None:
            self._on_turn_complete()

        if self._session_span is None:
            return
        end_ns = unix_nano_now()
        session_span = self._session_span
        session_span.end_time_unix_ns = end_ns
        session_span.duration_ms = duration_ms(
            session_span.start_time_unix_ns, end_ns
        )
        session_span.attributes["session.turns"] = event.total_turns
        session_span.attributes["session.total_input_tokens"] = self._total_input
        session_span.attributes["session.total_output_tokens"] = self._total_output
        session_span.attributes[
            "session.total_cache_read_tokens"
        ] = self._total_cache_read
        session_span.attributes[
            "session.total_cache_creation_tokens"
        ] = self._total_cache_creation
        session_span.attributes["session.total_tool_calls"] = self._tool_call_count
        session_span.attributes["session.total_cost_usd"] = round(
            self._total_cost, 6
        )
        if session_span.status == SpanStatus.UNSET:
            session_span.status = SpanStatus.OK
        self._exporter.enqueue(session_span)
        self._session_span = None
