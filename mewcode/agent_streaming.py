"""LLM stream collection, tool call batching, and streaming execution."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from mewcode.agent_events import (
    AgentEvent,
    RetryEvent,
    StreamText,
    ThinkingText,
    ToolUseEvent,
)
from mewcode.tools import ToolRegistry
from mewcode.tools.base import (
    StreamEnd,
    StreamEvent,
    StreamRetry,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
    ToolErrorCode,
    ToolResult,
)

log = logging.getLogger(__name__)


@dataclass
class ThinkingBlock:
    thinking: str
    signature: str


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCallComplete] = field(default_factory=list)
    thinking_blocks: list[ThinkingBlock] = field(default_factory=list)
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_creation: int = 0
    stream_completed: bool = False


class StreamCollector:
    def __init__(self) -> None:
        self.response = LLMResponse()

    async def consume(
        self, stream: AsyncIterator[StreamEvent]
    ) -> AsyncIterator[AgentEvent]:
        async for event in stream:
            if isinstance(event, TextDelta):
                self.response.text += event.text
                yield StreamText(text=event.text)
            elif isinstance(event, ThinkingDelta):
                yield ThinkingText(text=event.text)
            elif isinstance(event, ThinkingComplete):
                self.response.thinking_blocks.append(
                    ThinkingBlock(thinking=event.thinking, signature=event.signature)
                )
            elif isinstance(event, ToolCallStart):
                pass
            elif isinstance(event, ToolCallDelta):
                pass
            elif isinstance(event, ToolCallComplete):
                self.response.tool_calls.append(event)
                yield ToolUseEvent(
                    tool_name=event.tool_name,
                    tool_id=event.tool_id,
                    arguments=event.arguments,
                )
            elif isinstance(event, StreamRetry):
                yield RetryEvent(reason=event.reason, wait=event.wait)
            elif isinstance(event, StreamEnd):
                self.response.stream_completed = True
                self.response.stop_reason = event.stop_reason
                self.response.input_tokens = event.input_tokens
                self.response.output_tokens = event.output_tokens
                self.response.cache_read = event.cache_read
                self.response.cache_creation = event.cache_creation


@dataclass
class ToolBatch:
    concurrent: bool
    calls: list[ToolCallComplete]


def partition_tool_calls(
    tool_calls: list[ToolCallComplete],
    registry: ToolRegistry,
) -> list[ToolBatch]:
    batches: list[ToolBatch] = []
    for tc in tool_calls:
        tool = registry.get(tc.tool_name)
        safe = (
            tool is not None
            and tool.is_concurrency_safe
            and registry.is_enabled(tc.tool_name)
        )

        if safe and batches and batches[-1].concurrent:
            batches[-1].calls.append(tc)
        else:
            batches.append(ToolBatch(concurrent=safe, calls=[tc]))
    return batches


@dataclass
class _ToolExecResult:
    tool_id: str
    tool_name: str
    result: ToolResult
    elapsed: float


class StreamingExecutor:
    """Starts concurrency-safe tool calls during LLM streaming and collects results in order."""

    def __init__(self, owned_tasks=None) -> None:
        self._tasks: list[
            tuple[int, ToolCallComplete, asyncio.Task[_ToolExecResult]]
        ] = []
        self._order = 0
        self._owned_tasks = owned_tasks

    def submit(
        self,
        tool_call: ToolCallComplete,
        coro: Any,
    ) -> None:
        task = asyncio.create_task(coro)
        if self._owned_tasks is not None:
            self._owned_tasks.add(task)
            task.add_done_callback(self._owned_tasks.discard)
        self._tasks.append((self._order, tool_call, task))
        self._order += 1

    async def collect_results(self) -> list[_ToolExecResult]:
        if not self._tasks:
            return []
        ordered = sorted(self._tasks, key=lambda x: x[0])
        pending = {task for _, _, task in ordered}
        results_by_task: dict[
            asyncio.Task[_ToolExecResult], _ToolExecResult | Exception
        ] = {}
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    try:
                        results_by_task[task] = task.result()
                    except Exception as exc:
                        results_by_task[task] = exc
        except BaseException:
            try:
                await self.cancel_pending()
            except Exception:
                log.error("Tool task cleanup failed while propagating an earlier error")
            raise
        out: list[_ToolExecResult] = []
        for _, tool_call, task in ordered:
            r = results_by_task[task]
            if isinstance(r, Exception):
                out.append(
                    _ToolExecResult(
                        tool_id=tool_call.tool_id,
                        tool_name=tool_call.tool_name,
                        result=ToolResult.unknown(
                            "Tool execution ended without a trustworthy result.",
                            ToolErrorCode.INTERNAL_ERROR,
                        ),
                        elapsed=0.0,
                    )
                )
            else:
                out.append(
                    _ToolExecResult(
                        tool_id=tool_call.tool_id,
                        tool_name=tool_call.tool_name,
                        result=r.result,
                        elapsed=r.elapsed,
                    )
                )
        return out

    async def cancel_pending(self) -> None:
        tasks = [task for _, _, task in self._tasks]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, (KeyboardInterrupt, SystemExit)):
                    raise result
                if isinstance(result, BaseException) and not isinstance(
                    result, asyncio.CancelledError
                ):
                    raise result
