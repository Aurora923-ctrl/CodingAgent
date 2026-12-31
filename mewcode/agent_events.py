"""Agent event definitions, result formatting, and headless callback translation."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from mewcode.tools.base import ToolErrorCode, ToolOutcome, ToolResult

if TYPE_CHECKING:
    from mewcode.context import CompactBoundary


def format_tool_result(result: ToolResult) -> str:
    if result.outcome is ToolOutcome.SUCCEEDED:
        return result.output
    summary = (
        f"[tool_status outcome={result.outcome.value} "
        f"error_code={result.error_code.value}]"
    )
    if result.outcome is ToolOutcome.UNKNOWN:
        summary += (
            " Operation may have happened; verify its state before repeating "
            "a side-effecting action."
        )
    return f"{summary}\n{result.output}"


def tool_result_content_blocks(
    result: ToolResult, visible_output: str
) -> list[dict[str, Any]] | None:
    if result.content_blocks is None:
        return None
    blocks = [dict(block) for block in result.content_blocks]
    if result.is_error:
        blocks.append({"type": "text", "text": visible_output})
    return blocks


@dataclass
class StreamText:
    text: str


@dataclass
class LLMRequestStart:
    """一次 LLM 请求真正发出前的打点，用于精确测量 TTFT。"""


@dataclass
class ThinkingText:
    text: str


@dataclass
class RetryEvent:
    reason: str
    wait: float = 0.0


@dataclass
class ToolUseEvent:
    tool_name: str
    tool_id: str
    arguments: dict[str, Any]


@dataclass
class ToolResultEvent:
    tool_id: str
    tool_name: str
    output: str
    outcome: ToolOutcome
    error_code: ToolErrorCode | None
    elapsed: float
    attempts: int = 1
    original_tool_use_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.output, str):
            raise TypeError("ToolResultEvent.output must be a string")
        try:
            self.outcome = ToolOutcome(self.outcome)
            if self.error_code is not None:
                self.error_code = ToolErrorCode(self.error_code)
        except (TypeError, ValueError) as exc:
            raise ValueError("ToolResultEvent contains invalid status metadata") from exc
        if (self.outcome is ToolOutcome.SUCCEEDED) != (self.error_code is None):
            raise ValueError("ToolResultEvent outcome/error_code are inconsistent")

    @property
    def is_error(self) -> bool:
        return self.outcome is not ToolOutcome.SUCCEEDED


@dataclass
class TurnComplete:
    turn: int


@dataclass
class LoopComplete:
    total_turns: int


class AgentRunIncompleteError(RuntimeError):
    def __init__(self, reason: str) -> None:
        if reason not in {
            "iteration_limit",
            "stream_incomplete",
            "max_tokens",
            "budget_exceeded",
        }:
            raise ValueError(f"Unsupported incomplete run reason: {reason}")
        self.reason = reason
        super().__init__(f"Agent run did not complete normally ({reason})")


@dataclass
class UsageEvent:
    input_tokens: int
    output_tokens: int
    cache_read: int = 0
    cache_creation: int = 0


@dataclass
class ErrorEvent:
    message: str


@dataclass
class CompactNotification:
    before_tokens: int
    message: str
    # 结构化 boundary（摘要 + 原文保留尾部），UI/session 层用它持久化 compact_boundary 记录。
    # 失败路径下为 None。
    boundary: "CompactBoundary | None" = None


@dataclass
class HookEvent:
    hook_id: str
    event: str
    output: str
    success: bool


class PermissionResponse(Enum):
    ALLOW = "allow"
    DENY = "deny"
    ALLOW_ALWAYS = "allow_always"


def headless_permission_response(kind: str) -> PermissionResponse:
    """Headless mode may retain ordinary behavior but cannot approve a risky replay."""
    return PermissionResponse.DENY if kind == "recovery" else PermissionResponse.ALLOW


@dataclass
class PermissionRequest:
    tool_name: str
    description: str
    future: asyncio.Future[PermissionResponse]
    kind: str = "permission"


AgentEvent = (
    StreamText
    | LLMRequestStart
    | ThinkingText
    | RetryEvent
    | ToolUseEvent
    | ToolResultEvent
    | TurnComplete
    | LoopComplete
    | UsageEvent
    | ErrorEvent
    | PermissionRequest
    | CompactNotification
    | HookEvent
)


def agent_event_to_callback_dict(event: AgentEvent) -> dict[str, Any] | None:
    """Translate a typed AgentEvent into the headless event_callback dictionary."""
    if isinstance(event, LLMRequestStart):
        return {"type": "llm_request_start"}
    if isinstance(event, StreamText):
        return {"type": "stream_text", "text": event.text}
    if isinstance(event, ThinkingText):
        return {"type": "thinking_text", "text": event.text}
    if isinstance(event, UsageEvent):
        return {
            "type": "usage",
            "usage": {
                "inputTokens": event.input_tokens,
                "outputTokens": event.output_tokens,
                "cacheRead": event.cache_read,
                "cacheCreation": event.cache_creation,
            },
        }
    if isinstance(event, ToolUseEvent):
        return {
            "type": "tool_use",
            "toolId": event.tool_id,
            "toolName": event.tool_name,
            "args": event.arguments,
        }
    if isinstance(event, ToolResultEvent):
        return {
            "type": "tool_result",
            "toolId": event.tool_id,
            "toolName": event.tool_name,
            "output": event.output,
            "isError": event.is_error,
            "outcome": event.outcome.value,
            "errorCode": event.error_code.value if event.error_code else None,
            "elapsed": event.elapsed,
            "attempts": event.attempts,
            "originalToolUseId": event.original_tool_use_id,
        }
    if isinstance(event, CompactNotification):
        return {
            "type": "compact",
            "beforeTokens": event.before_tokens,
            "hasBoundary": event.boundary is not None,
            "boundary": event.boundary,
        }
    if isinstance(event, TurnComplete):
        return {"type": "turn_complete", "turn": event.turn}
    if isinstance(event, LoopComplete):
        return {"type": "loop_complete", "turns": event.total_turns}
    if isinstance(event, ErrorEvent):
        return {"type": "error", "message": event.message}
    return None
