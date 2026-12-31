from __future__ import annotations

# 这两个工具是「按模式发不发」的，注册表按名字筛，名字集中在这里定义，
# 免得注册表反向 import 具体实现造成循环依赖。
TOOL_SEARCH_TOOL_NAME = "ToolSearch"
MCP_CALL_TOOL_NAME = "mcp_call"

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".tox", ".mypy_cache"}

# 单条工具结果进入对话历史前的溢写阈值：超过这个字符数就把完整内容写盘，
# 历史里只留预览和文件路径。定在 50000 而不是更小的值，是为了让模型一次
# 能看到足够多的内容，不必为了看全结果再发一轮 ReadFile。
MAX_OUTPUT_CHARS = 50000

ToolCategory = Literal["read", "write", "command"]


def resolve_tool_path(work_dir: str | None, raw: str) -> Path:
    """工具相对路径的统一解析入口。

    绑定了 work_dir 的工具实例（队友 / worktree 子 Agent 的克隆）按 work_dir
    解析相对路径，与 PathSandbox(project_root=work_dir) 的检查落点对齐——
    检查的对象和执行的对象必须是同一个文件。未绑定（None）时保持原行为，
    相对路径跟随进程 CWD。
    """
    path = Path(raw)
    if path.is_absolute() or not work_dir:
        return path
    return Path(work_dir) / path


class ToolOutcome(StrEnum):
    NOT_STARTED = "not_started"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class ToolErrorCode(StrEnum):
    TOOL_NOT_FOUND = "tool_not_found"
    TOOL_DISABLED = "tool_disabled"
    INVALID_ARGUMENTS = "invalid_arguments"
    PERMISSION_DENIED = "permission_denied"
    HOOK_REJECTED = "hook_rejected"
    PRECONDITION_FAILED = "precondition_failed"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    RESOURCE_SETUP_FAILED = "resource_setup_failed"
    RESOURCE_LIMIT_EXCEEDED = "resource_limit_exceeded"
    TIMEOUT = "timeout"
    EXECUTION_FAILED = "execution_failed"
    REMOTE_ERROR = "remote_error"
    INTERNAL_ERROR = "internal_error"
    RECOVERY_REQUIRED = "recovery_required"


@dataclass(frozen=True)
class ToolResult:
    output: str
    outcome: ToolOutcome = ToolOutcome.SUCCEEDED
    error_code: ToolErrorCode | None = None
    # 需要把工具结果发成结构化 content block（而不是纯文本）时用它。
    # 目前只有官方 Anthropic 端点下的 ToolSearch 会用到：它回的是
    # tool_reference 块，由服务端把 schema 展开进上下文。填了这个字段时
    # output 仍然保留一份人可读的等价文本，供 TUI 和日志展示。
    content_blocks: list[dict[str, Any]] | None = None
    attempts: int = 1
    original_tool_use_id: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.output, str):
            raise TypeError("ToolResult.output must be a string")
        try:
            outcome = ToolOutcome(self.outcome)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid tool outcome: {self.outcome!r}") from exc
        object.__setattr__(self, "outcome", outcome)
        if self.error_code is not None:
            try:
                error_code = ToolErrorCode(self.error_code)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid tool error code: {self.error_code!r}") from exc
            object.__setattr__(self, "error_code", error_code)
        if outcome is ToolOutcome.SUCCEEDED and self.error_code is not None:
            raise ValueError("Successful tool results cannot have an error_code")
        if outcome is not ToolOutcome.SUCCEEDED and self.error_code is None:
            raise ValueError("Non-successful tool results require an error_code")
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int) or self.attempts < 1:
            raise ValueError("ToolResult.attempts must be a positive integer")

    @property
    def is_error(self) -> bool:
        return self.outcome is not ToolOutcome.SUCCEEDED

    @classmethod
    def failure(
        cls,
        output: str,
        error_code: ToolErrorCode = ToolErrorCode.EXECUTION_FAILED,
        outcome: ToolOutcome = ToolOutcome.FAILED,
        content_blocks: list[dict[str, Any]] | None = None,
    ) -> ToolResult:
        return cls(
            output=output,
            outcome=outcome,
            error_code=error_code,
            content_blocks=content_blocks,
        )

    @classmethod
    def not_started(
        cls,
        output: str,
        error_code: ToolErrorCode,
        content_blocks: list[dict[str, Any]] | None = None,
    ) -> ToolResult:
        return cls(
            output=output,
            outcome=ToolOutcome.NOT_STARTED,
            error_code=error_code,
            content_blocks=content_blocks,
        )

    @classmethod
    def unknown(
        cls,
        output: str,
        error_code: ToolErrorCode = ToolErrorCode.INTERNAL_ERROR,
        content_blocks: list[dict[str, Any]] | None = None,
    ) -> ToolResult:
        return cls(
            output=output,
            outcome=ToolOutcome.UNKNOWN,
            error_code=error_code,
            content_blocks=content_blocks,
        )


class Tool(ABC):
    name: str
    description: str
    params_model: type[BaseModel]
    category: ToolCategory = "read"
    is_concurrency_safe: bool = False
    can_start_during_model_stream: bool = False

    # 要不要延迟加载。延迟的工具不出现在初始 tool list 里，模型得先用 ToolSearch
    # 把 schema 捞出来才能调。只有 MCP 工具覆盖成 True：MCP 是按项目配的，一个服务器
    # 动辄几十个工具，schema 又长，全塞进初始 tool list 会把上下文占掉一大块，而且
    # 大部分工具这次会话根本用不上。内建工具是固定的那几十个，数量可控，藏起来只会
    # 让模型多绕一次 ToolSearch，所以一律不延迟，直接给全量 schema。
    should_defer: bool = False

    # 本地延迟工具检索使用的别名/常见叫法，不进入 provider schema。
    search_terms: tuple[str, ...] = ()

    # 仅写 `.mewcode` 内部 sidecar、不碰用户代码、不执行 shell/网络的工具可置 True，
    # 由权限层在非 Plan 模式下自动放行（Plan 模式走其专门白名单）。
    # 安全约束：该标记工具严禁写 .mewcode 之外路径、严禁执行 shell/网络外发。
    internal_sidecar: bool = False

    # 工作目录绑定：队友 / worktree 子 Agent 克隆工具实例时绑到各自 worktree，
    # 文件类工具的相对路径经 resolve_tool_path 按它解析。None = 跟随进程 CWD
    # （lead 与窗格 worker 的原有行为）。Bash 另用 cwd_provider 覆盖命令 cwd。
    work_dir: str | None = None

    @property
    def is_read_only(self) -> bool:
        return self.category == "read"


    def get_schema(self) -> dict[str, Any]:
        schema = self.params_model.model_json_schema()
        schema.pop("title", None)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
        }

    @abstractmethod
    async def execute(self, params: BaseModel) -> ToolResult: ...


# --- 流式事件 ---


@dataclass
class TextDelta:
    text: str


@dataclass
class ToolCallStart:
    tool_name: str
    tool_id: str


@dataclass
class ToolCallDelta:
    text: str


@dataclass
class ToolCallComplete:
    tool_id: str
    tool_name: str
    arguments: dict[str, Any]


@dataclass
class ThinkingDelta:
    text: str


@dataclass
class ThinkingComplete:
    thinking: str
    signature: str


@dataclass
class StreamRetry:
    reason: str
    wait: float = 0.0


@dataclass
class StreamEnd:
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    # API 返回的 prompt cache 用量。Anthropic 把缓存前缀 token 分为
    # "read"（cache 命中，按 10% 计费）和 "creation"（cache 写入）。
    # input_tokens 已排除这两部分，因此实际 prompt 大小 =
    # input + cache_read + cache_creation。OpenAI 系列只暴露
    # cache_read（通过 *_tokens_details.cached_tokens），没有 creation
    # 计数，所以 cache_creation 在那边始终为 0。
    cache_read: int = 0
    cache_creation: int = 0


StreamEvent = (
    TextDelta
    | ThinkingDelta
    | ThinkingComplete
    | ToolCallStart
    | ToolCallDelta
    | ToolCallComplete
    | StreamRetry
    | StreamEnd
)
