from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from pydantic import ValidationError

from mewcode.client import LLMClient
from mewcode.context import (
    CompactBoundary,
    CompactCircuitBreaker,
    CompactEvent,
    RecoveryState,
    apply_tool_result_budget,
    auto_compact,
    ensure_session_dir,
    is_context_length_error,
    is_spill_readback,
    micro_compact,
)
from mewcode.conversation import ConversationManager, ToolResultBlock, ToolUseBlock
from mewcode.conversation_pairing import REJECTED_TOOL_RESULT
from mewcode.conversation import ThinkingBlock as ConvThinkingBlock
from mewcode.memory.auto_memory import MemoryManager
from mewcode.permissions import (
    Decision,
    PermissionChecker,
    PermissionMode,
)
from mewcode.trajectory_guard import TrajectoryGuard
from mewcode.hooks import HookContext, HookEngine, ToolRejectedError
from mewcode.hooks.engine import HookNotification
from mewcode.prompts import build_environment_context, build_plan_mode_reminder, build_system_prompt
from mewcode.tools import ToolRegistry
from mewcode.tools.base import (
    MAX_OUTPUT_CHARS,
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
    ToolResult,
    ToolOutcome,
    ToolErrorCode,
)

log = logging.getLogger(__name__)

MEMORY_EXTRACTION_INTERVAL = 3
MEMORY_RECALL_PRE_REQUEST_TIMEOUT = 0.4
MAX_TOKENS_CEILING = 64000
MAX_OUTPUT_TOKENS_RECOVERIES = 3
MAX_REACTIVE_COMPACT_ATTEMPTS = 2


from mewcode.agent_events import (
    AgentEvent,
    AgentRunIncompleteError,
    CompactNotification,
    ErrorEvent,
    HookEvent,
    LLMRequestStart,
    LoopComplete,
    PermissionRequest,
    PermissionResponse,
    RetryEvent,
    StreamText,
    ThinkingText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
    agent_event_to_callback_dict,
    format_tool_result,
    headless_permission_response,
    tool_result_content_blocks,
)
from mewcode.agent_streaming import (
    LLMResponse,
    StreamCollector,
    StreamingExecutor,
    ThinkingBlock,
    ToolBatch,
    _ToolExecResult,
    partition_tool_calls,
)


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    """将 Pydantic ValidationError 压缩为高信噪比的字段级自愈提示（不回显原始敏感值）。"""
    errors = exc.errors()
    lines = [f"Invalid arguments for tool '{tool_name}':"]
    for err in errors[:10]:
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "invalid value")
        err_type = err.get("type", "")
        suffix = f" ({err_type})" if err_type else ""
        lines.append(f"- {loc}: {msg}{suffix}")
    remaining = len(errors) - 10
    if remaining > 0:
        lines.append(f"- ... and {remaining} more validation error(s)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent 主循环
# ---------------------------------------------------------------------------

class Agent:
    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        protocol: str,
        work_dir: str = ".",
        max_iterations: int = 0,
        permission_checker: PermissionChecker | None = None,
        context_window: int = 200_000,
        instructions_content: str = "",
        memory_manager: MemoryManager | None = None,
        hook_engine: HookEngine | None = None,
        fast_client: LLMClient | None = None,
        trajectory_guard: TrajectoryGuard | None = None,
    ) -> None:
        self.client = client
        self.fast_client = fast_client
        self.trajectory_guard: TrajectoryGuard = trajectory_guard or TrajectoryGuard()
        self.registry = registry
        self.protocol = protocol
        self.work_dir = work_dir
        self.max_iterations = max_iterations
        self.permission_checker = permission_checker
        self.permission_mode: PermissionMode = (
            permission_checker.mode if permission_checker else PermissionMode.DEFAULT
        )
        self.context_window = context_window
        self.compact_breaker = CompactCircuitBreaker()
        # 保存重建工作上下文所需的快照，在 Layer 2 压缩对话后使用：
        # 最近的文件读取和 skill 调用。每次 ReadFile / skill 调用时记录，
        # auto_compact 触发阈值时消费。
        self.recovery_state: RecoveryState = RecoveryState()
        # 结构化决策日志 sidecar，由装配层（App/Remote）注入；默认 None 时压缩行为不变
        self.decision_store = None
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.instructions_content = instructions_content
        self.memory_manager = memory_manager
        self.hook_engine = hook_engine
        self._loop_count = 0
        # 记忆提取合并策略：_extracting 期间触发新请求会标记 _pending_extraction，
        # _extracting: 标记是否有提取正在进行
        # _pending_extraction: 提取期间又触发了新请求，标记需要尾随提取
        self._extracting = False
        self._pending_extraction = False
        self._consolidator: MemoryConsolidator | None = None
        if memory_manager is not None:
            from mewcode.memory.consolidation import MemoryConsolidator
            self._consolidator = MemoryConsolidator(work_dir)
        from mewcode.memory.session_memory import SessionMemoryManager
        from mewcode.memory.instructions import DynamicInstructionTracker
        self.session_memory: SessionMemoryManager = SessionMemoryManager(work_dir)
        self.dynamic_instructions: DynamicInstructionTracker = DynamicInstructionTracker(work_dir)
        self.session_id: str = ""
        self._ephemeral_recovery_session_id = uuid.uuid4().hex
        self.active_skills: dict[str, str] = {}
        self._skill_catalog: str = ""
        self._agent_catalog: str = ""
        self._agent_catalog_list: list[tuple[str, str]] = []
        self.agent_id: str = uuid.uuid4().hex[:12]
        self.parent_id: str | None = None
        self.trace_id: str | None = None
        self.team_name: str = ""
        self._team_manager: Any = None
        # coordinator 模式的开关，由配置显式打开
        self.enable_coordinator_mode: bool = False
        self.notification_fn: Callable[[], list[str]] | None = None
        self.file_history: Any = None
        self.job_manager = None
        self.execution_task_id = ""
        self._execution_tool_tasks = {}

        # 非阻塞 memory recall：prefetch task 与主 LLM 调用并行，工具执行后注入
        self.memory_recall_task: Any | None = None
        self._memory_recall_consumed: bool = False
        # 追踪已注入的 deferred tools 提醒签名，避免每轮重复往历史里塞相同提醒
        self._deferred_tools_reminder_sig: tuple[str, ...] | None = None

    @property
    def aux_client(self) -> LLMClient:
        """供压缩摘要、记忆提取/合并等旁路任务使用的客户端，未配置时回退主客户端。"""
        return self.fast_client or self.client

    @property
    def session_dir(self) -> Path:
        # 溢写目录跟随当前会话 id（resume 换会话后自动指向新目录）
        return ensure_session_dir(self.work_dir, self.session_id)

    @property
    def _transcript_path(self) -> str:
        if self.session_id:
            return str(Path(self.work_dir) / ".mewcode" / "sessions" / f"{self.session_id}.jsonl")
        return ""

    @property
    def plan_mode(self) -> bool:
        return self.permission_mode == PermissionMode.PLAN


    @property
    def coordinator_mode(self) -> bool:
        """coordinator 模式是否生效，只看配置开关。

        不看团队是否存在：模式在会话中途切换会留下麻烦，已经发出去的调度指引
        留在对话历史里撤不回来，模型会照着过期的约束继续做事。
        配置说了算，从第一轮到最后一轮都是同一套规则。
        """
        return self.enable_coordinator_mode

    _plan_path_cache: Path | None = None

    def _get_plan_path(self) -> Path:
        if self._plan_path_cache is not None:
            return self._plan_path_cache
        import random
        import datetime
        _ADJECTIVES = ["bold", "bright", "calm", "cool", "deep", "fair", "fast", "fine",
                       "glad", "keen", "kind", "lean", "mild", "neat", "pure", "safe",
                       "slim", "soft", "tall", "warm", "wise", "grand", "swift", "vivid"]
        _NOUNS = ["sketch", "draft", "spark", "bloom", "trail", "ridge", "creek", "grove",
                  "cliff", "cloud", "field", "forge", "frost", "haven", "pearl", "stone",
                  "storm", "river", "tower", "delta", "flame", "orbit", "pulse", "shore"]
        plans_dir = Path(self.work_dir) / ".mewcode" / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%m%d-%H%M")
        slug = f"{random.choice(_ADJECTIVES)}-{random.choice(_NOUNS)}-{ts}"
        self._plan_path_cache = plans_dir / f"{slug}.md"
        return self._plan_path_cache

    def set_permission_mode(self, mode: PermissionMode) -> None:
        self.permission_mode = mode
        if self.permission_checker:
            self.permission_checker.mode = mode

    def activate_skill(self, name: str, prompt_body: str) -> None:
        self.active_skills[name] = prompt_body

    def clear_active_skills(self) -> None:
        self.active_skills.clear()

    def set_skill_catalog(self, catalog: str) -> None:
        self._skill_catalog = catalog


    def set_agent_catalog(self, catalog: str, catalog_list: list[tuple[str, str]] | None = None) -> None:
        self._agent_catalog = catalog
        if catalog_list is not None:
            self._agent_catalog_list = catalog_list

    def _build_hook_context(self, event: str, **kwargs: str | dict) -> HookContext:
        return HookContext(
            event_name=event,
            tool_name=str(kwargs.get("tool_name", "")),
            tool_args=kwargs.get("tool_args", {}),
            file_path=str(kwargs.get("file_path", "")),
            message=str(kwargs.get("message", "")),
            error=str(kwargs.get("error", "")),
        )

    def _infer_file_path(self, args: dict) -> str:
        return str(args.get("file_path", args.get("path", "")))

    def _can_start_tool_during_model_stream(self, tc: ToolCallComplete) -> bool:
        tool = self.registry.get(tc.tool_name)
        if (
            tool is None
            or not tool.can_start_during_model_stream
            or not self.registry.is_enabled(tc.tool_name)
        ):
            return False
        if self.permission_checker:
            decision = self.permission_checker.check(tool, tc.arguments)
            if decision.effect != "allow":
                return False
        if self.hook_engine:
            hook_args = {
                "tool_name": tc.tool_name,
                "tool_args": tc.arguments,
                "file_path": self._infer_file_path(tc.arguments),
            }
            for event in ("pre_tool_use", "post_tool_use"):
                hook_ctx = self._build_hook_context(event, **hook_args)
                if self.hook_engine.find_matching_hooks(event, hook_ctx):
                    return False
        return True

    def _drain_hook_events(self) -> list[HookEvent]:
        if not self.hook_engine:
            return []
        return [
            HookEvent(
                hook_id=n.hook_id,
                event=n.event,
                output=n.output,
                success=n.success,
            )
            for n in self.hook_engine.drain_notifications()
        ]

    @property
    def execution_manager(self):
        if self.job_manager is not None:
            return self.job_manager
        bash = self.registry.get("Bash")
        return getattr(bash, "job_manager", None)

    def _execution_context(self):
        from mewcode.jobs.context import ExecutionContext
        manager = self.execution_manager
        if manager:
            manager.register_owner(self.agent_id, self.parent_id)
        return ExecutionContext(manager.session_id if manager else self.session_id,
                                self.agent_id, self.parent_id, uuid.uuid4().hex,
                                self.work_dir, task_id=self.execution_task_id)

    async def close_executions(self):
        manager = self.execution_manager
        if manager:
            result = await manager.close_owner(self.agent_id)
            if any(value != "succeeded" for value in result.values()):
                raise RuntimeError(f"Agent execution cleanup failed: {result}")
        if self.hook_engine:
            await self.hook_engine.close_owner(self.agent_id)

    async def run(self, conversation: ConversationManager) -> AsyncIterator[AgentEvent]:
        from mewcode.jobs.context import bind_context
        ctx = self._execution_context()
        iterator = self._run(conversation)
        completed = False
        try:
            while True:
                try:
                    # Reset before yielding to UI: no ContextVar token crosses a
                    # generator suspension in a different consumer task.
                    with bind_context(ctx):
                        event = await anext(iterator)
                except StopAsyncIteration:
                    completed = True
                    break
                if isinstance(event, LoopComplete):
                    completed = True
                yield event
        finally:
            with bind_context(ctx):
                import sys

                active_error = sys.exc_info()[0] is not None
                cleanup_errors: list[BaseException] = []
                try:
                    await iterator.aclose()
                except BaseException as exc:
                    cleanup_errors.append(exc)
                tasks = self._execution_tool_tasks.pop(ctx.turn_id, set())
                for task in tasks:
                    task.cancel()
                if tasks:
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                    cleanup_errors.extend(
                        result for result in results
                        if isinstance(result, BaseException)
                        and not isinstance(result, asyncio.CancelledError)
                    )
                if self.execution_manager and not completed:
                    try:
                        await self.execution_manager.cancel_turn(self.agent_id, ctx.turn_id)
                    except BaseException as exc:
                        cleanup_errors.append(exc)
                if cleanup_errors:
                    for cleanup_error in cleanup_errors:
                        if isinstance(cleanup_error, (KeyboardInterrupt, SystemExit)):
                            raise cleanup_error
                    if active_error:
                        log.error("Agent cleanup failed while propagating an earlier error")
                    else:
                        raise cleanup_errors[0]

    async def _run(self, conversation: ConversationManager) -> AsyncIterator[AgentEvent]:
        self._current_conversation = conversation
        env_context = build_environment_context(
            self.work_dir, self.active_skills, self._skill_catalog, self._agent_catalog
        )
        conversation.inject_environment(env_context)

        memory_content = self.memory_manager.load() if self.memory_manager else ""
        conversation.inject_long_term_memory(self.instructions_content, memory_content)

        if self.hook_engine:
            ctx = self._build_hook_context("session_start")
            await self.hook_engine.run_hooks("session_start", ctx)
            for he in self._drain_hook_events():
                yield he

        async for event in self._run_loop(
            conversation, interactive=True, env_context=env_context
        ):
            yield event

    async def _run_loop(
        self,
        conversation: ConversationManager,
        *,
        interactive: bool,
        env_context: str,
    ) -> AsyncIterator[AgentEvent]:
        """Single unified ReAct loop shared by interactive TUI and headless execution."""
        iteration = 0
        max_tokens_escalated = False
        output_recoveries = 0
        reactive_compact_attempts = 0

        while True:
            iteration += 1

            if self.max_iterations > 0 and iteration > self.max_iterations:
                if interactive:
                    yield ErrorEvent(
                        message=f"Agent reached maximum iterations ({self.max_iterations})"
                    )
                    break
                raise AgentRunIncompleteError("iteration_limit")

            if self.hook_engine:
                ctx = self._build_hook_context("turn_start")
                await self.hook_engine.run_hooks("turn_start", ctx)
                if interactive:
                    for he in self._drain_hook_events():
                        yield he

            self._consume_mailbox(conversation)
            if self.notification_fn:
                for note in self.notification_fn():
                    conversation.add_system_reminder(note)

            if interactive and self.hook_engine:
                ctx = self._build_hook_context("pre_send")
                await self.hook_engine.run_hooks("pre_send", ctx)
                for he in self._drain_hook_events():
                    yield he

            hook_prompts = (
                self.hook_engine.get_prompt_messages() if self.hook_engine else None
            )
            system = build_system_prompt(hook_prompts=hook_prompts)
            tools = self.registry.get_all_schemas(self.protocol)

            if interactive:
                if iteration == 1:
                    await self._consume_memory_recall(
                        conversation, wait_timeout=MEMORY_RECALL_PRE_REQUEST_TIMEOUT
                    )
                if self.hook_engine:
                    for note in self.hook_engine.drain_notifications():
                        conversation.add_system_reminder(
                            f"Hook [{note.hook_id}] {note.event}: {note.output}"
                        )

            # Layer 2: 接近 context window 上限时自动 compact（优先用 fast_client）
            compact_result = await auto_compact(
                conversation,
                self.aux_client,
                self.context_window,
                self.session_dir,
                protocol=self.protocol,
                breaker=self.compact_breaker,
                recovery=self.recovery_state,
                decision_store=self.decision_store,
                tool_schemas=tools,
                transcript_path=self._transcript_path,
                session_memory=self._load_session_memory(),
            )
            if isinstance(compact_result, CompactEvent):
                yield CompactNotification(
                    before_tokens=compact_result.before_tokens,
                    message=f"上下文已压缩（压缩前 {compact_result.before_tokens:,} tokens）",
                    boundary=compact_result.boundary,
                )
                conversation.inject_environment(env_context)
                if interactive:
                    mem = self.memory_manager.load() if self.memory_manager else ""
                    conversation.inject_long_term_memory(
                        self.instructions_content, mem
                    )
                self._deferred_tools_reminder_sig = None
                self._reset_read_dedup_cache()
            elif isinstance(compact_result, str) and interactive:
                yield ErrorEvent(message=compact_result)

            if not interactive and iteration == 1:
                await self._consume_memory_recall(
                    conversation, wait_timeout=MEMORY_RECALL_PRE_REQUEST_TIMEOUT
                )

            # 统一在 auto_compact 之后挂载本轮提醒：Plan / Coordinator 走请求级临时挂载，
            # 不写入持久化 conversation.history，避免长会话尾部堆积重复提醒。
            self._inject_turn_reminders(conversation, iteration)

            collector = StreamCollector()
            from mewcode.jobs.context import current_context
            scope = current_context()
            owned_tasks = (
                self._execution_tool_tasks.setdefault(scope.turn_id, set())
                if scope
                else None
            )
            executor = StreamingExecutor(owned_tasks)
            deferred_tool_calls: list[ToolCallComplete] = []
            if not interactive:
                yield LLMRequestStart()
            llm_stream = self.client.stream(conversation, system=system, tools=tools)
            try:
                async for event in collector.consume(llm_stream):
                    if isinstance(event, ToolUseEvent):
                        tc = collector.response.tool_calls[-1]
                        if self._can_start_tool_during_model_stream(tc):
                            coro = (
                                self._execute_single_tool_direct(tc)
                                if interactive
                                else self._execute_single_tool_noninteractive_direct(tc)
                            )
                            executor.submit(tc, coro)
                        else:
                            deferred_tool_calls.append(tc)
                        if interactive:
                            yield event
                    else:
                        yield event
            except Exception as exc:
                await executor.cancel_pending()
                if (
                    is_context_length_error(exc)
                    and reactive_compact_attempts < MAX_REACTIVE_COMPACT_ATTEMPTS
                ):
                    reactive_compact_attempts += 1
                    mc = micro_compact(conversation, keep_recent=2)
                    if mc.cleared_count > 0:
                        if interactive:
                            yield RetryEvent(reason="reactive micro-compact recovery")
                        continue
                    emergency = await auto_compact(
                        conversation,
                        self.aux_client,
                        self.context_window,
                        self.session_dir,
                        protocol=self.protocol,
                        manual=True,
                        breaker=self.compact_breaker,
                        recovery=self.recovery_state,
                        decision_store=self.decision_store,
                        tool_schemas=tools,
                        transcript_path=self._transcript_path,
                    )
                    if isinstance(emergency, CompactEvent):
                        yield CompactNotification(
                            before_tokens=emergency.before_tokens,
                            message=f"触发被动紧急压缩（压缩前 {emergency.before_tokens:,} tokens）",
                            boundary=emergency.boundary,
                        )
                        conversation.inject_environment(env_context)
                        if interactive:
                            mem = self.memory_manager.load() if self.memory_manager else ""
                            conversation.inject_long_term_memory(
                                self.instructions_content, mem
                            )
                        self._deferred_tools_reminder_sig = None
                        self._reset_read_dedup_cache()
                        if interactive:
                            yield RetryEvent(reason="reactive compact recovery")
                        continue
                raise
            except BaseException:
                await executor.cancel_pending()
                raise
            finally:
                conversation.clear_ephemeral_reminders()

            reactive_compact_attempts = 0
            response = collector.response

            if not response.stream_completed:
                await executor.cancel_pending()
                yield ErrorEvent(message="模型响应未正常结束，已取消提前启动的只读工具")
                if interactive:
                    break
                raise AgentRunIncompleteError("stream_incomplete")
            if response.stop_reason == "max_tokens":
                await executor.cancel_pending()
                if not interactive:
                    yield ErrorEvent(message="模型响应未正常结束，已取消提前启动的只读工具")
                    raise AgentRunIncompleteError("max_tokens")
                streaming_results = []
            else:
                streaming_results = await executor.collect_results()

            if interactive and self.hook_engine:
                ctx = self._build_hook_context("post_receive", message=response.text)
                await self.hook_engine.run_hooks("post_receive", ctx)
                for he in self._drain_hook_events():
                    yield he

            self.total_input_tokens += response.input_tokens
            self.total_output_tokens += response.output_tokens
            yield UsageEvent(
                input_tokens=self.total_input_tokens,
                output_tokens=self.total_output_tokens,
                cache_read=response.cache_read,
                cache_creation=response.cache_creation,
            )

            budget_action = self.trajectory_guard.record_usage(
                model=getattr(self.client, "model", ""),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cache_read=response.cache_read,
                cache_creation=response.cache_creation,
            )
            if budget_action is not None:
                if budget_action.kind == "halt":
                    if interactive:
                        yield ErrorEvent(message=budget_action.message)
                        break
                    raise AgentRunIncompleteError("budget_exceeded")
                elif budget_action.kind == "warn":
                    conversation.add_system_reminder(budget_action.message)

            conv_thinking = [
                ConvThinkingBlock(thinking=tb.thinking, signature=tb.signature)
                for tb in response.thinking_blocks
            ]

            if interactive and response.stop_reason == "max_tokens":
                if not max_tokens_escalated:
                    self.client.set_max_output_tokens(MAX_TOKENS_CEILING)
                    max_tokens_escalated = True
                    if response.text:
                        conversation.add_assistant_message(
                            response.text, thinking_blocks=conv_thinking
                        )
                        conversation.add_user_message(
                            "Output token limit hit. Resume directly from where you stopped. "
                            "Do not apologize or repeat previous content. Pick up mid-thought if needed."
                        )
                    yield RetryEvent(reason="max_tokens escalation")
                    continue
                elif output_recoveries < MAX_OUTPUT_TOKENS_RECOVERIES:
                    output_recoveries += 1
                    conversation.add_assistant_message(
                        response.text, thinking_blocks=conv_thinking
                    )
                    conversation.add_user_message(
                        "Output token limit hit. Resume directly from where you stopped. "
                        "Break remaining work into smaller pieces."
                    )
                    yield RetryEvent(
                        reason=f"max_tokens recovery {output_recoveries}/{MAX_OUTPUT_TOKENS_RECOVERIES}"
                    )
                    continue
            else:
                output_recoveries = 0

            if not interactive:
                log.info(
                    "[run_to_completion] agent=%s iter=%d tool_calls=%d text_len=%d stop=%s",
                    self.agent_id, iteration, len(response.tool_calls),
                    len(response.text), response.stop_reason,
                )

            if not response.tool_calls:
                conversation.add_assistant_message(
                    response.text,
                    thinking_blocks=conv_thinking if interactive else None,
                )
                if interactive:
                    self._loop_count += 1
                    if (
                        self._loop_count % MEMORY_EXTRACTION_INTERVAL == 0
                        and self.memory_manager
                    ):
                        asyncio.ensure_future(self._extract_memories(conversation))
                    if self._consolidator is not None:
                        asyncio.ensure_future(
                            self._consolidator.maybe_run(self.aux_client, conversation, self.protocol)
                        )
                    if self.session_memory is not None and self.session_id:
                        self.session_memory.set_session_id(self.session_id)
                        if self.session_memory.should_update(conversation):
                            asyncio.ensure_future(
                                self.session_memory.maybe_update(
                                    self.aux_client, conversation, self.protocol
                                )
                            )
                    if self.hook_engine:
                        ctx = self._build_hook_context("turn_end")
                        await self.hook_engine.run_hooks("turn_end", ctx)
                        ctx = self._build_hook_context("session_end")
                        await self.hook_engine.run_hooks("session_end", ctx)
                        for he in self._drain_hook_events():
                            yield he
                if self.file_history is not None:
                    summary = response.text[:60] + "..." if len(response.text) > 60 else response.text
                    self.file_history.make_snapshot(len(conversation.history), summary)
                if not interactive:
                    yield TurnComplete(turn=iteration)
                yield LoopComplete(total_turns=iteration)
                break

            tool_uses = [
                ToolUseBlock(
                    tool_use_id=tc.tool_id,
                    tool_name=tc.tool_name,
                    arguments=tc.arguments,
                )
                for tc in response.tool_calls
            ]
            conversation.add_assistant_message(
                response.text,
                tool_uses,
                thinking_blocks=conv_thinking if interactive else None,
            )
            conversation.record_usage_anchor(
                response.input_tokens,
                response.output_tokens,
                response.cache_read,
                response.cache_creation,
            )

            exempt_ids = {
                tc.tool_id
                for tc in response.tool_calls
                if is_spill_readback(tc.tool_name, tc.arguments, self.session_dir)
            }

            if not interactive:
                for tc in response.tool_calls:
                    yield ToolUseEvent(
                        tool_name=tc.tool_name,
                        tool_id=tc.tool_id,
                        arguments=tc.arguments,
                    )

            tool_results: list[ToolResultBlock] = []
            results_by_id: dict[str, _ToolExecResult] = {
                br.tool_id: br for br in streaming_results
            }

            for batch in partition_tool_calls(deferred_tool_calls, self.registry):
                if interactive:
                    batch_needs_confirmation = any(
                        (tool := self.registry.get(tc.tool_name)) is not None
                        and self.permission_checker is not None
                        and self.permission_checker.check(tool, tc.arguments).effect == "ask"
                        for tc in batch.calls
                    )
                    if batch.concurrent and not batch_needs_confirmation:
                        batch_results = await asyncio.gather(
                            *(self._execute_single_tool_direct(tc) for tc in batch.calls)
                        )
                        results_by_id.update((r.tool_id, r) for r in batch_results)
                        continue
                    for tc in batch.calls:
                        result: ToolResult | None = None
                        elapsed = 0.0
                        async for item in self._execute_tool(tc):
                            if isinstance(item, PermissionRequest):
                                yield item
                            else:
                                result, elapsed = item
                        if result is None:
                            result = ToolResult.unknown(
                                "Tool execution ended without a trustworthy result.",
                                ToolErrorCode.INTERNAL_ERROR,
                            )
                        results_by_id[tc.tool_id] = _ToolExecResult(
                            tool_id=tc.tool_id,
                            tool_name=tc.tool_name,
                            result=result,
                            elapsed=elapsed,
                        )
                else:
                    if batch.concurrent:
                        batch_results = await asyncio.gather(
                            *(
                                self._execute_single_tool_noninteractive_direct(tc)
                                for tc in batch.calls
                            )
                        )
                        results_by_id.update((r.tool_id, r) for r in batch_results)
                    else:
                        for tc in batch.calls:
                            exec_res = await self._execute_single_tool_noninteractive_direct(tc)
                            results_by_id[exec_res.tool_id] = exec_res

            # 按模型给出的调用顺序落盘并发回事件，避免异步完成顺序打乱 tool ID。
            for tc in response.tool_calls:
                br = results_by_id.get(tc.tool_id)
                if br is None:
                    br = _ToolExecResult(
                        tool_id=tc.tool_id,
                        tool_name=tc.tool_name,
                        result=ToolResult.unknown(
                            "Tool execution ended without a trustworthy result.",
                            ToolErrorCode.INTERNAL_ERROR,
                        ),
                        elapsed=0.0,
                    )
                result = br.result
                visible_output = format_tool_result(result)
                content = self._maybe_persist_or_truncate(
                    br.tool_id, visible_output, exempt_ids
                )
                tool_results.append(
                    ToolResultBlock(
                        tool_use_id=br.tool_id,
                        content=content,
                        is_error=result.is_error,
                        content_blocks=tool_result_content_blocks(result, content),
                    )
                )
                if result.is_error and self.decision_store is not None:
                    self.decision_store.note_tool_failure()
                yield ToolResultEvent(
                    tool_id=br.tool_id,
                    tool_name=br.tool_name,
                    output=visible_output,
                    outcome=result.outcome,
                    error_code=result.error_code,
                    elapsed=br.elapsed,
                    attempts=result.attempts,
                    original_tool_use_id=result.original_tool_use_id,
                )

            exit_plan_called = interactive and any(
                tc.tool_name == "ExitPlanMode" for tc in response.tool_calls
            )
            apply_tool_result_budget(tool_results, self.session_dir, exempt_ids)
            conversation.add_tool_results_message(tool_results)

            guard_calls = [
                (
                    tc.tool_name,
                    tc.arguments,
                    results_by_id[tc.tool_id].result.is_error
                    if tc.tool_id in results_by_id
                    else True,
                )
                for tc in response.tool_calls
            ]
            loop_action = self.trajectory_guard.record_turn_tools(guard_calls)
            if loop_action is not None and loop_action.kind == "intervene":
                conversation.add_system_reminder(loop_action.message)

            self._inject_dynamic_instructions(conversation, response.tool_calls)

            if interactive:
                await self._consume_memory_recall(conversation, wait_timeout=0.0)
                if exit_plan_called:
                    yield TurnComplete(turn=iteration)
                    yield LoopComplete(total_turns=iteration)
                    break

            if self.hook_engine:
                ctx = self._build_hook_context("turn_end")
                await self.hook_engine.run_hooks("turn_end", ctx)
                if interactive:
                    for he in self._drain_hook_events():
                        yield he
            yield TurnComplete(turn=iteration)


    async def _consume_memory_recall(
        self, conversation: ConversationManager, wait_timeout: float = 0.0
    ) -> bool:
        """消费后台记忆召回结果并注入 system-reminder。

        wait_timeout > 0 时做有界等待（用 shield 保护后台任务不被超时取消），
        超时直接返回 False，后续轮次/工具执行后仍可继续消费。
        """
        if not self.memory_recall_task or self._memory_recall_consumed:
            return False
        if not self.memory_recall_task.done() and wait_timeout > 0:
            try:
                await asyncio.wait_for(
                    asyncio.shield(self.memory_recall_task), timeout=wait_timeout
                )
            except (asyncio.TimeoutError, Exception):
                pass
        if self.memory_recall_task.done():
            try:
                recall = self.memory_recall_task.result()
                if recall:
                    conversation.add_system_reminder(recall)
            except Exception:
                pass
            self._memory_recall_consumed = True
            return True
        return False

    def _load_session_memory(self) -> str:
        if self.session_memory is None:
            return ""
        if self.session_id:
            self.session_memory.set_session_id(self.session_id)
        return self.session_memory.load()

    def _inject_dynamic_instructions(
        self, conversation: ConversationManager, tool_calls: list[ToolCallComplete]
    ) -> None:
        """在文件读写工具执行后，按需注入命中的 path-scoped rules 与子目录 MEWCODE.md。"""
        if self.dynamic_instructions is None:
            return
        for tc in tool_calls:
            if tc.tool_name not in ("ReadFile", "EditFile", "WriteFile"):
                continue
            fp = self._infer_file_path(tc.arguments)
            if not fp:
                continue
            for rule_text in self.dynamic_instructions.on_file_access(fp):
                conversation.add_system_reminder(rule_text)

    def _reset_read_dedup_cache(self) -> None:
        """压缩清空上下文后重置 ReadFile 去重区间及动态指令追踪，允许模型重新读取。"""
        read_tool = self.registry.get("ReadFile")
        cache = getattr(read_tool, "_state_cache", None) if read_tool is not None else None
        if cache is not None and hasattr(cache, "clear_read_ranges"):
            cache.clear_read_ranges()
        if self.dynamic_instructions is not None:
            self.dynamic_instructions.reset()

    def _inject_turn_reminders(self, conversation: ConversationManager, iteration: int) -> None:
        """plan / coordinator / deferred-tools 三类逐轮提醒。

        Plan 与 Coordinator 提醒走请求级临时挂载（ephemeral_reminders），仅随本次请求
        序列化发给模型，不永久污染 conversation.history；deferred-tools 提醒保持单次
        去重落入历史以维持 Prompt Cache 前缀稳定。
        """
        ephemeral: list[str] = []

        if self.plan_mode:
            plan_path = str(self._get_plan_path())
            if self.permission_checker:
                self.permission_checker.plan_file_path = plan_path
            plan_exists = self._get_plan_path().exists()
            ephemeral.append(
                build_plan_mode_reminder(plan_path, plan_exists, iteration)
            )

        if self.coordinator_mode:
            from mewcode.teams.coordinator import get_coordinator_reminder

            ephemeral.append(
                get_coordinator_reminder(
                    iteration,
                    agent_catalog=self._agent_catalog_list or None,
                )
            )

        conversation.set_ephemeral_reminders(ephemeral)

        deferred_names = self.registry.get_deferred_tool_names()
        if deferred_names:
            # dispatch 模式下这些工具永远不会进 tools[]，必须额外告诉模型
            # 调用要走 mcp_call，否则它读完 schema 也不知道从哪儿调
            from mewcode.mcp.loading_strategy import McpLoadingMode

            mode_val = getattr(self.registry.mcp_loading_mode, "value", str(self.registry.mcp_loading_mode))
            sig = (mode_val, *sorted(deferred_names))
            if sig != self._deferred_tools_reminder_sig:
                tail = (
                    ", then invoke them with the mcp_call tool"
                    if self.registry.mcp_loading_mode is McpLoadingMode.DISPATCH
                    else " before calling them"
                )
                conversation.add_system_reminder(
                    "Additional deferred tools are available via ToolSearch. "
                    "Their schemas are not loaded; search by tool name or purpose, "
                    'or use query "select:<name>[,<name>...]" when you know the exact name'
                    + tail + "."
                )
                self._deferred_tools_reminder_sig = sig
        else:
            self._deferred_tools_reminder_sig = None

    def _consume_mailbox(self, conversation: ConversationManager) -> None:
        if not self.team_name or not self._team_manager:
            return
        try:
            mailbox = self._team_manager.get_mailbox(self.team_name)
            if mailbox is None:
                return
            messages = mailbox.consume(self.agent_id)
            if messages:
                from mewcode.context import apply_subagent_output_budget

                for msg in messages:
                    prefix = f"[Message from {msg.from_agent}]"
                    if msg.type != "text":
                        prefix = f"[{msg.type} from {msg.from_agent}]"
                    body = apply_subagent_output_budget(
                        msg.text, self.session_dir, f"mail_{msg.from_agent}"
                    )
                    content = f"{prefix} {body}"
                    conversation.add_user_message(content)
        except Exception as e:
            log.debug("Mailbox consumption failed: %s", e)

    def _build_permission_description(self, tc: ToolCallComplete) -> str:
        """为 HITL 权限确认生成人类可读的操作描述。"""
        return PermissionChecker.describe_tool_action(tc.tool_name, tc.arguments)

    async def _execute_single_tool_direct(
        self, tc: ToolCallComplete
    ) -> _ToolExecResult:
        start = time.monotonic()
        try:
            outcome = await self._execute_tool_core(tc)
            if isinstance(outcome, PermissionRequest):
                result = ToolResult.not_started(
                    "Permission denied: this execution cannot request user confirmation.",
                    ToolErrorCode.PERMISSION_DENIED,
                )
            else:
                result, _ = outcome
        except asyncio.CancelledError:
            raise
        except Exception:
            result = ToolResult.unknown(
                "Tool execution ended without a trustworthy result.",
                ToolErrorCode.INTERNAL_ERROR,
            )
        return _ToolExecResult(
            tool_id=tc.tool_id,
            tool_name=tc.tool_name,
            result=result,
            elapsed=time.monotonic() - start,
        )

    async def _execute_single_tool_noninteractive_direct(
        self, tc: ToolCallComplete
    ) -> _ToolExecResult:
        start = time.monotonic()
        try:
            result = await self._execute_tool_noninteractive(tc)
        except asyncio.CancelledError:
            raise
        except Exception:
            result = ToolResult.unknown(
                "Tool execution ended without a trustworthy result.",
                ToolErrorCode.INTERNAL_ERROR,
            )
        return _ToolExecResult(
            tool_id=tc.tool_id,
            tool_name=tc.tool_name,
            result=result,
            elapsed=time.monotonic() - start,
        )


    async def _execute_batch_parallel(
        self, calls: list[ToolCallComplete]
    ) -> list[_ToolExecResult]:
        tasks = [self._execute_single_tool_direct(tc) for tc in calls]
        return list(await asyncio.gather(*tasks))

    async def _execute_tool(
        self, tc: ToolCallComplete
    ) -> AsyncIterator[tuple[ToolResult, float]]:
        outcome = await self._execute_tool_core(tc, interactive=True)
        permission_approved = False
        while isinstance(outcome, PermissionRequest):
            yield outcome
            response = await outcome.future
            if response == PermissionResponse.DENY:
                is_recovery = outcome.kind == "recovery"
                yield ToolResult.not_started(
                    "Recovery approval denied; previous remote outcome remains unknown."
                    if is_recovery else REJECTED_TOOL_RESULT,
                    ToolErrorCode.RECOVERY_REQUIRED if is_recovery
                    else ToolErrorCode.PERMISSION_DENIED,
                ), 0.0
                return
            if outcome.kind == "permission":
                permission_approved = True
            else:
                # Recovery approval is bound to this exact request and never saved
                # into the ordinary permission rule set.
                from mewcode.mcp.tool_wrapper import MCPToolWrapper
                from mewcode.mcp.recovery import operation_key
                from mewcode.tools.mcp_call import McpCallParams, McpCallTool, coerce_by_schema
                tool = self.registry.get(tc.tool_name)
                target, args = tool, tc.arguments
                if isinstance(tool, McpCallTool):
                    try:
                        params = McpCallParams.model_validate(tc.arguments)
                        target, _ = tool._resolve(params.server, params.tool)
                        if isinstance(target, MCPToolWrapper):
                            args = coerce_by_schema(params.arguments or {}, target.mcp_input_schema)
                    except Exception:
                        target = None
                if not isinstance(target, MCPToolWrapper):
                    yield ToolResult.not_started(
                        "The recovery target changed; operation was not sent.",
                        ToolErrorCode.RECOVERY_REQUIRED,
                    ), 0.0
                    return
                self._recovery_approved_key = operation_key(
                    target.mcp_server_name, target.mcp_tool_name, args
                )
            if response == PermissionResponse.ALLOW_ALWAYS and outcome.kind == "permission":
                self._remember_tool_permission(tc)
            try:
                outcome = await self._execute_tool_core(
                    tc, permission_approved=permission_approved
                )
            finally:
                self._recovery_approved_key = None
        yield outcome

    def _remember_tool_permission(self, tc: ToolCallComplete) -> None:
        if not self.permission_checker:
            return
        from mewcode.permissions.rules import Rule, extract_content

        content = extract_content(tc.tool_name, tc.arguments)
        pattern = f"{content[:60]}*" if len(content) > 60 else f"{content}*"
        rule = Rule(tool_name=tc.tool_name, pattern=pattern, effect="allow")
        self.permission_checker.rule_engine.append_local_rule(rule)

    async def _execute_tool_core(
        self,
        tc: ToolCallComplete,
        *,
        interactive: bool = False,
        permission_approved: bool = False,
        noninteractive: bool = False,
    ) -> tuple[ToolResult, float] | PermissionRequest:
        """Shared permission, hook, validation and execution path for tool calls."""
        start = time.monotonic()
        tool = self.registry.get(tc.tool_name)

        if tool is None:
            result = ToolResult.not_started(
                output=f"Error: unknown tool '{tc.tool_name}'",
                error_code=ToolErrorCode.TOOL_NOT_FOUND,
            )
            return result, time.monotonic() - start

        if not self.registry.is_enabled(tc.tool_name):
            result = ToolResult.not_started(
                output=f"Error: tool '{tc.tool_name}' is disabled",
                error_code=ToolErrorCode.TOOL_DISABLED,
            )
            return result, time.monotonic() - start

        if self.permission_checker:
            decision = self.permission_checker.check(tool, tc.arguments)
            if decision.effect == "deny":
                result = ToolResult.not_started(
                    output="Permission denied by the configured policy.",
                    error_code=ToolErrorCode.PERMISSION_DENIED,
                )
                return result, time.monotonic() - start
            if decision.effect == "ask" and not permission_approved:
                if noninteractive and self.permission_mode == PermissionMode.BYPASS:
                    pass
                elif interactive:
                    loop = asyncio.get_running_loop()
                    future: asyncio.Future[PermissionResponse] = loop.create_future()
                    return PermissionRequest(
                        tool_name=tc.tool_name,
                        description=self._build_permission_description(tc),
                        future=future,
                    )
                else:
                    return ToolResult.not_started(
                        "Permission denied: this execution cannot request user confirmation.",
                        ToolErrorCode.PERMISSION_DENIED,
                    ), time.monotonic() - start

        recovery_key = None
        from mewcode.mcp.tool_wrapper import MCPToolWrapper
        from mewcode.mcp.recovery import RecoveryScope, bind_recovery_scope, operation_key
        from mewcode.tools.mcp_call import McpCallParams, McpCallTool, coerce_by_schema
        target = tool
        target_args = tc.arguments
        if isinstance(tool, McpCallTool):
            try:
                params = McpCallParams.model_validate(tc.arguments)
                target, _ = tool._resolve(params.server, params.tool)
                if isinstance(target, MCPToolWrapper):
                    target_args = coerce_by_schema(params.arguments or {}, target.mcp_input_schema)
            except Exception:
                target = None
        elif isinstance(target, MCPToolWrapper):
            try:
                target_args = target.params_model.model_validate(
                    tc.arguments
                ).model_dump(exclude_none=True)
            except Exception:
                # The normal argument-validation path below returns the error;
                # invalid arguments cannot reach the MCP send point.
                target_args = tc.arguments
        if isinstance(target, MCPToolWrapper):
            if not self.registry.is_enabled(target.name):
                return ToolResult.not_started(
                    f"MCP tool '{target.name}' is disabled.",
                    ToolErrorCode.TOOL_DISABLED,
                ), time.monotonic() - start
            recovery_key = operation_key(
                target.mcp_server_name, target.mcp_tool_name, target_args
            )
            if not target.retry_read_only:
                try:
                    previous = RecoveryScope(
                        self.work_dir,
                        self.session_id or self._ephemeral_recovery_session_id,
                        tc.tool_id,
                    ).store.states().get(recovery_key)
                except RuntimeError as exc:
                    return ToolResult.not_started(
                        f"MCP recovery record is unreadable; operation was not sent ({exc}).",
                        ToolErrorCode.RECOVERY_REQUIRED,
                    ), time.monotonic() - start
                if previous and previous.in_flight:
                    return ToolResult(
                        output="MCP operation is already in flight; do not submit it again.",
                        outcome="not_started",
                        error_code=ToolErrorCode.RECOVERY_REQUIRED,
                        original_tool_use_id=previous.tool_use_id,
                    ), time.monotonic() - start
                approved_key = getattr(self, "_recovery_approved_key", None)
                if previous and previous.unknown and approved_key != recovery_key:
                    if interactive:
                        loop = asyncio.get_running_loop()
                        future: asyncio.Future[PermissionResponse] = loop.create_future()
                        return PermissionRequest(
                            tool_name=tc.tool_name,
                            description=(
                                "The previous call may have completed without a response. "
                                "Verify its remote state first. Approve only if you accept possible duplication."
                            ),
                            future=future,
                            kind="recovery",
                        )
                    return ToolResult.not_started(
                        "Previous MCP operation has an unknown result. Verify before resubmitting.",
                        ToolErrorCode.RECOVERY_REQUIRED,
                    ), time.monotonic() - start

        if self.hook_engine:
            if getattr(self.hook_engine, "_closing", False):
                return ToolResult.not_started(
                    "Tool hooks are shutting down; target action was not started.",
                    ToolErrorCode.UNAVAILABLE,
                ), time.monotonic() - start
            hook_ctx = self._build_hook_context(
                "pre_tool_use",
                tool_name=tc.tool_name,
                tool_args=tc.arguments,
                file_path=self._infer_file_path(tc.arguments),
            )
            rejection = await self.hook_engine.run_pre_tool_hooks(hook_ctx)
            if rejection is not None:
                result = ToolResult.not_started(
                    output="Hook rejected this tool call.",
                    error_code=ToolErrorCode.HOOK_REJECTED,
                )
                return result, time.monotonic() - start

        try:
            params = tool.params_model.model_validate(tc.arguments)
        except ValidationError as e:
            result = ToolResult.not_started(
                _format_validation_error(tc.tool_name, e),
                ToolErrorCode.INVALID_ARGUMENTS,
            )
        except Exception as e:
            result = ToolResult.not_started(
                "Tool setup failed before the target action started.",
                ToolErrorCode.INTERNAL_ERROR,
            )
        else:
            try:
                if recovery_key and isinstance(target, MCPToolWrapper):
                    async def authorize_retry() -> bool:
                        if not self.registry.is_enabled(tc.tool_name):
                            return False
                        if self.permission_checker is None:
                            return True
                        decision = self.permission_checker.check(tool, tc.arguments)
                        if decision.effect == "deny":
                            return False
                        if decision.effect == "ask" and not permission_approved:
                            return False
                        return True

                    scope = RecoveryScope(
                        self.work_dir,
                        self.session_id or self._ephemeral_recovery_session_id,
                        tc.tool_id,
                        approved_key=(
                            recovery_key
                            if getattr(self, "_recovery_approved_key", None) == recovery_key
                            else None
                        ),
                        retry_authorizer=authorize_retry,
                    )
                    with bind_recovery_scope(scope):
                        result = await tool.execute(params)
                else:
                    result = await tool.execute(params)
                if not isinstance(result, ToolResult):
                    raise TypeError("Tool returned an invalid result")
            except asyncio.CancelledError:
                raise
            except Exception:
                result = ToolResult.unknown(
                    "Tool execution ended without a trustworthy result.",
                    ToolErrorCode.INTERNAL_ERROR,
                )

        try:
            self._snapshot_for_recovery(tc, result)
        except Exception:
            log.warning("Recovery snapshot failed after tool execution")

        if self.hook_engine:
            hook_ctx = self._build_hook_context(
                "post_tool_use",
                tool_name=tc.tool_name,
                tool_args=tc.arguments,
                file_path=self._infer_file_path(tc.arguments),
            )
            try:
                await self.hook_engine.run_hooks("post_tool_use", hook_ctx)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("Post-tool hook processing failed after tool execution")

        return result, time.monotonic() - start

    def _snapshot_for_recovery(
        self, tc: ToolCallComplete, result: ToolResult
    ) -> None:
        """捕获 ReadFile 刚交给模型的内容，以便 Layer 2 压缩对话后
        auto_compact 能重新附加这些数据。每次 ReadFile 多一次磁盘读取，
        比从 tool 输出中反向解析行号要划算。
        """
        if result.is_error or tc.tool_name != "ReadFile":
            return
        path = tc.arguments.get("file_path") if isinstance(tc.arguments, dict) else None
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
        except OSError:
            return
        self.recovery_state.record_file_read(path, content)

    async def _extract_memories(
        self, conversation: ConversationManager
    ) -> None:
        """触发记忆提取，合并策略见类内字段注释。

        当提取正在进行时，新的触发不会启动并发提取，而是标记 _pending_extraction。
        当前提取完成后检查该标志，如果有 pending 则立即执行一次尾随提取，
        防止多个触发器同时执行导致重复提取。
        """
        if not self.memory_manager:
            return

        # 合并策略：正在提取时暂存新请求，等当前提取完成后尾随执行
        if self._extracting:
            log.debug("[extractMemories] extraction in progress — stashing for trailing run")
            self._pending_extraction = True
            return

        self._extracting = True
        try:
            # 优先走带 Read/Edit 工具的 Fork 子代理（复用主对话缓存、增量合并）；
            # 若处于嵌套 fork 等不可用场景，降级到轻量 extract（优先使用 fast_client）。
            try:
                await self.memory_manager.extract_via_fork(
                    self.aux_client, conversation, self.protocol
                )
            except Exception:
                await self.memory_manager.extract(
                    self.aux_client, conversation, self.protocol
                )
        except Exception as e:
            log.debug("Memory extraction failed: %s", e)
        finally:
            self._extracting = False
            # 检查是否有尾随提取请求
            if self._pending_extraction:
                self._pending_extraction = False
                log.debug("[extractMemories] running trailing extraction for stashed context")
                # 递归调用自身处理尾随请求
                await self._extract_memories(conversation)

    async def manual_compact(
        self, conversation: ConversationManager, focus: str = ""
    ) -> CompactNotification | ErrorEvent:
        # auto_compact 会用摘要替换 conversation.history，所有 tool-result 内容
        # （原始或已替换的）都将被丢弃。这里跳过 apply_tool_result_budget —
        # 它在主循环中的唯一目的是为 LLM 调用生成 api_conv，而本路径不需要
        # 发起看到替换结果的 LLM 调用（auto_compact 内部的摘要调用操作的是原始对话）。
        result = await auto_compact(
            conversation,
            self.aux_client,
            self.context_window,
            self.session_dir,
            protocol=self.protocol,
            manual=True,
            breaker=self.compact_breaker,
            recovery=self.recovery_state,
            decision_store=self.decision_store,
            tool_schemas=self.registry.get_all_schemas(self.protocol),
            transcript_path=self._transcript_path,
            focus=focus,
            session_memory=self._load_session_memory(),
        )
        if isinstance(result, CompactEvent):
            env_context = build_environment_context(
            self.work_dir, self.active_skills, self._skill_catalog, self._agent_catalog
        )
            conversation.inject_environment(env_context)
            memory_content = self.memory_manager.load() if self.memory_manager else ""
            conversation.inject_long_term_memory(
                self.instructions_content, memory_content
            )
            self._deferred_tools_reminder_sig = None
            return CompactNotification(
                before_tokens=result.before_tokens,
                message=f"上下文已压缩（压缩前 {result.before_tokens:,} tokens）",
                boundary=result.boundary,
            )
        return ErrorEvent(message=result or "压缩失败：对话历史为空或未达到压缩条件")

    async def run_to_completion(
        self, task: str, conversation: ConversationManager | None = None,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        from mewcode.jobs.context import bind_context
        ctx = self._execution_context()
        with bind_context(ctx):
            completed = False
            try:
                result = await self._run_to_completion(task, conversation, event_callback)
                completed = True
                return result
            finally:
                if self.execution_manager and not completed:
                    import sys

                    active_error = sys.exc_info()[0] is not None
                    try:
                        await self.execution_manager.cancel_turn(self.agent_id, ctx.turn_id)
                    except Exception:
                        if not active_error:
                            raise
                        log.error("Failed to clean up Agent turn after an earlier error")

    async def _run_to_completion(
        self, task: str, conversation: ConversationManager | None = None,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        # env_context 必须在所有路径上有定义：外部传入 conversation 时也会走到
        # auto_compact 后的重新注入分支，只在 None 分支里赋值会在那里 NameError。
        env_context = build_environment_context(
            self.work_dir, self.active_skills, self._skill_catalog, self._agent_catalog
        )
        if conversation is None:
            conversation = ConversationManager()
            conversation.inject_environment(env_context)

            if self.instructions_content:
                memory_content = self.memory_manager.load() if self.memory_manager else ""
                conversation.inject_long_term_memory(
                    self.instructions_content, memory_content
                )

        if task:
            conversation.add_user_message(task)
        self._current_conversation = conversation

        tools = self.registry.get_all_schemas(self.protocol)
        log.info(
            "[run_to_completion] agent=%s tools=%d names=%s coordinator=%s",
            self.agent_id,
            len(tools),
            [t["name"] for t in tools][:10],
            self.coordinator_mode,
        )

        last_text = ""
        turn_text_parts: list[str] = []
        async for event in self._run_loop(
            conversation, interactive=False, env_context=env_context
        ):
            if isinstance(event, LLMRequestStart):
                turn_text_parts.clear()
            elif isinstance(event, StreamText):
                turn_text_parts.append(event.text)
            elif isinstance(event, (TurnComplete, LoopComplete)):
                turn_text = "".join(turn_text_parts)
                if turn_text:
                    last_text = turn_text
                turn_text_parts.clear()
            if event_callback:
                payload = agent_event_to_callback_dict(event)
                if payload is not None:
                    event_callback(payload)
        return last_text

    async def _execute_tool_noninteractive(
        self, tc: ToolCallComplete
    ) -> ToolResult:
        outcome = await self._execute_tool_core(tc, noninteractive=True)
        if isinstance(outcome, PermissionRequest):
            raise TypeError("non-interactive execution cannot request permission")
        result, _ = outcome
        return result

    def _maybe_persist_or_truncate(
        self, tool_use_id: str, text: str, exempt_ids: set[str] | None = None
    ) -> str:
        from mewcode.context.manager import (
            make_persisted_preview,
            persist_tool_result,
        )

        # 超过阈值的输出持久化到磁盘，对话里只保留预览和文件路径。
        # 溢写文件的回读结果豁免；写盘失败会原样保留，同一块磁盘
        # 聚合预算也不必再试，所以两种结果都标记豁免
        if exempt_ids is not None and tool_use_id in exempt_ids:
            return text
        if len(text) > MAX_OUTPUT_CHARS:
            try:
                fp = persist_tool_result(tool_use_id, text, self.session_dir)
            except OSError:
                if exempt_ids is not None:
                    exempt_ids.add(tool_use_id)
                return text
            if exempt_ids is not None:
                exempt_ids.add(tool_use_id)
            return make_persisted_preview(text, fp)
        return text
