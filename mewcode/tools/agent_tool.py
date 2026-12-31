from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolErrorCode, ToolResult

if TYPE_CHECKING:
    from mewcode.agent import Agent
    from mewcode.agents.loader import AgentLoader
    from mewcode.agents.parser import AgentDef
    from mewcode.agents.task_manager import TaskManager
    from mewcode.agents.trace import TraceManager
    from mewcode.client import LLMClient

log = logging.getLogger(__name__)


class AgentToolParams(BaseModel):
    prompt: str
    description: str
    subagent_type: str | None = None
    model: str | None = None
    run_in_background: bool = False
    name: str | None = None
    isolation: str | None = None
    resume: str | None = Field(
        default=None,
        description=(
            "Optional agent_id returned by a previous sub-agent call. When set, "
            "resumes that sub-agent with its prior conversation context instead of starting fresh."
        ),
    )
    plan_mode_required: bool = Field(
        default=False,
        description=(
            "Only meaningful together with team_name. When true, the teammate starts in "
            "plan mode: it can read and investigate but cannot modify anything until it "
            "submits a plan and you approve it via SendMessage with "
            "message_type='plan_approval_response'. Use it for risky or ambiguous tasks "
            "where a wrong direction would cost a lot of rework."
        ),
    )
    team_name: str | None = Field(
        default=None,
        description=(
            "REQUIRED when creating team members. Spawns the agent as a long-running "
            "teammate under this team (created via TeamCreate). Unlike regular sub-agents, "
            "team members run in their own terminal, persist after the lead returns, and "
            "communicate with each other via SendMessage. Without team_name the agent "
            "runs as a one-shot sub-agent that blocks and returns inline."
        ),
    )


PERMISSION_MODE_MAP = {
    "default": "DEFAULT",
    "acceptEdits": "ACCEPT_EDITS",
    "bypassPermissions": "BYPASS",
}


FORK_QUERY_SOURCE = "agent:builtin:fork"

# 省略 subagent_type 且 fork 被关掉时，回退到这个通用 agent
GENERAL_PURPOSE_AGENT_TYPE = "general-purpose"

TEAMMATE_ADDENDUM = (
    "\n\nIMPORTANT: You are running as an agent in a team.\n"
    "Just writing a response in text is not visible to others\n"
    "on your team - you MUST use the SendMessage tool.\n"
    "The user interacts primarily with the team lead.\n"
    "Your work is coordinated through the task system\n"
    "and teammate messaging.\n\n"
    "You are working in an isolated Git worktree. "
    "All file paths you use MUST be relative to your current working directory. "
    "Do NOT use absolute paths from the original project — they are outside your sandbox and will be rejected."
)


class AgentTool(Tool):
    name = "Agent"
    description = (
        "Launch a sub-agent to handle a task in an isolated context. "
        "Use subagent_type to select a predefined agent type (e.g. Explore, Plan, general-purpose), "
        "or leave it empty to fork the current conversation. "
        "Use team_name to spawn a teammate in an existing team."
    )
    params_model = AgentToolParams
    category = "command"
    is_concurrency_safe = True


    def __init__(
        self,
        agent_loader: AgentLoader,
        task_manager: TaskManager,
        trace_manager: TraceManager,
        parent_agent: Agent,
        enable_fork: bool = False,
        provider_config: Any = None,
        worktree_manager: Any = None,
        team_manager: Any = None,
        max_concurrent_agents: int = 5,
        subagent_timeout_seconds: float | None = 300.0,
        token_budget: int | None = None,
    ) -> None:
        self._agent_loader = agent_loader
        self._task_manager = task_manager
        self._trace_manager = trace_manager
        self._parent_agent = parent_agent
        self._enable_fork = enable_fork
        self._provider_config = provider_config
        self._worktree_manager = worktree_manager
        self._team_manager = team_manager
        self._max_concurrent_agents = max_concurrent_agents
        self._subagent_timeout_seconds = subagent_timeout_seconds
        self._token_budget = token_budget
        self._consumed_tokens: int = 0
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self.query_source: str = ""
        # 进程内快照兜底：未配置 session_dir 时也能支持 Agent(resume=...)
        self._subagent_snapshots: dict[str, tuple[Any, dict[str, Any]]] = {}

    def _get_semaphore(self) -> asyncio.Semaphore | None:
        """按当前事件循环懒加载并发信号量，防止并发子 Agent 打爆 API 限流。"""
        if self._max_concurrent_agents <= 0:
            return None
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self._max_concurrent_agents)
            self._semaphore_loop = loop
        return self._semaphore

    def _check_token_budget(self) -> ToolResult | None:
        if self._token_budget is not None and self._consumed_tokens >= self._token_budget:
            return ToolResult(
                output=(
                    f"Sub-agent token budget exhausted "
                    f"({self._consumed_tokens}/{self._token_budget} tokens used). "
                    f"Finish synthesizing with existing results instead of spawning more agents."
                ),
                outcome="not_started",
                error_code="precondition_failed",
            )
        return None

    def _record_tokens(self, sub_agent: Any) -> None:
        inp = getattr(sub_agent, "total_input_tokens", 0) or 0
        out = getattr(sub_agent, "total_output_tokens", 0) or 0
        if isinstance(inp, (int, float)) and isinstance(out, (int, float)):
            self._consumed_tokens += int(inp) + int(out)

    async def _run_with_guardrails(self, coro: Any) -> Any:
        """在并发信号量与超时保护下执行子 Agent 协程。"""
        sem = self._get_semaphore()
        timeout = self._subagent_timeout_seconds

        async def _guarded() -> Any:
            if timeout and timeout > 0:
                return await asyncio.wait_for(coro, timeout=timeout)
            return await coro

        if sem is not None:
            async with sem:
                return await _guarded()
        return await _guarded()

    def _save_subagent_state(
        self,
        agent_id: str,
        sub_agent: Any,
        metadata: dict[str, Any],
    ) -> None:
        conv = getattr(sub_agent, "_current_conversation", None)
        if conv is None:
            return
        import copy

        self._subagent_snapshots[agent_id] = (copy.deepcopy(conv), dict(metadata))
        session_dir = getattr(self._parent_agent, "session_dir", None)
        if session_dir:
            try:
                from mewcode.teams.transcript import save_subagent_transcript

                save_subagent_transcript(session_dir, agent_id, conv, metadata)
            except Exception as exc:
                log.warning("Failed to persist sub-agent transcript %s: %s", agent_id, exc)

    def _load_subagent_state(
        self,
        agent_id: str,
    ) -> tuple[Any, dict[str, Any]] | None:
        import copy

        session_dir = getattr(self._parent_agent, "session_dir", None)
        if session_dir:
            try:
                from mewcode.teams.transcript import load_subagent_transcript

                loaded = load_subagent_transcript(session_dir, agent_id)
                if loaded is not None:
                    return loaded
            except Exception as exc:
                log.warning("Failed to load sub-agent transcript %s: %s", agent_id, exc)
        snap = self._subagent_snapshots.get(agent_id)
        if snap is not None:
            return copy.deepcopy(snap[0]), dict(snap[1])
        return None

    async def _fire_subagent_start_hook(
        self,
        agent_id: str,
        agent_type: str,
        agent_name: str,
        prompt: str,
        team_name: str = "",
    ) -> None:
        import inspect

        hook_engine = getattr(self._parent_agent, "hook_engine", None)
        run_fn = getattr(hook_engine, "run_hooks", None)
        if hook_engine is None or not inspect.iscoroutinefunction(run_fn):
            return
        from mewcode.hooks.events import LifecycleEvent
        from mewcode.hooks.models import HookContext

        ctx = HookContext(
            event_name=LifecycleEvent.SUBAGENT_START.value,
            tool_name=self.name,
            agent_id=agent_id,
            agent_type=agent_type,
            agent_name=agent_name,
            team_name=team_name,
            message=prompt,
        )
        await run_fn(LifecycleEvent.SUBAGENT_START.value, ctx)

    async def _check_subagent_stop_hook(
        self,
        agent_id: str,
        agent_type: str,
        agent_name: str,
        result_text: str,
        team_name: str = "",
    ) -> str | None:
        import inspect

        hook_engine = getattr(self._parent_agent, "hook_engine", None)
        gate_fn = getattr(hook_engine, "run_gate_hooks", None)
        if hook_engine is None or not inspect.iscoroutinefunction(gate_fn):
            return None
        from mewcode.hooks.events import LifecycleEvent
        from mewcode.hooks.models import HookContext

        ctx = HookContext(
            event_name=LifecycleEvent.SUBAGENT_STOP.value,
            tool_name=self.name,
            agent_id=agent_id,
            agent_type=agent_type,
            agent_name=agent_name,
            team_name=team_name,
            message=result_text or "",
        )
        return await gate_fn(LifecycleEvent.SUBAGENT_STOP.value, ctx)

    def _inherited_rule_engine(self) -> Any:
        """子 Agent 沿用父 Agent 的规则引擎：子 Agent 只换权限模式，
        父级配置的 allow/deny/ask 规则同样约束它，不能靠派子 Agent 绕开。
        父级没有权限检查器时退化为空规则集。
        """
        from mewcode.permissions import RuleEngine

        parent_checker = getattr(self._parent_agent, "permission_checker", None)
        return parent_checker.rule_engine if parent_checker else RuleEngine()

    def _resolve_permission_mode(self, pm_str: str) -> Any:
        """权限模式继承语义（F7）：定义显式写了 permissionMode → 覆盖；
        留空（""）→ 继承父会话模式。内置 general-purpose / Explore 未写
        permissionMode，自动跟随父会话的 acceptEdits / bypass。
        父 DEFAULT 时子 Agent 写操作仍被 deny——子 Agent 弹不了确认框，
        这是安全默认；要自主写用 acceptEdits/bypass 会话或团队模式。
        """
        from mewcode.permissions import PermissionMode

        if pm_str:
            return getattr(
                PermissionMode,
                PERMISSION_MODE_MAP.get(pm_str, "DEFAULT"),
                PermissionMode.DEFAULT,
            )
        parent_mode = getattr(self._parent_agent, "permission_mode", None)
        return parent_mode or PermissionMode.DEFAULT

    async def execute(self, params: BaseModel) -> ToolResult:
        p: AgentToolParams = params  # type: ignore[assignment]

        budget_err = self._check_token_budget()
        if budget_err is not None:
            return budget_err

        if p.team_name:
            return await self._execute_as_teammate(p)

        if p.resume:
            return await self._execute_resume(p)

        if p.isolation and p.isolation not in ("worktree",):
            return ToolResult(
                output=f"Invalid isolation '{p.isolation}'. Supported values: 'worktree'.",
                outcome="not_started",
                error_code="invalid_arguments",
            )

        isolation = p.isolation or ""
        if not isolation and p.subagent_type:
            defn = self._agent_loader.get(p.subagent_type)
            if defn and defn.isolation:
                isolation = defn.isolation

        if isolation == "worktree":
            return await self._execute_with_worktree(p)

        from mewcode.agents.fork import ForkError, build_forked_messages
        from mewcode.agents.parser import AgentDef
        from mewcode.agents.tool_filter import clone_registry_for_fork, resolve_agent_tools
        from mewcode.agent import Agent as AgentClass, AgentRunIncompleteError
        from mewcode.conversation import ConversationManager
        from mewcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionChecker,
            PermissionMode,
            RuleEngine,
        )

        definition: AgentDef | None = None
        conversation: ConversationManager

        # 省略 subagent_type 时的走向由 enable_fork 决定：开着走 fork（继承父对话），
        # 关着就当成没指定类型，回退到通用 agent。这里不报错，因为模型只是没填一个
        # 可选参数，为此中断一次调用不值得，回退到通用 agent 一样能把活干了。
        effective_type = p.subagent_type
        if not effective_type and not self._enable_fork:
            effective_type = GENERAL_PURPOSE_AGENT_TYPE

        if effective_type:
            definition = self._agent_loader.get(effective_type)
            if definition is None:
                return ToolResult(
                    output=f"Unknown agent type: '{effective_type}'. "
                    f"Available types: {', '.join(t for t, _ in self._agent_loader.list_agents())}",
                    outcome="not_started", error_code="not_found",
                )
            conversation = ConversationManager()
        else:
            # fork 子 Agent 不允许再次 fork，防止无限嵌套
            if self.query_source == FORK_QUERY_SOURCE:
                return ToolResult(
                    output="Error: cannot fork from a forked agent. "
                    "Use subagent_type to spawn a definition-based agent instead.",
                    outcome="not_started", error_code="precondition_failed",
                )
            try:
                parent_conv = getattr(self._parent_agent, '_current_conversation', None)
                if parent_conv is None:
                    return ToolResult(
                        output="Cannot fork: no active conversation in parent agent.",
                        outcome="not_started", error_code="precondition_failed",
                    )
                conversation = build_forked_messages(parent_conv, p.prompt)
            except ForkError as e:
                return ToolResult(output=str(e), outcome="not_started", error_code="precondition_failed")

            definition = AgentDef(
                agent_type="fork",
                when_to_use="Forked from parent agent",
                # 继承父 Agent 的项目指令，保证 Fork 前缀与父对话一致以命中 Prompt Cache
                system_prompt=getattr(self._parent_agent, "instructions_content", "") or "",
                disallowed_tools=[],
                model="inherit",
                max_turns=self._parent_agent.max_iterations,
                permission_mode="bypassPermissions",
                source="builtin",
            )

        # 选择 LLM 客户端
        client = self._select_llm(p, definition)

        # 判断是否后台运行
        is_fork = not effective_type
        is_background = p.run_in_background or definition.background
        if is_fork:
            is_background = True

        # 构建子 agent 工具注册表
        _base_registry = getattr(self._parent_agent, '_full_registry', None) or self._parent_agent.registry
        if is_fork:
            # fork 继承父 Agent 的完整工具池，确保子 Agent 拥有相同的工具能力，
            # AgentTool 实例的 query_source 被标记为 fork 以拦截嵌套
            filtered_registry = clone_registry_for_fork(_base_registry)
        else:
            filtered_registry = resolve_agent_tools(
                _base_registry, definition, is_background
            )

        # 为子 agent 创建权限检查器（定义留空则继承父会话模式，F7）
        pm_enum = self._resolve_permission_mode(definition.permission_mode)
        # 规则引擎沿用父 Agent 那一份：子 Agent 只换权限模式，
        # 父级配置的 allow/deny/ask 规则同样约束它，不能靠派子 Agent 绕开
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(self._parent_agent.work_dir),
            rule_engine=self._inherited_rule_engine(),
            mode=pm_enum,
        )

        # 创建子 agent
        sub_agent = AgentClass(
            client=client,
            registry=filtered_registry,
            protocol=self._parent_agent.protocol,
            work_dir=self._parent_agent.work_dir,
            max_iterations=definition.max_turns,
            permission_checker=checker,
            context_window=self._parent_agent.context_window,
            instructions_content=definition.system_prompt,
            hook_engine=self._parent_agent.hook_engine,
        )
        sub_agent.parent_id = self._parent_agent.agent_id
        sub_agent.job_manager = self._parent_agent.execution_manager
        sub_agent.session_id = self._parent_agent.session_id
        sub_agent.trace_id = self._parent_agent.trace_id or self._parent_agent.agent_id

        # 注册追踪节点
        trace_node = self._trace_manager.create(
            agent_type=definition.agent_type,
            parent_id=self._parent_agent.agent_id,
            trace_id=sub_agent.trace_id,
        )
        sub_agent.agent_id = trace_node.agent_id

        agent_name = p.name or effective_type or f"agent-{trace_node.agent_id}"
        subagent_meta = {
            "agent_type": definition.agent_type,
            "name": agent_name,
            "work_dir": self._parent_agent.work_dir,
            "model": p.model or definition.model,
            "permission_mode": definition.permission_mode,
        }
        await self._fire_subagent_start_hook(
            trace_node.agent_id, definition.agent_type, agent_name, p.prompt
        )

        if is_background:
            if is_fork:
                sub_agent._fork_conversation = conversation

            async def _on_bg_complete(bg: Any) -> None:
                self._record_tokens(sub_agent)
                self._trace_manager.update(
                    trace_node.agent_id,
                    input_tokens=sub_agent.total_input_tokens,
                    output_tokens=sub_agent.total_output_tokens,
                )
                self._trace_manager.complete(
                    trace_node.agent_id,
                    "completed" if bg.status == "completed" else "failed",
                )
                self._save_subagent_state(trace_node.agent_id, sub_agent, subagent_meta)
                await self._check_subagent_stop_hook(
                    trace_node.agent_id, definition.agent_type, agent_name, bg.result or ""
                )

            task_id = self._task_manager.launch(
                agent=sub_agent,
                task="" if is_fork else p.prompt,
                name=agent_name,
                fork_conversation=conversation if is_fork else None,
                on_complete=_on_bg_complete,
                timeout=self._subagent_timeout_seconds,
                semaphore=self._get_semaphore(),
            )
            return ToolResult(
                output=f"Sub-agent launched in background.\n"
                f"Task ID: {task_id}\n"
                f"Agent ID: {trace_node.agent_id}\n"
                f"Agent: {agent_name}\n"
                f"Type: {definition.agent_type}\n"
                f"The system will notify automatically when it completes.\n"
                f"Do NOT wait, sleep, or poll. Report the task ID to the user and move on.",
            )

        # 前台同步执行
        run_failure: ToolResult | None = None
        try:
            async def _run_fg() -> str:
                if is_fork:
                    res = await sub_agent.run_to_completion("", conversation)
                else:
                    res = await sub_agent.run_to_completion(p.prompt)

                # subagent_stop 质量门禁：被拒时给子 Agent 一次在原上下文里修复的机会
                stop_rejection = await self._check_subagent_stop_hook(
                    trace_node.agent_id, definition.agent_type, agent_name, res or ""
                )
                if stop_rejection is not None:
                    active_conv = getattr(sub_agent, "_current_conversation", None)
                    retry_prompt = (
                        f"[subagent_stop gate rejected]\n{stop_rejection}\n"
                        "Please address the issue above and provide your updated final response."
                    )
                    res = await sub_agent.run_to_completion(retry_prompt, active_conv)
                return res

            result_text = await self._run_with_guardrails(_run_fg())
        except asyncio.TimeoutError:
            run_failure = ToolResult(
                output=f"Sub-agent timed out after {self._subagent_timeout_seconds}s.",
                outcome="failed",
                error_code="execution_failed",
            )
        except AgentRunIncompleteError as e:
            run_failure = ToolResult(
                output=f"Sub-agent did not complete: {e}", outcome="failed", error_code="execution_failed"
            )
        except Exception:
            run_failure = ToolResult.unknown(
                "Sub-agent stopped unexpectedly; its changes may be partial. Verify the worktree before retrying.",
                ToolErrorCode.INTERNAL_ERROR,
            )
        except BaseException:
            try:
                await sub_agent.close_executions()
            except Exception:
                log.exception("Sub-agent cleanup failed while propagating process-level exception")
            raise
        try:
            await sub_agent.close_executions()
        except Exception:
            log.exception("Sub-agent execution cleanup failed")
            if run_failure is None:
                run_failure = ToolResult.unknown(
                    "Sub-agent returned, but child process cleanup was not confirmed.",
                    ToolErrorCode.EXECUTION_FAILED,
                )
        self._record_tokens(sub_agent)
        if run_failure is not None:
            self._trace_manager.complete(trace_node.agent_id, "failed")
            return run_failure

        self._trace_manager.update(
            trace_node.agent_id,
            input_tokens=sub_agent.total_input_tokens,
            output_tokens=sub_agent.total_output_tokens,
        )
        self._trace_manager.complete(trace_node.agent_id, "completed")
        self._save_subagent_state(trace_node.agent_id, sub_agent, subagent_meta)

        output_text = result_text or "(sub-agent returned no output)"
        if result_text:
            from mewcode.context import apply_subagent_output_budget

            output_text = apply_subagent_output_budget(
                result_text, self._parent_agent.session_dir, agent_name
            )
        return ToolResult(output=f"{output_text}\n[agent_id: {trace_node.agent_id}]")

    async def _execute_as_teammate(self, p: AgentToolParams) -> ToolResult:
        if self._team_manager is None:
            return ToolResult(output="TeamManager not configured.", outcome="not_started", error_code="unavailable")
        if self._worktree_manager is None:
            return ToolResult(output="WorktreeManager not configured for team spawn.", outcome="not_started", error_code="unavailable")

        from mewcode.agents.fork import ForkError, build_forked_messages
        from mewcode.agents.parser import AgentDef
        from mewcode.agents.tool_filter import build_teammate_tools
        from mewcode.agent import Agent as AgentClass
        from mewcode.conversation import ConversationManager
        from mewcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionChecker,
            PermissionMode,
            RuleEngine,
        )
        from mewcode.teams.models import BackendType, TeammateInfo

        # 团队不存在就顺手建一个：coordinator 模式下 TeamCreate 不在白名单里，
        # 要求 Lead 先建团队再派人，它会卡在第一步。
        team = self._team_manager.get_team(p.team_name)
        if team is None:
            team = self._team_manager.create_team(
                name=p.team_name,
                lead_agent_id=getattr(self._parent_agent, "agent_id", "lead"),
                lead_work_dir=getattr(self._parent_agent, "work_dir", ""),
            )

        base_name = p.name or p.subagent_type or "worker"
        existing_names = {m.name for m in team.members}
        teammate_name = base_name
        if teammate_name in existing_names:
            counter = 2
            while f"{base_name}-{counter}" in existing_names:
                counter += 1
            teammate_name = f"{base_name}-{counter}"

        # 1. 加载 agent 定义
        definition: AgentDef
        conversation: ConversationManager | None = None
        is_fork = False

        if p.subagent_type:
            defn = self._agent_loader.get(p.subagent_type)
            if defn is None:
                return ToolResult(
                    output=f"Unknown agent type: '{p.subagent_type}'. "
                    f"Available: {', '.join(t for t, _ in self._agent_loader.list_agents())}",
                    outcome="not_started", error_code="not_found",
                )
            definition = defn
        else:
            if self._enable_fork:
                try:
                    parent_conv = getattr(self._parent_agent, '_current_conversation', None)
                    if parent_conv is None:
                        return ToolResult(output="Cannot fork: no active conversation.", outcome="not_started", error_code="precondition_failed")
                    conversation = build_forked_messages(parent_conv, p.prompt)
                    is_fork = True
                except ForkError as e:
                    return ToolResult(output=str(e), outcome="not_started", error_code="precondition_failed")

            definition = AgentDef(
                agent_type="teammate",
                when_to_use="Team member",
                system_prompt="",
                disallowed_tools=[],
                model="inherit",
                max_turns=self._parent_agent.max_iterations,
                permission_mode="bypassPermissions",
                source="builtin",
            )

        # 2. 创建 worktree
        wt_name = f"team-{p.team_name}/{teammate_name}"
        try:
            wt = await self._worktree_manager.create(wt_name, "HEAD")
        except Exception as e:
            return ToolResult(output=f"Failed to create worktree for teammate: {e}", outcome="failed", error_code="execution_failed")

        # 3. 选择 LLM
        client = self._select_llm(p, definition)

        # 4. 检测后端类型
        backend = self._team_manager.detect_backend()

        # 5. 构建队友的工具集
        trace_node = self._trace_manager.create(
            agent_type=definition.agent_type,
            parent_id=self._parent_agent.agent_id,
            trace_id=self._parent_agent.trace_id or self._parent_agent.agent_id,
        )
        agent_id = trace_node.agent_id

        _has_full = getattr(self._parent_agent, '_full_registry', None) is not None
        full_registry = getattr(self._parent_agent, '_full_registry', None) or self._parent_agent.registry
        _full_tools = [t.name for t in full_registry.list_tools()]
        log.info(
            "[teammate] has_full_registry=%s full_tools=%d names=%s backend=%s def_tools=%s def_disallowed=%s",
            _has_full, len(_full_tools), _full_tools,
            backend.value,
            getattr(definition, 'tools', []),
            getattr(definition, 'disallowed_tools', []),
        )
        teammate_registry = build_teammate_tools(
            parent_registry=full_registry,
            team_manager=self._team_manager,
            team_name=p.team_name,
            agent_id=agent_id,
            agent_name=teammate_name,
            backend_type=backend.value,
            definition=definition,
            work_dir=wt.path,
            hook_engine=self._parent_agent.hook_engine,
        )
        _tm_tools = [t.name for t in teammate_registry.list_tools()]
        log.info("[teammate] result_tools=%d names=%s", len(_tm_tools), _tm_tools)

        # 6. 创建子 agent 并附加队友专属指令
        instructions = (definition.system_prompt or "") + TEAMMATE_ADDENDUM

        # 标了 plan_mode_required 的队友以计划模式启动：只能读不能改，
        # 写出计划交 lead 审批，通过后才切回正常权限。
        # 规则引擎沿用父 Agent 那一份，队友在 worktree 里同样受父级规则约束。
        # 队友默认 BYPASS（自主执行是团队模式的设计前提）；定义显式写了
        # permissionMode 则覆盖。sandbox_deny=True（O3）：队友自治场景
        # 无人可确认，沙箱越界直接 deny 而不是 ask/BYPASS 放行。
        if definition.permission_mode:
            post_plan_mode = self._resolve_permission_mode(definition.permission_mode)
        else:
            post_plan_mode = PermissionMode.BYPASS

        if p.plan_mode_required:
            teammate_mode = PermissionMode.PLAN
        else:
            teammate_mode = post_plan_mode
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(wt.path),
            rule_engine=self._inherited_rule_engine(),
            mode=teammate_mode,
            sandbox_deny=True,
        )

        sub_agent = AgentClass(
            client=client,
            registry=teammate_registry,
            protocol=self._parent_agent.protocol,
            work_dir=wt.path,
            max_iterations=definition.max_turns,
            permission_checker=checker,
            context_window=self._parent_agent.context_window,
            instructions_content=instructions,
            hook_engine=self._parent_agent.hook_engine,
        )
        sub_agent._post_plan_permission_mode = post_plan_mode
        sub_agent.parent_id = self._parent_agent.agent_id
        sub_agent.job_manager = self._parent_agent.execution_manager
        sub_agent.session_id = self._parent_agent.session_id
        sub_agent.trace_id = self._parent_agent.trace_id or self._parent_agent.agent_id
        sub_agent.agent_id = agent_id
        sub_agent.team_name = p.team_name
        sub_agent._team_manager = self._team_manager

        # 7. 注册成员信息
        member = TeammateInfo(
            name=teammate_name,
            agent_id=agent_id,
            agent_type=definition.agent_type,
            model=p.model or definition.model,
            worktree_path=wt.path,
            backend_type=backend.value,
            is_active=True,
            joined_at=int(time.time()),
        )
        self._team_manager.register_member(p.team_name, member)

        # 8. 按后端类型启动队友
        if backend in (BackendType.TMUX, BackendType.ITERM2):
            return self._spawn_pane_teammate(
                p, team, member, backend, wt, agent_id, teammate_name
            )

        # 进程内模式：走与窗格 worker 同一套长驻循环（idle 轮询 / shutdown 应答 /
        # 计划审批 / 进度上报），并注册 handle 让 TaskStop 停得掉。
        # 不再走 task_manager 的简易后台循环——那套 60 秒就静默退出，
        # 追加消息变死信，shutdown/审批也不生效。
        from mewcode.teams.spawn_inprocess import spawn_inprocess_teammate

        mailbox = self._team_manager.get_mailbox(p.team_name)
        handle = spawn_inprocess_teammate(
            agent=sub_agent,
            prompt="" if is_fork else p.prompt,
            name=teammate_name,
            conversation=conversation,
            member=member,
            team_name=p.team_name,
            mailbox=mailbox,
            lead_key=team.lead_agent_id,
            inbox_key=agent_id,
        )
        self._team_manager.register_inprocess_handle(agent_id, handle)

        def _on_exit(_t: Any) -> None:
            # 队友退出（shutdown / cancel / 异常）统一标 idle 并通知 lead，
            # TUI / -p / remote 全模式覆盖，不留僵尸 active 成员
            try:
                self._team_manager.on_teammate_completed(agent_id)
            except Exception as e:
                log.warning("on_teammate_completed failed for %s: %s", agent_id, e)

        handle.task.add_done_callback(_on_exit)

        return ToolResult(
            output=(
                f"Teammate '{teammate_name}' spawned in team '{p.team_name}'.\n"
                f"Agent ID: {agent_id}\n"
                f"Backend: {backend.value}\n"
                f"Worktree: {wt.path}\n"
                f"The teammate stays alive until shutdown_request or TaskStop. "
                f"It reports idle after each turn; continue it with SendMessage."
            )
        )


    def _spawn_pane_teammate(
        self, p: Any, team: Any, member: Any, backend: Any, wt: Any,
        agent_id: str, teammate_name: str,
    ) -> ToolResult:
        from mewcode.teams.models import BackendType
        from mewcode.teams.spawn import build_teammate_cli

        # 外部进程通过邮箱领取初始任务：spawn 前先把任务投进队友邮箱。
        # 收件箱键统一为 agent_id（与 SendMessage 的投递键一致），
        # worker 经 --agent-id 拿到同一个键消费，首任务和追加消息走同一条通道。
        mailbox = self._team_manager.get_mailbox(p.team_name)
        if mailbox is not None and p.prompt:
            from mewcode.teams.mailbox import create_message
            from mewcode.teams.spawn_inprocess import LEAD_NAME
            mailbox.write(
                agent_id,
                create_message(
                    from_agent=LEAD_NAME,
                    text=p.prompt,
                ),
            )

        # 构造把本 mewcode 拉起为队友 worker 模式的命令，cd 到该队友的 worktree
        cli_command = build_teammate_cli(
            p.team_name, teammate_name, wt.path,
            agent_id=agent_id, plan_mode=p.plan_mode_required,
        )

        try:
            if backend == BackendType.TMUX:
                from mewcode.teams.spawn_tmux import spawn_tmux_teammate
                pane_info = spawn_tmux_teammate(
                    team_name=p.team_name,
                    member_name=teammate_name,
                    cli_command=cli_command,
                )
                self._team_manager.register_pane_id(agent_id, pane_info.pane_id)
            elif backend == BackendType.ITERM2:
                from mewcode.teams.spawn_iterm2 import spawn_iterm2_teammate
                pane_info = spawn_iterm2_teammate(
                    team_name=p.team_name,
                    member_name=teammate_name,
                    cli_command=cli_command,
                )
                self._team_manager.register_pane_id(agent_id, pane_info.session_id)
        except Exception as e:
            log.warning("Pane spawn failed, falling back to in-process: %s", e)
            return ToolResult(
                output=f"Pane spawn failed ({e}), teammate not started. Retry or set teammate_mode to in-process.",
                outcome="failed", error_code="execution_failed",
            )

        return ToolResult(
            output=(
                f"Teammate '{teammate_name}' spawned in team '{p.team_name}'.\n"
                f"Agent ID: {agent_id}\n"
                f"Backend: {backend.value} (pane)\n"
                f"Worktree: {wt.path}\n"
                f"The teammate is running in an independent process."
            )
        )


    def _select_llm(
        self,
        params: AgentToolParams,
        definition: AgentDef,
    ) -> LLMClient:
        from mewcode.agents.parser import AgentDef

        model_override = params.model or (
            definition.model if definition.model != "inherit" else None
        )

        if model_override and model_override != "inherit":
            client = self._create_client_for_model(model_override)
            if client is not None:
                return client

        return self._parent_agent.client


    async def _execute_with_worktree(self, p: AgentToolParams) -> ToolResult:
        if self._worktree_manager is None:
            return ToolResult(
                output="Worktree isolation is not available: WorktreeManager not configured.",
                outcome="not_started", error_code="unavailable",
            )

        from mewcode.agents.parser import AgentDef
        from mewcode.agents.tool_filter import resolve_agent_tools
        from mewcode.agent import Agent as AgentClass, AgentRunIncompleteError
        from mewcode.conversation import ConversationManager
        from mewcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionChecker,
            PermissionMode,
            RuleEngine,
        )
        from mewcode.worktree.integration import (
            build_worktree_notice,
            generate_worktree_name,
        )

        definition: AgentDef | None = None
        if p.subagent_type:
            definition = self._agent_loader.get(p.subagent_type)
            if definition is None:
                return ToolResult(
                    output=f"Unknown agent type: '{p.subagent_type}'. "
                    f"Available types: {', '.join(t for t, _ in self._agent_loader.list_agents())}",
                    outcome="not_started", error_code="not_found",
                )
        else:
            definition = AgentDef(
                agent_type="worktree-agent",
                when_to_use="Isolated worktree agent",
                system_prompt="",
                disallowed_tools=[],
                model="inherit",
                max_turns=self._parent_agent.max_iterations,
                permission_mode="bypassPermissions",
                source="builtin",
            )

        wt_name = generate_worktree_name()
        try:
            wt = await self._worktree_manager.create(wt_name, "HEAD")
        except Exception as e:
            return ToolResult(
                output=f"Failed to create worktree: {e}",
                outcome="failed", error_code="execution_failed",
            )

        notice = build_worktree_notice(self._parent_agent.work_dir, wt.path)
        task = notice + "\n\n" + p.prompt

        client = self._select_llm(p, definition)

        _base_registry = getattr(self._parent_agent, '_full_registry', None) or self._parent_agent.registry
        filtered_registry = resolve_agent_tools(
            _base_registry, definition, False
        )
        # 一次性 worktree 子 Agent 与队友同隐患（D3）：工具实例克隆绑 worktree
        from mewcode.agents.tool_filter import clone_tools_for_workdir

        filtered_registry = clone_tools_for_workdir(filtered_registry, wt.path)

        pm_enum = self._resolve_permission_mode(definition.permission_mode)
        # 规则引擎沿用父 Agent 那一份，队友在 worktree 里同样受父级规则约束
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(wt.path),
            rule_engine=self._inherited_rule_engine(),
            mode=pm_enum,
            sandbox_deny=True,
        )

        sub_agent = AgentClass(
            client=client,
            registry=filtered_registry,
            protocol=self._parent_agent.protocol,
            work_dir=wt.path,
            max_iterations=definition.max_turns,
            permission_checker=checker,
            context_window=self._parent_agent.context_window,
            instructions_content=definition.system_prompt,
            hook_engine=self._parent_agent.hook_engine,
        )
        sub_agent.parent_id = self._parent_agent.agent_id
        sub_agent.job_manager = self._parent_agent.execution_manager
        sub_agent.session_id = self._parent_agent.session_id
        sub_agent.trace_id = self._parent_agent.trace_id or self._parent_agent.agent_id

        trace_node = self._trace_manager.create(
            agent_type=definition.agent_type,
            parent_id=self._parent_agent.agent_id,
            trace_id=sub_agent.trace_id,
        )
        sub_agent.agent_id = trace_node.agent_id
        wt_agent_name = p.name or p.subagent_type or wt_name
        await self._fire_subagent_start_hook(
            trace_node.agent_id, definition.agent_type, wt_agent_name, p.prompt
        )

        # 支持 isolation="worktree" + run_in_background=True 组合
        is_background = p.run_in_background or definition.background
        if is_background:
            async def _on_wt_bg_complete(bg: Any) -> None:
                self._record_tokens(sub_agent)
                self._trace_manager.update(
                    trace_node.agent_id,
                    input_tokens=sub_agent.total_input_tokens,
                    output_tokens=sub_agent.total_output_tokens,
                )
                self._trace_manager.complete(
                    trace_node.agent_id,
                    "completed" if bg.status == "completed" else "failed",
                )
                cleanup = await self._worktree_manager.auto_cleanup(wt_name, wt.head_commit)
                saved_work_dir = cleanup.path if cleanup.kept else self._parent_agent.work_dir
                self._save_subagent_state(
                    trace_node.agent_id,
                    sub_agent,
                    {
                        "agent_type": definition.agent_type,
                        "name": wt_agent_name,
                        "work_dir": saved_work_dir,
                        "model": p.model or definition.model,
                        "permission_mode": definition.permission_mode,
                    },
                )
                if cleanup.kept:
                    bg.result = (bg.result or "") + (
                        f"\n[Worktree preserved at {cleanup.path}, branch {cleanup.branch}]"
                    )
                await self._check_subagent_stop_hook(
                    trace_node.agent_id, definition.agent_type, wt_agent_name, bg.result or ""
                )

            task_id = self._task_manager.launch(
                agent=sub_agent,
                task=task,
                name=wt_agent_name,
                on_complete=_on_wt_bg_complete,
                timeout=self._subagent_timeout_seconds,
                semaphore=self._get_semaphore(),
            )
            return ToolResult(
                output=f"Sub-agent launched in background (worktree isolated).\n"
                f"Task ID: {task_id}\n"
                f"Agent ID: {trace_node.agent_id}\n"
                f"Agent: {wt_agent_name}\n"
                f"Type: {definition.agent_type}\n"
                f"Worktree: {wt.path}\n"
                f"The system will notify automatically when it completes.\n"
                f"Do NOT wait, sleep, or poll. Report the task ID to the user and move on.",
            )

        run_failure: ToolResult | None = None
        try:
            async def _run_wt_fg() -> str:
                res = await sub_agent.run_to_completion(task)
                stop_rejection = await self._check_subagent_stop_hook(
                    trace_node.agent_id, definition.agent_type, wt_agent_name, res or ""
                )
                if stop_rejection is not None:
                    active_conv = getattr(sub_agent, "_current_conversation", None)
                    retry_prompt = (
                        f"[subagent_stop gate rejected]\n{stop_rejection}\n"
                        "Please address the issue above and provide your updated final response."
                    )
                    res = await sub_agent.run_to_completion(retry_prompt, active_conv)
                return res

            result_text = await self._run_with_guardrails(_run_wt_fg())
        except asyncio.TimeoutError:
            run_failure = ToolResult(
                output=f"Sub-agent in worktree timed out after {self._subagent_timeout_seconds}s.",
                outcome="failed",
                error_code="execution_failed",
            )
        except AgentRunIncompleteError as e:
            run_failure = ToolResult(
                output=f"Sub-agent in worktree did not complete: {e}",
                outcome="failed", error_code="execution_failed",
            )
        except Exception:
            run_failure = ToolResult.unknown(
                "Sub-agent in worktree stopped unexpectedly; changes may be partial. Verify the worktree before retrying.",
                ToolErrorCode.INTERNAL_ERROR,
            )
        except BaseException:
            try:
                await sub_agent.close_executions()
            except Exception:
                log.exception("Worktree sub-agent cleanup failed while propagating process-level exception")
            raise
        try:
            await sub_agent.close_executions()
        except Exception:
            log.exception("Worktree sub-agent execution cleanup failed")
            if run_failure is None:
                run_failure = ToolResult.unknown(
                    "Worktree sub-agent returned, but child process cleanup was not confirmed.",
                    ToolErrorCode.EXECUTION_FAILED,
                )
        self._record_tokens(sub_agent)
        if run_failure is not None:
            self._trace_manager.complete(trace_node.agent_id, "failed")
            return run_failure

        self._trace_manager.update(
            trace_node.agent_id,
            input_tokens=sub_agent.total_input_tokens,
            output_tokens=sub_agent.total_output_tokens,
        )
        self._trace_manager.complete(trace_node.agent_id, "completed")

        cleanup = await self._worktree_manager.auto_cleanup(wt_name, wt.head_commit)
        saved_work_dir = cleanup.path if cleanup.kept else self._parent_agent.work_dir
        self._save_subagent_state(
            trace_node.agent_id,
            sub_agent,
            {
                "agent_type": definition.agent_type,
                "name": p.name or p.subagent_type or wt_name,
                "work_dir": saved_work_dir,
                "model": p.model or definition.model,
                "permission_mode": definition.permission_mode,
            },
        )
        if cleanup.kept:
            result_text = (result_text or "") + (
                f"\n[Worktree preserved at {cleanup.path}, branch {cleanup.branch}]"
            )

        output_text = result_text or "(sub-agent returned no output)"
        if result_text:
            from mewcode.context import apply_subagent_output_budget

            wt_label = p.name or p.subagent_type or wt_name
            output_text = apply_subagent_output_budget(
                result_text, self._parent_agent.session_dir, wt_label
            )
        return ToolResult(output=f"{output_text}\n[agent_id: {trace_node.agent_id}]")

    async def _execute_resume(self, p: AgentToolParams) -> ToolResult:
        """恢复之前完成（或已保存）的子 Agent，在原有对话上下文基础上继续执行。"""
        from pathlib import Path

        from mewcode.agent import Agent as AgentClass, AgentRunIncompleteError
        from mewcode.agents.parser import AgentDef
        from mewcode.agents.tool_filter import clone_tools_for_workdir, resolve_agent_tools
        from mewcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionChecker,
        )

        agent_id = p.resume or ""
        loaded = self._load_subagent_state(agent_id)
        if loaded is None:
            return ToolResult(
                output=f"Cannot resume sub-agent '{agent_id}': transcript not found.",
                outcome="not_started",
                error_code="not_found",
            )
        conversation, meta = loaded

        effective_type = p.subagent_type or meta.get("agent_type") or GENERAL_PURPOSE_AGENT_TYPE
        definition = self._agent_loader.get(effective_type)
        if definition is None:
            definition = AgentDef(
                agent_type=effective_type,
                when_to_use="Resumed sub-agent",
                system_prompt="",
                disallowed_tools=[],
                model=meta.get("model", "inherit"),
                max_turns=self._parent_agent.max_iterations,
                permission_mode=meta.get("permission_mode", ""),
                source="builtin",
            )

        saved_wd = meta.get("work_dir", "")
        work_dir = (
            saved_wd
            if saved_wd and Path(saved_wd).is_dir()
            else self._parent_agent.work_dir
        )

        client = self._select_llm(p, definition)
        is_background = p.run_in_background or definition.background
        _base_registry = getattr(self._parent_agent, "_full_registry", None) or self._parent_agent.registry
        filtered_registry = resolve_agent_tools(_base_registry, definition, is_background)
        if work_dir != self._parent_agent.work_dir:
            filtered_registry = clone_tools_for_workdir(filtered_registry, work_dir)

        pm_enum = self._resolve_permission_mode(definition.permission_mode)
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(work_dir),
            rule_engine=self._inherited_rule_engine(),
            mode=pm_enum,
            sandbox_deny=(work_dir != self._parent_agent.work_dir),
        )

        sub_agent = AgentClass(
            client=client,
            registry=filtered_registry,
            protocol=self._parent_agent.protocol,
            work_dir=work_dir,
            max_iterations=definition.max_turns,
            permission_checker=checker,
            context_window=self._parent_agent.context_window,
            instructions_content=definition.system_prompt,
            hook_engine=self._parent_agent.hook_engine,
        )
        sub_agent.parent_id = self._parent_agent.agent_id
        sub_agent.job_manager = self._parent_agent.execution_manager
        sub_agent.session_id = self._parent_agent.session_id
        sub_agent.trace_id = self._parent_agent.trace_id or self._parent_agent.agent_id
        sub_agent.agent_id = agent_id

        agent_name = p.name or meta.get("name") or effective_type
        updated_meta = {
            "agent_type": definition.agent_type,
            "name": agent_name,
            "work_dir": work_dir,
            "model": p.model or meta.get("model", definition.model),
            "permission_mode": definition.permission_mode,
        }

        if is_background:
            async def _on_resume_bg_complete(bg: Any) -> None:
                self._record_tokens(sub_agent)
                self._save_subagent_state(agent_id, sub_agent, updated_meta)
                await self._check_subagent_stop_hook(
                    agent_id, definition.agent_type, agent_name, bg.result or ""
                )

            task_id = self._task_manager.launch(
                agent=sub_agent,
                task=p.prompt,
                name=agent_name,
                fork_conversation=conversation,
                on_complete=_on_resume_bg_complete,
                timeout=self._subagent_timeout_seconds,
                semaphore=self._get_semaphore(),
            )
            return ToolResult(
                output=f"Sub-agent resumed in background.\n"
                f"Task ID: {task_id}\n"
                f"Agent ID: {agent_id}\n"
                f"Agent: {agent_name}\n"
                f"Type: {definition.agent_type}\n"
                f"The system will notify automatically when it completes.\n"
                f"Do NOT wait, sleep, or poll. Report the task ID to the user and move on.",
            )

        run_failure: ToolResult | None = None
        try:
            result_text = await self._run_with_guardrails(
                sub_agent.run_to_completion(p.prompt, conversation)
            )
        except asyncio.TimeoutError:
            run_failure = ToolResult(
                output=f"Resumed sub-agent timed out after {self._subagent_timeout_seconds}s.",
                outcome="failed",
                error_code="execution_failed",
            )
        except AgentRunIncompleteError as e:
            run_failure = ToolResult(
                output=f"Resumed sub-agent did not complete: {e}",
                outcome="failed",
                error_code="execution_failed",
            )
        except Exception:
            run_failure = ToolResult.unknown(
                "Resumed sub-agent stopped unexpectedly; its changes may be partial.",
                ToolErrorCode.INTERNAL_ERROR,
            )
        except BaseException:
            try:
                await sub_agent.close_executions()
            except Exception:
                log.exception("Resumed sub-agent cleanup failed")
            raise
        try:
            await sub_agent.close_executions()
        except Exception:
            log.exception("Resumed sub-agent execution cleanup failed")
            if run_failure is None:
                run_failure = ToolResult.unknown(
                    "Resumed sub-agent returned, but child process cleanup was not confirmed.",
                    ToolErrorCode.EXECUTION_FAILED,
                )
        self._record_tokens(sub_agent)
        if run_failure is not None:
            return run_failure

        self._save_subagent_state(agent_id, sub_agent, updated_meta)
        output_text = result_text or "(sub-agent returned no output)"
        if result_text:
            from mewcode.context import apply_subagent_output_budget

            output_text = apply_subagent_output_budget(
                result_text, self._parent_agent.session_dir, agent_name
            )
        return ToolResult(output=f"{output_text}\n[agent_id: {agent_id}]")


    def _create_client_for_model(self, model_alias: str) -> LLMClient | None:
        if self._provider_config is None:
            return None

        from mewcode.client import create_client
        from mewcode.config import ProviderConfig

        model_map = {
            "haiku": "claude-haiku-4-5-20251001",
            "sonnet": "claude-sonnet-4-6-20250514",
            "opus": "claude-opus-4-6-20250514",
        }
        model_id = model_map.get(model_alias, model_alias)

        config = ProviderConfig(
            name=f"sub-{model_alias}",
            protocol=self._provider_config.protocol,
            base_url=self._provider_config.base_url,
            model=model_id,
            api_key=self._provider_config.api_key,
            context_window=self._provider_config.context_window,
        )
        try:
            return create_client(config)
        except Exception:
            return None
