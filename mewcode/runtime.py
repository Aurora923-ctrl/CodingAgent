"""统一的 Agent 会话运行时装配层（AgentSessionRuntime）。

消除 TUI（app.py）、Remote Web（remote.py）、CLI Headless（-p）、
窗格队友（--teammate）与评测引擎（EvalRunner）之间 5 处重复且漂移的手工装配，
确保所有入口共享一致的弹性推理客户端、模型分层、工具集、决策日志、
长期记忆检索、Skill、FileHistory、执行生命周期与沙箱策略。
"""
from __future__ import annotations

import logging
import platform
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mewcode.agent import Agent
from mewcode.client import (
    LLMClient,
    create_fast_client,
    create_resilient_client,
)
from mewcode.config import (
    ExecutionAppConfig,
    MCPServerConfig,
    MemoryRetrievalConfig,
    ProviderConfig,
    SandboxAppConfig,
    WorktreeConfig,
)
from mewcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from mewcode.tools import ToolRegistry, create_default_registry

log = logging.getLogger(__name__)


def format_skill_catalog(catalog: list[tuple[str, str]]) -> str:
    if not catalog:
        return ""
    lines = ["You can use the following Skills:", ""]
    for name, desc in catalog:
        lines.append(f"- {name}: {desc}")
    lines.append("")
    lines.append(
        "If the user's request matches a Skill, call LoadSkill to activate it."
    )
    return "\n".join(lines)


def format_agent_catalog(
    agent_catalog: list[tuple[str, str]], enable_fork: bool = False
) -> str:
    if not agent_catalog:
        return ""
    lines = [
        "## Available Sub-Agent Types",
        "",
        "Use the Agent tool with subagent_type parameter to delegate tasks:",
        "",
    ]
    for agent_type, when_to_use in agent_catalog:
        lines.append(f"- **{agent_type}**: {when_to_use}")
    if enable_fork:
        lines.append("")
        lines.append(
            "Leave subagent_type empty to fork the current conversation "
            "(inherits full dialog history)."
        )
    lines.append("")
    lines.append(
        "IMPORTANT: Sub-agents run in the background. "
        "After calling the Agent tool, you will get a task ID immediately. "
        "Do NOT wait, sleep, or poll for the result. "
        "Simply report the task ID to the user and end your turn. "
        "The system will automatically notify when the task completes."
    )
    return "\n".join(lines)


def build_permission_checker(
    work_dir: str,
    *,
    mode: PermissionMode = PermissionMode.DEFAULT,
    rules_root: str | None = None,
    sandbox_enabled: bool = False,
    sandbox_deny: bool = False,
    load_rules: bool = True,
) -> PermissionChecker:
    root = Path(rules_root or work_dir)
    if load_rules:
        home = Path.home()
        rule_engine = RuleEngine(
            user_rules_path=home / ".mewcode" / "permissions.yaml",
            project_rules_path=root / ".mewcode" / "permissions.yaml",
            local_rules_path=root / ".mewcode" / "permissions.local.yaml",
        )
    else:
        rule_engine = RuleEngine()
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(work_dir),
        rule_engine=rule_engine,
        mode=mode,
        sandbox_enabled=sandbox_enabled,
        sandbox_deny=sandbox_deny,
    )


@dataclass
class RuntimeOptions:
    work_dir: str
    providers: list[ProviderConfig] = field(default_factory=list)
    primary_provider_index: int = 0
    client: LLMClient | None = None
    fast_client: LLMClient | None = None
    fast_model: str = ""
    protocol: str = "anthropic"
    model: str = ""
    base_url: str = ""
    context_window: int = 200_000

    permission_mode: PermissionMode = PermissionMode.DEFAULT
    rules_root: str | None = None
    load_permission_rules: bool = True
    sandbox_deny: bool = False
    sandbox_config: SandboxAppConfig | None = None
    execution_config: ExecutionAppConfig | None = None
    worktree_config: WorktreeConfig | None = None
    memory_retrieval_config: MemoryRetrievalConfig | None = None

    hook_engine: Any = None
    job_manager: Any = None
    session_id: str = ""
    create_session: bool = False
    cleanup_sessions: bool = False
    registry: ToolRegistry | None = None
    trace_manager: Any = None
    task_manager: Any = None

    enable_memory: bool = True
    enable_decision_log: bool = True
    enable_skills: bool = True
    enable_install_skill: bool = False
    enable_file_history: bool = True
    enable_interactive_tools: bool = False
    enable_worktree_tools: bool = False
    enable_agents_and_teams: bool = True
    enable_fork: bool = True
    enable_verification_agent: bool = False
    enable_coordinator_mode: bool = False
    apply_coordinator_immediately: bool = True
    teammate_mode: str = ""
    is_interactive: bool = False

    enable_observability: bool = False
    trace_root: str | Path | None = None
    observe_jobs: bool = True

    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    mcp_call_timeout_seconds: float | None = None
    instructions_override: str | None = None


@dataclass
class AgentSessionRuntime:
    agent: Agent
    registry: ToolRegistry
    client: LLMClient
    fast_client: LLMClient | None
    permission_checker: PermissionChecker
    session_id: str
    work_dir: str
    protocol: str
    model: str
    base_url: str
    context_window: int
    instructions_content: str
    job_manager: Any

    memory_manager: Any = None
    memory_retriever: Any = None
    decision_store: Any = None
    file_history: Any = None
    skill_loader: Any = None
    skill_executor: Any = None
    load_skill_tool: Any = None
    install_skill_tool: Any = None
    exit_plan_tool: Any = None
    worktree_manager: Any = None
    trace_manager: Any = None
    task_manager: Any = None
    agent_loader: Any = None
    team_manager: Any = None
    session_manager: Any = None
    session: Any = None
    recorder: Any = None
    mcp_manager: Any = None
    sandbox_error: str | None = None
    _owns_job_manager: bool = False
    _enable_coordinator_mode: bool = False
    _mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    _mcp_call_timeout_seconds: float | None = None

    @classmethod
    def build(cls, options: RuntimeOptions) -> AgentSessionRuntime:
        work_dir = options.work_dir
        primary_provider: ProviderConfig | None = None
        if options.providers:
            primary_provider = options.providers[options.primary_provider_index]

        protocol = primary_provider.protocol if primary_provider else options.protocol
        model = primary_provider.model if primary_provider else options.model
        base_url = primary_provider.base_url if primary_provider else options.base_url
        context_window = (
            primary_provider.get_context_window()
            if primary_provider
            else options.context_window
        )

        # 1. LLM 客户端（默认启用重试 + 多 Provider Failover）与旁路轻量客户端
        if options.client is not None:
            client = options.client
        elif options.providers:
            client = create_resilient_client(
                options.providers, primary_index=options.primary_provider_index
            )
        else:
            raise ValueError("RuntimeOptions requires either 'client' or 'providers'")

        fast_client = options.fast_client
        if fast_client is None and primary_provider is not None:
            fast_client = create_fast_client(
                primary_provider, global_fast_model=options.fast_model
            )

        # 2. 权限检查器
        checker = build_permission_checker(
            work_dir,
            mode=options.permission_mode,
            rules_root=options.rules_root,
            sandbox_enabled=False,
            sandbox_deny=options.sandbox_deny,
            load_rules=options.load_permission_rules,
        )

        # 3. 会话管理与指令 / 记忆 / 混合检索
        from mewcode.memory import MemoryManager, SessionManager, load_instructions

        session_manager = None
        session = None
        session_id = options.session_id
        if options.create_session:
            session_manager = SessionManager(work_dir)
            if options.cleanup_sessions:
                session_manager.cleanup()
            session = session_manager.create()
            session_id = session.session_id
        elif not session_id:
            session_id = uuid.uuid4().hex

        instructions = (
            options.instructions_override
            if options.instructions_override is not None
            else load_instructions(work_dir)
        )

        memory_manager = MemoryManager(work_dir) if options.enable_memory else None
        memory_retriever = None
        if options.enable_memory:
            mr_cfg = options.memory_retrieval_config or MemoryRetrievalConfig()
            try:
                from mewcode.memory.retrieval import MemoryRetriever

                candidate = MemoryRetriever(mr_cfg, work_dir)
                if candidate.available:
                    memory_retriever = candidate
            except Exception as exc:
                log.debug("MemoryRetriever init skipped: %s", exc)

        # 4. FileHistory 与基础工具注册表
        file_history = None
        if options.enable_file_history:
            from mewcode.filehistory import FileHistory

            file_history = FileHistory(work_dir, session_id)

        if options.registry is not None:
            registry = options.registry
            if file_history is not None:
                for tool in registry.list_tools():
                    if hasattr(tool, "file_history"):
                        tool.file_history = file_history
        else:
            registry = create_default_registry(file_history=file_history)

        from mewcode.tools.impl.tool_search import ToolSearchTool
        from mewcode.tools.mcp_call import McpCallTool

        if registry.get("ToolSearch") is None:
            registry.register(ToolSearchTool(registry, protocol=protocol))
        if registry.get("mcp_call") is None:
            registry.register(McpCallTool(registry))

        exit_plan_tool = None
        if options.enable_interactive_tools:
            from mewcode.tools.ask_user import AskUserTool
            from mewcode.tools.exit_plan_mode import ExitPlanModeTool

            registry.register(AskUserTool())
            exit_plan_tool = ExitPlanModeTool()
            registry.register(exit_plan_tool)

        # 5. 核心 Agent 实例化
        agent = Agent(
            client=client,
            registry=registry,
            protocol=protocol,
            work_dir=work_dir,
            permission_checker=checker,
            context_window=context_window,
            instructions_content=instructions,
            memory_manager=memory_manager,
            hook_engine=options.hook_engine,
            fast_client=fast_client,
        )
        agent.session_id = session_id
        agent.file_history = file_history

        if exit_plan_tool is not None:
            exit_plan_tool._is_plan_mode = lambda: agent.plan_mode
            exit_plan_tool._plan_exists = lambda: agent._get_plan_path().exists()

        # 6. 统一命令运行器（JobManager）与 OS 沙箱
        from mewcode.jobs import JobManager
        from mewcode.jobs.runtime import (
            attach_runner,
            build_execution_policy,
            configure_os_sandbox,
            observe_runner,
        )
        from mewcode.tools.bash_kill import BashKill
        from mewcode.tools.bash_output import BashOutput

        owns_job_manager = options.job_manager is None
        job_manager = options.job_manager or JobManager(
            work_dir,
            session_id,
            resource_policy=build_execution_policy(options.execution_config),
        )
        registry.register(BashOutput(job_manager))
        registry.register(BashKill(job_manager))
        bash_tool = registry.get("Bash")
        if bash_tool is not None:
            bash_tool.job_manager = job_manager
            bash_tool.cwd_provider = lambda: agent.work_dir
        attach_runner(agent, job_manager)

        sandbox_error = None
        if options.sandbox_config is not None:
            sandbox_error = configure_os_sandbox(agent, options.sandbox_config)

        # 7. 结构化决策日志 Sidecar（确保所有模式与 System Prompt 保持一致）
        decision_store = None
        if options.enable_decision_log:
            from mewcode.decisionlog import DecisionLogStore
            from mewcode.tools.list_decisions import ListDecisions
            from mewcode.tools.record_decision import RecordDecision

            decision_store = DecisionLogStore(work_dir, session_id)
            registry.register(RecordDecision(decision_store))
            registry.register(ListDecisions(decision_store))
            agent.decision_store = decision_store

        # 8. 可观测性（按需启用，支持隔离 trace_root）
        recorder = None
        if options.enable_observability:
            from mewcode.observability import (
                JsonlExporter,
                ObservationRecorder,
                Resource,
            )

            try:
                from importlib.metadata import version

                mewcode_version = version("mewcode")
            except Exception:
                mewcode_version = "0.2.0"

            resource = Resource(
                mewcode_version=mewcode_version,
                python_version=platform.python_version(),
                os_name=platform.system(),
                os_version=platform.release(),
                architecture=platform.machine(),
                provider_name=protocol,
                protocol=protocol,
                model=model,
                work_dir=work_dir,
            )
            exporter = JsonlExporter(
                session_id=session_id,
                work_dir=work_dir,
                resource=resource,
                trace_root=options.trace_root,
            )
            recorder = ObservationRecorder(exporter)
            recorder.start(session_id, resource)
            job_manager.on_execution = recorder.on_execution
            job_manager.on_admission = recorder.on_admission
        elif options.observe_jobs and primary_provider is not None:
            observe_runner(job_manager, primary_provider)

        # 9. Skills 装载
        skill_loader = None
        skill_executor = None
        load_skill_tool = None
        install_skill_tool = None
        if options.enable_skills:
            from mewcode.skills.executor import SkillExecutor
            from mewcode.skills.loader import SkillLoader
            from mewcode.tools.install_skill import InstallSkillTool
            from mewcode.tools.load_skill import LoadSkill

            skill_loader = SkillLoader(work_dir)
            skill_loader.load_all()
            load_skill_tool = LoadSkill()
            load_skill_tool.set_loader(skill_loader)
            load_skill_tool.set_agent(agent)
            skill_executor = SkillExecutor(
                agent=agent, client=client, protocol=protocol
            )
            load_skill_tool.set_executor(skill_executor)
            registry.register(load_skill_tool)

            if options.enable_install_skill:
                install_skill_tool = InstallSkillTool()
                install_skill_tool.set_loader(skill_loader)
                registry.register(install_skill_tool)

            catalog_text = format_skill_catalog(skill_loader.get_catalog())
            if catalog_text:
                agent.set_skill_catalog(catalog_text)

        # 10. Worktree、子 Agent 与团队系统
        worktree_manager = None
        trace_manager = options.trace_manager
        task_manager = options.task_manager
        agent_loader = None
        team_manager = None

        if options.enable_worktree_tools or options.enable_agents_and_teams:
            from mewcode.worktree import WorktreeManager

            wt_cfg = options.worktree_config or WorktreeConfig()
            worktree_manager = WorktreeManager(
                repo_root=work_dir,
                symlink_directories=wt_cfg.symlink_directories,
            )
            from mewcode.tools.worktree_integrate import (
                WorktreeDiffTool,
                WorktreeIntegrateTool,
            )

            registry.register(WorktreeDiffTool(worktree_manager=worktree_manager))
            registry.register(WorktreeIntegrateTool(worktree_manager=worktree_manager))
            if options.enable_worktree_tools:
                from mewcode.tools.enter_worktree import EnterWorktreeTool
                from mewcode.tools.exit_worktree import ExitWorktreeTool

                registry.register(EnterWorktreeTool(worktree_manager=worktree_manager))
                registry.register(ExitWorktreeTool(worktree_manager=worktree_manager))

        if options.enable_agents_and_teams:
            from mewcode.agents.loader import AgentLoader
            from mewcode.agents.task_manager import TaskManager
            from mewcode.agents.trace import TraceManager
            from mewcode.teams.manager import (
                TeamManager,
                register_lead_coordination_tools,
            )
            from mewcode.tools.agent_tool import AgentTool
            from mewcode.tools.synthetic_output import SyntheticOutputTool
            from mewcode.tools.task_stop import TaskStopTool
            from mewcode.tools.team_create import TeamCreateTool
            from mewcode.tools.team_delete import TeamDeleteTool

            trace_manager = trace_manager or TraceManager()
            task_manager = task_manager or TaskManager()
            agent_loader = AgentLoader(
                work_dir, enable_verification=options.enable_verification_agent
            )
            agent_loader.load_all()
            team_manager = TeamManager(
                worktree_manager=worktree_manager,
                trace_manager=trace_manager,
            )

            registry.register(
                AgentTool(
                    agent_loader=agent_loader,
                    task_manager=task_manager,
                    trace_manager=trace_manager,
                    parent_agent=agent,
                    enable_fork=options.enable_fork,
                    provider_config=primary_provider,
                    worktree_manager=worktree_manager,
                    team_manager=team_manager,
                )
            )
            registry.register(
                TeamCreateTool(
                    team_manager=team_manager,
                    parent_agent=agent,
                    teammate_mode=options.teammate_mode or "in-process",
                    is_interactive=options.is_interactive,
                )
            )
            registry.register(
                TeamDeleteTool(team_manager=team_manager, parent_agent=agent)
            )
            register_lead_coordination_tools(registry, agent, team_manager)
            registry.register(SyntheticOutputTool())
            registry.register(
                TaskStopTool(team_manager=team_manager, task_manager=task_manager)
            )

            agent._team_manager = team_manager
            agent_catalog = agent_loader.list_agents()
            catalog_md = format_agent_catalog(
                agent_catalog, enable_fork=options.enable_fork
            )
            if catalog_md:
                agent.set_agent_catalog(catalog_md, catalog_list=agent_catalog)

        runtime = cls(
            agent=agent,
            registry=registry,
            client=client,
            fast_client=fast_client,
            permission_checker=checker,
            session_id=session_id,
            work_dir=work_dir,
            protocol=protocol,
            model=model,
            base_url=base_url,
            context_window=context_window,
            instructions_content=instructions,
            job_manager=job_manager,
            memory_manager=memory_manager,
            memory_retriever=memory_retriever,
            decision_store=decision_store,
            file_history=file_history,
            skill_loader=skill_loader,
            skill_executor=skill_executor,
            load_skill_tool=load_skill_tool,
            install_skill_tool=install_skill_tool,
            exit_plan_tool=exit_plan_tool,
            worktree_manager=worktree_manager,
            trace_manager=trace_manager,
            task_manager=task_manager,
            agent_loader=agent_loader,
            team_manager=team_manager,
            session_manager=session_manager,
            session=session,
            recorder=recorder,
            sandbox_error=sandbox_error,
            _owns_job_manager=owns_job_manager,
            _enable_coordinator_mode=options.enable_coordinator_mode,
            _mcp_servers=list(options.mcp_servers),
            _mcp_call_timeout_seconds=options.mcp_call_timeout_seconds,
        )

        if options.enable_coordinator_mode and options.apply_coordinator_immediately:
            runtime.apply_coordinator_mode_if_enabled()

        return runtime

    def apply_coordinator_mode_if_enabled(self) -> None:
        if not self._enable_coordinator_mode:
            return
        from mewcode.agents.tool_filter import apply_coordinator_filter

        self.agent.enable_coordinator_mode = True
        self.agent._full_registry = self.registry
        self.agent.registry = apply_coordinator_filter(self.registry)

    async def start_background_services(self) -> None:
        if self.memory_retriever is not None:
            try:
                await self.memory_retriever.start()
            except Exception as exc:
                log.debug("MemoryRetriever background start failed: %s", exc)

    async def connect_mcp(self) -> tuple[Any | None, list[str]]:
        if not self._mcp_servers:
            return None, []
        from mewcode.mcp import MCPManager
        from mewcode.mcp.loading_strategy import decide_and_apply

        manager = MCPManager(self._mcp_call_timeout_seconds)
        manager.load_configs(self._mcp_servers)
        connect_result = await manager.register_all_tools(self.registry)
        self.mcp_manager = manager
        decide_and_apply(
            self.registry,
            base_url=self.base_url,
            context_window=self.context_window,
        )
        return connect_result, list(connect_result.errors)

    async def aclose(self) -> None:
        if self.task_manager is not None:
            try:
                await self.task_manager.close()
            except Exception:
                pass
        if self.team_manager is not None:
            try:
                await self.team_manager.close_members()
            except Exception:
                pass
        if self.mcp_manager is not None:
            try:
                await self.mcp_manager.shutdown()
            except Exception:
                pass
        if self.recorder is not None:
            try:
                await self.recorder.aclose()
            except Exception:
                pass
        if self._owns_job_manager and self.job_manager is not None:
            from mewcode.jobs.runtime import close_runner

            await close_runner(self.job_manager, self.agent.hook_engine)
