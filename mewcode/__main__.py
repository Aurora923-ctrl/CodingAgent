from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mewcode.teams.manager import TeamManager

from mewcode.config import ConfigError, load_config
from mewcode.hooks import HookConfigError, HookEngine, load_hooks
from mewcode.permissions import PermissionMode


def main() -> None:
    # 队友 worker 模式：由 tmux/iTerm2 窗格用 `-m mewcode --teammate ...` 拉起。
    # 必须在 argparse 之前拦截，走独立的 worker 分支而不是正常 TUI。
    teammate = _parse_teammate_flags(sys.argv[1:])
    if teammate is not None:
        asyncio.run(_run_teammate(*teammate))
        return

    # 先确保 .mewcode/ 目录存在，否则下面写 debug.log 会因目录不存在而崩溃
    Path(".mewcode").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        filename=".mewcode/debug.log",
        filemode="w",
    )

    parser = argparse.ArgumentParser(prog="mewcode", description="MewCode AI coding assistant")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in PermissionMode],
        default=None,
        help="Permission mode (overrides config.yaml)",
    )
    parser.add_argument(
        "-p",
        metavar="PROMPT",
        default=None,
        help="Run non-interactively: execute the prompt and print the result to stdout",
    )
    parser.add_argument(
        "--output-format",
        choices=["text", "stream-json"],
        default="text",
        help="Output format for -p mode: 'text' (default) prints final text, 'stream-json' emits NDJSON events",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        default=False,
        help="Start in remote mode: WebSocket server on 0.0.0.0:18888 with browser UI",
    )
    args = parser.parse_args()

    try:
        config = load_config()
    except ConfigError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    mode_str = args.mode if args.mode else config.permission_mode
    permission_mode = PermissionMode(mode_str)

    try:
        hooks = load_hooks(config.raw_hooks)
    except HookConfigError as e:
        print(f"Hook config error: {e}", file=sys.stderr)
        sys.exit(1)

    hook_engine = HookEngine(hooks) if hooks else None

    if args.p is not None:
        output_format = getattr(args, "output_format", "text")
        asyncio.run(_run_prompt(config, permission_mode, hook_engine, args.p, output_format))
        return

    # Remote 模式：启动 WebSocket 服务器，浏览器访问 http://localhost:18888
    if args.remote:
        from mewcode.remote import RemoteServer

        server = RemoteServer(
            providers=config.providers,
            mcp_servers=config.mcp_servers,
            hook_engine=hook_engine,
            config=config,
        )
        asyncio.run(server.run())
        return

    from mewcode.app import MewCodeApp
    from mewcode.driver import NoAltScreenDriver

    app = MewCodeApp(
        providers=config.providers,
        permission_mode=permission_mode,
        mcp_servers=config.mcp_servers,
        hook_engine=hook_engine,
        enable_fork=config.enable_fork,
        enable_verification_agent=config.enable_verification_agent,
        worktree_config=config.worktree,
        teammate_mode=config.teammate_mode,
        enable_coordinator_mode=config.enable_coordinator_mode,
        driver_class=NoAltScreenDriver,
        sandbox_config=config.sandbox,
        memory_retrieval_config=config.memory_retrieval,
        execution_config=config.execution,
        mcp_call_timeout_seconds=config.mcp_call_timeout_seconds,
        fast_model=config.fast_model,
    )
    app.run()


async def _run_prompt(config, permission_mode, hook_engine, prompt: str, output_format: str = "text") -> None:
    from mewcode.jobs import JobManager
    from mewcode.jobs.runtime import build_execution_policy, close_runner
    import uuid
    manager = JobManager(os.getcwd(), uuid.uuid4().hex,
                         resource_policy=build_execution_policy(getattr(config, "execution", None)))
    try:
        await _run_prompt_body(config, permission_mode, hook_engine, prompt, output_format, manager)
    finally:
        await close_runner(manager, hook_engine)


async def _run_prompt_body(config, permission_mode, hook_engine, prompt, output_format, manager) -> None:
    from mewcode.agent import (
        CompactNotification,
        ErrorEvent,
        LoopComplete,
        PermissionRequest,
        headless_permission_response,
        RetryEvent,
        StreamText,
        ThinkingText,
        ToolResultEvent,
        ToolUseEvent,
        TurnComplete,
        UsageEvent,
    )
    from mewcode.client import resolve_context_window
    from mewcode.conversation import ConversationManager
    from mewcode.runtime import AgentSessionRuntime, RuntimeOptions

    is_json = output_format == "stream-json"

    def emit_json(obj: dict) -> None:
        """输出一行 NDJSON 到 stdout"""
        print(json.dumps(obj, ensure_ascii=False), flush=True)

    provider = config.providers[0]
    # 第 2 层：尽力从 provider 自动拉取模型的 context window（缓存在 provider 上）。
    await resolve_context_window(provider)
    work_dir = os.getcwd()

    runtime = AgentSessionRuntime.build(
        RuntimeOptions(
            work_dir=work_dir,
            providers=config.providers,
            primary_provider_index=0,
            fast_model=config.fast_model,
            permission_mode=permission_mode,
            sandbox_config=config.sandbox,
            execution_config=config.execution,
            worktree_config=config.worktree,
            memory_retrieval_config=config.memory_retrieval,
            hook_engine=hook_engine,
            job_manager=manager,
            enable_memory=True,
            enable_decision_log=True,
            enable_skills=True,
            enable_file_history=True,
            enable_agents_and_teams=True,
            enable_fork=config.enable_fork,
            enable_verification_agent=config.enable_verification_agent,
            enable_coordinator_mode=config.enable_coordinator_mode,
            apply_coordinator_immediately=False,
            teammate_mode="in-process",
            is_interactive=False,
            mcp_servers=config.mcp_servers,
            mcp_call_timeout_seconds=config.mcp_call_timeout_seconds,
        )
    )
    if runtime.sandbox_error:
        print(
            f"OS sandbox unavailable; protected commands will be blocked: {runtime.sandbox_error}",
            file=sys.stderr,
        )

    agent = runtime.agent
    task_manager = runtime.task_manager
    team_manager = runtime.team_manager

    try:
        await runtime.start_background_services()
        _, mcp_errors = await runtime.connect_mcp()
        for err in mcp_errors:
            print(f"MCP warning: {err}", file=sys.stderr)

        # coordinator 模式由配置决定，等 MCP 工具注册完再收窄工具集
        runtime.apply_coordinator_mode_if_enabled()

        def drain_notifications() -> list[str]:
            notes: list[str] = []
            for t in task_manager.poll_completed():
                notes.append(
                    f"<task-notification>\n<task_id>{t.id}</task_id>\n"
                    f"<status>{t.status}</status>\n<result>{t.result}</result>\n"
                    f"</task-notification>"
                )
            notes.extend(team_manager.drain_lead_mailbox())
            return notes

        def drain_mailbox_only() -> list[str]:
            return team_manager.drain_lead_mailbox()

        agent.notification_fn = drain_mailbox_only

        # 使用事件驱动的 agent.run()，支持 text 和 stream-json 两种输出格式
        conv = ConversationManager()
        conv.add_user_message(prompt)

        start = time.monotonic()
        text_buf = ""
        total_input = 0
        total_output = 0
        tool_calls: list[dict] = []
        tool_call_indices: dict[str, int] = {}

        async for event in agent.run(conv):
            if isinstance(event, StreamText):
                text_buf += event.text
                if is_json:
                    emit_json({"type": "assistant", "text": event.text})

            elif isinstance(event, ThinkingText):
                if is_json:
                    emit_json({"type": "thinking", "text": event.text})

            elif isinstance(event, ToolUseEvent):
                tool_call_indices[event.tool_id] = len(tool_calls)
                tool_calls.append({"name": event.tool_name, "is_error": False})
                if is_json:
                    emit_json({
                        "type": "tool_use",
                        "tool_name": event.tool_name,
                        "tool_id": event.tool_id,
                        "args": event.arguments,
                    })

            elif isinstance(event, ToolResultEvent):
                # 并发结果可能乱序完成，始终按原始 tool_id 回填。
                call_index = tool_call_indices.get(event.tool_id)
                if call_index is not None:
                    tool_calls[call_index]["is_error"] = event.is_error
                if is_json:
                    emit_json({
                        "type": "tool_result",
                        "tool_name": event.tool_name,
                        "tool_id": event.tool_id,
                        "output": event.output,
                        "is_error": event.is_error,
                        "outcome": event.outcome.value,
                        "error_code": event.error_code.value if event.error_code else None,
                        "elapsed": round(event.elapsed, 3),
                    })

            elif isinstance(event, UsageEvent):
                total_input = event.input_tokens
                total_output = event.output_tokens
                if is_json:
                    emit_json({
                        "type": "usage",
                        "input_tokens": event.input_tokens,
                        "output_tokens": event.output_tokens,
                    })

            elif isinstance(event, TurnComplete):
                if is_json:
                    emit_json({"type": "turn_complete", "turn": event.turn})

            elif isinstance(event, LoopComplete):
                # 最终结果：stream-json 输出 result 行，text 模式直接打印文本
                elapsed_ms = int((time.monotonic() - start) * 1000)
                if is_json:
                    emit_json({
                        "type": "result",
                        "result": text_buf,
                        "duration_ms": elapsed_ms,
                        "num_turns": event.total_turns,
                        "tool_calls": tool_calls,
                        "usage": {
                            "input_tokens": total_input,
                            "output_tokens": total_output,
                        },
                        "stop_reason": "end_turn",
                    })
                else:
                    print(text_buf, end="", flush=True)
                break

            elif isinstance(event, ErrorEvent):
                if is_json:
                    emit_json({"type": "error", "message": event.message})
                else:
                    print(f"Error: {event.message}", file=sys.stderr, flush=True)

            elif isinstance(event, CompactNotification):
                if is_json:
                    emit_json({"type": "compact", "message": event.message})

            elif isinstance(event, RetryEvent):
                if is_json:
                    emit_json({"type": "retry", "reason": event.reason})

            elif isinstance(event, PermissionRequest):
                # Non-interactive mode must never approve a duplicate-risk retry.
                event.future.set_result(headless_permission_response(event.kind))

        # 如果有 team 在运行，轮询等待 teammate 完成
        if not team_manager._teams:
            return

        for i in range(90):
            await asyncio.sleep(2)
            running = {k: not t.done() for k, t in task_manager._async_tasks.items()}
            completed_ids = [t.id for t in task_manager._tasks.values() if t.status != "running"]
            print(f"[poll {i}] running={running} completed={completed_ids} teams={list(team_manager._teams.keys())} queue_size={task_manager._notify_queue.qsize()}", file=sys.stderr, flush=True)
            notes = drain_notifications()
            if not notes:
                has_running = any(v for v in running.values())
                if not has_running:
                    print(f"[poll {i}] no running tasks, breaking", file=sys.stderr, flush=True)
                    break
                continue
            for note in notes:
                conv.add_system_reminder(note)
            # 后续 team 轮询仍用 run_to_completion，避免重复事件循环
            last_result = await agent.run_to_completion(
                "Teammate notifications received. Process them and continue.", conv
            )
            if is_json:
                emit_json({"type": "assistant", "text": last_result})
            else:
                print(last_result, flush=True)
    finally:
        await runtime.aclose()


def _parse_teammate_flags(args: list[str]) -> tuple[str, str, str, bool] | None:
    """从 CLI 参数里解析队友 worker 模式。

    仅当首个参数是 --teammate 时返回 (team_name, agent_name, agent_id, plan_mode)，
    表示 worker 模式；否则返回 None，调用方应启动正常 TUI。
    格式对齐 build_teammate_cli 的产出：

        --teammate --team-name <t> --agent-name <n> [--agent-id <id>] [--plan-mode]

    agent_id 缺省时回退为空串，_run_teammate 会退化为按名字消费（兼容旧命令）。
    """
    if not args or args[0] != "--teammate":
        return None
    team_name = ""
    agent_name = ""
    agent_id = ""
    plan_mode = False
    i = 1
    while i < len(args):
        if args[i] == "--team-name" and i + 1 < len(args):
            team_name = args[i + 1]
            i += 2
            continue
        if args[i] == "--agent-name" and i + 1 < len(args):
            agent_name = args[i + 1]
            i += 2
            continue
        if args[i] == "--agent-id" and i + 1 < len(args):
            agent_id = args[i + 1]
            i += 2
            continue
        if args[i] == "--plan-mode":
            plan_mode = True
            i += 1
            continue
        i += 1
    return team_name, agent_name, agent_id, plan_mode


async def _build_teammate_registry(
    work_dir: str,
    protocol: str,
    team_manager: "TeamManager",
    team_name: str,
    agent_name: str,
    mcp_servers: list,
    base_url: str = "",
    context_window: int = 0,
    mcp_call_timeout_seconds: float | None = None,
    agent_id: str = "",
    definition: Any = None,
    hook_engine: Any = None,
):
    """组装队友工具集。

    文件与命令工具、工具检索、Skill、MCP 扩展，再加上团队协作工具
    （按 agent_id 身份发消息，以及读写团队共享任务板）。任务板按团队名解析到同一份
    tasks.json，所以队友之间看到的是同一张表。

    Agent / TeamCreate / TeamDelete / EnterWorktree / ExitWorktree 不在其中：
    调用树到队友为止，团队管理归 Lead，且队友已在专属 worktree 中不套娃。
    """
    from mewcode.mcp import MCPManager
    from mewcode.tools import ToolRegistry, create_default_registry
    from mewcode.tools.impl.tool_search import ToolSearchTool
    from mewcode.tools.mcp_call import McpCallTool
    from mewcode.tools.install_skill import InstallSkillTool
    from mewcode.tools.load_skill import LoadSkill
    from mewcode.tools.send_message import SendMessageTool
    from mewcode.tools.synthetic_output import SyntheticOutputTool
    from mewcode.tools.task_create import TaskCreateTool
    from mewcode.tools.task_get import TaskGetTool
    from mewcode.tools.task_list import TaskListTool
    from mewcode.tools.task_update import TaskUpdateTool

    registry = create_default_registry()
    registry.register(ToolSearchTool(registry, protocol=protocol))
    registry.register(McpCallTool(registry))
    registry.register(SyntheticOutputTool())

    # 未注入执行器，声明 fork 模式的 skill 会退回 inline 执行
    registry.register(LoadSkill())
    registry.register(InstallSkillTool())

    # 应用 AgentDef 的工具黑白名单限制（例如只读 Verification 专家禁止 EditFile/WriteFile）
    if definition is not None:
        from mewcode.agents.tool_filter import TEAMMATE_COORDINATION_TOOLS

        all_tools = {t.name: t for t in registry.list_tools()}
        if definition.disallowed_tools:
            for name in definition.disallowed_tools:
                all_tools.pop(name, None)
        if definition.tools:
            allowed_set = set(definition.tools) | TEAMMATE_COORDINATION_TOOLS
            all_tools = {n: t for n, t in all_tools.items() if n in allowed_set}
        filtered_reg = ToolRegistry()
        for t in all_tools.values():
            filtered_reg.register(t)
        registry = filtered_reg

    sender_id = agent_id or agent_name
    registry.register(SendMessageTool(
        team_manager=team_manager,
        team_name=team_name,
        from_agent_id=sender_id,
        from_agent_name=agent_name,
    ))
    registry.register(TaskCreateTool(team_manager, team_name, agent_name))
    registry.register(TaskGetTool(team_manager, team_name))
    registry.register(TaskListTool(team_manager, team_name))
    registry.register(TaskUpdateTool(
        team_manager, team_name, hook_engine=hook_engine, agent_name=agent_name
    ))

    if mcp_servers:
        try:
            from mewcode.mcp.loading_strategy import decide_and_apply

            manager = MCPManager(mcp_call_timeout_seconds)
            manager.load_configs(mcp_servers)
            result = await manager.register_all_tools(registry)
            for err in result.errors:
                print(f"MCP warning: {err}", file=sys.stderr)
            # 工具都在位了才算得准 schema 总量跟上下文窗口的比例
            decide_and_apply(
                registry, base_url=base_url, context_window=context_window
            )
        except Exception as e:  # MCP 连不上不应该拖垮队友进程
            print(f"MCP setup failed: {e}", file=sys.stderr)

    # 窗格 worker 进程 CWD 已是 worktree，这里再绑一道 work_dir 是双保险：
    # 文件工具相对路径与 Bash cwd 不再依赖进程 CWD 不被别的逻辑挪走（F3）。
    from mewcode.agents.tool_filter import clone_tools_for_workdir

    return clone_tools_for_workdir(registry, work_dir)


async def _run_teammate(
    team_name: str, agent_name: str, agent_id: str = "", plan_mode: bool = False
) -> None:
    from mewcode.jobs import JobManager
    from mewcode.jobs.runtime import build_execution_policy, close_runner
    import uuid
    try:
        config = load_config()
    except ConfigError as e:
        print(f"Error loading config: {e}", file=sys.stderr)
        sys.exit(1)
    manager = JobManager(os.getcwd(), uuid.uuid4().hex,
                         resource_policy=build_execution_policy(config.execution))
    try:
        await _run_teammate_body(team_name, agent_name, agent_id, plan_mode, manager, config)
    finally:
        await close_runner(manager)


async def _run_teammate_body(team_name, agent_name, agent_id, plan_mode, manager, config) -> None:
    """把本进程作为已有团队的队友 worker 启动。

    流程：加载 config → 建 LLM client → 建工具集（含 SendMessage）→ 定位团队邮箱
    （lead 已在磁盘上创建）→ 建子 agent → 跑队友主循环，
    首个任务由 lead 在 spawn 前写进邮箱（agent_id 键）、worker 首次空闲轮询取出。
    """
    from mewcode.agent import Agent
    from mewcode.client import (
        create_client,
        create_fast_client,
        create_resilient_client,
        resolve_context_window,
    )
    from mewcode.decisionlog import DecisionLogStore
    from mewcode.memory.instructions import load_instructions
    from mewcode.permissions import PermissionMode
    from mewcode.runtime import build_permission_checker
    from mewcode.teams.manager import TeamManager
    from mewcode.teams.spawn_inprocess import spawn_inprocess_teammate
    from mewcode.tools.agent_tool import TEAMMATE_ADDENDUM
    from mewcode.tools.list_decisions import ListDecisions
    from mewcode.tools.record_decision import RecordDecision

    # worker 无 TUI，日志走 stderr，供 tmux/iTerm2 窗格直接显示
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, force=True)

    if not team_name or not agent_name:
        print("--teammate requires --team-name and --agent-name", file=sys.stderr)
        sys.exit(1)

    # 收件箱键统一为 agent_id（lead 侧 SendMessage 按它投递）。
    # 旧命令没带 --agent-id 时退化为按名字消费，并明确告警。
    inbox_key = agent_id or agent_name
    if not agent_id:
        print(
            f"[teammate {team_name}/{agent_name}] WARNING: no --agent-id, "
            f"falling back to name-keyed inbox; lead follow-ups may not arrive",
            file=sys.stderr,
        )

    if not config.providers:
        print("No providers configured", file=sys.stderr)
        sys.exit(1)

    provider = config.providers[0]
    client = create_resilient_client(config.providers, primary_index=0)
    fast_client = create_fast_client(provider, global_fast_model=config.fast_model)
    await resolve_context_window(provider)

    work_dir = os.getcwd()

    # 团队目录由 lead 在磁盘上建好，worker 按团队名加载团队与邮箱
    team_manager = TeamManager()
    team = team_manager.get_team(team_name)
    if team is None:
        print(f"Team '{team_name}' not found", file=sys.stderr)
        sys.exit(1)
    mailbox = team_manager.get_mailbox(team_name)
    if mailbox is None:
        print(f"Mailbox for team '{team_name}' not found", file=sys.stderr)
        sys.exit(1)

    # 项目/本地配置与规则按 lead 主仓库定位（F7）：.mewcode 被 gitignore，
    # worktree 里没有 hooks/permissions/agents 配置，统一从主仓库读取。
    rules_root = team.lead_work_dir
    if not rules_root:
        rules_root = work_dir
        print(
            f"[teammate {team_name}/{agent_name}] WARNING: team config has no "
            f"leadWorkDir; project permission rules fall back to worktree "
            f"(project deny rules may not apply)",
            file=sys.stderr,
        )

    # 从 config.json 成员表还原角色定义（agent_type）与模型覆盖（model）
    member = team.get_member(agent_name)
    definition = None
    if member is not None and member.agent_type and member.agent_type != "teammate":
        from mewcode.agents.loader import AgentLoader

        loader = AgentLoader(rules_root)
        loader.load_all()
        definition = loader.get(member.agent_type)

    if member is not None and member.model and member.model != "inherit":
        from mewcode.config import ProviderConfig

        model_map = {
            "haiku": "claude-haiku-4-5-20251001",
            "sonnet": "claude-sonnet-4-6-20250514",
            "opus": "claude-opus-4-6-20250514",
        }
        override_id = model_map.get(member.model, member.model)
        if override_id != provider.model:
            override_cfg = ProviderConfig(
                name=f"teammate-{member.model}",
                protocol=provider.protocol,
                base_url=provider.base_url,
                model=override_id,
                api_key=provider.api_key,
                context_window=provider.context_window,
            )
            try:
                client = create_client(override_cfg)
            except Exception as exc:
                print(f"Model override '{override_id}' failed, using default: {exc}", file=sys.stderr)

    # 加载 HookEngine，确保窗格队友也受 teammate_idle / task_completed 质量门禁约束
    hook_engine = None
    try:
        from mewcode.hooks import HookEngine, load_hooks

        hooks = load_hooks(rules_root)
        if hooks:
            hook_engine = HookEngine(hooks=hooks, job_manager=manager)
    except Exception as exc:
        print(f"Hooks load failed for teammate: {exc}", file=sys.stderr)

    registry = await _build_teammate_registry(
        work_dir=work_dir,
        protocol=provider.protocol,
        team_manager=team_manager,
        team_name=team_name,
        agent_name=agent_name,
        mcp_servers=config.mcp_servers,
        base_url=provider.base_url,
        context_window=provider.get_context_window(),
        mcp_call_timeout_seconds=config.mcp_call_timeout_seconds,
        agent_id=inbox_key,
        definition=definition,
        hook_engine=hook_engine,
    )

    checker = build_permission_checker(
        work_dir,
        mode=PermissionMode.PLAN if plan_mode else PermissionMode.BYPASS,
        rules_root=rules_root,
        sandbox_deny=True,
    )

    decision_store = DecisionLogStore(work_dir, inbox_key)
    registry.register(RecordDecision(decision_store))
    registry.register(ListDecisions(decision_store))

    role_prompt = (definition.system_prompt + "\n\n") if definition and definition.system_prompt else ""
    agent = Agent(
        client=client,
        registry=registry,
        protocol=provider.protocol,
        work_dir=work_dir,
        permission_checker=checker,
        context_window=provider.get_context_window(),
        # 窗格队友同样需要"必须用 SendMessage 汇报"的约束，否则它只写文本就以为交付了
        instructions_content=role_prompt + load_instructions(work_dir) + TEAMMATE_ADDENDUM,
        hook_engine=hook_engine,
        fast_client=fast_client,
    )
    agent.decision_store = decision_store
    if agent_id:
        agent.agent_id = agent_id
    from mewcode.jobs.runtime import attach_runner, configure_os_sandbox
    attach_runner(agent, manager)
    sandbox_error = configure_os_sandbox(agent, config.sandbox)
    if sandbox_error:
        print(f"OS sandbox unavailable; protected commands will be blocked: {sandbox_error}", file=sys.stderr)
    from mewcode.jobs.runtime import observe_runner
    observe_runner(manager, provider)

    # 不传初始 prompt：lead 已把首个任务写进邮箱（agent_id 键），主循环首次轮询即可取到，
    # 避免重复注入一条 user 消息。
    print(f"[teammate {team_name}/{agent_name}] booted, awaiting tasks (inbox={inbox_key})", file=sys.stderr)
    handle = spawn_inprocess_teammate(
        agent=agent,
        prompt="",
        name=agent_name,
        team_name=team_name,
        mailbox=mailbox,
        # 外部 worker 把 idle 通知写到 lead 实际读取的键，保证回传对得上
        lead_key=team.lead_agent_id,
        inbox_key=inbox_key,
    )
    try:
        await handle.task
    except (KeyboardInterrupt, asyncio.CancelledError):
        handle.cancel()


if __name__ == "__main__":
    main()

