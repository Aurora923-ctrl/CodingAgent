"""Small entrypoint wiring helpers, not a second execution registry."""
from __future__ import annotations

import asyncio
import platform
from typing import TYPE_CHECKING

from mewcode.jobs.manager import JobManager
from mewcode.jobs.models import ExecutionResourcePolicy

if TYPE_CHECKING:
    from mewcode.agent import Agent
    from mewcode.config import ExecutionAppConfig
    from mewcode.hooks.engine import HookEngine


def attach_runner(agent: Agent, manager: JobManager | None = None) -> JobManager:
    from mewcode.tools.bash_kill import BashKill
    from mewcode.tools.bash_output import BashOutput
    manager = manager or JobManager(agent.work_dir, agent.session_id)
    agent.job_manager = manager
    if not agent.session_id:
        agent.session_id = manager.session_id
    manager.register_owner(agent.agent_id, agent.parent_id)
    if agent.parent_id is None:
        manager.default_owner = agent.agent_id
    agent.registry.register(BashOutput(manager))
    agent.registry.register(BashKill(manager))
    bash = agent.registry.get("Bash")
    if bash:
        bash.job_manager = manager
        bash.cwd_provider = lambda: agent.work_dir
    if agent.hook_engine:
        agent.hook_engine.job_manager = manager
    return manager


def configure_os_sandbox(agent: Agent, config) -> str | None:
    """Bind the configured platform sandbox to this agent's existing Bash tool."""
    from mewcode.sandbox import (
        SandboxUnavailableError,
        create_sandbox,
        default_sandbox_config,
        require_available_sandbox,
    )
    bash = agent.registry.get("Bash")
    checker = agent.permission_checker
    if not config or not config.enabled:
        if bash:
            bash.sandbox = None
            bash.sandbox_config = None
        if checker:
            checker.sandbox_enabled = False
        return None
    sandbox = create_sandbox()
    sandbox_config = default_sandbox_config(agent.work_dir, config.network_enabled)
    if bash:
        bash.sandbox = sandbox
        bash.sandbox_config = sandbox_config
    try:
        require_available_sandbox(sandbox, sandbox_config)
    except SandboxUnavailableError as exc:
        if checker:
            checker.sandbox_enabled = False
        return str(exc)
    if checker:
        checker.sandbox_enabled = bool(bash and config.auto_allow)
    return None




def build_execution_policy(config: ExecutionAppConfig | None) -> ExecutionResourcePolicy:
    """Freeze validated application configuration at runner construction time."""
    if config is None:
        return ExecutionResourcePolicy()
    resource = config.resource_limits
    return ExecutionResourcePolicy(
        max_active=config.max_active,
        max_background=config.max_background,
        retained_completed=config.retained_completed,
        completed_tail_bytes=config.completed_tail_mib * 1024 * 1024,
        os_limits_enabled=resource.enabled,
        memory_bytes=resource.memory_mib * 1024 * 1024,
        active_processes=resource.active_processes,
        cpu_percent=resource.cpu_percent,
    )


def observe_runner(manager: JobManager, provider) -> None:
    """Reuse the existing JSONL trace exporter in non-TUI entrypoints."""
    from mewcode.observability import JsonlExporter, ObservationRecorder, Resource
    resource = Resource("0.2.0", platform.python_version(), platform.system(),
                        platform.version(), platform.machine(), provider.name,
                        provider.protocol, provider.model, manager.work_dir)
    recorder = ObservationRecorder(JsonlExporter(manager.session_id, manager.work_dir, resource))
    recorder.start(manager.session_id, resource)
    manager.on_execution = recorder.on_execution
    manager.on_admission = recorder.on_admission
    manager.observer = recorder


async def close_runner(manager: JobManager, hook_engine: HookEngine | None = None) -> dict[str, str]:
    # One overall deadline including async hook cancellation. Mark closed before
    # cancelling callbacks so they cannot submit a fresh workload during teardown.
    manager.begin_close()
    try:
        async with asyncio.timeout(manager.limits.close_seconds):
            if hook_engine:
                await hook_engine.close()
            result = await manager.cleanup_all()
    finally:
        observer = getattr(manager, "observer", None)
        if observer:
            await observer.aclose()
    failed = {key: value for key, value in result.items() if value != "succeeded"}
    if failed:
        raise RuntimeError(f"Execution cleanup incomplete: {failed}")
    return result
