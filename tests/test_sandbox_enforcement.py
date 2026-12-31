"""Permission and launch must agree on whether OS isolation is available."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_execution_lifecycle import py

from mewcode.config import MemoryRetrievalConfig, SandboxAppConfig
from mewcode.jobs import JobManager
from mewcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from mewcode.sandbox import (
    SandboxConfig,
    SandboxUnavailableError,
    default_sandbox_config,
)
from mewcode.tools.bash import Bash, Params


class Backend:
    def __init__(self, available=True, error=False):
        self.enabled = available
        self.error = error
        self.wrapped = []

    def available(self):
        if self.error:
            raise OSError("probe failed")
        return self.enabled

    def wrap(self, command, config):
        self.wrapped.append(command)
        # A fake wrapper is sufficient to check wiring. It does not prove OS
        # file/network isolation on the test host.
        return py("print('wrapped-only')")


def checker(tmp_path, auto_allow=True):
    return PermissionChecker(
        DangerousCommandDetector(), PathSandbox(str(tmp_path)),
        RuleEngine(user_rules_path=tmp_path / "user.yaml",
                   project_rules_path=tmp_path / "project.yaml",
                   local_rules_path=tmp_path / "local.yaml"),
        sandbox_enabled=auto_allow,
    )


def command_context(tool, policy):
    messages = []
    return SimpleNamespace(
        agent=SimpleNamespace(permission_checker=policy, work_dir=".",
                              registry=SimpleNamespace(get=lambda name: tool)),
        ui=SimpleNamespace(add_system_message=messages.append, refresh_status=lambda: None),
    ), messages


def test_configuration_flag_alone_does_not_auto_allow(tmp_path):
    decision = checker(tmp_path).check(Bash(), {"command": "python -c \"print(1)\""})
    assert decision.effect == "ask"
    assert "OS 沙箱" not in decision.reason


@pytest.mark.parametrize("binding", ["missing_backend", "missing_config", "unavailable", "probe_error"])
def test_invalid_binding_denies_even_read_only_and_bypass(tmp_path, binding):
    tool = Bash()
    tool.sandbox = None if binding == "missing_backend" else Backend(
        available=binding != "unavailable", error=binding == "probe_error")
    tool.sandbox_config = None if binding == "missing_config" else SandboxConfig()
    policy = checker(tmp_path)
    policy.mode = PermissionMode.BYPASS
    assert policy.check(tool, {"command": "echo otherwise-safe"}).effect == "deny"


def test_auto_allow_only_applies_to_bound_bash(tmp_path):
    policy = checker(tmp_path)
    tool = Bash()
    tool.sandbox, tool.sandbox_config = Backend(), SandboxConfig()
    assert policy.check(tool, {"command": "go test ./..."}).reason == "OS 沙箱自动放行"
    other = SimpleNamespace(name="OtherCommand", category="command")
    assert policy.check(other, {"command": "go test ./..."}).effect == "ask"


def test_shared_runner_wiring_uses_one_sandbox_policy_for_each_entrypoint(tmp_path, monkeypatch):
    import mewcode.jobs.runtime as runtime

    tool = Bash()
    policy = checker(tmp_path, auto_allow=False)
    agent = SimpleNamespace(
        registry=SimpleNamespace(get=lambda name: tool),
        permission_checker=policy,
        work_dir=str(tmp_path),
    )
    backend = Backend()
    monkeypatch.setattr("mewcode.sandbox.create_sandbox", lambda: backend)
    error = runtime.configure_os_sandbox(
        agent, SandboxAppConfig(enabled=True, auto_allow=True, network_enabled=True)
    )
    assert error is None
    assert tool.sandbox is backend
    assert tool.sandbox_config.network_enabled
    assert str(tmp_path) in tool.sandbox_config.allow_write
    assert tool.sandbox_config.deny_write
    assert str(tmp_path / ".env") in tool.sandbox_config.deny_paths
    assert policy.sandbox_enabled


def test_default_policy_denies_dotenv_and_agent_policy_files_but_not_templates(tmp_path):
    (tmp_path / ".env.staging").write_text("SYNTHETIC=secret", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SYNTHETIC=placeholder", encoding="utf-8")

    config = default_sandbox_config(str(tmp_path))

    assert str(tmp_path / ".env") in config.deny_paths
    assert str(tmp_path / ".env.staging") in config.deny_paths
    assert str(tmp_path / ".env.example") not in config.deny_paths
    assert str(tmp_path / ".mewcode" / "config.yaml") in config.deny_paths
    assert str(tmp_path / ".mewcode" / "permissions.local.yaml") in config.deny_paths


def test_platform_profiles_translate_fully_denied_paths(tmp_path):
    from mewcode.sandbox.bwrap import BwrapSandbox
    from mewcode.sandbox.seatbelt import _build_profile

    secret = tmp_path / ".env"
    secret.write_text("SYNTHETIC=secret", encoding="utf-8")
    config = SandboxConfig(allow_write=[str(tmp_path)], deny_paths=[str(secret)])

    profile = _build_profile(config)
    assert f'(deny file-read* (literal "{secret}"))' in profile
    assert f'(deny file-write* (literal "{secret}"))' in profile

    command = BwrapSandbox().wrap("cat .env", config)
    assert "--ro-bind /dev/null" in command
    assert str(secret) in command


def test_shared_runner_wiring_keeps_missing_backend_fail_closed(tmp_path, monkeypatch):
    import mewcode.sandbox as sandbox_module
    from mewcode.jobs.runtime import configure_os_sandbox

    tool = Bash()
    policy = checker(tmp_path)
    agent = SimpleNamespace(
        registry=SimpleNamespace(get=lambda name: tool),
        permission_checker=policy,
        work_dir=str(tmp_path),
    )
    monkeypatch.setattr(sandbox_module, "create_sandbox", lambda: None)
    error = configure_os_sandbox(agent, SandboxAppConfig(enabled=True, auto_allow=True))
    assert error and "missing" in error
    assert tool.sandbox is None and tool.sandbox_config is not None
    assert not policy.sandbox_enabled
    assert policy.check(tool, {"command": "echo must-not-run"}).effect == "deny"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["foreground", "background"])
@pytest.mark.parametrize("binding", ["missing_backend", "missing_config", "unavailable", "probe_error", "wrap_error"])
async def test_required_sandbox_never_falls_back_to_direct_spawn(tmp_path, monkeypatch, binding, mode):
    manager = JobManager(str(tmp_path), "sandbox-check")
    backend = None if binding == "missing_backend" else Backend(
        available=binding != "unavailable", error=binding == "probe_error")
    config = None if binding == "missing_config" else SandboxConfig()
    if binding == "wrap_error":
        def fail_wrap(*args):
            raise RuntimeError("wrapper failed")
        backend.wrap = fail_wrap

    async def forbidden_spawn(*args):
        pytest.fail("Unisolated workload must not be started")

    monkeypatch.setattr(manager, "_spawn", forbidden_spawn)
    try:
        expected = RuntimeError if binding == "wrap_error" else SandboxUnavailableError
        with pytest.raises(expected):
            await manager.start("untrusted-command", sandbox=backend, sandbox_config=config, mode=mode)
        assert not manager._jobs
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_backend_disappearing_after_permission_is_blocked_at_launch(tmp_path):
    tool = Bash()
    backend = Backend()
    tool.sandbox, tool.sandbox_config = backend, SandboxConfig()
    manager = tool.job_manager = JobManager(str(tmp_path), "sandbox-race")
    assert checker(tmp_path).check(tool, {"command": "go test ./..."}).effect == "allow"
    backend.enabled = False
    try:
        result = await tool.execute(Params(command="untrusted-command"))
        assert result.is_error and "unavailable" in result.output
        assert not manager._jobs
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_available_backend_wraps_command_and_explicit_off_restores_normal_mode(tmp_path):
    from mewcode.commands.handlers.sandbox import _disable_sandbox

    tool = Bash()
    backend = Backend()
    tool.sandbox, tool.sandbox_config = backend, SandboxConfig()
    manager = tool.job_manager = JobManager(str(tmp_path), "sandbox-wrapper")
    policy = checker(tmp_path)
    try:
        result = await tool.execute(Params(command="original-must-not-execute"))
        assert not result.is_error and "wrapped-only" in result.output
        assert backend.wrapped == ["original-must-not-execute"]
        ctx, _ = command_context(tool, policy)
        _disable_sandbox(ctx)
        assert tool.sandbox is None and tool.sandbox_config is None
        assert policy.check(tool, {"command": "go test ./..."}).effect == "ask"
        result = await tool.execute(Params(command=py("print('normal-mode')")))
        assert not result.is_error and "normal-mode" in result.output
    finally:
        await manager.cleanup_all()


@pytest.mark.parametrize("available,auto_allow", [(True, False), (True, True), (False, True)])
def test_status_distinguishes_isolation_from_automatic_permission(tmp_path, available, auto_allow):
    from mewcode.commands.handlers.sandbox import _show_status

    tool = Bash()
    tool.sandbox, tool.sandbox_config = Backend(available), SandboxConfig()
    ctx, messages = command_context(tool, checker(tmp_path, auto_allow))
    _show_status(ctx)
    assert f"OS 沙箱: {'已启用' if available else '不可用'}" in messages[0]
    assert f"自动放行: {'是' if available and auto_allow else '否'}" in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_mode", ["missing", "unavailable", "probe_error", "available", "disabled"])
async def test_real_tui_bootstrap_never_trusts_configuration_alone(tmp_path, monkeypatch, backend_mode):
    from test_agent import MockLLMClient
    from test_execution_integration import provider

    import mewcode.app as app_module
    import mewcode.sandbox as sandbox_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_module, "create_client", lambda *args: MockLLMClient([]))
    monkeypatch.setattr(app_module.MewCodeApp, "_init_memory_retriever", lambda *args: None)
    backend = None if backend_mode == "missing" else Backend(
        available=backend_mode != "unavailable", error=backend_mode == "probe_error")
    monkeypatch.setattr(sandbox_module, "create_sandbox", lambda: backend)
    app = app_module.MewCodeApp(
        [provider()], sandbox_config=SandboxAppConfig(enabled=backend_mode != "disabled", auto_allow=True),
        memory_retrieval_config=MemoryRetrievalConfig(enabled=False),
    )
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            tool = app.registry.get("Bash")
            policy = app.agent.permission_checker
            decision = policy.check(tool, {"command": "go test ./..."})
            if backend_mode == "available":
                assert policy.sandbox_enabled and decision.effect == "allow"
                result = await tool.execute(Params(command="original-must-not-execute"))
                assert not result.is_error and "wrapped-only" in result.output
            elif backend_mode == "disabled":
                assert not policy.sandbox_enabled and decision.effect == "ask"
                assert tool.sandbox is None and tool.sandbox_config is None
            else:
                assert not policy.sandbox_enabled and decision.effect == "deny"
                result = await tool.execute(Params(command="original-must-not-execute"))
                assert result.is_error and not app.job_manager._jobs
            await app.action_handle_ctrl_c()
    finally:
        if app.recorder:
            await app.recorder.aclose()
