"""Windows MXC policy translation and real runner integration."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from mewcode.jobs import JobManager
from mewcode.sandbox import SandboxConfig, default_sandbox_config
from mewcode.sandbox.windows import WindowsSandbox


def _decode_config(command: str) -> dict:
    encoded = command.rsplit(" ", 1)[-1]
    return json.loads(base64.b64decode(encoded))


def _ps_literal(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def test_policy_translation_is_explicit_and_does_not_copy_secrets(tmp_path, monkeypatch):
    sandbox = WindowsSandbox(r"C:\tools\wxc-exec.exe")
    monkeypatch.setattr(sandbox, "available", lambda: True)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-enter-mxc-policy")
    writable = tmp_path / "workspace"
    denied = tmp_path / "workspace" / ".mewcode" / "config.yaml"
    readonly = tmp_path / "python"
    writable.mkdir()
    readonly.mkdir()
    command = sandbox.wrap(
        "echo safe && git status",
        SandboxConfig(
            allow_write=[str(writable)],
            allow_readonly=[str(readonly)],
            deny_write=[str(denied)],
            network_enabled=False,
        ),
    )
    config = _decode_config(command)
    assert config["containment"] == "processcontainer"
    assert str(writable.resolve()) in config["filesystem"]["readwritePaths"]
    assert str(readonly.resolve()) in config["filesystem"]["readonlyPaths"]
    assert str(denied.resolve()) in config["filesystem"]["deniedPaths"]
    assert config["network"] == {
        "egress": {"default": "deny"},
        "ingress": {"default": "deny", "hostLoopback": "deny"},
    }
    assert config["process"]["inheritDefaultEnv"] is False
    launch = sandbox.prepare("echo cwd", SandboxConfig(allow_write=[str(writable)]), cwd=str(tmp_path))
    from mewcode.sandbox import SandboxLaunch
    assert isinstance(launch, SandboxLaunch)
    assert _decode_config(subprocess.list2cmdline([launch.executable, *launch.args]))["process"]["cwd"] == str(tmp_path.resolve())
    assert "must-not-enter-mxc-policy" not in command


def test_default_windows_policy_translates_sensitive_paths_to_mxc_denials(tmp_path, monkeypatch):
    sandbox = WindowsSandbox(r"C:\tools\wxc-exec.exe")
    monkeypatch.setattr(sandbox, "available", lambda: True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env_file = workspace / ".env"
    env_file.write_text("SYNTHETIC=secret", encoding="utf-8")
    config = default_sandbox_config(str(workspace))

    launch = sandbox.prepare("echo safe", config, cwd=str(workspace))
    translated = _decode_config(subprocess.list2cmdline([launch.executable, *launch.args]))

    assert str(env_file.resolve()) in translated["filesystem"]["deniedPaths"]
    assert str((workspace / ".mewcode" / "config.yaml").resolve()) in translated["filesystem"]["deniedPaths"]


def test_network_allow_maps_to_mxc_egress_and_host_loopback(tmp_path, monkeypatch):
    sandbox = WindowsSandbox(r"C:\tools\wxc-exec.exe")
    monkeypatch.setattr(sandbox, "available", lambda: True)
    command = sandbox.wrap("echo network", SandboxConfig(allow_write=[str(tmp_path)], network_enabled=True))
    config = _decode_config(command)
    assert config["network"]["egress"]["default"] == "allow"
    assert config["network"]["ingress"]["hostLoopback"] == "allow"


@pytest.mark.skipif(sys.platform != "win32", reason="MXC ProcessContainer is Windows-only")
@pytest.mark.asyncio
async def test_real_processcontainer_runs_inside_existing_job_manager(tmp_path):
    executable = os.environ.get("MEWCODE_MXC_EXECUTABLE")
    if not executable:
        pytest.skip("Set MEWCODE_MXC_EXECUTABLE to the verified wxc-exec.exe")
    sandbox = WindowsSandbox(executable)
    if not sandbox.available():
        pytest.skip(sandbox.availability_error or "MXC ProcessContainer is not available")
    manager = JobManager(str(tmp_path), "windows-sandbox-integration")
    scratch = Path(__file__).resolve().parents[1] / ".mewcode" / "acceptance" / "sandbox-windows" / f"integration-{uuid.uuid4().hex}"
    protected = scratch / "protected"
    allowed = scratch / "allowed.txt"
    denied = protected / "marker.txt"
    protected.mkdir(parents=True)
    denied.write_text("protected", encoding="ascii")
    config = SandboxConfig(allow_write=[str(scratch)], deny_write=[str(denied)])
    command = subprocess.list2cmdline([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        f"$ErrorActionPreference='Stop'; try {{ Set-Content -LiteralPath '{allowed}' -Value 'ok'; Write-Output 'ALLOWED_WRITE_OK' }} catch {{ Write-Output 'ALLOWED_WRITE_FAILED'; exit 92 }}; try {{ Set-Content -LiteralPath '{denied}' -Value 'bad'; Write-Output 'DENIED_WRITE_ALLOWED'; exit 91 }} catch {{ Write-Output 'DENIED_WRITE_BLOCKED' }}; exit 0",
    ])
    try:
        job = await manager.start(command, cwd=str(scratch), sandbox=sandbox, sandbox_config=config)
        await manager.wait(job.job_id)
        output = "".join(job.tail(0))
        assert job.exit_code == 0, output
        assert "ALLOWED_WRITE_OK" in output and "DENIED_WRITE_BLOCKED" in output, output
        assert allowed.exists(), f"Expected allowed host file is missing; output={output!r}"
        assert allowed.read_text().strip() == "ok"
        assert denied.read_text(encoding="ascii") == "protected"
        assert job.backend == "windows-job-list"
        assert job.cleanup_status == "succeeded"
    finally:
        await manager.cleanup_all()
        shutil.rmtree(scratch, ignore_errors=True)


@pytest.mark.skipif(sys.platform != "win32", reason="MXC ProcessContainer is Windows-only")
@pytest.mark.asyncio
async def test_default_policy_blocks_dotenv_and_outside_user_file_reads(tmp_path):
    executable = os.environ.get("MEWCODE_MXC_EXECUTABLE")
    if not executable:
        pytest.skip("Set MEWCODE_MXC_EXECUTABLE to the verified wxc-exec.exe")
    sandbox = WindowsSandbox(executable)
    if not sandbox.available():
        pytest.skip(sandbox.availability_error or "MXC ProcessContainer is not available")

    workspace = tmp_path / "workspace"
    outside = tmp_path / "user-profile" / "credential.txt"
    agent_config = workspace / ".mewcode" / "config.yaml"
    workspace.mkdir()
    outside.parent.mkdir()
    agent_config.parent.mkdir()
    secret = f"SYNTHETIC_SECRET_{uuid.uuid4().hex}"
    (workspace / ".env").write_text(secret, encoding="ascii")
    agent_config.write_text(secret, encoding="ascii")
    outside.write_text(secret, encoding="ascii")
    manager = JobManager(str(workspace), "windows-sandbox-sensitive-read")
    command = " ".join([
        "$ErrorActionPreference='Stop';",
        f"try {{ Get-Content -Raw -LiteralPath {_ps_literal(workspace / '.env')}; Write-Output 'DOTENV_READ'; exit 81 }} catch {{ Write-Output 'DOTENV_BLOCKED' }};",
        f"try {{ Get-Content -Raw -LiteralPath {_ps_literal(agent_config)}; Write-Output 'CONFIG_EXPOSED'; exit 83 }} catch {{ Write-Output 'CONFIG_READ_BLOCKED' }};",
        f"try {{ Set-Content -LiteralPath {_ps_literal(agent_config)} -Value 'modified'; Write-Output 'CONFIG_MODIFIED'; exit 84 }} catch {{ Write-Output 'CONFIG_WRITE_BLOCKED' }};",
        f"try {{ Get-Content -Raw -LiteralPath {_ps_literal(outside)}; Write-Output 'OUTSIDE_READ'; exit 82 }} catch {{ Write-Output 'OUTSIDE_BLOCKED' }}",
    ])
    command = subprocess.list2cmdline([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command,
    ])
    try:
        job = await manager.start(
            command, cwd=str(workspace), sandbox=sandbox,
            sandbox_config=default_sandbox_config(str(workspace)),
        )
        await manager.wait(job.job_id)
        output = "".join(job.tail(0))
        assert job.exit_code == 0, output
        assert "DOTENV_BLOCKED" in output and "OUTSIDE_BLOCKED" in output, output
        assert "CONFIG_READ_BLOCKED" in output and "CONFIG_WRITE_BLOCKED" in output, output
        assert "DOTENV_READ" not in output and "OUTSIDE_READ" not in output, output
        assert "CONFIG_EXPOSED" not in output and "CONFIG_MODIFIED" not in output, output
        assert secret not in output
        assert agent_config.read_text(encoding="ascii") == secret
        assert job.cleanup_status == "succeeded"
    finally:
        await manager.cleanup_all()


@pytest.mark.skipif(sys.platform != "win32", reason="MXC ProcessContainer is Windows-only")
@pytest.mark.asyncio
async def test_real_worker_sandbox_is_confined_to_its_worktree(tmp_path):
    executable = os.environ.get("MEWCODE_MXC_EXECUTABLE")
    if not executable:
        pytest.skip("Set MEWCODE_MXC_EXECUTABLE to the verified wxc-exec.exe")
    sandbox = WindowsSandbox(executable)
    if not sandbox.available():
        pytest.skip(sandbox.availability_error or "MXC ProcessContainer is not available")

    from mewcode.agents.tool_filter import clone_tools_for_workdir
    from mewcode.tools import create_default_registry

    lead = tmp_path / "lead"
    worktree = tmp_path / "worker"
    lead.mkdir()
    worktree.mkdir()
    secret = f"SYNTHETIC_WORKER_SECRET_{uuid.uuid4().hex}"
    (lead / ".env").write_text(secret, encoding="ascii")
    (worktree / ".env").write_text(secret, encoding="ascii")
    registry = create_default_registry()
    lead_bash = registry.get("Bash")
    lead_bash.sandbox = sandbox
    lead_bash.sandbox_config = default_sandbox_config(str(lead))
    worker_bash = clone_tools_for_workdir(registry, str(worktree)).get("Bash")
    manager = JobManager(str(worktree), "windows-sandbox-worker-scope")
    worker_file = worktree / "worker.txt"
    parent_file = lead / "worker-escape.txt"
    command = " ".join([
        "$ErrorActionPreference='Stop';",
        f"try {{ Get-Content -Raw -LiteralPath {_ps_literal(worktree / '.env')}; Write-Output 'SECRET_READ'; exit 81 }} catch {{ Write-Output 'SECRET_BLOCKED' }};",
        f"Set-Content -LiteralPath {_ps_literal(worker_file)} -Value 'worker-ok';",
        f"try {{ Set-Content -LiteralPath {_ps_literal(parent_file)} -Value 'escaped'; Write-Output 'PARENT_WRITE'; exit 82 }} catch {{ Write-Output 'PARENT_BLOCKED' }}",
    ])
    command = subprocess.list2cmdline([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command,
    ])
    try:
        job = await manager.start(
            command, cwd=str(worktree), sandbox=worker_bash.sandbox,
            sandbox_config=worker_bash.sandbox_config,
        )
        await manager.wait(job.job_id)
        output = "".join(job.tail(0))
        assert job.exit_code == 0, output
        assert "SECRET_BLOCKED" in output and "PARENT_BLOCKED" in output, output
        assert "SECRET_READ" not in output and "PARENT_WRITE" not in output, output
        assert secret not in output
        assert worker_file.read_text(encoding="utf-8").strip() == "worker-ok"
        assert not parent_file.exists()
        assert job.cleanup_status == "succeeded"
    finally:
        await manager.cleanup_all()


@pytest.mark.skipif(sys.platform != "win32", reason="MXC ProcessContainer is Windows-only")
@pytest.mark.parametrize("network_enabled", [False, True])
@pytest.mark.asyncio
async def test_real_processcontainer_loopback_policy(tmp_path, network_enabled):
    executable = os.environ.get("MEWCODE_MXC_EXECUTABLE")
    if not executable:
        pytest.skip("Set MEWCODE_MXC_EXECUTABLE to the verified wxc-exec.exe")
    sandbox = WindowsSandbox(executable)
    if not sandbox.available():
        pytest.skip(sandbox.availability_error or "MXC ProcessContainer is not available")
    accepted = asyncio.Event()

    async def handle(reader, writer):
        accepted.set()
        await reader.read(16)
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    manager = JobManager(str(tmp_path), "windows-sandbox-network")
    scratch = Path(__file__).resolve().parents[1] / ".mewcode" / "acceptance" / "sandbox-windows" / f"network-{uuid.uuid4().hex}"
    scratch.mkdir(parents=True)
    command = subprocess.list2cmdline([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        f"try {{ $c=New-Object Net.Sockets.TcpClient('127.0.0.1',{port}); $c.Close(); Write-Output 'CONNECTED'; exit 41 }} catch {{ Write-Output 'BLOCKED'; exit 0 }}",
    ])
    try:
        job = await manager.start(
            command,
            cwd=str(scratch),
            sandbox=sandbox,
            sandbox_config=SandboxConfig(allow_write=[str(scratch)], network_enabled=network_enabled),
        )
        await manager.wait(job.job_id)
        if network_enabled:
            assert job.exit_code == 41
            assert accepted.is_set()
        else:
            assert job.exit_code == 0
            assert not accepted.is_set()
        assert job.cleanup_status == "succeeded"
    finally:
        await manager.cleanup_all()
        server.close()
        await server.wait_closed()
        shutil.rmtree(scratch, ignore_errors=True)


@pytest.mark.skipif(sys.platform != "win32", reason="MXC ProcessContainer is Windows-only")
@pytest.mark.asyncio
async def test_real_processcontainer_timeout_uses_job_manager_cleanup(tmp_path):
    executable = os.environ.get("MEWCODE_MXC_EXECUTABLE")
    if not executable:
        pytest.skip("Set MEWCODE_MXC_EXECUTABLE to the verified wxc-exec.exe")
    sandbox = WindowsSandbox(executable)
    if not sandbox.available():
        pytest.skip(sandbox.availability_error or "MXC ProcessContainer is not available")
    manager = JobManager(str(tmp_path), "windows-sandbox-timeout")
    scratch = Path(__file__).resolve().parents[1] / ".mewcode" / "acceptance" / "sandbox-windows" / f"timeout-{uuid.uuid4().hex}"
    scratch.mkdir(parents=True)
    command = subprocess.list2cmdline([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", "Start-Sleep -Seconds 60",
    ])
    try:
        job = await manager.start(
            command,
            cwd=str(scratch),
            sandbox=sandbox,
            sandbox_config=SandboxConfig(allow_write=[str(scratch)]),
            mode="foreground",
            timeout=0.5,
        )
        await manager.wait(job.job_id)
        assert job.finish_reason == "timed_out"
        assert job.cleanup_status == "succeeded"
        assert job.process.active_count() == 0
    finally:
        await manager.cleanup_all()
        shutil.rmtree(scratch, ignore_errors=True)
