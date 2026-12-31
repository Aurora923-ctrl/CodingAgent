"""Task admission, bounded history, and configuration contracts."""
from __future__ import annotations

import asyncio
import json
import shlex
import sys
from pathlib import Path

import pytest

from mewcode.config import load_config
from mewcode.jobs import JobManager
from mewcode.jobs.manager import ExecutionAdmissionError, ResourceSetupError
from mewcode.jobs.models import ExecutionResourcePolicy


def py(code: str) -> str:
    if sys.platform == "win32":
        return f'"{sys.executable}" -u -c "{code}"'
    return f"{shlex.quote(sys.executable)} -u -c {shlex.quote(code)}"


@pytest.mark.asyncio
async def test_concurrent_last_slot_is_admitted_once(tmp_path):
    manager = JobManager(
        str(tmp_path), "last-slot",
        resource_policy=ExecutionResourcePolicy(max_active=1, max_background=0),
    )
    try:
        results = await asyncio.gather(
            manager.start(py("import time; time.sleep(30)"), mode="foreground"),
            manager.start(py("import time; time.sleep(30)"), mode="foreground"),
            return_exceptions=True,
        )
        jobs = [result for result in results if not isinstance(result, Exception)]
        errors = [result for result in results if isinstance(result, Exception)]
        assert len(jobs) == len(errors) == 1
        assert isinstance(errors[0], ExecutionAdmissionError)
        assert errors[0].code == "execution_capacity_exhausted"
        assert errors[0].details["active"] == 1
        assert len(manager._jobs) == 1
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_background_limit_does_not_block_foreground(tmp_path):
    manager = JobManager(
        str(tmp_path), "background-limit",
        resource_policy=ExecutionResourcePolicy(max_active=3, max_background=1),
    )
    try:
        background = await manager.start(py("import time; time.sleep(30)"), mode="background")
        with pytest.raises(ExecutionAdmissionError) as error:
            await manager.start(py("pass"), mode="background")
        assert error.value.details == {"background": 1, "limit": 1, "mode": "background"}
        foreground = await manager.start(py("print('foreground')"), mode="foreground")
        await manager.wait(foreground)
        assert foreground.finish_reason == "exited"
        assert background.admission_state == "held"
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_admission_is_released_after_normal_completion_and_kill(tmp_path):
    manager = JobManager(
        str(tmp_path), "release",
        resource_policy=ExecutionResourcePolicy(max_active=1, max_background=0),
    )
    try:
        first = await manager.start(py("pass"), mode="foreground")
        await manager.wait(first)
        assert first.admission_state == "released"
        second = await manager.start(py("import time; time.sleep(30)"), mode="foreground")
        assert await manager.kill(second.job_id)
        assert second.admission_state == "released"
        third = await manager.start(py("print('reused')"), mode="foreground")
        await manager.wait(third)
        assert third.exit_code == 0
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_cleanup_failure_quarantines_and_degrades_manager(tmp_path, monkeypatch):
    manager = JobManager(
        str(tmp_path), "cleanup-failure",
        resource_policy=ExecutionResourcePolicy(max_active=2, max_background=1),
    )
    try:
        job = await manager.start(py("import time; time.sleep(30)"), mode="foreground")

        async def fail_cleanup():
            raise OSError("injected cleanup fault")

        if sys.platform == "win32":
            monkeypatch.setattr(job.process, "terminate_tree", fail_cleanup)
        else:
            from mewcode.jobs import process_group
            monkeypatch.setattr(process_group, "terminate_tree", lambda *a, **k: fail_cleanup())
        await manager.kill(job.job_id)
        assert job.cleanup_status == "failed"
        assert job.admission_state == "quarantined"
        with pytest.raises(ExecutionAdmissionError) as error:
            await manager.start(py("pass"), mode="foreground")
        assert error.value.code == "execution_manager_degraded"
        assert error.value.retryable is False
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_completed_tail_budget_evicts_old_output_but_wait_object_survives(tmp_path):
    manager = JobManager(
        str(tmp_path), "retention",
        resource_policy=ExecutionResourcePolicy(
            max_active=3, max_background=2, retained_completed=2, completed_tail_bytes=4,
        ),
    )
    try:
        first = await manager.start(py("print('abc')"), mode="foreground")
        await manager.wait(first)
        second = await manager.start(py("print('def')"), mode="foreground")
        await manager.wait(second)
        assert first.output_evicted and first.tail(0) == []
        assert second.tail(0) == ["def\n"]
        assert manager._jobs[first.job_id] is first
        assert sum(job.buffer_bytes for job in manager._jobs.values() if job.phase == "finished") <= 4
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_enabled_os_limits_fail_closed_on_unsupported_platform(tmp_path, monkeypatch):
    import mewcode.jobs.manager as manager_module
    monkeypatch.setattr(manager_module.sys, "platform", "linux")
    policy = ExecutionResourcePolicy(os_limits_enabled=True)
    manager = JobManager(str(tmp_path), "unsupported", resource_policy=policy)
    try:
        with pytest.raises(ResourceSetupError) as error:
            await manager.start(py("print('must-not-run')"), mode="foreground")
        assert error.value.code == "resource_setup_failed"
        job = next(iter(manager._jobs.values()))
        assert job.process is None and job.finish_reason == "start_failed"
        assert job.admission_state == "released"
    finally:
        await manager.cleanup_all()


def _config_text(execution: str) -> str:
    return (
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai-compat\n"
        "    base_url: https://invalid.example/v1\n"
        "    model: test\n"
        f"execution:\n{execution}"
    )


def test_execution_config_merges_only_explicit_leaf_values(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    (home / ".mewcode").mkdir(parents=True)
    (project / ".mewcode").mkdir(parents=True)
    (home / ".mewcode" / "config.yaml").write_text(
        _config_text("  max_active: 8\n  resource_limits:\n    enabled: true\n    memory_mib: 2048\n"),
        encoding="utf-8",
    )
    (project / ".mewcode" / "config.yaml").write_text(
        _config_text("  max_active: 4\n  resource_limits:\n    enabled: false\n"),
        encoding="utf-8",
    )
    (project / ".mewcode" / "config.local.yaml").write_text(
        _config_text("  resource_limits:\n    memory_mib: 1024\n"), encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.chdir(project)

    config = load_config()
    assert config.execution.max_active == 4
    assert config.execution.resource_limits.enabled is False
    assert config.execution.resource_limits.memory_mib == 1024
    assert config.execution.explicit_fields == frozenset({
        "max_active", "resource_limits.enabled", "resource_limits.memory_mib",
    })


@pytest.mark.parametrize("raw", [
    {"max_active": True},
    {"max_background": -1},
    {"max_active": 2, "max_background": 2},
    {"resource_limits": {"enabled": "yes"}},
    {"resource_limits": {"memory_mib": 64}},
    {"resource_limits": {"active_processes": 2}},
    {"resource_limits": {"cpu_percent": 101}},
    {"unknown": 1},
])
def test_execution_config_rejects_invalid_values(raw):
    from mewcode.validator import ConfigError, validate_execution
    with pytest.raises(ConfigError):
        validate_execution(raw)


def test_admission_error_is_a_fixed_json_contract():
    from mewcode.jobs.manager import execution_error_output
    error = ExecutionAdmissionError(
        "execution_capacity_exhausted", "full", details={"active": 4, "limit": 4, "mode": "foreground"}
    )
    payload = json.loads(execution_error_output(error))
    assert payload == {"error": {
        "code": "execution_capacity_exhausted", "message": "full", "retryable": True,
        "active": 4, "limit": 4, "mode": "foreground",
    }}
