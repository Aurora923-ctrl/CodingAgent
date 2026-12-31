"""Execution lifecycle acceptance: public contracts, ownership, faults, limits and races."""
from __future__ import annotations

import asyncio
import builtins
import shlex
import sys
import time

import pytest
import pytest_asyncio

from mewcode.jobs import JobManager
from mewcode.jobs.context import ExecutionContext, bind_context, current_context
from mewcode.jobs.models import ExecutionLimits, ExecutionResourcePolicy
from mewcode.jobs.runtime import close_runner
from mewcode.tools.bash import Bash, Params
from mewcode.tools.bash_output import BashOutput, BashOutputParams
from mewcode.tools.bash_kill import BashKill, BashKillParams
from mewcode.hooks import Hook, Action, HookContext, HookEngine
from mewcode.hooks.executors import execute_command


def py(code):
    return (f'"{sys.executable}" -u -c "{code}"' if sys.platform == "win32"
            else f"{shlex.quote(sys.executable)} -u -c {shlex.quote(code)}")


async def until(predicate, timeout=10):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(.01)


@pytest_asyncio.fixture
async def manager(tmp_path):
    manager = JobManager(str(tmp_path), "acceptance")
    yield manager
    await manager.cleanup_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 1, 7])
async def test_A01_A04_A06_foreground_background_contract(manager, exit_code):
    command = py(f"print('same-output'); raise SystemExit({exit_code})")
    fg = await manager.start(command, mode="foreground")
    bg = await manager.start(command)
    await manager.wait(fg.job_id)
    await manager.wait(bg.job_id)
    assert fg.exit_code == bg.exit_code == exit_code
    assert fg.tail(0) == bg.tail(0)
    assert manager.list_jobs() == [bg]
    assert fg.finish_reason == bg.finish_reason == "exited"
    assert fg.cleanup_status == bg.cleanup_status == "succeeded"
    bash = Bash()
    bash.job_manager = manager
    result = await bash.execute(Params(command=command))
    assert result.is_error is (exit_code != 0)
    assert result.outcome.value == ("failed" if exit_code else "succeeded")
    assert result.error_code.value == "execution_failed" if exit_code else result.error_code is None
    if exit_code:
        assert f"Exit code {exit_code}" in result.output


@pytest.mark.asyncio
async def test_A02_background_survives_cancel_turn(manager):
    context = ExecutionContext(manager.session_id, "lead", turn_id="first")
    with bind_context(context):
        job = await manager.start(py("import time; time.sleep(120)"))
    await manager.cancel_turn("lead", "first")
    assert job.process.returncode is None
    assert await manager.kill(job.job_id)
    assert job.cleanup_status == "succeeded"


@pytest.mark.asyncio
async def test_A03_shared_core_and_missing_runner(manager, monkeypatch):
    original = manager._spawn
    calls = []
    async def spawn(command, cwd):
        calls.append(command)
        return await original(command, cwd)
    monkeypatch.setattr(manager, "_spawn", spawn)
    bash = Bash()
    bash.job_manager = manager
    await bash.execute(Params(command="echo front"))
    await bash.execute(Params(command="echo back", run_in_background=True))
    result = await execute_command(Action(type="command", command="echo hook"), HookContext(), manager)
    assert result.success and len(calls) == 3
    assert {j.context.origin for j in manager._jobs.values()} == {"bash", "command_hook"}
    assert (await Bash().execute(Params(command="echo blocked"))).is_error
    assert not (await execute_command(Action(type="command", command="echo blocked"), HookContext())).success


@pytest.mark.asyncio
async def test_L01_L08_repeated_waiter_cancel(manager):
    job = await manager.start(py("import time; time.sleep(120)"), mode="foreground")
    waiter = asyncio.create_task(manager.wait(job.job_id))
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert job.finish_reason == "cancelled"
    assert job.cleanup_status == "succeeded"
    assert job.reader_task.done() and job.pump_task.done()
    assert job.process.returncode is not None


@pytest.mark.asyncio
async def test_L02_timeout(manager):
    job = await manager.start(py("import time; time.sleep(120)"), mode="foreground", timeout=.1)
    await manager.wait(job.job_id)
    assert job.finish_reason == "timed_out"
    assert job.cleanup_status == "succeeded"
    assert job.cleanup_elapsed < manager.limits.cleanup_seconds


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_start", [False, True])
@pytest.mark.parametrize("iteration", range(20))
async def test_L05_O06_start_close_race(manager, monkeypatch, cancel_start, iteration):
    entered, release = asyncio.Event(), asyncio.Event()
    original = manager._spawn
    async def spawn(command, cwd):
        entered.set()
        await release.wait()
        return await original(command, cwd)
    monkeypatch.setattr(manager, "_spawn", spawn)
    start = asyncio.create_task(manager.start(py("import time; time.sleep(120)")))
    await entered.wait()
    assert next(iter(manager._jobs.values())).phase == "starting"
    if cancel_start:
        start.cancel()
    closing = asyncio.create_task(manager.cleanup_all(delete_logs=False))
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="closed"):
        await manager.start("echo late")
    release.set()
    await asyncio.gather(start, return_exceptions=True)
    await closing
    job = next(iter(manager._jobs.values()))
    assert job.cleanup_status == "succeeded" and job.phase == "finished"
    assert job.process.returncode is not None


@pytest.mark.asyncio
async def test_L05_start_failure(manager, monkeypatch):
    async def fail(*args):
        raise OSError("injected managed creation failure")
    monkeypatch.setattr(manager, "_spawn", fail)
    with pytest.raises(OSError):
        await manager.start("echo must-not-run")
    job = next(iter(manager._jobs.values()))
    assert job.phase == "finished" and job.finish_reason == "start_failed"
    assert job.cleanup_status == "succeeded" and job.process is None


@pytest.mark.asyncio
@pytest.mark.parametrize("iteration", range(20))
async def test_L07_deterministic_finish_cancel_races(manager, iteration):
    job = await manager.start(py("pass"))
    await manager.wait(job.job_id)
    assert not await manager.kill(job.job_id)
    assert job.finish_reason == "exited"
    running = await manager.start(py("import time; time.sleep(120)"))
    a, b = await asyncio.gather(manager.kill(running.job_id), manager.kill(running.job_id))
    assert a and not b
    assert running.finish_reason == "killed" and running.cleanup_status == "succeeded"


@pytest.mark.asyncio
async def test_L09_concurrent_close_budget(manager):
    pressure_manager = JobManager(
        manager.work_dir, "close-pressure",
        resource_policy=ExecutionResourcePolicy(max_active=9, max_background=8),
    )
    jobs = await asyncio.gather(*(pressure_manager.start(py("import time; time.sleep(120)")) for _ in range(8)))
    started = time.monotonic()
    results = await pressure_manager.cleanup_all(delete_logs=False)
    assert time.monotonic() - started < pressure_manager.limits.close_seconds
    assert all(value == "succeeded" for value in results.values())
    assert all(j.reader_task.done() and j.process.returncode is not None for j in jobs)


@pytest.mark.asyncio
async def test_L10_cleanup_error_preserves_exit(manager, monkeypatch):
    job = await manager.start(py("import time; time.sleep(.1); raise SystemExit(7)"))
    async def fail():
        raise OSError("injected cleanup fault")
    if sys.platform == "win32":
        monkeypatch.setattr(job.process, "terminate_tree", fail)
    else:
        from mewcode.jobs import process_group
        monkeypatch.setattr(process_group, "terminate_tree", lambda *a, **k: fail())
    await manager.wait(job.job_id)
    assert job.finish_reason == "exited" and job.exit_code == job.process.returncode == 7
    assert job.cleanup_status == "failed" and "cleanup fault" in job.cleanup_error


@pytest.mark.asyncio
async def test_O01_O02_owner_isolation(manager):
    manager.register_owner("A", "lead")
    manager.register_owner("B", "lead")
    contexts = {name: ExecutionContext(manager.session_id, name, "lead", "turn") for name in ("A", "B")}
    with bind_context(contexts["A"]):
        a = await manager.start(py("import time; time.sleep(120)"))
    with bind_context(contexts["B"]):
        b = await manager.start(py("import time; time.sleep(120)"))
        assert manager.list_jobs() == [b]
        with pytest.raises(PermissionError):
            manager.get(a.job_id)
        with pytest.raises(PermissionError):
            manager.tail_logs(a.job_id, 10)
        with pytest.raises(PermissionError):
            await manager.kill(a.job_id)
        assert (await BashOutput(manager).execute(BashOutputParams(job_id=a.job_id))).is_error
        assert (await BashKill(manager).execute(BashKillParams(job_id=a.job_id))).is_error
    await manager.close_owner("A")
    assert a.process.returncode is not None and b.process.returncode is None
    with bind_context(contexts["A"]):
        with pytest.raises(RuntimeError, match="closed"):
            await manager.start("echo resurrect")
    assert await manager.kill(b.job_id)  # trusted lead can manage descendant


@pytest.mark.asyncio
async def test_O05_context_and_cwd_do_not_cross(manager, tmp_path):
    async def execute(name):
        directory = tmp_path / name
        directory.mkdir()
        manager.register_owner(name, "lead")
        ctx = ExecutionContext(manager.session_id, name, "lead", name, str(directory))
        with bind_context(ctx):
            job = await manager.start(py("from pathlib import Path; Path('marker').write_text('ok')"))
            await manager.wait(job.job_id)
            assert job.context == ctx
        assert current_context() is None
        assert (directory / "marker").read_text() == "ok"
    await asyncio.gather(execute("A"), execute("B"))
    with bind_context(ExecutionContext("wrong-session", "lead")):
        with pytest.raises(PermissionError):
            manager.get(next(iter(manager._jobs)))


@pytest.mark.asyncio
async def test_R01_R02_bounded_flood_and_session_log(tmp_path):
    limits = ExecutionLimits(tail_bytes=65536, fragment_bytes=8192, log_bytes=131072, session_log_bytes=150000)
    manager = JobManager(str(tmp_path), limits=limits)
    try:
        for _ in range(2):
            job = await manager.start(py("import sys; sys.stdout.write('x'*500000)"))
            await manager.wait(job.job_id)
            assert job.exit_code == 0 and job.cleanup_status == "succeeded"
            assert job.buffer_bytes <= limits.tail_bytes
            assert job.log_path.stat().st_size <= limits.log_bytes
            assert job.output_truncated and job.log_truncated
        assert sum(j.log_path.stat().st_size for j in manager._jobs.values()) <= limits.session_log_bytes
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_R03_incremental_utf8_and_log_failure(manager, monkeypatch):
    job = await manager.start(py("import sys,time; b=bytes([228,184,173]); sys.stdout.buffer.write(b[:1]); sys.stdout.flush(); time.sleep(.05); sys.stdout.buffer.write(b[1:])"))
    await manager.wait(job.job_id)
    assert "".join(job.tail(0)) == "中"
    original = builtins.open
    def fail_log(file, mode="r", *args, **kwargs):
        if mode == "ab":
            raise OSError("injected disk full")
        return original(file, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", fail_log)
    job = await manager.start(py("print('still-drained')"))
    await manager.wait(job.job_id)
    assert "disk full" in job.capture_error
    assert "still-drained" in "".join(job.tail(0))
    assert job.cleanup_status == "succeeded"


@pytest.mark.asyncio
async def test_H01_H02_hook_no_recursion_and_close(manager):
    hook = Hook("test", "post_tool_use", Action(type="command", command=py("import time; time.sleep(120)")), async_exec=True)
    engine = HookEngine([hook], manager)
    await engine.run_hooks("post_tool_use", HookContext())
    await until(lambda: bool(manager._jobs) and next(iter(manager._jobs.values())).process is not None)
    assert len(manager._jobs) == 1
    await close_runner(manager, engine)
    await engine.run_hooks("post_tool_use", HookContext())
    assert not engine._tasks and len(manager._jobs) == 1
    job = next(iter(manager._jobs.values()))
    assert job.context.origin == "command_hook" and job.cleanup_status == "succeeded"


def test_positive_timeout_validation():
    with pytest.raises(ValueError):
        Params(command="echo x", timeout=0)
    with pytest.raises(ValueError):
        ExecutionLimits(tail_bytes=0)


@pytest.mark.asyncio
async def test_R01_live_unterminated_line_and_cancel(manager):
    job = await manager.start(py("import sys,time; sys.stdout.write('live-progress'); sys.stdout.flush(); time.sleep(120)"))
    await until(lambda: 'live-progress' in ''.join(job.tail(0)))
    assert job.process.returncode is None
    await manager.kill(job.job_id)
    assert job.cleanup_status == "succeeded"


@pytest.mark.asyncio
async def test_R03_reader_failure_is_reported_and_reaped(manager, monkeypatch):
    job = await manager.start(py("import time; print('first',flush=True); time.sleep(.1); print('second',flush=True); time.sleep(120)"))
    async def broken_read(*args):
        raise OSError("injected pipe failure")
    monkeypatch.setattr(job.process.stdout, "read", broken_read)
    await asyncio.wait_for(manager.wait(job.job_id), 10)
    assert job.finish_reason == "capture_failed"
    assert "pipe failure" in job.capture_error
    assert job.cleanup_status == "succeeded"


@pytest.mark.asyncio
async def test_R03_log_write_failure_still_drains(manager, monkeypatch):
    original = builtins.open
    class FailedFile:
        def write(self, data):
            raise OSError("injected log write failure")
        def close(self):
            pass
    def open_log(file, mode="r", *args, **kwargs):
        return FailedFile() if mode == "ab" else original(file, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", open_log)
    job = await manager.start(py("print('complete-output')"))
    await manager.wait(job.job_id)
    assert "log write failure" in job.capture_error
    assert "complete-output" in ''.join(job.tail(0))
    assert job.cleanup_status == "succeeded"
