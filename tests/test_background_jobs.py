"""后台长驻任务（Background Jobs）测试。

覆盖 JobManager 的启动/采集/状态流转/终止/清理、两个新工具、Bash 分流、
白名单与跨平台进程组参数。命令统一用 sys.executable 构造，保证在 Windows
与 POSIX 下都能运行；长驻进程都会被显式终止，不依赖真实等待。
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

from mewcode.jobs import (
    MAX_LOG_LINES,
    BackgroundJob,
    JobManager,
    JobNotFoundError,
    JobStatus,
    process_group,
)
from mewcode.tools.bash import Bash, Params
from mewcode.tools.bash_kill import BashKill, BashKillParams
from mewcode.tools.bash_output import BashOutput, BashOutputParams


def _py(code: str) -> str:
    """构造跨平台的 python -c 命令；代码内部统一使用单引号字符串。"""
    if sys.platform.startswith("win"):
        return f'"{sys.executable}" -c "{code}"'
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


@pytest.fixture
def manager(tmp_path):
    return JobManager(str(tmp_path), "test-session")


# --- 启动与返回 ---


@pytest.mark.asyncio
async def test_start_returns_immediately_and_creates_log(manager):
    job = await manager.start(_py("import time; time.sleep(30)"))
    try:
        assert job.is_running
        assert job.log_path.exists()
    finally:
        await manager.kill(job.job_id)


# --- 输出采集 ---


@pytest.mark.asyncio
async def test_output_collection_multiline(manager):
    job = await manager.start(_py("print('a'); print('b'); print('c')"))
    await job.reader_task
    assert job.status == JobStatus.COMPLETED
    text = "".join(manager.tail_logs(job.job_id, 100))
    assert "a" in text and "b" in text and "c" in text


@pytest.mark.asyncio
async def test_tail_lines_limit(manager):
    job = await manager.start(_py("print('\\n'.join(str(i) for i in range(50)))"))
    await job.reader_task
    assert len(manager.tail_logs(job.job_id, 10)) == 10


# --- 状态流转 ---


@pytest.mark.asyncio
async def test_failed_exit_code(manager):
    job = await manager.start(_py("import sys; sys.exit(1)"))
    await job.reader_task
    assert job.status == JobStatus.FAILED
    assert job.exit_code == 1


@pytest.mark.asyncio
async def test_kill_marks_killed(manager):
    job = await manager.start(_py("import time; time.sleep(30)"))
    assert await manager.kill(job.job_id) is True
    assert job.status == JobStatus.KILLED
    assert job.process.returncode is not None


@pytest.mark.asyncio
async def test_kill_again_returns_false(manager):
    job = await manager.start(_py("import time; time.sleep(30)"))
    await manager.kill(job.job_id)
    assert await manager.kill(job.job_id) is False


# --- 清理 ---


@pytest.mark.asyncio
async def test_cleanup_all_stops_running(manager):
    job = await manager.start(_py("import time; time.sleep(30)"))
    await manager.cleanup_all(delete_logs=False)
    assert job.status == JobStatus.KILLED
    assert all(not j.is_running for j in manager.list_jobs())


@pytest.mark.asyncio
async def test_cleanup_deletes_logs(manager):
    job = await manager.start(_py("print('x')"))
    await job.reader_task
    log = job.log_path
    await manager.cleanup_all(delete_logs=True)
    assert not log.exists()


# --- 无换行输出（P5）---


@pytest.mark.asyncio
async def test_no_newline_output_visible(manager):
    job = await manager.start(
        _py("import sys; sys.stdout.write('progress'); sys.stdout.flush()")
    )
    await job.reader_task
    assert "progress" in "".join(manager.tail_logs(job.job_id, 10))


# --- 异常 ---


def test_tail_logs_unknown_raises(manager):
    with pytest.raises(JobNotFoundError):
        manager.tail_logs("nope", 10)


def test_ring_buffer_maxlen():
    job = BackgroundJob(job_id="x", command="c", cwd=".", log_path=Path("x.log"))
    assert job.log_buffer.maxlen == MAX_LOG_LINES


# --- Bash 分流 ---


@pytest.mark.asyncio
async def test_bash_background_branch(tmp_path):
    mgr = JobManager(str(tmp_path), "s")
    bash = Bash()
    bash.job_manager = mgr
    bash.cwd_provider = lambda: str(tmp_path)
    result = await bash.execute(
        Params(command=_py("import time; time.sleep(30)"), run_in_background=True)
    )
    try:
        assert result.is_error is False
        assert "job_id" in result.output
    finally:
        await mgr.cleanup_all()


@pytest.mark.asyncio
async def test_bash_background_without_manager():
    bash = Bash()
    result = await bash.execute(Params(command="echo x", run_in_background=True))
    assert result.is_error is True


# --- 两个新工具 ---


@pytest.mark.asyncio
async def test_bash_output_and_kill_tools(tmp_path):
    mgr = JobManager(str(tmp_path), "s")
    job = await mgr.start(_py("import time; time.sleep(30)"))
    out_tool = BashOutput(mgr)
    kill_tool = BashKill(mgr)

    r1 = await out_tool.execute(BashOutputParams(job_id=job.job_id))
    assert r1.is_error is False and "running" in r1.output

    r2 = await kill_tool.execute(BashKillParams(job_id=job.job_id))
    assert r2.is_error is False

    r3 = await out_tool.execute(BashOutputParams(job_id="zzz"))
    assert r3.is_error is True


def test_tool_categories():
    assert BashOutput.category == "read"
    assert BashKill.category == "command"


# --- 白名单（P3）---


def test_whitelist_includes_tools():
    from mewcode.agents.tool_filter import (
        ASYNC_AGENT_ALLOWED_TOOLS,
        IN_PROCESS_TEAMMATE_ALLOWED_TOOLS,
    )

    assert "BashOutput" in ASYNC_AGENT_ALLOWED_TOOLS
    assert "BashKill" in ASYNC_AGENT_ALLOWED_TOOLS
    assert "BashOutput" in IN_PROCESS_TEAMMATE_ALLOWED_TOOLS
    assert "BashKill" in IN_PROCESS_TEAMMATE_ALLOWED_TOOLS


# --- 跨平台进程组（P6）---


def test_process_group_kwargs():
    kw = process_group.build_spawn_kwargs()
    if sys.platform.startswith("win"):
        assert "creationflags" in kw
    else:
        assert kw.get("start_new_session") is True
