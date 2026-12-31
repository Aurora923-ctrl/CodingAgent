"""跨平台进程组封装。

后台命令常派生子进程（如 npm run dev 拉起 node）。启动时让进程独立成组，
终止时杀整棵进程树，避免留下孙进程继续占用端口。平台差异收敛在本模块，
JobManager 不直接写平台判断。

- POSIX：start_new_session=True 使子进程成为新进程组组长；killpg 终止整组，
  先 SIGTERM 优雅退出，超时再 SIGKILL。
- Windows：CREATE_NEW_PROCESS_GROUP 独立进程组；taskkill /T /F 连带进程树终止。
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys


def is_windows() -> bool:
    return sys.platform.startswith("win")


def build_spawn_kwargs() -> dict:
    """返回 create_subprocess_shell 所需的平台相关进程组参数。"""
    if is_windows():
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


async def terminate_tree(proc: asyncio.subprocess.Process, grace: float = 5.0) -> None:
    """跨平台终止整个进程树（先优雅终止，超时再强杀）。

    POSIX 使用启动时的组号（根 PID），根进程退出也继续处理后代。
    Windows 的统一运行路径使用 windows.WindowsProcess；这里仅保留旧接口兼容。
    """
    pid = proc.pid

    if is_windows():
        # taskkill /T 连带进程树，/F 强制结束；独立进程不经过 shell
        killer = await asyncio.create_subprocess_exec(
            "taskkill", "/PID", str(pid), "/T", "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
        try:
            await asyncio.wait_for(proc.wait(), timeout=grace)
        except TimeoutError:
            proc.kill()
            await proc.wait()
        return

    # POSIX：先对整个进程组发 SIGTERM
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    await asyncio.sleep(grace)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await proc.wait()
