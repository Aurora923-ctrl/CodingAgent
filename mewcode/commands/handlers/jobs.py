"""/jobs 斜杠命令（用户侧）。

列出当前所有后台长驻任务的状态、运行时长与命令摘要。与给模型用的
BashOutput/BashKill 工具不同，这是给用户的命令入口。JobManager 不直接
挂在 CommandContext 上，通过主 Agent 的 Bash 工具间接取得。
"""

from __future__ import annotations

import time

from mewcode.commands.registry import Command, CommandContext, CommandType


async def handle_jobs(ctx: CommandContext) -> None:
    bash_tool = ctx.agent.registry.get("Bash") if ctx.agent else None
    job_manager = getattr(bash_tool, "job_manager", None)

    if job_manager is None:
        ctx.ui.add_system_message("后台任务不可用")
        return

    jobs = job_manager.list_jobs()
    if not jobs:
        ctx.ui.add_system_message("当前没有后台任务")
        return

    lines = ["后台任务", "─────────"]
    for job in jobs:
        end = job.ended_at if job.ended_at else time.time()
        duration = end - job.created_at
        cmd = job.command if len(job.command) <= 40 else job.command[:37] + "..."
        lines.append(
            f"  {job.job_id}  [{job.status.value}]  {duration:.1f}s\n"
            f"    {cmd}"
        )
    ctx.ui.add_system_message("\n".join(lines))


JOBS_COMMAND = Command(
    name="jobs",
    description="列出后台长驻任务",
    usage="/jobs",
    type=CommandType.LOCAL,
    handler=handle_jobs,
)
