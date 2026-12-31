"""BashKill 工具（命令类）。

供模型终止后台任务的整个进程树。归为 command 类，属于破坏性操作，DEFAULT
权限模式下保留人工确认。实际终止逻辑委托 JobManager.kill。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolErrorCode, ToolResult


class BashKillParams(BaseModel):
    job_id: str = Field(description="Background job id to terminate")


class BashKill(Tool):
    name = "BashKill"
    description = "Terminate a background job and its whole process tree."
    params_model = BashKillParams
    category = "command"

    def __init__(self, job_manager) -> None:
        self.job_manager = job_manager

    async def execute(self, params: BashKillParams) -> ToolResult:
        try:
            stopped = await self.job_manager.kill(params.job_id)
        except PermissionError:
            return ToolResult.not_started(
                "Permission denied while stopping this background job.",
                ToolErrorCode.PERMISSION_DENIED,
            )
        except Exception:  # noqa: BLE001 - stop may have begun before failure
            return ToolResult.unknown(
                "Could not confirm whether the background job was stopped.",
                ToolErrorCode.EXECUTION_FAILED,
            )

        if not stopped:
            try:
                job = self.job_manager.get(params.job_id)
            except PermissionError:
                return ToolResult.not_started(
                    "Permission denied while looking up this background job.",
                    ToolErrorCode.PERMISSION_DENIED,
                )
            if job is None:
                return ToolResult.not_started(
                    "Background job was not found.", ToolErrorCode.NOT_FOUND
                )
            return ToolResult(
                output="Background job is already stopped; no stop action was performed.",
                outcome="not_started", error_code="precondition_failed",
            )
        job = self.job_manager.get(params.job_id)
        if job.cleanup_status != "succeeded":
            return ToolResult.unknown(
                "Stop was requested, but process cleanup was not confirmed.",
                ToolErrorCode.EXECUTION_FAILED,
            )
        return ToolResult(
            output=f"Background job {params.job_id} terminated (process tree killed).",
            outcome="succeeded", error_code=None,
        )
