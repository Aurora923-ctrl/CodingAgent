"""BashOutput 工具（只读）。

供模型查看后台任务的状态与最新 N 行日志。归为 read 类，DEFAULT 权限模式下
自动放行，避免每次查看都打断工作流。日志内容来自 JobManager 的环形缓冲。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolErrorCode, ToolResult


class BashOutputParams(BaseModel):
    job_id: str = Field(description="Background job id returned by Bash")
    lines: int = Field(default=100, description="Number of latest log lines to return")


class BashOutput(Tool):
    name = "BashOutput"
    description = "Read the status and latest output of a background job."
    params_model = BashOutputParams
    category = "read"

    def __init__(self, job_manager) -> None:
        self.job_manager = job_manager

    async def execute(self, params: BashOutputParams) -> ToolResult:
        try:
            job = self.job_manager.get(params.job_id)
        except PermissionError as exc:
            return ToolResult.not_started(
                "Permission denied while looking up this background job.",
                ToolErrorCode.PERMISSION_DENIED,
            )
        if job is None:
            return ToolResult(
                output=f"Error: background job not found: {params.job_id}",
                outcome="not_started", error_code="not_found",
            )

        tail = self.job_manager.tail_logs(params.job_id, params.lines)
        header = [
            f"job_id: {job.job_id}",
            f"status: {job.status.value}",
            f"command: {job.command}",
        ]
        if job.exit_code is not None:
            header.append(f"exit_code: {job.exit_code}")
        header.extend([f"finish_reason: {job.finish_reason}", f"cleanup_status: {job.cleanup_status}"])
        if job.effective_resource_limits:
            header.append(f"effective_resource_limits: {job.effective_resource_limits}")
        if job.resource_limit_kind:
            header.append(f"resource_limit_kind: {job.resource_limit_kind}")
        if job.peak_job_committed_bytes is not None:
            header.append(f"peak_job_committed_bytes: {job.peak_job_committed_bytes}")
        if job.job_cpu_time_seconds is not None:
            header.append(f"job_cpu_time_seconds: {job.job_cpu_time_seconds:.3f}")
        if job.output_evicted:
            header.append("output_evicted: true")
        if job.output_truncated or job.log_truncated:
            header.append("output/log truncated")
        if job.capture_error or job.cleanup_error:
            header.append(f"execution error: {job.capture_error or job.cleanup_error}")

        body = "".join(tail).rstrip()
        output = "\n".join(header) + "\n\n" + (body if body else "(no output)")
        return ToolResult(output=output, outcome="succeeded", error_code=None)
