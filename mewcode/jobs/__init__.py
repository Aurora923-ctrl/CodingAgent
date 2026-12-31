"""后台长驻任务（Background Jobs）子系统。

对外暴露 JobManager、BackgroundJob、JobStatus 等，供 Bash 工具与 App/Remote
装配使用。
"""

from __future__ import annotations

from mewcode.jobs.manager import JobManager, JobNotFoundError
from mewcode.jobs.models import (
    MAX_LOG_LINES,
    BackgroundJob,
    JobStatus,
    new_job_id,
)

__all__ = [
    "MAX_LOG_LINES",
    "BackgroundJob",
    "JobManager",
    "JobNotFoundError",
    "JobStatus",
    "new_job_id",
]
