"""后台长驻任务的数据模型。

定义任务状态枚举、任务 ID 生成、环形缓冲常量，以及单个后台任务的运行时
模型 BackgroundJob。BackgroundJob 持有进程对象、输出采集任务和"内存环形
缓冲 + 日志文件"双写所需的状态，不参与序列化。
"""

from __future__ import annotations

import asyncio
import time
import uuid
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from mewcode.jobs.context import ExecutionContext


@dataclass(frozen=True)
class ExecutionLimits:
    tail_bytes: int = 1024 * 1024
    fragment_bytes: int = 64 * 1024
    log_bytes: int = 20 * 1024 * 1024
    session_log_bytes: int = 100 * 1024 * 1024
    cleanup_seconds: float = 5.0
    close_seconds: float = 8.0

    def __post_init__(self):
        if any(value <= 0 or not math.isfinite(value) for value in self.__dict__.values()):
            raise ValueError("Execution budgets must be positive")


@dataclass(frozen=True)
class ExecutionResourcePolicy:
    """Immutable per-manager admission and optional OS resource policy."""

    max_active: int = 4
    max_background: int = 2
    retained_completed: int = 128
    completed_tail_bytes: int = 16 * 1024 * 1024
    os_limits_enabled: bool = False
    memory_bytes: int = 1024 * 1024 * 1024
    active_processes: int = 32
    cpu_percent: int = 20

    def __post_init__(self) -> None:
        if self.max_active <= 0 or self.max_background < 0 or self.max_background >= self.max_active:
            raise ValueError("Invalid execution admission limits")
        if self.retained_completed <= 0 or self.completed_tail_bytes <= 0:
            raise ValueError("Completed execution retention limits must be positive")
        if self.memory_bytes <= 0 or self.active_processes <= 0 or not 1 <= self.cpu_percent <= 100:
            raise ValueError("Invalid OS resource limits")


class JobStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    KILLED = "killed"


# 与 teams/protocol.py 的 request_id 风格一致：uuid 前 8 位 hex
def new_job_id() -> str:
    return uuid.uuid4().hex[:8]


# 环形缓冲保留的最大行数
MAX_LOG_LINES = 2000


@dataclass
class BackgroundJob:
    job_id: str
    command: str            # 原始命令（未经沙箱包装）
    cwd: str                # 工作目录
    log_path: Path          # 完整日志文件路径

    status: JobStatus = JobStatus.RUNNING
    process: Any = None   # platform adapter; never serialized
    reader_task: asyncio.Task | None = None             # 输出采集 pump
    pump_task: asyncio.Task | None = None
    context: ExecutionContext | None = None
    mode: str = "background"
    phase: str = "starting"
    finish_reason: str | None = None
    cleanup_status: str = "pending"
    cleanup_error: str = ""
    capture_error: str = ""
    output_truncated: bool = False
    log_truncated: bool = False
    buffer_bytes: int = 0
    log_bytes: int = 0
    backend: str = ""
    timeout: float | None = None
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    ready: asyncio.Future | None = None
    cleanup_elapsed: float = 0.0
    admission_state: str = "held"
    effective_resource_limits: dict[str, int | bool] = field(default_factory=dict)
    resource_limit_kind: str = ""
    resource_limit_evidence: str = ""
    resource_observation_error: str = ""
    peak_job_committed_bytes: int | None = None
    job_cpu_time_seconds: float | None = None
    output_evicted: bool = False
    _manager_identity: object | None = field(default=None, repr=False)

    # 内存环形缓冲：超 MAX_LOG_LINES 自动挤掉最旧行
    log_buffer: deque[str] = field(
        default_factory=lambda: deque(maxlen=MAX_LOG_LINES)
    )

    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    exit_code: int | None = None

    def tail(self, lines: int) -> list[str]:
        """返回最新 lines 行；lines 非正或超过缓冲长度时返回全部缓冲。"""
        buf = list(self.log_buffer)
        if lines <= 0 or lines >= len(buf):
            return buf
        return buf[-lines:]

    @property
    def is_running(self) -> bool:
        return self.status == JobStatus.RUNNING

    def to_status_dict(self) -> dict:
        """供工具输出/状态查询使用的可序列化视图（不含 process 等运行时对象）。"""
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "command": self.command,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "log_path": str(self.log_path),
            "phase": self.phase,
            "mode": self.mode,
            "finish_reason": self.finish_reason,
            "cleanup_status": self.cleanup_status,
            "cleanup_error": self.cleanup_error,
            "capture_error": self.capture_error,
            "output_truncated": self.output_truncated,
            "log_truncated": self.log_truncated,
            "backend": self.backend,
            "owner": self.context.agent_id if self.context else "",
            "turn_id": self.context.turn_id if self.context else "",
            "task_id": self.context.task_id if self.context else "",
            "admission_state": self.admission_state,
            "effective_resource_limits": self.effective_resource_limits,
            "resource_limit_kind": self.resource_limit_kind,
            "resource_observation_error": self.resource_observation_error,
            "peak_job_committed_bytes": self.peak_job_committed_bytes,
            "job_cpu_time_seconds": self.job_cpu_time_seconds,
            "output_evicted": self.output_evicted,
        }
