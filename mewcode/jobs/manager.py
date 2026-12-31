"""One registry and supervisor for foreground, background and command hooks."""
from __future__ import annotations

import asyncio
import codecs
import contextlib
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import sys
import time

from mewcode.jobs import process_group
from mewcode.jobs.context import ExecutionContext, current_context
from mewcode.jobs.models import (
    BackgroundJob,
    ExecutionLimits,
    ExecutionResourcePolicy,
    JobStatus,
    new_job_id,
)


class ExecutionAdmissionError(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool = True, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.details = details or {}


class ResourceSetupError(Exception):
    code = "resource_setup_failed"
    retryable = False


def execution_error_output(exc: Exception) -> str | None:
    if not isinstance(exc, (ExecutionAdmissionError, ResourceSetupError)):
        return None
    payload = {
        "error": {
            "code": exc.code,
            "message": str(exc),
            "retryable": exc.retryable,
        }
    }
    if isinstance(exc, ExecutionAdmissionError):
        payload["error"].update(exc.details)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

log = logging.getLogger(__name__)


class JobNotFoundError(Exception):
    def __init__(self, job_id: str) -> None:
        super().__init__(f"Background job not found: {job_id}")
        self.job_id = job_id


class JobManager:
    def __init__(self, work_dir: str, session_id: str = "", *, limits: ExecutionLimits | None = None,
                 resource_policy: ExecutionResourcePolicy | None = None) -> None:
        self.work_dir = str(Path(work_dir).resolve())
        self.session_id = session_id
        self.limits = limits or ExecutionLimits()
        self.resource_policy = resource_policy or ExecutionResourcePolicy()
        self._jobs: dict[str, BackgroundJob] = {}
        self._parents: dict[str, str | None] = {"lead": None}
        self.default_owner = "lead"
        self._closed_owners: set[str] = set()
        self._closed_turns: set[tuple[str, str]] = set()
        self._closing = False
        self._log_bytes = 0
        self._degraded = False
        self._identity = object()
        self.on_execution = None
        self.on_admission = None
        self._log_dir = Path(self.work_dir) / ".mewcode" / "sessions" / (session_id or "default") / "background-logs"
        self._log_dir.mkdir(parents=True, exist_ok=True)

    def register_owner(self, owner: str, parent: str | None = None) -> None:
        if owner in self._parents and self._parents[owner] != parent:
            raise PermissionError("Execution owner parent cannot change")
        self._parents[owner] = parent

    def _context(self, context: ExecutionContext | None = None) -> ExecutionContext:
        ctx = context or current_context() or ExecutionContext(self.session_id, self.default_owner, cwd=self.work_dir)
        if ctx.session_id != self.session_id:
            raise PermissionError("Execution belongs to another session")
        return ctx

    def _descendant(self, owner: str | None, ancestor: str) -> bool:
        visited = set()
        while owner and owner not in visited:
            if owner == ancestor:
                return True
            visited.add(owner)
            owner = self._parents.get(owner)
        return False

    def _allowed(self, job: BackgroundJob) -> bool:
        ctx = self._context()
        return self._descendant(job.context.agent_id, ctx.agent_id)

    async def start(self, command: str, cwd: str | None = None, sandbox=None, sandbox_config=None,
                    *, mode: str = "background", timeout: float | None = None,
                    context: ExecutionContext | None = None) -> BackgroundJob:
        if mode not in ("foreground", "background"):
            raise ValueError("Unknown execution mode")
        if timeout is not None and (timeout <= 0 or not math.isfinite(timeout)):
            raise ValueError("Execution timeout must be positive")
        if mode == "foreground":
            timeout = min(120 if timeout is None else timeout, 600)
        ctx = self._context(context)
        if self._closing or any(self._descendant(ctx.agent_id, owner) for owner in self._closed_owners):
            raise RuntimeError("Execution owner/session is closed")
        if (ctx.agent_id, ctx.turn_id) in self._closed_turns:
            raise RuntimeError("Execution turn is closed")
        if ctx.agent_id not in self._parents:
            raise PermissionError("Execution owner has not been registered")
        resolved_cwd = str(Path(cwd or ctx.cwd or self.work_dir).resolve())
        ctx = replace(ctx, cwd=resolved_cwd)
        actual = command
        if sandbox is not None or sandbox_config is not None:
            from mewcode.sandbox import require_available_sandbox
            require_available_sandbox(sandbox, sandbox_config)
            if hasattr(sandbox, "prepare"):
                actual = sandbox.prepare(command, sandbox_config, cwd=resolved_cwd)
            else:
                actual = sandbox.wrap(command, sandbox_config)
        self._check_admission(mode, ctx)
        job_id = new_job_id()
        job = BackgroundJob(job_id, command, resolved_cwd, self._log_dir / f"{job_id}.log",
                            context=ctx, mode=mode, timeout=timeout)
        job._manager_identity = self._identity
        if self.resource_policy.os_limits_enabled:
            job.effective_resource_limits = {
                "enabled": True,
                "memory_bytes": self.resource_policy.memory_bytes,
                "active_processes": self.resource_policy.active_processes,
                "cpu_percent": self.resource_policy.cpu_percent,
            }
        job.ready = asyncio.get_running_loop().create_future()
        self._jobs[job_id] = job
        job.reader_task = asyncio.create_task(self._supervise(job, actual), name=f"execution-{job_id}")
        try:
            await asyncio.shield(job.ready)
        except asyncio.CancelledError:
            self._request_stop(job, "cancelled")
            await self._settle(job)
            raise
        except Exception:
            await self._settle(job)
            raise
        return job

    def _active_jobs(self) -> list[BackgroundJob]:
        return [j for j in self._jobs.values() if j.admission_state in ("held", "quarantined")]

    def _check_admission(self, mode: str, context: ExecutionContext) -> None:
        error = None
        if self._degraded:
            error = ExecutionAdmissionError(
                "execution_manager_degraded", "Execution manager is degraded after cleanup failure", retryable=False
            )
        active = self._active_jobs()
        if error is None and len(active) >= self.resource_policy.max_active:
            error = ExecutionAdmissionError(
                "execution_capacity_exhausted",
                f"Execution capacity exhausted ({len(active)}/{self.resource_policy.max_active})",
                details={"active": len(active), "limit": self.resource_policy.max_active, "mode": mode},
            )
        if error is None and mode == "background":
            background = sum(j.mode == "background" for j in active)
            if background >= self.resource_policy.max_background:
                error = ExecutionAdmissionError(
                    "execution_capacity_exhausted",
                    f"Background execution capacity exhausted ({background}/{self.resource_policy.max_background})",
                    details={"background": background, "limit": self.resource_policy.max_background, "mode": mode},
                )
        if error:
            if self.on_admission:
                try:
                    self.on_admission(error, context, mode)
                except Exception:
                    log.exception("Execution admission observer failed")
            raise error

    async def _spawn(self, command: str, cwd: str):
        if sys.platform == "win32":
            from mewcode.jobs.windows import WindowsProcess
            try:
                return WindowsProcess(command, cwd, self.resource_policy if self.resource_policy.os_limits_enabled else None)
            except Exception as exc:
                if self.resource_policy.os_limits_enabled:
                    raise ResourceSetupError(f"Windows resource setup failed: {exc}") from exc
                raise
        if self.resource_policy.os_limits_enabled:
            raise ResourceSetupError("OS resource limits are not supported on this platform")
        return await asyncio.create_subprocess_shell(command, cwd=cwd,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                    **process_group.build_spawn_kwargs())

    def _request_stop(self, job: BackgroundJob, reason: str) -> bool:
        if job.phase == "finished" or job.finish_reason is not None:
            return False
        if job.process and job.process.returncode is not None:
            job.finish_reason = "exited"
            return False
        job.finish_reason = reason
        job.stop_event.set()
        return True

    async def _supervise(self, job: BackgroundJob, command: str) -> None:
        monitors = []
        try:
            job.log_path.touch()
            job.process = await self._spawn(command, job.cwd)
            job.started_at = time.time()
            job.phase = "running"
            job.backend = getattr(job.process, "backend", "posix-process-group")
            job.pump_task = asyncio.create_task(self._pump(job), name=f"output-{job.job_id}")
            root = asyncio.create_task(job.process.wait())
            stop = asyncio.create_task(job.stop_event.wait())
            monitors = [root, stop]
            job.ready.set_result(None)
            deadline = None if job.timeout is None else time.monotonic() + job.timeout
            while job.finish_reason is None:
                if hasattr(job.process, "drain_resource_events"):
                    job.process.drain_resource_events()
                    kinds = getattr(job.process, "resource_limit_kinds", ())
                    if kinds:
                        job.resource_limit_kind = ",".join(sorted(kinds))
                        job.resource_limit_evidence = "windows-job-completion-port"
                        job.finish_reason = "resource_limited"
                        break
                remaining = None if deadline is None else max(0, deadline - time.monotonic())
                watched = [root, stop] + ([] if job.pump_task.done() else [job.pump_task])
                poll_interval = 0.05 if hasattr(job.process, "drain_resource_events") else remaining
                wait_timeout = poll_interval if remaining is None else min(remaining, poll_interval or remaining)
                done, _ = await asyncio.wait(watched, timeout=wait_timeout, return_when=asyncio.FIRST_COMPLETED)
                if job.finish_reason is not None:
                    break
                if root in done:
                    root.result()
                    job.finish_reason = "exited"
                elif job.capture_error.startswith("output read:"):
                    job.finish_reason = "capture_failed"
                elif not done and deadline is not None and time.monotonic() >= deadline:
                    job.finish_reason = "timed_out"
        except Exception as exc:
            job.finish_reason = job.finish_reason or ("start_failed" if job.process is None else "execution_failed")
            job.capture_error = str(exc)
            if not job.ready.done():
                job.ready.set_exception(exc)
                job.ready.exception()
        finally:
            job.phase = "stopping"
            started = time.monotonic()
            try:
                async with asyncio.timeout(self.limits.cleanup_seconds):
                    if job.process:
                        job.exit_code = job.process.returncode
                        if hasattr(job.process, "terminate_tree"):
                            await job.process.terminate_tree()
                        else:
                            await process_group.terminate_tree(job.process, grace=0.2)
                        job.exit_code = job.process.returncode
                    if job.pump_task:
                        await job.pump_task
                    if job.process and hasattr(job.process, "drain_resource_events"):
                        try:
                            job.process.drain_resource_events()
                            kinds = getattr(job.process, "resource_limit_kinds", ())
                            if kinds and not job.resource_limit_kind:
                                job.resource_limit_kind = ",".join(sorted(kinds))
                                job.resource_limit_evidence = "windows-job-completion-port"
                        except Exception as exc:
                            job.resource_observation_error = f"event collection: {type(exc).__name__}: {exc}"
                    if job.process and hasattr(job.process, "resource_usage"):
                        try:
                            usage = job.process.resource_usage()
                            job.peak_job_committed_bytes = usage.get("peak_job_committed_bytes")
                            job.job_cpu_time_seconds = usage.get("job_cpu_time_seconds")
                        except Exception as exc:
                            job.resource_observation_error = f"usage query: {type(exc).__name__}: {exc}"
                job.cleanup_status = "succeeded"
            except (Exception, asyncio.CancelledError) as exc:
                job.cleanup_status = "failed"
                job.cleanup_error = f"{type(exc).__name__}: {exc}"
            finally:
                job.cleanup_elapsed = time.monotonic() - started
                for task in [*monitors, job.pump_task]:
                    if task and not task.done():
                        task.cancel()
                await asyncio.gather(*(t for t in [*monitors, job.pump_task] if t), return_exceptions=True)
                if job.process and hasattr(job.process, "close"):
                    if job.exit_code is None:
                        job.exit_code = job.process.returncode
                    job.process.close()
                if job.cleanup_status == "succeeded":
                    job.admission_state = "released"
                else:
                    job.admission_state = "quarantined"
                    self._degraded = True
                if job.finish_reason in ("cancelled", "timed_out", "owner_closed", "session_closed", "killed", "resource_limited"):
                    job.status = JobStatus.KILLED
                else:
                    job.status = JobStatus.COMPLETED if job.exit_code == 0 and not job.capture_error else JobStatus.FAILED
                job.ended_at = time.time()
                job.phase = "finished"
                if self.on_execution:
                    try:
                        self.on_execution(job)
                    except Exception:
                        log.exception("Execution observer failed")
                self._retain_completed_jobs()

    def _retain_completed_jobs(self) -> None:
        completed = sorted(
            (j for j in self._jobs.values() if j.phase == "finished"),
            key=lambda item: item.ended_at or item.created_at,
        )
        while (len(completed) > self.resource_policy.retained_completed
               or sum(j.buffer_bytes for j in completed if not j.output_evicted)
               > self.resource_policy.completed_tail_bytes):
            victim = next((j for j in completed if not j.output_evicted), None)
            if victim is None:
                break
            victim.log_buffer.clear()
            victim.buffer_bytes = 0
            victim.output_evicted = True
            victim.output_truncated = True
            if len(completed) > self.resource_policy.retained_completed:
                self._jobs.pop(victim.job_id, None)
                completed.remove(victim)

    def _append_entry(self, job: BackgroundJob, text: str) -> None:
        if not text:
            return
        size = len(text.encode("utf-8"))
        if len(job.log_buffer) == job.log_buffer.maxlen:
            job.buffer_bytes -= len(job.log_buffer[0].encode("utf-8"))
            job.output_truncated = True
        job.log_buffer.append(text)
        job.buffer_bytes += size
        while job.buffer_bytes > self.limits.tail_bytes and job.log_buffer:
            first = job.log_buffer.popleft()
            excess = job.buffer_bytes - self.limits.tail_bytes
            raw = first.encode("utf-8")
            job.buffer_bytes -= len(raw)
            if excess < len(raw):
                rest = raw[excess:].decode("utf-8", errors="ignore")
                job.log_buffer.appendleft(rest)
                job.buffer_bytes += len(rest.encode("utf-8"))
            job.output_truncated = True

    def _append(self, job: BackgroundJob, text: str) -> None:
        # Keep a bounded, live final line. Joining new chunks can never accumulate
        # an unbounded no-newline string; fragment it before storing it again.
        if job.log_buffer and not job.log_buffer[-1].endswith("\n"):
            previous = job.log_buffer.pop()
            job.buffer_bytes -= len(previous.encode("utf-8"))
            text = previous + text
        parts = text.splitlines(keepends=True)
        for part in parts:
            raw = part.encode("utf-8")
            while len(raw) > self.limits.fragment_bytes:
                fragment = raw[:self.limits.fragment_bytes].decode("utf-8", errors="ignore")
                fragment = fragment or part[0]
                self._append_entry(job, fragment)
                part = part[len(fragment):]
                raw = part.encode("utf-8")
                job.output_truncated = True
            self._append_entry(job, part)

    async def _pump(self, job: BackgroundJob) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        stream = None
        try:
            try:
                stream = open(job.log_path, "ab", buffering=0)
            except OSError as exc:
                job.capture_error = f"log open: {exc}"
            while True:
                chunk = await job.process.stdout.read(min(4096, self.limits.fragment_bytes))
                if not chunk:
                    break
                allowance = min(len(chunk), self.limits.log_bytes - job.log_bytes,
                                self.limits.session_log_bytes - self._log_bytes)
                if allowance < len(chunk):
                    job.log_truncated = True
                if stream and allowance > 0:
                    try:
                        written = stream.write(chunk[:allowance])
                        job.log_bytes += written
                        self._log_bytes += written
                        if written != allowance:
                            raise OSError("short log write")
                    except OSError as exc:
                        job.capture_error = f"log write: {exc}"
                        stream.close()
                        stream = None
                self._append(job, decoder.decode(chunk).replace("\r", ""))
            self._append(job, decoder.decode(b"", final=True))
        except Exception as exc:
            job.capture_error = f"output read: {exc}"
        finally:
            if stream:
                stream.close()

    def get(self, job_id: str) -> BackgroundJob | None:
        job = self._jobs.get(job_id)
        if job and not self._allowed(job):
            raise PermissionError("Execution is owned by another Agent")
        return job

    def list_jobs(self) -> list[BackgroundJob]:
        return [j for j in self._jobs.values() if j.mode == "background" and self._allowed(j)]

    def tail_logs(self, job_id: str, lines: int) -> list[str]:
        job = self.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job.tail(lines)

    async def _settle(self, job: BackgroundJob) -> BackgroundJob:
        while not job.reader_task.done():
            try:
                await asyncio.shield(job.reader_task)
            except asyncio.CancelledError:
                continue
        return job

    async def wait(self, job_id: str | BackgroundJob) -> BackgroundJob:
        if isinstance(job_id, BackgroundJob):
            job = job_id
            if job._manager_identity is not self._identity:
                raise PermissionError("Execution belongs to another manager")
            if not self._allowed(job):
                raise PermissionError("Execution is owned by another Agent")
        else:
            job = self.get(job_id)
        if job is None:
            raise JobNotFoundError(str(job_id))
        try:
            await asyncio.shield(job.reader_task)
        except asyncio.CancelledError:
            self._request_stop(job, "cancelled")
            await self._settle(job)
            raise
        return job

    async def kill(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.phase == "finished":
            return False
        accepted = self._request_stop(job, "killed")
        await self._settle(job)
        return accepted

    async def cancel_turn(self, owner: str, turn_id: str) -> None:
        self._closed_turns.add((owner, turn_id))
        jobs = [j for j in self._jobs.values() if j.context.agent_id == owner and j.context.turn_id == turn_id and j.mode == "foreground"]
        for job in jobs:
            self._request_stop(job, "cancelled")
        await asyncio.gather(*(self._settle(j) for j in jobs))

    async def close_owner(self, owner: str) -> dict[str, str]:
        self._closed_owners.add(owner)
        jobs = [j for j in self._jobs.values() if self._descendant(j.context.agent_id, owner)]
        for job in jobs:
            self._request_stop(job, "owner_closed")
        await asyncio.gather(*(self._settle(j) for j in jobs))
        return {j.job_id: j.cleanup_status for j in jobs}

    def begin_close(self) -> None:
        self._closing = True
        for job in self._jobs.values():
            self._request_stop(job, "session_closed")

    async def cleanup_all(self, delete_logs: bool = True) -> dict[str, str]:
        self.begin_close()
        tasks = [j.reader_task for j in self._jobs.values() if j.reader_task]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=self.limits.close_seconds)
            for task in pending:
                log.error("Execution did not settle before session deadline: %s", task.get_name())
        result = {j.job_id: j.cleanup_status for j in self._jobs.values()}
        if delete_logs:
            for job in self._jobs.values():
                if job.cleanup_status == "succeeded":
                    with contextlib.suppress(OSError):
                        job.log_path.unlink()
            for path in (self._log_dir, self._log_dir.parent):
                with contextlib.suppress(OSError):
                    path.rmdir()
        return result
