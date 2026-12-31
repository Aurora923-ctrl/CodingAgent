"""Windows process adapter: atomically create the workload in a kill-on-close Job.

Uses the public Win32 ABI via ctypes. JOB_LIST avoids the orphan window of
CreateProcess(CREATE_SUSPENDED) followed by AssignProcessToJobObject. Requires
Windows 10+. Management handles are never inherited by the workload. Pipes use
bounded nonblocking polling, so no executor thread can remain stuck in ReadFile.
"""
from __future__ import annotations

import asyncio
import ctypes as c
from ctypes import wintypes as w
import os
import subprocess

from mewcode.jobs.models import ExecutionResourcePolicy

k = c.WinDLL("kernel32", use_last_error=True)
SIZE = c.c_size_t
HANDLE = w.HANDLE
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x20002
PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x2000D
CREATE_UNICODE_ENVIRONMENT = 0x400
EXTENDED_STARTUPINFO_PRESENT = 0x80000
CREATE_NO_WINDOW = 0x08000000


class SECURITY(c.Structure):
    _fields_ = [("length", w.DWORD), ("descriptor", w.LPVOID), ("inherit", w.BOOL)]


class STARTUP(c.Structure):
    _fields_ = [("cb", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR),
                ("title", w.LPWSTR), ("x", w.DWORD), ("y", w.DWORD),
                ("cx", w.DWORD), ("cy", w.DWORD), ("charsx", w.DWORD),
                ("charsy", w.DWORD), ("fill", w.DWORD), ("flags", w.DWORD),
                ("show", w.WORD), ("reserved2size", w.WORD), ("reserved2", w.LPVOID),
                ("stdin", HANDLE), ("stdout", HANDLE), ("stderr", HANDLE)]


class STARTUPEX(c.Structure):
    _fields_ = [("startup", STARTUP), ("attributes", w.LPVOID)]


class PROCESS(c.Structure):
    _fields_ = [("process", HANDLE), ("thread", HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


class BASIC_LIMIT(c.Structure):
    _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64),
                ("flags", w.DWORD), ("min_ws", SIZE), ("max_ws", SIZE),
                ("active_limit", w.DWORD), ("affinity", SIZE),
                ("priority", w.DWORD), ("scheduling", w.DWORD)]


class IO_COUNTERS(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]


class EXTENDED_LIMIT(c.Structure):
    _fields_ = [("basic", BASIC_LIMIT), ("io", IO_COUNTERS),
                ("process_memory", SIZE), ("job_memory", SIZE),
                ("peak_process_memory", SIZE), ("peak_job_memory", SIZE)]


class ACCOUNTING(c.Structure):
    _fields_ = [("user_time", c.c_int64), ("kernel_time", c.c_int64),
                ("period_user", c.c_int64), ("period_kernel", c.c_int64),
                ("faults", w.DWORD), ("total", w.DWORD),
                ("active", w.DWORD), ("terminated", w.DWORD)]


class CPU_RATE_CONTROL(c.Structure):
    _fields_ = [("control_flags", w.DWORD), ("cpu_rate", w.DWORD)]


class COMPLETION_PORT_ASSOCIATION(c.Structure):
    _fields_ = [("key", w.LPVOID), ("port", HANDLE)]


def _api(name, args, result=w.BOOL):
    fn = getattr(k, name)
    fn.argtypes, fn.restype = args, result
    return fn


_create_job = _api("CreateJobObjectW", [w.LPVOID, w.LPCWSTR], HANDLE)
_set_job = _api("SetInformationJobObject", [HANDLE, c.c_int, w.LPVOID, w.DWORD])
_query_job = _api("QueryInformationJobObject", [HANDLE, c.c_int, w.LPVOID, w.DWORD, w.LPVOID])
_terminate_job = _api("TerminateJobObject", [HANDLE, w.UINT])
_close = _api("CloseHandle", [HANDLE])
_pipe = _api("CreatePipe", [c.POINTER(HANDLE), c.POINTER(HANDLE), c.POINTER(SECURITY), w.DWORD])
_set_handle = _api("SetHandleInformation", [HANDLE, w.DWORD, w.DWORD])
_init_attrs = _api("InitializeProcThreadAttributeList", [w.LPVOID, w.DWORD, w.DWORD, c.POINTER(SIZE)])
_update_attrs = _api("UpdateProcThreadAttribute", [w.LPVOID, w.DWORD, SIZE, w.LPVOID, SIZE, w.LPVOID, w.LPVOID])
_delete_attrs = _api("DeleteProcThreadAttributeList", [w.LPVOID], None)
_create = _api("CreateProcessW", [w.LPCWSTR, w.LPWSTR, w.LPVOID, w.LPVOID, w.BOOL, w.DWORD, w.LPVOID, w.LPCWSTR, w.LPVOID, c.POINTER(PROCESS)])
_exit_code = _api("GetExitCodeProcess", [HANDLE, c.POINTER(w.DWORD)])
_wait = _api("WaitForSingleObject", [HANDLE, w.DWORD], w.DWORD)
_peek = _api("PeekNamedPipe", [HANDLE, w.LPVOID, w.DWORD, w.LPVOID, c.POINTER(w.DWORD), w.LPVOID])
_read = _api("ReadFile", [HANDLE, w.LPVOID, w.DWORD, c.POINTER(w.DWORD), w.LPVOID])
_create_iocp = _api("CreateIoCompletionPort", [HANDLE, HANDLE, SIZE, w.DWORD], HANDLE)
_get_completion = _api("GetQueuedCompletionStatus", [HANDLE, c.POINTER(w.DWORD), c.POINTER(SIZE),
                                                        c.POINTER(w.LPVOID), w.DWORD])


def _check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())
    return ok


class WindowsProcess:
    backend = "windows-job-list"

    def __init__(self, command: str, cwd: str, resource_policy: ExecutionResourcePolicy | None = None):
        self._job = self._process = self._read_pipe = self._completion_port = None
        self._returncode = None
        self.resource_limit_kinds: set[str] = set()
        self.resource_policy = resource_policy
        self.stdout = self
        handles = []
        attrs = None
        attrs_ready = False
        try:
            self._job = _check(_create_job(None, None))
            limits = EXTENDED_LIMIT()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if resource_policy:
                limits.basic.flags |= 0x8 | 0x200  # ACTIVE_PROCESS | JOB_MEMORY
                limits.basic.active_limit = resource_policy.active_processes
                limits.job_memory = resource_policy.memory_bytes
            _check(_set_job(self._job, 9, c.byref(limits), c.sizeof(limits)))
            if resource_policy:
                cpu = CPU_RATE_CONTROL(0x1 | 0x4, resource_policy.cpu_percent * 100)
                _check(_set_job(self._job, 15, c.byref(cpu), c.sizeof(cpu)))
                self._completion_port = _check(_create_iocp(HANDLE(-1), None, 0, 1))
                association = COMPLETION_PORT_ASSOCIATION(c.c_void_p(1), self._completion_port)
                _check(_set_job(self._job, 7, c.byref(association), c.sizeof(association)))
            sa = SECURITY(c.sizeof(SECURITY), None, True)
            out_read, out_write, in_read, in_write = HANDLE(), HANDLE(), HANDLE(), HANDLE()
            _check(_pipe(c.byref(out_read), c.byref(out_write), c.byref(sa), 0))
            handles.extend([out_read.value, out_write.value])
            _check(_set_handle(out_read, 1, 0))
            _check(_pipe(c.byref(in_read), c.byref(in_write), c.byref(sa), 0))
            handles.extend([in_read.value, in_write.value])
            _check(_set_handle(in_write, 1, 0))
            size = SIZE()
            _init_attrs(None, 2, 0, c.byref(size))
            attrs = c.create_string_buffer(size.value)
            _check(_init_attrs(attrs, 2, 0, c.byref(size)))
            attrs_ready = True
            # HANDLE_LIST only inherits stdin/stdout, never the Job management handle.
            inherited = (HANDLE * 2)(in_read.value, out_write.value)
            jobs = (HANDLE * 1)(self._job)
            _check(_update_attrs(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, c.sizeof(inherited), None, None))
            _check(_update_attrs(attrs, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, jobs, c.sizeof(jobs), None, None))
            startup = STARTUPEX()
            startup.startup.cb = c.sizeof(startup)
            startup.startup.flags = 0x100  # STARTF_USESTDHANDLES
            startup.startup.stdin = in_read
            startup.startup.stdout = startup.startup.stderr = out_write
            startup.attributes = c.cast(attrs, w.LPVOID)
            from mewcode.sandbox import SandboxLaunch
            if isinstance(command, SandboxLaunch):
                application = command.executable
                command_line = subprocess.list2cmdline([command.executable, *command.args])
            else:
                application = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
                command_line = f'{subprocess.list2cmdline([application])} /d /s /c "{command}"'
            line = c.create_unicode_buffer(command_line)
            pi = PROCESS()
            environment = c.create_unicode_buffer("\0".join(
                f"{name}={value}" for name, value in sorted(os.environ.items(), key=lambda item: item[0].upper())
            ) + "\0")
            # JOB_LIST assignment is part of CreateProcess: failure never starts an
            # unmanaged workload, including nested-host-Job incompatibility.
            flags = CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT
            _check(_create(application, line, None, None, True, flags, environment, cwd, c.byref(startup), c.byref(pi)))
            self._process, self.pid = pi.process, pi.pid
            _close(pi.thread)
            self._read_pipe = out_read.value
            handles.remove(out_read.value)
        except BaseException:
            self.close()
            raise
        finally:
            if attrs_ready:
                _delete_attrs(attrs)
            for handle in handles:
                _close(handle)

    @property
    def returncode(self) -> int | None:
        if self._returncode is None and self._process:
            result = _wait(self._process, 0)
            if result == 0xFFFFFFFF:
                raise c.WinError(c.get_last_error())
            if result == 0:
                value = w.DWORD()
                _check(_exit_code(self._process, c.byref(value)))
                self._returncode = value.value
        return self._returncode

    async def wait(self) -> int:
        while self.returncode is None:
            await asyncio.sleep(0.01)
        return self.returncode

    async def read(self, size: int) -> bytes:
        while self._read_pipe:
            available = w.DWORD()
            if not _peek(self._read_pipe, None, 0, None, c.byref(available), None):
                error = c.get_last_error()
                if error in (109, 232):
                    return b""
                raise c.WinError(error)
            if available.value:
                data = c.create_string_buffer(min(size, available.value))
                read = w.DWORD()
                _check(_read(self._read_pipe, data, len(data), c.byref(read), None))
                return data.raw[:read.value]
            await asyncio.sleep(0.01)
        return b""

    def active_count(self) -> int:
        if not self._job:
            return 0
        info = ACCOUNTING()
        _check(_query_job(self._job, 1, c.byref(info), c.sizeof(info), None))
        return info.active

    def drain_resource_events(self) -> None:
        if not self._completion_port:
            return
        while True:
            message, key, overlapped = w.DWORD(), SIZE(), w.LPVOID()
            if not _get_completion(self._completion_port, c.byref(message), c.byref(key),
                                   c.byref(overlapped), 0):
                error = c.get_last_error()
                if error == 258:  # WAIT_TIMEOUT: queue is empty
                    return
                raise c.WinError(error)
            if message.value == 3:  # JOB_OBJECT_MSG_ACTIVE_PROCESS_LIMIT
                self.resource_limit_kinds.add("processes")
            elif message.value in (9, 10):  # PROCESS_MEMORY_LIMIT / JOB_MEMORY_LIMIT
                self.resource_limit_kinds.add("memory")

    def resource_usage(self) -> dict[str, int | float | None]:
        if not self._job:
            return {"peak_job_committed_bytes": None, "job_cpu_time_seconds": None}
        accounting = ACCOUNTING()
        _check(_query_job(self._job, 1, c.byref(accounting), c.sizeof(accounting), None))
        cpu_100ns = accounting.user_time + accounting.kernel_time
        return {
            "peak_job_committed_bytes": self._peak_job_memory(),
            "job_cpu_time_seconds": cpu_100ns / 10_000_000,
        }

    def _peak_job_memory(self) -> int | None:
        if not self.resource_policy or not self._job:
            return None
        limits = EXTENDED_LIMIT()
        _check(_query_job(self._job, 9, c.byref(limits), c.sizeof(limits), None))
        return limits.peak_job_memory

    async def terminate_tree(self) -> None:
        _check(_terminate_job(self._job, 1))
        while self.active_count():
            await asyncio.sleep(0.01)
        await self.wait()

    def close(self) -> None:
        # Closing Job first provides the crash-equivalent kill-on-close fallback.
        for name in ("_job", "_completion_port", "_read_pipe", "_process"):
            value = getattr(self, name, None)
            if value:
                _close(value)
                setattr(self, name, None)
