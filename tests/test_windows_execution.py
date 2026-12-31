"""Real Win32 acceptance. No OS claims are validated with mocks alone."""
from __future__ import annotations

import asyncio
import ctypes as c
from ctypes import wintypes as w
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest

from mewcode.jobs import JobManager
from mewcode.jobs.models import ExecutionResourcePolicy
from mewcode.jobs.manager import ResourceSetupError
from test_execution_lifecycle import until, py

pytestmark = [pytest.mark.skipif(sys.platform != "win32", reason="Windows Job acceptance requires Windows"), pytest.mark.asyncio]
FIXTURES = Path(__file__).parent / "fixtures"


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class Identity:
    """Hold a process handle and creation time; PID reuse cannot fake this check."""
    def __init__(self, pid):
        from mewcode.jobs.windows import _api, _check
        self.pid = pid
        self.close_handle = _api("CloseHandle", [w.HANDLE])
        self.wait = _api("WaitForSingleObject", [w.HANDLE, w.DWORD], w.DWORD)
        self.terminate = _api("TerminateProcess", [w.HANDLE, w.UINT])
        self.handle = _api("OpenProcess", [w.DWORD, w.BOOL, w.DWORD], w.HANDLE)(0x101001, False, pid)
        self.created = None
        if self.handle:
            values = [w.FILETIME() for _ in range(4)]
            _check(_api("GetProcessTimes", [w.HANDLE] + [c.POINTER(w.FILETIME)] * 4)(self.handle, *(c.byref(x) for x in values)))
            self.created = values[0].dwHighDateTime << 32 | values[0].dwLowDateTime

    @property
    def exited(self):
        return not self.handle or self.wait(self.handle, 0) == 0

    def close(self):
        if self.handle:
            if not self.exited:
                self.terminate(self.handle, 91)  # fixture-only failure cleanup
            self.close_handle(self.handle)
            self.handle = None


def check_port_reusable(port):
    with socket.socket() as server:
        server.bind(("127.0.0.1", port))
        server.listen()


@pytest.mark.parametrize("repeat", range(5))
@pytest.mark.parametrize("mode,action", [("tree", "cancel"), ("tree", "timeout"),
                                        ("parent_exit", "natural"), ("grandparent_exit", "natural")])
async def test_L01_L04_real_process_tree_port_and_pipe(tmp_path, repeat, mode, action, record_property):
    manager = JobManager(str(tmp_path), "windows-tree")
    marker = tmp_path / "service.json"
    command = subprocess.list2cmdline([sys.executable, str(FIXTURES / "execution_workload.py"), mode, str(marker)])
    identities = []
    try:
        job = await manager.start(command, mode="foreground", timeout=2 if action == "timeout" else None)
        await until(lambda: read_json(marker))
        data = read_json(marker)
        identities = [Identity(pid) for pid in [job.process.pid, data["pid"], *data.get("parents", [])]]
        assert any(i.created for i in identities)
        if action in ("cancel", "timeout"):
            with socket.create_connection(("127.0.0.1", data["port"]), timeout=1) as client:
                assert client.recv(10) == b"ready"
        if action == "cancel":
            waiter = asyncio.create_task(manager.wait(job.job_id))
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        else:
            await asyncio.wait_for(manager.wait(job.job_id), 10)
        await until(lambda: all(i.exited for i in identities))
        check_port_reusable(data["port"])
        assert job.cleanup_status == "succeeded"
        assert job.finish_reason == {"cancel": "cancelled", "timeout": "timed_out", "natural": "exited"}[action]
        assert job.pump_task.done() and job.reader_task.done()
        assert job.cleanup_elapsed < 5
        record_property("process_evidence", json.dumps({
            "identities": [{"pid": i.pid, "creation_time": i.created, "exited": i.exited} for i in identities],
            "port": data["port"], "port_reusable": True, "cleanup_elapsed": job.cleanup_elapsed,
            "finish_reason": job.finish_reason, "cleanup_status": job.cleanup_status,
        }))
    finally:
        await manager.cleanup_all()
        for identity in identities:
            identity.close()


@pytest.mark.parametrize("repeat", range(5))
@pytest.mark.parametrize("stage", ["prepared", "created", "running"])
async def test_L06_controller_crash_launch_and_running(tmp_path, repeat, stage, record_property):
    controller = subprocess.Popen([sys.executable, str(FIXTURES / "execution_controller.py"), stage, str(tmp_path)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    identities = []
    try:
        await until(lambda: read_json(tmp_path / "controller-ready.json") or controller.poll() is not None)
        assert controller.poll() is None, controller.stderr.read().decode(errors="replace")
        if stage != "prepared":
            await until(lambda: read_json(tmp_path / "service.json"))
            data = read_json(tmp_path / "service.json")
            identities = [Identity(pid) for pid in [data["pid"], *data.get("parents", [])]]
            assert all(i.created is not None for i in identities)
        controller.kill()  # kill only the separate synthetic controller
        await asyncio.to_thread(controller.wait, 5)
        if stage == "prepared":
            assert not (tmp_path / "service.json").exists()
        else:
            await until(lambda: all(i.exited for i in identities))
            check_port_reusable(data["port"])
        record_property("crash_evidence", json.dumps({
            "stage": stage, "controller_pid": controller.pid,
            "identities": [{"pid": i.pid, "creation_time": i.created, "exited": i.exited} for i in identities],
            "port_reusable": stage != "prepared", "workload_started": stage != "prepared",
        }))
    finally:
        if controller.poll() is None:
            controller.kill()
        controller.wait(timeout=5)
        controller.stderr.close()
        for identity in identities:
            identity.close()


async def test_V02_real_nested_job(tmp_path):
    manager = JobManager(str(tmp_path), "outer-host-job")
    command = subprocess.list2cmdline([sys.executable, str(FIXTURES / "execution_controller.py"), "nested", str(tmp_path)])
    try:
        job = await manager.start(command)
        await asyncio.wait_for(manager.wait(job.job_id), 10)
        assert job.exit_code == 0, "".join(job.tail(0))
        data = read_json(tmp_path / "nested-result.json")
        assert data and data["cleanup_status"] == "succeeded"
        assert data["backend"] == "windows-job-list"
    finally:
        await manager.cleanup_all()


@pytest.mark.parametrize("failure_point", ["_create_job", "_set_job", "_pipe", "_init_attrs", "_update_attrs", "_create"])
async def test_V02_creation_failure_no_unmanaged_fallback(tmp_path, monkeypatch, failure_point):
    from mewcode.jobs import windows
    manager = JobManager(str(tmp_path))
    sentinel = tmp_path / "must-not-exist"
    def fail(*args):
        c.set_last_error(5)
        return False
    monkeypatch.setattr(windows, failure_point, fail)
    try:
        with pytest.raises(OSError):
            await manager.start(py(f"open(r'{sentinel}', 'w').write('bad')"))
        assert not sentinel.exists()
        assert next(iter(manager._jobs.values())).finish_reason == "start_failed"
    finally:
        await manager.cleanup_all()


async def test_L05_management_handles_released(tmp_path, record_property):
    from mewcode.jobs.windows import _api, _check
    count_api = _api("GetProcessHandleCount", [w.HANDLE, c.POINTER(w.DWORD)])
    current = _api("GetCurrentProcess", [], w.HANDLE)()
    def count():
        value = w.DWORD()
        _check(count_api(current, c.byref(value)))
        return value.value
    manager = JobManager(str(tmp_path))
    before = count()
    try:
        for _ in range(20):
            job = await manager.start("echo handles")
            await manager.wait(job.job_id)
        after = count()
        assert after <= before + 2, (before, after)
        record_property("handle_counts", json.dumps({"before": before, "after": after, "executions": 20}))
    finally:
        await manager.cleanup_all()


async def _start_fixture(manager, mode, marker, timeout=30):
    command = subprocess.list2cmdline([sys.executable, str(FIXTURES / "execution_workload.py"), mode, str(marker)])
    return await manager.start(command, mode="foreground", timeout=timeout)


@pytest.mark.parametrize("failure_point", ["_set_job", "_create_iocp", "_update_attrs", "_create"])
async def test_W04_resource_setup_failure_never_starts_unmanaged_workload(tmp_path, monkeypatch, failure_point):
    from mewcode.jobs import windows
    policy = ExecutionResourcePolicy(os_limits_enabled=True)
    manager = JobManager(str(tmp_path), "budget-setup-failure", resource_policy=policy)
    sentinel = tmp_path / "must-not-exist-resource-setup"

    def fail(*args):
        c.set_last_error(5)
        return False

    monkeypatch.setattr(windows, failure_point, fail)
    try:
        command = subprocess.list2cmdline([sys.executable, "-c", f"open(r'{sentinel}', 'w').write('bad')"])
        with pytest.raises(ResourceSetupError):
            await manager.start(command, mode="foreground")
        assert not sentinel.exists()
        job = next(iter(manager._jobs.values()))
        assert job.finish_reason == "start_failed"
        assert job.cleanup_status == "succeeded" and job.admission_state == "released"
    finally:
        await manager.cleanup_all()


async def test_W01_job_memory_limit_is_shared_by_root_and_children(tmp_path, record_property):
    policy = ExecutionResourcePolicy(
        max_active=2, max_background=1, os_limits_enabled=True,
        memory_bytes=512 * 1024 * 1024, active_processes=64, cpu_percent=100,
    )
    manager = JobManager(str(tmp_path), "job-memory", resource_policy=policy)
    marker = tmp_path / "memory-result.json"
    try:
        job = await _start_fixture(manager, "memory-group", marker)
        await until(lambda: read_json(marker) is not None or job.finish_reason is not None)
        evidence = read_json(marker)
        if evidence is None:
            assert "memory" in job.resource_limit_kind
        else:
            first, second = evidence["children"]
            assert first["allocated"] and not second["allocated"], evidence
            assert second.get("error") == 1455, evidence
        from mewcode.jobs import windows
        limits = windows.EXTENDED_LIMIT()
        windows._check(windows._query_job(job.process._job, 9, c.byref(limits), c.sizeof(limits), None))
        assert limits.basic.flags & 0x200
        assert limits.job_memory == policy.memory_bytes
        if job.phase != "finished":
            await manager.kill(job.job_id)
        await manager.wait(job)
        assert job.cleanup_status == "succeeded"
        assert job.effective_resource_limits["memory_bytes"] == policy.memory_bytes
        assert job.peak_job_committed_bytes is not None
        record_property("job_memory_evidence", json.dumps({
            "limit_bytes": policy.memory_bytes,
            "children": evidence["children"] if evidence else None,
            "configured_limit_bytes": limits.job_memory,
            "flags": limits.basic.flags,
            "resource_limit_kind": job.resource_limit_kind,
            "evidence": job.resource_limit_evidence,
            "peak_job_committed_bytes": job.peak_job_committed_bytes,
        }))
    finally:
        await manager.cleanup_all()


async def test_W02_active_process_limit_applies_to_descendants(tmp_path, record_property):
    policy = ExecutionResourcePolicy(
        max_active=2, max_background=1, os_limits_enabled=True,
        memory_bytes=512 * 1024 * 1024, active_processes=4, cpu_percent=100,
    )
    manager = JobManager(str(tmp_path), "job-process-limit", resource_policy=policy)
    marker = tmp_path / "process-result.json"
    try:
        job = await _start_fixture(manager, "process-group", marker)
        def process_limit_observed():
            evidence = read_json(marker)
            return job.finish_reason is not None or bool(
                evidence and (evidence["attempted"] == 10 or evidence["errors"])
            )
        await until(process_limit_observed)
        evidence = read_json(marker)
        if evidence and evidence["errors"]:
            await until(lambda: job.process.active_count() <= policy.active_processes)
        active_count = job.process.active_count() if job.phase != "finished" else 0
        from mewcode.jobs import windows
        limits = windows.EXTENDED_LIMIT()
        windows._check(windows._query_job(job.process._job, 9, c.byref(limits), c.sizeof(limits), None))
        process_list = c.create_string_buffer(8 + 8 * 16)
        windows._check(windows._query_job(job.process._job, 3, process_list, c.sizeof(process_list), None))
        process_count = c.c_uint32.from_buffer(process_list, 4).value
        process_ids = [c.c_size_t.from_buffer(process_list, 8 + index * c.sizeof(c.c_size_t)).value
                       for index in range(process_count)]
        assert limits.basic.active_limit == policy.active_processes
        assert limits.basic.flags & 0x8
        assert active_count <= policy.active_processes and process_count <= policy.active_processes, {
            "active_count": active_count, "flags": limits.basic.flags,
            "active_limit": limits.basic.active_limit, "evidence": evidence,
            "finish_reason": job.finish_reason, "process_ids": process_ids,
            "process_list_count": process_count,
        }
        if evidence:
            assert evidence["errors"] or evidence["attempted"] < 10
        else:
            assert job.finish_reason == "resource_limited"
            assert "processes" in job.resource_limit_kind
        if job.phase != "finished":
            await manager.kill(job.job_id)
        await manager.wait(job)
        assert job.cleanup_status == "succeeded"
        assert job.resource_limit_kind in ("", "processes")
        record_property("job_process_evidence", json.dumps({
            "limit": policy.active_processes, "active_count_at_observation": active_count,
            "children_created": len(evidence["children"]) if evidence else None,
            "attempted": evidence["attempted"] if evidence else None,
            "creation_errors": evidence["errors"] if evidence else None,
            "finish_reason": job.finish_reason, "cleanup_status": job.cleanup_status,
        }))
    finally:
        await manager.cleanup_all()


async def _measure_cpu_share(tmp_path, name, capped, record_property=None):
    policy = ExecutionResourcePolicy(
        max_active=2, max_background=1, os_limits_enabled=capped,
        memory_bytes=1024 * 1024 * 1024, active_processes=128, cpu_percent=20,
    )
    manager = JobManager(str(tmp_path), name, resource_policy=policy)
    marker = tmp_path / f"{name}.json"
    try:
        job = await _start_fixture(manager, "cpu-group", marker, timeout=30)
        await until(lambda: read_json(marker) is not None or job.finish_reason is not None, timeout=30)
        assert read_json(marker) is not None, json.dumps({
            "capped": capped, "finish_reason": job.finish_reason,
            "exit_code": job.exit_code, "resource_limit_kind": job.resource_limit_kind,
            "resource_limit_evidence": job.resource_limit_evidence,
            "output_tail": job.tail(30),
        })
        await asyncio.sleep(3.2)
        usage = job.process.resource_usage()
        elapsed = time.time() - job.started_at
        logical_cpus = read_json(marker)["logical_cpus"]
        share_percent = usage["job_cpu_time_seconds"] / elapsed / logical_cpus * 100
        await manager.kill(job.job_id)
        await manager.wait(job)
        assert job.cleanup_status == "succeeded"
        return {"capped": capped, "share_percent": share_percent,
                "workers": read_json(marker)["workers"], "logical_cpus": logical_cpus}
    finally:
        await manager.cleanup_all()


async def test_W03_cpu_hard_cap_reduces_job_processor_share(tmp_path, record_property):
    baseline = await _measure_cpu_share(tmp_path, "cpu-baseline", False)
    capped = [await _measure_cpu_share(tmp_path, f"cpu-capped-{index}", True) for index in range(3)]
    assert baseline["share_percent"] > 25, baseline
    assert all(sample["share_percent"] <= 26 for sample in capped), capped
    assert sum(sample["share_percent"] for sample in capped) / len(capped) < baseline["share_percent"]
    record_property("job_cpu_evidence", json.dumps({"baseline": baseline, "capped_runs": capped}))
