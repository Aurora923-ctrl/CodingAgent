"""Reproducible execution lifecycle environment/snapshot/latency benchmark, without an LLM."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mewcode.jobs import JobManager
from mewcode.jobs.models import ExecutionLimits, ExecutionResourcePolicy


async def benchmark(output):
    rows, cancelled = [], []
    manager = JobManager(str(output / "benchmark"), "measurement")
    try:
        for _ in range(20):
            start = time.perf_counter()
            job = await manager.start("echo runner-benchmark", mode="foreground")
            created = time.perf_counter()
            await manager.wait(job.job_id)
            finished = time.perf_counter()
            assert job.exit_code == 0 and job.cleanup_status == "succeeded"
            rows.append({"start_ms": (created - start) * 1000,
                         "complete_ms": (finished - start) * 1000,
                         "cleanup_ms": job.cleanup_elapsed * 1000,
                         "tail_bytes": job.buffer_bytes, "log_bytes": job.log_bytes,
                         "effective_resource_limits": job.effective_resource_limits,
                         "peak_job_committed_bytes": job.peak_job_committed_bytes,
                         "job_cpu_time_seconds": job.job_cpu_time_seconds})
        for _ in range(5):
            command = f'"{sys.executable}" -c "import time; time.sleep(120)"'
            job = await manager.start(command)
            start = time.perf_counter()
            await manager.kill(job.job_id)
            cancelled.append((time.perf_counter() - start) * 1000)
            assert job.cleanup_status == "succeeded"
    finally:
        await manager.cleanup_all()
    result = {
        "condition": "same host; echo 20 runs; kill 5 runs; no pre-change baseline",
        "resource_policy": manager.resource_policy.__dict__,
        "runs": rows, "cancel_ms": cancelled,
        "summary": {
            "start_median_ms": statistics.median(row["start_ms"] for row in rows),
            "start_max_ms": max(row["start_ms"] for row in rows),
            "complete_median_ms": statistics.median(row["complete_ms"] for row in rows),
            "complete_max_ms": max(row["complete_ms"] for row in rows),
            "cancel_max_ms": max(cancelled),
            "residual_managed_workloads": sum(job.cleanup_status != "succeeded" for job in manager._jobs.values()),
        },
    }
    (output / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=".mewcode/acceptance/execution")
    output = (ROOT / parser.parse_args().output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment = {
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "architecture": platform.machine(),
        "windows": list(sys.getwindowsversion()) if sys.platform == "win32" else None,
        "shell": "cmd.exe /d /s /c" if sys.platform == "win32" else "/bin/sh",
        "dependencies": {name: version(name) for name in ("pytest", "pytest-asyncio", "textual", "pydantic", "anthropic", "openai")},
        "execution_limits": ExecutionLimits().__dict__,
        "execution_resource_policy": ExecutionResourcePolicy().__dict__,
        "snapshot_method": "sha256 per source file; no git revision required",
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    manifest = {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                for folder in ("mewcode", "tests") for path in (ROOT / folder).rglob("*.py")}
    for name in ("pyproject.toml", "uv.lock"):
        manifest[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    (output / "source-sha256.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    asyncio.run(benchmark(output))


if __name__ == "__main__":
    main()
