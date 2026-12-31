"""A separate controller that the acceptance observer is allowed to kill."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mewcode.jobs import JobManager
from mewcode.jobs import windows


def signal_and_hold(path, **data):
    Path(path).write_text(json.dumps(data))
    while True:
        time.sleep(1)


async def main():
    stage, directory = sys.argv[1:3]
    directory = Path(directory)
    original_create = windows._create
    if stage in ("prepared", "created"):
        def create(*args):
            if stage == "prepared":
                signal_and_hold(directory / "controller-ready.json", stage=stage)
            result = original_create(*args)
            if result:
                signal_and_hold(directory / "controller-ready.json", stage=stage)
            return result
        windows._create = create
    manager = JobManager(str(directory), "crash-test")
    fixture = Path(__file__).with_name("execution_workload.py")
    command = subprocess.list2cmdline([sys.executable, str(fixture), "tree", str(directory / "service.json")])
    job = await manager.start(command)
    if stage == "nested":
        await manager.kill(job.job_id)
        Path(directory / "nested-result.json").write_text(json.dumps(job.to_status_dict()))
        await manager.cleanup_all()
        return
    (directory / "controller-ready.json").write_text(json.dumps({"stage": stage, "root_pid": job.process.pid}))
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
