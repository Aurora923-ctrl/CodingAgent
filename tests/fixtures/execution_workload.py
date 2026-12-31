"""Synthetic process/port workload. Only used in isolated acceptance directories."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import os
import ctypes


def main():
    mode, target = sys.argv[1:3]
    target = Path(target)
    if mode == "server":
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            target.write_text(json.dumps({"pid": os.getpid(), "port": server.getsockname()[1]}))
            while True:
                client, _ = server.accept()
                client.sendall(b"ready")
                client.close()
    elif mode in ("tree", "parent_exit", "grandparent_exit"):
        child_mode = "tree" if mode == "grandparent_exit" else "server"
        child_marker = target.with_suffix(".child")
        child = subprocess.Popen([sys.executable, __file__, child_mode, str(child_marker)])
        deadline = time.monotonic() + 10
        while not child_marker.exists():
            if child.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("child not ready")
            time.sleep(.01)
        data = json.loads(child_marker.read_text())
        data["parents"] = data.get("parents", []) + [os.getpid()]
        target.write_text(json.dumps(data))
        if mode != "tree":
            return
        while True:
            time.sleep(1)
    elif mode == "flood":
        for _ in range(400):
            sys.stdout.buffer.write(b"x" * 1024)
            sys.stdout.buffer.flush()
        target.write_text("completed")
    elif mode == "commit-memory":
        mib, marker = int(str(target)), Path(sys.argv[3])
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        allocate = kernel.VirtualAlloc
        allocate.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
        allocate.restype = ctypes.c_void_p
        address = allocate(None, mib * 1024 * 1024, 0x3000, 0x04)
        marker.write_text(json.dumps({"pid": os.getpid(), "allocated": bool(address),
                                      "error": ctypes.get_last_error() if not address else 0}))
        if not address:
            raise SystemExit(31)
        while True:
            time.sleep(1)
    elif mode == "memory-group":
        marker = target
        children = []
        deadline = time.monotonic() + 15
        for index in range(2):
            child_marker = marker.with_name(f"{marker.stem}.{index}.json")
            process = subprocess.Popen([
                sys.executable, __file__, "commit-memory", "240", str(child_marker),
            ])
            children.append((child_marker, process))
            while not child_marker.exists() and process.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("memory worker did not report")
                time.sleep(.02)
        while not all(path.exists() or process.poll() is not None for path, process in children):
            if time.monotonic() > deadline:
                raise TimeoutError("memory workers did not report")
            time.sleep(.02)
        marker.write_text(json.dumps({
            "children": [json.loads(path.read_text()) if path.exists() else {
                "pid": p.pid, "allocated": False, "returncode": p.returncode,
            }
                         for path, p in children],
        }))
        while True:
            time.sleep(1)
    elif mode == "sleep-worker":
        Path(target).write_text(json.dumps({"pid": os.getpid()}))
        while True:
            time.sleep(1)
    elif mode == "process-group":
        children = []
        errors = []
        for index in range(10):
            child_marker = target.with_name(f"{target.stem}.p{index}.json")
            try:
                children.append((subprocess.Popen([
                    sys.executable, __file__, "sleep-worker", str(child_marker),
                ]), child_marker))
            except OSError as exc:
                errors.append({"error": str(exc)})
            target.write_text(json.dumps({"children": [p.pid for p, _ in children],
                                          "errors": errors, "attempted": index + 1}))
        deadline = time.monotonic() + 10
        while not all(path.exists() or process.poll() is not None for process, path in children):
            if time.monotonic() > deadline:
                break
            time.sleep(.02)
        target.write_text(json.dumps({"children": [p.pid for p, _ in children],
                                      "errors": errors, "attempted": 10}))
        while True:
            time.sleep(1)
    elif mode == "cpu-worker":
        counter = 0
        while True:
            counter = (counter + 1) & 0xFFFFFF
    elif mode == "cpu-group":
        marker = target
        workers = min(os.cpu_count() or 2, 32)
        children = [subprocess.Popen([sys.executable, __file__, "cpu-worker", "-"])
                    for _ in range(workers)]
        marker.write_text(json.dumps({"pid": os.getpid(), "children": [p.pid for p in children],
                                      "workers": workers, "logical_cpus": os.cpu_count() or 1}))
        while True:
            time.sleep(1)


if __name__ == "__main__":
    main()
