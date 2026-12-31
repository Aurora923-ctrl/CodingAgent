"""Small per-session ledger for MCP calls whose remote outcome may be unknown."""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mewcode.teams.filelock import atomic_write_text

_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.RLock] = {}


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


@dataclass(frozen=True)
class OperationState:
    key: str
    tool_use_id: str
    in_flight: bool
    unknown: bool


class OperationStore:
    """Atomic same-process ledger; deliberately does not claim multi-process safety."""

    VERSION = 1

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = _lock_for(self.path)

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if raw.get("version") != self.VERSION or not isinstance(raw.get("operations"), dict):
                raise ValueError("unsupported MCP operation store format")
            operations = raw["operations"]
            for key, item in operations.items():
                if not isinstance(key, str) or not isinstance(item, dict):
                    raise ValueError("invalid MCP operation record")
                if not isinstance(item.get("tool_use_id"), str):
                    raise ValueError("invalid MCP operation id")
                if not isinstance(item.get("in_flight"), bool) or not isinstance(item.get("unknown"), bool):
                    raise ValueError("invalid MCP operation state")
            return operations
        except Exception as exc:
            raise RuntimeError(f"MCP recovery store is unreadable: {self.path.name}") from exc

    def _write(self, operations: dict[str, dict[str, Any]]) -> None:
        atomic_write_text(
            self.path,
            json.dumps({"version": self.VERSION, "operations": operations}, sort_keys=True),
        )

    def states(self) -> dict[str, OperationState]:
        with self._lock:
            operations = self._read()
            changed = False
            states: dict[str, OperationState] = {}
            for key, item in operations.items():
                if item["in_flight"] and item.get("pid") != os.getpid():
                    item["in_flight"] = False
                    item["unknown"] = True
                    changed = True
                states[key] = OperationState(
                    key, item["tool_use_id"], item["in_flight"], item["unknown"]
                )
            if changed:
                self._write(operations)
            return states

    def begin(self, key: str, tool_use_id: str, *, approved: bool = False) -> tuple[str, str | None]:
        """Return (started|in_flight|recovery_required, original id)."""
        with self._lock:
            operations = self._read()
            item = operations.get(key)
            if item and item["in_flight"]:
                if item.get("pid") == os.getpid():
                    return "in_flight", item["tool_use_id"]
                item["in_flight"] = False
                item["unknown"] = True
            if item and item["unknown"] and not approved:
                return "recovery_required", item["tool_use_id"]
            original_id = item["tool_use_id"] if item else tool_use_id
            operations[key] = {
                "tool_use_id": original_id,
                "in_flight": True,
                "unknown": bool(item and item["unknown"]),
                "pid": os.getpid(),
            }
            self._write(operations)
            return "started", original_id

    def finish(self, key: str, *, unknown: bool) -> None:
        with self._lock:
            operations = self._read()
            item = operations.get(key)
            if item is None:
                return
            if unknown or item["unknown"]:
                item["in_flight"] = False
                item["unknown"] = True
            else:
                operations.pop(key)
            self._write(operations)

    def has_unreadable_store(self) -> bool:
        try:
            self.states()
            return False
        except RuntimeError:
            return True
