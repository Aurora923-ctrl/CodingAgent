"""Execution-local identity and matching helpers for MCP recovery."""
from __future__ import annotations

import contextvars
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Iterator

from mewcode.mcp.operation_store import OperationStore


@dataclass
class RecoveryScope:
    work_dir: str
    session_id: str
    tool_use_id: str
    approved_key: str | None = None
    _approval_consumed: bool = False
    retry_authorizer: Callable[[], Awaitable[bool]] | None = None

    @property
    def store(self) -> OperationStore:
        session = self.session_id or "default"
        # ensure_session_dir points at tool-results, which compaction removes.
        path = Path(self.work_dir) / ".mewcode" / "sessions" / session / "mcp_operations.json"
        return OperationStore(path)

    def consume_approval(self, key: str) -> bool:
        if self.approved_key != key or self._approval_consumed:
            return False
        self._approval_consumed = True
        return True


_SCOPE: contextvars.ContextVar[RecoveryScope | None] = contextvars.ContextVar(
    "mewcode_mcp_recovery_scope", default=None
)


def current_scope() -> RecoveryScope | None:
    return _SCOPE.get()


@contextmanager
def bind_recovery_scope(scope: RecoveryScope) -> Iterator[None]:
    token = _SCOPE.set(scope)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def operation_key(server: str, tool: str, arguments: dict) -> str:
    payload = json.dumps(
        [server, tool, arguments], sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
