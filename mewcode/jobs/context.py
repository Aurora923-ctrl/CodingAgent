"""Trusted, call-scoped execution identity. Never populated from tool arguments."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class ExecutionContext:
    session_id: str
    agent_id: str
    parent_id: str | None = None
    turn_id: str = ""
    cwd: str = ""
    origin: str = "bash"
    task_id: str = ""


_current: ContextVar[ExecutionContext | None] = ContextVar("execution_context", default=None)


def current_context() -> ExecutionContext | None:
    return _current.get()


@contextmanager
def bind_context(context: ExecutionContext) -> Iterator[None]:
    token = _current.set(context)
    try:
        yield
    finally:
        _current.reset(token)
