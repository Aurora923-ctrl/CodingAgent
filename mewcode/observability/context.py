"""Trace/Span 上下文与 ID 生成。"""

from __future__ import annotations

import uuid
from dataclasses import dataclass


def new_trace_id() -> str:
    return uuid.uuid4().hex


def new_span_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass
class TraceContext:
    trace_id: str
    span_id: str
    parent_span_id: str | None = None

    @classmethod
    def root(cls) -> "TraceContext":
        return cls(
            trace_id=new_trace_id(),
            span_id=new_span_id(),
            parent_span_id=None,
        )

    def child(self) -> "TraceContext":
        return type(self)(
            trace_id=self.trace_id,
            span_id=new_span_id(),
            parent_span_id=self.span_id,
        )
