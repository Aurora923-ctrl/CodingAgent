"""可观测性核心数据模型，概念对齐 OpenTelemetry GenAI Semantic Conventions。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SpanKind(str, Enum):
    SESSION = "session"
    LLM = "llm"
    TOOL = "tool"
    COMPACT = "compact"


class SpanStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    UNSET = "unset"


@dataclass
class SpanEvent:
    name: str
    timestamp_unix_ns: int
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Span:
    span_id: str
    trace_id: str
    parent_span_id: str | None
    name: str
    kind: SpanKind
    start_time_unix_ns: int
    end_time_unix_ns: int | None = None
    duration_ms: float | None = None
    status: SpanStatus = SpanStatus.UNSET
    status_message: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kind"] = self.kind.value
        data["status"] = self.status.value
        return data


@dataclass
class Resource:
    mewcode_version: str
    python_version: str
    os_name: str
    os_version: str
    architecture: str
    provider_name: str
    protocol: str
    model: str
    work_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
