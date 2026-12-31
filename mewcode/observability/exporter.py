"""JSONL 导出器：同步入队 + 后台批量异步写盘。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from mewcode.observability.models import Resource, Span


class JsonlExporter:
    def __init__(
        self,
        session_id: str,
        work_dir: str,
        resource: Resource,
        flush_interval: float = 1.0,
        trace_root: str | Path | None = None,
    ) -> None:
        base_dir = (
            Path(trace_root)
            if trace_root is not None
            else Path(work_dir) / ".mewcode" / "traces"
        )
        self._dir = base_dir / session_id
        self._trace_path = self._dir / "trace.jsonl"
        self._resource_path = self._dir / "resource.json"
        self._flush_interval = flush_interval
        self._buffer: list[Span] = []
        self._lock = asyncio.Lock()
        self._flush_task: asyncio.Task[None] | None = None
        self._closed = False

        self._dir.mkdir(parents=True, exist_ok=True)
        self._resource_path.write_text(
            json.dumps(resource.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @property
    def trace_dir(self) -> Path:
        return self._dir

    def start(self) -> None:
        self._flush_task = asyncio.create_task(self._flush_loop())

    def enqueue(self, span: Span) -> None:
        """同步入队，仅内存操作，不阻塞事件循环；写盘由后台任务完成。"""
        if self._closed:
            return
        self._buffer.append(span)

    async def _flush_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self._flush_interval)
            await self.flush()

    async def flush(self) -> None:
        async with self._lock:
            if not self._buffer:
                return
            spans = self._buffer
            self._buffer = []
        payload = (
            "\n".join(json.dumps(s.to_dict(), ensure_ascii=False) for s in spans)
            + "\n"
        )
        await asyncio.to_thread(self._append, payload)

    def _append(self, payload: str) -> None:
        with self._trace_path.open("a", encoding="utf-8") as f:
            f.write(payload)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._flush_task is not None:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except BaseException:
                pass
        await self.flush()
