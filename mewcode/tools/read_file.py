from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolResult, resolve_tool_path

if TYPE_CHECKING:
    from mewcode.tools.file_state_cache import FileStateCache


READ_DEDUP_MIN_LINES = 50
READ_DEDUP_MIN_CHARS = 2_000


class Params(BaseModel):
    file_path: str = Field(description="Absolute or relative path to the file to read")
    offset: int = Field(default=0, description="Line offset to start reading from (0-based)")
    limit: int = Field(default=2000, description="Maximum number of lines to read")
    force: bool = Field(
        default=False,
        description="Set to true to force returning full content even if unchanged since last read",
    )


class ReadFile(Tool):
    name = "ReadFile"
    description = "Read a file and return its contents with line numbers."
    params_model = Params
    category = "read"
    is_concurrency_safe = True


    def __init__(self, file_state_cache: FileStateCache | None = None) -> None:
        self._state_cache = file_state_cache


    async def execute(self, params: Params) -> ToolResult:
        path = resolve_tool_path(self.work_dir, params.file_path)
        if not path.exists():
            return ToolResult(output=f"Error: file not found: {params.file_path}", outcome="failed", error_code="not_found")
        if not path.is_file():
            return ToolResult(output=f"Error: not a file: {params.file_path}", outcome="not_started", error_code="precondition_failed")

        resolved = str(path.resolve())

        try:
            mtime_ns = path.stat().st_mtime_ns
            text = path.read_text(encoding="utf-8")
        except Exception as e:
            return ToolResult(output=f"Error reading file: {e}", outcome="failed", error_code="execution_failed")

        lines = text.splitlines()
        end_line = min(len(lines), params.offset + params.limit)
        selected = lines[params.offset : end_line]
        numbered = [f"{i + params.offset + 1}\t{line}" for i, line in enumerate(selected)]
        output = "\n".join(numbered)

        if self._state_cache:
            if (
                not params.force
                and (len(selected) >= READ_DEDUP_MIN_LINES or len(output) >= READ_DEDUP_MIN_CHARS)
                and self._state_cache.was_read_unchanged(resolved, mtime_ns, params.offset, end_line)
            ):
                return ToolResult(
                    output=(
                        f"[File unchanged since last read in this session "
                        f"({len(lines)} lines total, requested lines {params.offset + 1}-{end_line}). "
                        "Refer to the earlier ReadFile output in conversation history; "
                        "pass force=true if you need the full text again.]"
                    )
                )
            self._state_cache.record_read_range(resolved, mtime_ns, params.offset, end_line)

        return ToolResult(output=output)
