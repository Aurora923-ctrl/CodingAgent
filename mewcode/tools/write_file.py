from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolErrorCode, ToolResult, resolve_tool_path
from mewcode.tools.diagnostics import run_post_edit_diagnostics

if TYPE_CHECKING:
    from mewcode.tools.file_state_cache import FileStateCache


class Params(BaseModel):
    file_path: str = Field(description="Path to the file to write")
    content: str = Field(description="Content to write to the file")


class WriteFile(Tool):
    name = "WriteFile"
    description = (
        "Write content to a file, creating parent directories if needed. Overwrites existing files.\n"
        "You MUST read existing files with ReadFile before overwriting them. This tool will fail otherwise."
    )
    params_model = Params
    category = "write"


    def __init__(self, file_history: Any = None, file_state_cache: FileStateCache | None = None) -> None:
        self.file_history = file_history
        self._state_cache = file_state_cache


    async def execute(self, params: Params) -> ToolResult:
        path = resolve_tool_path(self.work_dir, params.file_path).resolve()

        if self._state_cache and path.exists():
            resolved = str(path.resolve())
            ok, err_msg = self._state_cache.check(resolved)
            if not ok:
                return ToolResult.not_started(err_msg, ToolErrorCode.PRECONDITION_FAILED)

        if self.file_history is not None:
            try:
                self.file_history.track_edit(str(path))
            except Exception:
                return ToolResult.not_started(
                    "File history could not create a pre-edit backup; file was not changed.",
                    ToolErrorCode.PRECONDITION_FAILED,
                )

        eol = "\n"
        if path.exists():
            try:
                with path.open("r", encoding="utf-8", newline="") as fh:
                    existing_raw = fh.read()
                if "\r\n" in existing_raw:
                    eol = "\r\n"
            except Exception:
                pass

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            norm_content = params.content.replace("\r\n", "\n")
            out_content = norm_content.replace("\n", "\r\n") if eol == "\r\n" else norm_content
            with path.open("w", encoding="utf-8", newline="") as fh:
                fh.write(out_content)
        except Exception:
            if self._state_cache:
                self._state_cache.invalidate(str(path))
            return ToolResult.unknown(
                "File write was interrupted; verify the file contents before retrying.",
                ToolErrorCode.EXECUTION_FAILED,
            )
        diagnostics = await run_post_edit_diagnostics(path)
        if self._state_cache:
            try:
                self._state_cache.update(str(path))
            except Exception:
                self._state_cache.invalidate(str(path))
                msg = (
                    f"Successfully wrote to {params.file_path}; "
                    "cached read state was invalidated. Read the file again before editing."
                )
                if diagnostics:
                    msg += f"\n\n{diagnostics}"
                return ToolResult(output=msg)
        msg = f"Successfully wrote to {params.file_path}"
        if diagnostics:
            msg += f"\n\n{diagnostics}"
        return ToolResult(output=msg)
