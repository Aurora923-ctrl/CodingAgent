from __future__ import annotations

import difflib
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolErrorCode, ToolResult, resolve_tool_path
from mewcode.tools.diagnostics import run_post_edit_diagnostics
from mewcode.tools.diff import build_diff

if TYPE_CHECKING:
    from mewcode.tools.file_state_cache import FileStateCache


class EditOperation(BaseModel):
    old_string: str = Field(description="The exact string to find and replace")
    new_string: str = Field(description="The replacement string")
    replace_all: bool = Field(
        default=False,
        description="Replace all occurrences of old_string instead of requiring uniqueness",
    )


class Params(BaseModel):
    file_path: str = Field(description="Path to the file to edit")
    old_string: str = Field(
        default="",
        description="The exact string to find and replace (must be unique unless replace_all=true)",
    )
    new_string: str = Field(default="", description="The replacement string")
    replace_all: bool = Field(
        default=False,
        description="Replace all occurrences of old_string in the file",
    )
    edits: list[EditOperation] | None = Field(
        default=None,
        description="Optional list of atomic edits applied sequentially to this file",
    )


def _find_trailing_ws_matches(content: str, target: str) -> list[tuple[int, int]]:
    """按行尾空白归一化匹配，返回原内容中匹配的 (start_line_idx, end_line_idx) 列表。"""
    target_lines = target.split("\n")
    if not target_lines:
        return []
    norm_target = [ln.rstrip() for ln in target_lines]
    content_lines = content.split("\n")
    window = len(norm_target)
    if window > len(content_lines):
        return []
    matches: list[tuple[int, int]] = []
    for i in range(len(content_lines) - window + 1):
        if [ln.rstrip() for ln in content_lines[i : i + window]] == norm_target:
            matches.append((i, i + window))
    return matches


def _closest_snippet(content: str, target: str, min_ratio: float = 0.55) -> str:
    """用 difflib 定位最接近目标文本的行窗口，帮助模型一轮自愈。"""
    target_lines = target.splitlines()
    content_lines = content.splitlines()
    if not target_lines or not content_lines:
        return ""
    window = min(len(target_lines), len(content_lines))
    best_ratio = 0.0
    best_start = -1
    norm_target = "\n".join(ln.strip() for ln in target_lines)

    for i in range(len(content_lines) - window + 1):
        cand = "\n".join(ln.strip() for ln in content_lines[i : i + window])
        ratio = difflib.SequenceMatcher(None, norm_target, cand).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_start = i

    if best_ratio < min_ratio or best_start < 0:
        return ""

    start = max(0, best_start - 1)
    end = min(len(content_lines), best_start + window + 1)
    numbered = [f"{idx + 1}\t{content_lines[idx]}" for idx in range(start, end)]
    return (
        f"\nClosest match in file (lines {start + 1}-{end}, similarity {best_ratio:.0%}):\n"
        + "\n".join(numbered)
    )


def _apply_single_op(content: str, op: EditOperation) -> tuple[str | None, str]:
    norm_old = op.old_string.replace("\r\n", "\n")
    norm_new = op.new_string.replace("\r\n", "\n")
    if not norm_old:
        return None, "Error: old_string must be non-empty"

    count = content.count(norm_old)
    if count == 1 or (count > 1 and op.replace_all):
        return (
            content.replace(norm_old, norm_new)
            if op.replace_all
            else content.replace(norm_old, norm_new, 1)
        ), ""

    if count > 1:
        return (
            None,
            f"Error: old_string found {count} times, must be unique "
            "(provide more surrounding context or set replace_all=true)",
        )

    # 降级：行尾空白归一化匹配（仅当结果唯一或显式 replace_all 时放行，避免误改）
    ws_matches = _find_trailing_ws_matches(content, norm_old)
    if len(ws_matches) == 1 or (len(ws_matches) > 1 and op.replace_all):
        lines = content.split("\n")
        new_lines = norm_new.split("\n")
        for start, end in reversed(ws_matches):
            lines[start:end] = new_lines
        return "\n".join(lines), ""
    if len(ws_matches) > 1:
        return (
            None,
            f"Error: old_string matched {len(ws_matches)} times after ignoring trailing whitespace; "
            "must be unique (provide more context or set replace_all=true)",
        )

    hint = _closest_snippet(content, norm_old)
    return None, f"Error: old_string not found in file.{hint}"


class EditFile(Tool):
    name = "EditFile"
    description = (
        "Replace an exact string (or atomic batch of edits) in a file. "
        "By default old_string must appear exactly once unless replace_all=true.\n"
        "You MUST read the file with ReadFile before editing. This tool will fail otherwise."
    )
    params_model = Params
    category = "write"

    def __init__(self, file_history: Any = None, file_state_cache: FileStateCache | None = None) -> None:
        self.file_history = file_history
        self._state_cache = file_state_cache

    async def execute(self, params: Params) -> ToolResult:
        path = resolve_tool_path(self.work_dir, params.file_path).resolve()
        if not path.exists():
            return ToolResult.not_started(
                f"Error: file not found: {params.file_path}", ToolErrorCode.NOT_FOUND
            )

        if self._state_cache:
            resolved = str(path.resolve())
            ok, err_msg = self._state_cache.check(resolved)
            if not ok:
                return ToolResult.not_started(err_msg, ToolErrorCode.PRECONDITION_FAILED)

        operations: list[EditOperation]
        if params.edits:
            operations = list(params.edits)
        elif params.old_string:
            operations = [
                EditOperation(
                    old_string=params.old_string,
                    new_string=params.new_string,
                    replace_all=params.replace_all,
                )
            ]
        else:
            return ToolResult.not_started(
                "Error: either 'old_string' or non-empty 'edits' must be provided",
                ToolErrorCode.INVALID_ARGUMENTS,
            )

        try:
            with path.open("r", encoding="utf-8", newline="") as fh:
                raw_content = fh.read()
        except Exception:
            return ToolResult.not_started(
                "File could not be read; no replacement was attempted.",
                ToolErrorCode.PRECONDITION_FAILED,
            )

        eol = "\r\n" if "\r\n" in raw_content else "\n"
        content = raw_content.replace("\r\n", "\n")

        # 原子化在内存中顺序应用所有 hunk；任一失败则零落盘
        new_content = content
        for idx, op in enumerate(operations):
            updated, err = _apply_single_op(new_content, op)
            if updated is None:
                prefix = f"Edit #{idx + 1} failed: " if len(operations) > 1 else ""
                return ToolResult.not_started(
                    f"{prefix}{err}", ToolErrorCode.PRECONDITION_FAILED
                )
            new_content = updated

        if self.file_history is not None:
            try:
                self.file_history.track_edit(str(path))
            except Exception:
                return ToolResult.not_started(
                    "File history could not create a pre-edit backup; file was not changed.",
                    ToolErrorCode.PRECONDITION_FAILED,
                )

        out_content = new_content.replace("\n", "\r\n") if eol == "\r\n" else new_content
        try:
            with path.open("w", encoding="utf-8", newline="") as fh:
                fh.write(out_content)
        except Exception:
            if self._state_cache:
                self._state_cache.invalidate(str(path))
            return ToolResult.unknown(
                "File write was interrupted; verify the file contents before retrying.",
                ToolErrorCode.EXECUTION_FAILED,
            )

        cache_warning = False
        if self._state_cache:
            try:
                self._state_cache.update(str(path))
            except Exception:
                self._state_cache.invalidate(str(path))
                cache_warning = True

        diagnostics = await run_post_edit_diagnostics(path)

        try:
            diff = build_diff(content, new_content)
        except Exception:
            msg = f"Updated {params.file_path}; diff display failed. Read the file again before editing."
            if diagnostics:
                msg += f"\n\n{diagnostics}"
            return ToolResult(output=msg)

        addition_word = "addition" if diff.additions == 1 else "additions"
        removal_word = "removal" if diff.removals == 1 else "removals"
        summary = (
            f"Updated {params.file_path} with {diff.additions} {addition_word} "
            f"and {diff.removals} {removal_word}"
        )
        output = f"{summary}\n{diff.text}"
        if cache_warning:
            output += "\nCached read state was invalidated; read the file again before editing."
        if diagnostics:
            output += f"\n\n{diagnostics}"
        return ToolResult(output=output)
