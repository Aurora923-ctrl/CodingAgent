from __future__ import annotations

import asyncio
import fnmatch
import os
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field

from mewcode.tools.base import SKIP_DIRS, Tool, ToolErrorCode, ToolResult, resolve_tool_path


class Params(BaseModel):
    pattern: str = Field(description="Glob pattern to match (e.g. '**/*.py')")
    path: str = Field(default=".", description="Base directory to search from")
    max_results: int = Field(default=500, gt=0, le=5000, description="Maximum file paths to return")


def _matches_glob(rel_posix: str, filename: str, pattern: str) -> bool:
    norm_pat = pattern.replace("\\", "/").lstrip("./")
    if not norm_pat:
        return True
    if "/" not in norm_pat:
        return fnmatch.fnmatch(filename, norm_pat)
    # 兼容 "**/*.py" 匹配根目录文件（PurePosixPath("a.py").match("**/*.py") 为 True）
    if PurePosixPath(rel_posix).match(norm_pat):
        return True
    if norm_pat.startswith("**/") and fnmatch.fnmatch(rel_posix, norm_pat[3:]):
        return True
    return fnmatch.fnmatch(rel_posix, norm_pat)


def _glob_walk_sync(base: Path, pattern: str, max_results: int) -> tuple[list[str], bool]:
    """原地剪枝 os.walk（跳过 node_modules/.venv/.git），按修改时间倒序返回。"""
    matched: list[tuple[float, str]] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        root_path = Path(root)
        for fname in files:
            fp = root_path / fname
            rel = fp.relative_to(base).as_posix()
            if _matches_glob(rel, fname, pattern):
                try:
                    mtime = fp.stat().st_mtime
                except OSError:
                    mtime = 0.0
                matched.append((mtime, rel))

    matched.sort(key=lambda item: (-item[0], item[1]))
    truncated = len(matched) > max_results
    return [rel for _, rel in matched[:max_results]], truncated


class Glob(Tool):
    name = "Glob"
    description = "Find files matching a glob pattern, returning relative paths sorted by recent modification."
    params_model = Params
    category = "read"
    is_concurrency_safe = True
    can_start_during_model_stream = True

    async def execute(self, params: Params) -> ToolResult:
        base = resolve_tool_path(self.work_dir, params.path)
        if not base.exists():
            return ToolResult.failure(
                f"Error: path not found: {params.path}", ToolErrorCode.NOT_FOUND
            )

        try:
            matches, truncated = await asyncio.to_thread(
                _glob_walk_sync, base, params.pattern, params.max_results
            )
        except Exception as e:
            return ToolResult.failure(f"Error: {e}", ToolErrorCode.EXECUTION_FAILED)

        if not matches:
            return ToolResult(output="No files matched the pattern.")
        output = "\n".join(matches)
        if truncated:
            output += (
                f"\n... (truncated at {params.max_results} files; "
                "narrow your pattern or path)"
            )
        return ToolResult(output=output)
