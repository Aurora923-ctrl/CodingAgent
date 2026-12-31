from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
from pathlib import Path

from pydantic import BaseModel, Field

from mewcode.tools.base import SKIP_DIRS, Tool, ToolErrorCode, ToolResult, resolve_tool_path

_MAX_FILE_BYTES = 2 * 1024 * 1024


class Params(BaseModel):
    pattern: str = Field(description="Regex pattern to search for")
    path: str = Field(default=".", description="Base directory or file to search from")
    include: str = Field(default="", description="Glob filter for filenames (e.g. '*.py')")
    max_results: int = Field(default=200, gt=0, le=2000, description="Maximum matching lines to return")


def _grep_python_sync(
    base: Path,
    regex: re.Pattern[str],
    include: str,
    max_results: int,
) -> tuple[list[str], bool]:
    """带原地目录剪枝的非阻塞兜底搜索（供无 ripgrep 环境使用，通过 to_thread 执行）。"""
    results: list[str] = []
    truncated = False

    def _scan_file(file_path: Path, display_path: str) -> bool:
        nonlocal truncated
        try:
            if file_path.stat().st_size > _MAX_FILE_BYTES:
                return False
            raw = file_path.read_bytes()
        except OSError:
            return False
        if b"\x00" in raw[:4096]:
            return False
        text = raw.decode("utf-8", errors="ignore")
        for line_num, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                results.append(f"{display_path}:{line_num}:{line}")
                if len(results) >= max_results:
                    truncated = True
                    return True
        return False

    if base.is_file():
        _scan_file(base, base.name)
        return results, truncated

    inc_pattern = include.strip()
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        files.sort()
        root_path = Path(root)
        for fname in files:
            fp = root_path / fname
            rel = fp.relative_to(base).as_posix()
            if inc_pattern and not (
                fnmatch.fnmatch(fname, inc_pattern) or fnmatch.fnmatch(rel, inc_pattern)
            ):
                continue
            if _scan_file(fp, rel):
                return results, truncated
    return results, truncated


async def _grep_with_ripgrep(
    rg_bin: str,
    base: Path,
    pattern: str,
    include: str,
    max_results: int,
) -> tuple[list[str], bool] | None:
    cmd = [
        rg_bin,
        "--line-number",
        "--no-heading",
        "--color",
        "never",
        "--max-filesize",
        "2M",
    ]
    if base.is_dir():
        cmd.append("--with-filename")
    if include.strip():
        cmd.extend(["--glob", include.strip()])
    for skip in sorted(SKIP_DIRS):
        cmd.extend(["--glob", f"!{skip}/**"])
    cmd.extend(["-e", pattern])

    cwd: str | None = None
    if base.is_file():
        cmd.append(str(base))
    else:
        cwd = str(base)
        cmd.append(".")

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError:
        return None

    results: list[str] = []
    truncated = False
    assert proc.stdout is not None
    try:
        while True:
            raw_line = await proc.stdout.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("./") or line.startswith(".\\"):
                line = line[2:]
            results.append(line)
            if len(results) >= max_results:
                truncated = True
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                break
        await proc.wait()
    except Exception:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        return None

    # rg exit code 2 表示正则/IO错误，交由 Python 兜底或忽略
    if not truncated and proc.returncode not in (0, 1):
        return None
    return results, truncated


class Grep(Tool):
    name = "Grep"
    description = (
        "Search file contents using a regex pattern, returning file:line:content matches. "
        "Uses ripgrep asynchronously when available and respects .gitignore."
    )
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
            regex = re.compile(params.pattern)
        except re.error as e:
            return ToolResult.not_started(
                f"Error: invalid regex: {e}", ToolErrorCode.INVALID_ARGUMENTS
            )

        rg_bin = shutil.which("rg")
        outcome: tuple[list[str], bool] | None = None
        if rg_bin:
            outcome = await _grep_with_ripgrep(
                rg_bin, base, params.pattern, params.include, params.max_results
            )

        if outcome is None:
            outcome = await asyncio.to_thread(
                _grep_python_sync, base, regex, params.include, params.max_results
            )

        results, truncated = outcome
        if not results:
            return ToolResult(output="No matches found.")

        output = "\n".join(results)
        if truncated:
            output += (
                f"\n... (truncated at {params.max_results} matches; "
                "narrow your pattern, path, or include filter)"
            )
        return ToolResult(output=output)
