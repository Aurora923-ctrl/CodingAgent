"""Post-Edit 轻量静态诊断闭环。

在 EditFile / WriteFile 落盘后毫秒级检查致命语法与未定义符号错误：
1. 对 Python 文件先做零开销 ast.parse 语法校验（<1ms）；
2. 若语法合法且本机/虚拟环境存在 ruff，异步执行高信噪比子集检查
   （仅 E9/F63/F7/F82：语法错、未定义变量、无效语法结构），超时 3s 静默降级。
"""
from __future__ import annotations

import ast
import asyncio
import shutil
import sys
from pathlib import Path

_RUFF_TIMEOUT_SECONDS = 3.0
_MAX_DIAGNOSTIC_LINES = 10


def _find_ruff() -> str | None:
    # 优先查找当前 Python 环境（.venv/Scripts/ruff.exe 或 .venv/bin/ruff），再查 PATH
    venv_dir = Path(sys.executable).resolve().parent
    for candidate in ("ruff.exe", "ruff"):
        p = venv_dir / candidate
        if p.is_file():
            return str(p)
    return shutil.which("ruff")


def _check_python_ast(path: Path) -> str:
    try:
        source = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        loc = f"line {exc.lineno}" if exc.lineno else "unknown line"
        if exc.offset:
            loc += f", col {exc.offset}"
        snippet = f"\n  {exc.text.rstrip()}" if exc.text else ""
        return (
            "[Post-Edit Diagnostics]\n"
            f"SyntaxError at {loc}: {exc.msg}{snippet}"
        )
    return ""


async def _check_python_ruff(path: Path) -> str:
    ruff_bin = _find_ruff()
    if not ruff_bin:
        return ""
    try:
        proc = await asyncio.create_subprocess_exec(
            ruff_bin,
            "check",
            "--select",
            "E9,F63,F7,F82",
            "--no-fix",
            "--output-format",
            "concise",
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(
            proc.communicate(), timeout=_RUFF_TIMEOUT_SECONDS
        )
    except (OSError, asyncio.TimeoutError):
        return ""

    if proc.returncode != 1:
        return ""

    lines = [
        ln.strip()
        for ln in stdout.decode("utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.startswith("Found ")
    ]
    if not lines:
        return ""
    shown = lines[:_MAX_DIAGNOSTIC_LINES]
    extra = len(lines) - len(shown)
    body = "\n".join(shown)
    if extra > 0:
        body += f"\n... (+{extra} more diagnostic(s))"
    return f"[Post-Edit Diagnostics (ruff)]\n{body}"


async def run_post_edit_diagnostics(path: Path) -> str:
    """对刚写入的代码文件执行轻量静态诊断，无问题或不支持的语言返回空串。"""
    if path.suffix.lower() != ".py" or not path.is_file():
        return ""
    ast_err = await asyncio.to_thread(_check_python_ast, path)
    if ast_err:
        return ast_err
    return await _check_python_ruff(path)
