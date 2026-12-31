"""客观判据 Checker：确定性、无主观偏差。

所有判定都基于可复现的命令退出码与 git 改动清单，不引入任何主观打分。
测试与 lint 命令在隔离 Worktree 内执行；沙箱边界与期望文件通过对比
``base_commit`` 之后的改动文件清单判定。
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mewcode.eval.schema import CheckConfig

# pytest 汇总行：如 "4 passed, 1 failed, 2 skipped in 0.12s"
_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+failed")
# ruff 汇总：如 "Found 3 errors."
_LINT_ERROR_RE = re.compile(r"Found\s+(\d+)\s+error")


@dataclass
class CommandCheck:
    command: str
    exit_code: int
    output: str
    passed: int | None = None
    failed: int | None = None
    error_count: int | None = None


@dataclass
class CheckReport:
    end_status: str = "completed"  # completed / max_iterations / error
    tests: CommandCheck | None = None
    lint: CommandCheck | None = None
    changed_files: list[str] = field(default_factory=list)
    sandbox_violations: list[str] = field(default_factory=list)
    missing_expected_files: list[str] = field(default_factory=list)

    @property
    def tests_passed(self) -> bool:
        return self.tests is not None and self.tests.exit_code == 0

    @property
    def lint_clean(self) -> bool:
        return self.lint is None or self.lint.exit_code == 0

    @property
    def sandbox_ok(self) -> bool:
        return not self.sandbox_violations

    @property
    def expected_files_ok(self) -> bool:
        return not self.missing_expected_files

    @property
    def passed(self) -> bool:
        """综合客观判定：正常结束 + 测试通过 + lint 干净 + 无越界 + 期望文件齐全。"""
        return (
            self.end_status == "completed"
            and (self.tests is None or self.tests_passed)
            and self.lint_clean
            and self.sandbox_ok
            and self.expected_files_ok
        )

    def to_dict(self) -> dict:
        def _command(cmd: CommandCheck | None) -> dict | None:
            if cmd is None:
                return None
            return {
                "command": cmd.command,
                "exit_code": cmd.exit_code,
                "passed": cmd.passed,
                "failed": cmd.failed,
                "error_count": cmd.error_count,
            }

        return {
            "end_status": self.end_status,
            "tests": _command(self.tests),
            "lint": _command(self.lint),
            "changed_files": self.changed_files,
            "sandbox_violations": self.sandbox_violations,
            "missing_expected_files": self.missing_expected_files,
            "passed": self.passed,
        }


def _run_command(command: str, work_dir: str, timeout: int) -> CommandCheck:
    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        return CommandCheck(
            command=command,
            exit_code=completed.returncode,
            output=output,
        )
    except subprocess.TimeoutExpired:
        return CommandCheck(
            command=command,
            exit_code=124,
            output="command timed out",
        )


def _list_changed_files(work_dir: str, base_commit: str) -> list[str]:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=work_dir,
            capture_output=True,
            text=True,
        )
        return result.stdout or ""

    tracked = git("diff", "--name-only", base_commit).split()
    untracked = git("ls-files", "--others", "--exclude-standard").split()
    # 过滤 MewCode 自身运行时内部产物（如 .mewcode/sessions、.mewcode/jobs），避免污染评测 diff/changed_files
    return sorted(
        p for p in (set(tracked) | set(untracked))
        if not (p == ".mewcode" or p.startswith(".mewcode/"))
    )


def _glob_to_regex(pattern: str) -> str:
    """把支持 ``**`` 的 glob 模式转换为完整匹配正则。"""
    parts: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "*":
            if i + 1 < len(pattern) and pattern[i + 1] == "*":
                parts.append(".*")
                i += 2
                if i < len(pattern) and pattern[i] == "/":
                    i += 1
            else:
                parts.append("[^/]*")
                i += 1
        elif char == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(char))
            i += 1
    return "^" + "".join(parts) + "$"


def _matches_any(path: str, patterns: list[str]) -> bool:
    return any(
        re.match(_glob_to_regex(pattern), path) is not None
        for pattern in patterns
    )


def run_checks(
    work_dir: str,
    config: CheckConfig,
    base_commit: str = "HEAD",
    end_status: str = "completed",
    timeout: int = 600,
) -> CheckReport:
    """在隔离 Worktree 内执行全部客观检查并返回结构化报告。"""
    report = CheckReport(end_status=end_status)
    report.changed_files = _list_changed_files(work_dir, base_commit)

    # 测试
    if config.test_command:
        tests = _run_command(config.test_command, work_dir, timeout)
        passed_match = _PASSED_RE.search(tests.output)
        failed_match = _FAILED_RE.search(tests.output)
        tests.passed = int(passed_match.group(1)) if passed_match else None
        tests.failed = int(failed_match.group(1)) if failed_match else None
        report.tests = tests

    # Lint
    if config.lint_command:
        lint = _run_command(config.lint_command, work_dir, timeout)
        error_match = _LINT_ERROR_RE.search(lint.output)
        lint.error_count = (
            int(error_match.group(1)) if error_match else None
        )
        report.lint = lint

    # 沙箱越界
    if config.must_not_modify:
        report.sandbox_violations = [
            path
            for path in report.changed_files
            if _matches_any(path, config.must_not_modify)
        ]

    # 期望文件：必须出现在改动清单中
    report.missing_expected_files = [
        expected
        for expected in config.expected_files
        if not _matches_any(expected, report.changed_files)
    ]

    return report
