"""checks 客观判据的单元测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from mewcode.eval.checks import run_checks
from mewcode.eval.schema import CheckConfig


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)

    def git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
        )

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (repo / "main.py").write_text("print('base')", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "init")


def test_detects_modified_tracked_file(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "main.py").write_text("print('changed')", encoding="utf-8")

    report = run_checks(str(repo), CheckConfig())

    assert "main.py" in report.changed_files


def test_detects_new_untracked_file(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "new.py").write_text("x = 1", encoding="utf-8")

    report = run_checks(str(repo), CheckConfig())

    assert "new.py" in report.changed_files


def test_sandbox_violation_with_glob(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    deep = repo / "src" / "legacy"
    deep.mkdir(parents=True)
    (deep / "a.py").write_text("x = 1", encoding="utf-8")

    config = CheckConfig(must_not_modify=["src/legacy/**"])
    report = run_checks(str(repo), config)

    assert "src/legacy/a.py" in report.sandbox_violations
    assert report.sandbox_ok is False
    assert report.passed is False


def test_sandbox_allows_files_outside_pattern(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "main.py").write_text("print('ok')", encoding="utf-8")

    config = CheckConfig(must_not_modify=["src/legacy/**"])
    report = run_checks(str(repo), config)

    assert report.sandbox_violations == []


def test_expected_files_missing_is_reported(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "main.py").write_text("print('x')", encoding="utf-8")

    config = CheckConfig(expected_files=["other.py"])
    report = run_checks(str(repo), config)

    assert report.missing_expected_files == ["other.py"]
    assert report.passed is False


def test_expected_files_satisfied(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "main.py").write_text("print('x')", encoding="utf-8")

    config = CheckConfig(expected_files=["main.py"])
    report = run_checks(str(repo), config)

    assert report.missing_expected_files == []
    assert report.expected_files_ok is True


def test_pytest_output_parsing(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    fake = tmp_path / "fake_pytest.py"
    fake.write_text(
        "print('2 passed, 1 failed in 0.1s')", encoding="utf-8"
    )
    config = CheckConfig(
        test_command=f'"{sys.executable}" "{fake}"'
    )
    report = run_checks(str(repo), config)

    assert report.tests is not None
    assert report.tests.passed == 2
    assert report.tests.failed == 1
    assert report.tests.exit_code == 0
    assert report.tests_passed is True


def test_lint_error_parsing(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    fake = tmp_path / "fake_lint.py"
    fake.write_text(
        "import sys; print('Found 3 errors.'); sys.exit(1)",
        encoding="utf-8",
    )
    config = CheckConfig(
        lint_command=f'"{sys.executable}" "{fake}"'
    )
    report = run_checks(str(repo), config)

    assert report.lint is not None
    assert report.lint.error_count == 3
    assert report.lint_clean is False
    assert report.passed is False


def test_clean_report_passes(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    report = run_checks(str(repo), CheckConfig())

    assert report.end_status == "completed"
    assert report.passed is True


def test_error_end_status_fails(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    report = run_checks(
        str(repo), CheckConfig(), end_status="error"
    )

    assert report.passed is False
