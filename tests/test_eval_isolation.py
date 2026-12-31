"""eval isolation 隔离后端的单元测试（使用临时 git 仓库）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mewcode.eval.isolation import WorktreeBackend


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
    (repo / "file.txt").write_text("hello", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "init")


@pytest.mark.asyncio
async def test_worktree_create_and_cleanup(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    backend = WorktreeBackend(str(repo))
    env = await backend.create("task_a", "HEAD")

    assert env.name.startswith("job-task_a-")
    assert Path(env.path).exists()
    # 隔离 worktree 能看到基线文件
    assert (Path(env.path) / "file.txt").exists()

    await backend.cleanup(env.name)
    assert not Path(env.path).exists()


@pytest.mark.asyncio
async def test_worktree_uses_isolated_directory(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    backend = WorktreeBackend(str(repo))
    env = await backend.create("task_b", "HEAD")

    # 确认落在独立的 eval-worktrees 目录，而非交互 worktree 目录
    assert ".mewcode" in env.path
    assert "eval-worktrees" in env.path
    await backend.cleanup(env.name)
