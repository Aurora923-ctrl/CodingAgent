"""隔离执行后端：抽象接口 + Worktree 实现。

评测必须在与主仓库隔离的环境中运行，保证可复现、不污染开发环境、
失败可安全丢弃。默认复用 WorktreeManager，并使用独立的 worktree 目录与
``job-*`` 命名空间，避免与交互式 session 的 worktree 冲突，也能被
现有的 stale worktree 清理逻辑识别。
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from mewcode.worktree.manager import WorktreeManager


@dataclass
class IsolatedEnvironment:
    name: str
    path: str  # Agent 在该目录内运行


class IsolationBackend(ABC):
    @abstractmethod
    async def create(
        self, task_id: str, base_commit: str
    ) -> IsolatedEnvironment: ...

    @abstractmethod
    async def cleanup(self, name: str) -> None: ...


class WorktreeBackend(IsolationBackend):
    def __init__(self, repo_root: str) -> None:
        self._manager = WorktreeManager(
            repo_root,
            worktree_dir=str(
                Path(repo_root) / ".mewcode" / "eval-worktrees"
            ),
        )

    async def create(
        self, task_id: str, base_commit: str
    ) -> IsolatedEnvironment:
        # 命名匹配清理模式 job-<id>-<8hex>，并截断防止超长
        safe_id = task_id[:50]
        suffix = uuid.uuid4().hex[:8]
        name = f"job-{safe_id}-{suffix}"

        worktree = await self._manager.create(
            name, base_branch=base_commit
        )
        return IsolatedEnvironment(name=name, path=worktree.path)

    async def cleanup(self, name: str) -> None:
        worktree = self._manager.active.get(name)
        if worktree is not None:
            await self._manager._remove_worktree(name, worktree)


class DockerBackend(IsolationBackend):
    """M7 进阶：容器级隔离，当前未实现，保留接口以明确扩展点。"""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "DockerBackend 计划在 M7 实现，当前请使用 WorktreeBackend"
        )

    async def create(
        self, task_id: str, base_commit: str
    ) -> IsolatedEnvironment:
        raise NotImplementedError

    async def cleanup(self, name: str) -> None:
        raise NotImplementedError
