"""Worktree 差异审查与安全合入工具（解除 Coordinator 架构死锁）。

- WorktreeDiff: 只读查看指定队友 worktree/分支相对主分支的改动统计与 diff；
- WorktreeIntegrate: 先经 git merge-tree 无副作用冲突预检，无冲突则安全合入主分支。
"""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolErrorCode, ToolResult

if TYPE_CHECKING:
    from mewcode.worktree.manager import WorktreeManager


class WorktreeDiffParams(BaseModel):
    worktree: str = Field(
        description="Worktree name (e.g. 'team-alpha/worker') or branch name to inspect"
    )
    base_ref: str = Field(default="HEAD", description="Base git ref to diff against")
    max_chars: int = Field(
        default=12000, gt=0, le=50000, description="Maximum diff characters to return"
    )


class WorktreeIntegrateParams(BaseModel):
    worktree: str = Field(
        description="Worktree name (e.g. 'team-alpha/worker') or branch name to integrate"
    )
    strategy: Literal["merge", "squash"] = Field(
        default="merge",
        description="Integration strategy: 'merge' (--no-ff) or 'squash'",
    )
    commit_message: str = Field(
        default="",
        description="Optional commit message for the merge/squash commit",
    )


class WorktreeDiffTool(Tool):
    name = "WorktreeDiff"
    description = (
        "Inspect changed files and git diff of a teammate/sub-agent worktree branch "
        "relative to the main repository HEAD."
    )
    params_model = WorktreeDiffParams
    category = "read"
    is_concurrency_safe = True

    def __init__(self, worktree_manager: WorktreeManager) -> None:
        self._wm = worktree_manager

    async def execute(self, params: WorktreeDiffParams) -> ToolResult:
        try:
            info = await asyncio.to_thread(
                self._wm.diff_worktree,
                params.worktree,
                params.base_ref,
                params.max_chars,
            )
        except Exception as exc:
            return ToolResult.failure(
                f"WorktreeDiff failed: {exc}", ToolErrorCode.EXECUTION_FAILED
            )

        lines = [
            f"Branch: {info['branch']} (vs {info['base_ref']})",
            f"Changed files ({len(info['changed_files'])}): "
            + (", ".join(info["changed_files"]) if info["changed_files"] else "(none)"),
        ]
        if info.get("uncommitted_count", 0) > 0:
            lines.append(
                f"WARNING: worktree has {info['uncommitted_count']} uncommitted change(s); "
                "ask the worker to commit before integrating."
            )
        if info.get("stat"):
            lines.append("\n--- stat ---\n" + info["stat"])
        if info.get("diff"):
            lines.append("\n--- diff ---\n" + info["diff"])
        return ToolResult(output="\n".join(lines))


class WorktreeIntegrateTool(Tool):
    name = "WorktreeIntegrate"
    description = (
        "Safely integrate a teammate/sub-agent worktree branch into the current HEAD. "
        "Performs a zero-side-effect git merge-tree conflict check before touching the working tree."
    )
    params_model = WorktreeIntegrateParams
    category = "command"

    def __init__(self, worktree_manager: WorktreeManager) -> None:
        self._wm = worktree_manager

    async def execute(self, params: WorktreeIntegrateParams) -> ToolResult:
        try:
            result = await asyncio.to_thread(
                self._wm.integrate_worktree,
                params.worktree,
                params.strategy,
                params.commit_message,
            )
        except Exception as exc:
            return ToolResult.failure(
                f"WorktreeIntegrate failed: {exc}", ToolErrorCode.EXECUTION_FAILED
            )

        if not result.get("ok"):
            reason = result.get("error", "Integration blocked")
            conflicts = result.get("conflicts") or []
            detail = ""
            if conflicts:
                detail = "\nConflicting files:\n" + "\n".join(f"- {c}" for c in conflicts)
            return ToolResult.not_started(
                f"{reason}{detail}", ToolErrorCode.PRECONDITION_FAILED
            )

        return ToolResult(
            output=(
                f"Integrated '{result['branch']}' via {result['strategy']}.\n"
                f"New HEAD: {result['commit']}\n"
                f"{result.get('stat', '')}"
            ).strip()
        )
