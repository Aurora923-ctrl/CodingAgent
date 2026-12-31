from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from mewcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mewcode.agents.task_manager import TaskManager
    from mewcode.teams.manager import TeamManager


class TaskStopParams(BaseModel):
    teammate: str = ""
    task_id: str = ""


class TaskStopTool(Tool):
    """统一中止在跑的团队成员或后台子 Agent。

    - 传 task_id：中止 TaskManager 里的后台子 Agent；
    - 传 teammate：先在 TeamManager 中按队员名中止（覆盖 in-process 与 tmux/iTerm2 窗格进程），
      若找不到且配置了 TaskManager，则自动回退按后台任务 ID 或名称匹配。
    """

    name = "TaskStop"
    description = (
        "Stop a running teammate or background sub-agent. "
        "Pass `teammate` (name from team-notification `from=`) to stop a team member, "
        "or pass `task_id` (from background sub-agent launch output) to stop a background sub-agent."
    )
    params_model = TaskStopParams
    category = "command"
    is_concurrency_safe = False


    def __init__(
        self,
        team_manager: TeamManager | None = None,
        task_manager: TaskManager | None = None,
    ) -> None:
        self._team_manager = team_manager
        self._task_manager = task_manager


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskStopParams = params  # type: ignore[assignment]

        if not p.teammate and not p.task_id:
            return ToolResult(
                output="Error: either teammate or task_id is required",
                outcome="not_started",
                error_code="invalid_arguments",
            )

        # 1. 显式传了 task_id：直接停 TaskManager 里的后台子 Agent
        if p.task_id:
            return await self._stop_background_task(p.task_id)

        # 2. 传了 teammate：先按团队成员停
        if self._team_manager is not None:
            result = await self._team_manager.stop_member_and_wait(p.teammate)
            if result is not None:
                team_name, stopped = result
                # 已经停下的队员再停一次不算错，把当前状态回给模型，免得它反复重试
                if not stopped:
                    return ToolResult(
                        output=f"Teammate '{p.teammate}' in team '{team_name}' is not running, nothing to stop"
                    )
                return ToolResult(output=f"Teammate '{p.teammate}' in team '{team_name}' stopped.")

        # 3. 团队里没找到时，回退查后台子 Agent（兼容模型把 task_id 或后台 agent 名填进 teammate）
        if self._task_manager is not None:
            bg = self._find_background_task(p.teammate)
            if bg is not None:
                return await self._stop_background_task(bg.id)

        known = self._known_members()
        return ToolResult(
            output=f"Error: teammate '{p.teammate}' not found. Known teammates: {known}",
            outcome="not_started",
            error_code="not_found",
        )

    def _find_background_task(self, key: str) -> Any:
        if self._task_manager is None:
            return None
        bg = self._task_manager.get(key)
        if bg is not None:
            return bg
        for task in reversed(self._task_manager.list_tasks()):
            if task.name == key:
                return task
        return None

    async def _stop_background_task(self, task_id: str) -> ToolResult:
        if self._task_manager is None:
            return ToolResult(
                output="Error: TaskManager not configured.",
                outcome="not_started",
                error_code="unavailable",
            )
        bg = self._task_manager.get(task_id)
        if bg is None:
            known_bg = ", ".join(t.id for t in self._task_manager.list_tasks()) or "(none)"
            return ToolResult(
                output=f"Error: background task '{task_id}' not found. Known tasks: {known_bg}",
                outcome="not_started",
                error_code="not_found",
            )
        if bg.status != "running":
            return ToolResult(
                output=f"Background task '{task_id}' ({bg.name}) is not running (status={bg.status}), nothing to stop"
            )
        stopped = await self._task_manager.cancel_and_wait(task_id)
        if not stopped:
            return ToolResult(
                output=f"Background task '{task_id}' ({bg.name}) is not running, nothing to stop"
            )
        return ToolResult(output=f"Background task '{task_id}' ({bg.name}) stopped.")


    def _known_members(self) -> str:
        """把当前所有队员名列给模型，省得它照着记错的名字反复重试。"""
        names: list[str] = []
        if self._team_manager is not None:
            for team_name in self._team_manager.list_teams():
                team = self._team_manager.get_team(team_name)
                if team is not None:
                    names.extend(m.name for m in team.members)
        return ", ".join(names) if names else "(none)"
