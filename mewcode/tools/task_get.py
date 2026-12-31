from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from mewcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mewcode.teams.manager import TeamManager


class TaskGetParams(BaseModel):
    task_id: str
    team_name: str = ""


class TaskGetTool(Tool):
    name = "TaskGet"
    description = "Get details of a shared task by ID, including dependency information."
    params_model = TaskGetParams
    category = "read"
    is_concurrency_safe = True


    def __init__(
        self,
        team_manager: TeamManager,
        team_name: str,
        from_agent_id: str = "",
    ) -> None:
        self._team_manager = team_manager
        self._team_name = team_name
        self._from_agent_id = from_agent_id


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskGetParams = params  # type: ignore[assignment]
        from mewcode.teams.manager import resolve_team_for_caller

        team_name, err = resolve_team_for_caller(
            self._team_manager, self._team_name, p.team_name, self._from_agent_id
        )
        if err or not team_name:
            return ToolResult(output=err or "Team not specified", outcome="not_started", error_code="precondition_failed")

        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store unavailable for team '{team_name}'", outcome="not_started", error_code="unavailable")

        task = store.get(p.task_id)
        if task is None:
            return ToolResult(output=f"Task '{p.task_id}' not found", outcome="not_started", error_code="not_found")

        lines = [
            f"Task {task.id}:",
            f"  Title:      {task.title}",
            f"  Status:     {task.status}",
            f"  Assignee:   {task.assignee or '(unassigned)'}",
            f"  Created by: {task.created_by or '(unknown)'}",
        ]
        if task.description:
            lines.append(f"  Description: {task.description}")
        if task.blocks:
            lines.append(f"  Blocks:     {', '.join(task.blocks)}")
        if task.blocked_by:
            lines.append(f"  Blocked by: {', '.join(task.blocked_by)}")

        return ToolResult(output="\n".join(lines))
