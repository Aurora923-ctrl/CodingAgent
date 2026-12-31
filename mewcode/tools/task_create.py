from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from mewcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mewcode.teams.manager import TeamManager


class TaskCreateParams(BaseModel):
    title: str
    description: str = ""
    assignee: str = ""
    blocks: list[str] | None = None
    blocked_by: list[str] | None = None
    team_name: str = ""


class TaskCreateTool(Tool):
    name = "TaskCreate"
    description = (
        "Create a shared task in the team's task board. "
        "Supports dependency tracking with blocks/blocked_by fields."
    )
    params_model = TaskCreateParams
    category = "command"
    is_concurrency_safe = True


    def __init__(
        self,
        team_manager: TeamManager,
        team_name: str,
        agent_name: str = "",
        from_agent_id: str = "",
    ) -> None:
        self._team_manager = team_manager
        self._team_name = team_name
        self._agent_name = agent_name
        self._from_agent_id = from_agent_id


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskCreateParams = params  # type: ignore[assignment]
        from mewcode.teams.manager import resolve_team_for_caller

        team_name, err = resolve_team_for_caller(
            self._team_manager, self._team_name, p.team_name, self._from_agent_id
        )
        if err or not team_name:
            return ToolResult(output=err or "Team not specified", outcome="not_started", error_code="precondition_failed")

        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store unavailable for team '{team_name}'", outcome="not_started", error_code="unavailable")

        from mewcode.teams.shared_task import TaskCycleError

        try:
            task = store.create(
                title=p.title,
                description=p.description,
                assignee=p.assignee,
                blocks=p.blocks,
                blocked_by=p.blocked_by,
                created_by=self._agent_name,
            )
        except TaskCycleError as exc:
            return ToolResult(
                output=str(exc),
                outcome="not_started",
                error_code="invalid_arguments",
            )

        return ToolResult(
            output=(
                f"Task created:\n"
                f"  ID: {task.id}\n"
                f"  Title: {task.title}\n"
                f"  Status: {task.status}\n"
                f"  Assignee: {task.assignee or '(unassigned)'}"
            )
        )
