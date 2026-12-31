from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from mewcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mewcode.teams.manager import TeamManager


class TaskUpdateParams(BaseModel):
    task_id: str
    status: str | None = None
    assignee: str | None = None
    description: str | None = None
    add_blocks: list[str] | None = None
    add_blocked_by: list[str] | None = None
    force_reassign: bool = False
    team_name: str = ""


VALID_STATUSES = {"pending", "in_progress", "completed", "blocked"}


class TaskUpdateTool(Tool):
    name = "TaskUpdate"
    description = (
        "Update a shared task's status, assignee, description, or dependencies. "
        "Use add_blocks/add_blocked_by to add dependency relations."
    )
    params_model = TaskUpdateParams
    category = "command"
    is_concurrency_safe = True


    def __init__(
        self,
        team_manager: TeamManager,
        team_name: str,
        hook_engine: Any = None,
        agent_name: str = "",
        from_agent_id: str = "",
    ) -> None:
        self._team_manager = team_manager
        self._team_name = team_name
        self._hook_engine = hook_engine
        self._agent_name = agent_name
        self._from_agent_id = from_agent_id


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskUpdateParams = params  # type: ignore[assignment]

        if p.status and p.status not in VALID_STATUSES:
            return ToolResult(
                output=f"Invalid status '{p.status}'. Must be one of: {', '.join(sorted(VALID_STATUSES))}",
                outcome="not_started", error_code="invalid_arguments",
            )

        from mewcode.teams.manager import resolve_team_for_caller

        team_name, err = resolve_team_for_caller(
            self._team_manager, self._team_name, p.team_name, self._from_agent_id
        )
        if err or not team_name:
            return ToolResult(output=err or "Team not specified", outcome="not_started", error_code="precondition_failed")

        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store unavailable for team '{team_name}'", outcome="not_started", error_code="unavailable")

        # 标记任务完成前触发 task_completed 质量门禁钩子（如自动跑测试）
        import inspect

        gate_fn = getattr(self._hook_engine, "run_gate_hooks", None)
        if p.status == "completed" and self._hook_engine is not None and inspect.iscoroutinefunction(gate_fn):
            from mewcode.hooks.events import LifecycleEvent
            from mewcode.hooks.models import HookContext

            existing = store.get(p.task_id)
            gate_ctx = HookContext(
                event_name=LifecycleEvent.TASK_COMPLETED.value,
                tool_name=self.name,
                tool_args=p.model_dump(),
                team_name=team_name,
                task_id=p.task_id,
                agent_name=self._agent_name or (existing.assignee if existing else ""),
                message=existing.title if existing else "",
            )
            rejection = await gate_fn(
                LifecycleEvent.TASK_COMPLETED.value, gate_ctx
            )
            if rejection is not None:
                return ToolResult(
                    output=(
                        f"Task '{p.task_id}' completion rejected by task_completed hook: "
                        f"{rejection}"
                    ),
                    outcome="not_started",
                    error_code="precondition_failed",
                )

        from mewcode.teams.shared_task import TaskClaimConflictError, TaskCycleError

        try:
            task = store.update(
                task_id=p.task_id,
                status=p.status,
                assignee=p.assignee,
                description=p.description,
                add_blocks=p.add_blocks,
                add_blocked_by=p.add_blocked_by,
                force_reassign=p.force_reassign,
            )
        except TaskClaimConflictError as exc:
            return ToolResult(
                output=str(exc),
                outcome="not_started",
                error_code="precondition_failed",
            )
        except TaskCycleError as exc:
            return ToolResult(
                output=str(exc),
                outcome="not_started",
                error_code="invalid_arguments",
            )

        if task is None:
            return ToolResult(output=f"Task '{p.task_id}' not found", outcome="not_started", error_code="not_found")

        changes: list[str] = []
        if p.status:
            changes.append(f"status → {p.status}")
        if p.assignee is not None:
            changes.append(f"assignee → {p.assignee or '(unassigned)'}")
        if p.description is not None:
            changes.append("description updated")
        if p.add_blocks:
            changes.append(f"blocks += {', '.join(p.add_blocks)}")
        if p.add_blocked_by:
            changes.append(f"blocked_by += {', '.join(p.add_blocked_by)}")
        if store.last_unblocked:
            changes.append(f"unblocked tasks: {', '.join(store.last_unblocked)}")

        return ToolResult(
            output=f"Task {task.id} updated: {'; '.join(changes) if changes else 'no changes'}"
        )
