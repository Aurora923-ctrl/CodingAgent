from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from mewcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mewcode.agent import Agent
    from mewcode.teams.manager import TeamManager


class TeamDeleteParams(BaseModel):
    team_name: str
    force: bool = False


class TeamDeleteTool(Tool):
    name = "TeamDelete"
    description = (
        "Delete an Agent Team. Terminates all pane processes, removes worktrees, "
        "cleans up mailbox and team directory. Requires all members to be idle "
        "(send shutdown_request first); pass force=true to stop running members "
        "and tear down immediately."
    )
    params_model = TeamDeleteParams
    category = "command"
    is_concurrency_safe = False


    def __init__(self, team_manager: TeamManager, parent_agent: Agent | None = None) -> None:
        self._team_manager = team_manager
        self._parent_agent = parent_agent


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TeamDeleteParams = params  # type: ignore[assignment]

        from mewcode.teams.manager import TeamError

        try:
            warnings = await self._team_manager.delete_team_and_wait(p.team_name, force=p.force)
        except TeamError as e:
            return ToolResult(output=str(e), outcome="failed", error_code="execution_failed")
        except Exception as e:
            return ToolResult(output=f"Failed to delete team: {e}", outcome="failed", error_code="execution_failed")

        # coordinator 模式由配置在启动时决定，拆团队不改变它，这里不碰工具集
        output = f"Team '{p.team_name}' deleted successfully."
        if warnings:
            output += "\nWarnings:\n" + "\n".join(f"- {w}" for w in warnings)
        return ToolResult(output=output)
