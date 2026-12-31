from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from mewcode.teams import protocol
from mewcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mewcode.teams.manager import TeamManager

log = logging.getLogger(__name__)


class SendMessageParams(BaseModel):
    to: str
    content: str
    type: str = "text"
    # 结构化消息用：request_id 让应答对上请求，approve 是表态
    request_id: str = ""
    approve: bool | None = None
    # lead 模式下领导多个团队时必填；单团队可省略（自动解析）。
    # 队友实例已绑定团队，此参数被忽略。
    team_name: str = ""


VALID_MESSAGE_TYPES = protocol.VALID_MESSAGE_TYPES


class SendMessageTool(Tool):
    name = "SendMessage"
    description = (
        "Send a message to a teammate by name or agent ID. "
        "Use to='*' to broadcast to all teammates. "
        "Set type='shutdown_request' to ask a teammate to wrap up; it replies with "
        "shutdown_response. Set type='plan_approval_response' together with request_id "
        "and approve to answer a teammate's plan; when rejecting, put your feedback in content. "
        "If you lead multiple teams, pass team_name to pick one."
    )
    params_model = SendMessageParams
    category = "command"
    is_concurrency_safe = True


    def __init__(
        self,
        team_manager: TeamManager,
        team_name: str,
        from_agent_id: str,
        from_agent_name: str = "",
    ) -> None:
        self._team_manager = team_manager
        self._team_name = team_name
        self._from_agent_id = from_agent_id
        self._from_agent_name = from_agent_name


    async def execute(self, params: BaseModel) -> ToolResult:
        p: SendMessageParams = params  # type: ignore[assignment]

        if p.type not in VALID_MESSAGE_TYPES:
            return ToolResult(
                output=f"Invalid type '{p.type}'. Must be one of: {', '.join(sorted(VALID_MESSAGE_TYPES))}",
                outcome="not_started", error_code="invalid_arguments",
            )

        from mewcode.teams.mailbox import create_message
        from mewcode.teams.spawn_inprocess import LEAD_NAME

        # 团队定位：队友实例绑定团队优先；lead 实例（team_name=""）按参数
        # 或"唯一领导的团队"自动解析（D14：lead 装配曾漏注册 SendMessage，
        # 导致 follow-up / shutdown / 审批批复在生产装配里全不可达）。
        team_name = self._team_name or p.team_name
        if not team_name:
            owned = [
                self._team_manager.get_team(n, refresh=True)
                for n in self._team_manager.list_teams()
            ]
            owned = [t for t in owned if t and t.lead_agent_id == self._from_agent_id]
            if len(owned) == 1:
                team_name = owned[0].name
            elif not owned:
                return ToolResult(
                    output="You are not leading any team. Create one with TeamCreate first.",
                    outcome="not_started", error_code="precondition_failed",
                )
            else:
                names = ", ".join(t.name for t in owned)
                return ToolResult(
                    output=f"You lead multiple teams ({names}); pass team_name to pick one.",
                    outcome="not_started", error_code="precondition_failed",
                )

        # 名字解析以团队 config.json 为唯一事实源：refresh 重读拿到最新成员表，
        # 覆盖"worker 启动后新增成员""lead 重启失忆"场景；解析限定在本团队内，
        # 跨团队同名成员互不串扰。不再依赖进程内存单例 AgentNameRegistry。
        team = self._team_manager.get_team(team_name, refresh=True)
        if team is None:
            return ToolResult(output=f"Team '{team_name}' not found", outcome="not_started", error_code="not_found")

        mailbox = self._team_manager.get_mailbox(team_name)
        if mailbox is None:
            return ToolResult(output=f"Mailbox not found for team '{team_name}'", outcome="not_started", error_code="unavailable")

        sender = self._from_agent_name or self._from_agent_id

        # 结构化消息要带 request_id 和表态，拼进正文的话收件方还得从自然语言里猜，
        # 那就退回到「靠理解措辞来协调」了。
        request_id = ""
        if p.type != protocol.TEXT:
            if p.type == protocol.PLAN_APPROVAL_RESPONSE and (
                not p.request_id or p.approve is None
            ):
                return ToolResult(
                    output="plan_approval_response requires both 'request_id' and 'approve'.",
                    outcome="not_started", error_code="invalid_arguments",
                )
            if p.type == protocol.SHUTDOWN_RESPONSE and p.approve is None:
                return ToolResult(
                    output="shutdown_response requires 'approve'.", outcome="not_started", error_code="invalid_arguments"
                )
            request_id = p.request_id or protocol.new_request_id()

        content = p.content
        if p.type == protocol.SHUTDOWN_REQUEST:
            # 带上文本前缀，旧版本拉起的窗格队友也能认出来
            content = f"{protocol.SHUTDOWN_PREFIX} {p.content}"

        msg = create_message(
            from_agent=sender,
            text=content,
            message_type=p.type,
            request_id=request_id,
            approve=p.approve,
        )

        if p.to == "*":
            member_ids = [
                m.agent_id for m in team.members
                if m.agent_id != self._from_agent_id
            ]
            if team.lead_agent_id != self._from_agent_id:
                member_ids.append(team.lead_agent_id)
            mailbox.broadcast(member_ids, msg, exclude=self._from_agent_id)
            self._wake_pane_members(team, member_ids)
            return ToolResult(output=f"Message broadcast to {len(member_ids)} teammates.")

        # 收件箱键统一为 agent_id（lead 为 lead_agent_id），名字只是解析入口
        if p.to == LEAD_NAME or p.to == team.lead_agent_id:
            target_id = team.lead_agent_id
        else:
            member = team.get_member(p.to)
            if member is None:
                known = ", ".join(m.name for m in team.members) or "(none)"
                return ToolResult(
                    output=f"Cannot resolve recipient '{p.to}' in team '{team_name}'. "
                    f"Known members: {known}, lead",
                    outcome="not_started", error_code="not_found",
                )
            target_id = member.agent_id

        mailbox.write(target_id, msg)
        self._wake_pane(target_id)

        return ToolResult(output=f"Message sent to '{p.to}'.")


    def _wake_pane(self, agent_id: str) -> None:
        pane_id = self._team_manager.get_pane_id(agent_id)
        if pane_id is None:
            return
        try:
            from mewcode.teams.spawn_tmux import send_keys_to_pane
            send_keys_to_pane(pane_id, "")
        except Exception:
            pass

    def _wake_pane_members(self, team: Any, agent_ids: list[str]) -> None:
        for aid in agent_ids:
            self._wake_pane(aid)
