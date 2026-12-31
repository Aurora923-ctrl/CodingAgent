from __future__ import annotations

import json
import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mewcode.teams.backend_detect import BackendDetectionError, detect_backend
from mewcode.teams.mailbox import Mailbox, create_message
from mewcode.teams.models import (
    AgentTeam,
    BackendType,
    TeammateInfo,
    resolve_team_dir,
    unique_team_name,
)
from mewcode.teams.progress import TeammateProgress
from mewcode.teams.shared_task import SharedTaskStore
from mewcode.teams.spawn_inprocess import InProcessTeammateHandle

if TYPE_CHECKING:
    from mewcode.agent import Agent

log = logging.getLogger(__name__)


def resolve_team_for_caller(
    team_manager: Any,
    bound_team_name: str,
    param_team_name: str,
    caller_agent_id: str = "",
) -> tuple[str | None, str | None]:
    """统一解析调用方目标团队名：队友实例用绑定团队；Lead 实例支持参数指定或自动匹配唯一领导的团队。

    返回 (team_name, error_message)。成功时 error_message 为 None。
    """
    team_name = bound_team_name or param_team_name
    if team_name:
        return team_name, None
    teams = [
        team_manager.get_team(n, refresh=True)
        for n in team_manager.list_teams()
    ]
    if caller_agent_id:
        owned = [t for t in teams if t and t.lead_agent_id == caller_agent_id]
    else:
        owned = [t for t in teams if t]
    if len(owned) == 1:
        return owned[0].name, None
    if not owned:
        return None, "You are not leading any team. Create one with TeamCreate first."
    names = ", ".join(t.name for t in owned)
    return None, f"You lead multiple teams ({names}); pass team_name to pick one."


def register_lead_coordination_tools(registry: Any, agent: Any, team_manager: Any) -> None:
    """给 Lead 注册全套团队协调工具：SendMessage + 共享任务板（TaskCreate/Get/List/Update）。

    team_name 留空走 Lead 模式（按参数或唯一领导的团队自动解析），
    让 Lead 在普通模式与 Coordinator 模式下都能直接拆解 DAG 任务表并跟进进度。
    """
    from mewcode.tools.send_message import SendMessageTool
    from mewcode.tools.task_create import TaskCreateTool
    from mewcode.tools.task_get import TaskGetTool
    from mewcode.tools.task_list import TaskListTool
    from mewcode.tools.task_update import TaskUpdateTool

    registry.register(SendMessageTool(
        team_manager=team_manager,
        team_name="",
        from_agent_id=agent.agent_id,
        from_agent_name="lead",
    ))
    registry.register(TaskCreateTool(
        team_manager=team_manager,
        team_name="",
        agent_name="lead",
        from_agent_id=agent.agent_id,
    ))
    registry.register(TaskGetTool(
        team_manager=team_manager,
        team_name="",
        from_agent_id=agent.agent_id,
    ))
    registry.register(TaskListTool(
        team_manager=team_manager,
        team_name="",
        from_agent_id=agent.agent_id,
    ))
    registry.register(TaskUpdateTool(
        team_manager=team_manager,
        team_name="",
        hook_engine=getattr(agent, "hook_engine", None),
        agent_name="lead",
        from_agent_id=agent.agent_id,
    ))


class TeamError(Exception):
    pass


class TeamManager:
    def __init__(self, worktree_manager: Any = None, trace_manager: Any = None) -> None:
        self._teams: dict[str, AgentTeam] = {}
        self._task_stores: dict[str, SharedTaskStore] = {}
        self._mailboxes: dict[str, Mailbox] = {}
        self._inprocess_handles: dict[str, InProcessTeammateHandle] = {}
        self._pane_ids: dict[str, str] = {}  # agent_id -> pane_id (tmux/iterm2)
        self._detected_backend: BackendType | None = None
        self._worktree_manager = worktree_manager
        self._trace_manager = trace_manager
        self._teammate_team_map: dict[str, str] = {}  # agent_id -> team_name

    def detect_backend(
        self,
        teammate_mode: str = "",
        is_interactive: bool = True,
    ) -> BackendType:
        if self._detected_backend is None:
            self._detected_backend = detect_backend(teammate_mode, is_interactive)
        return self._detected_backend


    def create_team(
        self,
        name: str,
        lead_agent_id: str,
        description: str = "",
        teammate_mode: str = "",
        is_interactive: bool = True,
        lead_work_dir: str = "",
    ) -> AgentTeam:
        backend = self.detect_backend(teammate_mode, is_interactive)
        slug = unique_team_name(name)
        team_dir = resolve_team_dir(slug)
        team_dir.mkdir(parents=True, exist_ok=True)

        config_path = str(team_dir / "config.json")
        team = AgentTeam(
            name=slug,
            lead_agent_id=lead_agent_id,
            config_path=config_path,
            description=description,
            lead_work_dir=lead_work_dir,
        )
        team.save()

        task_store = SharedTaskStore(team_dir / "tasks.json")
        task_store.init_empty()

        mailbox_dir = team_dir / "inboxes"
        mailbox_dir.mkdir(parents=True, exist_ok=True)
        mailbox = Mailbox(mailbox_dir)

        self._teams[slug] = team
        self._task_stores[slug] = task_store
        self._mailboxes[slug] = mailbox

        log.info("Created team '%s' at %s (backend=%s)", slug, team_dir, backend.value)
        return team


    def get_team(self, name: str, refresh: bool = False) -> AgentTeam | None:
        """按名取团队。refresh=True 强制从磁盘重读 config.json。

        名字解析以磁盘 config 为唯一事实源：worker 进程启动后 lead 又加了新成员、
        或 lead 重启后内存缓存丢失，都要靠重读拿到最新成员表。
        progress 是运行时字段不落盘，重读时按 agent_id 继承旧引用，避免抹掉进度条。
        """
        cached = self._teams.get(name)
        if cached is not None and not refresh:
            return cached
        team_dir = resolve_team_dir(name)
        config_path = team_dir / "config.json"
        if not config_path.exists():
            if refresh:
                self._teams.pop(name, None)
            return None
        team = AgentTeam.load(str(config_path))
        if cached is not None:
            old_progress = {
                m.agent_id: m.progress for m in cached.members if m.progress is not None
            }
            for m in team.members:
                if m.agent_id in old_progress:
                    m.progress = old_progress[m.agent_id]
        self._teams[name] = team
        return team

    def get_task_store(self, team_name: str) -> SharedTaskStore | None:
        if team_name in self._task_stores:
            return self._task_stores[team_name]
        team_dir = resolve_team_dir(team_name)
        tasks_path = team_dir / "tasks.json"
        if tasks_path.exists():
            store = SharedTaskStore(tasks_path)
            self._task_stores[team_name] = store
            return store
        return None

    def get_mailbox(self, team_name: str) -> Mailbox | None:
        if team_name in self._mailboxes:
            return self._mailboxes[team_name]
        team_dir = resolve_team_dir(team_name)
        mailbox_dir = team_dir / "inboxes"
        if mailbox_dir.exists():
            mailbox = Mailbox(mailbox_dir)
            self._mailboxes[team_name] = mailbox
            return mailbox
        return None

    def register_member(
        self,
        team_name: str,
        member: TeammateInfo,
    ) -> None:
        team = self.get_team(team_name)
        if team is None:
            raise TeamError(f"Team '{team_name}' not found")
        team.add_member(member)
        team.save()

        self._teammate_team_map[member.agent_id] = team_name
        log.info("Registered member '%s' (agent=%s) in team '%s'", member.name, member.agent_id, team_name)

    def set_member_idle(self, team_name: str, member_name: str) -> None:
        team = self.get_team(team_name)
        if team is None:
            return
        team.set_member_active(member_name, False)
        team.save()

        mailbox = self.get_mailbox(team_name)
        if mailbox:
            # member 级退出通知（区别于每轮的 [idle]）：队友主循环已结束，
            # 再给它发消息只会进死信，lead 应改用新队友或收尾
            msg = create_message(
                from_agent=member_name,
                text=f"[exit] Teammate '{member_name}' left the team (loop ended). "
                f"It no longer receives messages.",
            )
            mailbox.write(team.lead_agent_id, msg)

    def register_inprocess_handle(self, agent_id: str, handle: InProcessTeammateHandle) -> None:
        self._inprocess_handles[agent_id] = handle

    def register_pane_id(self, agent_id: str, pane_id: str) -> None:
        self._pane_ids[agent_id] = pane_id


    def get_pane_id(self, agent_id: str) -> str | None:
        return self._pane_ids.get(agent_id)


    def stop_member(self, name: str) -> tuple[str, bool] | None:
        """按队员名中止一个在跑的队员，返回 (团队名, 是否真的停下了一个)。

        队员按后端分两条路生出来：in-process 的挂在 _inprocess_handles 上，
        tmux / iTerm2 的是独立进程，句柄是 _pane_ids 里的窗格号。
        两条都要覆盖，只认其中一条就会漏掉另一种后端派出去的队员。
        找不到该队员时返回 None。
        """
        for team_name in self.list_teams():
            team = self.get_team(team_name)
            if team is None:
                continue
            member = team.get_member(name)
            if member is None:
                continue

            stopped = False

            handle = self._inprocess_handles.get(member.agent_id)
            if handle is not None and not handle.done:
                handle.cancel()
                stopped = True

            pane_id = self._pane_ids.get(member.agent_id)
            if pane_id:
                self._kill_pane(pane_id, member.backend_type)
                self._pane_ids.pop(member.agent_id, None)
                stopped = True

            if stopped:
                member.is_active = False
                team.save()
                mailbox = self.get_mailbox(team_name)
                if mailbox:
                    mailbox.write(team.lead_agent_id, create_message(
                        from_agent=member.name,
                        text=f"[stopped] {member.name} was stopped by lead (TaskStop).",
                    ))
            return team_name, stopped

        return None

    async def stop_member_and_wait(self, name):
        handles = [h for h in self._inprocess_handles.values() if h.name == name]
        result = self.stop_member(name)
        tasks = [h.task for h in handles if isinstance(getattr(h, "task", None), asyncio.Task)]
        if tasks:
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, Exception):
                    raise TeamError(f"Teammate cleanup failed: {outcome}")
        return result

    async def delete_team_and_wait(self, team_name, force=False):
        team = self.get_team(team_name)
        if team is None:
            raise TeamError(f"Team '{team_name}' not found")
        if not force and any(m.is_active is not False for m in team.members):
            return self.delete_team(team_name, force=False)  # preserve existing error
        await asyncio.gather(*(self.stop_member_and_wait(m.name) for m in team.members))
        return self.delete_team(team_name, force=force)

    async def close_members(self):
        """Session shutdown stops workers; worktree deletion remains explicit."""
        names = [member.name for team in self._teams.values() for member in team.members]
        await asyncio.gather(*(self.stop_member_and_wait(name) for name in names))


    def delete_team(self, team_name: str, force: bool = False) -> list[str]:
        """解散团队。返回告警列表（如未提交改动提示），不阻断收尾。

        force=False 时要求全员 idle（标准流程：lead 先逐个 shutdown）；
        force=True 时先 cancel/kill 仍在跑的成员再清理，给 lead 明确回执。
        """
        team = self.get_team(team_name)
        if team is None:
            raise TeamError(f"Team '{team_name}' not found")

        # Check before unregistering names/removing any workspace. A synchronous
        # caller cannot wait for coroutine/command cleanup; production uses the
        # async entrypoint above.
        for member in team.members:
            handle = self._inprocess_handles.get(member.agent_id)
            if handle and isinstance(getattr(handle, "task", None), asyncio.Task) and not handle.task.done():
                raise TeamError("Teammate cleanup is pending; use delete_team_and_wait")

        warnings: list[str] = []
        active = [m for m in team.members if m.is_active is not False]
        if active:
            if not force:
                names = ", ".join(m.name for m in active)
                raise TeamError(
                    f"Cannot delete team: active members: {names}. "
                    f"Send shutdown_request to each first, or pass force=true."
                )
            for m in active:
                self.stop_member(m.name)

        for member in list(team.members):
            handle = self._inprocess_handles.pop(member.agent_id, None)
            if handle and not handle.done:
                handle.cancel()

            pane_id = self._pane_ids.pop(member.agent_id, None)
            if pane_id:
                self._kill_pane(pane_id, member.backend_type)

            if member.worktree_path:
                dirty = self._worktree_uncommitted(member.worktree_path)
                if dirty:
                    warnings.append(
                        f"Worktree {member.worktree_path} had uncommitted changes "
                        f"({dirty}); they are discarded by cleanup. "
                        f"Committed work stays on its branch."
                    )
                self._cleanup_worktree(member.worktree_path)

            if self._trace_manager:
                self._trace_manager.remove(member.agent_id)

        mailbox = self.get_mailbox(team_name)
        if mailbox:
            mailbox.cleanup_all()

        team_dir = resolve_team_dir(team_name)
        self._remove_dir(team_dir)

        self._teams.pop(team_name, None)
        self._task_stores.pop(team_name, None)
        self._mailboxes.pop(team_name, None)

        log.info("Deleted team '%s' (force=%s, warnings=%d)", team_name, force, len(warnings))
        return warnings

    @staticmethod
    def _worktree_uncommitted(worktree_path: str) -> str:
        """返回未提交改动的摘要（文件数），无改动或检查失败返回空串。"""
        import subprocess
        try:
            proc = subprocess.run(
                ["git", "-C", worktree_path, "status", "--porcelain"],
                capture_output=True, text=True, timeout=5,
            )
            if proc.returncode != 0:
                return ""
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            return f"{len(lines)} file(s)" if lines else ""
        except Exception:
            return ""

    def list_teams(self) -> list[str]:
        return list(self._teams.keys())

    def get_team_for_teammate(self, agent_id: str) -> str | None:
        if agent_id in self._teammate_team_map:
            return self._teammate_team_map[agent_id]
        for name, team in self._teams.items():
            for m in team.members:
                if m.agent_id == agent_id:
                    return name
        return None


    def drain_lead_mailbox(self) -> list[str]:
        notes: list[str] = []
        for team_name in list(self._teams.keys()):
            team = self.get_team(team_name)
            if team is None:
                continue
            mailbox = self.get_mailbox(team_name)
            if mailbox is None:
                continue
            msgs = mailbox.consume(team.lead_agent_id)
            if not msgs:
                continue
            parts = [f'<team-notification team="{team_name}">']
            for m in msgs:
                parts.append(f"from={m.from_agent}: {m.text}")
            parts.append("</team-notification>")
            notes.append("\n".join(parts))
        return notes

    def get_all_teammate_progress(self) -> list[TeammateProgress]:
        """Collect progress objects attached to every registered teammate."""
        results: list[TeammateProgress] = []
        for team in self._teams.values():
            for member in team.members:
                if hasattr(member, "progress") and member.progress is not None:
                    results.append(member.progress)
        return results

    def on_teammate_completed(self, agent_id: str) -> None:
        team_name = self.get_team_for_teammate(agent_id)
        if team_name is None:
            return
        team = self.get_team(team_name)
        if team is None:
            return
        member = next((m for m in team.members if m.agent_id == agent_id), None)

        # 回填队友消耗的 token / 工具调用数和终态到 TraceManager，保证调用树统计闭环
        if self._trace_manager is not None:
            handle = self._inprocess_handles.get(agent_id)
            in_tok = 0
            out_tok = 0
            tool_calls = 0
            status = "completed"
            if handle is not None:
                in_tok = getattr(handle.agent, "total_input_tokens", 0) or 0
                out_tok = getattr(handle.agent, "total_output_tokens", 0) or 0
                if handle.progress is not None:
                    tool_calls = handle.progress.tool_use_count
                    if handle.progress.status == "failed":
                        status = "failed"
            elif member is not None and member.progress is not None:
                tool_calls = member.progress.tool_use_count
                if member.progress.status == "failed":
                    status = "failed"
            self._trace_manager.update(
                agent_id,
                input_tokens=in_tok,
                output_tokens=out_tok,
                tool_call_count=tool_calls,
            )
            self._trace_manager.complete(agent_id, status)

        if member:
            self.set_member_idle(team_name, member.name)


    def _kill_pane(self, pane_id: str, backend_type: str) -> None:
        try:
            if backend_type == BackendType.TMUX.value:
                from mewcode.teams.spawn_tmux import kill_pane
                kill_pane(pane_id)
            elif backend_type == BackendType.ITERM2.value:
                from mewcode.teams.spawn_iterm2 import kill_pane
                kill_pane(pane_id)
        except Exception as e:
            log.warning("Failed to kill pane %s: %s", pane_id, e)

    def _cleanup_worktree(self, worktree_path: str) -> None:
        import subprocess
        try:
            # 用 -C 定位仓库：lead 进程 cwd 可能已不在主仓库（如 -p 模式从别处启动），
            # 不带 -C 时 git 按 cwd 找仓库会失败，退化成 rmtree 留下悬空 worktree 元数据
            subprocess.run(
                ["git", "-C", worktree_path, "worktree", "remove", worktree_path, "--force"],
                capture_output=True, timeout=10,
            )
        except Exception as e:
            log.warning("git worktree remove failed for %s: %s", worktree_path, e)
        import shutil
        try:
            if Path(worktree_path).exists():
                shutil.rmtree(worktree_path, ignore_errors=True)
        except Exception:
            pass

    def _remove_dir(self, path: Path) -> None:
        import shutil
        try:
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        except Exception as e:
            log.warning("Failed to remove directory %s: %s", path, e)
