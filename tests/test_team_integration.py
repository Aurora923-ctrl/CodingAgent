"""多 Agent 协同集成回归测试。

每条用例标注其证伪的错误机制；对旧实现必红、修复后必绿。
窗格后端的跨进程机制用"独立 TeamManager 实例 + inbox_key 消费"在进程内等价模拟，
不依赖 tmux/iTerm2，Windows CI 可跑。
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from mewcode.client import LLMClient
from mewcode.conversation import ConversationManager
from mewcode.teams import models as team_models
from mewcode.teams import protocol
from mewcode.teams.mailbox import Mailbox, create_message
from mewcode.teams.manager import TeamManager
from mewcode.teams.models import TeammateInfo
from mewcode.teams.spawn import build_teammate_cli
from mewcode.teams.spawn_inprocess import spawn_inprocess_teammate
from mewcode.tools.base import StreamEnd, TextDelta
from mewcode.tools.send_message import SendMessageParams, SendMessageTool


@pytest.fixture(autouse=True)
def _isolate_teams(tmp_path, monkeypatch):
    """团队目录隔离到临时目录。"""
    monkeypatch.setattr(team_models, "teams_base_dir", lambda: tmp_path / "teams")
    yield


def _member(name: str, agent_id: str) -> TeammateInfo:
    return TeammateInfo(
        name=name,
        agent_id=agent_id,
        agent_type="general-purpose",
        model="inherit",
        worktree_path="",
        backend_type="in-process",
        is_active=True,
    )


class _ScriptClient(LLMClient):
    """每轮返回固定文本的最简客户端。"""

    def __init__(self, text: str = "ok") -> None:
        self._text = text
        self.seen_messages: list[list[Any]] = []

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator:
        self.seen_messages.append(conversation.get_messages())
        yield TextDelta(text=self._text)
        yield StreamEnd(stop_reason="end_turn", input_tokens=1, output_tokens=1)


# =====================================================================
# M1 / F1：邮箱寻址统一（证伪 D1 消息黑洞、D10 名字表单例）
# =====================================================================


class TestMailboxAddressing:
    @pytest.mark.asyncio
    async def test_send_message_resolves_via_config_across_instances(self):
        """T1.4/T1.5：名字表清空（模拟另一进程/lead 重启）后仍可按名字送达。

        证伪机制：旧实现依赖进程内存 AgentNameRegistry，清空后 resolve 返回 None。
        """
        mgr_a = TeamManager()
        mgr_a.create_team("alpha", lead_agent_id="lead-1")
        mgr_a.register_member("alpha", _member("worker", "w-1"))

        mgr_b = TeamManager()  # 模拟另一个进程：内存缓存为空
        tool = SendMessageTool(mgr_b, "alpha", from_agent_id="lead-1", from_agent_name="lead")
        result = await tool.execute(SendMessageParams(to="worker", content="follow-up"))
        assert not result.is_error, result.output

        mb = mgr_b.get_mailbox("alpha")
        msgs = mb.read("w-1")  # 收件箱键 = agent_id
        assert len(msgs) == 1
        assert msgs[0].text == "follow-up"

    @pytest.mark.asyncio
    async def test_cross_team_same_name_no_leak(self):
        """T1.4b：两个团队同名成员，消息只进本团队收件箱。

        证伪机制：旧实现全局名字表后注册者覆盖前者，跨团队串扰。
        """
        mgr = TeamManager()
        mgr.create_team("alpha", lead_agent_id="lead-a")
        mgr.create_team("beta", lead_agent_id="lead-b")
        mgr.register_member("alpha", _member("worker", "w-alpha"))
        mgr.register_member("beta", _member("worker", "w-beta"))  # 同名后注册

        tool = SendMessageTool(mgr, "alpha", from_agent_id="lead-a", from_agent_name="lead")
        result = await tool.execute(SendMessageParams(to="worker", content="for-alpha"))
        assert not result.is_error

        assert len(mgr.get_mailbox("alpha").read("w-alpha")) == 1
        assert mgr.get_mailbox("beta").read("w-beta") == []
        # 也不允许把消息写进本团队邮箱里挂别人 id 的键
        assert mgr.get_mailbox("alpha").read("w-beta") == []

    @pytest.mark.asyncio
    async def test_send_to_lead_by_name(self):
        """worker 按 'lead' 名字发消息 → 落到 lead_agent_id 键。"""
        mgr = TeamManager()
        mgr.create_team("alpha", lead_agent_id="lead-1")
        mgr.register_member("alpha", _member("worker", "w-1"))

        tool = SendMessageTool(mgr, "alpha", from_agent_id="w-1", from_agent_name="worker")
        result = await tool.execute(SendMessageParams(to="lead", content="report"))
        assert not result.is_error
        assert len(mgr.get_mailbox("alpha").read("lead-1")) == 1

    @pytest.mark.asyncio
    async def test_broadcast_reaches_agent_id_inboxes(self):
        """T1.2：广播按 agent_id 键投递，每个成员各一条。

        证伪机制：窗格 worker 按名字消费时，agent_id 键的广播全是死信。
        """
        mgr = TeamManager()
        mgr.create_team("alpha", lead_agent_id="lead-1")
        mgr.register_member("alpha", _member("w1", "id-1"))
        mgr.register_member("alpha", _member("w2", "id-2"))

        tool = SendMessageTool(mgr, "alpha", from_agent_id="lead-1", from_agent_name="lead")
        result = await tool.execute(SendMessageParams(to="*", content="all-hands"))
        assert not result.is_error
        mb = mgr.get_mailbox("alpha")
        assert len(mb.read("id-1")) == 1
        assert len(mb.read("id-2")) == 1

    @pytest.mark.asyncio
    async def test_unknown_recipient_lists_team_members(self):
        mgr = TeamManager()
        mgr.create_team("alpha", lead_agent_id="lead-1")
        mgr.register_member("alpha", _member("worker", "w-1"))
        tool = SendMessageTool(mgr, "alpha", from_agent_id="lead-1")
        result = await tool.execute(SendMessageParams(to="ghost", content="hi"))
        assert result.is_error
        assert "worker" in result.output

    @pytest.mark.asyncio
    async def test_lead_mode_auto_resolves_sole_team(self):
        """D14：lead 实例（team_name 空）自动解析唯一领导的团队。

        证伪机制：旧装配根本不给 lead 注册 SendMessage；旧工具实例 team_name
        为空时 get_team("") 直接 not found。
        """
        from mewcode.teams.manager import register_lead_coordination_tools
        from mewcode.tools import ToolRegistry

        mgr = TeamManager()
        mgr.create_team("alpha", lead_agent_id="lead-1")
        mgr.register_member("alpha", _member("worker", "w-1"))

        registry = ToolRegistry()
        agent = MagicMock()
        agent.agent_id = "lead-1"
        register_lead_coordination_tools(registry, agent, mgr)
        tool = registry.get("SendMessage")
        assert tool is not None

        result = await tool.execute(SendMessageParams(to="worker", content="follow-up"))
        assert not result.is_error, result.output
        assert len(mgr.get_mailbox("alpha").read("w-1")) == 1

    @pytest.mark.asyncio
    async def test_lead_mode_multi_team_requires_explicit_name(self):
        mgr = TeamManager()
        mgr.create_team("alpha", lead_agent_id="lead-1")
        mgr.create_team("beta", lead_agent_id="lead-1")
        mgr.register_member("alpha", _member("worker", "w-a"))
        mgr.register_member("beta", _member("worker", "w-b"))
        tool = SendMessageTool(mgr, "", from_agent_id="lead-1", from_agent_name="lead")

        ambiguous = await tool.execute(SendMessageParams(to="worker", content="hi"))
        assert ambiguous.is_error
        assert "alpha" in ambiguous.output and "beta" in ambiguous.output

        ok = await tool.execute(SendMessageParams(
            to="worker", content="hi", team_name="beta",
        ))
        assert not ok.is_error, ok.output
        assert mgr.get_mailbox("alpha").read("w-a") == []
        assert len(mgr.get_mailbox("beta").read("w-b")) == 1

    @pytest.mark.asyncio
    async def test_lead_mode_no_team_clear_error(self):
        mgr = TeamManager()
        tool = SendMessageTool(mgr, "", from_agent_id="lead-1", from_agent_name="lead")
        result = await tool.execute(SendMessageParams(to="worker", content="hi"))
        assert result.is_error
        assert "TeamCreate" in result.output

    @pytest.mark.asyncio
    async def test_worker_consumes_agent_id_keyed_messages(self):
        """T1.1（核心机制，跨平台模拟）：worker 按 inbox_key=agent_id 消费追加消息。

        证伪机制：旧 spawn 循环按显示名消费，lead 写到 agent_id 键的追加消息永远收不到。
        """
        import tempfile

        mb = Mailbox(tempfile.mkdtemp())
        agent = MagicMock()
        agent.plan_mode = False
        agent.set_permission_mode = MagicMock()
        # 环境/指令注入所需的真实字段（spawn 自建 conv 时会读取）
        agent.work_dir = tempfile.gettempdir()
        agent.active_skills = {}
        agent._skill_catalog = ""
        agent._agent_catalog = ""
        agent.instructions_content = ""
        agent.memory_manager = None

        calls: list[str] = []

        async def run_side_effect(prompt, conv=None, event_callback=None):
            calls.append(prompt)
            if len(calls) == 1:
                # 第一轮执行期间 lead 投递追加消息（agent_id 键）
                mb.write("w-id", create_message(from_agent="lead", text="follow-up-task"))
                return "r1"
            # 第二轮执行期间 lead 发起 shutdown
            mb.write("w-id", protocol.shutdown_request("lead", "w-id", "wrap up"))
            return "r2"

        agent.run_to_completion = AsyncMock(side_effect=run_side_effect)
        agent.close_executions = AsyncMock()

        handle = spawn_inprocess_teammate(
            agent=agent,
            prompt="",
            name="worker",  # 显示名与收件箱键刻意不同
            mailbox=mb,
            lead_key="lead-id",
            inbox_key="w-id",
        )
        result = await asyncio.wait_for(handle.task, timeout=10)
        assert result == "r2"
        assert len(calls) == 2
        assert "follow-up-task" in calls[1]  # 追加消息真的喂进了第二轮

        # shutdown 应答回到 lead 键，request_id 对账
        lead_msgs = mb.consume("lead-id")
        responses = [m for m in lead_msgs if m.type == protocol.SHUTDOWN_RESPONSE]
        assert len(responses) == 1
        assert responses[0].approve is True

    def test_cli_roundtrip_with_agent_id_and_plan_mode(self):
        """T1 配套：CLI 产出与解析一一对应（--agent-id / --plan-mode）。"""
        from mewcode.__main__ import _parse_teammate_flags

        cmd = build_teammate_cli(
            "alpha", "worker", "/tmp/wt", agent_id="w-id", plan_mode=True
        )
        assert "--agent-id w-id" in cmd
        assert "--plan-mode" in cmd
        args = cmd.split("--teammate", 1)[1].split()
        parsed = _parse_teammate_flags(["--teammate"] + args)
        assert parsed == ("alpha", "worker", "w-id", True)

        # 旧格式（无 --agent-id）仍可解析，回退空串
        old = _parse_teammate_flags(
            ["--teammate", "--team-name", "alpha", "--agent-name", "worker"]
        )
        assert old == ("alpha", "worker", "", False)


# =====================================================================
# M1 / F5：env_context NameError（证伪 D5）
# =====================================================================


class TestEnvContextCompact:
    @pytest.mark.asyncio
    async def test_external_conversation_compact_no_nameerror(self, tmp_path, monkeypatch):
        """T5.1：外部 conversation + auto_compact 触发 → 不再 NameError。

        证伪机制：旧实现 env_context 只在 conversation is None 分支赋值，
        compact 分支无条件引用 → NameError。
        """
        from mewcode.agent import Agent
        from mewcode.context import CompactEvent
        from mewcode.tools import create_default_registry

        compact_calls = {"n": 0}

        async def fake_compact(*args, **kwargs):
            compact_calls["n"] += 1
            if compact_calls["n"] == 1:
                return CompactEvent(before_tokens=123)
            return None

        monkeypatch.setattr("mewcode.agent.auto_compact", fake_compact)

        agent = Agent(
            _ScriptClient("done"), create_default_registry(), "anthropic",
            work_dir=str(tmp_path),
        )
        conv = ConversationManager()
        conv.add_user_message("hi")
        result = await agent.run_to_completion("", conv)
        assert result == "done"
        assert compact_calls["n"] >= 1
        # 压缩后环境上下文被重新注入（而不是炸掉）
        assert conv.env_injected is True


# =====================================================================
# M1 / F9：reminder 统一注入（证伪 D11 漂移）
# =====================================================================


class TestTurnReminders:
    @pytest.mark.asyncio
    async def test_coordinator_reminder_in_run_to_completion(self, tmp_path):
        """T9.1：run_to_completion 也注入 coordinator 调度指引。

        证伪机制：旧实现只有 run() 注入，-p 团队轮询/子 Agent 长会话约束漂移。
        """
        from mewcode.agent import Agent
        from mewcode.tools import create_default_registry

        client = _ScriptClient()
        agent = Agent(
            client, create_default_registry(), "anthropic",
            work_dir=str(tmp_path),
        )
        agent.enable_coordinator_mode = True
        conv = ConversationManager()
        await agent.run_to_completion("task", conv)
        assert any(
            "coordinator" in m.content for m in client.seen_messages[0]
        ), "run_to_completion 未注入 coordinator reminder"
        # 请求级临时提醒不污染持久 history
        assert not any("coordinator" in m.content for m in conv.history)

    @pytest.mark.asyncio
    async def test_plan_reminder_in_run_to_completion(self, tmp_path):
        """T4 配套：plan 模式队友在 run_to_completion 里也知道计划文件路径。

        证伪机制：旧实现 plan reminder 只在 run() 注入，队友模型不知道要写计划。
        """
        from mewcode.agent import Agent
        from mewcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionChecker,
            PermissionMode,
            RuleEngine,
        )
        from mewcode.tools import create_default_registry

        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.PLAN,
        )
        client = _ScriptClient()
        agent = Agent(
            client, create_default_registry(), "anthropic",
            work_dir=str(tmp_path), permission_checker=checker,
        )
        conv = ConversationManager()
        await agent.run_to_completion("task", conv)
        assert any(
            ".mewcode/plans/" in m.content or "plans" in m.content
            for m in client.seen_messages[0]
        ), "run_to_completion 未注入 plan reminder"
        assert not any("Plan mode" in m.content for m in conv.history)


# =====================================================================
# M2 / F2 + F4：长驻循环、TaskStop、plan 审批（证伪 D2 / D4 / D7 / D12）
# =====================================================================


class _RecordingClient(LLMClient):
    """记录每轮对话快照的客户端，可注入延迟模拟长任务。"""

    def __init__(self, delay: float = 0.0) -> None:
        self.calls: list[list[str]] = []
        self.delay = delay

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator:
        self.calls.append([m.content for m in conversation.history])
        if self.delay:
            await asyncio.sleep(self.delay)
        yield TextDelta(text=f"turn-{len(self.calls)}")
        yield StreamEnd(stop_reason="end_turn", input_tokens=1, output_tokens=1)


async def _wait(cond, timeout: float = 15.0) -> None:
    async def _loop():
        while not cond():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(_loop(), timeout)


@pytest.fixture
def git_repo(tmp_path):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()

    def run(*args):
        subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True
        )

    run("init", "-q")
    run("config", "user.email", "t@t.local")
    run("config", "user.name", "tester")
    (repo / "f.txt").write_text("base", encoding="utf-8")
    run("add", ".")
    run("commit", "-qm", "init")
    return repo


def _make_lead(git_repo, client, mode=None):
    from mewcode.agent import Agent
    from mewcode.agents.loader import AgentLoader
    from mewcode.agents.task_manager import TaskManager
    from mewcode.agents.trace import TraceManager
    from mewcode.permissions import (
        DangerousCommandDetector,
        PathSandbox,
        PermissionChecker,
        PermissionMode,
        RuleEngine,
    )
    from mewcode.teams.models import BackendType
    from mewcode.tools import create_default_registry
    from mewcode.tools.agent_tool import AgentTool
    from mewcode.worktree import WorktreeManager

    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(git_repo)),
        rule_engine=RuleEngine(),
        mode=mode or PermissionMode.BYPASS,
    )
    parent = Agent(
        client, create_default_registry(), "anthropic",
        work_dir=str(git_repo), permission_checker=checker,
    )
    mgr = TeamManager()
    mgr._detected_backend = BackendType.IN_PROCESS
    wt = WorktreeManager(repo_root=str(git_repo))
    loader = AgentLoader(str(git_repo))
    loader.load_all()
    tool = AgentTool(
        agent_loader=loader,
        task_manager=TaskManager(),
        trace_manager=TraceManager(),
        parent_agent=parent,
        enable_fork=False,
        worktree_manager=wt,
        team_manager=mgr,
    )
    return parent, mgr, tool


class TestInProcessLifecycle:
    @pytest.mark.asyncio
    async def test_teammate_long_lived_followup_shutdown_delete(self, git_repo):
        """T2.1/T2.3：handle 注册 + 追加消息可达 + shutdown→idle→TeamDelete 全链路。

        证伪机制：旧实现走 task_manager 简易循环——不注册 handle（TaskStop 失效）、
        60 秒静默死亡、shutdown 被当普通文本。
        """
        from mewcode.tools.agent_tool import AgentToolParams

        client = _RecordingClient()
        parent, mgr, tool = _make_lead(git_repo, client)
        res = await tool.execute(AgentToolParams(
            prompt="first task", description="d", team_name="alpha", name="worker",
        ))
        assert not res.is_error, res.output

        team = mgr.get_team("alpha")
        member = team.get_member("worker")
        assert member is not None
        # 旧实现这里必红：handle 从未注册
        assert member.agent_id in mgr._inprocess_handles

        await _wait(lambda: len(client.calls) >= 1)

        sm = SendMessageTool(
            mgr, "alpha", from_agent_id=parent.agent_id, from_agent_name="lead"
        )
        await sm.execute(SendMessageParams(to="worker", content="second task"))
        await _wait(lambda: len(client.calls) >= 2)
        assert any("second task" in c for c in client.calls[1])

        await sm.execute(SendMessageParams(
            to="worker", content="wrap up", type="shutdown_request",
        ))
        handle = mgr._inprocess_handles[member.agent_id]
        await _wait(lambda: handle.done)
        await asyncio.sleep(0.2)  # done-callback 落盘 idle

        team = mgr.get_team("alpha", refresh=True)
        assert team.get_member("worker").is_active is False
        # 全员 idle，无需 force 即可解散（旧实现 -p 模式这里恒失败）
        mgr.delete_team("alpha")

    @pytest.mark.asyncio
    async def test_taskstop_stops_inprocess_teammate(self, git_repo):
        """T2.2/T2.4：TaskStop 停得掉正在跑的 in-process 队友，idle 落盘 + lead 收到通知。

        证伪机制：旧实现 stop_member 查不到 handle，恒返回 nothing to stop。
        """
        from mewcode.tools.agent_tool import AgentToolParams
        from mewcode.tools.task_stop import TaskStopParams, TaskStopTool

        client = _RecordingClient(delay=5.0)
        parent, mgr, tool = _make_lead(git_repo, client)
        res = await tool.execute(AgentToolParams(
            prompt="slow task", description="d", team_name="alpha", name="worker",
        ))
        assert not res.is_error, res.output
        await _wait(lambda: len(client.calls) >= 1)  # 第一轮正在 sleep

        result = await TaskStopTool(mgr).execute(TaskStopParams(teammate="worker"))
        assert not result.is_error
        assert "stopped" in result.output

        team = mgr.get_team("alpha", refresh=True)
        assert team.get_member("worker").is_active is False
        lead_msgs = mgr.get_mailbox("alpha").read(team.lead_agent_id)
        assert any("[stopped]" in m.text for m in lead_msgs)
        mgr.delete_team("alpha")


class TestPlanApprovalInProcess:
    async def _spawn_planner(self, git_repo):
        from mewcode.tools.agent_tool import AgentToolParams

        client = _RecordingClient()
        parent, mgr, tool = _make_lead(git_repo, client)
        res = await tool.execute(AgentToolParams(
            prompt="plan task", description="d", team_name="alpha",
            name="planner", plan_mode_required=True,
        ))
        assert not res.is_error, res.output
        team = mgr.get_team("alpha")
        member = team.get_member("planner")
        sm = SendMessageTool(
            mgr, "alpha", from_agent_id=parent.agent_id, from_agent_name="lead"
        )
        mb = mgr.get_mailbox("alpha")

        def _request():
            return next(
                (m for m in mb.read(team.lead_agent_id)
                 if m.type == protocol.PLAN_APPROVAL_REQUEST),
                None,
            )

        await _wait(lambda: _request() is not None)
        return client, mgr, member, sm, mb, team, _request

    @pytest.mark.asyncio
    async def test_plan_approve_switches_mode_and_keeps_pending(self, git_repo):
        """T4.1/T4.2：审批请求可达 lead；批准后切 DEFAULT；等待期消息不丢。

        证伪机制：旧 in-process 路径根本没有审批循环（lead 永远收不到请求）；
        旧审批循环 consume 后丢弃非匹配消息。
        """
        from mewcode.permissions.modes import PermissionMode

        client, mgr, member, sm, mb, team, _request = await self._spawn_planner(git_repo)
        req = _request()
        assert req is not None

        # 审批等待期塞一条普通消息（旧实现会被吞掉）
        await sm.execute(SendMessageParams(to="planner", content="extra-note"))
        await sm.execute(SendMessageParams(
            to="planner", content="approved", type="plan_approval_response",
            request_id=req.request_id, approve=True,
        ))
        await _wait(lambda: len(client.calls) >= 2)
        assert any("extra-note" in c for c in client.calls[1]), "审批等待期消息被吞"

        handle = mgr._inprocess_handles[member.agent_id]
        assert handle.agent.permission_mode == PermissionMode.BYPASS

        await sm.execute(SendMessageParams(
            to="planner", content="done", type="shutdown_request",
        ))
        await _wait(lambda: handle.done)
        await asyncio.sleep(0.2)
        mgr.delete_team("alpha")

    @pytest.mark.asyncio
    async def test_plan_reject_keeps_plan_mode(self, git_repo):
        """T4.4：驳回带修改意见，队友保持 PLAN 并再次提交。"""
        from mewcode.permissions.modes import PermissionMode

        client, mgr, member, sm, mb, team, _request = await self._spawn_planner(git_repo)
        req = _request()
        await sm.execute(SendMessageParams(
            to="planner", content="revise step 3", type="plan_approval_response",
            request_id=req.request_id, approve=False,
        ))
        await _wait(lambda: len(client.calls) >= 2)
        assert any("revise step 3" in c for c in client.calls[1])
        handle = mgr._inprocess_handles[member.agent_id]
        assert handle.agent.permission_mode == PermissionMode.PLAN

        # 修订后再次提交审批
        await _wait(lambda: sum(
            1 for m in mb.read(team.lead_agent_id)
            if m.type == protocol.PLAN_APPROVAL_REQUEST
        ) >= 2)
        await sm.execute(SendMessageParams(
            to="planner", content="done", type="shutdown_request",
        ))
        await _wait(lambda: handle.done)
        await asyncio.sleep(0.2)
        mgr.delete_team("alpha")

    @pytest.mark.asyncio
    async def test_shutdown_aborts_pending_approval(self, git_repo):
        """T4.3：审批等待期收到 shutdown → 应答退出，不卡死。

        证伪机制：旧审批循环把 shutdown 当非匹配消息丢弃，队友永久卡在等待里。
        """
        client, mgr, member, sm, mb, team, _request = await self._spawn_planner(git_repo)
        await sm.execute(SendMessageParams(
            to="planner", content="abort", type="shutdown_request",
        ))
        handle = mgr._inprocess_handles[member.agent_id]
        await _wait(lambda: handle.done)
        lead_msgs = mb.consume(team.lead_agent_id)
        assert any(
            m.type == protocol.SHUTDOWN_RESPONSE and m.approve is True
            for m in lead_msgs
        )
        await asyncio.sleep(0.2)
        mgr.delete_team("alpha")


class TestTeamDeleteForce:
    def test_force_delete_and_uncommitted_warning(self, git_repo, tmp_path):
        """O1/O2：active 成员默认拒删；force 可删；未提交改动给告警不阻断。"""
        import subprocess

        from mewcode.teams.manager import TeamError

        mgr = TeamManager()
        mgr.create_team("alpha", lead_agent_id="lead-1")
        wt = tmp_path / "wt"
        subprocess.run(
            ["git", "-C", str(git_repo), "worktree", "add", str(wt), "-b", "wt-branch"],
            check=True, capture_output=True,
        )
        member = _member("worker", "w-1")
        member.worktree_path = str(wt)
        mgr.register_member("alpha", member)

        with pytest.raises(TeamError):
            mgr.delete_team("alpha")

        (wt / "dirty.txt").write_text("uncommitted", encoding="utf-8")
        warnings = mgr.delete_team("alpha", force=True)
        assert any("uncommitted" in w for w in warnings)
        assert not wt.exists()


# =====================================================================
# M3 / F3：worktree 隔离落地（证伪 D3 分裂脑）
# =====================================================================


class _ToolScriptClient(LLMClient):
    """每轮执行一组预设工具调用；脚本耗尽后返回结束文本。"""

    def __init__(self, turns: list[list[tuple[str, dict]]]) -> None:
        self.turns = turns
        self.i = 0

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator:
        from mewcode.tools.base import ToolCallComplete

        if self.i >= len(self.turns):
            yield TextDelta(text="done")
            yield StreamEnd(stop_reason="end_turn", input_tokens=1, output_tokens=1)
            return
        calls = self.turns[self.i]
        self.i += 1
        for n, (name, args) in enumerate(calls):
            yield ToolCallComplete(f"t{self.i}-{n}", name, args)
        yield StreamEnd(stop_reason="end_turn", input_tokens=1, output_tokens=1)


async def _shutdown_teammate(mgr, team_name, member_name, lead_id):
    sm = SendMessageTool(mgr, team_name, from_agent_id=lead_id, from_agent_name="lead")
    await sm.execute(SendMessageParams(
        to=member_name, content="wrap up", type="shutdown_request",
    ))


class TestWorkdirIsolation:
    @pytest.mark.asyncio
    async def test_clone_binds_paths_and_cwd(self, tmp_path):
        """T3.1/T3.2 机制层：克隆实例相对路径与 Bash cwd 都指向 work_dir，
        lead 原实例不受影响。证伪 cwd_provider 指向 lead / 相对路径按进程 CWD。
        """
        from mewcode.agents.tool_filter import clone_tools_for_workdir
        from mewcode.tools import create_default_registry

        lead_dir = tmp_path / "lead"
        wt = tmp_path / "wt"
        lead_dir.mkdir()
        wt.mkdir()
        (lead_dir / "x.txt").write_text("lead-content", encoding="utf-8")
        (wt / "x.txt").write_text("wt-content", encoding="utf-8")

        reg = create_default_registry()
        cloned = clone_tools_for_workdir(reg, str(wt))

        read_clone = cloned.get("ReadFile")
        res = await read_clone.execute(read_clone.params_model(file_path="x.txt"))
        assert "wt-content" in res.output
        assert "lead-content" not in res.output

        bash_clone = cloned.get("Bash")
        assert bash_clone._resolve_cwd() == str(wt)

        glob_clone = cloned.get("Glob")
        res = await glob_clone.execute(glob_clone.params_model(pattern="*.txt"))
        assert "x.txt" in res.output

        # lead 原实例保持未绑定（跟随进程 CWD 的原有行为）
        assert reg.get("ReadFile").work_dir is None
        assert reg.get("Bash") is not bash_clone

    def test_clone_scopes_enabled_os_sandbox_to_worktree(self, tmp_path):
        from mewcode.agents.tool_filter import clone_tools_for_workdir
        from mewcode.sandbox import SandboxConfig
        from mewcode.tools import create_default_registry

        lead = tmp_path / "lead"
        wt = tmp_path / "wt"
        lead.mkdir()
        wt.mkdir()
        registry = create_default_registry()
        bash = registry.get("Bash")
        bash.sandbox = object()
        bash.sandbox_config = SandboxConfig(
            allow_write=[str(lead)], deny_write=[str(lead / ".mewcode" / "config.yaml")],
            network_enabled=True,
        )

        cloned = clone_tools_for_workdir(registry, str(wt)).get("Bash")
        assert cloned.sandbox is bash.sandbox
        assert cloned.sandbox_config.allow_write == [str(wt)]
        assert str(wt / ".mewcode" / "config.yaml") in cloned.sandbox_config.deny_write
        assert str(wt / ".mewcode" / "permissions.local.yaml") in cloned.sandbox_config.deny_write
        assert str(lead / ".mewcode" / "config.yaml") not in cloned.sandbox_config.deny_write
        assert str(wt / ".env") in cloned.sandbox_config.deny_paths
        assert str(lead / ".env") not in cloned.sandbox_config.deny_paths
        assert cloned.sandbox_config.network_enabled is True
        assert bash.sandbox_config.allow_write == [str(lead)]

    @pytest.mark.asyncio
    async def test_clone_independent_state_cache(self, tmp_path):
        """T3.3：队友克隆吃不到 lead 的已读记录，未读先改被自己的 cache 拒绝。"""
        from mewcode.agents.tool_filter import clone_tools_for_workdir
        from mewcode.tools import create_default_registry

        wt = tmp_path / "wt"
        wt.mkdir()
        target = wt / "x.txt"
        target.write_text("old", encoding="utf-8")

        reg = create_default_registry()
        # lead 先读过这个文件（绝对路径记录进 lead 的 cache）
        lead_read = reg.get("ReadFile")
        await lead_read.execute(lead_read.params_model(file_path=str(target)))

        cloned = clone_tools_for_workdir(reg, str(wt))
        edit = cloned.get("EditFile")
        res = await edit.execute(edit.params_model(
            file_path="x.txt", old_string="old", new_string="new",
        ))
        assert res.is_error  # 队友自己的 cache 没有已读记录
        assert target.read_text(encoding="utf-8") == "old"

        # 队友自己读过后即可改
        read = cloned.get("ReadFile")
        await read.execute(read.params_model(file_path="x.txt"))
        res = await edit.execute(edit.params_model(
            file_path="x.txt", old_string="old", new_string="new",
        ))
        assert not res.is_error
        assert target.read_text(encoding="utf-8") == "new"

    @pytest.mark.asyncio
    async def test_concurrent_clones_no_cross_write(self, tmp_path):
        """T3.4：两个队友并发写各自 worktree 同名文件，互不覆盖。"""
        from mewcode.agents.tool_filter import clone_tools_for_workdir
        from mewcode.tools import create_default_registry

        reg = create_default_registry()
        wts = []
        clones = []
        for name in ("a", "b"):
            wt = tmp_path / name
            wt.mkdir()
            wts.append(wt)
            clones.append(clone_tools_for_workdir(reg, str(wt)))

        async def write(clone, content):
            tool = clone.get("WriteFile")
            return await tool.execute(tool.params_model(
                file_path="same.txt", content=content,
            ))

        r1, r2 = await asyncio.gather(
            write(clones[0], "from-a"), write(clones[1], "from-b")
        )
        assert not r1.is_error and not r2.is_error
        assert (wts[0] / "same.txt").read_text(encoding="utf-8") == "from-a"
        assert (wts[1] / "same.txt").read_text(encoding="utf-8") == "from-b"

    @pytest.mark.asyncio
    async def test_teammate_edit_lands_in_worktree(self, git_repo):
        """T3.2 端到端：in-process 队友相对路径 EditFile 落 worktree，
        主仓库同路径文件纹丝不动。证伪共享工具实例直写主仓库。
        """
        from mewcode.tools.agent_tool import AgentToolParams

        client = _ToolScriptClient([
            [("ReadFile", {"file_path": "f.txt"})],
            [("EditFile", {
                "file_path": "f.txt",
                "old_string": "base",
                "new_string": "teammate-was-here",
            })],
        ])
        parent, mgr, tool = _make_lead(git_repo, client)
        res = await tool.execute(AgentToolParams(
            prompt="edit f.txt", description="d", team_name="alpha", name="worker",
        ))
        assert not res.is_error, res.output
        team = mgr.get_team("alpha")
        member = team.get_member("worker")
        handle = mgr._inprocess_handles[member.agent_id]

        await _wait(lambda: client.i >= 2)
        await asyncio.sleep(0.2)  # 等第二轮工具执行落盘

        wt_file = Path(member.worktree_path) / "f.txt"
        assert wt_file.read_text(encoding="utf-8") == "teammate-was-here"
        assert (git_repo / "f.txt").read_text(encoding="utf-8") == "base"

        await _shutdown_teammate(mgr, "alpha", "worker", parent.agent_id)
        await _wait(lambda: handle.done)
        await asyncio.sleep(0.2)
        mgr.delete_team("alpha")

    @pytest.mark.asyncio
    async def test_one_shot_worktree_subagent_isolated(self, git_repo):
        """T3.5：一次性 worktree 子 Agent（isolation: worktree）同样隔离。"""
        from mewcode.tools.agent_tool import AgentToolParams

        agents_dir = git_repo / ".mewcode" / "agents"
        agents_dir.mkdir(parents=True)
        (agents_dir / "wt-agent.md").write_text(
            "---\nname: wt-agent\ndescription: isolated writer\n"
            "isolation: worktree\n---\nYou write files.\n",
            encoding="utf-8",
        )
        client = _ToolScriptClient([
            [("ReadFile", {"file_path": "f.txt"})],
            [("EditFile", {
                "file_path": "f.txt",
                "old_string": "base",
                "new_string": "oneshot-was-here",
            })],
        ])
        parent, mgr, tool = _make_lead(git_repo, client)
        res = await tool.execute(AgentToolParams(
            prompt="edit f.txt", description="d", subagent_type="wt-agent",
        ))
        assert not res.is_error, res.output

        assert (git_repo / "f.txt").read_text(encoding="utf-8") == "base"
        wt_root = git_repo / ".mewcode" / "worktrees"
        edited = [
            p for p in wt_root.glob("*/f.txt")
            if p.read_text(encoding="utf-8") == "oneshot-was-here"
        ]
        assert edited, "一次性 worktree 子 Agent 的修改没有落在 worktree 里"


# =====================================================================
# M3 / F7：权限继承 + lead_work_dir（证伪 D8 两头失衡）
# =====================================================================


class TestPermissionInheritance:
    @pytest.mark.asyncio
    async def test_parent_accept_edits_subagent_can_write(self, git_repo, monkeypatch):
        """T7.1a：父 acceptEdits → general-purpose 前台子 Agent 写文件成功。
        证伪旧实现硬编码 default → 非交互 ask→deny 干不了活。
        """
        from mewcode.permissions.modes import PermissionMode
        from mewcode.tools.agent_tool import AgentToolParams

        # 真实装配里进程 CWD == lead work_dir；前台子 Agent 工具未克隆，
        # 相对路径按进程 CWD 解析，这里对齐该条件
        monkeypatch.chdir(git_repo)
        client = _ToolScriptClient([
            [("WriteFile", {"file_path": "out.txt", "content": "sub-wrote"})],
        ])
        parent, mgr, tool = _make_lead(git_repo, client, mode=PermissionMode.ACCEPT_EDITS)
        res = await tool.execute(AgentToolParams(prompt="write out.txt", description="d"))
        assert not res.is_error, res.output
        assert (git_repo / "out.txt").read_text(encoding="utf-8") == "sub-wrote"

    @pytest.mark.asyncio
    async def test_parent_default_subagent_write_denied(self, git_repo, monkeypatch):
        """T7.1b：父 DEFAULT → 子 Agent 写仍被 deny（安全默认，弹不了确认框）。"""
        from mewcode.permissions.modes import PermissionMode
        from mewcode.tools.agent_tool import AgentToolParams

        monkeypatch.chdir(git_repo)
        client = _ToolScriptClient([
            [("WriteFile", {"file_path": "out.txt", "content": "sub-wrote"})],
        ])
        parent, mgr, tool = _make_lead(git_repo, client, mode=PermissionMode.DEFAULT)
        await tool.execute(AgentToolParams(prompt="write out.txt", description="d"))
        assert not (git_repo / "out.txt").exists()

    def test_explicit_mode_overrides_parent(self, git_repo):
        """T7.3：定义显式 permissionMode 覆盖父会话；留空继承。"""
        from mewcode.permissions.modes import PermissionMode

        client = _RecordingClient()
        parent, mgr, tool = _make_lead(git_repo, client, mode=PermissionMode.BYPASS)
        assert tool._resolve_permission_mode("") == PermissionMode.BYPASS
        assert tool._resolve_permission_mode("default") == PermissionMode.DEFAULT
        assert tool._resolve_permission_mode("acceptEdits") == PermissionMode.ACCEPT_EDITS

        # 内置 general-purpose 未写 permissionMode → 默认 ""（继承）
        defn = tool._agent_loader.get("general-purpose")
        assert defn is not None
        assert defn.permission_mode == ""

    def test_lead_work_dir_persisted_and_rules_reachable(self, git_repo):
        """T7.2 数据流：leadWorkDir 落盘可读；lead 项目 deny 规则从 lead 目录
        可达，而 worktree 目录里没有规则文件（.mewcode 被 gitignore）。
        证伪 worker 按自身 worktree 找规则导致项目 deny 静默失效。
        """
        from mewcode.permissions import RuleEngine
        from mewcode.teams.models import AgentTeam

        mgr = TeamManager()
        team = mgr.create_team(
            "alpha", lead_agent_id="lead-1", lead_work_dir=str(git_repo)
        )
        reloaded = AgentTeam.load(team.config_path)
        assert reloaded.lead_work_dir == str(git_repo)

        rules_dir = git_repo / ".mewcode"
        rules_dir.mkdir(exist_ok=True)
        (rules_dir / "permissions.yaml").write_text(
            '- rule: "Bash(rm *)"\n  effect: deny\n', encoding="utf-8"
        )
        lead_engine = RuleEngine(
            project_rules_path=Path(reloaded.lead_work_dir) / ".mewcode" / "permissions.yaml"
        )
        assert len(lead_engine.snapshot()) == 1

        wt_dir = git_repo / ".mewcode" / "worktrees" / "someone"
        wt_engine = RuleEngine(
            project_rules_path=wt_dir / ".mewcode" / "permissions.yaml"
        )
        assert wt_engine.snapshot() == []

    def test_old_config_without_lead_work_dir(self, tmp_path):
        """T7.4：旧 config.json 无 leadWorkDir → 缺省空串，不崩。"""
        from mewcode.teams.models import AgentTeam

        team = AgentTeam.from_dict({
            "name": "legacy", "leadAgentId": "l", "members": [],
        })
        assert team.lead_work_dir == ""


# =====================================================================
# M3 / O3：队友沙箱越界 ask→deny（证伪 BYPASS 跳过沙箱）
# =====================================================================


class TestSandboxDeny:
    @pytest.fixture(autouse=True)
    def _neutral_tempdir(self, tmp_path, monkeypatch):
        """PathSandbox 默认把系统临时目录整个列为允许根，而 pytest tmp_path
        正在其下——不中立化它，"越界"路径其实没越界，测不到真判定。
        """
        import tempfile

        neutral = tmp_path / "neutral-temp"
        neutral.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(neutral))

    def test_bypass_sandbox_deny_blocks_outside_write(self, tmp_path):
        """O3 机制层：sandbox_deny=True 时 BYPASS 也拦越界写；
        旧语义（False）BYPASS 放行——两个判定必须不同。
        """
        from mewcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionChecker,
            PermissionMode,
            RuleEngine,
        )
        from mewcode.tools.write_file import WriteFile

        wt = tmp_path / "wt"
        wt.mkdir()
        outside = tmp_path / "outside.txt"
        tool = WriteFile()
        args = {"file_path": str(outside), "content": "x"}

        hard = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(wt)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.BYPASS,
            sandbox_deny=True,
        )
        assert hard.check(tool, args).effect == "deny"

        legacy = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(wt)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.BYPASS,
        )
        assert legacy.check(tool, args).effect != "deny"

        # 隔离区内写入不受影响
        inside = {"file_path": str(wt / "ok.txt"), "content": "x"}
        assert hard.check(tool, inside).effect != "deny"

    @pytest.mark.asyncio
    async def test_teammate_absolute_path_write_denied_e2e(self, git_repo):
        """O3 端到端：队友用绝对路径写主仓库 → deny，主仓库文件不出现。"""
        from mewcode.tools.agent_tool import AgentToolParams

        evil = git_repo / "evil.txt"
        client = _ToolScriptClient([
            [("WriteFile", {"file_path": str(evil), "content": "pwned"})],
        ])
        parent, mgr, tool = _make_lead(git_repo, client)
        res = await tool.execute(AgentToolParams(
            prompt="write", description="d", team_name="alpha", name="worker",
        ))
        assert not res.is_error, res.output
        team = mgr.get_team("alpha")
        member = team.get_member("worker")
        handle = mgr._inprocess_handles[member.agent_id]

        await _wait(lambda: client.i >= 1)
        await asyncio.sleep(0.2)
        assert not evil.exists()

        await _shutdown_teammate(mgr, "alpha", "worker", parent.agent_id)
        await _wait(lambda: handle.done)
        await asyncio.sleep(0.2)
        mgr.delete_team("alpha")
