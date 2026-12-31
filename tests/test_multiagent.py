"""针对子 Agent 与多 Agent 协作两阶段升级的专项测试：
1. 前台子 Agent 真并发（AgentTool.is_concurrency_safe = True + 并发批次）
2. 动态 isolation="worktree" 参数生效与校验
3. 计划审批通过后切回 BYPASS（或定义指定模式）
4. Transcript 持久化与 Agent(resume=agent_id) 恢复续聊
5. SharedTaskStore 自动解锁下游依赖 + 原子防抢单校验
6. 多 Agent 生命周期钩子：subagent_start / subagent_stop / teammate_idle / task_completed
"""
from __future__ import annotations

import asyncio
import re
import subprocess
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from mewcode.agent import Agent, partition_tool_calls
from mewcode.agents.loader import AgentLoader
from mewcode.agents.task_manager import TaskManager
from mewcode.agents.trace import TraceManager
from mewcode.hooks import Action, Hook, HookEngine, LifecycleEvent
from mewcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from mewcode.teams.manager import TeamManager
from mewcode.teams.shared_task import SharedTaskStore, TaskClaimConflictError
from mewcode.teams.spawn_inprocess import spawn_inprocess_teammate
from mewcode.teams.transcript import load_subagent_transcript, load_transcript
from mewcode.tools import ToolRegistry
from mewcode.tools.agent_tool import AgentTool, AgentToolParams
from mewcode.tools.base import StreamEnd, TextDelta, ToolCallComplete
from mewcode.tools.task_update import TaskUpdateParams, TaskUpdateTool
from mewcode.worktree.manager import WorktreeManager


class _ScriptedClient:
    """按序返回预设文本回复，并记录每次请求看到的 messages。"""

    def __init__(self, responses: list[str], delay: float = 0.0) -> None:
        self._responses = list(responses)
        self._delay = delay
        self.calls: list[list[dict[str, Any]]] = []
        self.active_concurrency = 0
        self.max_concurrency = 0

    async def stream(
        self,
        conversation: Any,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[Any]:
        self.active_concurrency += 1
        self.max_concurrency = max(self.max_concurrency, self.active_concurrency)
        try:
            self.calls.append([
                {"role": m.role, "content": m.content}
                for m in conversation.history
            ])
            if self._delay:
                await asyncio.sleep(self._delay)
            text = self._responses.pop(0) if self._responses else "ok"
            yield TextDelta(text=text)
            yield StreamEnd(stop_reason="end_turn")
        finally:
            self.active_concurrency -= 1


def _make_parent_agent(
    tmp_path: Path,
    client: Any,
    hook_engine: HookEngine | None = None,
    mode: PermissionMode = PermissionMode.BYPASS,
) -> Agent:
    registry = ToolRegistry()
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=mode,
    )
    agent = Agent(
        client=client,
        registry=registry,
        protocol="anthropic",
        work_dir=str(tmp_path),
        permission_checker=checker,
        hook_engine=hook_engine,
    )
    agent.session_id = "test-session"
    Path(agent.session_dir).mkdir(parents=True, exist_ok=True)
    return agent


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True, capture_output=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)


# ---------------------------------------------------------------------------
# 1. 前台子 Agent 真并发
# ---------------------------------------------------------------------------


class TestSubagentConcurrency:
    def test_agent_tool_grouped_into_concurrent_batch(self, tmp_path: Path):
        client = _ScriptedClient(["a", "b"])
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(loader, TaskManager(), TraceManager(), parent)
        assert tool.is_concurrency_safe is True

        parent.registry.register(tool)
        batches = partition_tool_calls(
            [
                ToolCallComplete(tool_id="1", tool_name="Agent", arguments={}),
                ToolCallComplete(tool_id="2", tool_name="Agent", arguments={}),
            ],
            parent.registry,
        )
        assert len(batches) == 1
        assert batches[0].concurrent is True
        assert len(batches[0].calls) == 2

    @pytest.mark.asyncio
    async def test_parallel_foreground_subagents_overlap(self, tmp_path: Path):
        client = _ScriptedClient(["r1", "r2", "r3"], delay=0.1)
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(loader, TaskManager(), TraceManager(), parent)

        results = await asyncio.gather(
            tool.execute(AgentToolParams(prompt="p1", description="d1", subagent_type="Explore")),
            tool.execute(AgentToolParams(prompt="p2", description="d2", subagent_type="Explore")),
            tool.execute(AgentToolParams(prompt="p3", description="d3", subagent_type="Explore")),
        )
        assert all(r.outcome == "succeeded" for r in results)
        assert client.max_concurrency >= 2


# ---------------------------------------------------------------------------
# 2. 动态 isolation="worktree"
# ---------------------------------------------------------------------------


class TestDynamicWorktreeIsolation:
    @pytest.mark.asyncio
    async def test_invalid_isolation_rejected(self, tmp_path: Path):
        client = _ScriptedClient(["ok"])
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(loader, TaskManager(), TraceManager(), parent)

        res = await tool.execute(
            AgentToolParams(prompt="hi", description="d", isolation="docker")
        )
        assert res.outcome == "not_started"
        assert res.error_code == "invalid_arguments"

    @pytest.mark.asyncio
    async def test_param_isolation_worktree_overrides_definition(self, tmp_path: Path):
        repo = tmp_path / "repo"
        repo.mkdir()
        _init_git_repo(repo)

        client = _ScriptedClient(["worktree-done"])
        parent = _make_parent_agent(repo, client)
        loader = AgentLoader(str(repo))
        loader.load_all()
        wt_mgr = WorktreeManager(str(repo))
        tool = AgentTool(
            loader, TaskManager(), TraceManager(), parent, worktree_manager=wt_mgr
        )

        # general-purpose 定义本身未设 isolation，但调用时显式传 isolation="worktree"
        res = await tool.execute(
            AgentToolParams(
                prompt="check repo",
                description="wt-check",
                subagent_type="general-purpose",
                isolation="worktree",
            )
        )
        assert res.outcome == "succeeded"
        assert "worktree-done" in res.output
        assert "[agent_id:" in res.output
        # 确认发送给子 Agent 的 prompt 带有 worktree 隔离提示
        first_user_msgs = [
            m for m in client.calls[0] if m.get("role") == "user"
        ]
        assert any("worktree" in str(m.get("content", "")).lower() for m in first_user_msgs)


# ---------------------------------------------------------------------------
# 3. Transcript 持久化 & Agent(resume=...)
# ---------------------------------------------------------------------------


class TestSubagentTranscriptAndResume:
    @pytest.mark.asyncio
    async def test_foreground_subagent_persists_and_resumes(self, tmp_path: Path):
        client = _ScriptedClient(["first-answer", "second-answer"])
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(loader, TaskManager(), TraceManager(), parent)

        r1 = await tool.execute(
            AgentToolParams(
                prompt="Remember secret token ALPHA-42",
                description="step1",
                subagent_type="Explore",
            )
        )
        assert r1.outcome == "succeeded"
        m = re.search(r"\[agent_id:\s*([^\]]+)\]", r1.output)
        assert m is not None
        agent_id = m.group(1).strip()

        # 磁盘上已持久化 transcript
        loaded = load_subagent_transcript(parent.session_dir, agent_id)
        assert loaded is not None
        conv, meta = loaded
        assert meta["agent_type"] == "Explore"
        assert any("ALPHA-42" in msg.content for msg in conv.history)

        # 清空内存快照，验证能直接从磁盘恢复
        tool._subagent_snapshots.clear()

        r2 = await tool.execute(
            AgentToolParams(
                prompt="What was the secret token?",
                description="step2",
                resume=agent_id,
            )
        )
        assert r2.outcome == "succeeded"
        assert "second-answer" in r2.output
        assert f"[agent_id: {agent_id}]" in r2.output

        # 第二次调用 LLM 时，历史上下文中确实带着第一轮的 ALPHA-42 和 first-answer
        second_call_blob = str(client.calls[1])
        assert "ALPHA-42" in second_call_blob
        assert "first-answer" in second_call_blob
        assert "What was the secret token?" in second_call_blob

    @pytest.mark.asyncio
    async def test_resume_unknown_agent_returns_not_found(self, tmp_path: Path):
        client = _ScriptedClient(["unused"])
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(loader, TaskManager(), TraceManager(), parent)

        res = await tool.execute(
            AgentToolParams(prompt="hi", description="d", resume="nonexistent-id")
        )
        assert res.outcome == "not_started"
        assert res.error_code == "not_found"


# ---------------------------------------------------------------------------
# 4. SharedTaskStore 自动解锁下游 + 原子防抢单
# ---------------------------------------------------------------------------


class TestSharedTaskAutoUnblockAndClaim:
    def test_complete_task_auto_unblocks_downstream(self, tmp_path: Path):
        store = SharedTaskStore(tmp_path / "tasks.json")
        store.init_empty()
        t1 = store.create(title="step 1")
        t2 = store.create(title="step 2", blocked_by=[t1.id])
        store.update(t2.id, status="blocked")

        store.update(t1.id, status="completed")
        assert store.last_unblocked == [t2.id]

        t2_after = store.get(t2.id)
        assert t2_after is not None
        assert t2_after.blocked_by == []
        assert t2_after.status == "pending"

    def test_claim_conflict_blocks_silent_overwrite(self, tmp_path: Path):
        store = SharedTaskStore(tmp_path / "tasks.json")
        store.init_empty()
        t1 = store.create(title="build api")

        store.update(t1.id, assignee="alice")
        # 同一人幂等更新 OK
        store.update(t1.id, assignee="alice", status="in_progress")

        # 他人直接抢单被拒绝
        with pytest.raises(TaskClaimConflictError) as exc_info:
            store.update(t1.id, assignee="bob")
        assert exc_info.value.current_assignee == "alice"

        # force_reassign=True 允许显式改派
        reassigned = store.update(t1.id, assignee="bob", force_reassign=True)
        assert reassigned is not None
        assert reassigned.assignee == "bob"

    @pytest.mark.asyncio
    async def test_task_update_tool_reports_conflict_and_unblocked(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("mewcode.teams.models.teams_base_dir", lambda: tmp_path / "teams")
        mgr = TeamManager()
        team = mgr.create_team("t-claim", "lead-1")
        store = mgr.get_task_store(team.name)
        assert store is not None
        t1 = store.create(title="upstream")
        t2 = store.create(title="downstream", blocked_by=[t1.id])
        store.update(t2.id, status="blocked")

        tool = TaskUpdateTool(mgr, team.name)
        r_ok = await tool.execute(TaskUpdateParams(task_id=t1.id, assignee="alice"))
        assert r_ok.outcome == "succeeded"

        r_conflict = await tool.execute(TaskUpdateParams(task_id=t1.id, assignee="bob"))
        assert r_conflict.outcome == "not_started"
        assert r_conflict.error_code == "precondition_failed"
        assert "alice" in r_conflict.output

        r_done = await tool.execute(TaskUpdateParams(task_id=t1.id, status="completed"))
        assert r_done.outcome == "succeeded"
        assert f"unblocked tasks: {t2.id}" in r_done.output


# ---------------------------------------------------------------------------
# 5. 多 Agent 生命周期钩子
# ---------------------------------------------------------------------------


class TestMultiAgentLifecycleHooks:
    @pytest.mark.asyncio
    async def test_subagent_start_and_stop_gate_retry(self, tmp_path: Path):
        start_hook = Hook(
            id="on-start",
            event=LifecycleEvent.SUBAGENT_START.value,
            action=Action(type="prompt", message="started:$AGENT_TYPE:$AGENT_NAME"),
        )
        # once=True：第一次 stop 拦截打回，子 Agent 修复后第二次通过
        stop_gate = Hook(
            id="require-tests",
            event=LifecycleEvent.SUBAGENT_STOP.value,
            action=Action(type="prompt", message="Please include test results."),
            reject=True,
            once=True,
        )
        engine = HookEngine(hooks=[start_hook, stop_gate])

        client = _ScriptedClient(["initial draft", "fixed with tests passed"])
        parent = _make_parent_agent(tmp_path, client, hook_engine=engine)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(loader, TaskManager(), TraceManager(), parent)

        res = await tool.execute(
            AgentToolParams(prompt="do work", description="d", subagent_type="Explore", name="scout")
        )
        assert res.outcome == "succeeded"
        assert "fixed with tests passed" in res.output
        # 确认被拦回后确实发了第二次请求且带有门禁反馈
        assert len(client.calls) == 2
        assert "Please include test results." in str(client.calls[1])
        notes = engine.drain_notifications()
        assert any(n.hook_id == "on-start" and "started:Explore:scout" in n.output for n in notes)

    @pytest.mark.asyncio
    async def test_task_completed_gate_blocks_completion(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("mewcode.teams.models.teams_base_dir", lambda: tmp_path / "teams")
        mgr = TeamManager()
        team = mgr.create_team("t-gate", "lead-1")
        store = mgr.get_task_store(team.name)
        assert store is not None
        t1 = store.create(title="implement feature", assignee="alice")

        gate_hook = Hook(
            id="lint-gate",
            event=LifecycleEvent.TASK_COMPLETED.value,
            action=Action(type="prompt", message="unit tests failing"),
            reject=True,
            once=True,
        )
        engine = HookEngine(hooks=[gate_hook])
        tool = TaskUpdateTool(mgr, team.name, hook_engine=engine, agent_name="alice")

        # 第一次被门禁拦截，状态不能变成 completed
        r1 = await tool.execute(TaskUpdateParams(task_id=t1.id, status="completed"))
        assert r1.outcome == "not_started"
        assert "unit tests failing" in r1.output
        assert store.get(t1.id).status == "pending"

        # 第二次（once=True 不再拦截）顺利完成
        r2 = await tool.execute(TaskUpdateParams(task_id=t1.id, status="completed"))
        assert r2.outcome == "succeeded"
        assert store.get(t1.id).status == "completed"

    @pytest.mark.asyncio
    async def test_teammate_idle_gate_and_transcript_save(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("mewcode.teams.models.teams_base_dir", lambda: tmp_path / "teams")
        mgr = TeamManager()
        team = mgr.create_team("t-idle-gate", "lead-1")
        mailbox = mgr.get_mailbox(team.name)
        assert mailbox is not None

        idle_gate = Hook(
            id="verify-before-idle",
            event=LifecycleEvent.TEAMMATE_IDLE.value,
            action=Action(type="prompt", message="Run pytest before going idle"),
            reject=True,
            once=True,
        )
        engine = HookEngine(hooks=[idle_gate])
        client = _ScriptedClient(["done round 1", "pytest passed round 2"])
        agent = _make_parent_agent(tmp_path, client, hook_engine=engine)
        agent.agent_id = "worker-1"

        handle = spawn_inprocess_teammate(
            agent=agent,
            prompt="implement x",
            name="worker",
            team_name=team.name,
            mailbox=mailbox,
            lead_key=team.lead_agent_id,
            inbox_key="worker-1",
        )
        try:
            # 等待两轮执行完成后发出的 idle 通知
            for _ in range(40):
                msgs = mailbox.consume(team.lead_agent_id)
                if msgs:
                    break
                await asyncio.sleep(0.05)
            assert len(msgs) == 1
            assert "[idle]" in msgs[0].text
            # 确认因为 teammate_idle 门禁拦截，队友执行了 2 轮
            assert len(client.calls) == 2
            assert "Run pytest before going idle" in str(client.calls[1])

            # 确认队友对话记录已落盘
            saved = load_transcript(team.name, "worker-1")
            assert saved is not None
            assert any("pytest passed round 2" in m.content for m in saved.history)
        finally:
            handle.cancel()
            try:
                await handle.task
            except asyncio.CancelledError:
                pass


# ---------------------------------------------------------------------------
# 6. 工程收口：TaskStop 统一止损 + 并发/超时/预算护栏 + 后台 worktree & stop hook
# ---------------------------------------------------------------------------


class TestGuardrailsAndUnifiedStop:
    @pytest.mark.asyncio
    async def test_task_stop_cancels_background_subagent(self, tmp_path: Path):
        from mewcode.tools.task_stop import TaskStopParams, TaskStopTool

        client = _ScriptedClient(["slow-result"], delay=5.0)
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        task_mgr = TaskManager()
        agent_tool = AgentTool(loader, task_mgr, TraceManager(), parent)

        launch = await agent_tool.execute(
            AgentToolParams(
                prompt="long task",
                description="bg",
                subagent_type="Explore",
                run_in_background=True,
                name="slow-scout",
            )
        )
        m = re.search(r"Task ID:\s*(\S+)", launch.output)
        assert m is not None
        task_id = m.group(1)

        stop_tool = TaskStopTool(team_manager=TeamManager(), task_manager=task_mgr)
        res = await stop_tool.execute(TaskStopParams(task_id=task_id))
        assert res.outcome == "succeeded"
        assert "stopped" in res.output

        # 等待取消落定
        await asyncio.sleep(0.05)
        bg = task_mgr.get(task_id)
        assert bg is not None
        assert bg.status == "cancelled"

    @pytest.mark.asyncio
    async def test_concurrency_semaphore_caps_parallel_subagents(self, tmp_path: Path):
        client = _ScriptedClient(["1", "2", "3", "4", "5"], delay=0.06)
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(
            loader,
            TaskManager(),
            TraceManager(),
            parent,
            max_concurrent_agents=2,
        )

        results = await asyncio.gather(
            *[
                tool.execute(
                    AgentToolParams(prompt=f"p{i}", description=f"d{i}", subagent_type="Explore")
                )
                for i in range(5)
            ]
        )
        assert all(r.outcome == "succeeded" for r in results)
        assert client.max_concurrency <= 2

    @pytest.mark.asyncio
    async def test_subagent_timeout_fails_cleanly(self, tmp_path: Path):
        client = _ScriptedClient(["never"], delay=2.0)
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(
            loader,
            TaskManager(),
            TraceManager(),
            parent,
            subagent_timeout_seconds=0.05,
        )

        res = await tool.execute(
            AgentToolParams(prompt="slow", description="d", subagent_type="Explore")
        )
        assert res.outcome == "failed"
        assert "timed out" in res.output

    @pytest.mark.asyncio
    async def test_token_budget_circuit_breaker(self, tmp_path: Path):
        client = _ScriptedClient(["r1", "r2"])
        parent = _make_parent_agent(tmp_path, client)
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        tool = AgentTool(
            loader,
            TaskManager(),
            TraceManager(),
            parent,
            token_budget=100,
        )
        # 模拟前面已消耗超过预算
        tool._consumed_tokens = 120
        res = await tool.execute(
            AgentToolParams(prompt="more work", description="d", subagent_type="Explore")
        )
        assert res.outcome == "not_started"
        assert res.error_code == "precondition_failed"
        assert "budget exhausted" in res.output

    @pytest.mark.asyncio
    async def test_worktree_background_runs_and_fires_stop_hook(self, tmp_path: Path):
        repo = tmp_path / "repo"
        repo.mkdir()
        _init_git_repo(repo)

        stop_hook = Hook(
            id="bg-stop-log",
            event=LifecycleEvent.SUBAGENT_STOP.value,
            action=Action(type="prompt", message="bg-stopped:$AGENT_NAME"),
        )
        engine = HookEngine(hooks=[stop_hook])
        client = _ScriptedClient(["bg-wt-done"])
        parent = _make_parent_agent(repo, client, hook_engine=engine)
        loader = AgentLoader(str(repo))
        loader.load_all()
        task_mgr = TaskManager()
        wt_mgr = WorktreeManager(str(repo))
        tool = AgentTool(
            loader, task_mgr, TraceManager(), parent, worktree_manager=wt_mgr
        )

        res = await tool.execute(
            AgentToolParams(
                prompt="check in bg wt",
                description="bg-wt",
                subagent_type="general-purpose",
                isolation="worktree",
                run_in_background=True,
                name="bg-wt-worker",
            )
        )
        assert res.outcome == "succeeded"
        assert "worktree isolated" in res.output

        # 等待后台任务完成
        completed = []
        for _ in range(40):
            completed = task_mgr.poll_completed()
            if completed:
                break
            await asyncio.sleep(0.05)
        assert len(completed) == 1
        assert completed[0].status == "completed"
        assert "bg-wt-done" in completed[0].result

        notes = engine.drain_notifications()
        assert any(n.hook_id == "bg-stop-log" and "bg-stopped:bg-wt-worker" in n.output for n in notes)


# ---------------------------------------------------------------------------
# 7. Lead 共享任务板直连 & Fork 继承父指令（Prompt Cache 前缀对齐）
# ---------------------------------------------------------------------------


class TestLeadTaskBoardAndForkCache:
    @pytest.mark.asyncio
    async def test_lead_coordination_tools_can_manage_shared_tasks(self, tmp_path: Path, monkeypatch):
        from mewcode.agents.tool_filter import apply_coordinator_filter
        from mewcode.teams.manager import register_lead_coordination_tools
        from mewcode.tools.task_create import TaskCreateParams
        from mewcode.tools.task_list import TaskListParams

        monkeypatch.setattr("mewcode.teams.models.teams_base_dir", lambda: tmp_path / "teams")
        client = _ScriptedClient(["ok"])
        lead = _make_parent_agent(tmp_path, client)
        lead.agent_id = "lead-coord-1"
        mgr = TeamManager()
        mgr.create_team("dag-team", lead_agent_id=lead.agent_id)

        register_lead_coordination_tools(lead.registry, lead, mgr)
        narrowed = apply_coordinator_filter(lead.registry)
        names = {t.name for t in narrowed.list_tools()}
        assert {"SendMessage", "TaskCreate", "TaskGet", "TaskList", "TaskUpdate"} <= names

        # Lead 无需手动传 team_name 即可自动定位唯一领导的团队并建任务
        create_tool = narrowed.get("TaskCreate")
        list_tool = narrowed.get("TaskList")
        assert create_tool is not None and list_tool is not None

        r_create = await create_tool.execute(TaskCreateParams(title="design schema"))
        assert r_create.outcome == "succeeded"
        r_list = await list_tool.execute(TaskListParams())
        assert "design schema" in r_list.output

    @pytest.mark.asyncio
    async def test_fork_inherits_parent_instructions_content(self, tmp_path: Path):
        from mewcode.conversation import ConversationManager

        client = _ScriptedClient(["fork-done"])
        parent = _make_parent_agent(tmp_path, client)
        parent.instructions_content = "PROJECT_RULES: Always use strict typing."
        parent_conv = ConversationManager()
        parent_conv.add_user_message("parent context")
        parent._current_conversation = parent_conv

        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        task_mgr = TaskManager()
        tool = AgentTool(loader, task_mgr, TraceManager(), parent, enable_fork=True)

        res = await tool.execute(AgentToolParams(prompt="do fork task", description="fork"))
        assert res.outcome == "succeeded"

        completed = []
        for _ in range(40):
            completed = task_mgr.poll_completed()
            if completed:
                break
            await asyncio.sleep(0.05)
        assert len(completed) == 1
        assert completed[0].agent.instructions_content == parent.instructions_content


# ---------------------------------------------------------------------------
# 8. 边角一致性收口：worktree 提示词、队友禁套娃工具、Trace 回填、窗格发送者 ID
# ---------------------------------------------------------------------------


class TestConsistencyPolish:
    def test_worktree_notice_does_not_claim_inherited_conversation(self):
        from mewcode.worktree.integration import build_worktree_notice

        notice = build_worktree_notice("/repo", "/repo/.wt/a1")
        assert "inherited the parent agent's conversation" not in notice
        assert "/repo/.wt/a1" in notice

    def test_teammate_tools_exclude_nested_worktree_and_cron(self):
        from mewcode.agents.tool_filter import (
            IN_PROCESS_TEAMMATE_ALLOWED_TOOLS,
            TEAMMATE_DISALLOWED_TOOLS,
        )

        for forbidden in ("EnterWorktree", "ExitWorktree", "CronCreate", "CronDelete", "CronList"):
            assert forbidden in TEAMMATE_DISALLOWED_TOOLS
            assert forbidden not in IN_PROCESS_TEAMMATE_ALLOWED_TOOLS

    def test_teammate_completion_backfills_trace_manager(self, tmp_path: Path, monkeypatch):
        from unittest.mock import MagicMock
        from mewcode.teams.models import TeammateInfo
        from mewcode.teams.progress import TeammateProgress
        from mewcode.teams.spawn_inprocess import InProcessTeammateHandle

        monkeypatch.setattr("mewcode.teams.models.teams_base_dir", lambda: tmp_path / "teams")
        trace = TraceManager()
        node = trace.create(agent_type="general-purpose", parent_id="lead-1", trace_id="tr-1")

        mgr = TeamManager(trace_manager=trace)
        mgr.create_team("trace-team", lead_agent_id="lead-1")
        mgr.register_member(
            "trace-team",
            TeammateInfo(
                name="w1",
                agent_id=node.agent_id,
                agent_type="general-purpose",
                model="inherit",
                worktree_path="",
                backend_type="in-process",
            ),
        )
        fake_agent = MagicMock(total_input_tokens=1200, total_output_tokens=300)
        prog = TeammateProgress(name="w1", team_name="trace-team")
        prog.record_tool_use("ReadFile", {})
        prog.record_tool_use("EditFile", {})
        mgr.register_inprocess_handle(
            node.agent_id,
            InProcessTeammateHandle(agent=fake_agent, task=MagicMock(), name="w1", progress=prog),
        )

        mgr.on_teammate_completed(node.agent_id)
        updated = trace.get(node.agent_id)
        assert updated is not None
        assert updated.status == "completed"
        assert updated.input_tokens == 1200
        assert updated.output_tokens == 300
        assert updated.tool_call_count == 2

    @pytest.mark.asyncio
    async def test_pane_teammate_registry_respects_definition_and_agent_id(self, tmp_path: Path, monkeypatch):
        from mewcode.__main__ import _build_teammate_registry
        from mewcode.agents.parser import AgentDef

        monkeypatch.setattr("mewcode.teams.models.teams_base_dir", lambda: tmp_path / "teams")
        mgr = TeamManager()
        mgr.create_team("pane-t", lead_agent_id="lead-1")
        defn = AgentDef(
            agent_type="Verification",
            when_to_use="verify",
            disallowed_tools=["EditFile", "WriteFile"],
        )
        reg = await _build_teammate_registry(
            work_dir=str(tmp_path),
            protocol="anthropic",
            team_manager=mgr,
            team_name="pane-t",
            agent_name="verifier",
            mcp_servers=[],
            agent_id="agent-xyz-99",
            definition=defn,
        )
        names = {t.name for t in reg.list_tools()}
        assert "EditFile" not in names
        assert "WriteFile" not in names
        assert "EnterWorktree" not in names
        send_tool = reg.get("SendMessage")
        assert send_tool is not None
        assert send_tool._from_agent_id == "agent-xyz-99"
