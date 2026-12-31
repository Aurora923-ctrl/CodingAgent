"""Acceptance through actual Agent, task/team managers and application entrypoints.

Only the language model/network is scripted. Commands use the real runner/OS.
"""
from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mewcode.agent import Agent
from mewcode.agents.task_manager import TaskManager
from mewcode.config import AppConfig, ExecutionAppConfig, ProviderConfig, MemoryRetrievalConfig
from mewcode.conversation import ConversationManager
from mewcode.hooks import HookEngine, Hook, Action
from mewcode.jobs import JobManager
from mewcode.jobs.context import ExecutionContext, bind_context
from mewcode.jobs.runtime import attach_runner, close_runner
from mewcode.permissions import PermissionMode
from mewcode.tools import create_default_registry
from mewcode.tools.base import StreamEnd, TextDelta, ToolCallComplete
from test_agent import MockLLMClient
from test_execution_lifecycle import py, until


def provider():
    return ProviderConfig("acceptance", "anthropic", "https://invalid.example", "test", api_key="test-only", context_window=200000)


def make_agent(directory, manager, client=None, owner="worker", parent="lead"):
    agent = Agent(client or MockLLMClient([]), create_default_registry(), "anthropic", work_dir=str(directory))
    agent.agent_id, agent.parent_id = owner, parent
    attach_runner(agent, manager)
    return agent


class BackgroundClient(MockLLMClient):
    def __init__(self, outcome="success"):
        super().__init__([[ToolCallComplete("start", "Bash", {"command": py("import time; time.sleep(120)"), "run_in_background": True}), StreamEnd("tool_use", 1, 1)]])
        self.outcome = outcome
        self.waiting = asyncio.Event()

    async def stream(self, *args, **kwargs):
        if self._call_index:
            self.waiting.set()
            if self.outcome == "failure":
                raise RuntimeError("scripted model failure")
            if self.outcome == "cancel":
                await asyncio.Event().wait()
        async for event in super().stream(*args, **kwargs):
            yield event


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,expected", [("success", "completed"), ("failure", "failed"), ("cancel", "cancelled")])
async def test_O03_one_shot_agent_closes_background_on_all_exits(tmp_path, outcome, expected):
    manager = JobManager(str(tmp_path), "one-shot")
    client = BackgroundClient(outcome)
    agent = make_agent(tmp_path, manager, client)
    tasks = TaskManager()
    task_id = tasks.launch(agent, "start service")
    try:
        await client.waiting.wait()
        if outcome == "cancel":
            tasks.cancel(task_id)
        await until(lambda: tasks.get(task_id).end_time is not None)
        assert tasks.get(task_id).status == expected
        assert manager._jobs
        assert all(j.phase == "finished" and j.cleanup_status == "succeeded" for j in manager._jobs.values())
        assert "worker" in manager._closed_owners
    finally:
        await tasks.close()
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_P3_agent_turn_cancellation_reaps_only_its_command(tmp_path):
    from pydantic import BaseModel

    from mewcode.tools.base import Tool, ToolResult

    manager = JobManager(str(tmp_path), "p3-cancel-scope")
    manager.register_owner("other", "lead")
    other_context = ExecutionContext(manager.session_id, "other", "lead", "other-turn")
    with bind_context(other_context):
        other_job = await manager.start(py("import time; time.sleep(120)"))

    command_started = asyncio.Event()

    class EmptyParams(BaseModel):
        pass

    class LongCommandTool(Tool):
        name = "LongCommand"
        description = "test command lifecycle"
        category = "read"
        can_start_during_model_stream = True
        params_model = EmptyParams

        async def execute(self, params):
            job = await manager.start(py("import time; time.sleep(120)"))
            command_started.set()
            await manager.wait(job.job_id)
            return ToolResult(output="finished")

    client = MockLLMClient([[
        ToolCallComplete("long-call", "LongCommand", {}),
        StreamEnd("tool_use", 1, 1),
    ]])
    agent = make_agent(tmp_path, manager, client, owner="agent-owner")
    agent.registry.register(LongCommandTool())
    conversation = ConversationManager()
    conversation.add_user_message("start and cancel")

    async def consume():
        async for _ in agent.run(conversation):
            pass

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(command_started.wait(), timeout=5)
        agent_job = next(
            job for job in manager._jobs.values()
            if job.context.agent_id == "agent-owner"
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert agent_job.process.returncode is not None
        assert agent_job.cleanup_status == "succeeded"
        assert other_job.process.returncode is None
        assert other_job.cleanup_status != "succeeded"
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_O04_teammate_idle_preserves_service_stop_reaps(tmp_path):
    from mewcode.teams.mailbox import Mailbox
    from mewcode.teams.spawn_inprocess import spawn_inprocess_teammate
    manager = JobManager(str(tmp_path), "teammate")
    client = BackgroundClient()
    agent = make_agent(tmp_path, manager, client)
    mailbox = Mailbox(str(tmp_path / "mailbox"))
    handle = spawn_inprocess_teammate(agent, "service", "worker", mailbox=mailbox)
    try:
        await until(lambda: handle.progress.status == "idle")
        job = next(iter(manager._jobs.values()))
        assert job.process.returncode is None and not handle.done
        handle.cancel()
        await asyncio.gather(handle.task, return_exceptions=True)
        assert job.process.returncode is not None and job.cleanup_status == "succeeded"
    finally:
        handle.cancel()
        await asyncio.gather(handle.task, return_exceptions=True)
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_A05_actual_agent_denial_does_not_enter_runner(tmp_path):
    from mewcode.permissions.checker import Decision
    manager = JobManager(str(tmp_path), "deny")
    agent = make_agent(tmp_path, manager)
    agent.permission_checker = SimpleNamespace(check=lambda *args: Decision("deny", "test policy"))
    try:
        result = await agent._execute_tool_noninteractive(ToolCallComplete("deny", "Bash", {"command": "echo forbidden"}))
        assert result.is_error and "denied" in result.output
        assert not manager._jobs
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_O08_adopt_existing_task_keeps_execution_and_identity(tmp_path):
    manager = JobManager(str(tmp_path), "adopt")
    agent = make_agent(tmp_path, manager)
    ready, finish = asyncio.Event(), asyncio.Event()
    async def original():
        with bind_context(agent._execution_context()):
            await manager.start(py("import time; time.sleep(120)"))
            ready.set()
            try:
                await finish.wait()
            finally:
                await agent.close_executions()
        return "original completed"
    original_task = asyncio.create_task(original())
    tasks = TaskManager()
    try:
        await ready.wait()
        job = next(iter(manager._jobs.values()))
        identity = job.context
        task_id = tasks.adopt_running(original_task, "background")
        await asyncio.sleep(0)
        assert not original_task.done() and job.process.returncode is None
        assert job.context is identity and len(manager._jobs) == 1
        finish.set()
        await until(lambda: tasks.get(task_id).end_time is not None)
        assert tasks.get(task_id).status == "completed"
        assert job.cleanup_status == "succeeded"
    finally:
        finish.set()
        await tasks.close()
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_O07_CLI_runs_real_bash_and_closes_session(tmp_path, monkeypatch):
    import mewcode.client as clients
    import mewcode.__main__ as entry
    from mewcode.jobs import runtime
    monkeypatch.chdir(tmp_path)
    client = BackgroundClient()
    monkeypatch.setattr(clients, "create_client", lambda *args: client)
    async def resolved(*args):
        return 200000
    monkeypatch.setattr(clients, "resolve_context_window", resolved)
    attached = []
    original = runtime.attach_runner
    def attach(agent, manager=None):
        result = original(agent, manager)
        attached.append(result)
        return result
    monkeypatch.setattr(runtime, "attach_runner", attach)
    await entry._run_prompt(
        AppConfig([provider()], execution=ExecutionAppConfig(max_active=7, max_background=3)),
        PermissionMode.BYPASS, None, "service",
    )
    assert attached and attached[0]._closing
    assert attached[0].resource_policy.max_active == 7
    assert attached[0].resource_policy.max_background == 3
    assert all(j.cleanup_status == "succeeded" for j in attached[0]._jobs.values())


@pytest.mark.asyncio
async def test_O07_worker_entry_injects_own_runner_and_closes(tmp_path, monkeypatch):
    import mewcode.client as clients
    import mewcode.__main__ as entry
    from mewcode.teams.manager import TeamManager
    import mewcode.teams.spawn_inprocess as spawn
    from mewcode.teams.models import BackendType
    monkeypatch.chdir(tmp_path)
    config = AppConfig([provider()], execution=ExecutionAppConfig(max_active=6, max_background=2))
    monkeypatch.setattr(entry, "load_config", lambda: config)
    monkeypatch.setattr(clients, "create_client", lambda *args: BackgroundClient())
    async def resolved(*args):
        return 200000
    monkeypatch.setattr(clients, "resolve_context_window", resolved)
    teams = TeamManager()
    teams._detected_backend = BackendType.IN_PROCESS
    team = teams.create_team("worker-acceptance", "lead", lead_work_dir=str(tmp_path))
    # Substitute mailbox polling with one real worker Agent turn; construction,
    # registry filtering, runner injection and finally teardown remain production.
    captured = []
    def once(agent, **kwargs):
        captured.append(agent.execution_manager)
        return spawn.InProcessTeammateHandle(agent, asyncio.create_task(agent.run_to_completion("hello")), "worker")
    monkeypatch.setattr(spawn, "spawn_inprocess_teammate", once)
    await entry._run_teammate(team.name, "worker", "worker-id")
    assert captured and captured[0]._closing
    assert captured[0].resource_policy.max_active == 6
    assert captured[0]._jobs
    assert all(job.cleanup_status == "succeeded" for job in captured[0]._jobs.values())


@pytest.mark.asyncio
async def test_O07_remote_initialization_cancel_and_exit(tmp_path, monkeypatch):
    import mewcode.remote as remote
    monkeypatch.chdir(tmp_path)
    client = MockLLMClient([[ToolCallComplete("long", "Bash", {"command": py("import time; time.sleep(120)")}), StreamEnd("tool_use", 1, 1)]])
    monkeypatch.setattr(remote, "create_client", lambda *args: client)
    server = remote.RemoteServer(
        [provider()], config=AppConfig([provider()], execution=ExecutionAppConfig(max_active=5, max_background=2))
    )
    server._init_agent()
    assert server.job_manager.resource_policy.max_active == 5
    server.agent.set_permission_mode(PermissionMode.BYPASS)
    request = asyncio.create_task(server._handle_user_message("run"))
    try:
        await until(lambda: bool(server.job_manager._jobs))
        assert server._active_request_task is request
        class CancelSocket:
            async def send(self, payload):
                pass
            async def __aiter__(self):
                yield json.dumps({"type": "cancel"})
        await server._ws_handler(CancelSocket())
        await request
        assert all(j.cleanup_status == "succeeded" for j in server.job_manager._jobs.values())
        assert not server._streaming
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await close_runner(server.job_manager, server.hook_engine)


@pytest.mark.asyncio
async def test_O07_TUI_headless_real_command_and_ctrl_c(tmp_path, monkeypatch):
    import mewcode.app as app_module
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_module, "create_client", lambda *args: MockLLMClient([]))
    monkeypatch.setattr(app_module.MewCodeApp, "_init_memory_retriever", lambda *args: None)
    app = app_module.MewCodeApp([provider()], permission_mode=PermissionMode.BYPASS,
                               memory_retrieval_config=MemoryRetrievalConfig(enabled=False),
                               execution_config=ExecutionAppConfig(max_active=5, max_background=2))
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.agent.execution_manager is app.job_manager
        assert app.job_manager.resource_policy.max_active == 5
        with bind_context(app.agent._execution_context()):
            job = await app.job_manager.start(py("import time; time.sleep(120)"))
        old_manager = app.job_manager
        old_session = app.session
        app._set_session(app.session_manager.create())
        await until(lambda: job.cleanup_status == "succeeded")
        assert app.job_manager is not old_manager
        assert app.job_manager.session_id == app.agent.session_id == app.session.session_id
        assert app.job_manager.resource_policy.max_active == 5
        old_session.close()
        with bind_context(app.agent._execution_context()):
            new_job = await app.job_manager.start(py("import time; time.sleep(120)"))
        await app.action_handle_ctrl_c()
        assert app.job_manager._closing
        assert job.cleanup_status == "succeeded" and job.process.returncode is not None
        assert new_job.cleanup_status == "succeeded" and new_job.process.returncode is not None
    if app.recorder:
        await app.recorder.aclose()


@pytest.mark.asyncio
async def test_V01_observability_terminal_facts_and_no_command_secrets(tmp_path, monkeypatch):
    from mewcode.observability import ObservationRecorder, JsonlExporter
    from test_observability import _resource
    manager = JobManager(str(tmp_path), "trace-test")
    resource = _resource(str(tmp_path))
    exporter = JsonlExporter("trace-test", str(tmp_path), resource)
    recorder = ObservationRecorder(exporter)
    recorder.start("trace-test", resource)
    manager.on_execution = recorder.on_execution
    try:
        job = await manager.start(py("print('secret-must-not-be-exported')"))
        await manager.wait(job.job_id)
        timeout = await manager.start(py("import time; time.sleep(120)"), timeout=.1)
        await manager.wait(timeout.job_id)
        cancelled = await manager.start(py("import time; time.sleep(120)"))
        waiter = asyncio.create_task(manager.wait(cancelled.job_id))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        with monkeypatch.context() as patch:
            async def fail_start(*args):
                raise OSError("injected start fault")
            patch.setattr(manager, "_spawn", fail_start)
            with pytest.raises(OSError):
                await manager.start("echo forbidden")
        failed_cleanup = await manager.start(py("import time; time.sleep(.05); raise SystemExit(7)"))
        with monkeypatch.context() as patch:
            async def fail_cleanup(*args, **kwargs):
                raise OSError("injected cleanup fault")
            if sys.platform == "win32":
                patch.setattr(failed_cleanup.process, "terminate_tree", fail_cleanup)
            else:
                from mewcode.jobs import process_group
                patch.setattr(process_group, "terminate_tree", fail_cleanup)
            await manager.wait(failed_cleanup.job_id)
        await recorder.flush()
        text = exporter._trace_path.read_text(encoding="utf-8")
        assert "secret-must-not-be-exported" not in text
        spans = [json.loads(line) for line in text.splitlines() if 'command.execution' in line]
        assert len(spans) == 5
        assert {span["attributes"]["execution.finish_reason"] for span in spans} == {"exited", "timed_out", "cancelled", "start_failed"}
        assert sum(span["attributes"]["execution.cleanup_status"] == "failed" for span in spans) == 1
        for span in spans:
            attrs = span["attributes"]
            assert attrs["execution.id"] in manager._jobs
            assert attrs["execution.cleanup_status"] in ("succeeded", "failed")
            assert attrs["execution.origin"] == "bash"
            assert span["duration_ms"] >= 0
    finally:
        await manager.cleanup_all()
        await recorder.aclose()


@pytest.mark.asyncio
async def test_O03_worktree_removed_only_after_process_cleanup(tmp_path, monkeypatch):
    from test_team_integration import _make_lead
    from mewcode.tools.agent_tool import AgentToolParams
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "test@test.local"],
                 ["config", "user.name", "test"], ["commit", "--allow-empty", "-qm", "init"]):
        subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    client = BackgroundClient()
    definitions = repo / ".mewcode" / "agents"
    definitions.mkdir(parents=True)
    (definitions / "shell-worker.md").write_text("---\nname: shell-worker\ndescription: worktree runner test\nisolation: worktree\n---\nRun a test service.\n", encoding="utf-8")
    lead, teams, tool = _make_lead(repo, client)
    manager = attach_runner(lead)
    original = tool._worktree_manager.auto_cleanup
    checked = []
    async def cleanup(*args):
        assert manager._jobs
        assert all(j.phase == "finished" and j.cleanup_status == "succeeded" for j in manager._jobs.values())
        checked.append(True)
        return await original(*args)
    monkeypatch.setattr(tool._worktree_manager, "auto_cleanup", cleanup)
    try:
        result = await tool.execute(AgentToolParams(prompt="service", description="worktree lifecycle", subagent_type="shell-worker"))
        assert not result.is_error, result.output
        assert checked
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_developer_workflow_edit_test_serve_query_stop(tmp_path, record_property):
    """Scripted model decisions; real file tools, tests, service and cleanup."""
    from mewcode.tools.bash_output import BashOutputParams
    from mewcode.tools.bash_kill import BashKillParams
    source = tmp_path / "calculator.py"
    source.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "test_calculator.py").write_text(
        "import unittest\nfrom calculator import add\nclass TestAdd(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n", encoding="utf-8")
    marker = tmp_path / "service.json"
    fixture = Path(__file__).parent / "fixtures" / "execution_workload.py"
    commands = [
        ToolCallComplete("read", "ReadFile", {"file_path": str(source)}),
        ToolCallComplete("edit", "EditFile", {"file_path": str(source), "old_string": "return a - b", "new_string": "return a + b"}),
        ToolCallComplete("test", "Bash", {"command": f'"{sys.executable}" -m unittest -v'}),
        ToolCallComplete("serve", "Bash", {"command": subprocess.list2cmdline([sys.executable, str(fixture), "tree", str(marker)]), "run_in_background": True}),
    ]
    client = MockLLMClient([[command, StreamEnd("tool_use", 1, 1)] for command in commands] + [[TextDelta("ready"), StreamEnd("end_turn", 1, 1)]])
    manager = JobManager(str(tmp_path), "developer-workflow")
    agent = make_agent(tmp_path, manager, client, owner="lead", parent=None)
    try:
        assert await agent.run_to_completion("fix, test and serve") == "ready"
        assert "return a + b" in source.read_text()
        foreground = [j for j in manager._jobs.values() if j.mode == "foreground"]
        assert len(foreground) == 1 and foreground[0].exit_code == 0
        assert "OK" in ''.join(foreground[0].tail(0))
        await until(lambda: marker.exists())
        data = json.loads(marker.read_text())
        service = manager.list_jobs()[0]
        assert service.process.returncode is None  # survived Agent turn end
        output = await agent.registry.get("BashOutput").execute(BashOutputParams(job_id=service.job_id))
        assert not output.is_error and "running" in output.output
        with socket.create_connection(("127.0.0.1", data["port"]), timeout=1) as client_socket:
            assert client_socket.recv(10) == b"ready"
        result = await agent.registry.get("BashKill").execute(BashKillParams(job_id=service.job_id))
        assert not result.is_error
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", data["port"]))
        assert all(j.cleanup_status == "succeeded" for j in manager._jobs.values())
        record_property("workflow", json.dumps({"real_file_edit": True, "unittest_exit": 0,
            "background_survived_turn": True, "port_reusable": True,
            "executions": [j.to_status_dict() for j in manager._jobs.values()]}))
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_node_developer_service_uses_same_lifecycle(tmp_path, record_property):
    import shutil
    node = shutil.which("node")
    if not node:
        pytest.skip("Optional Node toolchain is not installed")
    server = tmp_path / "server.js"
    marker = tmp_path / "node.json"
    server.write_text("const net=require('net'),fs=require('fs'); const s=net.createServer(c=>c.end('node-ready')); s.listen(0,'127.0.0.1',()=>fs.writeFileSync(process.argv[2],JSON.stringify({port:s.address().port,pid:process.pid})));", encoding="utf-8")
    manager = JobManager(str(tmp_path), "node-workflow")
    try:
        job = await manager.start(subprocess.list2cmdline([node, str(server), str(marker)]))
        await until(lambda: marker.exists())
        data = json.loads(marker.read_text())
        with socket.create_connection(("127.0.0.1", data["port"]), timeout=1) as client:
            assert client.recv(30) == b"node-ready"
        await manager.kill(job.job_id)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", data["port"]))
        assert job.cleanup_status == "succeeded"
        record_property("node_service", json.dumps({"pid": data["pid"], "port": data["port"], "cleanup_seconds": job.cleanup_elapsed, "port_reusable": True}))
    finally:
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_O05_fork_uses_child_owner_in_shared_runner(tmp_path):
    from test_team_integration import _make_lead
    from mewcode.tools.agent_tool import AgentToolParams
    client = BackgroundClient()
    parent, teams, tool = _make_lead(tmp_path, client)
    manager = attach_runner(parent)
    parent._current_conversation = ConversationManager()
    parent._current_conversation.add_user_message("fork a service test")
    tool._enable_fork = True
    try:
        result = await tool.execute(AgentToolParams(prompt="service", description="fork lifecycle"))
        assert not result.is_error, result.output
        await until(lambda: bool(tool._task_manager._tasks))
        task = next(iter(tool._task_manager._tasks.values()))
        await until(lambda: task.end_time is not None)
        assert task.status == "completed", task.result
        job = next(iter(manager._jobs.values()))
        assert job.context.agent_id == task.agent.agent_id != parent.agent_id
        assert job.context.parent_id == parent.agent_id
        assert job.cleanup_status == "succeeded"
        assert task.agent.execution_manager is manager
    finally:
        await tool._task_manager.close()
        await manager.cleanup_all()


@pytest.mark.asyncio
async def test_H02_normal_turn_does_not_cancel_async_hook(tmp_path):
    manager = JobManager(str(tmp_path), "async-hook-turn")
    marker = tmp_path / "hook-done"
    command = py(f"import time; from pathlib import Path; time.sleep(.1); Path(r'{marker}').write_text('done')")
    engine = HookEngine([Hook("async", "turn_end", Action(type="command", command=command), async_exec=True)], manager)
    client = MockLLMClient([
        [ToolCallComplete("short", "Bash", {"command": "echo trigger-existing-turn-end"}), StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    agent = make_agent(tmp_path, manager, client)
    agent.hook_engine = engine
    try:
        await agent.run_to_completion("hello")
        await until(marker.exists)
        await until(lambda: all(job.phase == "finished" for job in manager._jobs.values()))
        assert all(job.finish_reason == "exited" for job in manager._jobs.values())
    finally:
        await close_runner(manager, engine)
