"""核心容错、执行一致性与运行时装配回归测试。

覆盖：
1. EditFile / WriteFile 保留原文件 LF / CRLF 换行符；
2. Bash 接通 _interpret_exit_code（grep/diff exit 1 不误判失败，exit 2 仍判失败）；
3. Agent 回传结构化 Pydantic 参数校验错误明细；
4. EvalRunner Trace 隔离（不写入被测 Worktree）与 checks 过滤 .mewcode/；
5. auto_compact 消除双重 SUMMARY_PROMPT，且 Plan / Coordinator 逐轮提醒走 ephemeral 不污染 history；
6. ResilientLLMClient 429/5xx/断流指数退避重试 + 多 Provider Failover + 防重复输出；
7. fast_model 配置校验、解析与 Agent 旁路任务路由；
8. AgentSessionRuntime 统一装配层与 EvalRunner 一致性。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from mewcode.agent import Agent, RetryEvent, ToolResultEvent
from mewcode.client import (
    AuthenticationError,
    LLMClient,
    NetworkError,
    RateLimitError,
    ResilientLLMClient,
    ServerError,
)
from mewcode.config import ProviderConfig
from mewcode.conversation import ConversationManager
from mewcode.eval.isolation import IsolatedEnvironment
from mewcode.eval.runner import EvalRunner
from mewcode.eval.schema import EvalTask
from mewcode.jobs.models import JobStatus
from mewcode.permissions import PermissionMode
from mewcode.runtime import AgentSessionRuntime, RuntimeOptions
from mewcode.tools import ToolRegistry
from mewcode.tools.base import (
    StreamEnd,
    StreamEvent,
    StreamRetry,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolErrorCode,
    ToolOutcome,
    ToolResult,
)
from mewcode.tools.bash import Bash, Params as BashParams
from mewcode.tools.edit_file import EditFile, Params as EditParams
from mewcode.tools.write_file import WriteFile, Params as WriteParams
from mewcode.validator import validate_config_structure


# ---------------------------------------------------------------------------
# 1. LF / CRLF 换行符保持
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edit_file_preserves_lf_on_all_platforms(tmp_path: Path):
    f = tmp_path / "lf.py"
    f.write_bytes(b"def foo():\n    return 1\n")

    tool = EditFile()
    res = await tool.execute(
        EditParams(file_path=str(f), old_string="return 1", new_string="return 2")
    )
    assert not res.is_error
    raw = f.read_bytes()
    assert raw == b"def foo():\n    return 2\n"
    assert b"\r\n" not in raw


@pytest.mark.asyncio
async def test_edit_file_preserves_crlf(tmp_path: Path):
    f = tmp_path / "crlf.py"
    f.write_bytes(b"def foo():\r\n    return 1\r\n")

    tool = EditFile()
    res = await tool.execute(
        EditParams(
            file_path=str(f),
            old_string="def foo():\n    return 1",
            new_string="def foo():\n    return 42",
        )
    )
    assert not res.is_error
    raw = f.read_bytes()
    assert raw == b"def foo():\r\n    return 42\r\n"


@pytest.mark.asyncio
async def test_write_file_preserves_existing_eol_and_defaults_to_lf(tmp_path: Path):
    tool = WriteFile()

    new_file = tmp_path / "new.py"
    res = await tool.execute(WriteParams(file_path=str(new_file), content="a = 1\nb = 2\n"))
    assert not res.is_error
    assert new_file.read_bytes() == b"a = 1\nb = 2\n"

    crlf_file = tmp_path / "existing_crlf.py"
    crlf_file.write_bytes(b"old = 1\r\nold = 2\r\n")
    res2 = await tool.execute(WriteParams(file_path=str(crlf_file), content="new = 1\nnew = 2\n"))
    assert not res2.is_error
    assert crlf_file.read_bytes() == b"new = 1\r\nnew = 2\r\n"


# ---------------------------------------------------------------------------
# 2. Bash 接通 _interpret_exit_code
# ---------------------------------------------------------------------------


class _FakeJobManager:
    def __init__(self, exit_code: int, output: str = "") -> None:
        self._exit_code = exit_code
        self._output = output

    async def start(self, command: str, **kwargs: Any) -> Any:
        from types import SimpleNamespace

        job = SimpleNamespace(
            job_id="j1",
            command=command,
            status=JobStatus.COMPLETED,
            log_path="",
            finish_reason="exited",
            cleanup_status="succeeded",
            output_truncated=False,
            capture_error="",
            exit_code=self._exit_code,
            tail=lambda _offset=0: [self._output] if self._output else [],
        )
        return job

    async def wait(self, job: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_bash_grep_exit_code_1_is_not_error():
    bash = Bash()
    bash.job_manager = _FakeJobManager(exit_code=1, output="")  # type: ignore[assignment]

    res = await bash.execute(BashParams(command="grep foo bar.py"))
    assert not res.is_error
    assert res.outcome is ToolOutcome.SUCCEEDED
    assert "no matches found" in res.output


@pytest.mark.asyncio
async def test_bash_grep_exit_code_2_is_error():
    bash = Bash()
    bash.job_manager = _FakeJobManager(exit_code=2, output="grep: missing file")  # type: ignore[assignment]

    res = await bash.execute(BashParams(command="grep foo missing.py"))
    assert res.is_error
    assert res.outcome is ToolOutcome.FAILED
    assert res.error_code is ToolErrorCode.EXECUTION_FAILED


@pytest.mark.asyncio
async def test_bash_regular_command_exit_code_1_is_error():
    bash = Bash()
    bash.job_manager = _FakeJobManager(exit_code=1, output="AssertionError")  # type: ignore[assignment]

    res = await bash.execute(BashParams(command="pytest tests/"))
    assert res.is_error
    assert res.error_code is ToolErrorCode.EXECUTION_FAILED


# ---------------------------------------------------------------------------
# 3. 结构化 Pydantic ValidationError 明细反馈
# ---------------------------------------------------------------------------


class _StrictParams(BaseModel):
    file_path: str = Field(description="Target file")
    count: int = Field(gt=0)


class _StrictTool(Tool):
    name = "StrictTool"
    description = "strict"
    params_model = _StrictParams
    category = "read"

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output="ok")


class _ScriptedClient(LLMClient):
    def __init__(self, turns: list[list[StreamEvent]]) -> None:
        self._turns = list(turns)
        self.recorded_messages: list[list[Any]] = []
        self.recorded_systems: list[str] = []

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.recorded_messages.append(list(conversation.get_messages()))
        self.recorded_systems.append(system)
        events = self._turns.pop(0)
        for ev in events:
            yield ev


@pytest.mark.asyncio
async def test_agent_returns_structured_pydantic_validation_error(tmp_path: Path):
    client = _ScriptedClient([
        [
            ToolCallComplete("c1", "StrictTool", {"count": -5}),
            StreamEnd("tool_use", 10, 5),
        ],
        [TextDelta("fixed"), StreamEnd("end_turn", 10, 5)],
    ])
    reg = ToolRegistry()
    reg.register(_StrictTool())
    agent = Agent(client, reg, "anthropic", work_dir=str(tmp_path))
    conv = ConversationManager()
    conv.add_user_message("run strict tool")

    tool_results: list[ToolResultEvent] = []
    async for ev in agent.run(conv):
        if isinstance(ev, ToolResultEvent):
            tool_results.append(ev)

    assert len(tool_results) == 1
    assert tool_results[0].error_code is ToolErrorCode.INVALID_ARGUMENTS
    assert "file_path" in tool_results[0].output
    assert "count" in tool_results[0].output
    assert "StrictTool" in tool_results[0].output


# ---------------------------------------------------------------------------
# 4. EvalRunner Trace 隔离（不污染被测 Worktree）
# ---------------------------------------------------------------------------


class _FakeEvalBackend:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    async def create(self, task_id: str, base_commit: str) -> IsolatedEnvironment:
        env_path = self._root / f"wt-{task_id}"
        env_path.mkdir(parents=True, exist_ok=True)
        return IsolatedEnvironment(name=f"wt-{task_id}", path=str(env_path))

    async def cleanup(self, name: str) -> None:
        pass


class _TinyAgent:
    def __init__(self) -> None:
        self.session_id = ""

    async def run_to_completion(self, task: str, event_callback=None) -> str:
        if event_callback:
            event_callback({"type": "turn_complete", "turn": 1})
            event_callback({"type": "loop_complete", "turns": 1})
        return "done"


@pytest.mark.asyncio
async def test_eval_runner_isolates_trace_outside_worktree(tmp_path: Path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    backend = _FakeEvalBackend(tmp_path / "worktrees")
    runner = EvalRunner(
        repo_root=str(repo_root),
        client=object(),
        protocol="anthropic",
        model="test-model",
        backend=backend,
        agent_factory=lambda _wd: _TinyAgent(),
    )

    result = await runner.run_single(EvalTask(id="t-iso", category="bugfix", prompt="fix"))
    assert result.success is True
    assert not (Path(result.worktree_path) / ".mewcode").exists()
    assert (Path(result.trace_dir) / "trace.jsonl").exists()
    assert Path(result.trace_dir).is_relative_to(repo_root / ".mewcode" / "eval-traces")


# ---------------------------------------------------------------------------
# 5. Ephemeral per-turn reminders（不污染 conversation.history）+ 单次 SUMMARY_PROMPT
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ephemeral_plan_reminders_do_not_pollute_history(tmp_path: Path):
    client = _ScriptedClient([
        [ToolCallComplete("c1", "StrictTool", {"file_path": "a.py", "count": 1}), StreamEnd("tool_use", 10, 5)],
        [TextDelta("plan ready"), StreamEnd("end_turn", 10, 5)],
    ])
    reg = ToolRegistry()
    reg.register(_StrictTool())
    agent = Agent(client, reg, "anthropic", work_dir=str(tmp_path))
    agent.set_permission_mode(PermissionMode.PLAN)
    conv = ConversationManager()
    conv.add_user_message("make a plan")

    async for _ in agent.run(conv):
        pass

    # 两次 LLM 请求都收到了 Plan 模式提醒
    assert len(client.recorded_messages) == 2
    assert any("Plan mode is active" in m.content for m in client.recorded_messages[0])
    assert any("Plan mode" in m.content for m in client.recorded_messages[1])
    # 但持久 history 中没有残留任何 Plan 模式 system-reminder
    assert not any("Plan mode" in m.content for m in conv.history)
    # 请求结束后临时提醒已清空
    assert not any("Plan mode" in m.content for m in conv.get_messages())


@pytest.mark.asyncio
async def test_auto_compact_does_not_duplicate_summary_prompt(tmp_path: Path):
    from mewcode.context.manager import SUMMARY_PROMPT, auto_compact

    fast_client = _ScriptedClient([
        [TextDelta("<analysis>ok</analysis><summary>clean summary</summary>"), StreamEnd("end_turn", 10, 5)]
    ])
    conv = ConversationManager()
    for i in range(10):
        conv.add_user_message(f"user message {i} " + ("x" * 1500))
        conv.add_assistant_message(f"assistant message {i} " + ("y" * 1500))

    event = await auto_compact(
        conv,
        fast_client,
        context_window=200_000,
        session_dir=tmp_path,
        manual=True,
    )
    assert not isinstance(event, str) and event is not None
    assert len(fast_client.recorded_systems) == 1
    assert fast_client.recorded_systems[0] == SUMMARY_PROMPT
    # history[0] 不再重复包含 SUMMARY_PROMPT
    assert not any(m.content == SUMMARY_PROMPT for m in fast_client.recorded_messages[0])


# ---------------------------------------------------------------------------
# 6. ResilientLLMClient 重试、Failover 与防重复吐字
# ---------------------------------------------------------------------------


class _FlakyClient(LLMClient):
    def __init__(self, behaviors: list[Any], model: str = "flaky-m") -> None:
        self.model = model
        self._behaviors = list(behaviors)
        self.calls = 0

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        action = self._behaviors.pop(0)
        if isinstance(action, Exception):
            raise action
        for item in action:
            if isinstance(item, Exception):
                raise item
            yield item


@pytest.mark.asyncio
async def test_resilient_client_retries_rate_limit_and_server_error():
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    primary = _FlakyClient([
        RateLimitError("429", retry_after=2.5),
        ServerError("503", status_code=503),
        [TextDelta("recovered"), StreamEnd("end_turn", 10, 5)],
    ])
    resilient = ResilientLLMClient(
        primary,
        max_retries=3,
        base_delay=1.0,
        jitter=0.0,
        sleep_fn=fake_sleep,
        provider_names=["primary"],
    )

    events = [ev async for ev in resilient.stream(ConversationManager())]
    retries = [ev for ev in events if isinstance(ev, StreamRetry)]
    texts = [ev.text for ev in events if isinstance(ev, TextDelta)]

    assert texts == ["recovered"]
    assert len(retries) == 2
    assert sleeps == [2.5, 2.0]  # 第一次尊重 retry_after=2.5，第二次 1.0 * 2^1 = 2.0


@pytest.mark.asyncio
async def test_resilient_client_failover_to_backup_provider():
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    primary = _FlakyClient([NetworkError("down"), NetworkError("down")], model="m-primary")
    backup = _FlakyClient([[TextDelta("from-backup"), StreamEnd("end_turn", 5, 3)]], model="m-backup")
    resilient = ResilientLLMClient(
        primary,
        fallbacks=[backup],
        max_retries=1,
        base_delay=0.1,
        jitter=0.0,
        sleep_fn=fake_sleep,
        provider_names=["primary", "backup"],
    )

    events = [ev async for ev in resilient.stream(ConversationManager())]
    assert any(isinstance(ev, StreamRetry) and "failover" in ev.reason for ev in events)
    assert [ev.text for ev in events if isinstance(ev, TextDelta)] == ["from-backup"]
    assert resilient.model == "m-backup"


@pytest.mark.asyncio
async def test_resilient_client_does_not_replay_after_partial_output():
    primary = _FlakyClient([[TextDelta("partial"), NetworkError("mid-stream drop")]])
    backup = _FlakyClient([[TextDelta("should-not-run"), StreamEnd("end_turn", 1, 1)]])
    resilient = ResilientLLMClient(
        primary,
        fallbacks=[backup],
        max_retries=2,
        base_delay=0.0,
        jitter=0.0,
    )

    collected: list[str] = []
    with pytest.raises(NetworkError):
        async for ev in resilient.stream(ConversationManager()):
            if isinstance(ev, TextDelta):
                collected.append(ev.text)

    assert collected == ["partial"]
    assert backup.calls == 0


# ---------------------------------------------------------------------------
# 7. fast_model 配置解析与 Agent 旁路路由
# ---------------------------------------------------------------------------


def test_fast_model_validation_and_resolution():
    validated = validate_config_structure({
        "fast_model": "claude-haiku-4-5",
        "providers": [
            {
                "name": "main",
                "protocol": "anthropic",
                "base_url": "https://api.anthropic.com",
                "model": "claude-sonnet-4-6",
                "thinking": True,
            }
        ],
    })
    assert validated["fast_model"] == "claude-haiku-4-5"

    p = ProviderConfig(**validated["providers"][0])
    fast_cfg = p.resolve_fast_provider(validated["fast_model"])
    assert fast_cfg is not None
    assert fast_cfg.model == "claude-haiku-4-5"
    assert fast_cfg.thinking is False


@pytest.mark.asyncio
async def test_agent_routes_manual_compact_to_fast_client(tmp_path: Path):
    main_client = _ScriptedClient([])
    fast_client = _ScriptedClient([
        [TextDelta("<analysis>ok</analysis><summary>fast summary</summary>"), StreamEnd("end_turn", 10, 5)]
    ])
    agent = Agent(
        main_client,
        ToolRegistry(),
        "anthropic",
        work_dir=str(tmp_path),
        fast_client=fast_client,
    )
    conv = ConversationManager()
    for i in range(8):
        conv.add_user_message(f"u{i} " + "a" * 1500)
        conv.add_assistant_message(f"a{i} " + "b" * 1500)

    notif = await agent.manual_compact(conv)
    assert len(main_client.recorded_messages) == 0
    assert len(fast_client.recorded_messages) == 1
    assert "fast summary" in conv.history[2].content or any("fast summary" in m.content for m in conv.history)


# ---------------------------------------------------------------------------
# 8. AgentSessionRuntime 统一装配层
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_session_runtime_unifies_tools_and_decision_log(tmp_path: Path):
    client = _ScriptedClient([])
    fast_client = _ScriptedClient([])
    runtime = AgentSessionRuntime.build(
        RuntimeOptions(
            work_dir=str(tmp_path),
            client=client,
            fast_client=fast_client,
            protocol="anthropic",
            model="claude-sonnet-4-6",
            permission_mode=PermissionMode.BYPASS,
            load_permission_rules=False,
            enable_memory=True,
            enable_decision_log=True,
            enable_skills=True,
            enable_file_history=True,
            enable_agents_and_teams=True,
        )
    )
    try:
        assert runtime.agent.fast_client is fast_client
        assert runtime.agent.decision_store is runtime.decision_store
        assert runtime.registry.get("RecordDecision") is not None
        assert runtime.registry.get("ListDecisions") is not None
        assert runtime.registry.get("BashOutput") is not None
        assert runtime.registry.get("BashKill") is not None
        assert runtime.registry.get("LoadSkill") is not None
        assert runtime.registry.get("Agent") is not None
        assert runtime.agent.file_history is runtime.file_history
    finally:
        await runtime.aclose()
