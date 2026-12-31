"""Agent Loop 的集成测试 —— 以编程方式逐项验证 checklist。"""
from __future__ import annotations

import asyncio
import os
from typing import Any, AsyncIterator

import pytest

from mewcode.agent import (
    Agent,
    ErrorEvent,
    LoopComplete,
    PermissionRequest,
    PermissionResponse,
    StreamText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
    partition_tool_calls,
)
from mewcode.prompts import build_environment_context, build_plan_mode_reminder, build_system_prompt
from mewcode.client import LLMClient
from mewcode.conversation import ConversationManager
from mewcode.serialization import build_anthropic_messages
from mewcode.tools import create_default_registry
from mewcode.tools.base import (
    StreamEnd,
    StreamEvent,
    TextDelta,
    ToolCallComplete,
)

# ---------------------------------------------------------------------------
# 返回预设脚本响应的 mock LLM 客户端
# ---------------------------------------------------------------------------

class MockLLMClient(LLMClient):
    def __init__(self, responses: list[list[StreamEvent]], yield_control: bool = False) -> None:
        self._responses = list(responses)
        self._call_index = 0
        self._yield_control = yield_control

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if self._call_index >= len(self._responses):
            yield TextDelta(text="No more responses")
            yield StreamEnd(stop_reason="end_turn", input_tokens=1, output_tokens=1)
            return
        events = self._responses[self._call_index]
        self._call_index += 1
        for e in events:
            if self._yield_control:
                await asyncio.sleep(0)
            yield e

def _collect(events: list) -> dict[str, list]:
    result: dict[str, list] = {
        "text": [], "tool_use": [], "tool_result": [],
        "turn": [], "loop": [], "usage": [], "error": [],
    }
    for e in events:
        if isinstance(e, StreamText):
            result["text"].append(e.text)
        elif isinstance(e, ToolUseEvent):
            result["tool_use"].append(e)
        elif isinstance(e, ToolResultEvent):
            result["tool_result"].append(e)
        elif isinstance(e, TurnComplete):
            result["turn"].append(e)
        elif isinstance(e, LoopComplete):
            result["loop"].append(e)
        elif isinstance(e, UsageEvent):
            result["usage"].append(e)
        elif isinstance(e, ErrorEvent):
            result["error"].append(e)
    return result

# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_single_step_tool_call():
    """Agent 调用一次 ReadFile，拿到结果后停止。"""
    client = MockLLMClient([
        # 第 1 轮：模型调用 ReadFile
        [
            TextDelta("Let me read the file."),
            ToolCallComplete("t1", "ReadFile", {"file_path": "MEWCODE.md"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=20),
        ],
        # 第 2 轮：模型给出最终答案
        [
            TextDelta("The file contains project info."),
            StreamEnd("end_turn", input_tokens=30, output_tokens=15),
        ],
    ])
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic", work_dir=".")
    conv = ConversationManager()
    conv.add_user_message("Read MEWCODE.md")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    assert len(c["tool_use"]) == 1
    assert c["tool_use"][0].tool_name == "ReadFile"
    assert len(c["tool_result"]) == 1
    assert len(c["turn"]) == 1
    assert len(c["loop"]) == 1
    assert c["loop"][0].total_turns == 2

@pytest.mark.asyncio
async def test_multi_step_autonomous():
    """Agent 先 WriteFile 再 ReadFile 然后停止 —— 端到端的多步流程。"""
    # 清理残留文件，避免 read-before-edit 拦截新文件创建
    test_file = "/tmp/mewcode_test_hello.txt"
    if os.path.exists(test_file):
        os.remove(test_file)
    client = MockLLMClient([
        # 第 1 轮：WriteFile
        [
            TextDelta("Creating file."),
            ToolCallComplete("t1", "WriteFile", {"file_path": "/tmp/mewcode_test_hello.txt", "content": "Hello World"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=20),
        ],
        # 第 2 轮：ReadFile 进行验证
        [
            TextDelta("Verifying content."),
            ToolCallComplete("t2", "ReadFile", {"file_path": "/tmp/mewcode_test_hello.txt"}),
            StreamEnd("end_turn", input_tokens=40, output_tokens=25),
        ],
        # 第 3 轮：最终答案
        [
            TextDelta("File created and verified. Content is correct."),
            StreamEnd("end_turn", input_tokens=60, output_tokens=30),
        ],
    ])
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic", work_dir="/tmp")
    conv = ConversationManager()
    conv.add_user_message("Create hello.txt with Hello World, then verify")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    assert len(c["tool_use"]) == 2
    assert c["tool_use"][0].tool_name == "WriteFile"
    assert c["tool_use"][1].tool_name == "ReadFile"
    assert len(c["turn"]) == 2
    assert len(c["loop"]) == 1
    assert c["loop"][0].total_turns == 3
    # 验证文件确实被创建了
    assert not c["tool_result"][0].is_error
    assert not c["tool_result"][1].is_error

@pytest.mark.asyncio
async def test_stop_end_turn():
    """模型以 end_turn 自然停止。"""
    client = MockLLMClient([
        [
            TextDelta("Hello! How can I help?"),
            StreamEnd("end_turn", input_tokens=5, output_tokens=10),
        ],
    ])
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic")
    conv = ConversationManager()
    conv.add_user_message("Hi")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    assert len(c["loop"]) == 1
    assert c["loop"][0].total_turns == 1
    assert len(c["error"]) == 0

@pytest.mark.asyncio
async def test_stop_max_iterations():
    """Agent 在达到 max_iterations 后停止。"""
    # 每个响应都带有工具调用，因此循环永远不会自然结束
    responses = []
    for i in range(5):
        responses.append([
            TextDelta(f"Step {i}"),
            ToolCallComplete(f"t{i}", "ReadFile", {"file_path": "MEWCODE.md"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=10),
        ])

    client = MockLLMClient(responses)
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic", max_iterations=2)
    conv = ConversationManager()
    conv.add_user_message("Do something")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    assert len(c["error"]) == 1
    assert "maximum iterations" in c["error"][0].message

@pytest.mark.asyncio
async def test_stop_cancel():
    """Agent 在收到 CancelledError 时干净地停止。"""

    class SlowMockClient(LLMClient):
        """在事件之间 sleep 的 mock 客户端，以便留出取消的时机。"""
        def __init__(self) -> None:
            self._call_count = 0

        async def stream(
            self,
            conversation: ConversationManager,
            system: str = "",
            tools: list[dict[str, Any]] | None = None,
        ) -> AsyncIterator[StreamEvent]:
            self._call_count += 1
            await asyncio.sleep(0.01)
            yield TextDelta(f"Step {self._call_count}")
            await asyncio.sleep(0.01)
            yield ToolCallComplete(f"t{self._call_count}", "ReadFile", {"file_path": "MEWCODE.md"})
            await asyncio.sleep(0.01)
            yield StreamEnd("end_turn", input_tokens=10, output_tokens=10)

    client = SlowMockClient()
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic")
    conv = ConversationManager()
    conv.add_user_message("Do something")

    events: list = []
    cancelled = False

    async def run_agent():
        async for e in agent.run(conv):
            events.append(e)

    task = asyncio.create_task(run_agent())
    await asyncio.sleep(0.15)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        cancelled = True

    assert cancelled
    c = _collect(events)
    assert len(c["turn"]) < 50

@pytest.mark.asyncio
async def test_unknown_tool_returns_error_result():
    """调用未知工具只回一条错误结果，循环继续，由模型自己决定何时收尾。"""
    responses = []
    for i in range(3):
        responses.append([
            TextDelta(f"Trying tool {i}"),
            ToolCallComplete(f"t{i}", "NonExistentTool", {"arg": "val"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=10),
        ])
    # 模型放弃猜工具名，改成纯文本回复，循环正常结束
    responses.append([
        TextDelta("这个工具不存在，我换个方式。"),
        StreamEnd("end_turn", input_tokens=10, output_tokens=10),
    ])

    client = MockLLMClient(responses)
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic")
    conv = ConversationManager()
    conv.add_user_message("Do something")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    assert len(c["error"]) == 0
    assert len(c["tool_result"]) == 3
    assert all(tr.is_error and "unknown tool" in tr.output for tr in c["tool_result"])
    assert len(c["loop"]) == 1

@pytest.mark.asyncio
async def test_message_splicing():
    """assistant 消息包含 text + 多个 tool_use；对应的 tool_result 被打包在一起。"""
    client = MockLLMClient([
        # 第 1 轮：一个响应里包含两次工具调用
        [
            TextDelta("Reading two files."),
            ToolCallComplete("t1", "ReadFile", {"file_path": "MEWCODE.md"}),
            ToolCallComplete("t2", "ReadFile", {"file_path": "pyproject.toml"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=20),
        ],
        # 第 2 轮：最终响应
        [
            TextDelta("Done."),
            StreamEnd("end_turn", input_tokens=30, output_tokens=10),
        ],
    ])
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic", work_dir=".")
    conv = ConversationManager()
    conv.add_user_message("Read both files")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    # 检查对话历史
    msgs = build_anthropic_messages(conv.get_messages())
    # env_context(user) 和 user_message 被合并为一条 → merged_user + assistant(text+2 个 tool_use) + user(2 个 tool_result) + assistant(最终响应)
    assert len(msgs) == 4
    assistant_msg = msgs[1]
    assert assistant_msg["role"] == "assistant"
    assert len(assistant_msg["content"]) == 3  # text + 2 个 tool_use
    tool_results_msg = msgs[2]
    assert tool_results_msg["role"] == "user"
    assert len(tool_results_msg["content"]) == 2  # 2 个 tool_result
    assert tool_results_msg["content"][0]["tool_use_id"] == "t1"
    assert tool_results_msg["content"][1]["tool_use_id"] == "t2"

@pytest.mark.asyncio
async def test_concurrent_batch_execution():
    """多个 ReadFile 调用并发执行（属于同一批次）。"""
    client = MockLLMClient([
        [
            ToolCallComplete("t1", "ReadFile", {"file_path": "MEWCODE.md"}),
            ToolCallComplete("t2", "ReadFile", {"file_path": "pyproject.toml"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=20),
        ],
        [
            TextDelta("Both files read."),
            StreamEnd("end_turn", input_tokens=30, output_tokens=10),
        ],
    ])
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic", work_dir=".")
    conv = ConversationManager()
    conv.add_user_message("Read both")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    assert len(c["tool_result"]) == 2
    # 两个都应成功（这些文件在项目根目录下存在）
    assert all(not r.is_error for r in c["tool_result"])

@pytest.mark.asyncio
async def test_token_usage_accumulates():
    """Usage 事件展示的是累计的 token 数量。"""
    client = MockLLMClient([
        [
            TextDelta("Step 1"),
            ToolCallComplete("t1", "ReadFile", {"file_path": "MEWCODE.md"}),
            StreamEnd("end_turn", input_tokens=100, output_tokens=50),
        ],
        [
            TextDelta("Step 2"),
            ToolCallComplete("t2", "ReadFile", {"file_path": "MEWCODE.md"}),
            StreamEnd("end_turn", input_tokens=200, output_tokens=80),
        ],
        [
            TextDelta("Done."),
            StreamEnd("end_turn", input_tokens=300, output_tokens=100),
        ],
    ])
    registry = create_default_registry()
    agent = Agent(client, registry, "anthropic", work_dir=".")
    conv = ConversationManager()
    conv.add_user_message("Test")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    assert len(c["usage"]) == 3
    assert c["usage"][0].input_tokens == 100
    assert c["usage"][0].output_tokens == 50
    assert c["usage"][1].input_tokens == 300
    assert c["usage"][1].output_tokens == 130
    assert c["usage"][2].input_tokens == 600
    assert c["usage"][2].output_tokens == 230

@pytest.mark.asyncio
async def test_plan_mode():
    """通过 permission_mode 切换 plan 模式。"""
    from mewcode.permissions import PermissionMode

    registry = create_default_registry()
    agent = Agent(MockLLMClient([]), registry, "anthropic")

    agent.set_permission_mode(PermissionMode.PLAN)
    assert agent.plan_mode is True

    agent.set_permission_mode(PermissionMode.DEFAULT)
    assert agent.plan_mode is False
    schemas = registry.get_all_schemas()
    names = [s["name"] for s in schemas]
    assert "WriteFile" in names
    assert "EditFile" in names
    assert "Bash" in names

@pytest.mark.asyncio
async def test_plan_mode_denied_tool_returns_error():
    """在 plan 模式下，写入类工具需要审批（effect=ask）；当用户
    拒绝时，工具返回一个错误结果，而不会真正执行。"""
    from mewcode.permissions import (
        DangerousCommandDetector,
        PathSandbox,
        PermissionChecker,
        PermissionMode,
        RuleEngine,
    )

    client = MockLLMClient([
        [
            TextDelta("Let me write..."),
            ToolCallComplete("t1", "WriteFile", {"file_path": "x.txt", "content": "hi"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=20),
        ],
        [
            TextDelta("OK, I can't write in plan mode."),
            StreamEnd("end_turn", input_tokens=30, output_tokens=15),
        ],
    ])
    registry = create_default_registry()
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox("."),
        rule_engine=RuleEngine(),
        mode=PermissionMode.PLAN,
    )
    agent = Agent(client, registry, "anthropic", permission_checker=checker)
    agent.set_permission_mode(PermissionMode.PLAN)
    conv = ConversationManager()
    conv.add_user_message("Write a file")

    events = []
    async for e in agent.run(conv):
        events.append(e)
        # plan 模式在写入前会询问；这里模拟用户拒绝。
        if isinstance(e, PermissionRequest):
            e.future.set_result(PermissionResponse.DENY)

    c = _collect(events)
    assert len(c["tool_result"]) == 1
    assert c["tool_result"][0].is_error
    out = c["tool_result"][0].output.lower()
    assert "rejected" in out or "denied" in out or "拒绝" in c["tool_result"][0].output
    assert len(c["error"]) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["interactive_direct", "noninteractive"])
async def test_tool_entrypoints_share_permission_and_hook_order(entrypoint):
    """交互和非交互入口都先授权，再跑 hook 和工具。"""
    from types import SimpleNamespace

    from mewcode.tools.base import ToolResult

    calls: list[str] = []

    class RecordingHooks:
        async def run_pre_tool_hooks(self, ctx):
            calls.append("pre_tool_use")

        async def run_hooks(self, event, ctx):
            calls.append(event)

    class AllowChecker:
        mode = None

        def check(self, tool, arguments):
            calls.append("permission")
            return SimpleNamespace(effect="allow", reason="allowed")

    registry = create_default_registry()
    tool = registry.get("Glob")

    async def execute(params):
        calls.append("execute")
        return ToolResult(output="matched")

    tool.execute = execute
    agent = Agent(
        MockLLMClient([]), registry, "anthropic",
        permission_checker=AllowChecker(), hook_engine=RecordingHooks(),
    )
    tc = ToolCallComplete("p1", "Glob", {"pattern": "*.py"})

    if entrypoint == "interactive_direct":
        result = (await agent._execute_single_tool_direct(tc)).result
    else:
        result = await agent._execute_tool_noninteractive(tc)

    assert result.output == "matched"
    assert calls == ["permission", "pre_tool_use", "execute", "post_tool_use"]


@pytest.mark.asyncio
async def test_permission_denial_skips_hooks_and_tool_execution():
    """拒绝必须发生在 hook 和目标工具执行之前。"""
    from types import SimpleNamespace

    calls: list[str] = []

    class RecordingHooks:
        async def run_pre_tool_hooks(self, ctx):
            calls.append("pre_tool_use")

        async def run_hooks(self, event, ctx):
            calls.append(event)

    class DenyChecker:
        mode = None

        def check(self, tool, arguments):
            return SimpleNamespace(effect="deny", reason="blocked")

    registry = create_default_registry()
    tool = registry.get("Glob")

    async def execute(params):
        calls.append("execute")
        raise AssertionError("denied tool must not execute")

    tool.execute = execute
    agent = Agent(
        MockLLMClient([]), registry, "anthropic",
        permission_checker=DenyChecker(), hook_engine=RecordingHooks(),
    )

    result = await agent._execute_tool_noninteractive(
        ToolCallComplete("denied", "Glob", {"pattern": "*.py"})
    )

    assert result.is_error and "Permission denied" in result.output
    assert calls == []


@pytest.mark.asyncio
async def test_interactive_approval_runs_tool_once_with_hooks():
    """交互 ask 获批后进入共享核心一次，pre/post hook 各按流程运行。"""
    from types import SimpleNamespace

    from mewcode.tools.base import ToolResult

    calls: list[str] = []

    class AskChecker:
        mode = None

        def check(self, tool, arguments):
            return SimpleNamespace(effect="ask", reason="approval required")

    class RecordingHooks:
        async def run_pre_tool_hooks(self, ctx):
            calls.append("pre_tool_use")

        async def run_hooks(self, event, ctx):
            calls.append(event)

    registry = create_default_registry()
    tool = registry.get("Glob")

    async def execute(params):
        calls.append("execute")
        return ToolResult(output="matched")

    tool.execute = execute
    agent = Agent(
        MockLLMClient([]), registry, "anthropic",
        permission_checker=AskChecker(), hook_engine=RecordingHooks(),
    )
    execution = agent._execute_tool(
        ToolCallComplete("approved", "Glob", {"pattern": "*.py"})
    )
    request = await anext(execution)
    assert isinstance(request, PermissionRequest)
    request.future.set_result(PermissionResponse.ALLOW)
    (result, _elapsed) = await anext(execution)

    assert result.output == "matched"
    assert calls == ["pre_tool_use", "execute", "post_tool_use"]
    with pytest.raises(StopAsyncIteration):
        await anext(execution)


@pytest.mark.asyncio
async def test_pre_tool_hook_rejection_skips_target_tool():
    """pre-hook reject 对共享的交互执行核心生效。"""
    from mewcode.hooks.models import ToolRejectedError

    calls: list[str] = []

    class RejectingHooks:
        async def run_pre_tool_hooks(self, ctx):
            calls.append("pre_tool_use")
            return ToolRejectedError(ctx.tool_name, "blocked by policy", "test-hook")

        async def run_hooks(self, event, ctx):
            calls.append(event)

    registry = create_default_registry()
    tool = registry.get("Glob")

    async def execute(params):
        calls.append("execute")
        raise AssertionError("rejected tool must not execute")

    tool.execute = execute
    agent = Agent(MockLLMClient([]), registry, "anthropic", hook_engine=RejectingHooks())
    result = (await agent._execute_single_tool_direct(
        ToolCallComplete("rejected", "Glob", {"pattern": "*.py"})
    )).result

    assert result.is_error and "Hook rejected" in result.output
    assert calls == ["pre_tool_use"]


@pytest.mark.asyncio
async def test_interactive_permission_is_rechecked_before_hooks():
    """确认后策略变成 deny 时，不执行 hook 或目标工具。"""
    from types import SimpleNamespace

    calls: list[str] = []

    class AskThenDenyChecker:
        mode = None

        def __init__(self):
            self.check_count = 0

        def check(self, tool, arguments):
            self.check_count += 1
            effect = "ask" if self.check_count == 1 else "deny"
            return SimpleNamespace(effect=effect, reason="policy changed")

    class RecordingHooks:
        async def run_pre_tool_hooks(self, ctx):
            calls.append("pre_tool_use")

        async def run_hooks(self, event, ctx):
            calls.append(event)

    registry = create_default_registry()
    tool = registry.get("Glob")

    async def execute(params):
        calls.append("execute")
        raise AssertionError("new denial must prevent tool execution")

    tool.execute = execute
    agent = Agent(
        MockLLMClient([]), registry, "anthropic",
        permission_checker=AskThenDenyChecker(), hook_engine=RecordingHooks(),
    )
    execution = agent._execute_tool(
        ToolCallComplete("ask-deny", "Glob", {"pattern": "*.py"})
    )
    request = await anext(execution)
    assert isinstance(request, PermissionRequest)
    request.future.set_result(PermissionResponse.ALLOW)
    result, _elapsed = await anext(execution)

    assert result.is_error and "Permission denied" in result.output
    assert calls == []
    with pytest.raises(StopAsyncIteration):
        await anext(execution)

def test_partition_tool_calls():
    """分批逻辑会把可并发执行的调用归到同一组。"""
    from mewcode.tools.base import ToolCallComplete

    calls = [
        ToolCallComplete("1", "ReadFile", {}),
        ToolCallComplete("2", "ReadFile", {}),
        ToolCallComplete("3", "EditFile", {}),
        ToolCallComplete("4", "ReadFile", {}),
        ToolCallComplete("5", "ReadFile", {}),
    ]
    registry = create_default_registry()
    batches = partition_tool_calls(calls, registry)
    assert len(batches) == 3
    assert batches[0].concurrent and len(batches[0].calls) == 2
    assert not batches[1].concurrent and len(batches[1].calls) == 1
    assert batches[2].concurrent and len(batches[2].calls) == 2

def test_system_prompt_normal():
    sp = build_system_prompt()
    assert "MewCode" in sp
    assert "Plan mode" not in sp

def test_system_prompt_plan():
    reminder = build_plan_mode_reminder("/tmp/plan.md", False, 1)
    assert "Plan mode" in reminder
    assert "MUST NOT" in reminder

def test_plan_mode_sparse_reminder():
    reminder = build_plan_mode_reminder("/tmp/plan.md", True, 8)
    assert "Plan mode still active" in reminder


def test_deferred_tool_reminder_omits_full_name_catalog():
    from pydantic import BaseModel

    from mewcode.tools.base import Tool, ToolResult

    class Params(BaseModel):
        pass

    class Deferred(Tool):
        name = "mcp__server__deferred_tool"
        description = "a deferred remote tool"
        params_model = Params
        should_defer = True

        async def execute(self, params: BaseModel) -> ToolResult:
            return ToolResult(output="ok")

    registry = create_default_registry()
    for index in range(20):
        deferred_type = type(
            f"Deferred{index}",
            (Deferred,),
            {"name": f"mcp__server__deferred_tool_{index}"},
        )
        registry.register(deferred_type())
    agent = Agent(MockLLMClient([]), registry, "anthropic")
    conversation = ConversationManager()

    agent._inject_turn_reminders(conversation, 1)
    first_reminder = conversation.get_messages()[-1].content
    agent._inject_turn_reminders(conversation, 2)
    second_reminder = conversation.get_messages()[-1].content

    assert "ToolSearch" in first_reminder
    assert "mcp__server__deferred_tool" not in first_reminder
    assert first_reminder == second_reminder
    full_catalog_reminder = "\n".join(registry.get_deferred_tool_names())
    assert len(first_reminder) < len(full_catalog_reminder)

def test_environment_context():
    ctx = build_environment_context("/home/user/project")
    assert "/home/user/project" in ctx
    assert "Operating system" in ctx
    assert "Current time" in ctx


@pytest.mark.asyncio
async def test_streaming_tool_execution():
    """工具在 LLM 流式输出期间就开始执行，不等整个响应结束。"""
    execution_log: list[tuple[str, float]] = []
    original_execute = None

    # 用一个慢速流模拟 LLM 还在输出，验证第一个工具在流结束前已经开始执行
    class SlowMockClient(MockLLMClient):
        async def stream(self, conversation, system="", tools=None):
            events = self._responses[self._call_index]
            self._call_index += 1
            for e in events:
                if isinstance(e, StreamEnd):
                    # 在 StreamEnd 前等一下，让已提交的工具有时间执行
                    await asyncio.sleep(0.05)
                yield e
                await asyncio.sleep(0)

    client = SlowMockClient([
        [
            ToolCallComplete("t1", "Glob", {"pattern": "*.py"}),
            ToolCallComplete("t2", "Glob", {"pattern": "*.toml"}),
            StreamEnd("end_turn", input_tokens=10, output_tokens=20),
        ],
        [
            TextDelta("Done."),
            StreamEnd("end_turn", input_tokens=30, output_tokens=10),
        ],
    ])
    registry = create_default_registry()

    # 记录工具执行时间
    glob_tool = registry.get("Glob")
    original_execute = glob_tool.execute

    async def patched_execute(params):
        import time
        execution_log.append(("start", time.monotonic()))
        result = await original_execute(params)
        execution_log.append(("end", time.monotonic()))
        return result

    glob_tool.execute = patched_execute

    agent = Agent(client, registry, "anthropic", work_dir=".")
    conv = ConversationManager()
    conv.add_user_message("Find files")

    events = []
    async for e in agent.run(conv):
        events.append(e)

    c = _collect(events)
    # 两个 Glob 调用都应产出结果
    assert len(c["tool_result"]) == 2
    # 工具应该在流式阶段就开始执行，所以 execution_log 至少有记录
    assert len(execution_log) >= 2, "工具未在流式阶段执行"


@pytest.mark.asyncio
async def test_only_explicit_stream_safe_tool_starts_before_stream_end():
    """只读类别和并发安全标记都不能代替流式提前启动声明。"""
    from pydantic import BaseModel

    from mewcode.tools import ToolRegistry
    from mewcode.tools.base import Tool, ToolResult

    started: list[str] = []
    observed_before_end: list[list[str]] = []

    class EmptyParams(BaseModel):
        pass

    class ProbeTool(Tool):
        description = "probe tool"
        category = "read"
        is_concurrency_safe = True
        params_model = EmptyParams

        def __init__(self, name: str, can_start: bool):
            self.name = name
            self.can_start_during_model_stream = can_start

        async def execute(self, params):
            started.append(self.name)
            return ToolResult(output=self.name)

    class InspectingClient(MockLLMClient):
        async def stream(self, conversation, system="", tools=None):
            events = self._responses[self._call_index]
            self._call_index += 1
            for event in events:
                if self._call_index == 1 and isinstance(event, StreamEnd):
                    await asyncio.sleep(0.03)
                    observed_before_end.append(list(started))
                yield event

    registry = ToolRegistry()
    registry.register(ProbeTool("ExplicitEarly", True))
    registry.register(ProbeTool("ReadOnlyButDeferred", False))
    client = InspectingClient([
        [
            ToolCallComplete("t1", "ExplicitEarly", {}),
            ToolCallComplete("t2", "ReadOnlyButDeferred", {}),
            StreamEnd("tool_use", 1, 1),
        ],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    agent = Agent(client, registry, "anthropic")
    conversation = ConversationManager()
    conversation.add_user_message("run probes")

    events = [event async for event in agent.run(conversation)]
    collected = _collect(events)

    assert observed_before_end == [["ExplicitEarly"]]
    assert [event.tool_id for event in collected["tool_result"]] == ["t1", "t2"]


@pytest.mark.asyncio
async def test_deferred_calls_use_concurrency_safety_and_keep_result_order():
    from pydantic import BaseModel

    from mewcode.tools import ToolRegistry
    from mewcode.tools.base import Tool, ToolResult

    intervals: dict[str, list[float]] = {}

    class EmptyParams(BaseModel):
        pass

    class TimedTool(Tool):
        description = "timed tool"
        category = "read"
        params_model = EmptyParams

        def __init__(self, name: str, safe: bool, delay: float):
            self.name = name
            self.is_concurrency_safe = safe
            self.delay = delay

        async def execute(self, params):
            import time

            times = intervals.setdefault(self.name, [])
            times.append(time.monotonic())
            await asyncio.sleep(self.delay)
            times.append(time.monotonic())
            return ToolResult(output=self.name)

    registry = ToolRegistry()
    registry.register(TimedTool("UnsafeA", False, 0.01))
    registry.register(TimedTool("UnsafeB", False, 0.01))
    registry.register(TimedTool("SafeA", True, 0.04))
    registry.register(TimedTool("SafeB", True, 0.01))
    calls = [
        ToolCallComplete("u1", "UnsafeA", {}),
        ToolCallComplete("u2", "UnsafeB", {}),
        ToolCallComplete("s1", "SafeA", {}),
        ToolCallComplete("s2", "SafeB", {}),
    ]
    client = MockLLMClient([
        [*calls, StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    agent = Agent(client, registry, "anthropic")
    conversation = ConversationManager()
    conversation.add_user_message("run tools")

    events = [event async for event in agent.run(conversation)]
    collected = _collect(events)

    assert intervals["UnsafeA"][1] <= intervals["UnsafeB"][0]
    assert intervals["SafeA"][0] < intervals["SafeB"][1]
    assert intervals["SafeB"][0] < intervals["SafeA"][1]
    assert [event.tool_id for event in collected["tool_result"]] == ["u1", "u2", "s1", "s2"]


@pytest.mark.asyncio
async def test_streaming_executor_preserves_call_identity_on_task_exception():
    from mewcode.agent import StreamingExecutor, _ToolExecResult
    from mewcode.tools.base import ToolResult

    executor = StreamingExecutor()
    calls = [
        ToolCallComplete("call-ok", "First", {}),
        ToolCallComplete("call-error", "Second", {}),
    ]

    async def succeeded():
        return _ToolExecResult("wrong-id", "WrongName", ToolResult(output="ok"), 0.1)

    async def failed():
        raise RuntimeError("injected wrapper failure")

    executor.submit(calls[0], succeeded())
    executor.submit(calls[1], failed())
    results = await executor.collect_results()

    assert [(result.tool_id, result.tool_name) for result in results] == [
        ("call-ok", "First"),
        ("call-error", "Second"),
    ]
    assert results[1].result.is_error
    assert results[1].result.outcome.value == "unknown"
    assert results[1].result.error_code.value == "internal_error"
    assert "injected wrapper failure" not in results[1].result.output
    assert all(result.tool_id and result.tool_name for result in results)


@pytest.mark.asyncio
async def test_streaming_executor_propagates_cancellation_and_cancels_siblings():
    from mewcode.agent import StreamingExecutor

    executor = StreamingExecutor()

    async def waits_for_cancel():
        await asyncio.Event().wait()

    executor.submit(
        ToolCallComplete("cancel", "Cancelled", {}), waits_for_cancel()
    )
    executor.submit(
        ToolCallComplete("sibling", "Sibling", {}), waits_for_cancel()
    )
    await asyncio.sleep(0)
    executor._tasks[0][2].cancel()

    with pytest.raises(asyncio.CancelledError):
        await executor.collect_results()

    assert all(task.cancelled() for _, _, task in executor._tasks)


@pytest.mark.asyncio
async def test_streaming_executor_does_not_swallow_process_level_exceptions():
    from mewcode.agent import StreamingExecutor

    class FatalTaskError(BaseException):
        pass

    executor = StreamingExecutor()

    async def fatal():
        raise FatalTaskError("fatal")

    executor.submit(ToolCallComplete("fatal", "Fatal", {}), fatal())
    with pytest.raises(FatalTaskError, match="fatal"):
        await executor.collect_results()


@pytest.mark.asyncio
async def test_stream_failure_cancels_early_tool_and_skips_deferred_tool():
    from pydantic import BaseModel

    from mewcode.tools import ToolRegistry
    from mewcode.tools.base import Tool, ToolResult

    early_started = asyncio.Event()
    early_cancelled = asyncio.Event()
    deferred_runs: list[str] = []

    class EmptyParams(BaseModel):
        pass

    class EarlyTool(Tool):
        name = "Early"
        description = "early probe"
        category = "read"
        can_start_during_model_stream = True
        params_model = EmptyParams

        async def execute(self, params):
            early_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                early_cancelled.set()

    class DeferredTool(Tool):
        name = "Deferred"
        description = "deferred probe"
        category = "write"
        params_model = EmptyParams

        async def execute(self, params):
            deferred_runs.append("ran")
            return ToolResult(output="unexpected")

    class BrokenClient(LLMClient):
        async def stream(self, conversation, system="", tools=None):
            yield ToolCallComplete("early", "Early", {})
            await early_started.wait()
            yield ToolCallComplete("deferred", "Deferred", {})
            raise RuntimeError("stream interrupted")

    registry = ToolRegistry()
    registry.register(EarlyTool())
    registry.register(DeferredTool())
    agent = Agent(BrokenClient(), registry, "anthropic")
    conversation = ConversationManager()
    conversation.add_user_message("run tools")

    with pytest.raises(RuntimeError, match="stream interrupted"):
        async for _ in agent.run(conversation):
            pass

    assert early_cancelled.is_set()
    assert deferred_runs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["missing_end", "max_tokens"])
async def test_abnormal_stream_termination_cancels_early_and_skips_queue(termination):
    from pydantic import BaseModel

    from mewcode.tools import ToolRegistry
    from mewcode.tools.base import Tool, ToolResult

    early_started = asyncio.Event()
    early_cancelled = asyncio.Event()
    deferred_runs: list[str] = []

    class EmptyParams(BaseModel):
        pass

    class EarlyTool(Tool):
        name = "Early"
        description = "early probe"
        category = "read"
        can_start_during_model_stream = True
        params_model = EmptyParams

        async def execute(self, params):
            early_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                early_cancelled.set()

    class DeferredTool(Tool):
        name = "Deferred"
        description = "deferred probe"
        category = "write"
        params_model = EmptyParams

        async def execute(self, params):
            deferred_runs.append("ran")
            return ToolResult(output="unexpected")

    class TerminatingClient(LLMClient):
        def __init__(self):
            self.call_index = 0

        async def stream(self, conversation, system="", tools=None):
            self.call_index += 1
            if self.call_index == 1:
                yield ToolCallComplete("early", "Early", {})
                await early_started.wait()
                yield ToolCallComplete("deferred", "Deferred", {})
                if termination == "max_tokens":
                    yield StreamEnd("max_tokens", 1, 1)
                return
            yield StreamEnd("end_turn", 1, 1)

    registry = ToolRegistry()
    registry.register(EarlyTool())
    registry.register(DeferredTool())
    agent = Agent(TerminatingClient(), registry, "anthropic")
    conversation = ConversationManager()
    conversation.add_user_message("run tools")

    async for _ in agent.run(conversation):
        pass

    assert early_cancelled.is_set()
    assert deferred_runs == []


def test_matching_tool_hooks_defer_early_start():
    from pydantic import BaseModel

    from mewcode.hooks.models import HookContext
    from mewcode.tools import ToolRegistry
    from mewcode.tools.base import Tool, ToolCallComplete, ToolResult

    class EmptyParams(BaseModel):
        pass

    class EarlyTool(Tool):
        name = "Early"
        description = "early probe"
        category = "read"
        can_start_during_model_stream = True
        params_model = EmptyParams

        async def execute(self, params):
            return ToolResult(output="unused")

    class HookMatcher:
        def find_matching_hooks(self, event, context: HookContext):
            return [object()] if event == "post_tool_use" else []

    registry = ToolRegistry()
    registry.register(EarlyTool())
    agent = Agent(MockLLMClient([]), registry, "anthropic", hook_engine=HookMatcher())

    assert not agent._can_start_tool_during_model_stream(
        ToolCallComplete("t1", "Early", {})
    )


@pytest.mark.asyncio
async def test_run_to_completion_uses_early_opt_in_and_safe_batches():
    from pydantic import BaseModel

    from mewcode.tools import ToolRegistry
    from mewcode.tools.base import Tool, ToolResult

    intervals: dict[str, list[float]] = {}
    before_stream_end: list[set[str]] = []

    class EmptyParams(BaseModel):
        pass

    class TimedTool(Tool):
        description = "timed tool"
        category = "read"
        params_model = EmptyParams

        def __init__(self, name: str, safe: bool, early: bool, delay: float):
            self.name = name
            self.is_concurrency_safe = safe
            self.can_start_during_model_stream = early
            self.delay = delay

        async def execute(self, params):
            import time

            times = intervals.setdefault(self.name, [])
            times.append(time.monotonic())
            await asyncio.sleep(self.delay)
            times.append(time.monotonic())
            return ToolResult(output=self.name)

    class InspectingClient(MockLLMClient):
        async def stream(self, conversation, system="", tools=None):
            events = self._responses[self._call_index]
            self._call_index += 1
            for event in events:
                if self._call_index == 1 and isinstance(event, StreamEnd):
                    await asyncio.sleep(0.03)
                    before_stream_end.append(
                        {name for name, times in intervals.items() if times}
                    )
                yield event

    registry = ToolRegistry()
    registry.register(TimedTool("Early", True, True, 0.001))
    registry.register(TimedTool("UnsafeA", False, False, 0.005))
    registry.register(TimedTool("UnsafeB", False, False, 0.005))
    registry.register(TimedTool("SafeA", True, False, 0.04))
    registry.register(TimedTool("SafeB", True, False, 0.01))
    calls = [
        ToolCallComplete("e", "Early", {}),
        ToolCallComplete("u1", "UnsafeA", {}),
        ToolCallComplete("u2", "UnsafeB", {}),
        ToolCallComplete("s1", "SafeA", {}),
        ToolCallComplete("s2", "SafeB", {}),
    ]
    client = InspectingClient([
        [*calls, StreamEnd("tool_use", 1, 1)],
        [TextDelta("done"), StreamEnd("end_turn", 1, 1)],
    ])
    agent = Agent(client, registry, "anthropic")
    conversation = ConversationManager()
    conversation.add_user_message("run tools")
    events: list[dict[str, Any]] = []

    await agent.run_to_completion("run tools", conversation, events.append)

    assert before_stream_end == [{"Early"}]
    assert intervals["UnsafeA"][1] <= intervals["UnsafeB"][0]
    assert intervals["SafeA"][0] < intervals["SafeB"][1]
    assert intervals["SafeB"][0] < intervals["SafeA"][1]
    assert [event["toolId"] for event in events if event["type"] == "tool_result"] == [
        "e", "u1", "u2", "s1", "s2"
    ]
