from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import types as mcp_types

from mewcode.agent import (
    Agent, PermissionRequest, PermissionResponse, headless_permission_response,
)
from mewcode.mcp.client import MCPClient
from mewcode.mcp.tool_wrapper import MCPToolWrapper
from mewcode.tools import create_default_registry
from mewcode.tools.mcp_call import McpCallTool
from mewcode.tools.base import ToolCallComplete, ToolErrorCode, ToolOutcome


@pytest.mark.asyncio
async def test_agent_requires_one_time_risk_approval_after_unknown_result(tmp_path) -> None:
    client = MagicMock(spec=MCPClient)
    client.call_timeout_seconds = 1.0
    client.is_alive = True
    client.close = AsyncMock(return_value=True)
    client.is_timeout_error.side_effect = MCPClient.is_timeout_error
    success = mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text="created")], isError=False
    )
    client.call_tool = AsyncMock(side_effect=[ConnectionError("response lost"), success])
    wrapper = MCPToolWrapper(
        "test", mcp_types.Tool(
            name="mutate", inputSchema={"type": "object", "properties": {}}
        ), client
    )
    registry = create_default_registry()
    registry.register(wrapper)
    agent = Agent(MagicMock(), registry, "anthropic", work_dir=str(tmp_path))
    agent.session_id = "session-1"
    call = ToolCallComplete("first", wrapper.name, {})

    first_execution = agent._execute_tool(call)
    first_result, _ = await anext(first_execution)
    assert first_result.outcome is ToolOutcome.UNKNOWN

    replay = agent._execute_tool(ToolCallComplete("second", wrapper.name, {}))
    request = await anext(replay)
    assert isinstance(request, PermissionRequest)
    assert request.kind == "recovery"
    request.future.set_result(PermissionResponse.ALLOW_ALWAYS)
    replay_result, _ = await anext(replay)
    assert replay_result.outcome is ToolOutcome.SUCCEEDED
    assert client.call_tool.await_count == 2

    another_replay = agent._execute_tool(ToolCallComplete("third", wrapper.name, {}))
    next_request = await anext(another_replay)
    assert isinstance(next_request, PermissionRequest)
    assert next_request.kind == "recovery"
    assert client.call_tool.await_count == 2
    next_request.future.set_result(PermissionResponse.DENY)
    denied, _ = await anext(another_replay)
    assert denied.error_code is ToolErrorCode.RECOVERY_REQUIRED


@pytest.mark.asyncio
async def test_dispatch_and_direct_mcp_paths_share_the_same_recovery_key(tmp_path) -> None:
    client = MagicMock(spec=MCPClient)
    client.call_timeout_seconds = 1.0
    client.is_alive = True
    client.close = AsyncMock(return_value=True)
    client.is_timeout_error.side_effect = MCPClient.is_timeout_error
    client.call_tool = AsyncMock(side_effect=ConnectionError("response lost"))
    wrapper = MCPToolWrapper(
        "test", mcp_types.Tool(
            name="mutate", inputSchema={"type": "object", "properties": {}}
        ), client
    )
    registry = create_default_registry()
    registry.register(wrapper)
    registry.register(McpCallTool(registry))
    agent = Agent(MagicMock(), registry, "anthropic", work_dir=str(tmp_path))
    agent.session_id = "session-1"

    dispatched = agent._execute_tool(ToolCallComplete(
        "dispatch-call", "mcp_call",
        {"server": "test", "tool": "mutate", "arguments": {}},
    ))
    first, _ = await anext(dispatched)
    assert first.outcome is ToolOutcome.UNKNOWN

    direct = agent._execute_tool(ToolCallComplete("direct-call", wrapper.name, {}))
    request = await anext(direct)

    assert isinstance(request, PermissionRequest)
    assert request.kind == "recovery"
    assert client.call_tool.await_count == 1


def test_headless_mode_never_approves_recovery_but_preserves_normal_permissions() -> None:
    assert headless_permission_response("recovery") is PermissionResponse.DENY
    assert headless_permission_response("permission") is PermissionResponse.ALLOW


def test_recovery_dialog_has_no_persistent_allow_choice() -> None:
    from mewcode.permission_dialog import InlinePermissionWidget

    dialog = InlinePermissionWidget("mcp__test__mutate", "unknown result", kind="recovery")

    assert [response for _, response in dialog._options] == [
        PermissionResponse.ALLOW, PermissionResponse.DENY
    ]
