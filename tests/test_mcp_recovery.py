from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import types as mcp_types

from mewcode.mcp.client import MCPClient
from mewcode.mcp.recovery import RecoveryScope, bind_recovery_scope, operation_key
from mewcode.mcp.tool_wrapper import MCPToolWrapper
from mewcode.tools.base import ToolErrorCode, ToolOutcome


def _tool() -> mcp_types.Tool:
    return mcp_types.Tool(name="lookup", inputSchema={"type": "object", "properties": {}})


def _client() -> MagicMock:
    client = MagicMock(spec=MCPClient)
    client.name = "sample"
    client.call_timeout_seconds = 1.0
    client.is_alive = True
    client.close = AsyncMock(return_value=True)
    client.is_timeout_error.side_effect = MCPClient.is_timeout_error
    return client


@pytest.mark.asyncio
async def test_audited_read_retries_transient_disconnect_once() -> None:
    client = _client()
    response = mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text="ok")], isError=False
    )
    client.call_tool = AsyncMock(side_effect=[ConnectionError("reset"), response])
    wrapper = MCPToolWrapper("sample", _tool(), client, retry_read_only=True)

    result = await wrapper.execute_raw({})

    assert result.outcome is ToolOutcome.SUCCEEDED
    assert result.attempts == 2
    assert client.call_tool.await_count == 2


@pytest.mark.asyncio
async def test_default_tool_does_not_retry_disconnect() -> None:
    client = _client()
    client.call_tool = AsyncMock(side_effect=ConnectionError("reset"))
    wrapper = MCPToolWrapper("sample", _tool(), client)

    result = await wrapper.execute_raw({})

    assert result.outcome is ToolOutcome.UNKNOWN
    assert result.attempts == 1
    assert client.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_unknown_operation_is_blocked_on_next_invocation(tmp_path) -> None:
    client = _client()
    client.call_tool = AsyncMock(side_effect=ConnectionError("response lost"))
    wrapper = MCPToolWrapper("sample", _tool(), client)
    scope = RecoveryScope(str(tmp_path), "session-1", "call-1")
    key = operation_key("sample", "lookup", {})

    with bind_recovery_scope(scope):
        first = await wrapper.execute_raw({})
        second = await wrapper.execute_raw({})

    assert first.outcome is ToolOutcome.UNKNOWN
    assert second.outcome is ToolOutcome.NOT_STARTED
    assert second.error_code is ToolErrorCode.RECOVERY_REQUIRED
    assert second.original_tool_use_id == "call-1"
    assert client.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_one_time_recovery_approval_sends_one_request_but_keeps_guard(tmp_path) -> None:
    client = _client()
    response = mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text="ok")], isError=False
    )
    client.call_tool = AsyncMock(side_effect=[ConnectionError("lost"), response])
    wrapper = MCPToolWrapper("sample", _tool(), client)
    scope = RecoveryScope(str(tmp_path), "session-1", "call-1")
    key = operation_key("sample", "lookup", {})

    with bind_recovery_scope(scope):
        await wrapper.execute_raw({})
    with bind_recovery_scope(
        RecoveryScope(str(tmp_path), "session-1", "call-2", approved_key=key)
    ):
        approved = await wrapper.execute_raw({})
        blocked = await wrapper.execute_raw({})

    assert approved.outcome is ToolOutcome.SUCCEEDED
    assert blocked.error_code is ToolErrorCode.RECOVERY_REQUIRED
    assert client.call_tool.await_count == 2


@pytest.mark.asyncio
async def test_successful_response_with_formatting_failure_is_still_success(monkeypatch) -> None:
    import mewcode.mcp.tool_wrapper as wrapper_module

    client = _client()
    client.call_tool = AsyncMock(return_value=mcp_types.CallToolResult(content=[], isError=False))
    wrapper = MCPToolWrapper("sample", _tool(), client)
    monkeypatch.setattr(wrapper_module, "_extract_text", lambda _content: (_ for _ in ()).throw(ValueError()))

    result = await wrapper.execute_raw({})

    assert result.outcome is ToolOutcome.SUCCEEDED
    assert result.error_code is None
    assert "formatting failed" in result.output
    assert client.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_read_retry_stops_if_permission_is_revoked(tmp_path) -> None:
    client = _client()
    client.call_tool = AsyncMock(side_effect=ConnectionError("reset"))
    wrapper = MCPToolWrapper("sample", _tool(), client, retry_read_only=True)
    scope = RecoveryScope(
        str(tmp_path), "session-1", "call-1",
        retry_authorizer=lambda: _deny_retry(),
    )

    with bind_recovery_scope(scope):
        result = await wrapper.execute_raw({})

    assert result.attempts == 1
    assert "permission no longer allows" in result.output
    assert client.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_store_failure_before_send_prevents_rpc(tmp_path, monkeypatch) -> None:
    import mewcode.mcp.operation_store as store_module

    client = _client()
    client.call_tool = AsyncMock()
    wrapper = MCPToolWrapper("sample", _tool(), client)
    monkeypatch.setattr(
        store_module, "atomic_write_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    with bind_recovery_scope(RecoveryScope(str(tmp_path), "session-1", "call-1")):
        result = await wrapper.execute_raw({})

    assert result.error_code is ToolErrorCode.RECOVERY_REQUIRED
    assert result.outcome is ToolOutcome.NOT_STARTED
    assert client.call_tool.await_count == 0


@pytest.mark.asyncio
async def test_store_finish_failure_keeps_success_fact_and_pending_disk_record(
    tmp_path, monkeypatch
) -> None:
    import mewcode.mcp.operation_store as store_module

    client = _client()
    client.call_tool = AsyncMock(return_value=mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text="created")], isError=False
    ))
    wrapper = MCPToolWrapper("sample", _tool(), client)
    original_write = store_module.atomic_write_text
    writes = 0

    def fail_finish_write(path, data):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("disk full after response")
        original_write(path, data)

    monkeypatch.setattr(store_module, "atomic_write_text", fail_finish_write)
    with bind_recovery_scope(RecoveryScope(str(tmp_path), "session-1", "call-1")):
        result = await wrapper.execute_raw({})

    assert result.outcome is ToolOutcome.SUCCEEDED
    assert "record update failed" in result.output
    assert client.call_tool.await_count == 1


async def _deny_retry() -> bool:
    return False
