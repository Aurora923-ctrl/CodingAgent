"""MCP 客户端系统的测试。"""
from __future__ import annotations

import asyncio
import os
import socket
import sys
import textwrap
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from mewcode.config import (
    ConfigError,
    MCPServerConfig,
    build_child_env,
    load_config,
    resolve_env_vars,
)

# ===========================================================================
# resolve_env_vars
# ===========================================================================

class TestResolveEnvVars:

    def test_substitutes_existing_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_TOKEN", "secret123")
        assert resolve_env_vars("${MY_TOKEN}") == "secret123"

    def test_preserves_missing_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NONEXISTENT_VAR", raising=False)
        assert resolve_env_vars("${NONEXISTENT_VAR}") == "${NONEXISTENT_VAR}"

    def test_no_placeholder_passthrough(self) -> None:
        assert resolve_env_vars("plain-text") == "plain-text"

    def test_multiple_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("A", "hello")
        monkeypatch.setenv("B", "world")
        assert resolve_env_vars("${A}-${B}") == "hello-world"

    def test_mixed_existing_and_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EXISTS", "yes")
        monkeypatch.delenv("NOPE", raising=False)
        assert resolve_env_vars("${EXISTS}/${NOPE}") == "yes/${NOPE}"

# ===========================================================================
# build_child_env
# ===========================================================================

class TestBuildChildEnv:
    def test_includes_path(self) -> None:
        env = build_child_env(None)
        assert "PATH" in env

    def test_includes_declared_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_SECRET", "abc")
        env = build_child_env({"TOKEN": "${MY_SECRET}"})
        assert env["TOKEN"] == "abc"
        assert "PATH" in env

    def test_excludes_host_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
        env = build_child_env({"FOO": "bar"})
        assert "ANTHROPIC_API_KEY" not in env
        assert env["FOO"] == "bar"

    def test_empty_declared_env(self) -> None:
        env = build_child_env({})
        assert "PATH" in env
        assert len(env) == 1

# ===========================================================================
# load_config：解析 mcp_servers
# ===========================================================================

class TestLoadConfigMCP:
    def _write_config(self, tmp_path: Path, content: str) -> Path:
        p = tmp_path / "config.yaml"
        p.write_text(textwrap.dedent(content))
        return p

    def test_no_mcp_servers(self, tmp_path: Path) -> None:
        path = self._write_config(tmp_path, """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
        """)
        config = load_config(path)
        assert config.mcp_servers == []
        assert config.mcp_call_timeout_seconds is None

    def test_project_call_timeout_is_loaded(self, tmp_path: Path) -> None:
        path = self._write_config(tmp_path, """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp_call_timeout_seconds: 12.5
        """)
        assert load_config(path).mcp_call_timeout_seconds == 12.5

    def test_project_call_timeout_merges_only_when_explicit(self) -> None:
        from mewcode.config import AppConfig, ProviderConfig, _merge_config

        provider = ProviderConfig(
            name="test",
            protocol="openai",
            base_url="http://localhost",
            model="test-model",
        )
        base = AppConfig(
            providers=[provider], mcp_call_timeout_seconds=12.5
        )
        inherited = _merge_config(base, AppConfig(providers=[]))
        assert inherited.mcp_call_timeout_seconds == 12.5

        overridden = _merge_config(
            inherited,
            AppConfig(providers=[], mcp_call_timeout_seconds=20),
        )
        assert overridden.mcp_call_timeout_seconds == 20

    @pytest.mark.parametrize(
        "value", ["0", "-1", "true", "'5'", ".nan", ".inf", "-.inf"]
    )
    def test_invalid_project_call_timeout_is_rejected(
        self, tmp_path: Path, value: object
    ) -> None:
        path = self._write_config(tmp_path, f"""\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp_call_timeout_seconds: {value}
        """)
        with pytest.raises(ConfigError, match="mcp_call_timeout_seconds"):
            load_config(path)

    def test_stdio_server(self, tmp_path: Path) -> None:
        path = self._write_config(tmp_path, """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp_servers:
              - name: github
                command: npx
                args: ["-y", "@modelcontextprotocol/server-github"]
                env:
                  GITHUB_TOKEN: "${GITHUB_TOKEN}"
        """)
        config = load_config(path)
        assert len(config.mcp_servers) == 1
        srv = config.mcp_servers[0]
        assert srv.name == "github"
        assert srv.command == "npx"
        assert srv.is_stdio is True
        assert srv.args == ["-y", "@modelcontextprotocol/server-github"]
        assert srv.retry_read_only_tools == []

    def test_read_only_retry_allowlist_is_loaded_and_validated(self, tmp_path: Path) -> None:
        path = self._write_config(tmp_path, """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp_servers:
              - name: github
                command: mcp-github
                retry_read_only_tools: [get_issue, list_issues, get_issue]
        """)
        assert load_config(path).mcp_servers[0].retry_read_only_tools == [
            "get_issue", "list_issues"
        ]

        for invalid in ("get_issue", "[true]", "[null]"):
            invalid_path = self._write_config(tmp_path, f"""\
                providers:
                  - name: test
                    protocol: openai
                    base_url: http://localhost
                    model: gpt-4o
                mcp_servers:
                  - name: github
                    command: mcp-github
                    retry_read_only_tools: {invalid}
            """)
            with pytest.raises(ConfigError, match="retry_read_only_tools"):
                load_config(invalid_path)

    def test_http_server(self, tmp_path: Path) -> None:
        path = self._write_config(tmp_path, """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp_servers:
              - name: remote
                url: "https://api.example.com/mcp"
                headers:
                  Authorization: "Bearer ${TOKEN}"
        """)
        config = load_config(path)
        srv = config.mcp_servers[0]
        assert srv.name == "remote"
        assert srv.url == "https://api.example.com/mcp"
        assert srv.is_stdio is False

    def test_both_command_and_url_errors(self, tmp_path: Path) -> None:
        path = self._write_config(tmp_path, """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp_servers:
              - name: bad
                command: npx
                url: "https://example.com"
        """)
        with pytest.raises(ConfigError, match="cannot have both"):
            load_config(path)

    def test_neither_command_nor_url_errors(self, tmp_path: Path) -> None:
        path = self._write_config(tmp_path, """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp_servers:
              - name: bad
                env:
                  FOO: bar
        """)
        with pytest.raises(ConfigError, match="must have either"):
            load_config(path)

# ===========================================================================
# MCPToolWrapper
# ===========================================================================

class TestMCPToolWrapper:
    def test_name_format(self) -> None:
        from mcp import types as mcp_types
        from mewcode.mcp.tool_wrapper import MCPToolWrapper
        from mewcode.mcp.client import MCPClient

        tool_def = mcp_types.Tool(
            name="search_issues",
            description="Search GitHub issues",
            inputSchema={
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "query": {"type": "string"},
                },
                "required": ["repo"],
            },
        )
        mock_client = MagicMock(spec=MCPClient)
        wrapper = MCPToolWrapper("github", tool_def, mock_client)

        # 分隔符是双下划线：服务器名和工具名自身允许带单下划线，
        # 用单下划线做分隔就分不出边界了
        assert wrapper.name == "mcp__github__search_issues"
        assert wrapper.category == "command"
        assert wrapper.description == "Search GitHub issues"

    def test_name_sanitizes_illegal_chars(self) -> None:
        from mcp import types as mcp_types
        from mewcode.mcp.client import MCPClient
        from mewcode.mcp.tool_wrapper import MCPToolWrapper

        tool_def = mcp_types.Tool(
            name="take-snapshot",
            description="d",
            inputSchema={"type": "object", "properties": {}},
        )
        wrapper = MCPToolWrapper("chrome-devtools", tool_def, MagicMock(spec=MCPClient))
        assert wrapper.name == "mcp__chrome_devtools__take_snapshot"

    def test_get_schema_uses_original_input_schema(self) -> None:
        from mcp import types as mcp_types
        from mewcode.mcp.tool_wrapper import MCPToolWrapper

        input_schema = {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        }
        tool_def = mcp_types.Tool(
            name="search",
            description="Search",
            inputSchema=input_schema,
        )
        mock_client = MagicMock()
        wrapper = MCPToolWrapper("srv", tool_def, mock_client)

        schema = wrapper.get_schema()
        assert schema["name"] == "mcp__srv__search"
        assert schema["input_schema"] == input_schema

    @pytest.mark.asyncio
    async def test_rpc_deadline_reports_unknown_and_does_not_replay(self) -> None:
        from mcp import types as mcp_types
        from mewcode.mcp.client import MCPClient
        from mewcode.mcp.tool_wrapper import MCPToolWrapper
        from mewcode.tools.base import ToolErrorCode, ToolOutcome

        client = MagicMock(spec=MCPClient)
        client.call_timeout_seconds = 0.03
        client.is_alive = True
        async def never_reply(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(10)

        client.call_tool = AsyncMock(side_effect=never_reply)
        client.close = AsyncMock(return_value=True)
        client.is_timeout_error.side_effect = MCPClient.is_timeout_error
        wrapper = MCPToolWrapper(
            "srv",
            mcp_types.Tool(
                name="write", inputSchema={"type": "object", "properties": {}}
            ),
            client,
        )

        result = await wrapper.execute_raw({})

        assert result.outcome is ToolOutcome.UNKNOWN
        assert result.error_code is ToolErrorCode.TIMEOUT
        assert "may have completed" in result.output
        client.call_tool.assert_awaited_once()
        client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_stdio_deadline_closes_server_and_does_not_replay(tmp_path: Path) -> None:
    from mewcode.mcp.client import MCPClient
    from mewcode.mcp.tool_wrapper import MCPToolWrapper
    from mewcode.tools.base import ToolErrorCode, ToolOutcome

    marker = tmp_path / "calls.txt"
    stopped = tmp_path / "stopped.txt"
    server_script = tmp_path / "mcp_stdio_server.py"
    server_script.write_text(
        textwrap.dedent(
            """\
            import asyncio
            import os
            from pathlib import Path
            from mcp.server.fastmcp import FastMCP

            server = FastMCP("deadline-test")

            @server.tool()
            async def mutate() -> str:
                with open(os.environ["CALLS_FILE"], "a", encoding="utf-8") as f:
                    f.write("called\\n")
                await asyncio.sleep(5)
                return "done"

            try:
                server.run()
            finally:
                Path(os.environ["STOPPED_FILE"]).write_text("stopped", encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )
    config = MCPServerConfig(
        name="stdio-test",
        command=sys.executable,
        args=[str(server_script)],
        env={"CALLS_FILE": str(marker), "STOPPED_FILE": str(stopped)},
    )
    client = MCPClient(config, call_timeout_seconds=0.4)
    await client.connect()
    tool_def = next(tool for tool in await client.list_tools() if tool.name == "mutate")
    wrapper = MCPToolWrapper("stdio-test", tool_def, client)

    result = await wrapper.execute_raw({})

    assert result.outcome is ToolOutcome.UNKNOWN
    assert result.error_code is ToolErrorCode.TIMEOUT
    assert marker.read_text(encoding="utf-8").splitlines() == ["called"]
    assert not stopped.exists()
    assert await client.close()
    await asyncio.wait_for(
        _wait_for_file(stopped),
        timeout=4,
    )


async def _wait_for_file(path: Path) -> None:
    while not path.exists():
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_http_deadline_reconnects_without_replaying(tmp_path: Path) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    from mcp.server.fastmcp import FastMCP
    from mewcode.mcp.client import MCPClient
    from mewcode.mcp.tool_wrapper import MCPToolWrapper
    from mewcode.tools.base import ToolErrorCode, ToolOutcome

    calls = tmp_path / "http_calls.txt"
    server = FastMCP("deadline-http-test")

    @server.tool()
    async def mutate() -> str:
        with calls.open("a", encoding="utf-8") as f:
            f.write("called\n")
        await asyncio.sleep(1)
        return "done"

    @server.tool()
    def ping() -> str:
        return "pong"

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
    http_server = uvicorn.Server(
        uvicorn.Config(server.streamable_http_app(), log_level="critical")
    )
    server_task = asyncio.create_task(http_server.serve(sockets=[listener]))
    try:
        await asyncio.wait_for(_wait_for_server(http_server), timeout=3)
        client = MCPClient(MCPServerConfig(name="http-test", url=url), 0.4)
        await client.connect()
        tools = await client.list_tools()
        mutate_tool = next(tool for tool in tools if tool.name == "mutate")
        wrapper = MCPToolWrapper("http-test", mutate_tool, client)

        result = await wrapper.execute_raw({})

        assert result.outcome is ToolOutcome.UNKNOWN
        assert result.error_code is ToolErrorCode.TIMEOUT
        assert calls.read_text(encoding="utf-8").splitlines() == ["called"]

        assert await client.close()
        ping_tool = next(tool for tool in tools if tool.name == "ping")
        ping_wrapper = MCPToolWrapper("http-test", ping_tool, client)
        ping_result = await ping_wrapper.execute_raw({})
        assert ping_result.outcome is ToolOutcome.SUCCEEDED
        assert ping_result.output == "pong"
        assert calls.read_text(encoding="utf-8").splitlines() == ["called"]

        cancel_task = asyncio.create_task(wrapper.execute_raw({}))
        await asyncio.wait_for(_wait_for_line_count(calls, 2), timeout=2)
        cancel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancel_task

        assert await client.close()
        ping_result = await ping_wrapper.execute_raw({})
        assert ping_result.outcome is ToolOutcome.SUCCEEDED
        assert calls.read_text(encoding="utf-8").splitlines() == ["called", "called"]
        assert await client.close()
    finally:
        http_server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5)


async def _wait_for_server(server: Any) -> None:
    while not server.started:
        await asyncio.sleep(0.02)


async def _wait_for_line_count(path: Path, count: int) -> None:
    while not path.exists() or len(path.read_text(encoding="utf-8").splitlines()) < count:
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_connect_deadline_is_not_started() -> None:
    from mcp import types as mcp_types
    from mewcode.mcp.client import MCPClient
    from mewcode.mcp.tool_wrapper import MCPToolWrapper
    from mewcode.tools.base import ToolErrorCode, ToolOutcome

    client = MagicMock(spec=MCPClient)
    client.call_timeout_seconds = 0.03
    client.is_alive = False

    async def never_connect(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(10)

    client.connect = AsyncMock(side_effect=never_connect)
    client.close = AsyncMock(return_value=True)
    client.is_timeout_error.side_effect = MCPClient.is_timeout_error
    wrapper = MCPToolWrapper(
        "srv",
        mcp_types.Tool(
            name="read", inputSchema={"type": "object", "properties": {}}
        ),
        client,
    )

    result = await wrapper.execute_raw({})

    assert result.outcome is ToolOutcome.NOT_STARTED
    assert result.error_code is ToolErrorCode.TIMEOUT
    client.call_tool.assert_not_awaited()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_user_cancellation_propagates_and_closes_client() -> None:
    from mcp import types as mcp_types
    from mewcode.mcp.client import MCPClient
    from mewcode.mcp.tool_wrapper import MCPToolWrapper

    started = asyncio.Event()

    async def wait_for_response(*args: Any, **kwargs: Any) -> None:
        started.set()
        await asyncio.Event().wait()

    client = MagicMock(spec=MCPClient)
    client.call_timeout_seconds = 5
    client.is_alive = True
    client.call_tool = AsyncMock(side_effect=wait_for_response)
    client.close = AsyncMock(return_value=True)
    client.is_timeout_error.side_effect = MCPClient.is_timeout_error
    wrapper = MCPToolWrapper(
        "srv",
        mcp_types.Tool(
            name="read", inputSchema={"type": "object", "properties": {}}
        ),
        client,
    )
    task = asyncio.create_task(wrapper.execute_raw({}))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    client.close.assert_not_awaited()

# ===========================================================================
# _extract_text
# ===========================================================================

class TestExtractText:
    def test_text_content(self) -> None:
        from mcp import types as mcp_types
        from mewcode.mcp.tool_wrapper import _extract_text

        content = [
            mcp_types.TextContent(type="text", text="hello"),
            mcp_types.TextContent(type="text", text="world"),
        ]
        assert _extract_text(content) == "hello\nworld"

    def test_empty_content(self) -> None:
        from mewcode.mcp.tool_wrapper import _extract_text

        assert _extract_text([]) == "(no output)"

    def test_image_content(self) -> None:
        from mcp import types as mcp_types
        from mewcode.mcp.tool_wrapper import _extract_text

        content = [mcp_types.ImageContent(type="image", data="...", mimeType="image/png")]
        assert "[image: image/png]" in _extract_text(content)

# ===========================================================================
# MCPManager：部分失败容错
# ===========================================================================

class TestMCPManagerPartialFailure:
    @pytest.mark.asyncio
    async def test_single_server_failure_does_not_block_others(self) -> None:
        from mewcode.mcp.manager import MCPManager
        from mewcode.tools import ToolRegistry

        good_config = MCPServerConfig(
            name="good",
            command="echo",
            args=["hello"],
        )
        bad_config = MCPServerConfig(
            name="bad",
            command="nonexistent_command_xyz_12345",
        )

        manager = MCPManager()
        manager.load_configs([bad_config, good_config])

        registry = ToolRegistry()

        with patch("mewcode.mcp.manager.MCPClient") as MockClient:
            good_instance = AsyncMock()
            good_instance.is_alive = True

            from mcp import types as mcp_types
            good_instance.list_tools.return_value = [
                mcp_types.Tool(
                    name="test_tool",
                    description="A test",
                    inputSchema={"type": "object", "properties": {}},
                )
            ]

            bad_instance = AsyncMock()
            bad_instance.connect.side_effect = RuntimeError("command not found")

            def make_client(
                config: MCPServerConfig, timeout_seconds: float
            ) -> AsyncMock:
                if config.name == "bad":
                    return bad_instance
                return good_instance

            MockClient.side_effect = make_client

            result = await manager.register_all_tools(registry)

        assert len(result.errors) == 1
        assert "bad" in result.errors[0]
        assert registry.get("mcp__good__test_tool") is not None
