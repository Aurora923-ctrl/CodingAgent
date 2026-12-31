from __future__ import annotations

import asyncio
import logging
import os
from contextlib import AsyncExitStack
from typing import Any

import httpx
from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from mewcode.config import (
    DEFAULT_MCP_CALL_TIMEOUT_SECONDS,
    MCPServerConfig,
    build_child_env,
    resolve_env_vars,
)

logger = logging.getLogger(__name__)
MCP_CLEANUP_TIMEOUT_SECONDS = 5.0


class MCPClient:
    def __init__(
        self,
        config: MCPServerConfig,
        call_timeout_seconds: float = DEFAULT_MCP_CALL_TIMEOUT_SECONDS,
    ) -> None:
        self.config = config
        self.name = config.name
        self.call_timeout_seconds = call_timeout_seconds
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None
        self._alive = False
        self._cleanup_failed = False
        self._last_cleanup_ok = True
        self._owner_task: asyncio.Task[bool] | None = None
        self._ready: asyncio.Future[None] | None = None
        self._close_requested: asyncio.Event | None = None
        self._lifecycle_lock = asyncio.Lock()
        # 存储 MCP 服务器的 InitializeResult，用于提取 instructions 等元信息
        self._init_result: types.InitializeResult | None = None


    @property
    def is_alive(self) -> bool:
        return self._alive

    @property
    def instructions(self) -> str:
        """返回 MCP 服务器的 instructions（来自 InitializeResult）。"""
        if self._init_result is not None and self._init_result.instructions:
            return self._init_result.instructions
        return ""


    async def connect(self, deadline: float | None = None) -> None:
        async with self._lifecycle_lock:
            if self._alive:
                return
            if self._cleanup_failed:
                raise RuntimeError(
                    f"MCP server '{self.name}' cannot reconnect because previous cleanup failed"
                )
            owner = self._owner_task
            if owner is None or owner.done():
                loop = asyncio.get_running_loop()
                self._ready = loop.create_future()
                self._ready.add_done_callback(
                    lambda future: future.exception()
                    if not future.cancelled()
                    else None
                )
                self._close_requested = asyncio.Event()
                self._owner_task = asyncio.create_task(
                    self._run_lifecycle(
                        deadline, self._ready, self._close_requested
                    )
                )
                self._owner_task.add_done_callback(self._consume_task_result)
                owner = self._owner_task
            ready = self._ready

        if ready is None:
            raise RuntimeError(f"MCP server '{self.name}' has no connection task")
        await asyncio.shield(ready)

    async def _run_lifecycle(
        self,
        deadline: float | None,
        ready: asyncio.Future[None],
        close_requested: asyncio.Event,
    ) -> bool:
        failure: BaseException | None = None
        closing = False
        self._stack = AsyncExitStack()
        try:
            await self._stack.__aenter__()
            async with asyncio.timeout_at(deadline):
                if self.config.is_stdio:
                    read, write = await self._connect_stdio()
                else:
                    read, write = await self._connect_http()

                session = await self._stack.enter_async_context(
                    ClientSession(read, write)
                )
                self._init_result = await session.initialize()
                self._session = session
                self._alive = True
                if not ready.done():
                    ready.set_result(None)
                logger.info("MCP server '%s' connected", self.name)
            await close_requested.wait()
            closing = True
        except asyncio.CancelledError as exc:
            if close_requested.is_set():
                closing = True
            else:
                failure = exc
        except BaseException as exc:
            failure = exc
        finally:
            self._alive = False
            self._session = None
            self._init_result = None
            self._last_cleanup_ok = await self._cleanup_stack()
            self._cleanup_failed = not self._last_cleanup_ok
            if not ready.done():
                if closing:
                    ready.set_exception(
                        RuntimeError(f"MCP server '{self.name}' closed during connect")
                    )
                elif failure is not None:
                    ready.set_exception(failure)

        if failure is not None:
            raise failure
        return self._last_cleanup_ok


    async def _connect_stdio(self) -> tuple[Any, Any]:
        assert self._stack is not None
        assert self.config.command is not None

        params = StdioServerParameters(
            command=self.config.command,
            args=self.config.args,
            env=build_child_env(self.config.env),
        )
        devnull = open(os.devnull, "w")
        self._stack.callback(devnull.close)
        read, write = await self._stack.enter_async_context(
            stdio_client(params, errlog=devnull)
        )
        return read, write

    async def _connect_http(self) -> tuple[Any, Any]:
        assert self._stack is not None
        assert self.config.url is not None

        resolved_headers = {
            k: resolve_env_vars(v) for k, v in self.config.headers.items()
        }
        http_client = httpx.AsyncClient(
            headers=resolved_headers,
            follow_redirects=True,
            timeout=httpx.Timeout(connect=10, read=None, write=10, pool=10),
        )
        await self._stack.enter_async_context(http_client)

        result = await self._stack.enter_async_context(
            streamable_http_client(self.config.url, http_client=http_client)
        )
        read, write = result[0], result[1]
        return read, write


    async def list_tools(self) -> list[types.Tool]:
        assert self._session is not None
        result = await self._session.list_tools()
        return list(result.tools)


    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> types.CallToolResult:
        assert self._session is not None
        return await self._session.call_tool(name, arguments)

    async def close(self) -> bool:
        async with self._lifecycle_lock:
            owner = self._owner_task
            close_requested = self._close_requested
            ready = self._ready
            if owner is None:
                return not self._cleanup_failed
            if not owner.done() and close_requested is not None:
                close_requested.set()
                if ready is not None and not ready.done():
                    owner.cancel()

        try:
            cleanup_ok = await asyncio.wait_for(
                asyncio.shield(owner),
                timeout=MCP_CLEANUP_TIMEOUT_SECONDS + 0.5,
            )
        except TimeoutError:
            if owner.done():
                cleanup_ok = self._last_cleanup_ok
            else:
                self._cleanup_failed = True
                self._last_cleanup_ok = False
                logger.error("Timed out waiting for MCP server '%s' cleanup", self.name)
                return False
        except Exception:
            cleanup_ok = self._last_cleanup_ok

        async with self._lifecycle_lock:
            if self._owner_task is owner and owner.done():
                self._owner_task = None
                self._ready = None
                self._close_requested = None
        return cleanup_ok

    async def _cleanup_stack(self) -> bool:
        stack, self._stack = self._stack, None
        if stack is None:
            return not self._cleanup_failed

        try:
            async with asyncio.timeout(MCP_CLEANUP_TIMEOUT_SECONDS):
                await stack.__aexit__(None, None, None)
        except TimeoutError:
            self._cleanup_failed = True
            logger.error("Timed out cleaning MCP server '%s'", self.name)
            return False
        except asyncio.CancelledError:
            self._cleanup_failed = True
            logger.error("Cancelled while cleaning MCP server '%s'", self.name)
            raise
        except Exception:
            self._cleanup_failed = True
            logger.exception("Error closing MCP server '%s'", self.name)
            return False
        return True

    @staticmethod
    def is_timeout_error(error: Exception) -> bool:
        return isinstance(error, (TimeoutError, httpx.TimeoutException))

    @staticmethod
    def _consume_task_result(task: asyncio.Task[bool]) -> None:
        try:
            task.exception()
        except asyncio.CancelledError:
            pass
