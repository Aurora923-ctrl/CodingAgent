from __future__ import annotations

import asyncio
import random
import re
import time
from dataclasses import replace
from typing import Any

from mcp import types as mcp_types
from pydantic import BaseModel, create_model

from mewcode.mcp.client import MCPClient
from mewcode.mcp.recovery import current_scope, operation_key
from mewcode.tools.base import Tool, ToolErrorCode, ToolResult

_NON_ALNUM = re.compile(r"[^a-zA-Z0-9_]")

# MCP 工具的对外名字统一成 mcp__{服务器}__{工具}。分隔符用双下划线，
# 是为了让「哪一段是服务器名、哪一段是工具名」在名字里可逆——服务器名和
# 工具名自身允许带单下划线，单下划线做分隔符时就分不清边界了。
MCP_TOOL_PREFIX = "mcp__"
MCP_NAME_SEP = "__"


def sanitize_name(raw: str) -> str:
    """把服务器名/工具名里不合法的字符换成下划线，保证拼出来的工具名能过 API 校验。"""
    return _NON_ALNUM.sub("_", raw)


def mcp_tool_name_prefix(server_name: str) -> str:
    """某个服务器下所有工具名的公共前缀。按服务器筛工具的地方都该用它，
    自己拼字符串会漏掉 sanitize——服务器名里的横杠会被换成下划线。
    """
    return MCP_TOOL_PREFIX + sanitize_name(server_name) + MCP_NAME_SEP


def build_mcp_tool_name(server_name: str, tool_name: str) -> str:
    return mcp_tool_name_prefix(server_name) + sanitize_name(tool_name)


def _build_params_model(
    tool_name: str, input_schema: dict[str, Any]
) -> type[BaseModel]:
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))

    field_definitions: dict[str, Any] = {}
    for name, prop in properties.items():
        py_type = _json_type_to_python(prop.get("type", "string"))
        if name in required:
            field_definitions[name] = (py_type, ...)
        else:
            field_definitions[name] = (py_type | None, None)

    return create_model(f"{tool_name}Params", **field_definitions)


def _json_type_to_python(json_type: str) -> type:
    mapping: dict[str, type] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "object": dict,
        "array": list,
    }
    return mapping.get(json_type, str)


def _extract_text(content: list[Any]) -> str:
    parts: list[str] = []
    for block in content:
        if isinstance(block, mcp_types.TextContent):
            parts.append(block.text)
        elif isinstance(block, mcp_types.ImageContent):
            parts.append(f"[image: {block.mimeType}]")
        elif isinstance(block, mcp_types.EmbeddedResource):
            resource = block.resource
            if hasattr(resource, "text"):
                parts.append(resource.text)
            else:
                parts.append(f"[binary resource: {resource.uri}]")
    return "\n".join(parts) if parts else "(no output)"


class MCPToolWrapper(Tool):
    def __init__(
        self,
        server_name: str,
        tool_def: mcp_types.Tool,
        client: MCPClient,
        *,
        retry_read_only: bool = False,
    ) -> None:
        self._server_name = server_name
        self._tool_def = tool_def
        self._client = client
        self.retry_read_only = retry_read_only
        self.name = build_mcp_tool_name(server_name, tool_def.name)
        self.description = tool_def.description or tool_def.name
        self.category = "command"
        self.is_concurrency_safe = False
        self.should_defer = True
        self.params_model = _build_params_model(
            tool_def.name, tool_def.inputSchema
        )

    @property
    def mcp_tool_name(self) -> str:
        return self._tool_def.name

    @property
    def mcp_server_name(self) -> str:
        return self._server_name

    @property
    def mcp_input_schema(self) -> dict[str, Any]:
        """原始 JSON schema。参数强转要按它逐层走，不能用 params_model——
        后者只保留顶层类型（object 塌成 dict、array 塌成 list），嵌套结构和
        数组元素类型都丢了。
        """
        return self._tool_def.inputSchema or {}


    def get_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self._tool_def.inputSchema,
        }


    async def execute(self, params: BaseModel) -> ToolResult:
        return await self.execute_raw(params.model_dump(exclude_none=True))

    async def execute_raw(self, arguments: dict[str, Any]) -> ToolResult:
        scope = current_scope()
        key = operation_key(self._server_name, self._tool_def.name, arguments)
        protected = scope is not None and not self.retry_read_only
        original_id = scope.tool_use_id if scope else None
        if protected:
            try:
                state, original_id = scope.store.begin(
                    key, scope.tool_use_id, approved=scope.consume_approval(key)
                )
            except Exception as exc:
                return ToolResult.not_started(
                    f"MCP recovery record is unavailable; operation was not sent ({exc}).",
                    ToolErrorCode.RECOVERY_REQUIRED,
                )
            if state != "started":
                reason = "already in flight" if state == "in_flight" else "previous result is unknown"
                return ToolResult(
                    output=f"MCP operation blocked: {reason}; verify the prior operation before resubmitting.",
                    outcome="not_started",
                    error_code=ToolErrorCode.RECOVERY_REQUIRED,
                    original_tool_use_id=original_id,
                )

        deadline = time.monotonic() + self._client.call_timeout_seconds
        attempts = 0
        final: ToolResult
        max_attempts = 2 if self.retry_read_only else 1
        rpc_state = {"started": False}
        while True:
            attempts += 1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                final = ToolResult.not_started(
                    "MCP retry budget expired before the next attempt.",
                    ToolErrorCode.TIMEOUT,
                )
            else:
                rpc_state["started"] = False
                try:
                    final = await self._execute_once(arguments, deadline, rpc_state)
                except asyncio.CancelledError:
                    if protected:
                        try:
                            scope.store.finish(key, unknown=rpc_state["started"])
                        except Exception:
                            pass
                    raise
                except Exception as exc:
                    outcome = ToolResult.unknown if rpc_state["started"] else ToolResult.not_started
                    error = ToolErrorCode.REMOTE_ERROR if rpc_state["started"] else ToolErrorCode.UNAVAILABLE
                    final = outcome(
                        f"MCP transport handling failed: {exc}", error
                    )
            can_retry = (
                self.retry_read_only and attempts < max_attempts
                and final.retryable
                and deadline - time.monotonic() > 0.06
            )
            if not can_retry:
                break
            if scope is not None and scope.retry_authorizer is not None:
                try:
                    still_allowed = await scope.retry_authorizer()
                except Exception:
                    still_allowed = False
                if not still_allowed:
                    final = replace(
                        final,
                        output=final.output + " Retry stopped because the current tool permission no longer allows another attempt.",
                        retryable=False,
                    )
                    break
            if not await self._client.close():
                break
            delay = min(random.uniform(0.01, 0.05), max(0.0, deadline - time.monotonic()))
            if delay:
                await asyncio.sleep(delay)
        final = replace(final, attempts=attempts, original_tool_use_id=original_id)
        if protected:
            try:
                scope.store.finish(key, unknown=final.outcome.value == "unknown")
            except Exception:
                if final.outcome.value == "succeeded":
                    final = replace(
                        final,
                        output=final.output + " Recovery record update failed; verify the remote state before repeating.",
                    )
        return final

    async def _execute_once(
        self, arguments: dict[str, Any], deadline: float, rpc_state: dict[str, bool]
    ) -> ToolResult:
        """不经 params_model 直接发参数。mcp_call 走这条路：它已经按完整
        schema 逐层修正过参数，再套一层只认顶层类型的 pydantic 模型，会把
        本可以交给服务器判断的情况提前拦成类型错误。
        """
        rpc_started = False
        try:
            async with asyncio.timeout_at(deadline):
                if not self._client.is_alive:
                    await self._client.connect(deadline=deadline)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                rpc_started = True
                rpc_state["started"] = True
                result = await self._client.call_tool(
                    self._tool_def.name,
                    arguments,
                )
        except TimeoutError:
            if rpc_started:
                message = (
                    f"MCP tool '{self._tool_def.name}' timed out after the RPC began. "
                    "The remote operation may have completed; check its state before retrying."
                )
                return replace(ToolResult.unknown(message, ToolErrorCode.TIMEOUT), retryable=True)
            cleanup_ok = await self._client.close()
            message = (
                f"MCP server '{self._server_name}' connection timed out before the "
                "tool call began."
            )
            if not cleanup_ok:
                message += " Local transport cleanup was not confirmed."
            return replace(ToolResult.not_started(message, ToolErrorCode.TIMEOUT), retryable=True)
        except Exception as e:
            if self._client.is_timeout_error(e):
                if rpc_started:
                    message = (
                        f"MCP tool '{self._tool_def.name}' timed out after the RPC began. "
                        "The remote operation may have completed; check its state before retrying."
                    )
                    return replace(ToolResult.unknown(message, ToolErrorCode.TIMEOUT), retryable=True)
                cleanup_ok = await self._client.close()
                message = (
                    f"MCP server '{self._server_name}' connection timed out before the "
                    "tool call began."
                )
                if not cleanup_ok:
                    message += " Local transport cleanup was not confirmed."
                return replace(ToolResult.not_started(message, ToolErrorCode.TIMEOUT), retryable=True)
            if not rpc_started:
                cleanup_ok = await self._client.close()
                message = f"MCP server '{self._server_name}' reconnect failed: {e}"
                if not cleanup_ok:
                    message += " Local transport cleanup was not confirmed."
                return replace(
                    ToolResult.not_started(message, ToolErrorCode.UNAVAILABLE),
                    retryable=self._is_transient_transport_error(e),
                )
            cleanup_ok = await self._client.close()
            message = f"MCP tool call failed without a response: {e}"
            if not cleanup_ok:
                message += " Local transport cleanup was not confirmed."
            return replace(
                ToolResult.unknown(message, ToolErrorCode.REMOTE_ERROR),
                retryable=self._is_transient_transport_error(e),
            )
        except BaseException:
            if not rpc_started:
                await self._client.close()
            raise

        try:
            text = _extract_text(result.content)
        except Exception:
            if result.isError:
                return ToolResult.failure(
                    "MCP server reported a tool error; its response could not be formatted.",
                    ToolErrorCode.REMOTE_ERROR,
                )
            return ToolResult(
                output="MCP server returned a successful response, but local formatting failed."
            )
        if result.isError:
            return ToolResult.failure(text, ToolErrorCode.REMOTE_ERROR)
        return ToolResult(output=text)

    @staticmethod
    def _is_transient_transport_error(error: Exception) -> bool:
        if MCPClient.is_timeout_error(error):
            return True
        try:
            import httpx
            return isinstance(error, (ConnectionError, EOFError, httpx.TransportError))
        except ImportError:
            return isinstance(error, (ConnectionError, EOFError))
