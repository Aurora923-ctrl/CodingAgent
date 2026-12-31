from __future__ import annotations

import math
import re
from typing import Any

from mewcode.tools.base import (
    MCP_CALL_TOOL_NAME,
    TOOL_SEARCH_TOOL_NAME,
    Tool,
)

_MAX_DEFERRED_RESULTS = 5
_LATIN_TOKEN = re.compile(r"[a-z0-9_]+")
_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CJK_STOP_TERMS = frozenset({
    "完成", "查看", "查找", "这个", "当前", "新建", "创建", "帮我", "一下", "失败", "运行",
})
_SEARCH_EXPANSIONS = {
    "pr": {"pull", "request"},
    "ci": {"actions", "workflow", "run", "check"},
    "讨论": {"discussion", "review", "comment", "comments"},
    "评论": {"comment", "comments"},
    "问题": {"issue", "bug"},
    "合并": {"merge"},
    "搜索": {"search"},
    "代码": {"code", "source"},
}


def _search_terms(text: str) -> set[str]:
    """Tokenize English identifiers/words and Chinese character bigrams."""
    normalized = text.lower()
    identifiers = _LATIN_TOKEN.findall(normalized)
    terms = set(identifiers)
    for identifier in identifiers:
        terms.update(part for part in identifier.split("_") if part)
    cjk = "".join(_CJK_CHAR.findall(normalized))
    if len(cjk) == 1:
        terms.add(cjk)
    else:
        terms.update(cjk[index:index + 2] for index in range(len(cjk) - 1))
    expanded = set(terms)
    for term in terms:
        expanded.update(_SEARCH_EXPANSIONS.get(term, ()))
    return expanded - _CJK_STOP_TERMS


def _bm25(query_terms: set[str], document: set[str], avg_length: float, count: int,
          document_frequency: dict[str, int]) -> float:
    """Small in-memory BM25 score for the short tool catalog."""
    if not query_terms or not document:
        return 0.0
    k1, b = 1.5, 0.75
    length = len(document)
    score = 0.0
    for term in query_terms & document:
        frequency = 1
        df = document_frequency.get(term, 0)
        idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
        denominator = frequency + k1 * (1 - b + b * length / max(avg_length, 1))
        score += idf * frequency * (k1 + 1) / denominator
    return score


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._disabled: set[str] = set()
        self._discovered: set[str] = set()
        # MCP 工具的加载方式，由 mcp.loading_strategy 在连上服务器后写入。
        # ToolSearch 靠它决定回什么、client 靠它决定要不要发 defer_loading。
        # 没有 MCP 时保持 eager，行为等同于不延迟。
        from mewcode.mcp.loading_strategy import McpLoadingMode

        self.mcp_loading_mode: McpLoadingMode = McpLoadingMode.EAGER

        # 检索和分发这两个工具要不要发给模型，由 apply_mode 在会话启动时算一次。
        # 不每轮按「当前还有没有延迟工具」现算：工具可能被运行时禁用，现算会让
        # tools[] 中途少一个，那就是一次数组变动，缓存前缀照样断。
        self.expose_tool_search: bool = False
        self.expose_mcp_call: bool = False

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def copy_runtime_state_from(self, source: ToolRegistry) -> None:
        """Copy registry metadata for an isolated derived registry."""
        names = set(self._tools)
        self._disabled = source._disabled & names
        self._discovered = source._discovered & names
        self.mcp_loading_mode = source.mcp_loading_mode
        self.expose_tool_search = source.expose_tool_search
        self.expose_mcp_call = source.expose_mcp_call

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)


    def is_enabled(self, name: str) -> bool:
        return name in self._tools and name not in self._disabled

    def enable(self, name: str) -> None:
        self._disabled.discard(name)


    def disable(self, name: str) -> None:
        if name in self._tools:
            self._disabled.add(name)

    def enable_all(self) -> None:
        self._disabled.clear()


    def mark_discovered(self, name: str) -> None:
        self._discovered.add(name)

    def is_discovered(self, name: str) -> bool:
        return name in self._discovered


    def get_deferred_tool_names(self) -> list[str]:
        return [
            name
            for name, tool in self._tools.items()
            if getattr(tool, "should_defer", False)
            and name not in self._discovered
            and name not in self._disabled
        ]

    def _eligible_deferred_tools(self) -> list[Tool]:
        return [
            tool for name, tool in self._tools.items()
            if getattr(tool, "should_defer", False) and self.is_enabled(name)
        ]

    def search_deferred(
        self, query: str, max_results: int, protocol: str = "anthropic"
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []
        eligible = self._eligible_deferred_tools()
        query_lower = query.lower()
        query_terms = _search_terms(query)
        documents: list[tuple[str, Tool, set[str], set[str]]] = []
        document_frequency: dict[str, int] = {}
        for tool in eligible:
            name = tool.name
            server = getattr(tool, "mcp_server_name", "")
            remote_name = getattr(tool, "mcp_tool_name", "")
            search_terms = getattr(tool, "search_terms", ()) or ()
            if isinstance(search_terms, str):
                search_terms = (search_terms,)
            name_text = f"{name} {server} {remote_name}"
            all_text = " ".join((name_text, tool.description or "", *search_terms))
            name_tokens = _search_terms(name_text)
            all_tokens = _search_terms(all_text)
            documents.append((name, tool, name_tokens, all_tokens))
            for term in all_tokens:
                document_frequency[term] = document_frequency.get(term, 0) + 1

        avg_length = sum(len(doc) for _, _, _, doc in documents) / max(len(documents), 1)
        scored: list[tuple[float, str, Tool]] = []
        for name, tool, name_tokens, all_tokens in documents:
            canonical = name.lower()
            server = str(getattr(tool, "mcp_server_name", "")).lower()
            remote_name = str(getattr(tool, "mcp_tool_name", "")).lower()
            exact = query_lower in {canonical, remote_name, f"{server}__{remote_name}"}
            name_match = bool(query_terms & name_tokens)
            score = (1000.0 if exact else 0.0)
            score += 10.0 * len(query_terms & name_tokens)
            score += _bm25(query_terms, all_tokens, avg_length, len(documents), document_frequency)
            if exact or name_match or score > 0:
                scored.append((score, name, tool))
        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        limit = min(max(int(max_results), 0), _MAX_DEFERRED_RESULTS)
        for _, _name, tool in scored[:limit]:
            base = tool.get_schema()
            if protocol in ("openai", "openai-compat"):
                results.append({
                    "type": "function",
                    "name": base["name"],
                    "description": base["description"],
                    "parameters": base["input_schema"],
                })
            else:
                results.append(base)
        return results

    def find_deferred_by_names(
        self, names: list[str], protocol: str = "anthropic"
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for name in names:
            tool = self._tools.get(name)
            if tool is None:
                continue
            if not getattr(tool, "should_defer", False):
                continue
            if not self.is_enabled(name):
                continue
            if len(results) >= _MAX_DEFERRED_RESULTS:
                break
            base = tool.get_schema()
            if protocol in ("openai", "openai-compat"):
                results.append({
                    "type": "function",
                    "name": base["name"],
                    "description": base["description"],
                    "parameters": base["input_schema"],
                })
            else:
                results.append(base)
        return results

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())


    def get_all_schemas(self, protocol: str = "anthropic") -> list[dict[str, Any]]:
        from mewcode.mcp.loading_strategy import McpLoadingMode

        # 官方端点走原生延迟：工具留在 tools[] 里但打上 defer_loading，由服务端
        # 决定给不给模型看。这样即使发现了新工具，tools 数组的字节也不变。
        # 其他端点只能把延迟工具整个藏起来，靠 mcp_call 兜。
        native = (
            self.mcp_loading_mode is McpLoadingMode.NATIVE
            and protocol == "anthropic"
        )
        schemas: list[dict[str, Any]] = []
        for name, tool in self._tools.items():
            if name in self._disabled:
                continue
            # 检索和分发只在用得上的模式里发。eager 下没有延迟工具可搜、也不需要
            # 分发，两个都发过去只是白占 token，还可能引诱模型去绕一圈。
            if name == TOOL_SEARCH_TOOL_NAME and not self.expose_tool_search:
                continue
            if name == MCP_CALL_TOOL_NAME and not self.expose_mcp_call:
                continue
            deferred = (
                getattr(tool, "should_defer", False) and name not in self._discovered
            )
            if deferred and not native:
                continue
            base = tool.get_schema()
            if protocol in ("openai", "openai-compat"):
                schemas.append({
                    "type": "function",
                    "name": base["name"],
                    "description": base["description"],
                    "parameters": base["input_schema"],
                })
            else:
                if deferred:
                    base = {**base, "defer_loading": True}
                schemas.append(base)
        return schemas


def create_default_registry(file_history: Any = None) -> ToolRegistry:
    from mewcode.tools.bash import Bash
    from mewcode.tools.edit_file import EditFile
    from mewcode.tools.file_state_cache import FileStateCache
    from mewcode.tools.glob import Glob
    from mewcode.tools.grep import Grep
    from mewcode.tools.read_file import ReadFile
    from mewcode.tools.write_file import WriteFile

    file_state_cache = FileStateCache()

    registry = ToolRegistry()
    registry.register(ReadFile(file_state_cache=file_state_cache))
    registry.register(WriteFile(file_history=file_history, file_state_cache=file_state_cache))
    registry.register(EditFile(file_history=file_history, file_state_cache=file_state_cache))
    registry.register(Bash())
    registry.register(Glob())
    registry.register(Grep())
    return registry
