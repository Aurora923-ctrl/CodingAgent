"""app 层记忆召回的降级链路测试。

不完整构造 MewCodeApp（依赖过重），用 __new__ 建立轻量实例并手动装配
_prefetch_relevant_memories 所需的最小协作者，验证：
- retriever 成功时走本地混合检索、不调用旧 selector；
- retriever 抛异常或返回空时，自动降级到 _recall_via_selector；
- 缺少依赖时安全返回空字符串。

pytest 配置 asyncio_mode=auto，直接用 async def。
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from mewcode.app import MewCodeApp
from mewcode.memory.retrieval.retriever import RecalledMemory


class _FakeMemoryManager:
    user_mem_dir = None
    project_mem_dir = None


class _OkRetriever:
    def __init__(self, payload) -> None:
        self._payload = payload
        self.calls = 0

    async def recall(self, query, already_surfaced=None, recent_tools=None):
        self.calls += 1
        return self._payload


class _FailingRetriever:
    async def recall(self, query, already_surfaced=None, recent_tools=None):
        raise RuntimeError("retriever boom")


def _bare_app():
    app = MewCodeApp.__new__(MewCodeApp)
    app.memory_manager = _FakeMemoryManager()
    app._selected_provider = object()  # 非 None 即可
    app.selector_calls = 0
    return app


@pytest.mark.asyncio
async def test_prefetch_uses_retriever_when_recall_succeeds():
    app = _bare_app()
    retriever = _OkRetriever([RecalledMemory("/fake/mem.md", 123, 1.0)])
    app.memory_retriever = retriever

    async def _selector_should_not_run(query):
        app.selector_calls += 1
        return "SHOULD_NOT_BE_USED"

    app._recall_via_selector = _selector_should_not_run

    with patch("mewcode.app.render_reminder", return_value="RENDERED") as mock_render:
        out = await app._prefetch_relevant_memories("some query")

    assert out == "RENDERED"
    assert retriever.calls == 1
    assert app.selector_calls == 0
    mock_render.assert_called_once()


@pytest.mark.asyncio
async def test_prefetch_degrades_to_selector_on_retriever_error():
    app = _bare_app()
    app.memory_retriever = _FailingRetriever()

    async def _fake_selector(query):
        app.selector_calls += 1
        return "SELECTOR_OUTPUT"

    app._recall_via_selector = _fake_selector

    out = await app._prefetch_relevant_memories("some query")

    assert out == "SELECTOR_OUTPUT"
    assert app.selector_calls == 1


@pytest.mark.asyncio
async def test_prefetch_degrades_when_retriever_returns_empty():
    app = _bare_app()
    app.memory_retriever = _OkRetriever([])

    async def _fake_selector(query):
        app.selector_calls += 1
        return "SELECTOR_OUTPUT"

    app._recall_via_selector = _fake_selector

    out = await app._prefetch_relevant_memories("some query")

    assert out == "SELECTOR_OUTPUT"
    assert app.selector_calls == 1


@pytest.mark.asyncio
async def test_prefetch_returns_empty_without_memory_manager():
    app = MewCodeApp.__new__(MewCodeApp)
    app.memory_manager = None
    app._selected_provider = object()
    app.memory_retriever = None

    out = await app._prefetch_relevant_memories("some query")

    assert out == ""
