"""长期记忆混合检索子包的单元/集成测试。

使用确定性 FakeEmbedder（不依赖 fastembed 模型下载），LanceDB 用临时目录，
FTS/hybrid 走真实 lancedb 能力；embedding 模型的端到端验证另见手动脚本。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from mewcode.config import MemoryRetrievalConfig
from mewcode.memory.retrieval.embedding import (
    EmbeddingProvider,
    _infer_dim,
)
from mewcode.memory.retrieval.retriever import (
    MemoryRetriever,
    RetrieverUnavailable,
)
from mewcode.memory.retrieval.search import MemorySearcher
from mewcode.memory.retrieval.store import LanceStore
from mewcode.memory.retrieval.sync import (
    MemorySync,
    extract_symbols,
    project_key_for,
)


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------

class FakeEmbedder(EmbeddingProvider):
    """确定性向量：基于文本 hash 生成，可离线、可重复。"""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim
        self._ready = False
        self.embed_batches = 0

    @property
    def name(self) -> str:
        return "fake:test"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def ready(self) -> bool:
        return self._ready

    async def warmup(self) -> None:
        self._ready = True

    async def embed(self, texts):
        self.embed_batches += 1
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> np.ndarray:
        seed = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        return rng.random(self._dim).astype(np.float32)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def write_md(directory: Path, name: str, body: str,
             mtype: str = "project", nested: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if nested:
        head = (f"---\nname: {name}\ndescription: d-{name}\nmetadata:\n"
                f"  type: {mtype}\n---\n\n")
    else:
        head = (f"---\nname: {name}\ndescription: d-{name}\n"
                f"type: {mtype}\n---\n\n")
    path = directory / f"{name}.md"
    path.write_text(head + body, encoding="utf-8")
    return path


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


# ---------------------------------------------------------------------------
# Embedding 纯函数
# ---------------------------------------------------------------------------

class TestEmbeddingHelpers:
    def test_infer_dim(self) -> None:
        assert _infer_dim("BAAI/bge-small-zh-v1.5") == 512
        assert _infer_dim("BAAI/bge-small-en-v1.5") == 384
        assert _infer_dim("BAAI/bge-base-zh") == 768
        assert _infer_dim("unknown-model") == 0


# ---------------------------------------------------------------------------
# LanceStore
# ---------------------------------------------------------------------------

class TestLanceStore:
    @pytest.mark.asyncio
    async def test_full_crud_and_fts(self, tmp_path, embedder) -> None:
        store = LanceStore(str(tmp_path / "idx"), embedder.dim)
        await store.ensure_table()
        assert store.ready

        vecs = await embedder.embed(["时区配置", "端口占用"])
        rows = [
            {"id": "id:0", "text": "APScheduler 时区配置",
             "vector": vecs[0], "mtime_ms": 1000},
            {"id": "id:1", "text": "端口占用处理",
             "vector": vecs[1], "mtime_ms": 2000},
        ]
        await store.upsert_rows(rows)
        assert await store.count() == 2

        # 重复 upsert 同 id 不增加行数
        await store.upsert_rows([rows[0]])
        assert await store.count() == 2

        # FTS 精确命中标识符
        hits = await store.fts_search("APScheduler", None, 1)
        assert hits and hits[0]["id"] == "id:0"

        # hybrid 可执行并返回结构
        h = await store.hybrid_search(vecs[0], "时区", None, 2)
        assert all("id" in r for r in h)

        # 元数据读取
        meta = await store.all_meta()
        assert {m["id"] for m in meta} == {"id:0", "id:1"}

        await store.delete_where("id = 'id:1'")
        assert await store.count() == 1

    @pytest.mark.asyncio
    async def test_prepare_row_fills_defaults(self, tmp_path, embedder) -> None:
        store = LanceStore(str(tmp_path / "idx"), embedder.dim)
        await store.ensure_table()
        vec = await embedder.embed_one("x")
        # 仅提供必填字段，其余应被补默认值
        await store.upsert_rows([{"id": "id:x", "vector": vec}])
        assert await store.count() == 1


# ---------------------------------------------------------------------------
# 符号提取（纯函数，确定性）
# ---------------------------------------------------------------------------

class TestSymbols:
    def test_extract(self) -> None:
        syms = extract_symbols(
            "用 `RedisStream`，见 config/settings.py，"
            "handleMessage 与 redis_client，普通词 config 不提取"
        )
        assert "RedisStream" in syms
        assert "config/settings.py" in syms
        assert "handleMessage" in syms
        assert "redis_client" in syms
        # 全小写普通词不提取
        assert " config " not in f" {syms} "

    def test_camel_case_uppercase_lead(self) -> None:
        # 大写开头的驼峰词也要识别
        assert "APScheduler" in extract_symbols("APScheduler 配置")


# ---------------------------------------------------------------------------
# MemorySync
# ---------------------------------------------------------------------------

class TestMemorySync:
    @pytest.mark.asyncio
    async def test_cold_start_skips_embedding(
        self, tmp_path, embedder
    ) -> None:
        pdir = tmp_path / "proj" / ".mewcode" / "memory"
        write_md(pdir, "a", "时区配置")
        store = LanceStore(str(tmp_path / "idx"), embedder.dim)
        sync = MemorySync(store, embedder, None, pdir,
                          tmp_path / "proj", cold_start_threshold=15)
        result = await sync.reconcile()
        assert result.cold_start
        assert not embedder.ready
        assert await store.count() == 0

    @pytest.mark.asyncio
    async def test_full_sync_and_incremental(
        self, tmp_path, embedder
    ) -> None:
        proj = tmp_path / "proj"
        pdir = proj / ".mewcode" / "memory"
        write_md(pdir, "a", "时区配置")
        write_md(pdir, "b", "端口占用")
        store = LanceStore(str(tmp_path / "idx"), embedder.dim)
        sync = MemorySync(store, embedder, None, pdir, proj,
                          cold_start_threshold=2)
        r1 = await sync.reconcile()
        assert r1.inserted == 2
        assert await store.count() == 2

        # 增 / 改 / 删
        write_md(pdir, "c", "新增 Redis")
        (pdir / "a.md").write_text(
            (pdir / "a.md").read_text(encoding="utf-8") + " 更新",
            encoding="utf-8",
        )
        (pdir / "b.md").unlink()
        r2 = await sync.reconcile()
        assert r2.inserted == 1
        assert r2.updated == 1
        assert r2.deleted == 1
        assert await store.count() == 2

    @pytest.mark.asyncio
    async def test_large_batch_background(self, tmp_path, embedder) -> None:
        proj = tmp_path / "proj"
        pdir = proj / ".mewcode" / "memory"
        for i in range(12):
            write_md(pdir, f"f{i}", f"第{i}条")
        store = LanceStore(str(tmp_path / "idx"), embedder.dim)
        sync = MemorySync(store, embedder, None, pdir, proj,
                          cold_start_threshold=2)
        result = await sync.reconcile()
        assert result.background
        while sync.background_running:
            await asyncio_sleep(0.1)
        assert await store.count() == 12

    def test_project_key_stable(self, tmp_path) -> None:
        k1 = project_key_for(tmp_path)
        k2 = project_key_for(str(tmp_path))
        assert k1 == k2
        assert len(k1) == 16


# ---------------------------------------------------------------------------
# MemorySearcher
# ---------------------------------------------------------------------------

class TestSearcher:
    @pytest.mark.asyncio
    async def test_freshness_and_filters(self, tmp_path, embedder) -> None:
        proj = tmp_path / "proj"
        pdir = proj / ".mewcode" / "memory"
        write_md(pdir, "plain", "Redis 基础用法", mtype="reference")
        write_md(pdir, "warn", "Redis 注意坑：消息堆积", mtype="reference")
        write_md(pdir, "note", "项目时区", mtype="project")

        store = LanceStore(str(tmp_path / "idx"), embedder.dim)
        sync = MemorySync(store, embedder, None, pdir, proj,
                          cold_start_threshold=2)
        await sync.reconcile()
        await embedder.warmup()

        searcher = MemorySearcher(store, embedder, sync.project_key, top_k=5)
        base = await searcher.search("Redis")
        assert len(base) == 3

        # recent_tools 过滤纯文档，保留含警告与 project 类型
        soft = await searcher.search("Redis", recent_tools=["redis"])
        names = {Path(r.file_path).name for r in soft}
        assert "plain.md" not in names
        assert "warn.md" in names
        assert "note.md" in names

        # 新鲜度权重在合理区间
        w_fresh = searcher._freshness_weight(
            int(__import__("time").time() * 1000),
            int(__import__("time").time() * 1000),
        )
        assert 0.0 < w_fresh <= 1.0


# ---------------------------------------------------------------------------
# MemoryRetriever
# ---------------------------------------------------------------------------

class TestRetriever:
    def test_unavailable_when_selector_backend(self, tmp_path) -> None:
        cfg = MemoryRetrievalConfig(backend="llm_selector")
        r = MemoryRetriever(cfg, str(tmp_path / "proj"))
        assert not r.available

    @pytest.mark.asyncio
    async def test_cold_start_full_injection(self, tmp_path) -> None:
        home = tmp_path / "home"
        home.mkdir()
        proj = tmp_path / "proj"
        pdir = proj / ".mewcode" / "memory"
        write_md(pdir, "a", "时区配置")
        write_md(pdir, "b", "端口占用")

        with patch.object(Path, "home", classmethod(lambda cls: home)):
            cfg = MemoryRetrievalConfig(cold_start_threshold=15)
            r = MemoryRetriever(cfg, str(proj))
            await r.start()
            await r._boot_task
            out = await r.recall("任意问题")
            assert len(out) == 2
            assert all(Path(m.path).exists() for m in out)

    @pytest.mark.asyncio
    async def test_normal_recall_and_degrade(self, tmp_path) -> None:
        home = tmp_path / "home"
        home.mkdir()
        proj = tmp_path / "proj"
        pdir = proj / ".mewcode" / "memory"
        for i in range(3):
            write_md(pdir, f"f{i}", f"第{i}条记忆")

        with patch.object(Path, "home", classmethod(lambda cls: home)):
            cfg = MemoryRetrievalConfig(cold_start_threshold=2, top_k=2)
            r = MemoryRetriever(cfg, str(proj))
            assert r.available
            await r.start()
            await r._boot_task
            out = await r.recall("问题")
            assert len(out) <= 2

    @pytest.mark.asyncio
    async def test_disabled_raises(self, tmp_path) -> None:
        cfg = MemoryRetrievalConfig(enabled=False)
        r = MemoryRetriever(cfg, str(tmp_path / "proj"))
        with pytest.raises(RetrieverUnavailable):
            await r.recall("x")


# 异步等待辅助（pytest 配置了 asyncio_mode=auto，直接用 asyncio.sleep）
import asyncio

asyncio_sleep = asyncio.sleep
