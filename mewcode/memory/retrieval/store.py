"""LanceDB 嵌入式存储层。

单表 memories，向量列 + 文本列（FTS/BM25），全部为同步 API，
通过 asyncio.to_thread 包装以避免阻塞事件循环。
"""

from __future__ import annotations

import asyncio

import numpy as np
import pyarrow as pa

from lancedb.index import FTS
from lancedb.rerankers import RRFReranker

TABLE_NAME = "memories"
FTS_INDEX_NAME = "text_idx"

# 除向量外的全部标量字段（顺序即表结构顺序）
_SCALAR_FIELDS: list[tuple[str, pa.DataType]] = [
    ("id", pa.string()),
    ("project_key", pa.string()),
    ("file_path", pa.string()),
    ("filename", pa.string()),
    ("scope", pa.string()),
    ("mem_type", pa.string()),
    ("name", pa.string()),
    ("description", pa.string()),
    ("text", pa.string()),
    ("symbols", pa.string()),
    ("content_hash", pa.string()),
    ("mtime_ms", pa.int64()),
]


def build_schema(dim: int) -> pa.Schema:
    """构建表结构：标量字段 + 固定长度向量列。"""
    fields = [pa.field(name, dtype) for name, dtype in _SCALAR_FIELDS]
    fields.append(pa.field("vector", pa.list_(pa.float32(), dim)))
    return pa.schema(fields)


class LanceStore:
    """LanceDB 表的异步友好封装。"""

    def __init__(self, uri: str, dim: int, rrf_k: int = 60,
                 table_name: str = TABLE_NAME) -> None:
        self._uri = uri
        self._dim = dim
        self._rrf_k = rrf_k
        self._table_name = table_name
        self._db = None
        self._table = None

    # -- 生命周期 -----------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self._table is not None

    async def ensure_table(self) -> None:
        """确保库、表、FTS 索引就绪；幂等，可重复调用。"""
        await asyncio.to_thread(self._ensure_table_sync)

    def _ensure_table_sync(self) -> None:
        import lancedb

        self._db = lancedb.connect(self._uri)
        existing = self._table_name in self._db.list_tables()
        if existing:
            self._table = self._db.open_table(self._table_name)
            # 维度不兼容（通常是切换了 embedding 模型）：删表重建，
            # 避免后续 merge_insert 因 schema 冲突硬失败
            if self._vector_dim() != self._dim:
                self._db.drop_table(self._table_name)
                self._table = self._db.create_table(
                    self._table_name, schema=build_schema(self._dim)
                )
        else:
            self._table = self._db.create_table(
                self._table_name, schema=build_schema(self._dim)
            )
        if not self._has_fts():
            self._table.create_index(
                "text", config=FTS(base_tokenizer="icu")
            )

    def _vector_dim(self) -> int:
        """读取现有表向量列维度；无法读取时返回 -1 触发重建。"""
        try:
            return int(self._table.schema.field("vector").type.list_size)
        except Exception:
            return -1

    def _has_fts(self) -> bool:
        try:
            for cfg in self._table.list_indices():
                if getattr(cfg, "index_type", None) == "FTS":
                    return True
        except Exception:
            return False
        return False

    # -- 写入 ---------------------------------------------------------------

    async def upsert_rows(self, rows: list[dict]) -> None:
        """按主键 id 合并插入（存在则更新，不存在则插入）。"""
        if not rows:
            return
        await asyncio.to_thread(self._upsert_sync, rows)

    def _upsert_sync(self, rows: list[dict]) -> None:
        prepared = [self._prepare_row(r) for r in rows]
        (self._table.merge_insert(on="id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(prepared))

    async def delete_where(self, where: str) -> None:
        """按 SQL 条件删除（例如 id = '...' 或 project_key = '...'）。"""
        await asyncio.to_thread(self._table.delete, where)

    # -- 检索 ---------------------------------------------------------------

    async def vector_search(self, query_vec: np.ndarray, where: str | None,
                            k: int) -> list[dict]:
        return await asyncio.to_thread(
            self._vector_search_sync, query_vec, where, k
        )

    def _vector_search_sync(self, qv, where, k):
        builder = self._table.search(np.asarray(qv, dtype=np.float32))
        if where:
            builder = builder.where(where)
        return builder.limit(k).to_list()

    async def fts_search(self, query_text: str, where: str | None,
                         k: int) -> list[dict]:
        return await asyncio.to_thread(
            self._fts_search_sync, query_text, where, k
        )

    def _fts_search_sync(self, qt, where, k):
        builder = self._table.search(qt, query_type="fts")
        if where:
            builder = builder.where(where)
        return builder.limit(k).to_list()

    async def hybrid_search(self, query_vec: np.ndarray, query_text: str,
                            where: str | None, k: int) -> list[dict]:
        """向量 + 全文（BM25）经 RRF 融合，返回带 _relevance_score 的行。"""
        return await asyncio.to_thread(
            self._hybrid_search_sync, query_vec, query_text, where, k
        )

    def _hybrid_search_sync(self, qv, qt, where, k):
        builder = (
            self._table.search(query_type="hybrid")
            .vector(np.asarray(qv, dtype=np.float32))
            .text(qt)
            .rerank(RRFReranker(K=self._rrf_k))
        )
        if where:
            builder = builder.where(where)
        return builder.limit(k).to_list()

    # -- 维护 ---------------------------------------------------------------

    async def count(self) -> int:
        return await asyncio.to_thread(self._table.count_rows)

    async def all_ids(self) -> list[str]:
        def _read():
            return self._table.search().select(["id"]).to_list()
        rows = await asyncio.to_thread(_read)
        return [r["id"] for r in rows]

    async def all_meta(self) -> list[dict]:
        """读取全部记录的对账元数据（id/content_hash/mtime_ms/project_key）。"""
        def _read():
            return (
                self._table.search()
                .select(["id", "content_hash", "mtime_ms", "project_key"])
                .to_list()
            )
        return await asyncio.to_thread(_read)

    async def optimize(self) -> None:
        """合并碎片、清理旧版本，控制索引体积。"""
        await asyncio.to_thread(self._table.optimize)

    # -- 内部 ---------------------------------------------------------------

    def _prepare_row(self, row: dict) -> dict:
        """补齐缺失标量字段并规范向量类型，保证满足表结构。"""
        out = {}
        for name, dtype in _SCALAR_FIELDS:
            value = row.get(name)
            if value is None:
                value = 0 if pa.types.is_integer(dtype) else ""
            out[name] = value
        vec = np.asarray(row["vector"], dtype=np.float32)
        out["vector"] = vec
        return out
