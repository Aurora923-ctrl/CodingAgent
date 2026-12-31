"""检索编排：hybrid 主路 + 代码感知补充 + 新鲜度加权。

不做 cross-encoder 精排（与 MewHelp 差异化），融合依赖 LanceDB 内置 RRF，
本模块在其结果之上做：标识符精确命中 boost、时间新鲜度衰减、合并去重与 top-k。
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass

from .embedding import EmbeddingProvider
from .store import LanceStore
from .sync import extract_symbols

# 含警告/已知坑信号的关键词，recent_tools 软过滤时保留这些记忆
_WARNING_RE = re.compile(
    r"warning|gotcha|caveat|注意|坑|警告|错误|避免|不要|bug|issue|error",
    re.IGNORECASE,
)


@dataclass
class RetrievedMemory:
    """单条召回结果。"""
    rec_id: str
    file_path: str
    filename: str
    scope: str
    mtime_ms: int
    score: float


class MemorySearcher:
    """对 LanceStore 执行多路召回与融合排序。"""

    def __init__(self, store: LanceStore, embedder: EmbeddingProvider,
                 project_key: str, top_k: int = 5,
                 code_aware: bool = True,
                 freshness_half_life_days: float = 30.0,
                 freshness_floor: float = 0.6,
                 code_boost: float = 0.15) -> None:
        self._store = store
        self._embedder = embedder
        self._project_key = project_key
        self._top_k = top_k
        self._code_aware = code_aware
        self._half_life = freshness_half_life_days
        self._floor = freshness_floor
        self._code_boost = code_boost

    def _scope_filter(self) -> str:
        """只检索用户级或当前项目的记忆。"""
        return f"scope = 'user' OR project_key = '{self._project_key}'"

    async def search(self, query: str,
                     already_surfaced: set[str] | None = None,
                     recent_tools: list[str] | None = None
                     ) -> list[RetrievedMemory]:
        where = self._scope_filter()
        query_vec = await self._embedder.embed_one(query)

        # 主路：向量 + BM25 经 RRF 融合，多取一些供融合
        hybrid_rows = await self._store.hybrid_search(
            query_vec, query, where, self._top_k * 2
        )

        candidates: dict[str, dict] = {}
        max_score = max(
            (float(r.get("_relevance_score", 0.0)) for r in hybrid_rows),
            default=1.0,
        ) or 1.0
        for r in hybrid_rows:
            candidates[r["id"]] = {
                "row": r,
                "base": float(r.get("_relevance_score", 0.0)) / max_score,
                "code": False,
            }

        # 代码感知：query 中的精确标识符单独 BM25 召回
        if self._code_aware:
            idents = [t for t in extract_symbols(query).split() if t]
            for ident in idents[:3]:
                hits = await self._store.fts_search(
                    ident, where, self._top_k
                )
                for hit in hits:
                    cid = hit["id"]
                    if cid in candidates:
                        candidates[cid]["code"] = True
                    else:
                        candidates[cid] = {
                            "row": hit, "base": 0.3, "code": True
                        }

        # 新鲜度加权 + 排序
        now_ms = int(time.time() * 1000)
        ranked: list[tuple[float, dict]] = []
        for cid, c in candidates.items():
            score = c["base"]
            if c["code"]:
                score += self._code_boost
            score *= self._freshness_weight(
                c["row"].get("mtime_ms", now_ms), now_ms
            )
            ranked.append((score, c["row"]))
        ranked.sort(key=lambda x: x[0], reverse=True)

        # 结果层过滤：recent_tools 软过滤文档类记忆，already_surfaced 去重
        surfaced = already_surfaced or set()
        filtered: list[tuple[float, dict]] = []
        for score, row in ranked:
            if row.get("file_path") in surfaced:
                continue
            if recent_tools and self._is_plain_tool_doc(row):
                continue
            filtered.append((score, row))

        return [
            RetrievedMemory(
                rec_id=row["id"],
                file_path=row["file_path"],
                filename=row["filename"],
                scope=row["scope"],
                mtime_ms=int(row.get("mtime_ms", 0)),
                score=round(score, 4),
            )
            for score, row in filtered[:self._top_k]
        ]

    def _is_plain_tool_doc(self, row: dict) -> bool:
        """recent_tools 非空时，过滤纯工具用法文档（reference 且无警告信号）。"""
        if row.get("mem_type") != "reference":
            return False
        return _WARNING_RE.search(row.get("text", "")) is None

    def _freshness_weight(self, mtime_ms: int, now_ms: int) -> float:
        """指数衰减，半衰期越久越平缓，并设下限避免老记忆被过度惩罚。"""
        age_days = max(0.0, (now_ms - mtime_ms) / 86_400_000)
        weight = math.exp(
            -math.log(2) * age_days / max(self._half_life, 1e-6)
        )
        return max(self._floor, weight)
