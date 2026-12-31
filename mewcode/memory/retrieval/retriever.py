"""记忆召回统一入口。

根据配置装配 embedding / store / sync / search，对外暴露 recall()。
依赖缺失、未就绪或检索异常时抛出 RetrieverUnavailable，由上层降级到旧
LLM selector，保证召回永远不会阻塞主对话。
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from . import hybrid_available
from .embedding import (
    ApiEmbeddingProvider,
    EmbeddingProvider,
    FastEmbedProvider,
)
from .search import MemorySearcher
from .store import LanceStore
from .sync import MemorySync


class RetrieverUnavailable(RuntimeError):
    """混合检索不可用，上层应降级到旧 LLM selector。"""


# 首次后台建索引未就绪时，recall 最多等待的秒数，超时即降级
READY_WAIT_TIMEOUT = 8.0


@dataclass
class RecalledMemory:
    """兼容现有 render_reminder 的最小结构（path + mtime）。"""
    path: str
    mtime_ms: int
    score: float = 0.0


class MemoryRetriever:
    """长期记忆混合检索器。"""

    def __init__(self, config, project_root: str,
                 index_uri: str | None = None) -> None:
        self._config = config
        self._project_root = project_root
        self._available_cache: bool | None = None
        self._boot_task: asyncio.Task | None = None

        if not self.available:
            return

        self._embedder = self._build_embedder()
        index_path = index_uri or str(
            Path.home() / ".mewcode" / "memory_index.lance"
        )
        self._store = LanceStore(
            index_path, dim=self._embedder.dim, rrf_k=config.rrf_k
        )
        user_dir = Path.home() / ".mewcode" / "memory"
        project_dir = Path(project_root) / ".mewcode" / "memory"
        self._sync = MemorySync(
            self._store, self._embedder, user_dir, project_dir,
            project_root,
            cold_start_threshold=config.cold_start_threshold,
            optimize_after_sync=config.optimize_after_sync,
        )
        self._searcher = MemorySearcher(
            self._store, self._embedder, self._sync.project_key,
            top_k=config.top_k, code_aware=config.code_aware,
        )

    # -- 就绪状态 -----------------------------------------------------------

    @property
    def available(self) -> bool:
        if self._available_cache is None:
            self._available_cache = (
                self._config.enabled
                and self._config.backend == "memory"
                and hybrid_available()
            )
        return self._available_cache

    @property
    def background_booting(self) -> bool:
        return self._boot_task is not None and not self._boot_task.done()

    # -- 生命周期 -----------------------------------------------------------

    async def start(self) -> None:
        """后台对账 + 预热，不阻塞启动流程。"""
        if not self.available:
            return
        self._boot_task = asyncio.create_task(self._boot())

    async def _boot(self) -> None:
        try:
            await self._sync.reconcile()
            # 首次同步若转后台，等待其完成，保证 boot 结束即索引就绪
            await self._sync.wait_background()
            if not self._sync.last_result().cold_start:
                await self._embedder.warmup()
        except Exception:
            # 启动失败不致命，recall 时会按未就绪降级
            pass

    # -- 召回 ---------------------------------------------------------------

    async def recall(self, query: str,
                     already_surfaced: set[str] | None = None,
                     recent_tools: list[str] | None = None
                     ) -> list[RecalledMemory]:
        if not self.available:
            raise RetrieverUnavailable("hybrid retrieval disabled")

        # 会话内对账：保持索引与文件系统同步（少量变化内联，大批量转后台），
        # 使 consolidation/手动增删改在本次召回即生效，避免悬空或陈旧记录
        try:
            await self._sync.reconcile()
        except Exception:
            # 对账失败不致命，继续用现有索引检索
            pass

        # 双保险：首次/大批量后台索引未就绪时有界等待，超时即降级，避免命中空表
        if self._sync.background_running:
            try:
                await asyncio.wait_for(
                    self._sync.wait_background(), READY_WAIT_TIMEOUT
                )
            except asyncio.TimeoutError as exc:
                raise RetrieverUnavailable("index still building") from exc

        discovered = self._sync.discover()

        # 冷启动：记忆少于阈值，全量注入，不走向量
        if len(discovered) < self._config.cold_start_threshold:
            surfaced = already_surfaced or set()
            return [
                RecalledMemory(d.file_path, d.mtime_ms, 1.0)
                for d in discovered
                if d.file_path not in surfaced
            ]

        if not self._embedder.ready:
            raise RetrieverUnavailable("embedding model not warmed up")

        try:
            results = await self._searcher.search(
                query, already_surfaced=already_surfaced,
                recent_tools=recent_tools,
            )
        except Exception as exc:
            raise RetrieverUnavailable(str(exc)) from exc

        return [
            RecalledMemory(r.file_path, r.mtime_ms, r.score)
            for r in results
        ]

    # -- 装配 ---------------------------------------------------------------

    def _build_embedder(self) -> EmbeddingProvider:
        emb_cfg = self._config.embedding
        if emb_cfg.provider == "api":
            base_url = os.environ.get("EMBEDDING_BASE_URL", "")
            api_key = os.environ.get("EMBEDDING_API_KEY", "")
            if not base_url:
                # 未配置 API 凭证时回退本地，避免硬失败
                return FastEmbedProvider(emb_cfg.model)
            return ApiEmbeddingProvider(
                emb_cfg.model, base_url, api_key
            )
        return FastEmbedProvider(emb_cfg.model)
