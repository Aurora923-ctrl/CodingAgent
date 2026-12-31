"""Embedding providers。

默认 FastEmbedProvider：本地 ONNX（bge-small-zh，512 维），免 PyTorch、可离线，
模型懒加载且进程内单例，warmup 在后台执行，不阻塞事件循环。
可选 ApiEmbeddingProvider：调用 OpenAI 兼容的 /embeddings 接口。

注意：fastembed 返回的向量已做 L2 归一化（实测 norm=1），因此 cosine 与内积等价。
"""

from __future__ import annotations

import abc
import asyncio
import hashlib
from typing import Sequence

import numpy as np


class EmbeddingProvider(abc.ABC):
    """Embedding 提供方抽象，便于在本地模型与远程 API 间切换。"""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """提供方标识（含模型名），写入表元数据用于维度兼容性检查。"""

    @property
    @abc.abstractmethod
    def dim(self) -> int:
        """向量维度。"""

    @property
    @abc.abstractmethod
    def ready(self) -> bool:
        """模型/客户端是否已就绪。"""

    @abc.abstractmethod
    async def warmup(self) -> None:
        """后台预热（加载模型/建立连接），可重复调用、只初始化一次。"""

    @abc.abstractmethod
    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        """批量 embedding，返回与输入等长的 float32 向量列表。"""

    async def embed_one(self, text: str) -> np.ndarray:
        """单条 embedding 的便捷方法。"""
        result = await self.embed([text])
        return result[0]


class FastEmbedProvider(EmbeddingProvider):
    """基于 fastembed 的本地 ONNX embedding。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5",
                 cache_dir: str | None = None) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model = None          # 惰性加载的 TextEmbedding 实例
        self._dim: int | None = None
        self._init_lock = asyncio.Lock()
        self._vec_cache: dict[str, np.ndarray] = {}

    @property
    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    @property
    def dim(self) -> int:
        if self._dim is None:
            # 未加载前用模型名推断，避免触发实际加载
            self._dim = _infer_dim(self._model_name)
        return self._dim

    @property
    def ready(self) -> bool:
        return self._model is not None

    async def warmup(self) -> None:
        if self._model is not None:
            return
        async with self._init_lock:
            if self._model is not None:
                return
            self._model, self._dim = await asyncio.to_thread(
                _load_fastembed, self._model_name, self._cache_dir
            )

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        await self.warmup()

        # 命中缓存的直接复用，未命中的批量计算
        result: list[np.ndarray | None] = [None] * len(texts)
        pending_idx: list[int] = []
        pending_text: list[str] = []
        for i, t in enumerate(texts):
            key = _cache_key(t)
            cached = self._vec_cache.get(key)
            if cached is not None:
                result[i] = cached
            else:
                pending_idx.append(i)
                pending_text.append(t)

        if pending_text:
            vectors = await asyncio.to_thread(
                lambda: list(self._model.embed(pending_text))
            )
            for i, t, v in zip(pending_idx, pending_text, vectors):
                vec = np.asarray(v, dtype=np.float32)
                self._vec_cache[_cache_key(t)] = vec
                result[i] = vec

        return result  # type: ignore[return-value]


class ApiEmbeddingProvider(EmbeddingProvider):
    """OpenAI 兼容 /embeddings 接口的最小实现（可选后端）。"""

    def __init__(self, model_name: str, base_url: str, api_key: str,
                 dim: int | None = None) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._dim = dim
        self._client = None
        self._init_lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return f"api:{self._model_name}"

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = _infer_dim(self._model_name)
        return self._dim

    @property
    def ready(self) -> bool:
        return self._client is not None

    async def warmup(self) -> None:
        if self._client is not None:
            return
        async with self._init_lock:
            if self._client is not None:
                return
            import httpx
            self._client = httpx.AsyncClient(timeout=30.0)

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        await self.warmup()
        resp = await self._client.post(
            f"{self._base_url}/embeddings",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": self._model_name, "input": list(texts)},
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        # 接口按 index 返回，这里恢复成输入顺序
        ordered = sorted(data, key=lambda d: d["index"])
        return [np.asarray(d["embedding"], dtype=np.float32) for d in ordered]


# ---------------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------------

def _cache_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _load_fastembed(model_name: str, cache_dir: str | None):
    """在工作线程中加载模型，返回 (TextEmbedding, dim)。"""
    from fastembed import TextEmbedding

    kwargs = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    model = TextEmbedding(model_name=model_name, **kwargs)
    first = next(iter(model.embed(["dimension probe"])))
    return model, int(np.asarray(first).shape[0])


def _infer_dim(model_name: str) -> int:
    """不加载模型，按模型名推断维度；未知模型保守返回 0 并在加载后修正。"""
    name = model_name.lower()
    if "bge-small-zh" in name:
        return 512
    if "bge-small-en" in name:
        return 384
    if "bge-base" in name:
        return 768
    return 0
