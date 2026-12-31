"""Agent 长期记忆的本地混合检索子包。

定位：这是 MewCode 长期记忆系统的"召回"实现，而非通用知识库 RAG。
默认采用嵌入式 LanceDB（向量 + BM25 FTS + RRF）+ 本地 ONNX embedding，
全程可离线、无独立服务；依赖缺失或未就绪时由上层降级到旧 LLM selector。

模块规划（随里程碑逐步落地）：
    embedding.py  EmbeddingProvider 抽象与 fastembed/api 实现、懒加载、warmup
    store.py      LanceDB 连接、建表、upsert/delete、hybrid、optimize
    sync.py       文件系统与索引的轻量对账、增量同步与后台全量建索引
    search.py     冷启动、两路召回、RRF、代码元数据过滤、top-k
    retriever.py  统一入口 MemoryRetriever、就绪检查与降级
"""

from __future__ import annotations


def lancedb_available() -> bool:
    """检测 LanceDB 是否可导入（native 库缺失/未安装时返回 False）。"""
    try:
        import lancedb  # noqa: F401
    except Exception:
        return False
    return True


def fastembed_available() -> bool:
    """检测 fastembed 是否可导入。"""
    try:
        import fastembed  # noqa: F401
    except Exception:
        return False
    return True


def hybrid_available() -> bool:
    """本地混合检索的两个核心依赖是否都就绪。"""
    return lancedb_available() and fastembed_available()
