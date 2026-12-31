"""记忆文件系统与向量索引的增量同步。

核心策略：
- 轻量 stat + content_hash 对账，只对真正变化的文件做 embedding；
- 少量变化内联即时同步，大批量（含首次全量）转后台任务，不阻塞启动；
- 冷启动（记忆总数低于阈值）不初始化 embedding 模型，由检索层直接全量注入。
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .embedding import EmbeddingProvider
from .store import LanceStore

ENTRYPOINT_NAME = "MEMORY.md"
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

# 反引号 code span、蛇形/驼峰标识符、带后缀的文件路径
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_PATH_RE = re.compile(r"[\w./-]+\.[A-Za-z]{1,8}\b")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

# 内联同步的变化条数上限；超过则转后台
_INLINE_CHANGE_LIMIT = 10


@dataclass
class SyncResult:
    """一次对账的结果统计。"""
    scanned: int = 0
    inserted: int = 0
    updated: int = 0
    deleted: int = 0
    cold_start: bool = False
    background: bool = False
    running: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.inserted or self.updated or self.deleted)


@dataclass
class _Discovered:
    """扫描到的单个记忆文件。"""
    rec_id: str
    file_path: str
    filename: str
    scope: str
    mem_type: str
    name: str
    description: str
    body: str
    symbols: str
    content_hash: str
    mtime_ms: int
    embed_text: str


def project_key_for(project_root: str | Path) -> str:
    """项目绝对路径的稳定短 hash，作为项目级隔离键。"""
    normalized = str(Path(project_root).resolve())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


class MemorySync:
    """文件系统 ↔ LanceDB 索引的对账器。"""

    def __init__(self, store: LanceStore, embedder: EmbeddingProvider,
                 user_mem_dir: Path, project_mem_dir: Path,
                 project_root: str | Path,
                 cold_start_threshold: int = 15,
                 optimize_after_sync: bool = True) -> None:
        self._store = store
        self._embedder = embedder
        self._user_mem_dir = Path(user_mem_dir) if user_mem_dir else None
        self._project_mem_dir = Path(project_mem_dir) if project_mem_dir else None
        self._project_key = project_key_for(project_root)
        self._cold_start_threshold = cold_start_threshold
        self._optimize_after_sync = optimize_after_sync
        self._bg_task: asyncio.Task | None = None
        self._last_result = SyncResult()

    @property
    def project_key(self) -> str:
        return self._project_key

    @property
    def background_running(self) -> bool:
        return self._bg_task is not None and not self._bg_task.done()

    async def wait_background(self) -> None:
        """等待后台同步任务完成；无后台任务时立即返回。"""
        if self._bg_task is not None:
            await self._bg_task

    def last_result(self) -> SyncResult:
        return self._last_result

    def discover(self):
        """公开的文件发现入口（不依赖 embedding），供冷启动全量注入。"""
        return self._discover_all()

    # -- 主入口 -------------------------------------------------------------

    async def reconcile(self) -> SyncResult:
        """对账并同步；大批量变化时启动后台任务并立即返回。"""
        if self.background_running:
            return SyncResult(running=True)

        await self._store.ensure_table()
        discovered = self._discover_all()
        indexed = {m["id"]: m for m in await self._store.all_meta()}

        to_upsert, to_delete = self._diff(discovered, indexed)

        result = SyncResult(scanned=len(discovered))
        result.updated = sum(1 for d in to_upsert if d.rec_id in indexed)
        result.inserted = len(to_upsert) - result.updated
        result.deleted = len(to_delete)

        # 冷启动：总量低于阈值且索引为空，不初始化模型，跳过向量构建
        if len(discovered) < self._cold_start_threshold and not indexed:
            result.cold_start = True
            self._last_result = result
            return result

        if not to_upsert and not to_delete:
            self._last_result = result
            return result

        change_count = len(to_upsert) + len(to_delete)
        if change_count > _INLINE_CHANGE_LIMIT:
            result.background = True
            self._bg_task = asyncio.create_task(
                self._apply(to_upsert, to_delete)
            )
            self._last_result = result
            return result

        await self._apply(to_upsert, to_delete)
        self._last_result = result
        return result

    async def full_rebuild(self) -> None:
        """全量重建：清空后重新发现并写入（后台可调用）。"""
        await self._store.ensure_table()
        discovered = self._discover_all()
        await self._store.delete_where(
            f"scope = 'user' OR project_key = '{self._project_key}'"
        )
        await self._apply(discovered, [])

    # -- 发现与差异 ---------------------------------------------------------

    def _discover_all(self) -> list[_Discovered]:
        out: list[_Discovered] = []
        if self._user_mem_dir is not None:
            out.extend(self._discover_dir(self._user_mem_dir, "user"))
        if self._project_mem_dir is not None:
            out.extend(self._discover_dir(self._project_mem_dir, "project"))
        return out

    def _discover_dir(self, mem_dir: Path, scope: str) -> list[_Discovered]:
        if not mem_dir.is_dir():
            return []
        result: list[_Discovered] = []
        for fp in mem_dir.rglob("*.md"):
            if not fp.is_file() or fp.name == ENTRYPOINT_NAME:
                continue
            try:
                stat = fp.stat()
                content = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            meta = _parse_frontmatter(content)
            body = _strip_frontmatter(content)
            rel = fp.relative_to(mem_dir).as_posix()
            rec_id = self._make_id(scope, rel)
            name = meta.get("name") or fp.stem
            desc = meta.get("description", "")
            symbols = extract_symbols(body)
            embed_text = "\n".join([name, desc, body]).strip()
            result.append(_Discovered(
                rec_id=rec_id,
                file_path=str(fp.resolve()),
                filename=rel,
                scope=scope,
                mem_type=meta.get("type", ""),
                name=name,
                description=desc,
                body=body,
                symbols=symbols,
                content_hash=hashlib.sha1(
                    content.encode("utf-8")
                ).hexdigest(),
                mtime_ms=int(stat.st_mtime * 1000),
                embed_text=embed_text,
            ))
        return result

    def _make_id(self, scope: str, rel: str) -> str:
        if scope == "user":
            return f"user:{rel}"
        return f"project:{self._project_key}:{rel}"

    def _diff(self, discovered: list[_Discovered],
              indexed: dict[str, dict]):
        present = {d.rec_id: d for d in discovered}
        to_upsert = [
            d for d in discovered
            if d.rec_id not in indexed
            or d.content_hash != indexed[d.rec_id].get("content_hash")
        ]
        to_delete = [
            rid for rid in indexed
            if rid not in present and self._in_scope(rid)
        ]
        return to_upsert, to_delete

    def _in_scope(self, rec_id: str) -> bool:
        """只对账本项目可见的记录：user 级或当前 project_key。"""
        if rec_id.startswith("user:"):
            return True
        return rec_id.startswith(f"project:{self._project_key}:")

    # -- 应用变更 -----------------------------------------------------------

    async def _apply(self, to_upsert: list[_Discovered],
                     to_delete: list[str]) -> None:
        if to_upsert:
            vectors = await self._embedder.embed(
                [d.embed_text for d in to_upsert]
            )
            rows = [
                self._to_row(d, vec)
                for d, vec in zip(to_upsert, vectors)
            ]
            await self._store.upsert_rows(rows)
        for rid in to_delete:
            await self._store.delete_where(f"id = '{rid}'")
        if self._optimize_after_sync and (to_upsert or to_delete):
            await self._store.optimize()

    def _to_row(self, d: _Discovered, vector) -> dict:
        return {
            "id": d.rec_id,
            "project_key": "global" if d.scope == "user" else self._project_key,
            "file_path": d.file_path,
            "filename": d.filename,
            "scope": d.scope,
            "mem_type": d.mem_type,
            "name": d.name,
            "description": d.description,
            "text": d.body,
            "symbols": d.symbols,
            "content_hash": d.content_hash,
            "mtime_ms": d.mtime_ms,
            "vector": vector,
        }


# ---------------------------------------------------------------------------
# 纯函数辅助
# ---------------------------------------------------------------------------

def _parse_frontmatter(content: str) -> dict[str, str]:
    """解析 frontmatter，兼容顶层 type 与嵌套 metadata.type 两种写法。"""
    m = _FRONTMATTER_RE.match(content)
    result = {"name": "", "description": "", "type": ""}
    if not m:
        return result
    in_metadata = False
    for line in m.group(1).split("\n"):
        if line.strip() == "metadata:":
            in_metadata = True
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            in_metadata = False
        colon = line.find(":")
        if colon < 0:
            continue
        key = line[:colon].strip()
        val = line[colon + 1:].strip().strip("\"'")
        if key == "name":
            result["name"] = val
        elif key == "description":
            result["description"] = val
        elif key == "type":
            if in_metadata or not result["type"]:
                result["type"] = val
    return result


def _strip_frontmatter(content: str) -> str:
    """去掉开头 frontmatter，返回正文。"""
    m = _FRONTMATTER_RE.match(content)
    if not m:
        return content
    return content[m.end():].lstrip("\n")


def extract_symbols(body: str) -> str:
    """最小符号提取：code span、文件路径、蛇形/驼峰标识符，去重后空格连接。"""
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        token = token.strip()
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)

    for span in _CODE_SPAN_RE.findall(body):
        _add(span)
    for path in _PATH_RE.findall(body):
        _add(path)
    for ident in _IDENT_RE.findall(body):
        # 保留含下划线，或同时含大小写（驼峰）的标识符，过滤全小写普通单词
        has_upper = re.search(r"[A-Z]", ident) is not None
        has_lower = re.search(r"[a-z]", ident) is not None
        if "_" in ident or (has_upper and has_lower):
            _add(ident)
    return " ".join(tokens)
