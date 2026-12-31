from __future__ import annotations

from pathlib import Path


class FileStateCache:
    """Tracks which files have been read, enforcing read-before-edit.

    Stores { absolute_path: mtime_ns } after each ReadFile call.
    EditFile and WriteFile check the cache before proceeding:
      - Gate 1: file must have been read (present in cache).
      - Gate 2: file must not have been modified since the read (mtime_ns matches).
    """

    def __init__(self) -> None:
        self._cache: dict[str, int] = {}
        # 记录已读入当前上下文的文件区间：(mtime_ns, offset, end_line)
        # 用于 ReadFile 对未变更大文件做去重，压缩后清空。
        self._read_ranges: dict[str, tuple[int, int, int]] = {}

    def record(self, path: str, mtime_ns: int) -> None:
        """Record a file's mtime after a successful read."""
        self._cache[path] = mtime_ns

    def record_read_range(
        self, path: str, mtime_ns: int, offset: int, end_line: int
    ) -> None:
        """记录本次已送入上下文的文件读取范围，用于未变更文件去重。"""
        self._cache[path] = mtime_ns
        prev = self._read_ranges.get(path)
        if prev is not None and prev[0] == mtime_ns:
            self._read_ranges[path] = (
                mtime_ns,
                min(prev[1], offset),
                max(prev[2], end_line),
            )
        else:
            self._read_ranges[path] = (mtime_ns, offset, end_line)

    def was_read_unchanged(
        self, path: str, mtime_ns: int, offset: int, end_line: int
    ) -> bool:
        """文件未修改且请求的 [offset, end_line) 区间已被本会话完整读过时返回 True。"""
        prev = self._read_ranges.get(path)
        if prev is None or prev[0] != mtime_ns:
            return False
        return prev[1] <= offset and prev[2] >= end_line

    def clear_read_ranges(self) -> None:
        """压缩清空上下文后调用，允许模型重新读取此前读过的文件。"""
        self._read_ranges.clear()

    def check(self, path: str) -> tuple[bool, str]:
        """Check whether the file is safe to edit/write.

        Returns (ok, error_message). If ok is True, error_message is empty.
        """
        cached_mtime_ns = self._cache.get(path)
        if cached_mtime_ns is None:
            return False, "Error: file has not been read yet. Read it first before editing."

        try:
            current_mtime_ns = Path(path).stat().st_mtime_ns
        except OSError:
            self._cache.pop(path, None)
            return False, "Error: file state could not be verified. Read it again before editing."

        if current_mtime_ns != cached_mtime_ns:
            return False, "Error: file has been modified since last read. Read it again before editing."

        return True, ""

    def update(self, path: str) -> None:
        """Update the cache entry after a successful edit/write."""
        self._read_ranges.pop(path, None)
        try:
            mtime_ns = Path(path).stat().st_mtime_ns
            self._cache[path] = mtime_ns
        except OSError:
            self._cache.pop(path, None)

    def invalidate(self, path: str) -> None:
        self._cache.pop(path, None)
        self._read_ranges.pop(path, None)
