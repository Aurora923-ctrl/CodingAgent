"""跨进程文件锁与原子写（F6/F8 共用）。

锁机制：O_CREAT|O_EXCL 独占创建 + 指数退避抖动 + 陈旧锁 rename 抢占 + 超时抛错。
陈旧锁接管用 os.rename 而不是 unlink：rename 的原子性保证多个进程同时发现
陈旧锁时只有一个抢占成功（胜者删占位文件后重试，败者 OSError 继续退避），
消除"双方都 unlink 都创建"的双持锁竞态。
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")

# 等待文件锁的总时限（秒）。到点抛出异常交给调用方处理，不能悄悄把操作扔掉。
LOCK_ACQUIRE_TIMEOUT = 5.0
# 超过这个时长的锁文件视为持有者已经崩溃，可以强行接管。
STALE_LOCK_AGE = 10.0
# 退避上限，避免高并发下越退越久。
MAX_LOCK_BACKOFF = 0.08


def with_file_lock(
    lock_path: str | Path,
    fn: Callable[[], T],
    timeout: float = LOCK_ACQUIRE_TIMEOUT,
) -> T:
    """持锁执行 fn 并返回其结果；锁文件在 fn 结束（含异常）后释放。"""
    lock_file = Path(lock_path)
    lock_file.parent.mkdir(parents=True, exist_ok=True)

    deadline = time.monotonic() + timeout
    backoff = 0.005
    while True:
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            break
        except FileExistsError:
            # 锁被别人持有，先看它是不是已经陈旧到可以接管
            try:
                info = lock_file.stat()
                if time.time() - info.st_mtime > STALE_LOCK_AGE:
                    placeholder = lock_file.with_name(
                        f"{lock_file.name}.stale.{os.getpid()}.{random.randrange(1 << 32)}"
                    )
                    try:
                        os.rename(str(lock_file), str(placeholder))
                        # 抢占成功：清掉占位文件，回到循环重新创建锁
                        placeholder.unlink(missing_ok=True)
                        continue
                    except OSError:
                        # 别的进程先抢到了，继续退避等它释放
                        pass
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"file lock {lock_file.name}: 等待超过 {timeout}s，操作未执行"
                )
            time.sleep(backoff + random.uniform(0, backoff))
            backoff = min(backoff * 2, MAX_LOCK_BACKOFF)

    try:
        return fn()
    finally:
        lock_file.unlink(missing_ok=True)


def atomic_write_text(path: str | Path, data: str) -> None:
    """temp + os.replace 原子写：读者要么看到旧全文要么新全文，不会读到半截。

    写失败（含 replace 前崩溃）时原文件保持完整，临时文件被清理。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(
        f"{target.name}.tmp-{os.getpid()}-{random.randrange(1 << 32)}"
    )
    try:
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)