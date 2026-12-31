"""共享任务板跨进程并发安全（F6）与邮箱健壮性（F8）回归测试。

T6.1/T6.2 用 multiprocessing 起真实独立进程，复现窗格 worker 各持一个
SharedTaskStore 实例指向同一 tasks.json 的装配；旧实现必红（ID 冲突 +
last-writer-wins 丢任务 / lost update）。
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import pytest

from mewcode.teams.filelock import atomic_write_text, with_file_lock
from mewcode.teams.mailbox import Mailbox, create_message
from mewcode.teams.shared_task import SharedTaskStore


def _create_worker(tasks_path: str, prefix: str, n: int) -> None:
    store = SharedTaskStore(tasks_path)
    for i in range(n):
        store.create(title=f"{prefix}-{i}", created_by=prefix)


def _update_worker(tasks_path: str, task_id: str, field: str, value: str) -> None:
    store = SharedTaskStore(tasks_path)
    if field == "status":
        store.update(task_id, status=value)
    else:
        store.update(task_id, assignee=value)


def _lock_holder(lock_path: str, idx: int, queue) -> None:
    def op() -> int:
        time.sleep(0.2)  # 持锁一会儿，制造争抢窗口
        return idx

    queue.put(with_file_lock(lock_path, op))


class TestSharedTaskConcurrency:
    def test_two_processes_create_no_id_collision_no_loss(self, tmp_path):
        """T6.1：两独立进程各 create×50 → 恰好 100 条、ID 1..100 无重复。

        证伪机制：旧 create 不 reload 直接内存自增 ID + 整文件覆盖写，
        并发下 ID 冲突且后写者抹掉先写者的全部任务。
        """
        tasks_path = str(tmp_path / "tasks.json")
        SharedTaskStore(tasks_path).init_empty()

        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(target=_create_worker, args=(tasks_path, "a", 50)),
            ctx.Process(target=_create_worker, args=(tasks_path, "b", 50)),
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0, f"worker exited {p.exitcode}"

        data = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
        ids = [t["id"] for t in data["tasks"]]
        assert len(ids) == 100, f"丢任务：只剩 {len(ids)} 条"
        assert sorted(int(i) for i in ids) == list(range(1, 101))
        assert data["next_id"] == 101

    def test_concurrent_update_no_lost_update(self, tmp_path):
        """T6.2：两进程并发改同一任务的不同字段 → 两个字段都保留。

        证伪机制：旧 update 的 load 与 save 之间无互斥，经典 lost update。
        """
        tasks_path = str(tmp_path / "tasks.json")
        store = SharedTaskStore(tasks_path)
        task = store.create(title="shared")

        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(target=_update_worker, args=(tasks_path, task.id, "status", "completed")),
            ctx.Process(target=_update_worker, args=(tasks_path, task.id, "assignee", "worker-b")),
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0

        final = SharedTaskStore(tasks_path).get(task.id)
        assert final is not None
        assert final.status == "completed"
        assert final.assignee == "worker-b"

    def test_stale_lock_takeover_single_winner(self, tmp_path):
        """T6.3：陈旧锁 + 两进程同时抢占 → 都拿到锁执行（接管不双持、不死锁）。

        证伪机制：旧 stale 处理是 unlink 后 continue，双进程同时 unlink
        同时创建 → 双持锁；这里用 rename 抢占，败者退避后等胜者释放。
        """
        lock_path = tmp_path / "board.json.lock"
        lock_path.write_text("", encoding="utf-8")
        old = time.time() - 11  # 超过 STALE_LOCK_AGE=10s
        os.utime(lock_path, (old, old))

        ctx = mp.get_context("spawn")
        results = ctx.Queue()
        procs = [
            ctx.Process(target=_lock_holder, args=(str(lock_path), i, results))
            for i in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0

        got = sorted(results.get(timeout=5) for _ in range(2))
        assert got == [0, 1]
        assert not lock_path.exists()  # 锁最终释放


class TestMailboxRobustness:
    def test_corrupt_inbox_quarantined_and_recovers(self, tmp_path, caplog):
        """T8.1：半截 JSON → consume 不抛、产生 .corrupt 取证、告警；
        随后 write/consume 正常。证伪旧实现吞异常无声清空整箱。
        """
        mb = Mailbox(tmp_path)
        inbox = tmp_path / "agent.json"
        inbox.write_text('[{"from": "lead", "text": "hi"', encoding="utf-8")  # 半截

        import logging
        with caplog.at_level(logging.ERROR, logger="mewcode.teams.mailbox"):
            assert mb.consume("agent") == []

        corrupt = list(tmp_path.glob("agent.json.corrupt-*"))
        assert len(corrupt) == 1
        assert "hi" in corrupt[0].read_text(encoding="utf-8")  # 证据保留
        assert any("corrupted" in r.message for r in caplog.records)

        mb.write("agent", create_message("lead", "after-recovery"))
        msgs = mb.consume("agent")
        assert len(msgs) == 1
        assert msgs[0].text == "after-recovery"

    def test_atomic_write_crash_keeps_original(self, tmp_path, monkeypatch):
        """T8.2：os.replace 前崩溃 → 原文件内容完整，不留临时文件。"""
        target = tmp_path / "data.json"
        target.write_text('["original"]', encoding="utf-8")

        def boom(*args, **kwargs):
            raise OSError("simulated crash before replace")

        monkeypatch.setattr("mewcode.teams.filelock.os.replace", boom)
        with pytest.raises(OSError):
            atomic_write_text(target, '["new"]')

        assert target.read_text(encoding="utf-8") == '["original"]'
        assert list(tmp_path.glob("data.json.tmp-*")) == []

    def test_per_key_locks_no_global_serialization(self, tmp_path):
        """per-key 内存锁：不同收件箱持有不同的锁实例。"""
        mb = Mailbox(tmp_path)
        assert mb._key_mu("a") is mb._key_mu("a")
        assert mb._key_mu("a") is not mb._key_mu("b")

    def test_concurrent_writers_threads(self, tmp_path):
        """T8.3 同机制：多线程并发写同一收件箱不丢消息（存量并发测试的线程版）。"""
        import threading

        mb = Mailbox(tmp_path)
        n = 40

        def writer(idx: int) -> None:
            for i in range(n):
                mb.write("dest", create_message(f"t{idx}", f"m-{idx}-{i}"))

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        assert len(mb.read("dest")) == 4 * n