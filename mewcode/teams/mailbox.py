from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mewcode.teams.filelock import (
    LOCK_ACQUIRE_TIMEOUT,
    MAX_LOCK_BACKOFF,
    STALE_LOCK_AGE,
    atomic_write_text,
    with_file_lock,
)

log = logging.getLogger(__name__)


@dataclass
class MailboxMessage:
    # from 是 Python 保留字，属性名用 from_agent，落盘时 JSON key 仍是 from
    from_agent: str
    text: str
    timestamp: str = ""
    read: bool = False
    # 结构化消息用这三个字段，普通文本消息留空
    type: str = "text"
    request_id: str = ""
    approve: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "from": self.from_agent,
            "text": self.text,
            "timestamp": self.timestamp,
            "read": self.read,
        }
        # 普通文本消息不写这三个字段，磁盘上只留必要的键
        if self.type and self.type != "text":
            d["type"] = self.type
        if self.request_id:
            d["requestId"] = self.request_id
        if self.approve is not None:
            d["approve"] = self.approve
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MailboxMessage:
        return cls(
            from_agent=data.get("from", ""),
            text=data.get("text", ""),
            timestamp=data.get("timestamp", ""),
            read=data.get("read", False),
            type=data.get("type", "text"),
            request_id=data.get("requestId", ""),
            approve=data.get("approve"),
        )


class Mailbox:
    """Single-file mailbox with file locking, one JSON array per agent.

    Each agent's inbox is stored as ``{agent_id}.json`` under *base_dir*.
    A companion ``.lock`` file is used for mutual exclusion.
    """

    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        # 同进程内的并发用 per-key 内存锁串行化：一个收件箱等文件锁时，
        # 不拖累同进程其他收件箱（旧实现全局单锁会串行阻塞所有键最长 5s）。
        # 文件锁只负责隔离独立进程的 teammate。
        self._mus: dict[str, threading.Lock] = {}
        self._mus_guard = threading.Lock()

    def _key_mu(self, agent_id: str) -> threading.Lock:
        with self._mus_guard:
            return self._mus.setdefault(agent_id, threading.Lock())

    # ── path helpers ─────────────────────────────────────────────

    def _inbox_path(self, agent_id: str) -> Path:
        return self._base_dir / f"{agent_id}.json"

    def _lock_path(self, agent_id: str) -> Path:
        return self._base_dir / f"{agent_id}.json.lock"

    # ── file lock ────────────────────────────────────────────────

    def _with_lock(
        self,
        agent_id: str,
        fn: callable,
    ) -> Any:
        """获取文件锁，读取收件箱，应用变更后写回。

        锁逻辑统一走 teams/filelock（含陈旧锁 rename 抢占，F6/F8 共用）。
        """
        def op() -> Any:
            messages = self._read_inbox(agent_id)
            messages = fn(messages)
            self._write_inbox(agent_id, messages)

        with self._key_mu(agent_id):
            return with_file_lock(self._lock_path(agent_id), op)

    # ── inbox I/O ────────────────────────────────────────────────

    def _read_inbox(self, agent_id: str) -> list[MailboxMessage]:
        path = self._inbox_path(agent_id)
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return [MailboxMessage.from_dict(item) for item in data]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            # 损坏隔离 + 取证（O4，可用性优先）：旧实现吞掉异常返回空表，
            # 随后任何 write 把空表落盘，整箱消息无声永久丢失。
            # 现在把损坏文件 rename 隔离，告警后从空表继续，团队循环不 jams，
            # 丢失的消息可从 .corrupt 文件人工恢复。
            corrupt = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
            try:
                os.rename(str(path), str(corrupt))
            except OSError:
                pass
            log.error(
                "mailbox %s: inbox corrupted (%s), quarantined to %s; starting empty",
                agent_id, e, corrupt.name,
            )
            return []

    def _write_inbox(self, agent_id: str, messages: list[MailboxMessage]) -> None:
        data = json.dumps(
            [m.to_dict() for m in messages],
            ensure_ascii=False,
            indent=2,
        )
        # 原子写：崩溃半写不会再制造损坏文件（F8）
        atomic_write_text(self._inbox_path(agent_id), data)

    # ── public API ───────────────────────────────────────────────

    def write(self, agent_id: str, message: MailboxMessage) -> None:
        """Append a message to *agent_id*'s inbox (thread-safe)."""
        def _append(msgs: list[MailboxMessage]) -> list[MailboxMessage]:
            message.read = False
            if not message.timestamp:
                message.timestamp = datetime.now(timezone.utc).isoformat()
            msgs.append(message)
            return msgs
        self._with_lock(agent_id, _append)

    def read(self, agent_id: str) -> list[MailboxMessage]:
        """Return all unread messages without marking them as read."""
        messages = self._read_inbox(agent_id)
        return [m for m in messages if not m.read]

    def consume(self, agent_id: str) -> list[MailboxMessage]:
        """Return all unread messages and mark them as read (thread-safe)."""
        result: list[MailboxMessage] = []

        def _mark_read(msgs: list[MailboxMessage]) -> list[MailboxMessage]:
            for m in msgs:
                if not m.read:
                    result.append(m)
                    m.read = True
            return msgs
        self._with_lock(agent_id, _mark_read)
        return result

    def broadcast(
        self,
        team_members: list[str],
        message: MailboxMessage,
        exclude: str = "",
    ) -> None:
        for agent_id in team_members:
            if agent_id == exclude:
                continue
            self.write(agent_id, message)

    def cleanup(self, agent_id: str) -> None:
        """Remove an agent's inbox file."""
        self._inbox_path(agent_id).unlink(missing_ok=True)
        self._lock_path(agent_id).unlink(missing_ok=True)

    def cleanup_all(self) -> None:
        """Remove all inbox files."""
        if not self._base_dir.exists():
            return
        for f in self._base_dir.iterdir():
            f.unlink(missing_ok=True)


def create_message(
    from_agent: str,
    text: str,
    message_type: str = "text",
    request_id: str = "",
    approve: bool | None = None,
) -> MailboxMessage:
    return MailboxMessage(
        from_agent=from_agent,
        text=text,
        timestamp=datetime.now(timezone.utc).isoformat(),
        type=message_type,
        request_id=request_id,
        approve=approve,
    )
