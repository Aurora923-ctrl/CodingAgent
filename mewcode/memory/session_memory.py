"""会话内滚动工作记忆（Session Memory）。

在长会话进行中按阈值（新增消息数或新增 token 数）在后台静默维护一份结构化
Markdown 笔记（.mewcode/sessions/<session_id>/session-memory.md），记录当前
目标、状态、关键文件、报错与修正以及工作进展。

触发 auto_compact 时可直接把这份笔记作为结构化底稿喂给摘要器，减少压缩失真。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from mewcode.conversation import ConversationManager, Message, estimate_tokens

logger = logging.getLogger(__name__)

SESSION_MEMORY_FILENAME = "session-memory.md"
DEFAULT_MIN_NEW_MESSAGES = 6
DEFAULT_MIN_NEW_TOKENS = 4_000
MAX_NOTE_CHARS = 12_000

SESSION_MEMORY_SYSTEM_PROMPT = """\
You maintain a concise, structured rolling session memory note in Markdown for an active coding session.
Respond with Markdown ONLY. Do NOT call any tools.

Keep these exact sections (update existing facts, remove obsolete ones, stay concise):
# Session Title
## Current State
## Task Specification
## Files and Functions
## Errors & Corrections
## Key Results
## Worklog
"""


def session_memory_path(work_dir: str, session_id: str = "") -> Path:
    sid = session_id or "default"
    return Path(work_dir) / ".mewcode" / "sessions" / sid / SESSION_MEMORY_FILENAME


class SessionMemoryManager:
    """管理单个会话的滚动 Markdown 笔记。"""

    def __init__(
        self,
        work_dir: str,
        session_id: str = "",
        *,
        min_new_messages: int = DEFAULT_MIN_NEW_MESSAGES,
        min_new_tokens: int = DEFAULT_MIN_NEW_TOKENS,
    ) -> None:
        self._work_dir = work_dir
        self._session_id = session_id
        self._min_new_messages = min_new_messages
        self._min_new_tokens = min_new_tokens
        self._last_msg_count = 0
        self._updating = False

    def set_session_id(self, session_id: str) -> None:
        if session_id != self._session_id:
            self._session_id = session_id
            self._last_msg_count = 0

    @property
    def path(self) -> Path:
        return session_memory_path(self._work_dir, self._session_id)

    def load(self) -> str:
        """读取当前会话笔记；不存在或读取失败返回空串。"""
        try:
            if self.path.exists():
                return self.path.read_text(encoding="utf-8").strip()
        except OSError:
            pass
        return ""

    def should_update(self, conversation: ConversationManager) -> bool:
        if self._updating:
            return False
        total = len(conversation.history)
        if total < self._last_msg_count:
            # 历史被压缩/回退过，重置游标
            self._last_msg_count = 0
        delta = conversation.history[self._last_msg_count:]
        if not delta:
            return False
        if len(delta) >= self._min_new_messages:
            return True
        return estimate_tokens(delta) >= self._min_new_tokens

    async def maybe_update(
        self,
        client: Any,
        conversation: ConversationManager,
        protocol: str = "anthropic",
        *,
        force: bool = False,
    ) -> bool:
        """若达到增量阈值（或 force=True），调用 LLM 增量更新 session-memory.md。"""
        if not force and not self.should_update(conversation):
            return False
        if self._updating:
            return False

        self._updating = True
        try:
            start_idx = min(self._last_msg_count, len(conversation.history))
            delta = conversation.history[start_idx:]
            if not delta:
                return False

            existing = self.load()
            lines: list[str] = []
            for msg in delta:
                if msg.content:
                    lines.append(f"[{msg.role}]: {msg.content[:2000]}")
                for tu in msg.tool_uses:
                    lines.append(f"[tool_use]: {tu.tool_name}({tu.arguments})")
                for tr in msg.tool_results:
                    snippet = tr.content[:600]
                    tag = "tool_error" if tr.is_error else "tool_result"
                    lines.append(f"[{tag}]: {snippet}")
            if not lines:
                return False

            user_prompt_parts: list[str] = []
            if existing:
                user_prompt_parts.append(
                    f"Existing session memory note:\n\n{existing}\n\n---\n"
                )
            user_prompt_parts.append(
                "New conversation events since last update:\n\n"
                + "\n".join(lines)
                + "\n\nUpdate the session memory note now. Output Markdown only."
            )

            note_conv = ConversationManager()
            note_conv.history = [Message(role="user", content="".join(user_prompt_parts))]

            from mewcode.tools.base import StreamEnd, TextDelta

            collected = ""
            async for event in client.stream(
                note_conv, system=SESSION_MEMORY_SYSTEM_PROMPT
            ):
                if isinstance(event, TextDelta):
                    collected += event.text
                elif isinstance(event, StreamEnd):
                    pass

            cleaned = collected.strip()
            if not cleaned:
                return False
            if len(cleaned) > MAX_NOTE_CHARS:
                cleaned = cleaned[:MAX_NOTE_CHARS]

            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(cleaned + "\n", encoding="utf-8")
            self._last_msg_count = len(conversation.history)
            return True
        except Exception as exc:
            logger.debug("[session_memory] update failed: %s", exc)
            return False
        finally:
            self._updating = False
