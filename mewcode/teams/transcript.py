from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mewcode.conversation import ConversationManager, Message, ToolResultBlock, ToolUseBlock


def _serialize_conversation(conv: ConversationManager) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for msg in conv.history:
        entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_uses:
            entry["tool_uses"] = [
                {
                    "tool_use_id": tu.tool_use_id,
                    "tool_name": tu.tool_name,
                    "arguments": tu.arguments,
                }
                for tu in msg.tool_uses
            ]
        if msg.tool_results:
            entry["tool_results"] = [
                {
                    "tool_use_id": tr.tool_use_id,
                    "content": tr.content,
                    "is_error": tr.is_error,
                }
                for tr in msg.tool_results
            ]
        messages.append(entry)
    return messages


def _deserialize_conversation(data: list[dict[str, Any]]) -> ConversationManager:
    conv = ConversationManager()
    for entry in data:
        tool_uses = [
            ToolUseBlock(
                tool_use_id=tu["tool_use_id"],
                tool_name=tu["tool_name"],
                arguments=tu["arguments"],
            )
            for tu in entry.get("tool_uses", [])
        ]
        tool_results = [
            ToolResultBlock(
                tool_use_id=tr["tool_use_id"],
                content=tr["content"],
                is_error=tr.get("is_error", False),
            )
            for tr in entry.get("tool_results", [])
        ]
        msg = Message(
            role=entry["role"],
            content=entry.get("content", ""),
            tool_uses=tool_uses,
            tool_results=tool_results,
        )
        conv.history.append(msg)
    conv.env_injected = True
    conv.ltm_injected = True
    return conv


def save_transcript(
    team_name: str,
    agent_id: str,
    conversation: ConversationManager,
) -> Path:
    from mewcode.teams.filelock import atomic_write_text
    from mewcode.teams.models import resolve_team_dir

    transcript_dir = resolve_team_dir(team_name) / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    path = transcript_dir / f"{agent_id}.json"
    data = _serialize_conversation(conversation)
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))
    return path


def load_transcript(
    team_name: str,
    agent_id: str,
) -> ConversationManager | None:
    from mewcode.teams.models import resolve_team_dir

    path = resolve_team_dir(team_name) / "transcripts" / f"{agent_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return _deserialize_conversation(data)


def save_subagent_transcript(
    session_dir: str | Path,
    agent_id: str,
    conversation: ConversationManager,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """持久化单个子 Agent 的完整对话与元信息，供后续 Agent(resume=agent_id) 恢复。"""
    from mewcode.teams.filelock import atomic_write_text

    transcript_dir = Path(session_dir) / "subagents"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    path = transcript_dir / f"{agent_id}.json"
    payload = {
        "metadata": dict(metadata or {}),
        "messages": _serialize_conversation(conversation),
    }
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))
    return path


def load_subagent_transcript(
    session_dir: str | Path,
    agent_id: str,
) -> tuple[ConversationManager, dict[str, Any]] | None:
    """读取已持久化的子 Agent 对话与元信息。"""
    path = Path(session_dir) / "subagents" / f"{agent_id}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        # 兼容裸消息列表格式
        return _deserialize_conversation(payload), {}
    messages = payload.get("messages", [])
    metadata = payload.get("metadata", {})
    return _deserialize_conversation(messages), dict(metadata)
