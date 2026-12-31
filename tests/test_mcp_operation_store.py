from __future__ import annotations

import json

import pytest

from mewcode.context.manager import cleanup_tool_results, ensure_session_dir
from mewcode.mcp.operation_store import OperationStore


def test_unknown_record_survives_reopening_store(tmp_path) -> None:
    store = OperationStore(tmp_path / "mcp_operations.json")
    assert store.begin("digest", "call-1")[0] == "started"
    store.finish("digest", unknown=True)

    reopened = OperationStore(tmp_path / "mcp_operations.json")

    assert reopened.states()["digest"].unknown
    assert reopened.begin("digest", "call-2")[0] == "recovery_required"


def test_corrupt_store_fails_closed(tmp_path) -> None:
    path = tmp_path / "mcp_operations.json"
    path.write_text("not-json", encoding="utf-8")

    with pytest.raises(RuntimeError, match="unreadable"):
        OperationStore(path).states()


def test_inflight_store_record_is_treated_as_unknown_after_process_exit(tmp_path) -> None:
    path = tmp_path / "mcp_operations.json"
    store = OperationStore(path)
    store.begin("digest", "call-1")
    payload = json.loads(path.read_text(encoding="utf-8"))
    item = payload["operations"]["digest"]
    item["pid"] = -1
    path.write_text(json.dumps(payload), encoding="utf-8")

    recovered = OperationStore(path).states()["digest"]

    assert recovered.unknown
    assert not recovered.in_flight


def test_operation_record_is_outside_compaction_tool_result_cleanup(tmp_path) -> None:
    work_dir = str(tmp_path)
    session_id = "compact-session"
    store_path = tmp_path / ".mewcode" / "sessions" / session_id / "mcp_operations.json"
    store = OperationStore(store_path)
    store.begin("digest", "call-1")
    store.finish("digest", unknown=True)

    cleanup_tool_results(ensure_session_dir(work_dir, session_id))

    assert store_path.exists()
    assert OperationStore(store_path).states()["digest"].unknown


def test_inflight_replay_is_rejected_and_sessions_are_isolated(tmp_path) -> None:
    first = OperationStore(tmp_path / "session-a.json")
    second = OperationStore(tmp_path / "session-b.json")

    assert first.begin("digest", "call-1")[0] == "started"
    assert first.begin("digest", "call-2")[0] == "in_flight"
    assert second.begin("digest", "call-3")[0] == "started"
