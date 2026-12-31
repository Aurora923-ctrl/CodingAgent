"""Unit tests for team DAG cycle detection and runtime budget/timeout guardrails."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mewcode.teams.guardrails import (
    TeamBudgetExceededError,
    TeamBudgetTracker,
    WorkerTimeoutError,
)
from mewcode.teams.mailbox import Mailbox
from mewcode.teams.shared_task import SharedTaskStore, TaskCycleError
from mewcode.teams.spawn_inprocess import spawn_inprocess_teammate


# ---------------------------------------------------------------------------
# DAG Cycle Detection & Ready Scheduling
# ---------------------------------------------------------------------------


def test_shared_task_rejects_self_dependency(tmp_path: Path):
    store = SharedTaskStore(tmp_path / "tasks.json")
    t1 = store.create("Task 1")

    with pytest.raises(TaskCycleError) as exc_info:
        store.update(t1.id, add_blocks=[t1.id])
    assert exc_info.value.cycle == ["1", "1"]

    # Persisted state must remain clean
    reloaded = SharedTaskStore(tmp_path / "tasks.json").get(t1.id)
    assert reloaded is not None
    assert reloaded.blocks == []
    assert reloaded.blocked_by == []


def test_shared_task_rejects_transitive_cycle_and_rolls_back(tmp_path: Path):
    store = SharedTaskStore(tmp_path / "tasks.json")
    t1 = store.create("Research")
    t2 = store.create("Implement", blocked_by=[t1.id])
    t3 = store.create("Verify", blocked_by=[t2.id])

    # 1 -> 2 -> 3 exists; adding 3 -> 1 must be rejected
    with pytest.raises(TaskCycleError) as exc_info:
        store.update(t3.id, add_blocks=[t1.id])
    assert set(exc_info.value.cycle) == {"1", "2", "3"}

    # Ensure no partial edge was persisted
    fresh = SharedTaskStore(tmp_path / "tasks.json")
    assert fresh.get(t3.id).blocks == []
    assert fresh.get(t1.id).blocked_by == []


def test_shared_task_rejects_cycle_on_create(tmp_path: Path):
    store = SharedTaskStore(tmp_path / "tasks.json")
    t1 = store.create("A")
    t2 = store.create("B", blocked_by=[t1.id])

    # Creating C with blocked_by=[B] and blocks=[A] creates A -> B -> C -> A
    with pytest.raises(TaskCycleError):
        store.create("C", blocked_by=[t2.id], blocks=[t1.id])

    # Task count unchanged
    assert len(store.list_tasks()) == 2


def test_shared_task_ready_tasks_respects_dag_order(tmp_path: Path):
    store = SharedTaskStore(tmp_path / "tasks.json")
    t1 = store.create("Step 1")
    t2 = store.create("Step 2", blocked_by=[t1.id])
    t3 = store.create("Step 3", blocked_by=[t2.id])

    assert [t.id for t in store.ready_tasks()] == [t1.id]

    store.update(t1.id, status="completed")
    assert [t.id for t in store.ready_tasks()] == [t2.id]

    store.update(t2.id, status="completed")
    assert [t.id for t in store.ready_tasks()] == [t3.id]


# ---------------------------------------------------------------------------
# Team Budget & Worker Turn Timeout Guardrails
# ---------------------------------------------------------------------------


def test_budget_tracker_aggregates_per_agent_without_double_counting():
    tracker = TeamBudgetTracker(max_total_tokens=1000, team_name="alpha")

    assert tracker.record_agent_tokens("w1", 400) is False
    assert tracker.record_agent_tokens("w1", 400) is False  # same cumulative report
    assert tracker.total_tokens == 400
    assert tracker.remaining_tokens() == 600

    assert tracker.record_agent_tokens("w2", 500) is False
    assert tracker.total_tokens == 900
    assert tracker.is_exceeded() is False

    assert tracker.record_agent_tokens("w1", 600) is True
    assert tracker.total_tokens == 1100
    assert tracker.remaining_tokens() == 0
    assert tracker.is_exceeded() is True


class _HangingAgent:
    work_dir = "."
    active_skills: dict = {}
    _skill_catalog = ""
    _agent_catalog = ""
    instructions_content = ""
    memory_manager = None

    async def run_to_completion(self, task: str, conv=None, event_callback=None) -> str:
        await asyncio.sleep(5.0)
        return "never"


class _TokenBurningAgent:
    work_dir = "."
    active_skills: dict = {}
    _skill_catalog = ""
    _agent_catalog = ""
    instructions_content = ""
    memory_manager = None

    def __init__(self, tokens_per_step: int) -> None:
        self._tokens = tokens_per_step
        self.calls = 0

    async def run_to_completion(self, task: str, conv=None, event_callback=None) -> str:
        self.calls += 1
        if event_callback:
            event_callback(
                {
                    "type": "usage",
                    "usage": {"inputTokens": self._tokens, "outputTokens": 0},
                }
            )
        # Yield to event loop so cancellation from budget_tracker takes effect
        await asyncio.sleep(0.05)
        return "done"


@pytest.mark.asyncio
async def test_worker_turn_timeout_circuits_and_notifies_lead(tmp_path: Path):
    mailbox = Mailbox(tmp_path / "inboxes")
    handle = spawn_inprocess_teammate(
        agent=_HangingAgent(),
        prompt="hang forever",
        name="slow-worker",
        team_name="alpha",
        mailbox=mailbox,
        lead_key="lead",
        inbox_key="slow-worker",
        turn_timeout_seconds=0.1,
    )

    with pytest.raises(WorkerTimeoutError) as exc_info:
        await handle.task

    assert exc_info.value.worker_name == "slow-worker"
    assert handle.progress is not None
    assert handle.progress.status == "failed"

    lead_msgs = mailbox.consume("lead")
    assert any("[timeout]" in m.text and "slow-worker" in m.text for m in lead_msgs)


@pytest.mark.asyncio
async def test_global_token_budget_stops_worker_and_blocks_next_worker(tmp_path: Path):
    mailbox = Mailbox(tmp_path / "inboxes")
    tracker = TeamBudgetTracker(max_total_tokens=1000, team_name="alpha")

    agent1 = _TokenBurningAgent(tokens_per_step=1200)
    handle1 = spawn_inprocess_teammate(
        agent=agent1,
        prompt="burn tokens",
        name="worker-1",
        team_name="alpha",
        mailbox=mailbox,
        lead_key="lead",
        inbox_key="worker-1",
        budget_tracker=tracker,
    )

    with pytest.raises(TeamBudgetExceededError) as exc_info:
        await handle1.task
    assert exc_info.value.used_tokens == 1200
    assert handle1.progress is not None
    assert handle1.progress.status == "stopped"

    lead_msgs = mailbox.consume("lead")
    assert any("[budget-exceeded]" in m.text for m in lead_msgs)

    # A second worker sharing the same tracker is blocked before making any LLM call
    agent2 = _TokenBurningAgent(tokens_per_step=100)
    handle2 = spawn_inprocess_teammate(
        agent=agent2,
        prompt="should not run",
        name="worker-2",
        team_name="alpha",
        mailbox=mailbox,
        lead_key="lead",
        inbox_key="worker-2",
        budget_tracker=tracker,
    )

    with pytest.raises(TeamBudgetExceededError):
        await handle2.task
    assert agent2.calls == 0
