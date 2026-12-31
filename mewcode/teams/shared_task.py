from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

from mewcode.teams.filelock import atomic_write_text, with_file_lock

T = TypeVar("T")


class TaskClaimConflictError(Exception):
    """两个队友并发认领同一任务，或试图覆盖已被他人认领的任务时抛出。"""

    def __init__(self, task_id: str, current_assignee: str, requested_assignee: str) -> None:
        self.task_id = task_id
        self.current_assignee = current_assignee
        self.requested_assignee = requested_assignee
        super().__init__(
            f"Task '{task_id}' is already claimed by '{current_assignee}' "
            f"(cannot assign to '{requested_assignee}' without force_reassign=True)."
        )


class TaskCycleError(ValueError):
    """任务依赖图出现环（包括自依赖）时抛出，防止多智能体调度死锁。"""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        chain = " -> ".join(cycle)
        super().__init__(f"Task dependency cycle detected: {chain}")


def _detect_dependency_cycle(tasks: dict[str, SharedTask]) -> list[str] | None:
    """用三色 DFS 检测任务依赖有向图中的环。

    边方向约定：若 A blocks B（或 B blocked_by A），则存在有向边 A -> B。
    返回首条检测到的环路径（如 ['1', '2', '1']），无环返回 None。
    """
    adj: dict[str, list[str]] = {tid: [] for tid in tasks}
    for tid, task in tasks.items():
        for downstream in task.blocks:
            if downstream == tid:
                return [tid, tid]
            if downstream in tasks and downstream not in adj[tid]:
                adj[tid].append(downstream)
        for upstream in task.blocked_by:
            if upstream == tid:
                return [tid, tid]
            if upstream in tasks and tid not in adj[upstream]:
                adj[upstream].append(tid)

    # 0 = unvisited, 1 = visiting (on stack), 2 = visited
    state: dict[str, int] = {tid: 0 for tid in tasks}
    stack: list[str] = []
    pos_in_stack: dict[str, int] = {}

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        pos_in_stack[node] = len(stack)
        stack.append(node)
        for nxt in adj[node]:
            st = state[nxt]
            if st == 1:
                return stack[pos_in_stack[nxt]:] + [nxt]
            if st == 0:
                found = dfs(nxt)
                if found is not None:
                    return found
        stack.pop()
        pos_in_stack.pop(node, None)
        state[node] = 2
        return None

    for tid in tasks:
        if state[tid] == 0:
            cycle = dfs(tid)
            if cycle is not None:
                return cycle
    return None


@dataclass
class SharedTask:
    id: str
    title: str
    description: str = ""
    status: str = "pending"  # pending | in_progress | completed | blocked
    assignee: str = ""
    blocks: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)
    created_by: str = ""


    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SharedTask:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class SharedTaskStore:
    """团队共享任务板。

    并发安全（F6）：窗格模式下每个 worker 进程各持一个实例指向同一 tasks.json，
    所有读写一律在文件锁内做 load→mutate→atomic_save，消除 ID 冲突、
    last-writer-wins 整文件覆盖和 load/save 之间的 lost update。
    同进程内再用内存锁串行化，省掉同进程线程互抢文件锁的重试预算。
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self._mu = threading.Lock()
        self._next_id = 1
        self._tasks: dict[str, SharedTask] = {}
        self.last_unblocked: list[str] = []
        self._load()

    def _locked(self, fn: Callable[[], T]) -> T:
        with self._mu:
            return with_file_lock(self._lock_path, fn)

    def _load(self) -> None:
        """整表重建（不是增量合并）：拿到的是磁盘上的一致快照，
        别的进程删掉的任务不会在本实例内存里残留。调用方须持锁。
        """
        if not self._path.exists():
            return
        data = json.loads(self._path.read_text(encoding="utf-8"))
        self._next_id = data.get("next_id", 1)
        tasks: dict[str, SharedTask] = {}
        for t in data.get("tasks", []):
            task = SharedTask.from_dict(t)
            tasks[task.id] = task
        self._tasks = tasks

    def _save(self) -> None:
        data = {
            "next_id": self._next_id,
            "tasks": [t.to_dict() for t in self._tasks.values()],
        }
        atomic_write_text(self._path, json.dumps(data, indent=2, ensure_ascii=False))

    def create(
        self,
        title: str,
        description: str = "",
        assignee: str = "",
        blocks: list[str] | None = None,
        blocked_by: list[str] | None = None,
        created_by: str = "",
    ) -> SharedTask:
        def op() -> SharedTask:
            # 锁内 reload 拿到别的进程已提交的 next_id，ID 才不会撞
            self._load()
            task_id = str(self._next_id)
            task = SharedTask(
                id=task_id,
                title=title,
                description=description,
                assignee=assignee,
                blocks=list(blocks or []),
                blocked_by=list(blocked_by or []),
                created_by=created_by,
            )
            # 先在候选图上做 DAG 环检测，成环则拒绝写入并保持原状态不变
            candidate = {
                k: SharedTask.from_dict(v.to_dict())
                for k, v in self._tasks.items()
            }
            candidate[task_id] = task
            for bid in task.blocks:
                downstream = candidate.get(bid)
                if downstream is not None and task_id not in downstream.blocked_by:
                    downstream.blocked_by.append(task_id)
            for bid in task.blocked_by:
                upstream = candidate.get(bid)
                if upstream is not None and task_id not in upstream.blocks:
                    upstream.blocks.append(task_id)

            cycle = _detect_dependency_cycle(candidate)
            if cycle is not None:
                raise TaskCycleError(cycle)

            self._next_id += 1
            self._tasks = candidate
            self._save()
            return task

        return self._locked(op)

    def ready_tasks(self) -> list[SharedTask]:
        """返回所有处于 pending 且无未完成前置依赖的可调度任务。"""
        def op() -> list[SharedTask]:
            self._load()
            ready: list[SharedTask] = []
            for task in self._tasks.values():
                if task.status != "pending":
                    continue
                unresolved = [
                    dep for dep in task.blocked_by
                    if dep in self._tasks and self._tasks[dep].status != "completed"
                ]
                if not unresolved:
                    ready.append(task)
            return ready

        return self._locked(op)

    def get(self, task_id: str) -> SharedTask | None:
        def op() -> SharedTask | None:
            self._load()
            return self._tasks.get(task_id)

        return self._locked(op)


    def list_tasks(
        self,
        status: str | None = None,
        assignee: str | None = None,
    ) -> list[SharedTask]:
        def op() -> list[SharedTask]:
            self._load()
            result = list(self._tasks.values())
            if status:
                result = [t for t in result if t.status == status]
            if assignee:
                result = [t for t in result if t.assignee == assignee]
            return result

        return self._locked(op)


    def update(
        self,
        task_id: str,
        status: str | None = None,
        assignee: str | None = None,
        description: str | None = None,
        add_blocks: list[str] | None = None,
        add_blocked_by: list[str] | None = None,
        force_reassign: bool = False,
    ) -> SharedTask | None:
        def op() -> SharedTask | None:
            self._load()
            self.last_unblocked = []
            task = self._tasks.get(task_id)
            if task is None:
                return None

            # 原子防抢单校验：任务已被他人认领时，禁止静默覆盖
            if (
                assignee is not None
                and assignee != ""
                and task.assignee
                and task.assignee != assignee
                and not force_reassign
            ):
                raise TaskClaimConflictError(task_id, task.assignee, assignee)

            if status is not None:
                task.status = status
            if assignee is not None:
                task.assignee = assignee
            if description is not None:
                task.description = description
            if add_blocks or add_blocked_by:
                candidate = {
                    k: SharedTask.from_dict(v.to_dict())
                    for k, v in self._tasks.items()
                }
                cand_task = candidate[task_id]
                if add_blocks:
                    for bid in add_blocks:
                        if bid not in cand_task.blocks:
                            cand_task.blocks.append(bid)
                        downstream = candidate.get(bid)
                        if downstream is not None and task_id not in downstream.blocked_by:
                            downstream.blocked_by.append(task_id)
                if add_blocked_by:
                    for bid in add_blocked_by:
                        if bid not in cand_task.blocked_by:
                            cand_task.blocked_by.append(bid)
                        upstream = candidate.get(bid)
                        if upstream is not None and task_id not in upstream.blocks:
                            upstream.blocks.append(task_id)
                cycle = _detect_dependency_cycle(candidate)
                if cycle is not None:
                    raise TaskCycleError(cycle)
                self._tasks = candidate
                task = self._tasks[task_id]

            # 完成时自动解除下游任务依赖，并将无残留依赖的 blocked 任务恢复为 pending
            if status == "completed":
                unblocked: list[str] = []
                for other in self._tasks.values():
                    if other.id == task_id:
                        continue
                    if task_id in other.blocked_by:
                        other.blocked_by = [b for b in other.blocked_by if b != task_id]
                        if not other.blocked_by and other.status == "blocked":
                            other.status = "pending"
                        if not other.blocked_by:
                            unblocked.append(other.id)
                self.last_unblocked = unblocked

            self._save()
            return task

        return self._locked(op)

    def init_empty(self) -> None:
        def op() -> None:
            self._tasks.clear()
            self._next_id = 1
            self._save()

        self._locked(op)
