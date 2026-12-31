from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from mewcode.agent import Agent

log = logging.getLogger(__name__)


@dataclass
class ProgressInfo:
    tool_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    last_activity: str = ""


@dataclass
class BackgroundTask:
    id: str
    name: str
    agent: Agent
    task: str
    status: str = "running"
    result: str = ""
    start_time: float = field(default_factory=time.monotonic)
    end_time: float | None = None
    cancel: Callable[[], None] | None = None
    progress: ProgressInfo = field(default_factory=ProgressInfo)
    on_complete: Callable[[BackgroundTask], Any] | None = None
    timeout: float | None = None
    semaphore: asyncio.Semaphore | None = None


class TaskManager:


    def __init__(self) -> None:
        self._tasks: dict[str, BackgroundTask] = {}
        self._notify_queue: asyncio.Queue[str] = asyncio.Queue()
        self._async_tasks: dict[str, asyncio.Task[None]] = {}


    def launch(
        self,
        agent: Agent,
        task: str,
        name: str = "",
        fork_conversation: Any = None,
        on_complete: Callable[[BackgroundTask], Any] | None = None,
        timeout: float | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> str:
        task_id = uuid.uuid4().hex[:8]
        bg = BackgroundTask(
            id=task_id,
            name=name or task_id,
            agent=agent,
            task=task,
            on_complete=on_complete,
            timeout=timeout,
            semaphore=semaphore,
        )
        self._tasks[task_id] = bg
        agent.execution_task_id = task_id

        async_task = asyncio.create_task(
            self._run_background(task_id, fork_conversation)
        )
        self._async_tasks[task_id] = async_task

        bg.cancel = async_task.cancel
        return task_id


    async def _run_background(
        self, task_id: str, fork_conversation: Any = None
    ) -> None:
        bg = self._tasks.get(task_id)
        if bg is None:
            return

        async def _invoke() -> str:
            if fork_conversation is not None:
                return await bg.agent.run_to_completion(bg.task, fork_conversation)
            return await bg.agent.run_to_completion(bg.task)

        try:
            coro = _invoke()
            if bg.timeout and bg.timeout > 0:
                coro = asyncio.wait_for(coro, timeout=bg.timeout)
            if bg.semaphore is not None:
                async with bg.semaphore:
                    result = await coro
            else:
                result = await coro
            bg.result = result
            bg.status = "completed"
            # 团队成员不走这里：AgentTool 的 teammate 分支已改走
            # spawn_inprocess_teammate 长驻循环（idle/shutdown/审批由它负责），
            # BackgroundTask 回归"一次性后台子 Agent"单一职责。

        except asyncio.TimeoutError:
            log.warning("Background task %s timed out after %ss", task_id, bg.timeout)
            bg.status = "failed"
            bg.result = f"Error: Sub-agent timed out after {bg.timeout}s"
        except asyncio.CancelledError:
            bg.status = "cancelled"
            bg.result = "Task was cancelled"
        except Exception as e:
            log.error("Background task %s failed: %s", task_id, e)
            bg.status = "failed"
            bg.result = f"Error: {e}"
        finally:
            await self._close_executions(bg)
            bg.end_time = time.monotonic()
            bg.progress.input_tokens = bg.agent.total_input_tokens
            bg.progress.output_tokens = bg.agent.total_output_tokens
            self._async_tasks.pop(task_id, None)
            if bg.on_complete is not None:
                try:
                    import inspect

                    cb_res = bg.on_complete(bg)
                    if inspect.isawaitable(cb_res):
                        await cb_res
                except Exception as exc:
                    log.warning("Background task %s on_complete callback failed: %s", task_id, exc)
            await self._notify_queue.put(task_id)


    def adopt_running(
        self,
        agent: Agent,
        task_description: str,
        partial_result: str = "",
        name: str = "",
    ) -> str:
        task_id = uuid.uuid4().hex[:8]
        bg = BackgroundTask(
            id=task_id,
            name=name or task_id,
            agent=agent,
            task=task_description,
            result=partial_result,
        )
        self._tasks[task_id] = bg

        # UI may move an already running coroutine into the task list. Keep the
        # original Task/context rather than rerunning an Agent and duplicating work.
        if isinstance(agent, asyncio.Task):
            async_task = asyncio.create_task(self._adopt_task(task_id, agent))
        else:
            agent.execution_task_id = task_id
            async_task = asyncio.create_task(self._continue_background(task_id))
        self._async_tasks[task_id] = async_task
        bg.cancel = async_task.cancel
        return task_id

    async def _adopt_task(self, task_id, original):
        bg = self._tasks[task_id]
        try:
            result = await original
            bg.result = str(result or bg.result)
            bg.status = "completed"
        except asyncio.CancelledError:
            bg.status = "cancelled"
        except Exception as exc:
            bg.status = "failed"
            bg.result = str(exc)
        finally:
            bg.end_time = time.monotonic()
            self._async_tasks.pop(task_id, None)
            if bg.on_complete is not None:
                try:
                    bg.on_complete(bg)
                except Exception as exc:
                    log.warning("Background task %s on_complete callback failed: %s", task_id, exc)
            await self._notify_queue.put(task_id)


    async def _continue_background(self, task_id: str) -> None:
        bg = self._tasks.get(task_id)
        if bg is None:
            return

        try:
            result = await bg.agent.run_to_completion(bg.task)
            bg.result = (bg.result + "\n" + result).strip() if bg.result else result
            bg.status = "completed"
        except asyncio.CancelledError:
            bg.status = "cancelled"
        except Exception as e:
            log.error("Background task %s failed: %s", task_id, e)
            bg.status = "failed"
            bg.result = f"Error: {e}"
        finally:
            await self._close_executions(bg)
            bg.end_time = time.monotonic()
            bg.progress.input_tokens = bg.agent.total_input_tokens
            bg.progress.output_tokens = bg.agent.total_output_tokens
            self._async_tasks.pop(task_id, None)
            if bg.on_complete is not None:
                try:
                    bg.on_complete(bg)
                except Exception as exc:
                    log.warning("Background task %s on_complete callback failed: %s", task_id, exc)
            await self._notify_queue.put(task_id)

    async def _close_executions(self, bg):
        close = getattr(bg.agent, "close_executions", None)
        if close:
            try:
                await close()
            except Exception as exc:
                bg.status = "failed"
                bg.result += f"\nExecution cleanup failed: {exc}"

    async def close(self):
        tasks = list(self._async_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def get(self, task_id: str) -> BackgroundTask | None:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[BackgroundTask]:
        return list(self._tasks.values())

    def cancel(self, task_id: str) -> bool:
        bg = self._tasks.get(task_id)
        if bg is None or bg.status != "running":
            return False
        async_task = self._async_tasks.get(task_id)
        if async_task and not async_task.done():
            async_task.cancel()
            return True
        return False

    async def cancel_and_wait(self, task_id: str) -> bool:
        """取消后台任务并等待其彻底退出（覆盖尚未进入协程体即被取消的竞态）。"""
        bg = self._tasks.get(task_id)
        if bg is None or bg.status != "running":
            return False
        async_task = self._async_tasks.get(task_id)
        if async_task is None or async_task.done():
            return False
        async_task.cancel()
        try:
            await async_task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
        if bg.status == "running":
            bg.status = "cancelled"
            bg.result = "Task was cancelled"
            bg.end_time = time.monotonic()
            self._async_tasks.pop(task_id, None)
            await self._notify_queue.put(task_id)
        return True

    def poll_completed(self) -> list[BackgroundTask]:
        completed: list[BackgroundTask] = []
        while not self._notify_queue.empty():
            try:
                task_id = self._notify_queue.get_nowait()
                bg = self._tasks.get(task_id)
                if bg is not None:
                    completed.append(bg)
            except asyncio.QueueEmpty:
                break
        return completed
