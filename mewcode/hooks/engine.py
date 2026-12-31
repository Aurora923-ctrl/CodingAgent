from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from mewcode.hooks.executors import execute_action
from mewcode.hooks.models import Hook, HookContext, ToolRejectedError

log = logging.getLogger(__name__)


@dataclass
class HookNotification:
    hook_id: str
    event: str
    output: str
    success: bool


class HookEngine:
    def __init__(self, hooks: list[Hook] | None = None, job_manager=None) -> None:
        self.hooks: list[Hook] = hooks or []
        self._prompt_messages: list[str] = []
        self._notifications: list[HookNotification] = []
        self.job_manager = job_manager
        self._tasks: dict[asyncio.Task, str] = {}
        self._closing = False

    async def close_owner(self, owner):
        tasks = [task for task, identity in self._tasks.items() if identity == owner]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self):
        self._closing = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


    def find_matching_hooks(self, event: str, ctx: HookContext) -> list[Hook]:
        matched: list[Hook] = []
        for hook in self.hooks:
            if hook.event != event:
                continue
            if not hook.should_run():
                continue
            if hook.condition is not None and not hook.condition.evaluate(ctx):
                continue
            matched.append(hook)
        return matched


    async def run_hooks(self, event: str, ctx: HookContext) -> None:
        if self._closing:
            return
        matched = self.find_matching_hooks(event, ctx)
        for hook in matched:
            hook.mark_executed()
            if hook.async_exec:
                from mewcode.jobs.context import current_context
                context = current_context()
                task = asyncio.create_task(self._run_single(hook, ctx))
                self._tasks[task] = context.agent_id if context else getattr(self.job_manager, "default_owner", "lead")
                task.add_done_callback(self._tasks.pop)
            else:
                await self._run_single(hook, ctx)


    async def _run_single(self, hook: Hook, ctx: HookContext) -> None:
        try:
            result = await execute_action(hook.action, ctx, self.job_manager)
            if hook.action.type == "prompt" and result.success:
                self._prompt_messages.append(result.output)
            self._notifications.append(
                HookNotification(
                    hook_id=hook.id,
                    event=hook.event,
                    output=result.output,
                    success=result.success,
                )
            )
            if not result.success:
                log.warning(
                    "Hook '%s' action failed: %s", hook.id, result.output
                )
        except asyncio.CancelledError:
            self._notifications.append(HookNotification(hook.id, hook.event, "Hook cancelled", False))
            raise
        except Exception as e:
            log.warning("Hook '%s' execution error: %s", hook.id, e)
            self._notifications.append(
                HookNotification(
                    hook_id=hook.id,
                    event=hook.event,
                    output=str(e),
                    success=False,
                )
            )


    async def run_pre_tool_hooks(
        self, ctx: HookContext
    ) -> ToolRejectedError | None:
        if self._closing:
            return None
        matched = self.find_matching_hooks("pre_tool_use", ctx)
        for hook in matched:
            hook.mark_executed()
            try:
                result = await execute_action(hook.action, ctx, self.job_manager)
                self._notifications.append(
                    HookNotification(
                        hook_id=hook.id,
                        event="pre_tool_use",
                        output=result.output,
                        success=result.success,
                    )
                )
                if hook.reject:
                    return ToolRejectedError(
                        tool=ctx.tool_name,
                        reason=result.output if result.success else "rejection hook action failed",
                        hook_id=hook.id,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("Hook '%s' execution error: %s", hook.id, e)
                if hook.reject:
                    return ToolRejectedError(
                        tool=ctx.tool_name,
                        reason="rejection hook action failed",
                        hook_id=hook.id,
                    )
        return None

    async def run_gate_hooks(self, event: str, ctx: HookContext) -> str | None:
        """执行质量门禁类生命周期钩子（如 subagent_stop / teammate_idle / task_completed）。

        返回 None 表示放行；返回非空字符串表示被钩子拦截，并携带反馈原因。
        - 对 reject=True 的 command/http 钩子：执行成功（exit 0）则放行，失败则拦截并返回输出；
        - 对 reject=True 的 message/prompt 钩子：直接拦截并返回消息内容。
        """
        if self._closing:
            return None
        matched = self.find_matching_hooks(event, ctx)
        for hook in matched:
            hook.mark_executed()
            try:
                result = await execute_action(hook.action, ctx, self.job_manager)
                self._notifications.append(
                    HookNotification(
                        hook_id=hook.id,
                        event=event,
                        output=result.output,
                        success=result.success,
                    )
                )
                if hook.reject:
                    if hook.action.type in ("message", "prompt"):
                        return result.output or f"Blocked by hook '{hook.id}'"
                    if not result.success:
                        return result.output or f"Quality gate hook '{hook.id}' failed"
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("Gate hook '%s' execution error: %s", hook.id, e)
                self._notifications.append(
                    HookNotification(
                        hook_id=hook.id,
                        event=event,
                        output=str(e),
                        success=False,
                    )
                )
                if hook.reject:
                    return f"Quality gate hook '{hook.id}' error: {e}"
        return None

    def get_prompt_messages(self) -> list[str]:
        messages = list(self._prompt_messages)
        self._prompt_messages.clear()
        return messages


    def drain_notifications(self) -> list[HookNotification]:
        notifications = list(self._notifications)
        self._notifications.clear()
        return notifications
