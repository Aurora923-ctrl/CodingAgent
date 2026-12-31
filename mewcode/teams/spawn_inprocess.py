from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from mewcode.teams import protocol
from mewcode.teams.guardrails import (
    TeamBudgetExceededError,
    TeamBudgetTracker,
    WorkerTimeoutError,
)
from mewcode.teams.mailbox import Mailbox, MailboxMessage, create_message
from mewcode.teams.progress import TeammateProgress, random_verb

if TYPE_CHECKING:
    from mewcode.agent import Agent
    from mewcode.conversation import ConversationManager
    from mewcode.teams.models import TeammateInfo

log = logging.getLogger(__name__)

# Idle 轮询间隔（秒）
IDLE_POLL_INTERVAL = 0.5

# shutdown 消息前缀
SHUTDOWN_PREFIX = "[shutdown]"

# lead 名称
LEAD_NAME = "lead"


def _is_shutdown_request(msg: MailboxMessage) -> bool:
    """判断邮箱消息是否为关闭请求，结构化类型和文本前缀都认。"""
    return protocol.is_shutdown_request(msg)


def _create_idle_notification(member_name: str, reason: str) -> MailboxMessage:
    """构造 idle 通知消息，发给 lead 表明 teammate 当前轮次已完成。"""
    return create_message(
        from_agent=member_name,
        text=f"[idle] {member_name} (reason: {reason})",
    )


def _inject_pending_messages(mailbox: Mailbox, member_name: str) -> str:
    """读取 teammate 邮箱中的未读消息，拼成 system-reminder 字符串。"""
    msgs = mailbox.consume(member_name)
    if not msgs:
        return ""
    parts = ["You have new messages:\n"]
    for m in msgs:
        parts.append(f"From {m.from_agent}: {m.text}\n")
    return "\n".join(parts)


async def _wait_for_next_prompt_or_shutdown(
    mailbox: Mailbox,
    member_name: str,
) -> tuple[str, MailboxMessage | None]:
    """阻塞轮询邮箱，等到有新消息后返回 (prompt, shutdown_msg)。

    收到关闭请求时返回那条消息本身而不是布尔值，调用方要拿它的 request_id 做应答。
    普通消息则拼成下一轮的 prompt。
    """
    while True:
        await asyncio.sleep(IDLE_POLL_INTERVAL)

        msgs = mailbox.consume(member_name)
        if not msgs:
            continue

        shutdown: MailboxMessage | None = None
        keep: list[MailboxMessage] = []
        for m in msgs:
            if _is_shutdown_request(m):
                shutdown = m
            else:
                keep.append(m)

        if shutdown is not None:
            return "", shutdown

        # 把剩余消息拼成下一轮的 user prompt
        if not keep:
            continue
        parts = ["You have new messages from your team:\n"]
        for m in keep:
            parts.append(f"From {m.from_agent}: {m.text}\n")
        return "\n".join(parts), None


def _plan_mode_active(agent: Any) -> bool:
    """队友是否处在计划模式。只有被 lead 标了 plan_mode_required 的队友才会进这个模式。"""
    return bool(getattr(agent, "plan_mode", False))


def _read_plan_for_review(agent: Any) -> str:
    """读出队友写好的计划全文，交给 lead 审阅。"""
    try:
        text = agent._get_plan_path().read_text(encoding="utf-8")
        return text if text.strip() else "（计划文件为空，队友可能未按要求写入计划）"
    except Exception:
        return "（计划文件为空，队友可能未按要求写入计划）"


async def _run_plan_approval(
    mailbox: Mailbox,
    lead_key: str,
    member_name: str,
    agent: Any,
    progress: TeammateProgress,
    inbox_key: str = "",
) -> tuple[str, MailboxMessage | None]:
    """把计划发给 lead，阻塞等待批复，返回 (下一轮 prompt, shutdown 消息)。

    队友这时候手上是只读权限，等多久都不会造成破坏，所以这里不设超时：
    与其超时后自作主张开始改文件，不如一直等着，由用户从 lead 那边推进。
    但 shutdown 请求必须能进来——lead 要能中止一个卡在审批上的队友。

    等待期间收到的非匹配消息（新任务、旧批复等）暂存内存，审批结束后一次性
    回投收件箱保持未读，下一轮自然注入；不能 consume 后直接丢弃（标已读即丢失），
    也不能边等边回投（同一批消息反复 consume→write 造成 IO 抖动）。
    """
    key = inbox_key or member_name
    req = protocol.plan_approval_request(member_name, lead_key, _read_plan_for_review(agent))
    mailbox.write(lead_key, req)
    progress.status = "awaiting plan approval"
    req_id = protocol.request_id_of(req)

    pending: list[MailboxMessage] = []
    try:
        while True:
            await asyncio.sleep(IDLE_POLL_INTERVAL)
            for m in mailbox.consume(key):
                if _is_shutdown_request(m):
                    return "", m
                # 只认对应这次请求的批复，别的消息暂存后回投
                if (m.type == protocol.PLAN_APPROVAL_RESPONSE
                        and protocol.request_id_of(m) == req_id):
                    if protocol.approved(m):
                        # 批准后切回队友应有的执行权限（默认 BYPASS，或定义显式指定的模式）
                        from mewcode.permissions.modes import PermissionMode

                        target_mode = (
                            getattr(agent, "_post_plan_permission_mode", None)
                            or PermissionMode.BYPASS
                        )
                        agent.set_permission_mode(target_mode)
                        return "Lead 已批准你的计划，现在按计划开始执行。", None
                    return (
                        f"Lead 驳回了你的计划，修改意见：{m.text}\n"
                        "请据此修订计划后再次提交。",
                        None,
                    )
                pending.append(m)
    finally:
        for m in pending:
            mailbox.write(key, m)


class InProcessTeammateHandle:
    def __init__(
        self,
        agent: Agent,
        task: asyncio.Task[str],
        name: str,
        progress: TeammateProgress | None = None,
    ) -> None:
        self.agent = agent
        self.task = task
        self.name = name
        self.progress = progress


    @property
    def done(self) -> bool:
        return self.task.done()

    @property
    def result(self) -> str | None:
        if self.task.done():
            try:
                return self.task.result()
            except (asyncio.CancelledError, Exception):
                return None
        return None


    def cancel(self) -> None:
        if not self.task.done():
            self.task.cancel()


def spawn_inprocess_teammate(
    agent: Agent,
    prompt: str,
    name: str,
    conversation: ConversationManager | None = None,
    member: TeammateInfo | None = None,
    team_name: str = "",
    mailbox: Mailbox | None = None,
    lead_key: str = LEAD_NAME,
    inbox_key: str = "",
    turn_timeout_seconds: float | None = None,
    budget_tracker: TeamBudgetTracker | None = None,
) -> InProcessTeammateHandle:
    """启动队友主循环。

    name 是显示名（from 标签、进度条、idle 通知文案）；inbox_key 是收件箱落盘键，
    统一约定为 agent_id（lead 侧 SendMessage 按它投递）。缺省回退 name，
    兼容旧的按名字投递调用方。两者分离后，键约定不再和显示名耦合。
    """
    key = inbox_key or name

    # Create progress tracker and attach to member if provided
    progress = TeammateProgress(
        name=name,
        team_name=team_name,
        spinner_verb=random_verb(),
    )
    if member is not None:
        member.progress = progress

    active_turn_task: asyncio.Task[str] | None = None
    budget_tripped = False

    def _on_event(event: dict[str, Any]) -> None:
        """Event callback wired into agent.run_to_completion."""
        nonlocal budget_tripped
        event_type = event.get("type")
        if event_type == "tool_use":
            tool_name = event.get("toolName", "")
            args = event.get("args", {})
            progress.record_tool_use(tool_name, args)
        elif event_type == "usage":
            usage = event.get("usage", {})
            input_tokens = usage.get("inputTokens", 0)
            output_tokens = usage.get("outputTokens", 0)
            progress.record_tokens(input_tokens, output_tokens)
            if budget_tracker is not None and budget_tracker.record_agent_tokens(
                key, input_tokens + output_tokens
            ):
                budget_tripped = True
                if active_turn_task is not None and not active_turn_task.done():
                    active_turn_task.cancel()
        elif event_type == "stream_text":
            text = event.get("text")
            if text:
                with progress._lock:
                    progress.last_message = text

    async def _run() -> str:
        """teammate 主循环。

        有 mailbox 时进入长驻循环：执行 agent → 发 idle 通知 → 轮询等待新任务。
        没有 mailbox 时退化为单次执行（向后兼容）。
        """
        try:
            if conversation is not None:
                conv = conversation
            else:
                from mewcode.conversation import ConversationManager as CM
                from mewcode.prompts import build_environment_context

                conv = CM()
                # run_to_completion 只在 conversation is None 时注入环境与指令；
                # 这里传的是自建 conv，必须自行注入，否则队友的 system_prompt
                # （含 TEAMMATE_ADDENDUM）和环境上下文根本到不了模型。
                conv.inject_environment(build_environment_context(
                    agent.work_dir, agent.active_skills,
                    agent._skill_catalog, agent._agent_catalog,
                ))
                if agent.instructions_content:
                    memory_content = (
                        agent.memory_manager.load() if agent.memory_manager else ""
                    )
                    conv.inject_long_term_memory(
                        agent.instructions_content, memory_content
                    )

            next_prompt = prompt
            idle_reason = "available"
            idle_gate_rejections = 0
            max_idle_gate_rejections = 3

            nonlocal active_turn_task, budget_tripped
            while True:
                # 注入本轮开始前邮箱里堆积的消息
                if mailbox is not None:
                    reminder = _inject_pending_messages(mailbox, key)
                    if reminder:
                        conv.add_system_reminder(reminder)

                # 全局 Token 预算门禁：超限时立即熔断，不再发起新的 LLM 轮次
                if budget_tracker is not None and budget_tracker.is_exceeded():
                    budget_tripped = True
                    progress.status = "stopped"
                    err = TeamBudgetExceededError(
                        team_name or budget_tracker.team_name,
                        budget_tracker.total_tokens,
                        budget_tracker.max_total_tokens,
                    )
                    with progress._lock:
                        progress.last_message = str(err)
                    if mailbox is not None:
                        mailbox.write(
                            lead_key,
                            create_message(from_agent=name, text=f"[budget-exceeded] {err}"),
                        )
                    raise err

                effective_timeout = (
                    turn_timeout_seconds
                    if turn_timeout_seconds is not None
                    else (
                        budget_tracker.worker_turn_timeout_seconds
                        if budget_tracker is not None
                        else 0.0
                    )
                )

                # 执行一个完整的 agent turn（带可选单轮超时与全局预算熔断）
                coro = agent.run_to_completion(
                    next_prompt if next_prompt else "",
                    conv,
                    event_callback=_on_event,
                )
                active_turn_task = asyncio.create_task(coro)
                try:
                    if effective_timeout and effective_timeout > 0:
                        result = await asyncio.wait_for(
                            active_turn_task, timeout=effective_timeout
                        )
                    else:
                        result = await active_turn_task
                except asyncio.TimeoutError:
                    progress.status = "failed"
                    err = WorkerTimeoutError(name, effective_timeout)
                    with progress._lock:
                        progress.last_message = str(err)
                    if mailbox is not None:
                        mailbox.write(
                            lead_key,
                            create_message(from_agent=name, text=f"[timeout] {err}"),
                        )
                    raise err from None
                except asyncio.CancelledError:
                    if budget_tripped and budget_tracker is not None:
                        progress.status = "stopped"
                        err = TeamBudgetExceededError(
                            team_name or budget_tracker.team_name,
                            budget_tracker.total_tokens,
                            budget_tracker.max_total_tokens,
                        )
                        with progress._lock:
                            progress.last_message = str(err)
                        if mailbox is not None:
                            mailbox.write(
                                lead_key,
                                create_message(
                                    from_agent=name,
                                    text=f"[budget-exceeded] {err}",
                                ),
                            )
                        raise err from None
                    raise
                finally:
                    if active_turn_task is not None and not active_turn_task.done():
                        active_turn_task.cancel()
                    active_turn_task = None
                next_prompt = ""

                # 每轮结束后持久化队友对话记录，便于事后回溯与恢复
                if team_name:
                    try:
                        from mewcode.teams.transcript import save_transcript

                        save_transcript(team_name, key, conv)
                    except Exception as exc:
                        log.warning("Failed to save teammate transcript for %s: %s", key, exc)

                # 没有 mailbox 时退化为单次执行（向后兼容旧调用方式）
                if mailbox is None:
                    progress.status = "completed"
                    return result

                # 更新进度状态
                if idle_reason == "failed":
                    progress.status = "failed"
                else:
                    progress.status = "idle"

                # 计划模式的队友：一轮跑完意味着它调了 ExitPlanMode，计划已经落到磁盘。
                # 把计划交给 lead 审批，通过了才解除只读限制开始动手。
                # 放在 idle 通知之前：这时候队友不是闲着等派活，而是卡在审批上，
                # 发一条 "available" 会让 lead 误以为可以塞新任务过来。
                if _plan_mode_active(agent):
                    next_prompt, approval_shutdown = await _run_plan_approval(
                        mailbox, lead_key, name, agent, progress, inbox_key=key,
                    )
                    if approval_shutdown is not None:
                        # 审批被 shutdown 中止：应答后直接收工，不再等批复
                        if approval_shutdown.type == protocol.SHUTDOWN_REQUEST:
                            mailbox.write(lead_key, protocol.shutdown_response(
                                name, lead_key, protocol.request_id_of(approval_shutdown),
                                True, "acknowledged, shutting down (plan approval aborted)",
                            ))
                        progress.status = "completed"
                        return result
                    continue

                # 进入 idle 前触发 teammate_idle 质量门禁钩子：未通过则把反馈打回让队友继续修复
                import inspect

                hook_engine = getattr(agent, "hook_engine", None)
                gate_fn = getattr(hook_engine, "run_gate_hooks", None)
                if (
                    hook_engine is not None
                    and inspect.iscoroutinefunction(gate_fn)
                    and idle_gate_rejections < max_idle_gate_rejections
                ):
                    from mewcode.hooks.events import LifecycleEvent
                    from mewcode.hooks.models import HookContext

                    idle_ctx = HookContext(
                        event_name=LifecycleEvent.TEAMMATE_IDLE.value,
                        agent_id=key,
                        agent_name=name,
                        team_name=team_name,
                        message=result or "",
                    )
                    rejection = await gate_fn(
                        LifecycleEvent.TEAMMATE_IDLE.value, idle_ctx
                    )
                    if rejection is not None:
                        idle_gate_rejections += 1
                        progress.status = "running"
                        next_prompt = (
                            f"[teammate_idle gate rejected ({idle_gate_rejections}/{max_idle_gate_rejections})]\n"
                            f"{rejection}\n"
                            "Please address the issue above before going idle."
                        )
                        continue
                idle_gate_rejections = 0

                # 通知 lead 本轮已完成。写到 lead 实际读取的邮箱键（lead_agent_id）：
                # lead 侧 drain_lead_mailbox / SendMessage 都按 lead_agent_id 存取，
                # 外部 worker 进程用同一个键才能让 idle 通知回传到 lead。
                mailbox.write(
                    lead_key,
                    _create_idle_notification(name, idle_reason),
                )
                idle_reason = "available"

                # 轮询等待 lead 下发新任务或 shutdown 指令
                new_prompt, shutdown = await _wait_for_next_prompt_or_shutdown(
                    mailbox, key,
                )
                if shutdown is not None:
                    # 收工前先给 lead 一个明确答复，让它知道可以回收窗格了。
                    # 队友这里一律同意：它已经处在空闲轮询里，手上没有干到一半的活。
                    if shutdown.type == protocol.SHUTDOWN_REQUEST:
                        mailbox.write(lead_key, protocol.shutdown_response(
                            name, lead_key, protocol.request_id_of(shutdown),
                            True, "acknowledged, shutting down",
                        ))
                    progress.status = "completed"
                    return result

                next_prompt = new_prompt

        except asyncio.CancelledError:
            progress.status = "stopped"
            raise
        except TeamBudgetExceededError:
            progress.status = "stopped"
            raise
        except Exception:
            progress.status = "failed"
            raise
        finally:
            close = getattr(agent, "close_executions", None)
            if close:
                await close()

    task = asyncio.create_task(_run(), name=f"teammate-{name}")
    log.info("Spawned in-process teammate %s (verb=%s)", name, progress.spinner_verb)
    return InProcessTeammateHandle(agent=agent, task=task, name=name, progress=progress)
