from __future__ import annotations

from mewcode.commands.registry import Command, CommandContext, CommandType
from mewcode.conversation import ConversationManager


async def handle_session(ctx: CommandContext) -> None:
    sm = ctx.session_manager
    if sm is None:
        ctx.ui.add_system_message("会话管理器未初始化")
        return

    parts = ctx.args.split(None, 1)
    sub = parts[0] if parts else ""

    if sub == "":
        if ctx.session:
            m = ctx.session.meta
            ts = m.last_active.strftime("%Y-%m-%d %H:%M")
            ctx.ui.add_system_message(
                f"当前会话: {m.id}\n"
                f"  标题: {m.title or '(未命名)'}\n"
                f"  消息: {m.message_count} 条\n"
                f"  Token: {m.total_tokens:,}\n"
                f"  最后活跃: {ts}"
            )
        else:
            ctx.ui.add_system_message("当前没有活跃会话")
        return

    if sub == "list":
        metas = sm.list()
        if not metas:
            ctx.ui.add_system_message("没有已保存的会话。")
            return
        lines: list[str] = ["会话列表："]
        for m in metas[:10]:
            ts = m.last_active.strftime("%Y-%m-%d %H:%M")
            title = m.title or "(未命名)"
            lines.append(f"  {m.id}  {title}  [{m.message_count} msgs, {ts}]")
        ctx.ui.add_system_message("\n".join(lines))

    elif sub == "resume":
        session_id = parts[1].strip() if len(parts) > 1 else ""
        if not session_id:
            metas = sm.list()
            if not metas:
                ctx.ui.add_system_message("没有已保存的会话。")
                return
            lines: list[str] = ["可恢复的会话（使用 /session resume <id> 或 /session resume <序号>）："]
            for i, m in enumerate(metas[:15], 1):
                ts = m.last_active.strftime("%Y-%m-%d %H:%M")
                title = m.title or "(未命名)"
                lines.append(f"  {i}. [{m.id[:8]}]  {title}  ({m.message_count} msgs, {ts})")
            ctx.ui.add_system_message("\n".join(lines))
            ctx.config["_resume_candidates"] = [m.id for m in metas[:15]]
            return
        candidates = ctx.config.get("_resume_candidates", [])
        if session_id.isdigit() and candidates:
            idx = int(session_id) - 1
            if 0 <= idx < len(candidates):
                session_id = candidates[idx]
        result = sm.resume(session_id)
        if result is None:
            ctx.ui.add_system_message(f"会话未找到: {session_id}")
            return
        if ctx.session:
            ctx.session.close()
        ctx.config["set_session"](result.session)
        conv = ConversationManager()
        for msg in result.messages:
            conv.history.append(msg)
        ctx.config["set_conversation"](conv)
        if ctx.agent:
            ctx.agent._loop_count = 0
            work_dir = getattr(ctx.agent, "work_dir", None) or getattr(
                ctx.agent, "_work_dir", "."
            )
            # 用恢复的 session ID 重建决策日志 sidecar 并回写工具引用，
            # 构造即从该会话的 decision-log.jsonl 加载历史决策
            from mewcode.decisionlog import DecisionLogStore
            decision_store = DecisionLogStore(
                work_dir, result.session.session_id
            )
            ctx.agent.decision_store = decision_store
            for tool in ctx.agent.registry.list_tools():
                if hasattr(tool, "store"):
                    tool.store = decision_store

            # 同步滚动会话笔记与动态指令追踪，并把恢复出的笔记/决策注入上下文
            restored_sections: list[str] = []
            existing_joined = "\n".join(m.content for m in conv.history)
            sm_mgr = getattr(ctx.agent, "session_memory", None)
            if sm_mgr is not None:
                sm_mgr.set_session_id(result.session.session_id)
                note = sm_mgr.load()
                if note and note not in existing_joined:
                    restored_sections.append(
                        "## 恢复的会话笔记（Session Memory）\n\n" + note
                    )
            decision_section = decision_store.render_for_compact()
            if decision_section and "## 关键决策记录" not in existing_joined:
                restored_sections.append(decision_section)
            if restored_sections:
                conv.add_system_reminder(
                    "以下是本会话持久化保存的工作记忆与关键决策，请在继续工作时遵循：\n\n"
                    + "\n\n---\n\n".join(restored_sections)
                )
            dyn = getattr(ctx.agent, "dynamic_instructions", None)
            if dyn is not None:
                dyn.reset()
        await ctx.config["render_restored"](result.messages)
        ctx.ui.add_system_message(
            f"会话已恢复: {session_id} ({result.session.meta.message_count} msgs)"
        )


    elif sub == "new":
        if ctx.session:
            ctx.session.close()
        new_session = sm.create()
        ctx.config["set_session"](new_session)
        ctx.config["set_conversation"](ConversationManager())
        if ctx.agent:
            ctx.agent._loop_count = 0
            work_dir = getattr(ctx.agent, "work_dir", None) or getattr(
                ctx.agent, "_work_dir", "."
            )
            # 新会话重建空的决策日志 sidecar（新会话无历史文件，加载为空）并回写引用
            from mewcode.decisionlog import DecisionLogStore
            decision_store = DecisionLogStore(
                work_dir, new_session.session_id
            )
            ctx.agent.decision_store = decision_store
            for tool in ctx.agent.registry.list_tools():
                if hasattr(tool, "store"):
                    tool.store = decision_store
            sm_mgr = getattr(ctx.agent, "session_memory", None)
            if sm_mgr is not None:
                sm_mgr.set_session_id(new_session.session_id)
            dyn = getattr(ctx.agent, "dynamic_instructions", None)
            if dyn is not None:
                dyn.reset()
        ctx.config["clear_chat"]()
        ctx.ui.add_system_message(f"新会话已创建: {new_session.session_id}")

    elif sub == "delete":
        session_id = parts[1].strip() if len(parts) > 1 else ""
        if not session_id:
            ctx.ui.add_system_message("用法: /session delete <id>")
            return
        if ctx.session and ctx.session.session_id == session_id:
            ctx.ui.add_system_message("不能删除当前活跃的会话。")
            return
        if sm.delete(session_id):
            ctx.ui.add_system_message(f"会话已删除: {session_id}")
        else:
            ctx.ui.add_system_message(f"会话未找到: {session_id}")


    else:
        ctx.ui.add_system_message(
            "用法: /session [list | resume <id> | new | delete <id>]"
        )


SESSION_COMMAND = Command(
    name="session",
    description="会话管理",
    usage="/session [list | resume <id> | new | delete <id>]",
    type=CommandType.LOCAL,
    handler=handle_session,
)

