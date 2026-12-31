""" /decisions 命令：用户审计与纠错入口。

决策日志此前只在内部 sidecar 中维护、压缩时自动注入，用户无法查看 Agent 记了
什么，也无法纠正一条已经过期或错误的决策。本命令提供只读审计（list/show）与
纠错（invalidate）能力，让结构化决策对用户透明、可干预。
"""

from __future__ import annotations

from mewcode.commands.registry import Command, CommandContext, CommandType


async def handle_decisions(ctx: CommandContext) -> None:
    store = getattr(ctx.agent, "decision_store", None)
    if store is None:
        ctx.ui.add_system_message("决策日志未初始化")
        return

    parts = ctx.args.split()
    sub = parts[0] if parts else "list"

    if sub in ("list", "ls"):
        records = store.all()
        if not records:
            ctx.ui.add_system_message("当前会话还没有决策记录。")
            return
        lines = [f"决策记录（共 {len(records)} 条，按时间线）："]
        for r in records:
            src = f" | 来源={r.source}" if r.source != "main" else ""
            lines.append(
                f"  [{r.sequence}] {r.type.value} | {r.title} | "
                f"id={r.decision_id} | 状态={r.status.value}{src}"
            )
        lines.append(f"\n完整文件：{store._path.as_posix()}")
        ctx.ui.add_system_message("\n".join(lines))

    elif sub == "show":
        if len(parts) < 2:
            ctx.ui.add_system_message("用法: /decisions show <id>")
            return
        rec = store.get_record(parts[1])
        if rec is None:
            ctx.ui.add_system_message(f"未找到决策 id={parts[1]}")
            return
        ctx.ui.add_system_message(store.render_record(rec))

    elif sub in ("invalidate", "invalid"):
        if len(parts) < 2:
            ctx.ui.add_system_message("用法: /decisions invalidate <id>")
            return
        rec = store.mark_invalid(parts[1])
        if rec is None:
            ctx.ui.add_system_message(f"未找到决策 id={parts[1]}")
        else:
            ctx.ui.add_system_message(
                f"已将决策 [{rec.sequence}] {rec.title} 标记为失效，"
                "后续压缩不再注入该决策。"
            )

    else:
        ctx.ui.add_system_message(
            "用法: /decisions [list | show <id> | invalidate <id>]"
        )


DECISIONS_COMMAND = Command(
    name="decisions",
    description="查看与纠错决策日志",
    usage="/decisions [list | show <id> | invalidate <id>]",
    type=CommandType.LOCAL,
    handler=handle_decisions,
)
