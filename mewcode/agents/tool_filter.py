from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from mewcode.tools import ToolRegistry

if TYPE_CHECKING:
    from mewcode.agents.parser import AgentDef
    from mewcode.teams.manager import TeamManager

ALL_AGENT_DISALLOWED_TOOLS: frozenset[str] = frozenset({
    "TaskOutput",
    "ExitPlanMode",
    "EnterPlanMode",
    "Agent",
    "AskUserQuestion",
    "TaskStop",
    "Workflow",
})

CUSTOM_AGENT_DISALLOWED_TOOLS: frozenset[str] = frozenset({
    "TaskOutput",
    "ExitPlanMode",
    "EnterPlanMode",
    "Agent",
    "AskUserQuestion",
    "TaskStop",
    "Workflow",
})

ASYNC_AGENT_ALLOWED_TOOLS: frozenset[str] = frozenset({
    "ReadFile",
    "WebSearch",
    "TodoWrite",
    "Grep",
    "WebFetch",
    "Glob",
    "Bash",
    "EditFile",
    "WriteFile",
    "NotebookEdit",
    "Skill",
    "LoadSkill",
    "SyntheticOutput",
    "ToolSearch",
    # ToolSearch 只负责把 schema 读出来，真正调用要靠 mcp_call，
    # 两个得成对放行，否则子 Agent 看得见工具却调不动
    "mcp_call",
    "EnterWorktree",
    "ExitWorktree",
    # 后台长驻任务的管理工具：与 Bash 成对放行，子 Agent/队友才能查看和终止
    "BashOutput",
    "BashKill",
    # 结构化决策日志：子 Agent/队友可记录与查询决策，共享同一 sidecar
    "RecordDecision",
    "ListDecisions",
})

TEAMMATE_COORDINATION_TOOLS: frozenset[str] = frozenset({
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskUpdate",
    "SendMessage",
})

# 队友在协作工具之外额外被挡掉的工具：
# - TeamCreate / TeamDelete：团队管理由 Lead 负责；
# - EnterWorktree / ExitWorktree：队友已在专属 worktree 沙箱里，禁止套娃建 worktree；
# - CronCreate / CronDelete / CronList：临时队友按任务生命周期退出，不应私自留存定时任务。
TEAMMATE_DISALLOWED_TOOLS: frozenset[str] = frozenset({
    "TeamCreate",
    "TeamDelete",
    "EnterWorktree",
    "ExitWorktree",
    "CronCreate",
    "CronDelete",
    "CronList",
})

IN_PROCESS_TEAMMATE_ALLOWED_TOOLS: frozenset[str] = (
    (ASYNC_AGENT_ALLOWED_TOOLS - TEAMMATE_DISALLOWED_TOOLS) | TEAMMATE_COORDINATION_TOOLS
)

# Coordinator 模式把 Lead 的工具集收窄到纯调度。
#
# 划线的标准不是「读」和「写」，而是这个工具会不会把大段内容灌进 Lead 的上下文。
# Lead 的上下文要装任务分解、队员状态和消息记录，一旦它能直接读文件、跑命令，
# 模型就会忍不住自己去查，几千行代码进来，真正该留给调度的空间就没了。
# 所以 ReadFile / Glob / Grep / Bash 都不在这里：需要看代码就派队员去看。
#
# 共享任务板（TaskCreate/Get/List/Update）输出精简，放给 Lead 用于拆解带依赖的 DAG 任务表并跟进进度。
# TeamDelete 必须留着，让 Lead 在任务完成后能收尾解散团队。
# Coordinator 模式由启动配置决定，不随 TeamCreate / TeamDelete 动态切换。
COORDINATOR_MODE_ALLOWED_TOOLS: frozenset[str] = frozenset({
    "Agent",
    "SendMessage",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskUpdate",
    "TaskStop",
    "SyntheticOutput",
    "TeamDelete",
    "WorktreeDiff",
    "WorktreeIntegrate",
})


def _is_mcp_tool(name: str) -> bool:
    return name.startswith("mcp__")


def resolve_agent_tools(
    parent_registry: ToolRegistry,
    definition: AgentDef,
    is_background: bool = False,
) -> ToolRegistry:
    all_tools = {t.name: t for t in parent_registry.list_tools()}

    # 第 0 层：MCP 工具始终放行，先分离出来再做后续过滤
    mcp_tools = {name: tool for name, tool in all_tools.items() if _is_mcp_tool(name)}
    all_tools = {name: tool for name, tool in all_tools.items() if not _is_mcp_tool(name)}

    # 第 1 层：全局禁用工具
    for name in ALL_AGENT_DISALLOWED_TOOLS:
        all_tools.pop(name, None)

    # 第 2 层：自定义 agent 额外限制
    if definition.source in ("project", "user", "plugin"):
        for name in CUSTOM_AGENT_DISALLOWED_TOOLS:
            all_tools.pop(name, None)

    # 第 3 层：后台任务白名单
    if is_background:
        all_tools = {
            name: tool
            for name, tool in all_tools.items()
            if name in ASYNC_AGENT_ALLOWED_TOOLS
        }

    # 第 4 层：按 agent 定义中的禁用/允许列表过滤
    if definition.disallowed_tools:
        for name in definition.disallowed_tools:
            all_tools.pop(name, None)

    if definition.tools:
        allowed_set = set(definition.tools)
        all_tools = {
            name: tool
            for name, tool in all_tools.items()
            if name in allowed_set
        }

    filtered = ToolRegistry()
    for tool in mcp_tools.values():
        filtered.register(tool)
    for tool in all_tools.values():
        filtered.register(tool)
    return filtered


def build_teammate_tools(
    parent_registry: ToolRegistry,
    team_manager: TeamManager,
    team_name: str,
    agent_id: str,
    agent_name: str,
    backend_type: str,
    definition: AgentDef | None = None,
    work_dir: str = "",
    hook_engine: Any = None,
) -> ToolRegistry:
    from mewcode.teams.models import BackendType
    from mewcode.tools.send_message import SendMessageTool
    from mewcode.tools.task_create import TaskCreateTool
    from mewcode.tools.task_get import TaskGetTool
    from mewcode.tools.task_list import TaskListTool
    from mewcode.tools.task_update import TaskUpdateTool

    if backend_type == BackendType.IN_PROCESS.value:
        all_tools = {t.name: t for t in parent_registry.list_tools()}
        filtered = {
            name: tool
            for name, tool in all_tools.items()
            if name in IN_PROCESS_TEAMMATE_ALLOWED_TOOLS
        }
    else:
        # 窗格队友整份继承，再挡掉两类：任何子 Agent 都不该有的，以及团队成员管理工具
        filtered = {
            name: tool
            for name, tool in ((t.name, t) for t in parent_registry.list_tools())
            if name not in ALL_AGENT_DISALLOWED_TOOLS
            and name not in TEAMMATE_DISALLOWED_TOOLS
        }

    # 应用 agent 定义中的工具限制
    if definition is not None:
        if definition.disallowed_tools:
            for name in definition.disallowed_tools:
                filtered.pop(name, None)
        if definition.tools:
            allowed_set = set(definition.tools) | TEAMMATE_COORDINATION_TOOLS
            filtered = {
                name: tool
                for name, tool in filtered.items()
                if name in allowed_set
            }

    coordination_tools = [
        TaskCreateTool(team_manager, team_name, agent_name),
        TaskGetTool(team_manager, team_name),
        TaskListTool(team_manager, team_name),
        TaskUpdateTool(team_manager, team_name, hook_engine=hook_engine, agent_name=agent_name),
        SendMessageTool(team_manager, team_name, agent_id, agent_name),
    ]

    registry = ToolRegistry()
    for tool in filtered.values():
        registry.register(tool)
    for tool in coordination_tools:
        registry.register(tool)

    # 有 cwd / 路径状态的工具按队友 worktree 克隆，其余无状态工具继续共享。
    # 窗格后端进程 CWD 已是 worktree，绑定后是双保险（防 cd 漂移）。
    if work_dir:
        registry = clone_tools_for_workdir(registry, work_dir)

    return registry


# 需要按 work_dir 克隆的工具：文件五件套有相对路径解析状态，Bash 有 cwd 状态。
# 其余工具（ToolSearch、MCP 包装、协调工具等）无 cwd 状态，共享实例即可。
CLONE_FOR_WORKDIR_TOOLS: frozenset[str] = frozenset({
    "ReadFile", "WriteFile", "EditFile", "Glob", "Grep", "Bash",
})


def clone_tools_for_workdir(registry: ToolRegistry, work_dir: str) -> ToolRegistry:
    """把有 cwd / 路径状态的工具克隆一份并绑到指定 work_dir。

    修复 D3：in-process 队友此前共享 lead 的工具实例——文件工具相对路径按
    进程 CWD（lead 目录）解析、Bash.cwd_provider 指向 lead，队友的写操作
    实际落在主仓库，而 PathSandbox(wt) 检查的却是 worktree 里的同名路径，
    检查与执行不是同一个文件。克隆后两者对齐。

    每个队友一份全新 FileStateCache（read-before-edit 按 worktree 独立
    enforcement，不吃 lead 的已读记录）；file_history=None（队友不接入
    lead 的文件历史）。Bash 的 job_manager 保持共享
    （job_id 全局唯一，cwd 在 start 时固化）。
    """
    import copy

    from mewcode.tools.file_state_cache import FileStateCache

    state_cache = FileStateCache()
    cloned = ToolRegistry()
    for tool in registry.list_tools():
        if tool.name not in CLONE_FOR_WORKDIR_TOOLS:
            cloned.register(tool)
            continue
        clone = copy.copy(tool)
        clone.work_dir = work_dir
        if tool.name in ("ReadFile", "WriteFile", "EditFile"):
            clone._state_cache = state_cache
        if tool.name in ("WriteFile", "EditFile"):
            clone.file_history = None
        if tool.name == "Bash":
            clone.cwd_provider = lambda wd=work_dir: wd
            if clone.sandbox_config is not None and clone.sandbox_config.allow_write:
                from mewcode.sandbox import default_sandbox_config

                clone.sandbox_config = copy.copy(clone.sandbox_config)
                clone.sandbox_config.allow_write = [work_dir]
                task_policy = default_sandbox_config(work_dir, clone.sandbox_config.network_enabled)
                # A worktree worker must not inherit path masks for the lead's
                # workspace. Its narrowed filesystem grant already excludes it.
                clone.sandbox_config.deny_paths = task_policy.deny_paths
                clone.sandbox_config.deny_write = task_policy.deny_write
                root = Path(work_dir).resolve()
                parent_root = Path(tool.sandbox_config.allow_write[0]).resolve()
                protected_names = ("config.yaml", "permissions.local.yaml")
                clone.sandbox_config.deny_write = list(dict.fromkeys([
                    *clone.sandbox_config.deny_write,
                    *(str(root / ".mewcode" / name) for name in protected_names),
                ]))
                readonly_targets = list(clone.sandbox_config.allow_readonly)
                for name in ("node_modules", ".venv", "vendor"):
                    candidate = root / name
                    expected = parent_root / name
                    if candidate.is_symlink() and expected.exists():
                        try:
                            if candidate.resolve() == expected.resolve():
                                readonly_targets.append(str(expected.resolve()))
                        except OSError:
                            continue
                clone.sandbox_config.allow_readonly = list(dict.fromkeys(readonly_targets))
        cloned.register(clone)
    cloned.copy_runtime_state_from(registry)
    return cloned


def clone_registry_for_fork(
    parent_registry: ToolRegistry, child_agent: Any | None = None
) -> ToolRegistry:
    """Fork 专用：复制父注册表的全部工具，不做任何过滤。

    遇到 AgentTool 实例时浅复制并标记 query_source，
    确保 fork 子 Agent 不能再次 fork（运行时拦截），
    同时保持工具定义与父 Agent 字节一致以命中 prompt cache。
    """
    import copy

    from mewcode.tools.agent_tool import FORK_QUERY_SOURCE

    forked = ToolRegistry()
    for tool in parent_registry.list_tools():
        if child_agent is not None:
            clone = copy.copy(tool)
            if tool.name == "Agent" and hasattr(clone, "query_source"):
                clone.query_source = FORK_QUERY_SOURCE
            if hasattr(clone, "_parent_agent"):
                clone._parent_agent = child_agent
            if hasattr(clone, "_registry"):
                clone._registry = forked
            forked.register(clone)
            continue
        if tool.name == "Agent" and hasattr(tool, "query_source"):
            clone = copy.copy(tool)
            clone.query_source = FORK_QUERY_SOURCE
            forked.register(clone)
        else:
            forked.register(tool)
    forked.copy_runtime_state_from(parent_registry)
    return forked


def apply_coordinator_filter(registry: ToolRegistry) -> ToolRegistry:
    # MCP 工具同样不放行：抓网页、查数据库这类返回值动辄几千 token，
    # 灌进 Lead 的上下文和让它自己读文件是一个性质，要用就派队员去用。
    all_tools = {t.name: t for t in registry.list_tools()}
    filtered = ToolRegistry()
    for name, tool in all_tools.items():
        if name in COORDINATOR_MODE_ALLOWED_TOOLS:
            filtered.register(tool)
    return filtered
