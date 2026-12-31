from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from mewcode.permissions.dangerous import DangerousCommandDetector, is_safe_command
from mewcode.permissions.modes import DecisionEffect, PermissionMode, mode_decide
from mewcode.permissions.rules import Rule, RuleEngine, evaluate_rules, extract_content
from mewcode.permissions.sandbox import PathSandbox
from mewcode.sandbox import SandboxUnavailableError, require_available_sandbox
from mewcode.tools.base import Tool

_PLAN_MODE_ALLOWED_TOOLS = frozenset(
    {"Agent", "ToolSearch", "AskUserQuestion", "ExitPlanMode", "RecordDecision"}
)
# mcp_call 刻意不进 plan 白名单：ToolSearch 只是读 schema，而 mcp_call 会真的
# 打到外部服务、可能改状态，plan 模式下仍要按权限规则逐个确认。
# RecordDecision 只写内部 sidecar、不碰用户代码，规划阶段正是产生决策的阶段，故放行。


@dataclass
class Decision:
    effect: DecisionEffect
    reason: str


class PermissionChecker:


    def __init__(
        self,
        detector: DangerousCommandDetector,
        sandbox: PathSandbox,
        rule_engine: RuleEngine,
        mode: PermissionMode = PermissionMode.DEFAULT,
        sandbox_enabled: bool = False,
        sandbox_deny: bool = False,
    ) -> None:
        self.detector = detector
        self.sandbox = sandbox
        self.rule_engine = rule_engine
        self.mode = mode
        self.plan_file_path: str = ""
        # 请求对实际受 OS 沙箱保护的 Bash 自动放行；此标志本身不是隔离证明。
        self.sandbox_enabled = sandbox_enabled
        # 路径沙箱越界直接 deny（O3）：队友 / worktree 子 Agent 自治场景
        # 无人可确认，ask 没有意义，BYPASS 也不该放行越界写。
        # 只影响文件类工具的 Layer 2 判定；command 类（含 EnterWorktree）不受影响。
        self.sandbox_deny = sandbox_deny

    @staticmethod
    def describe_tool_action(tool_name: str, arguments: dict[str, Any]) -> str:
        """为 HITL 确认生成人类可读的操作描述。"""
        content = extract_content(tool_name, arguments)
        if content:
            return content
        # 无法从标准字段提取时，拼接参数摘要
        parts = []
        for k, v in arguments.items():
            sv = str(v)
            if len(sv) > 80:
                sv = sv[:77] + "..."
            parts.append(f"{k}={sv}")
        return ", ".join(parts) if parts else tool_name


    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        content = extract_content(tool.name, arguments)
        plan_file_write = (
            self.mode == PermissionMode.PLAN
            and tool.name in ("WriteFile", "EditFile")
            and bool(content)
            and self._is_plan_file(content)
        )

        # 规则快照按需取一次；复合命令逐条检查子命令时共用同一份快照。
        snapshot: list[Rule] | None = None

        def rules() -> list[Rule]:
            nonlocal snapshot
            if snapshot is None:
                snapshot = self.rule_engine.snapshot()
            return snapshot

        # Layer 0: Plan 模式例外放行
        if self.mode == PermissionMode.PLAN:
            if tool.name in _PLAN_MODE_ALLOWED_TOOLS:
                return Decision(effect="allow", reason="Plan mode: allowed tool")

        # Layer 0b: 内部 sidecar 自动放行（仅非 Plan 模式；Plan 模式已在 Layer 0 白名单处理）
        if getattr(tool, "internal_sidecar", False):
            return Decision(effect="allow", reason="内部 sidecar 工具自动放行")

        # Only Bash uses sandbox.wrap(). Other command tools cannot inherit its
        # automatic permission, and a requested but missing backend must fail closed.
        command_is_sandboxed = False
        if tool.name == "Bash":
            backend = getattr(tool, "sandbox", None)
            config = getattr(tool, "sandbox_config", None)
            if backend is not None or config is not None:
                try:
                    require_available_sandbox(backend, config)
                except SandboxUnavailableError as exc:
                    return Decision(effect="deny", reason=str(exc))
                command_is_sandboxed = True

        # Layer 1b: 危险命令黑名单（仅 Bash）
        if tool.category == "command":
            hit, reason = self.detector.detect(content)
            if hit:
                return Decision(effect="deny", reason=f"危险命令拦截: {reason}")

        # Layer 1c: OS 沙箱自动放行
        # Bash 实际挂载可用沙箱时，通过危险命令检查后才可自动放行——
        # 内核级隔离会阻止越权写入，无需再弹确认。
        # 拆分复合命令逐条检查，防止通过命令拼接绕过权限检查，
        # deny 规则和 ask 规则不受沙箱影响。
        if self.sandbox_enabled and command_is_sandboxed:
            import re
            subcommands = [s.strip() for s in re.split(r'\s*(?:&&|\|\||[;|])\s*', content) if s.strip()]
            if not subcommands:
                subcommands = [content]
            has_ask = False
            for sub in subcommands:
                rule_result = evaluate_rules(rules(), tool.name, sub)
                if rule_result == "deny":
                    return Decision(effect="deny", reason="权限规则拒绝")
                if rule_result == "ask":
                    has_ask = True
            if has_ask:
                return Decision(effect="ask", reason="权限规则要求确认")
            return Decision(effect="allow", reason="OS 沙箱自动放行")

        # Layer 2: 路径沙箱（仅文件类工具）
        if tool.category in ("read", "write") and content:
            # 受保护路径优先判定：写入权限配置或 Skill 定义一律拒绝，bypass 模式同样拦截
            if tool.category == "write":
                ok, reason = self.sandbox.check_deny_write(content)
                if not ok:
                    return Decision(effect="deny", reason=f"受保护路径: {reason}")
            ok, reason = self.sandbox.check(content)
            if not ok:
                if self.sandbox_deny:
                    return Decision(effect="deny", reason=f"路径沙箱拦截（隔离区硬边界）: {reason}")
                if self.mode != PermissionMode.BYPASS:
                    return Decision(effect="ask", reason=f"路径沙箱拦截: {reason}")

        # Layer 3: 规则引擎匹配
        rule_result = evaluate_rules(rules(), tool.name, content)
        if rule_result == "allow":
            return Decision(effect="allow", reason="权限规则放行")
        if rule_result == "ask":
            return Decision(effect="ask", reason="权限规则要求确认")
        if rule_result == "deny":
            return Decision(effect="deny", reason="权限规则拒绝")

        # 安全命令只在危险检查和显式权限规则之后快捷放行。
        if tool.category == "command" and is_safe_command(content):
            return Decision(effect="allow", reason="Safe read-only command")

        # Plan 只自动允许写入当前计划文件；路径边界和用户规则仍优先。
        if plan_file_write:
            return Decision(effect="allow", reason="Plan mode: plan file write")

        # Layer 4: 权限模式兜底判定
        effect = mode_decide(self.mode, tool.category)
        if effect == "allow":
            return Decision(effect="allow", reason=f"权限模式 {self.mode.value} 放行")
        if effect == "deny":
            return Decision(effect="deny", reason=f"权限模式 {self.mode.value} 拒绝")

        # Layer 5: 触发人工确认（HITL）
        return Decision(effect="ask", reason="需要用户确认")


    def _is_plan_file(self, target_path: str) -> bool:
        if not self.plan_file_path or not target_path:
            return False
        try:
            target = os.path.expanduser(target_path)
            plan = os.path.expanduser(self.plan_file_path)
            if not os.path.isabs(target):
                target = os.path.join(str(self.sandbox.project_root), target)
            if not os.path.isabs(plan):
                plan = os.path.join(str(self.sandbox.project_root), plan)
            abs_target = os.path.normcase(os.path.realpath(target))
            abs_plan = os.path.normcase(os.path.realpath(plan))
            return abs_target == abs_plan
        except (OSError, RuntimeError, TypeError, ValueError):
            return False
