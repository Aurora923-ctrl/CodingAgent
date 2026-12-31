"""轻量级运行时轨迹督导器（TrajectoryGuard）。

在 Agent 主循环外部以确定性规则监控长程轨迹退化：
1. Doom-Loop 检测：同一 (tool_name, canonical_args) 连续失败达到阈值，或连续多轮
   所有工具调用均失败时，产出高优先级认知打断提醒，迫使模型停止盲试并切换方案；
2. 成本 / Token 预算护栏：可选配置 max_cost_usd 或 max_total_tokens，达到 85%
   注入收敛提醒，达到 100% 优雅熔断。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class GuardAction:
    kind: Literal["intervene", "warn", "halt"]
    reason: str
    message: str


def _call_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    try:
        raw = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        raw = repr(arguments)
    digest = hashlib.sha256(f"{tool_name}:{raw}".encode("utf-8")).hexdigest()[:16]
    return f"{tool_name}:{digest}"


class TrajectoryGuard:
    def __init__(
        self,
        *,
        max_identical_failures: int = 3,
        max_consecutive_error_turns: int = 5,
        max_cost_usd: float | None = None,
        max_total_tokens: int | None = None,
        warn_ratio: float = 0.85,
    ) -> None:
        self.max_identical_failures = max(2, max_identical_failures)
        self.max_consecutive_error_turns = max(2, max_consecutive_error_turns)
        self.max_cost_usd = max_cost_usd
        self.max_total_tokens = max_total_tokens
        self.warn_ratio = warn_ratio

        self._last_failed_sig: str = ""
        self._identical_fail_streak: int = 0
        self._consecutive_error_turns: int = 0
        self._total_tokens: int = 0
        self._total_cost_usd: float = 0.0
        self._budget_warned: bool = False

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost_usd

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read: int = 0,
        cache_creation: int = 0,
    ) -> GuardAction | None:
        self._total_tokens += max(0, input_tokens) + max(0, output_tokens)
        if model:
            from mewcode.observability.pricing import estimate_cost

            self._total_cost_usd += estimate_cost(
                model, input_tokens, output_tokens, cache_read, cache_creation
            )

        if self.max_cost_usd is not None and self.max_cost_usd > 0:
            if self._total_cost_usd >= self.max_cost_usd:
                return GuardAction(
                    kind="halt",
                    reason="cost_budget_exceeded",
                    message=(
                        f"Session cost budget exceeded "
                        f"(${self._total_cost_usd:.4f} / ${self.max_cost_usd:.4f}). "
                        "Stopping execution to prevent runaway spend."
                    ),
                )
            if (
                not self._budget_warned
                and self._total_cost_usd >= self.max_cost_usd * self.warn_ratio
            ):
                self._budget_warned = True
                return GuardAction(
                    kind="warn",
                    reason="cost_budget_warning",
                    message=(
                        f"Cost budget warning: ${self._total_cost_usd:.4f} / "
                        f"${self.max_cost_usd:.4f} used. Wrap up remaining verification "
                        "and deliver your final response concisely."
                    ),
                )

        if self.max_total_tokens is not None and self.max_total_tokens > 0:
            if self._total_tokens >= self.max_total_tokens:
                return GuardAction(
                    kind="halt",
                    reason="token_budget_exceeded",
                    message=(
                        f"Session token budget exceeded "
                        f"({self._total_tokens:,} / {self.max_total_tokens:,} tokens). "
                        "Stopping execution."
                    ),
                )
            if (
                not self._budget_warned
                and self._total_tokens >= int(self.max_total_tokens * self.warn_ratio)
            ):
                self._budget_warned = True
                return GuardAction(
                    kind="warn",
                    reason="token_budget_warning",
                    message=(
                        f"Token budget warning: {self._total_tokens:,} / "
                        f"{self.max_total_tokens:,} tokens used. Converge and finish your task."
                    ),
                )
        return None

    def record_turn_tools(
        self, calls: list[tuple[str, dict[str, Any], bool]]
    ) -> GuardAction | None:
        if not calls:
            return None

        all_failed = all(is_err for _, _, is_err in calls)
        if all_failed:
            self._consecutive_error_turns += 1
        else:
            self._consecutive_error_turns = 0

        repeated_tool: str | None = None
        for tool_name, args, is_err in calls:
            if not is_err:
                self._last_failed_sig = ""
                self._identical_fail_streak = 0
                continue
            sig = _call_signature(tool_name, args)
            if sig == self._last_failed_sig:
                self._identical_fail_streak += 1
            else:
                self._last_failed_sig = sig
                self._identical_fail_streak = 1
            if self._identical_fail_streak >= self.max_identical_failures:
                repeated_tool = tool_name

        if repeated_tool is not None:
            streak = self._identical_fail_streak
            self._identical_fail_streak = 0
            return GuardAction(
                kind="intervene",
                reason="identical_tool_failure_loop",
                message=(
                    f"Loop guard triggered: '{repeated_tool}' failed {streak} times "
                    "in a row with identical arguments. STOP repeating the same call. "
                    "Re-read the error message, inspect the actual state, record the rejected "
                    "approach if appropriate, and switch to a different strategy."
                ),
            )

        if self._consecutive_error_turns >= self.max_consecutive_error_turns:
            turns = self._consecutive_error_turns
            self._consecutive_error_turns = 0
            return GuardAction(
                kind="intervene",
                reason="consecutive_error_turns",
                message=(
                    f"Loop guard triggered: tool calls have failed for {turns} consecutive turns. "
                    "Pause and reassess your root-cause hypothesis before issuing further edits or commands."
                ),
            )

        return None
