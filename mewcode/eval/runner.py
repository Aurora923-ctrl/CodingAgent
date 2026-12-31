"""EvalRunner：在隔离环境批量运行评测任务并为每个任务产出独立 Trace。

当前已接入：隔离、非交互执行、Trace 采集（M3）、客观 Checker（M4）与
LLM-as-Judge（M5，注入独立裁判时生效）。``success`` 表示流程是否正常跑完；
客观判定见 ``check_report.passed``，主观质量见 ``judge_report``。
指标聚合与报告（M6）在后续里程碑接入。
"""

from __future__ import annotations

import asyncio
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mewcode.agent import (
    Agent,
    CompactNotification,
    LLMRequestStart,
    LoopComplete,
    StreamText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
)
from mewcode.eval.isolation import IsolationBackend, WorktreeBackend
from mewcode.eval.checks import CheckReport, run_checks
from mewcode.eval.judge import LLMJudge, panel_agreement
from mewcode.eval.metrics import load_efficiency
from mewcode.eval.schema import EvalTask
from mewcode.observability import (
    JsonlExporter,
    ObservationRecorder,
    Resource,
)
from mewcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from mewcode.tools import create_default_registry


@dataclass
class EvalResult:
    task_id: str
    success: bool
    output_text: str
    error: str = ""
    trace_dir: str = ""
    worktree_path: str = ""
    check_report: dict | None = None
    judge_report: dict | None = None
    efficiency: dict | None = None


def _dict_to_event(payload: dict[str, Any]) -> Any:
    """把 run_to_completion 的 dict 回调转换为 AgentEvent，复用 recorder。"""
    etype = payload.get("type")

    if etype == "usage":
        usage = payload["usage"]
        return UsageEvent(
            input_tokens=usage["inputTokens"],
            output_tokens=usage["outputTokens"],
            cache_read=usage.get("cacheRead", 0),
            cache_creation=usage.get("cacheCreation", 0),
        )
    if etype == "llm_request_start":
        return LLMRequestStart()
    if etype == "stream_text":
        return StreamText(payload["text"])
    if etype == "tool_use":
        return ToolUseEvent(
            payload["toolName"], payload["toolId"], payload["args"]
        )
    if etype == "tool_result":
        from mewcode.tools.base import ToolErrorCode, ToolOutcome

        failed = bool(payload.get("isError", payload.get("is_error", False)))
        outcome = payload.get("outcome")
        error_code = payload.get("errorCode", payload.get("error_code"))
        if outcome is None:
            outcome = ToolOutcome.FAILED if failed else ToolOutcome.SUCCEEDED
        if error_code is None and failed:
            error_code = ToolErrorCode.EXECUTION_FAILED
        return ToolResultEvent(
            payload["toolId"],
            payload["toolName"],
            payload["output"],
            outcome,
            error_code,
            payload["elapsed"],
        )
    if etype == "compact":
        return CompactNotification(
            before_tokens=payload["beforeTokens"],
            message="context compacted",
            boundary=payload.get("boundary"),
        )
    if etype == "turn_complete":
        return TurnComplete(payload["turn"])
    if etype == "loop_complete":
        return LoopComplete(payload["turns"])
    return None


class _RecorderBridge:
    def __init__(self, recorder: ObservationRecorder) -> None:
        self._recorder = recorder

    def callback(self, payload: dict[str, Any]) -> None:
        event = _dict_to_event(payload)
        if event is None:
            return
        try:
            self._recorder.on_event(event)
        except Exception:
            pass


def _git_diff(work_dir: str, base_commit: str) -> str:
    """已跟踪文件相对 base_commit 的 diff，供 Judge 参考。"""
    result = subprocess.run(
        ["git", "diff", base_commit],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    return result.stdout or ""


class EvalRunner:
    def __init__(
        self,
        repo_root: str,
        client: Any,
        protocol: str,
        model: str,
        context_window: int = 200_000,
        concurrency: int = 1,
        backend: IsolationBackend | None = None,
        agent_factory: Callable[[str], Any] | None = None,
        judge: LLMJudge | None = None,
        judges: list[LLMJudge] | None = None,
        setup_timeout_seconds: int = 120,
        enable_sandbox: bool = False,
        sandbox_network_enabled: bool = False,
        trace_root: str | Path | None = None,
    ) -> None:
        self._repo_root = repo_root
        self._client = client
        self._protocol = protocol
        self._model = model
        self._context_window = context_window
        self._concurrency = concurrency
        self._backend = backend or WorktreeBackend(repo_root)
        self._agent_factory = agent_factory
        self._judge = judge
        self._setup_timeout_seconds = setup_timeout_seconds
        self._enable_sandbox = enable_sandbox
        self._sandbox_network_enabled = sandbox_network_enabled
        # Trace 统一写到被测 Worktree 之外的隔离目录，避免污染目标仓 git status / changed_files。
        self._trace_root = (
            Path(trace_root)
            if trace_root is not None
            else Path(repo_root) / ".mewcode" / "eval-traces"
        )
        # 统一裁判列表：judges 与单个 judge 合并；单裁判路径保持原有输出结构。
        panel = list(judges or [])
        if judge is not None:
            panel.append(judge)
        self._judges = panel

    def _make_default_agent(self, work_dir: str, session_id: str = "") -> Agent:
        from mewcode.config import SandboxAppConfig
        from mewcode.runtime import AgentSessionRuntime, RuntimeOptions

        sandbox_cfg = (
            SandboxAppConfig(
                enabled=True,
                auto_allow=True,
                network_enabled=self._sandbox_network_enabled,
            )
            if self._enable_sandbox
            else None
        )
        runtime = AgentSessionRuntime.build(
            RuntimeOptions(
                work_dir=work_dir,
                client=self._client,
                protocol=self._protocol,
                model=self._model,
                context_window=self._context_window,
                permission_mode=PermissionMode.BYPASS,
                load_permission_rules=False,
                sandbox_config=sandbox_cfg,
                session_id=session_id,
                enable_memory=False,
                enable_decision_log=True,
                enable_skills=True,
                enable_file_history=False,
                enable_agents_and_teams=False,
                enable_observability=False,
                observe_jobs=False,
            )
        )
        if self._enable_sandbox and runtime.sandbox_error:
            raise RuntimeError(
                f"Eval OS sandbox is enabled but unavailable: {runtime.sandbox_error}"
            )
        return runtime.agent

    # ------------------------------------------------------------------
    # 装配
    # ------------------------------------------------------------------

    @staticmethod
    def _build_permission_checker(work_dir: str) -> PermissionChecker:
        # 非交互评测固定 BYPASS，自动放行，避免卡在人工确认。
        return PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(work_dir),
            rule_engine=RuleEngine(),
            mode=PermissionMode.BYPASS,
        )

    def _build_resource(self, model: str, work_dir: str) -> Resource:
        return Resource(
            mewcode_version="0.2.0",
            python_version=platform.python_version(),
            os_name=platform.system(),
            os_version=platform.release(),
            architecture=platform.machine(),
            provider_name=self._protocol,
            protocol=self._protocol,
            model=model,
            work_dir=work_dir,
        )

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------

    async def run_single(self, task: EvalTask) -> EvalResult:
        env = await self._backend.create(task.id, task.base_commit)
        recorder: ObservationRecorder | None = None
        try:
            setup_timeout = (
                min(self._setup_timeout_seconds, task.timeout_seconds)
                if task.timeout_seconds > 0
                else self._setup_timeout_seconds
            )
            for command in task.setup:
                try:
                    proc = subprocess.run(
                        command,
                        shell=True,
                        cwd=env.path,
                        check=False,
                        timeout=setup_timeout,
                        capture_output=True,
                        text=True,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError(
                        f"Eval setup command timed out after {setup_timeout}s: {command}"
                    ) from exc
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()
                    raise RuntimeError(
                        f"Eval setup command failed (exit {proc.returncode}): {command}"
                        + (f" — {detail[:300]}" if detail else "")
                    )

            model = task.model or self._model
            resource = self._build_resource(model, env.path)
            exporter = JsonlExporter(
                session_id=task.id,
                work_dir=env.path,
                resource=resource,
                trace_root=self._trace_root,
            )
            recorder = ObservationRecorder(exporter)
            recorder.start(task.id, resource)
            bridge = _RecorderBridge(recorder)

            if self._agent_factory is not None:
                agent = self._agent_factory(env.path)
            else:
                agent = self._make_default_agent(env.path, session_id=task.id)
            agent.session_id = task.id

            try:
                output = await agent.run_to_completion(
                    task.prompt, event_callback=bridge.callback
                )
            finally:
                if self._agent_factory is None and getattr(agent, "job_manager", None) is not None:
                    from mewcode.jobs.runtime import close_runner

                    await close_runner(agent.job_manager, getattr(agent, "hook_engine", None))
            await recorder.aclose()

            check_report = run_checks(
                work_dir=env.path,
                config=task.checks,
                base_commit=task.base_commit,
                end_status="completed",
                timeout=task.timeout_seconds,
            )

            judge_report = None
            if self._judges:
                judge_scores = []
                for one_judge in self._judges:
                    score = await one_judge.score(
                        task_prompt=task.prompt,
                        agent_output=output,
                        diff=_git_diff(env.path, task.base_commit),
                        changed_files=check_report.changed_files,
                    )
                    judge_scores.append(score)

                if len(judge_scores) == 1:
                    # 单裁判：保持原有扁平结构，兼容既有指标与报告。
                    judge_report = judge_scores[0].to_dict()
                else:
                    # 裁判团：保留每个裁判明细、平均加权分与一致性校准。
                    agreement = panel_agreement(judge_scores)
                    weighted_values = [
                        s.weighted_score for s in judge_scores
                    ]
                    mean_weighted = round(
                        sum(weighted_values) / len(weighted_values), 4
                    )
                    pass_threshold = judge_scores[0].pass_threshold
                    judge_report = {
                        "judge_model": f"panel({len(judge_scores)})",
                        "weighted_score": mean_weighted,
                        "passed": mean_weighted >= pass_threshold,
                        "pass_threshold": pass_threshold,
                        "mean_weighted_score": mean_weighted,
                        "panel_agreement": agreement,
                        "judges": [
                            s.to_dict() for s in judge_scores
                        ],
                    }

            trace_dir = str(exporter.trace_dir)
            efficiency = load_efficiency(trace_dir, task.id)
            return EvalResult(
                task_id=task.id,
                success=True,
                output_text=output,
                trace_dir=trace_dir,
                worktree_path=env.path,
                check_report=check_report.to_dict(),
                judge_report=judge_report,
                efficiency=efficiency,
            )
        except Exception as exc:
            if recorder is not None:
                try:
                    await recorder.aclose()
                except Exception:
                    pass
            return EvalResult(
                task_id=task.id,
                success=False,
                output_text="",
                error=f"{type(exc).__name__}: {exc}",
                worktree_path=env.path,
                check_report=CheckReport(end_status="error").to_dict(),
            )
        finally:
            await self._backend.cleanup(env.name)

    async def run(self, tasks: list[EvalTask]) -> list[EvalResult]:
        semaphore = asyncio.Semaphore(self._concurrency)

        async def _guarded(task: EvalTask) -> EvalResult:
            async with semaphore:
                return await self.run_single(task)

        return await asyncio.gather(
            *(_guarded(task) for task in tasks)
        )
