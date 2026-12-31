"""决策日志离线 A/B 对照运行器。

运行：
    .venv\\Scripts\\python.exe -m evals.decision_ab.run_ab

两组对照使用同一脚本场景与同一有损摘要，仅差异在是否装配独立决策 sidecar：
- baseline：不注册决策工具，agent.decision_store 为 None
- treatment：完整装配决策日志

产出：
- evals/reports/decision-log-ab/ab_result.json
- evals/reports/decision-log-ab/ab_report.md
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from mewcode.agent import Agent
from mewcode.decisionlog import DecisionLogStore
from mewcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from mewcode.tools import create_default_registry
from mewcode.tools.list_decisions import ListDecisions
from mewcode.tools.record_decision import RecordDecision

from evals.decision_ab.scripted_client import ScriptedClient

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "decision-log-ab"
WORK_DIR = REPORT_DIR / "work"
CONTEXT_WINDOW = 40_000
TASK_PROMPT = "请修复并发扣库存的问题，并给出可靠的加锁方案。"


def _build_checker(work_dir: str) -> PermissionChecker:
    # 离线仿真固定 BYPASS，避免卡在人工确认
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(work_dir),
        rule_engine=RuleEngine(),
        mode=PermissionMode.BYPASS,
    )


def _build_agent(work_dir: str, enabled: bool) -> tuple[Agent, ScriptedClient]:
    client = ScriptedClient(decision_enabled=enabled)
    registry = create_default_registry()
    agent = Agent(
        client=client,
        registry=registry,
        protocol="anthropic",
        work_dir=work_dir,
        permission_checker=_build_checker(work_dir),
        context_window=CONTEXT_WINDOW,
        max_iterations=40,
    )
    store = None
    if enabled:
        store = DecisionLogStore(work_dir, "ab-session")
        registry.register(RecordDecision(store))
        registry.register(ListDecisions(store))
        agent.decision_store = store
    return agent, client, store


async def _run_group(name: str, enabled: bool) -> dict:
    group_dir = WORK_DIR / name
    if group_dir.exists():
        shutil.rmtree(group_dir)
    group_dir.mkdir(parents=True, exist_ok=True)

    agent, client, store = _build_agent(str(group_dir), enabled)
    output = await agent.run_to_completion(TASK_PROMPT)

    decision_section_chars = 0
    decision_count = 0
    if store is not None:
        decision_section_chars = len(store.render_for_compact())
        decision_count = len(store.all())

    return {
        "group": name,
        "decision_log_enabled": enabled,
        "compaction_triggered": client.compaction_seen,
        "repeated_rejected_attempts": client.repeated_dead_attempts,
        "main_llm_calls": client.main_calls,
        "fill_calls": client.fill_calls,
        "decision_records": decision_count,
        "decision_section_chars": decision_section_chars,
        "final_context_chars": client.final_context_chars,
        "extra_overhead_pct": (
            round(100.0 * decision_section_chars / client.final_context_chars, 2)
            if client.final_context_chars
            else 0.0
        ),
        "final_output": output,
    }


def _render_markdown(baseline: dict, treatment: dict) -> str:
    rows = [
        ("压缩是否触发", str(baseline["compaction_triggered"]),
         str(treatment["compaction_triggered"])),
        ("重复尝试已否决方案次数", baseline["repeated_rejected_attempts"],
         treatment["repeated_rejected_attempts"]),
        ("主 LLM 调用次数", baseline["main_llm_calls"],
         treatment["main_llm_calls"]),
        ("决策记录条数", baseline["decision_records"],
         treatment["decision_records"]),
        ("决策小节字符数", baseline["decision_section_chars"],
         treatment["decision_section_chars"]),
        ("额外上下文开销占比", f'{baseline["extra_overhead_pct"]}%',
         f'{treatment["extra_overhead_pct"]}%'),
    ]
    lines = [
        "# 结构化决策日志 A/B 对照报告",
        "",
        "场景：长任务在上下文压缩后，是否会重复尝试一个已被否决的死路方案。",
        "两组使用同一确定性脚本与同一有损摘要，唯一差异是是否存在独立决策 sidecar。",
        "",
        "| 指标 | baseline（无决策日志） | treatment（有决策日志） |",
        "|---|---|---|",
    ]
    for label, b, t in rows:
        lines.append(f"| {label} | {b} | {t} |")
    lines += [
        "",
        "## 结论",
        "",
        f'- 重复踩坑次数：{baseline["repeated_rejected_attempts"]} → '
        f'{treatment["repeated_rejected_attempts"]}，独立 sidecar 让被否决方案在压缩后仍可见。',
        f'- 额外上下文开销：{treatment["extra_overhead_pct"]}%，决策注入在固定预算内、不撑爆上下文。',
        "",
        "> 说明：本报告为离线确定性仿真（摘要有损特性被显式建模），用于验证机制因果；",
        "> 接入真实 LLM 的端到端评估可通过 EvalRunner 的 agent_factory 注入同一装配后运行。",
        "",
    ]
    return "\n".join(lines)


async def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    baseline = await _run_group("baseline", enabled=False)
    treatment = await _run_group("treatment", enabled=True)

    result = {"baseline": baseline, "treatment": treatment}
    (REPORT_DIR / "ab_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "ab_report.md").write_text(
        _render_markdown(baseline, treatment), encoding="utf-8"
    )

    print("=== A/B 结果 ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("report:", REPORT_DIR / "ab_report.md")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
