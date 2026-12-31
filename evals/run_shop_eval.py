"""target-shop 批量真实评测：10 任务 x 3 次，裁判团 + 稳定基线 + 报告。

运行：
    .venv\\Scripts\\python.exe evals\\run_shop_eval.py

设计：
- 复用 .mewcode/config.yaml：providers[0] 为被测，其余为裁判。
- 每次运行结果单独落 JSON，已存在则跳过，支持中断后断点续跑。
- 串行执行，避免同端点限流；单次异常被捕获并记录，不影响整体。
- 全部完成后聚合北极星指标，渲染静态 HTML 报告。
"""

import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from openai import AsyncOpenAI  # noqa: E402

from mewcode.client import create_client  # noqa: E402
from mewcode.config import load_config  # noqa: E402
from mewcode.eval.judge import LLMJudge, load_rubric  # noqa: E402
from mewcode.eval.metrics import aggregate  # noqa: E402
from mewcode.eval.report import render_html  # noqa: E402
from mewcode.eval.runner import EvalRunner  # noqa: E402
from mewcode.eval.isolation import WorktreeBackend  # noqa: E402
from evals.shop_tasks import build_shop_tasks  # noqa: E402

TARGET_REPO = PROJECT_ROOT / "evals" / "fixtures" / "target-shop"
PYTHON_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
RUBRIC_PATH = PROJECT_ROOT / "evals" / "rubrics" / "default_rubric.yaml"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results" / "shop"
REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / "shop-eval-report.html"
RUNS_PER_TASK = 3


def _make_judge(provider, rubric) -> LLMJudge:
    judge_client = AsyncOpenAI(
        base_url=provider.base_url,
        api_key=provider.resolve_api_key(),
    )

    async def complete(system_prompt: str, user_prompt: str) -> str:
        resp = await judge_client.chat.completions.create(
            model=provider.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content

    return LLMJudge(complete=complete, model=provider.model, rubric=rubric)


def _result_path(task_id: str, run_index: int) -> Path:
    return RESULTS_DIR / f"{task_id}_run{run_index}.json"


def _save_result(result, path: Path) -> None:
    payload = {
        "task_id": result.task_id,
        "success": result.success,
        "output_text": result.output_text,
        "error": result.error,
        "check_report": result.check_report,
        "judge_report": result.judge_report,
        "efficiency": result.efficiency,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_all_results() -> list:
    results = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        results.append(SimpleNamespace(**data))
    return results


async def main() -> None:
    app_config = load_config()
    agent_provider = app_config.providers[0]
    judge_providers = app_config.providers[1:]
    client = create_client(agent_provider)

    rubric = load_rubric(RUBRIC_PATH)
    judges = [_make_judge(p, rubric) for p in judge_providers]

    backend = WorktreeBackend(str(TARGET_REPO))
    runner = EvalRunner(
        repo_root=str(TARGET_REPO),
        client=client,
        protocol=agent_provider.protocol,
        model=agent_provider.model,
        backend=backend,
        judges=judges,
    )

    tasks = build_shop_tasks(PYTHON_EXE)
    total_runs = len(tasks) * RUNS_PER_TASK
    done = 0
    started = time.time()

    for task in tasks:
        for run_index in range(RUNS_PER_TASK):
            path = _result_path(task.id, run_index)
            if path.exists():
                done += 1
                print(f"[skip] {path.name} already exists")
                continue

            t0 = time.time()
            try:
                result = await runner.run_single(task)
                _save_result(result, path)
                status = (result.check_report or {}).get("passed")
                print(
                    f"[{done + 1}/{total_runs}] {task.id} run{run_index} "
                    f"check={status} elapsed={time.time() - t0:.1f}s"
                )
                if result.error:
                    print("  error:", result.error)
            except Exception as exc:  # 兜底：记录但不中断整体
                print(f"  FATAL {task.id} run{run_index}: {exc}")
            done += 1

    results = _load_all_results()
    if not results:
        print("no results to aggregate")
        return

    metrics = aggregate(results)
    render_html(metrics, REPORT_PATH)

    print("\n=== stable baseline (10 tasks x 3 runs) ===")
    for key in (
        "task_count",
        "success_rate",
        "avg_turns",
        "median_turns",
        "avg_tokens",
        "cache_hit_rate",
        "ttft_p50",
        "ttft_p95",
        "tool_failure_rate",
        "avg_cost_usd",
        "total_cost_usd",
    ):
        print(f"{key}: {metrics[key]}")
    print(
        f"\naggregated {len(results)} runs in {time.time() - started:.1f}s"
    )
    print("report:", REPORT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
