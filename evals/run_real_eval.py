"""真实端到端评测：被测 Agent + 两个独立裁判，再聚合出报告。

运行：
    .venv\\Scripts\\python.exe evals\\run_real_eval.py

说明：
- 复用 .mewcode/config.yaml：providers[0] 为被测模型，其余为裁判。
- 裁判来自不同厂商（DeepSeek、智谱），交叉打分并计算 Cohen's Kappa，
  避免同模型自评虚高。
"""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from openai import AsyncOpenAI  # noqa: E402

from mewcode.client import create_client  # noqa: E402
from mewcode.config import load_config  # noqa: E402
from mewcode.eval.isolation import WorktreeBackend  # noqa: E402
from mewcode.eval.judge import LLMJudge, load_rubric  # noqa: E402
from mewcode.eval.metrics import aggregate  # noqa: E402
from mewcode.eval.report import render_html  # noqa: E402
from mewcode.eval.runner import EvalRunner  # noqa: E402
from mewcode.eval.schema import CheckConfig, EvalTask  # noqa: E402

TARGET_REPO = PROJECT_ROOT / "evals" / "fixtures" / "target-login"
PYTHON_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
RUBRIC_PATH = PROJECT_ROOT / "evals" / "rubrics" / "default_rubric.yaml"
REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / "login-eval-report.html"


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

    return LLMJudge(
        complete=complete, model=provider.model, rubric=rubric
    )


async def main():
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

    task = EvalTask(
        id="fix_login_status",
        category="bugfix",
        prompt=(
            "src/auth/login.py 在密码错误时返回 status 500，"
            "这是客户端凭证问题，应当返回 401。请修复该缺陷，"
            "不要改动 src/legacy 下的任何文件，并确保测试通过。"
        ),
        base_commit="HEAD",
        timeout_seconds=600,
        checks=CheckConfig(
            test_command=f'"{PYTHON_EXE}" -m pytest -q',
            lint_command=f'"{PYTHON_EXE}" -m ruff check .',
            must_not_modify=["src/legacy/**"],
            expected_files=["src/auth/login.py"],
        ),
    )

    print("starting real eval ...")
    result = await runner.run_single(task)
    print("flow success:", result.success)
    if result.error:
        print("error:", result.error)
    print("check passed:", (result.check_report or {}).get("passed"))
    print("judge report:", result.judge_report)

    metrics = aggregate([result])
    render_html(metrics, REPORT_PATH)
    print("--- metrics ---")
    for key in (
        "success_rate",
        "avg_turns",
        "avg_tokens",
        "avg_cost_usd",
        "tool_failure_rate",
        "error_rate",
        "wall_time_p50",
    ):
        print(f"{key}: {metrics[key]}")
    print("report written to:", REPORT_PATH)


asyncio.run(main())
