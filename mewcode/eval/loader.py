"""从 evals/cases 加载并解析评测任务 YAML。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from mewcode.eval.schema import Category, EvalTask

DEFAULT_CASES_DIR = Path("evals") / "cases"


def load_case(path: str | Path) -> EvalTask:
    """读取单个任务 YAML 并校验为 EvalTask。"""
    case_path = Path(path)
    data = yaml.safe_load(case_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"评测任务格式错误，应为 YAML 映射：{case_path}")

    from mewcode.eval.schema import EvalTask

    return EvalTask.model_validate(data)


def load_tasks(
    cases_dir: str | Path = DEFAULT_CASES_DIR,
    category: Category | None = None,
) -> list[EvalTask]:
    """加载目录下全部任务，按文件名排序，可选按 category 过滤。"""
    directory = Path(cases_dir)
    if not directory.exists():
        raise FileNotFoundError(f"评测任务目录不存在：{directory}")

    tasks = [
        load_case(path) for path in sorted(directory.glob("*.yaml"))
    ]
    if category is not None:
        tasks = [task for task in tasks if task.category == category]
    return tasks
