"""评测任务的 pydantic 模型，对应 evals/cases 下的声明式 YAML。

只负责结构与校验，不包含任何执行逻辑，保证任务定义可被静态检查、
可版本化、可复现。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["bugfix", "feature", "refactor"]
Difficulty = Literal["easy", "medium", "hard"]


class CheckConfig(BaseModel):
    """客观判据配置（M4 消费）。"""

    test_command: str | None = None
    lint_command: str | None = None
    must_not_modify: list[str] = Field(default_factory=list)
    expected_files: list[str] = Field(default_factory=list)


class JudgeConfig(BaseModel):
    """LLM-as-Judge 配置（M5 消费）。"""

    rubric: str = "default_rubric"
    pass_threshold: int = Field(default=4, ge=1, le=5)


class EvalTask(BaseModel):
    """单个评测任务的完整定义。"""

    id: str
    category: Category
    difficulty: Difficulty = "medium"
    model: str | None = None
    base_commit: str = "HEAD"
    timeout_seconds: int = Field(default=600, gt=0)
    prompt: str = Field(min_length=1)
    setup: list[str] = Field(default_factory=list)
    checks: CheckConfig = Field(default_factory=CheckConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
