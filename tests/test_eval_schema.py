"""eval schema 校验的单元测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mewcode.eval.schema import EvalTask


def _base_kwargs() -> dict:
    return {"id": "t1", "category": "bugfix", "prompt": "fix it"}


def test_valid_task():
    task = EvalTask(**_base_kwargs())
    assert task.id == "t1"
    assert task.difficulty == "medium"
    assert task.base_commit == "HEAD"
    assert task.setup == []
    assert task.checks.must_not_modify == []
    assert task.judge.pass_threshold == 4


def test_invalid_category_rejected():
    kwargs = _base_kwargs()
    kwargs["category"] = "unknown"
    with pytest.raises(ValidationError):
        EvalTask(**kwargs)


def test_empty_prompt_rejected():
    kwargs = _base_kwargs()
    kwargs["prompt"] = ""
    with pytest.raises(ValidationError):
        EvalTask(**kwargs)


def test_judge_threshold_bounds():
    kwargs = _base_kwargs()
    kwargs["judge"] = {"pass_threshold": 6}
    with pytest.raises(ValidationError):
        EvalTask(**kwargs)
