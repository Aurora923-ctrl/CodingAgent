"""eval loader 加载逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from mewcode.eval.loader import load_case, load_tasks

_YAML = """
id: sample
category: feature
difficulty: easy
prompt: do the thing
"""


def test_load_case(tmp_path: Path):
    case_file = tmp_path / "case.yaml"
    case_file.write_text(_YAML, encoding="utf-8")

    task = load_case(case_file)
    assert task.id == "sample"
    assert task.category == "feature"


def test_load_tasks_with_category_filter(tmp_path: Path):
    (tmp_path / "a.yaml").write_text(_YAML, encoding="utf-8")
    other = tmp_path / "b.yaml"
    other.write_text(
        """
id: other
category: bugfix
prompt: fix
""",
        encoding="utf-8",
    )

    all_tasks = load_tasks(tmp_path)
    assert len(all_tasks) == 2

    feature_only = load_tasks(tmp_path, category="feature")
    assert [t.id for t in feature_only] == ["sample"]


def test_load_tasks_missing_dir(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_tasks(tmp_path / "nope")
