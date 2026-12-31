"""LLM-as-Judge 与人工校准函数的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mewcode.eval.judge import (
    LLMJudge,
    JudgeScore,
    calibrate,
    cohen_kappa,
    load_rubric,
    panel_agreement,
    spearman_rho,
)

RUBRIC_PATH = (
    Path(__file__).resolve().parents[1]
    / "evals"
    / "rubrics"
    / "default_rubric.yaml"
)
DIM_KEYS = [
    "correctness",
    "adherence",
    "code_quality",
    "minimalism",
    "testing",
]


@pytest.fixture
def rubric():
    return load_rubric(RUBRIC_PATH)


def _fake_complete(payload: str):
    async def complete(system: str, user: str) -> str:
        return payload

    return complete


def _payload(score: int) -> str:
    return json.dumps(
        {
            "scores": {key: score for key in DIM_KEYS},
            "rationale": {key: "fine" for key in DIM_KEYS},
        }
    )


def test_load_rubric(rubric):
    assert rubric.version == 1
    assert rubric.pass_threshold == 4
    assert rubric.scale == [1, 5]
    assert [d.key for d in rubric.dimensions] == DIM_KEYS


@pytest.mark.asyncio
async def test_score_parses_dimensions_and_weighted(rubric):
    judge = LLMJudge(
        complete=_fake_complete(_payload(4)),
        model="judge-model-x",
        rubric=rubric,
    )
    result = await judge.score("task prompt", "agent output")

    assert result.judge_model == "judge-model-x"
    assert result.dimension_scores == {key: 4 for key in DIM_KEYS}
    assert result.weighted_score == 4.0
    assert result.passed is True


@pytest.mark.asyncio
async def test_score_below_threshold_fails(rubric):
    judge = LLMJudge(
        complete=_fake_complete(_payload(3)),
        model="judge-model-x",
        rubric=rubric,
    )
    result = await judge.score("task", "output")

    assert result.weighted_score == 3.0
    assert result.passed is False


@pytest.mark.asyncio
async def test_score_weighted_average_with_mixed_values(rubric):
    payload = json.dumps(
        {
            "scores": {
                "correctness": 5,
                "adherence": 3,
                "code_quality": 4,
                "minimalism": 4,
                "testing": 4,
            }
        }
    )
    judge = LLMJudge(
        complete=_fake_complete(payload),
        model="judge-model-x",
        rubric=rubric,
    )
    result = await judge.score("task", "output")

    assert result.weighted_score == 4.0


@pytest.mark.asyncio
async def test_score_parses_fenced_json(rubric):
    fenced = "```json\n" + _payload(4) + "\n```"
    judge = LLMJudge(
        complete=_fake_complete(fenced),
        model="judge-model-x",
        rubric=rubric,
    )
    result = await judge.score("task", "output")

    assert result.weighted_score == 4.0


@pytest.mark.asyncio
async def test_score_rejects_missing_dimension(rubric):
    bad = json.dumps({"scores": {"correctness": 4}})
    judge = LLMJudge(
        complete=_fake_complete(bad),
        model="judge-model-x",
        rubric=rubric,
    )
    with pytest.raises(ValueError):
        await judge.score("task", "output")


@pytest.mark.asyncio
async def test_score_rejects_out_of_range_value(rubric):
    bad = json.dumps(
        {"scores": {key: 6 for key in DIM_KEYS}}
    )
    judge = LLMJudge(
        complete=_fake_complete(bad),
        model="judge-model-x",
        rubric=rubric,
    )
    with pytest.raises(ValueError):
        await judge.score("task", "output")


@pytest.mark.asyncio
async def test_score_rejects_non_integer_value(rubric):
    bad = json.dumps(
        {"scores": {key: "4" for key in DIM_KEYS}}
    )
    judge = LLMJudge(
        complete=_fake_complete(bad),
        model="judge-model-x",
        rubric=rubric,
    )
    with pytest.raises(ValueError):
        await judge.score("task", "output")


@pytest.mark.asyncio
async def test_score_rejects_unparseable_output(rubric):
    judge = LLMJudge(
        complete=_fake_complete("no json here at all"),
        model="judge-model-x",
        rubric=rubric,
    )
    with pytest.raises(ValueError):
        await judge.score("task", "output")


def test_cohen_kappa_perfect_agreement():
    assert cohen_kappa([1, 1, 2, 2], [1, 1, 2, 2]) == 1.0


def test_cohen_kappa_negative_agreement():
    # 系统性反着判：观察一致率 0，低于偶然期望 1/3，Kappa = -0.5
    kappa = cohen_kappa(
        [1, 1, 2, 2, 3, 3],
        [2, 3, 1, 3, 1, 2],
    )
    assert kappa == pytest.approx(-0.5)


def test_spearman_perfect_monotonic():
    assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_spearman_handles_ties():
    rho = spearman_rho([1, 1, 2, 2], [1, 1, 2, 2])
    assert rho == pytest.approx(1.0)


def test_calibrate_summary():
    report = calibrate([1, 1, 2, 2], [1, 1, 2, 2])

    assert report["n"] == 4
    assert report["agreement_rate"] == 1.0
    assert report["cohen_kappa"] == 1.0
    assert report["spearman_rho"] == pytest.approx(1.0)


def _judge_score(model: str, scores: dict) -> JudgeScore:
    weighted = sum(scores.values()) / len(scores)
    return JudgeScore(
        rubric_version=1,
        judge_model=model,
        dimension_scores=scores,
        weighted_score=weighted,
        pass_threshold=4,
        passed=weighted >= 4,
        rationale={key: "fine" for key in scores},
        raw_response="{}",
    )


_UNIFORM = {key: 4 for key in DIM_KEYS}


def test_panel_agreement_perfect():
    report = panel_agreement(
        [_judge_score("judge-a", _UNIFORM), _judge_score("judge-b", _UNIFORM)]
    )

    assert report["panel_size"] == 2
    assert report["label_unit"] == "dimension_score"
    assert report["agreement_rate"] == 1.0
    assert report["cohen_kappa"] == 1.0
    pair = report["pairwise"][0]
    assert pair["judge_a"] == "judge-a"
    assert pair["judge_b"] == "judge-b"


def test_panel_agreement_partial_disagreement():
    scores_a = dict(_UNIFORM)
    scores_a["correctness"] = 5
    scores_b = dict(_UNIFORM)
    scores_b["correctness"] = 3

    report = panel_agreement(
        [_judge_score("judge-a", scores_a), _judge_score("judge-b", scores_b)]
    )

    # 5 个维度中 4 个一致，原始一致率 0.8；扣除偶然一致后 Kappa ≈ 0.4444。
    assert report["agreement_rate"] == 0.8
    assert report["cohen_kappa"] == pytest.approx(0.4444, rel=1e-3)


def test_panel_agreement_single_judge():
    report = panel_agreement([_judge_score("judge-a", _UNIFORM)])

    assert report["panel_size"] == 1
    assert report["pairwise"] == []
