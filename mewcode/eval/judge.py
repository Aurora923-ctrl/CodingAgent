"""LLM-as-Judge：对 Agent 产物做主观质量评分，并支持人工校准。

客观判据只能回答"对不对"，代码质量、是否过度设计等需要一个独立裁判。
为防止"自评虚高"，这里强制：

- 裁判模型与被测 Agent 分离，通过外部注入的 ``complete`` 调用，不耦合被测客户端；
- 温度固定为 0（由注入的 completion 后端保证），输出结构化 JSON；
- rubric 与提示词版本化，保留原始输入输出，任何分数可追溯、可重算；
- 提供 ``calibrate`` 计算 Cohen's Kappa / Spearman，与人工 golden samples 对照。

不引入 numpy/scipy，统计量均用标准库实现。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

import yaml

# 提示词版本：修订打分提示词时递增，保证历史评分可复算。
PROMPT_VERSION = 1

DEFAULT_RUBRIC_PATH = (
    Path("evals") / "rubrics" / "default_rubric.yaml"
)

# 注入的 completion 后端：async (system_prompt, user_prompt) -> 文本。
CompleteFn = Callable[[str, str], Awaitable[str]]


@dataclass
class RubricDimension:
    key: str
    name: str
    weight: float
    description: str


@dataclass
class Rubric:
    version: int
    scale: list[int]
    pass_threshold: int
    dimensions: list[RubricDimension]

    @property
    def total_weight(self) -> float:
        return sum(d.weight for d in self.dimensions)


def load_rubric(path: str | Path = DEFAULT_RUBRIC_PATH) -> Rubric:
    """从版本化 YAML 加载打分表。"""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    dimensions = [
        RubricDimension(
            key=item["key"],
            name=item["name"],
            weight=float(item["weight"]),
            description=item["description"],
        )
        for item in data["dimensions"]
    ]
    return Rubric(
        version=int(data["version"]),
        scale=[int(value) for value in data["scale"]],
        pass_threshold=int(data["pass_threshold"]),
        dimensions=dimensions,
    )


@dataclass
class JudgeScore:
    rubric_version: int
    judge_model: str
    dimension_scores: dict[str, int]
    weighted_score: float
    pass_threshold: int
    passed: bool
    rationale: dict[str, str]
    raw_response: str
    prompt_version: int = PROMPT_VERSION

    def to_dict(self) -> dict:
        return {
            "rubric_version": self.rubric_version,
            "judge_model": self.judge_model,
            "dimension_scores": self.dimension_scores,
            "weighted_score": round(self.weighted_score, 4),
            "pass_threshold": self.pass_threshold,
            "passed": self.passed,
            "rationale": self.rationale,
            "prompt_version": self.prompt_version,
        }


class LLMJudge:
    """独立裁判：按固定 rubric 对最终产物打分。"""

    def __init__(self, complete: CompleteFn, model: str, rubric: Rubric) -> None:
        self._complete = complete
        self._model = model
        self._rubric = rubric

    async def score(
        self,
        task_prompt: str,
        agent_output: str,
        diff: str = "",
        changed_files: list[str] | None = None,
    ) -> JudgeScore:
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            task_prompt,
            agent_output,
            diff,
            changed_files or [],
        )
        raw = await self._complete(system_prompt, user_prompt)
        parsed = self._parse_json(raw)
        self._validate(parsed)

        scores = {
            dim.key: int(parsed["scores"][dim.key])
            for dim in self._rubric.dimensions
        }
        rationale = {
            dim.key: str(parsed.get("rationale", {}).get(dim.key, ""))
            for dim in self._rubric.dimensions
        }
        weighted = self._weighted_score(scores)
        return JudgeScore(
            rubric_version=self._rubric.version,
            judge_model=self._model,
            dimension_scores=scores,
            weighted_score=weighted,
            pass_threshold=self._rubric.pass_threshold,
            passed=weighted >= self._rubric.pass_threshold,
            rationale=rationale,
            raw_response=raw,
        )

    # ------------------------------------------------------------------
    # 提示词
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        lo = min(self._rubric.scale)
        hi = max(self._rubric.scale)
        lines = [
            "你是一名严格的代码评审专家，担任独立裁判。",
            "请依据下面的评分表对 AI 编码助手的最终产物打分，评分规则：",
            f"1. 每个维度打 {lo}~{hi} 的整数分，{hi} 为最佳；",
            "2. 只输出 JSON，不要输出任何额外文字；",
            "3. 依据实际质量评分，不要因为输出更长就给更高分。",
            "输出格式："
            '{"scores": {"维度key": 分数}, "rationale": {"维度key": "简短理由"}}',
            f"评分表版本：v{self._rubric.version}",
        ]
        for dim in self._rubric.dimensions:
            lines.append(
                f"- {dim.key}（{dim.name}，权重 {dim.weight}）：{dim.description}"
            )
        return "\n".join(lines)

    def _build_user_prompt(
        self,
        task_prompt: str,
        agent_output: str,
        diff: str,
        changed_files: list[str],
    ) -> str:
        files = "\n".join(changed_files) if changed_files else "（无）"
        diff_text = diff if diff else "（无）"
        return (
            "【任务要求】\n"
            f"{task_prompt}\n\n"
            "【助手最终回复】\n"
            f"{agent_output}\n\n"
            "【改动文件】\n"
            f"{files}\n\n"
            "【代码 diff】\n"
            f"{diff_text}"
        )

    # ------------------------------------------------------------------
    # 解析与校验
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json(raw: str) -> dict:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed

        fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
        if fence:
            try:
                return json.loads(fence.group(1))
            except json.JSONDecodeError:
                pass

        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise ValueError(f"Judge returned unparseable output: {raw[:200]}")

    def _validate(self, parsed: dict) -> None:
        scores = parsed.get("scores")
        if not isinstance(scores, dict):
            raise ValueError("Judge JSON missing 'scores' object")

        lo = min(self._rubric.scale)
        hi = max(self._rubric.scale)
        for dim in self._rubric.dimensions:
            if dim.key not in scores:
                raise ValueError(f"Judge missing dimension score: {dim.key}")
            value = scores[dim.key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"Score must be an integer for {dim.key}: {value!r}"
                )
            if not lo <= value <= hi:
                raise ValueError(
                    f"Score out of range [{lo},{hi}] for {dim.key}: {value}"
                )

    def _weighted_score(self, scores: dict[str, int]) -> float:
        total = self._rubric.total_weight
        weighted = sum(
            scores[dim.key] * dim.weight
            for dim in self._rubric.dimensions
        )
        return weighted / total


# ----------------------------------------------------------------------
# 人工校准：与 golden samples 对照
# ----------------------------------------------------------------------


def cohen_kappa(judge_labels: list, human_labels: list) -> float:
    """Cohen's Kappa：扣除偶然一致后的分类一致率，取值通常在 0~1。"""
    if not judge_labels or len(judge_labels) != len(human_labels):
        raise ValueError("label lists must be non-empty and equal length")

    n = len(judge_labels)
    categories = set(judge_labels) | set(human_labels)
    observed = sum(
        1 for a, b in zip(judge_labels, human_labels) if a == b
    ) / n
    expected = 0.0
    for category in categories:
        rate_a = sum(1 for value in judge_labels if value == category) / n
        rate_b = sum(1 for value in human_labels if value == category) / n
        expected += rate_a * rate_b

    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def _average_ranks(values: list) -> list[float]:
    """1-based 平均秩，并列取平均名次。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while (
            j + 1 < len(values)
            and values[order[j + 1]] == values[order[i]]
        ):
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def _pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    covariance = sum(
        (a - mean_x) * (b - mean_y) for a, b in zip(x, y)
    )
    var_x = sum((a - mean_x) ** 2 for a in x)
    var_y = sum((b - mean_y) ** 2 for b in y)
    if var_x == 0.0 or var_y == 0.0:
        return 0.0
    return covariance / math.sqrt(var_x * var_y)


def spearman_rho(judge_labels: list, human_labels: list) -> float:
    """Spearman 秩相关：衡量有序评分的单调一致性。"""
    if not judge_labels or len(judge_labels) != len(human_labels):
        raise ValueError("label lists must be non-empty and equal length")
    return _pearson(
        _average_ranks(judge_labels), _average_ranks(human_labels)
    )


def calibrate(judge_labels: list, human_labels: list) -> dict:
    """汇总 Judge 与人工标注的一致性指标。"""
    n = len(judge_labels)
    agreement = (
        sum(1 for a, b in zip(judge_labels, human_labels) if a == b) / n
    )
    return {
        "n": n,
        "agreement_rate": round(agreement, 4),
        "cohen_kappa": round(
            cohen_kappa(judge_labels, human_labels), 4
        ),
        "spearman_rho": round(
            spearman_rho(judge_labels, human_labels), 4
        ),
    }


def panel_agreement(scores: list[JudgeScore]) -> dict:
    """裁判团内部一致性校准。

    以各评分维度的整数分作为标签样本（单任务内样本数 = 维度数），
    计算两两裁判之间的原始一致率、Cohen's Kappa 与 Spearman。多任务评测时，
    可改为以每个任务的总评分为标签，复用同一套统计函数。
    """
    panel_size = len(scores)
    if panel_size < 2:
        return {"panel_size": panel_size, "pairwise": []}

    dim_keys = list(scores[0].dimension_scores.keys())
    label_sets = [
        [score.dimension_scores[key] for key in dim_keys]
        for score in scores
    ]

    pairwise = []
    for i in range(panel_size):
        for j in range(i + 1, panel_size):
            entry = {
                "judge_a": scores[i].judge_model,
                "judge_b": scores[j].judge_model,
            }
            entry.update(calibrate(label_sets[i], label_sets[j]))
            pairwise.append(entry)

    return {
        "panel_size": panel_size,
        "label_unit": "dimension_score",
        "pairwise": pairwise,
        # 便捷汇总字段：当前为两个裁判，仅一对；多对时取首对。
        "agreement_rate": pairwise[0]["agreement_rate"],
        "cohen_kappa": pairwise[0]["cohen_kappa"],
        "spearman_rho": pairwise[0]["spearman_rho"],
    }
