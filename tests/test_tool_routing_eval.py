"""Deterministic offline evaluation for deferred tool retrieval."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from mewcode.tools import ToolRegistry
from mewcode.tools.base import Tool, ToolResult


class _Params(BaseModel):
    pass


def _catalog() -> tuple[ToolRegistry, dict]:
    data = yaml.safe_load(
        (Path(__file__).parents[1] / "evals" / "tool_routing_cases.yaml").read_text(
            encoding="utf-8"
        )
    )
    registry = ToolRegistry()
    for item in data["tools"]:
        tool_type = type(
            item["name"],
            (Tool,),
            {
                "name": item["name"],
                "description": item["description"],
                "search_terms": tuple(item.get("search_terms", ())),
                "params_model": _Params,
                "should_defer": True,
                "execute": _execute,
            },
        )
        registry.register(tool_type())
    return registry, data


async def _execute(self, params: BaseModel) -> ToolResult:
    return ToolResult(output="unused")


def _baseline_search(registry: ToolRegistry, query: str) -> list[str]:
    """Reproduce the previous substring/whitespace scoring for comparison."""
    query_lower = query.lower()
    scored: list[tuple[int, str]] = []
    for tool in registry._eligible_deferred_tools():
        name = tool.name.lower()
        description = (tool.description or "").lower()
        score = 0
        if query_lower in name:
            score += 10
        if query_lower in description:
            score += 5
        for word in query_lower.split():
            if word in name:
                score += 3
            if word in description:
                score += 1
        if score:
            scored.append((score, tool.name))
    scored.sort(key=lambda result: (-result[0], result[1]))
    return [name for _, name in scored[:5]]


def test_fixed_tool_routing_cases_recall_at_five_and_baseline():
    registry, data = _catalog()
    assert 30 <= len(data["cases"]) <= 50
    baseline_hits = improved_hits = expected_count = 0
    negative_queries: list[tuple[str, list[str]]] = []

    for case in data["cases"]:
        expected = set(case["expected"])
        baseline = set(_baseline_search(registry, case["query"]))
        results = registry.search_deferred(case["query"], 5)
        improved = {result["name"] for result in results}
        if expected:
            expected_count += len(expected)
            baseline_hits += len(expected & baseline)
            improved_hits += len(expected & improved)
        elif results:
            negative_queries.append((case["query"], [result["name"] for result in results]))

    baseline_recall = baseline_hits / expected_count
    improved_recall = improved_hits / expected_count
    print(
        f"Tool routing: baseline Recall@5={baseline_recall:.1%}; "
        f"improved Recall@5={improved_recall:.1%}; "
        f"negative leaks={len(negative_queries)}/"
        f"{sum(not case['expected'] for case in data['cases'])}"
    )

    assert improved_recall >= 0.90
    assert not negative_queries, f"Negative queries returned candidates: {negative_queries}"
    assert improved_recall > baseline_recall


def test_chinese_and_mixed_queries_are_present_in_eval_data():
    _, data = _catalog()
    queries = [case["query"] for case in data["cases"]]

    assert 30 <= len(queries) <= 50
    assert any(re.search(r"[\u4e00-\u9fff]", query) for query in queries)
    assert any(re.search(r"[\u4e00-\u9fff].*[A-Za-z]|[A-Za-z].*[\u4e00-\u9fff]", query) for query in queries)
    assert any(not re.search(r"[\u4e00-\u9fff]", query) for query in queries)
