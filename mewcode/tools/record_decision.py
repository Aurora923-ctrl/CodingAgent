"""RecordDecision 工具（内部 sidecar 写入）。

模型在关键节点（选定/否决方案、定位根因、确认约束、重要权衡）调用本工具，
把决策结构化写入独立的 DecisionLogStore。归为 write 类，但因只写
`.mewcode/sessions/` 内部 sidecar、不碰用户代码、不执行 shell，标记
internal_sidecar 由权限层自动放行，避免打断长任务。

系统字段（decision_id/sequence/created_at）不暴露给模型，由 store 自动填充。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mewcode.decisionlog import DecisionLogStore, DecisionOption, DecisionRecord, DecisionType
from mewcode.tools.base import Tool, ToolResult


class RecordDecisionParams(BaseModel):
    type: DecisionType = Field(
        description="Decision kind: approach/architecture/debug_root_cause/rejection/constraint/tradeoff"
    )
    title: str = Field(description="One-line title of the decision")
    problem: str = Field(description="The problem or background that triggered the decision")
    options: list[DecisionOption] = Field(
        default_factory=list,
        description="Candidate approaches considered, with pros/cons",
    )
    chosen: str = Field(
        description="The final choice (an option name or free text)"
    )
    rationale: str = Field(description="Why this choice was made")
    rejected_options: list[DecisionOption] = Field(
        default_factory=list,
        description="Rejected approaches and why (put the rejection reason in cons)",
    )
    related_files: list[str] = Field(
        default_factory=list,
        description="Files relevant to this decision",
    )
    supersedes: str | None = Field(
        default=None,
        description="decision_id of an older decision this one corrects",
    )
    source: str = Field(
        default="main",
        description="Who made this decision: 'main' for the primary agent, or a teammate name",
    )


class RecordDecision(Tool):
    name = "RecordDecision"
    description = (
        "Record a structured decision (problem, options, choice, rationale, rejected options) "
        "so it survives context compaction. Use when choosing/rejecting an approach, finding a "
        "root cause, or confirming a hard constraint. Rejected approaches must include the reason."
    )
    params_model = RecordDecisionParams
    category = "write"
    internal_sidecar = True

    def __init__(self, store: DecisionLogStore) -> None:
        self.store = store

    async def execute(self, params: RecordDecisionParams) -> ToolResult:
        record = DecisionRecord(**params.model_dump())
        saved = self.store.append(record)
        return ToolResult(
            output=(
                f"Recorded decision #{saved.sequence} ({saved.type.value}): "
                f"{saved.title} [id={saved.decision_id}]"
            )
        )
