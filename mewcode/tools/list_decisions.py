"""ListDecisions 工具（只读）。

供模型按类型/关键词查询决策日志，归为 read 类，各权限模式下自动放行。
数据来自 DecisionLogStore，不触发任何写入。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mewcode.decisionlog import DecisionLogStore, DecisionType
from mewcode.tools.base import Tool, ToolResult


class ListDecisionsParams(BaseModel):
    type: DecisionType | None = Field(
        default=None,
        description="Filter by decision type; omit to include all types",
    )
    keyword: str = Field(
        default="",
        description="Case-insensitive keyword matched against title, rationale, files, options",
    )
    limit: int = Field(
        default=20,
        description="Maximum number of decisions to return",
    )


class ListDecisions(Tool):
    name = "ListDecisions"
    description = (
        "List recorded decisions, optionally filtered by type or keyword. "
        "Read-only; use to review prior decisions and rejected approaches."
    )
    params_model = ListDecisionsParams
    category = "read"

    def __init__(self, store: DecisionLogStore) -> None:
        self.store = store

    async def execute(self, params: ListDecisionsParams) -> ToolResult:
        records = self.store.filter(
            type=params.type,
            keyword=params.keyword,
            limit=params.limit,
        )
        if not records:
            return ToolResult(output="No decisions match the given filter.")

        lines = []
        for rec in records:
            line = f"#{rec.sequence} [{rec.type.value}] {rec.title} (id={rec.decision_id})"
            if rec.related_files:
                line += f" files={', '.join(rec.related_files)}"
            lines.append(line)
        return ToolResult(output="\n".join(lines))
