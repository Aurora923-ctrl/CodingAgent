"""结构化决策日志的数据模型与预算常量。

决策日志是独立于对话历史的 sidecar：模型在关键节点（方案选择、否决、根因
定位、约束确认）通过专用工具写入一条 DecisionRecord，压缩对话时再从独立
store 重新渲染注入，保证"为什么这么决策"在多次有损压缩后仍确定性存活。

本模块只定义枚举、Pydantic 模型与渲染预算；持久化与渲染逻辑见 store.py。
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class DecisionType(str, Enum):
    """决策类型。取值用稳定字符串，便于序列化与跨版本兼容。"""

    APPROACH = "approach"                    # 实现路径/方案选择
    ARCHITECTURE = "architecture"            # 架构/技术选型
    DEBUG_ROOT_CAUSE = "debug_root_cause"    # 缺陷根因定位
    REJECTION = "rejection"                  # 显式否决（最高优先级，防重复踩坑）
    CONSTRAINT = "constraint"                # 关键约束/前提
    TRADEOFF = "tradeoff"                    # 权衡决策


class DecisionStatus(str, Enum):
    """决策生命周期状态，用于失效机制，避免过期决策被反复注入。"""

    ACTIVE = "active"                # 当前有效
    SUPERSEDED = "superseded"        # 被更新的决策取代
    INVALID = "invalid"              # 前提已不成立（如旧约束失效）


class DecisionOption(BaseModel):
    """候选方案（含优缺点）。也用于被否决方案，否决原因写在 cons 里。"""

    name: str
    pros: str = ""
    cons: str = ""


class DecisionRecord(BaseModel):
    # —— 系统自动填充（LLM 无需提供，store 内部生成）——
    decision_id: str = ""
    sequence: int = 0                       # 决策序号（store 自增，替代无法获取的 agent turn）
    created_at: str = ""                    # ISO 8601 UTC

    # —— LLM 显式填写的核心字段 ——
    type: DecisionType
    title: str                              # 一句话标题
    problem: str                            # 面临的问题/背景
    options: list[DecisionOption] = Field(default_factory=list)
    chosen: str                             # 最终选择（对应 option.name 或自由文本）
    rationale: str                          # 选择理由
    # 关键：被否决方案及原因，独立字段在 schema 层强制模型填写，避免被忽略
    rejected_options: list[DecisionOption] = Field(default_factory=list)

    # —— LLM 提供字段（工具拿不到运行时上下文，无法自动补全）——
    related_files: list[str] = Field(default_factory=list)
    supersedes: str | None = None           # 可选：本记录修正/取代了哪条旧决策
    # 多队友场景下来源（主 agent 或队友名），默认 main；工具拿不到运行时 id，靠 LLM 填
    source: str = "main"
    # 生命周期状态，默认 active；被取代/失效后由 store 在内存更新，渲染时据此过滤
    status: DecisionStatus = DecisionStatus.ACTIVE


# ---------------------------------------------------------------------------
# 渲染预算、优先级与决策缺失兜底
# ---------------------------------------------------------------------------

# 注入摘要消息的决策小节总预算
DECISION_LOG_BUDGET_TOKENS = 8_000
# 单次压缩最多注入条数
MAX_DECISIONS_INJECT = 15
# 单条长字段的截断阈值（字符），超出后截断并标注
DECISION_FIELD_MAX_CHARS = 1_200
# 决策缺失兜底：最多发出的补记提醒次数，超过后强制压缩防止上下文撑爆
MAX_DECISION_REMINDERS = 2

# 注入优先级权重：REJECTION / DEBUG_ROOT_CAUSE 最防重复踩坑，权重最高
TYPE_PRIORITY: dict[DecisionType, int] = {
    DecisionType.REJECTION: 100,
    DecisionType.DEBUG_ROOT_CAUSE: 90,
    DecisionType.CONSTRAINT: 80,
    DecisionType.ARCHITECTURE: 70,
    DecisionType.APPROACH: 60,
    DecisionType.TRADEOFF: 50,
}

# 渲染预算改为真实 token 计数（见 mewcode.tokenization），不再使用字符/token 启发式

# 截断标注
TRUNCATED_SUFFIX = "…（已截断）"
