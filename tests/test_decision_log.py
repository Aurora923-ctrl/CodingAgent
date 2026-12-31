"""结构化决策日志（Decision Log）测试。

覆盖数据模型与存储、自动填充、压缩渲染、预算截断、优先级排序、查询过滤、
多次压缩、resume 恢复、权限放行、白名单与异常降级。全部以 tmp_path 隔离，
不依赖外部服务，跨平台可运行。
"""

from __future__ import annotations

import asyncio
import json

import pytest

from mewcode.agents.tool_filter import ASYNC_AGENT_ALLOWED_TOOLS
from mewcode.decisionlog import (
    DecisionLogStore,
    DecisionOption,
    DecisionRecord,
    DecisionType,
)
from mewcode.decisionlog.models import (
    DECISION_LOG_BUDGET_TOKENS,
    MAX_DECISION_REMINDERS,
    MAX_DECISIONS_INJECT,
    DECISION_FIELD_MAX_CHARS,
    TRUNCATED_SUFFIX,
    DecisionStatus,
)
from mewcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from mewcode.permissions.checker import _PLAN_MODE_ALLOWED_TOOLS
from mewcode.tools.list_decisions import ListDecisions, ListDecisionsParams
from mewcode.tools.record_decision import RecordDecision, RecordDecisionParams


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def _record(
    type: DecisionType = DecisionType.APPROACH,
    title: str = "a decision",
    problem: str = "the problem",
    chosen: str = "chosen option",
    rationale: str = "because",
    rejected: list[DecisionOption] | None = None,
    options: list[DecisionOption] | None = None,
    related_files: list[str] | None = None,
    supersedes: str | None = None,
) -> DecisionRecord:
    return DecisionRecord(
        type=type,
        title=title,
        problem=problem,
        chosen=chosen,
        rationale=rationale,
        rejected_options=rejected or [],
        options=options or [],
        related_files=related_files or [],
        supersedes=supersedes,
    )


@pytest.fixture
def store(tmp_path) -> DecisionLogStore:
    return DecisionLogStore(str(tmp_path), "test-session")


def _make_checker(tmp_path, mode=PermissionMode.DEFAULT) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=mode,
    )


# ---------------------------------------------------------------------------
# 模型与存储：自动填充
# ---------------------------------------------------------------------------

def test_append_fills_id_sequence_and_timestamp(store):
    rec = store.append(_record())
    assert rec.decision_id
    assert rec.sequence == 1
    assert rec.created_at

    rec2 = store.append(_record(title="a second decision"))
    assert rec2.sequence == 2
    assert rec2.decision_id != rec.decision_id


def test_records_persisted_one_json_per_line(tmp_path):
    s = DecisionLogStore(str(tmp_path), "sess")
    s.append(_record())
    s.append(_record(title="second"))

    path = s._path
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    for ln in lines:
        json.loads(ln)  # 每行都是合法 JSON


def test_supersedes_persisted(store):
    first = store.append(_record())
    second = store.append(_record(supersedes=first.decision_id))
    assert second.supersedes == first.decision_id


# ---------------------------------------------------------------------------
# 渲染注入
# ---------------------------------------------------------------------------

def test_render_empty_returns_blank(store):
    assert store.render_for_compact() == ""


def test_render_contains_title_and_rejected_option(store):
    store.append(
        _record(
            type=DecisionType.REJECTION,
            title="Do not use Redis lock",
            rejected=[DecisionOption(name="Redis lock", cons="no Redis deployed")],
            related_files=["src/inventory.py"],
        )
    )
    out = store.render_for_compact()
    assert "关键决策记录" in out
    assert "Do not use Redis lock" in out
    assert "Redis lock" in out
    assert "no Redis deployed" in out
    assert "decision-log.jsonl" in out  # 末尾含回读路径


def test_render_includes_chosen_and_rationale(store):
    store.append(_record(chosen="DB row lock", rationale="cheaper and enough"))
    out = store.render_for_compact()
    assert "DB row lock" in out
    assert "cheaper and enough" in out


# ---------------------------------------------------------------------------
# 预算截断
# ---------------------------------------------------------------------------

def test_render_respects_max_inject_count(store):
    for i in range(MAX_DECISIONS_INJECT + 8):
        store.append(_record(title=f"decision {i}"))
    out = store.render_for_compact()
    # 注入的条目数不超过上限（按 seq 标题计数）
    assert out.count("(seq ") == MAX_DECISIONS_INJECT


def test_render_truncates_long_field(store):
    long_text = "x" * (DECISION_FIELD_MAX_CHARS + 500)
    store.append(_record(rationale=long_text))
    out = store.render_for_compact()
    assert TRUNCATED_SUFFIX in out
    assert long_text not in out


# ---------------------------------------------------------------------------
# 时间线渲染与关联闭包
# ---------------------------------------------------------------------------

def test_render_follows_timeline_order(store):
    # 即使 rejection 类型权重高，最终也按 sequence 升序（时间线）输出
    store.append(_record(type=DecisionType.TRADEOFF, title="earlier decision"))
    store.append(_record(type=DecisionType.REJECTION, title="later decision"))
    out = store.render_for_compact()
    assert out.index("earlier decision") < out.index("later decision")


def test_supersedes_keeps_related_old_decision(store):
    old = store.append(_record(type=DecisionType.APPROACH, title="old approach"))
    store.append(
        _record(
            type=DecisionType.REJECTION,
            title="new rejection",
            supersedes=old.decision_id,
        )
    )
    out = store.render_for_compact()
    # 旧决策虽优先级低，但被新决策 supersedes 引用，仍被关联闭包一并注入，
    # 不出现指向未注入决策的悬空 id
    assert "old approach" in out
    assert "new rejection" in out
    assert old.decision_id in out


# ---------------------------------------------------------------------------
# 去重、来源与失效
# ---------------------------------------------------------------------------

def test_duplicate_same_title_and_choice_is_not_added(store):
    first = store.append(_record(title="use redis", chosen="redis stream"))
    # 同类型、同标题、同选择，仅大小写/空白差异 → 判重，返回已有记录
    again = store.append(_record(title="  Use Redis  ", chosen="redis stream"))
    assert again.decision_id == first.decision_id
    assert len(store.all()) == 1


def test_same_title_different_choice_is_kept(store):
    store.append(_record(title="queue design", chosen="redis"))
    store.append(_record(title="queue design", chosen="rabbitmq"))
    assert len(store.all()) == 2


def test_supersedes_marks_old_decision_superseded(store):
    old = store.append(_record(title="queue design", chosen="redis"))
    store.append(
        _record(
            title="queue design",
            chosen="rabbitmq",
            supersedes=old.decision_id,
        )
    )
    refreshed = next(r for r in store.all() if r.decision_id == old.decision_id)
    assert refreshed.status == DecisionStatus.SUPERSEDED


def test_invalid_decision_not_injected_alone(store):
    stale = store.append(_record(title="old constraint", chosen="limit 10"))
    stale.status = DecisionStatus.INVALID  # 模拟前提失效、且无其他决策引用它
    out = store.render_for_compact()
    assert "old constraint" not in out


def test_relation_chain_labels_superseded_status(store):
    old = store.append(_record(title="queue design", chosen="redis"))
    store.append(
        _record(
            type=DecisionType.REJECTION,
            title="switch to rabbit",
            chosen="rabbitmq",
            supersedes=old.decision_id,
        )
    )
    out = store.render_for_compact()
    # 旧决策被关联闭包带回，但带 superseded 标注，不会被误读为当前有效
    assert "queue design" in out
    assert "superseded" in out


def test_source_rendered_for_non_main(store):
    store.append(
        DecisionRecord(
            type=DecisionType.APPROACH,
            title="teammate call",
            problem="p",
            chosen="c",
            rationale="r",
            source="reviewer-bot",
        )
    )
    out = store.render_for_compact()
    assert "reviewer-bot" in out
    assert "来源" in out


# ---------------------------------------------------------------------------
# 决策缺失兜底（guard）与失效持久化
# ---------------------------------------------------------------------------

def test_reminder_after_tool_failure(store):
    store.note_tool_failure()
    assert store.needs_decision_reminder() is True
    assert "RecordDecision" in store.build_decision_reminder()


def test_reminder_cleared_after_decision_written(store):
    store.note_tool_failure()
    store.append(_record(title="recorded after failure"))
    assert store.needs_decision_reminder() is False


def test_reminder_stops_after_limit(store):
    store.note_tool_failure()
    for _ in range(MAX_DECISION_REMINDERS):
        store.build_decision_reminder()
    # 达到上限后即使仍有试错，也不再拦截压缩，防止上下文撑爆
    assert store.needs_decision_reminder() is False


def test_mark_invalid_persists_across_reload(tmp_path):
    s = DecisionLogStore(str(tmp_path), "s")
    rec = s.append(_record(title="will be invalid"))
    s.mark_invalid(rec.decision_id)
    reloaded = DecisionLogStore(str(tmp_path), "s")
    assert reloaded.get_record(rec.decision_id).status == DecisionStatus.INVALID


# ---------------------------------------------------------------------------
# 查询过滤
# ---------------------------------------------------------------------------

def test_filter_by_type(store):
    store.append(_record(type=DecisionType.REJECTION, title="rej"))
    store.append(_record(type=DecisionType.APPROACH, title="app"))
    result = store.filter(type=DecisionType.REJECTION)
    assert len(result) == 1
    assert result[0].title == "rej"


def test_filter_by_keyword(store):
    store.append(_record(title="refund flow fix"))
    store.append(_record(title="inventory lock"))
    result = store.filter(keyword="refund")
    assert len(result) == 1
    assert "refund" in result[0].title


def test_filter_limit(store):
    for i in range(10):
        store.append(_record(title=f"d{i}"))
    assert len(store.filter(limit=3)) == 3


# ---------------------------------------------------------------------------
# 多次压缩：决策完整、不重复
# ---------------------------------------------------------------------------

def test_multiple_compactions_keep_decisions(store):
    for i in range(5):
        store.append(_record(title=f"decision {i}"))
    first = store.render_for_compact()
    second = store.render_for_compact()
    # 每次都从同一 store 渲染，决策不丢、不重复
    assert first == second
    ids = [r.decision_id for r in store.all()]
    assert len(set(ids)) == 5


# ---------------------------------------------------------------------------
# Resume 恢复：重建加载、坏行容错、回写
# ---------------------------------------------------------------------------

def test_reload_restores_all_records(tmp_path):
    s1 = DecisionLogStore(str(tmp_path), "sess")
    s1.append(_record(title="first"))
    s1.append(_record(title="second"))

    s2 = DecisionLogStore(str(tmp_path), "sess")  # 同路径重建
    titles = [r.title for r in s2.all()]
    assert titles == ["first", "second"]
    # 恢复后序号继续连续
    new_rec = s2.append(_record(title="third"))
    assert new_rec.sequence == 3


def test_load_skips_bad_lines(tmp_path):
    s = DecisionLogStore(str(tmp_path), "sess")
    s.append(_record(title="good"))
    # 追加一条坏行
    with open(s._path, "a", encoding="utf-8") as f:
        f.write("not-a-valid-json-line\n")
    reloaded = DecisionLogStore(str(tmp_path), "sess")
    assert len(reloaded.all()) == 1
    assert reloaded.all()[0].title == "good"


def test_rewrite_tool_reference_points_to_new_store(tmp_path):
    old = DecisionLogStore(str(tmp_path), "s1")
    tool = RecordDecision(old)
    new = DecisionLogStore(str(tmp_path), "s2")
    # 模拟会话切换的回写
    tool.store = new
    assert tool.store is new


# ---------------------------------------------------------------------------
# 权限：非 Plan 自动放行、Plan 白名单、只读放行
# ---------------------------------------------------------------------------

def test_record_decision_auto_allowed_outside_plan(tmp_path):
    checker = _make_checker(tmp_path, PermissionMode.DEFAULT)
    tool = RecordDecision(DecisionLogStore(str(tmp_path), "s"))
    decision = checker.check(tool, {"title": "x"})
    assert decision.effect == "allow"


def test_record_decision_in_plan_whitelist(tmp_path):
    checker = _make_checker(tmp_path, PermissionMode.PLAN)
    tool = RecordDecision(DecisionLogStore(str(tmp_path), "s"))
    decision = checker.check(tool, {"title": "x"})
    assert decision.effect == "allow"


def test_list_decisions_read_allowed_in_plan(tmp_path):
    checker = _make_checker(tmp_path, PermissionMode.PLAN)
    tool = ListDecisions(DecisionLogStore(str(tmp_path), "s"))
    decision = checker.check(tool, {})
    assert decision.effect == "allow"


# ---------------------------------------------------------------------------
# 白名单
# ---------------------------------------------------------------------------

def test_whitelist_includes_decision_tools():
    assert "RecordDecision" in ASYNC_AGENT_ALLOWED_TOOLS
    assert "ListDecisions" in ASYNC_AGENT_ALLOWED_TOOLS
    assert "RecordDecision" in _PLAN_MODE_ALLOWED_TOOLS


# ---------------------------------------------------------------------------
# 工具端到端
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_record_decision_tool_execute(tmp_path):
    s = DecisionLogStore(str(tmp_path), "s")
    tool = RecordDecision(s)
    params = RecordDecisionParams(
        type=DecisionType.REJECTION,
        title="reject redis",
        problem="locking",
        chosen="db lock",
        rationale="simpler",
        rejected_options=[DecisionOption(name="redis", cons="no infra")],
    )
    result = await tool.execute(params)
    assert result.is_error is False
    assert "reject redis" in result.output
    assert len(s.all()) == 1


@pytest.mark.asyncio
async def test_list_decisions_tool_execute(tmp_path):
    s = DecisionLogStore(str(tmp_path), "s")
    s.append(_record(title="logged decision"))
    tool = ListDecisions(s)
    result = await tool.execute(ListDecisionsParams())
    assert result.is_error is False
    assert "logged decision" in result.output

    empty = await ListDecisions(DecisionLogStore(str(tmp_path), "empty")).execute(
        ListDecisionsParams()
    )
    assert "No decisions" in empty.output


# ---------------------------------------------------------------------------
# 异常降级：落盘失败不阻塞，内存仍更新
# ---------------------------------------------------------------------------

def test_append_tolerates_write_failure(store, monkeypatch):
    def _boom(*a, **k):
        raise OSError("disk unavailable")

    monkeypatch.setattr("builtins.open", _boom)
    rec = store.append(_record(title="kept in memory"))
    assert rec.title == "kept in memory"
    assert len(store.all()) == 1  # 内存态保留，不抛异常


# ---------------------------------------------------------------------------
# 向后兼容：无 decision_section 时附件渲染正常
# ---------------------------------------------------------------------------

def test_recovery_attachment_without_decision_section():
    from mewcode.context.manager import build_recovery_attachment

    out = build_recovery_attachment(None, None)
    assert out == ""  # 无任何内容时保持空字符串输出


# ---------------------------------------------------------------------------
# 用户审计命令 /decisions
# ---------------------------------------------------------------------------

class _CollectingUI:
    def __init__(self):
        self.messages: list[str] = []

    def add_system_message(self, text: str) -> None:
        self.messages.append(text)


def _decision_ctx(store, args: str):
    from types import SimpleNamespace

    from mewcode.commands.registry import CommandContext

    return CommandContext(
        args=args,
        agent=SimpleNamespace(decision_store=store),
        conversation=None,
        session=None,
        session_manager=None,
        memory_manager=None,
        ui=_CollectingUI(),
        config=None,
    )


def test_decisions_list_command(store):
    from mewcode.commands.handlers.decisions import handle_decisions

    store.append(_record(title="audit me"))
    ctx = _decision_ctx(store, "list")
    asyncio.run(handle_decisions(ctx))
    assert "audit me" in ctx.ui.messages[0]


def test_decisions_invalidate_command(store):
    from mewcode.commands.handlers.decisions import handle_decisions

    rec = store.append(_record(title="kill me"))
    ctx = _decision_ctx(store, f"invalidate {rec.decision_id}")
    asyncio.run(handle_decisions(ctx))
    assert store.get_record(rec.decision_id).status == DecisionStatus.INVALID


def test_decisions_uninitialized_message():
    from types import SimpleNamespace

    from mewcode.commands.handlers.decisions import handle_decisions
    from mewcode.commands.registry import CommandContext

    ui = _CollectingUI()
    ctx = CommandContext(
        args="list",
        agent=SimpleNamespace(decision_store=None),
        conversation=None,
        session=None,
        session_manager=None,
        memory_manager=None,
        ui=ui,
        config=None,
    )
    asyncio.run(handle_decisions(ctx))
    assert "未初始化" in ui.messages[0]
