"""决策日志的持久化存储与压缩渲染。

DecisionLogStore 负责把 DecisionRecord 追加写入会话目录下的 sidecar
（decision-log.jsonl），并在上下文压缩时按"类型优先级 + 时间倒序"在固定
预算内渲染决策小节。构造时自动从磁盘加载，支持会话 resume 恢复。

所有方法均不抛异常到主对话：磁盘写失败时仅保留内存态，坏行在加载时跳过。
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from mewcode.decisionlog.models import (
    DECISION_FIELD_MAX_CHARS,
    DECISION_LOG_BUDGET_TOKENS,
    MAX_DECISION_REMINDERS,
    MAX_DECISIONS_INJECT,
    TRUNCATED_SUFFIX,
    TYPE_PRIORITY,
    DecisionOption,
    DecisionRecord,
    DecisionStatus,
    DecisionType,
)
from mewcode.tokenization import count_tokens


class DecisionLogStore:
    def __init__(self, work_dir: str, session_id: str = "") -> None:
        self._lock = threading.Lock()
        self._path = (
            Path(work_dir)
            / ".mewcode"
            / "sessions"
            / (session_id or "default")
            / "decision-log.jsonl"
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # 用户手动失效的 id 持久化在独立状态文件，jsonl 保持 append-only
        self._status_path = self._path.parent / "decision-status.json"
        self._records: list[DecisionRecord] = []
        # 决策缺失兜底：工具失败/试错信号数，写入决策后清零
        self._pending_failures = 0
        # 已发出的补记提醒次数，超过上限后不再阻止压缩（防止上下文撑爆）
        self._reminder_count = 0
        self._load()  # 构造即从磁盘恢复（resume/new/clear 切换后重建）

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    @staticmethod
    def _new_id() -> str:
        return uuid.uuid4().hex[:10]

    def append(self, record: DecisionRecord) -> DecisionRecord:
        """系统自动填充 id/sequence/created_at，写内存并追加落盘。

        不依赖任何外部运行时上下文；磁盘写失败不影响内存态、不阻塞主对话。
        """
        with self._lock:
            # 去重：非显式演进（无 supersedes）时，按内容指纹判重；
            # 带 supersedes 表示这是一次有意的决策演进，必须新增
            if not record.supersedes:
                duplicate = self._find_duplicate(record)
                if duplicate is not None:
                    return duplicate

            record.decision_id = self._new_id()
            record.sequence = len(self._records) + 1  # _load 已恢复历史，序号连续
            record.created_at = datetime.now(timezone.utc).isoformat()
            self._records.append(record)
            # 显式决策已写入，试错信号被消费，不再需要补记提醒
            self._pending_failures = 0

            # 失效机制：标记被本记录取代的旧决策为 superseded（内存态）
            if record.supersedes:
                old = next(
                    (r for r in self._records if r.decision_id == record.supersedes),
                    None,
                )
                if old is not None:
                    old.status = DecisionStatus.SUPERSEDED

            try:
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(record.model_dump_json() + "\n")
            except OSError:
                # 落盘失败降级为纯内存，不拖垮主循环
                pass
        return record

    @staticmethod
    def _normalize(text: str) -> str:
        """归一化：小写并去除所有空白，用于标题去重。"""
        return "".join(text.lower().split())

    def _find_duplicate(self, record: DecisionRecord) -> DecisionRecord | None:
        """同类型且"标题+最终选择"指纹相同即判重。

        只比标题会误杀"标题撞名但选择不同"的决策，故把归一化的 chosen 也纳入
        指纹，精确识别对同一决策点的重复写入，避免重复条目占满注入预算。
        """
        title_key = self._normalize(record.title)
        chosen_key = self._normalize(record.chosen)
        for existing in self._records:
            if (
                existing.type == record.type
                and self._normalize(existing.title) == title_key
                and self._normalize(existing.chosen) == chosen_key
            ):
                return existing
        return None

    # ------------------------------------------------------------------
    # 决策缺失兜底
    # ------------------------------------------------------------------
    def note_tool_failure(self) -> None:
        """记录一次工具失败/试错信号（agent 在工具返回错误时挂钩）。"""
        with self._lock:
            self._pending_failures += 1

    def needs_decision_reminder(self) -> bool:
        """存在未记录的试错、且补记提醒次数未超上限时返回 True。"""
        with self._lock:
            return (
                self._pending_failures > 0
                and self._reminder_count < MAX_DECISION_REMINDERS
            )

    def build_decision_reminder(self) -> str:
        """构造补记提醒文本并递增提醒计数。"""
        with self._lock:
            self._reminder_count += 1
            return (
                "检测到本周期内有工具失败或方案切换，但尚未记录决策。"
                "请立即调用 RecordDecision 记录最终选择、被否决方案及原因，"
                "再继续后续操作；不要重复尝试已被证明不可行的方案。"
            )

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def all(self) -> list[DecisionRecord]:
        with self._lock:
            return list(self._records)

    def get_record(self, decision_id: str) -> DecisionRecord | None:
        with self._lock:
            return next(
                (r for r in self._records if r.decision_id == decision_id),
                None,
            )

    def render_record(self, rec: DecisionRecord) -> str:
        """单条决策的公开渲染入口（供审计命令使用）。"""
        return self._render_record(rec)

    def mark_invalid(self, decision_id: str) -> DecisionRecord | None:
        """用户纠错：把指定决策标记为失效并持久化，重启后仍有效。

        jsonl 保持 append-only，失效 id 写入独立状态文件；找不到 id 返回 None。
        """
        with self._lock:
            rec = next(
                (r for r in self._records if r.decision_id == decision_id),
                None,
            )
            if rec is None:
                return None
            rec.status = DecisionStatus.INVALID
            invalid_ids = self._load_status_overrides()
            invalid_ids.add(decision_id)
            try:
                self._status_path.write_text(
                    json.dumps(
                        {"invalid": sorted(invalid_ids)}, ensure_ascii=False
                    ),
                    encoding="utf-8",
                )
            except OSError:
                # 状态文件写失败：内存态仍生效，仅重启后丢失，不阻塞主流程
                pass
            return rec

    def filter(
        self,
        type: DecisionType | None = None,
        keyword: str = "",
        limit: int = 20,
    ) -> list[DecisionRecord]:
        with self._lock:
            records = list(self._records)
        if type is not None:
            records = [r for r in records if r.type == type]
        kw = (keyword or "").strip().lower()
        if kw:
            records = [r for r in records if self._matches_keyword(r, kw)]
        if limit and limit > 0:
            records = records[:limit]
        return records

    @staticmethod
    def _matches_keyword(record: DecisionRecord, keyword: str) -> bool:
        haystack = " ".join(
            [
                record.title,
                record.problem,
                record.chosen,
                record.rationale,
                " ".join(record.related_files),
                " ".join(o.name + " " + o.cons for o in record.options),
                " ".join(o.name + " " + o.cons for o in record.rejected_options),
            ]
        ).lower()
        return keyword in haystack

    # ------------------------------------------------------------------
    # 压缩注入渲染
    # ------------------------------------------------------------------
    def render_for_compact(self) -> str:
        """选取决策并按时间线渲染；无记录返回空串。

        选择阶段：按"类型优先级 + 时间倒序"考虑候选，并沿 supersedes 把关联
        旧决策一并纳入（关联闭包），避免出现指向未注入决策的悬空引用。
        渲染阶段：最终选中的记录按 sequence 升序（时间线）输出，保证模型读到
        连贯的决策演进，而不是按类型打散的片段。
        """
        with self._lock:
            records = list(self._records)
        if not records:
            return ""

        by_id = {r.decision_id: r for r in records}
        # 候选优先级：类型权重高的先考虑；同类型更新的先考虑
        candidates = sorted(
            records,
            key=lambda r: (TYPE_PRIORITY.get(r.type, 0), r.sequence),
            reverse=True,
        )

        header = (
            "## 关键决策记录（避免重复踩坑）\n\n"
            "以下为当前权威决策清单，独立于对话摘要维护，按时间顺序排列。"
            "不要重新尝试已被否决的方案。\n"
        )
        parts: list[str] = [header]
        used_tokens = count_tokens(header)
        selected: dict[str, DecisionRecord] = {}

        for rec in candidates:
            if len(selected) >= MAX_DECISIONS_INJECT:
                break
            if rec.decision_id in selected:
                continue
            # 失效机制：非 active 决策不主动注入，避免过期约束误导；
            # 它们仍可通过下方 active 记录的关联闭包被带入
            if rec.status != DecisionStatus.ACTIVE:
                continue
            # 关联闭包：沿 supersedes 回溯尚未纳入的旧决策
            chain = self._relation_chain(rec, by_id, selected)
            chain_tokens = sum(
                count_tokens(self._render_record(c)) for c in chain
            )
            if used_tokens + chain_tokens <= DECISION_LOG_BUDGET_TOKENS:
                for c in chain:
                    selected[c.decision_id] = c
                used_tokens += chain_tokens
            else:
                # 整条链放不下：退而只放当前记录（若它自己放得下）
                single = count_tokens(self._render_record(rec))
                if used_tokens + single <= DECISION_LOG_BUDGET_TOKENS:
                    selected[rec.decision_id] = rec
                    used_tokens += single

        if not selected:
            # 一条都放不下，仍注入提示指向文件，避免决策完全不可见
            parts.append(
                "- 决策清单超出当前预算，完整内容请从 sidecar 文件读取。\n"
            )
        else:
            # 按时间线（sequence 升序）渲染，保证因果连贯
            for rec in sorted(selected.values(), key=lambda r: r.sequence):
                parts.append(self._render_record(rec))

        parts.append(
            "\n---\n"
            f"完整决策明细：{self._path.as_posix()}，可用 ListDecisions 查询。\n"
        )
        return "".join(parts)

    def _relation_chain(
        self,
        rec: DecisionRecord,
        by_id: dict[str, DecisionRecord],
        selected: dict[str, DecisionRecord],
    ) -> list[DecisionRecord]:
        """沿 supersedes 回溯，返回 rec 及其尚未纳入的旧决策（按时间从旧到新）。"""
        chain: list[DecisionRecord] = []
        seen: set[str] = set()
        cur: DecisionRecord | None = rec
        while cur is not None and cur.decision_id not in selected:
            if cur.decision_id in seen:  # 防御环状引用
                break
            seen.add(cur.decision_id)
            chain.append(cur)
            parent_id = cur.supersedes
            cur = by_id.get(parent_id) if parent_id else None
        # 回溯得到的是 新→旧，渲染需要 旧→新，反转
        chain.reverse()
        return chain

    def _render_record(self, rec: DecisionRecord) -> str:
        status_tag = (
            "" if rec.status == DecisionStatus.ACTIVE else f" · {rec.status.value}"
        )
        lines = [
            f"### [{rec.type.value}] {self._clip(rec.title)} "
            f"(seq {rec.sequence}{status_tag})"
        ]
        if rec.problem:
            lines.append(f"- 问题：{self._clip(rec.problem)}")

        for opt in rec.options:
            lines.append(self._render_option("候选", opt))

        if rec.chosen:
            lines.append(f"- 最终选择：{self._clip(rec.chosen)}")
        if rec.rationale:
            lines.append(f"- 理由：{self._clip(rec.rationale)}")
        for rejected in rec.rejected_options:
            lines.append(self._render_option("否决", rejected))
        if rec.related_files:
            lines.append(f"- 相关文件：{', '.join(rec.related_files)}")
        if rec.supersedes:
            lines.append(f"- 取代旧决策：{rec.supersedes}")
        if rec.source and rec.source != "main":
            lines.append(f"- 来源：{self._clip(rec.source)}")
        return "\n".join(lines) + "\n"

    def _render_option(self, label: str, opt: DecisionOption) -> str:
        base = f"- {label}方案：{self._clip(opt.name)}"
        detail = opt.cons if label == "否决" else "；".join(
            p for p in (f"优点：{opt.pros}" if opt.pros else "",
                        f"缺点：{opt.cons}" if opt.cons else "") if p
        )
        if detail:
            reason_word = "原因" if label == "否决" else "说明"
            base += f" —— {reason_word}：{self._clip(detail)}"
        return base

    @staticmethod
    def _clip(text: str) -> str:
        """单字段超长截断并标注。"""
        if text and len(text) > DECISION_FIELD_MAX_CHARS:
            return text[:DECISION_FIELD_MAX_CHARS] + TRUNCATED_SUFFIX
        return text

    # ------------------------------------------------------------------
    # 磁盘加载（resume 恢复）
    # ------------------------------------------------------------------
    def _load(self) -> None:
        """从 jsonl 逐行解析，容错跳过坏行；随后重建生命周期状态。"""
        if not self._path.exists():
            return
        with open(self._path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = DecisionRecord.model_validate_json(line)
                except Exception:
                    # 坏行/版本不兼容行：跳过，不影响其他记录
                    continue
                self._records.append(record)
        self._rebuild_statuses()

    def _rebuild_statuses(self) -> None:
        """重启后从 supersedes 关系推导 superseded，并叠加用户手动失效。"""
        by_id = {r.decision_id: r for r in self._records}
        # 1) 被任何记录 supersedes 引用的旧决策 → superseded
        for r in self._records:
            if r.supersedes and r.supersedes in by_id:
                by_id[r.supersedes].status = DecisionStatus.SUPERSEDED
        # 2) 用户手动失效优先级最高，覆盖推导结果
        for iid in self._load_status_overrides():
            if iid in by_id:
                by_id[iid].status = DecisionStatus.INVALID

    def _load_status_overrides(self) -> set[str]:
        """读取用户手动失效的 id 集合；文件缺失/损坏时返回空集。"""
        if not self._status_path.exists():
            return set()
        try:
            data = json.loads(self._status_path.read_text(encoding="utf-8"))
            return set(data.get("invalid", []))
        except (OSError, json.JSONDecodeError):
            return set()
