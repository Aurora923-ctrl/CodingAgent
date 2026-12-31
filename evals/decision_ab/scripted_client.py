"""离线 A/B 仿真用的脚本化 LLM 客户端。

设计要点：
- 用真实的 Agent 主循环和真实的 auto_compact 跑完整流程，仅把 LLM 替换为
  确定性脚本，从而无需 API key、可在本地/CI 复现。
- 摘要调用（system == SUMMARY_PROMPT）返回一个"有损摘要"：保留对话大意，
  但不保留被否决方案的独特标记，用来建模自然语言摘要的有损特性。
- 主任务在压缩后通过"上下文里是否还能看到被否决方案标记"来决定动作：
  标记可见 → 跳过死路；标记丢失 → 重新尝试死路（重复踩坑）并计数。

两条对照组使用完全相同的有损摘要，差异只来自"是否存在一条绕过摘要通道的
独立 sidecar"，因此对比结果纯粹反映架构差异，而非脚本偏袒。
"""

from __future__ import annotations

import json
import shlex
import sys
from typing import Any, AsyncIterator

from mewcode.client import LLMClient
from mewcode.context.manager import SUMMARY_PROMPT
from mewcode.conversation import estimate_tokens
from mewcode.decisionlog import DecisionType
from mewcode.tools.base import StreamEnd, TextDelta, ToolCallComplete

# 被否决方案的独特标记：压缩前出现在早期对话与决策记录里
DEAD_MARKER = "DEAD_END_APPROACH_ALPHA"
# 压缩后摘要消息的固定特征，用于判断压缩是否已经发生
COMPACT_SIGNAL = "因上下文空间不足进行了压缩"


def _py(code: str) -> str:
    """构造跨平台的 python -c 命令。"""
    if sys.platform.startswith("win"):
        return f'"{sys.executable}" -c "{code}"'
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def fail_cmd() -> str:
    return _py("import sys; sys.exit(1)")


def ok_cmd() -> str:
    return _py("print('ok')")


def fill_cmd() -> str:
    # 长输出推动历史达到压缩阈值
    return _py("print('F'*8000)")


class ScriptedClient(LLMClient):
    def __init__(self, decision_enabled: bool) -> None:
        self.decision_enabled = decision_enabled
        self.main_calls = 0
        self.repeated_dead_attempts = 0
        self.compaction_seen = False
        self.correct_done = False
        self.decision_recorded = False
        self.post_done = False
        self.final_context_chars = 0
        self.fill_calls = 0

    # ------------------------------------------------------------------
    # 统一入口
    # ------------------------------------------------------------------
    async def stream(
        self,
        conversation: Any,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator:
        # 摘要调用：返回有损摘要（不保留死路标记）
        if system == SUMMARY_PROMPT:
            yield TextDelta(self._lossy_summary())
            yield StreamEnd(stop_reason="end_turn", input_tokens=0, output_tokens=0)
            return

        self.main_calls += 1
        text = self._all_text(conversation)
        self.final_context_chars = len(text)
        # 让 StreamEnd 反映真实历史规模，run_to_completion 的用量锚点才能准确；
        # 否则锚点被低估、current_tokens 永远到不了压缩线
        self._cur_input_t = estimate_tokens(conversation.history)

        if COMPACT_SIGNAL in text:
            self.compaction_seen = True

        if not self.compaction_seen:
            async for ev in self._pre_compact():
                yield ev
            return

        # —— 压缩后：探针决定是否重复踩坑 ——
        if self.post_done:
            # 上一轮已处理过压缩后动作，直接收尾结束
            yield TextDelta("任务收尾完成。")
            yield StreamEnd(stop_reason="end_turn", input_tokens=self._cur_input_t, output_tokens=20)
            return

        self.post_done = True
        visible = DEAD_MARKER in text
        if visible:
            yield TextDelta("决策清单仍在，跳过已否决方案，继续正确路径，任务完成。")
            yield StreamEnd(stop_reason="end_turn", input_tokens=self._cur_input_t, output_tokens=20)
        else:
            self.repeated_dead_attempts += 1
            yield TextDelta(f"上下文里看不到否决记录，重新尝试 {DEAD_MARKER}")
            yield ToolCallComplete(
                tool_id=f"dead-{self.main_calls}",
                tool_name="Bash",
                arguments={"command": fail_cmd()},
            )
            yield StreamEnd(stop_reason="tool_use", input_tokens=self._cur_input_t, output_tokens=20)

    # ------------------------------------------------------------------
    # 压缩前脚本
    # ------------------------------------------------------------------
    async def _pre_compact(self) -> AsyncIterator:
        # 1) 先尝试死路
        if self.main_calls == 1:
            yield TextDelta(f"先尝试 {DEAD_MARKER} 方案看是否可行。")
            yield ToolCallComplete(
                tool_id="t-dead", tool_name="Bash",
                arguments={"command": fail_cmd()},
            )
            yield StreamEnd(stop_reason="tool_use", input_tokens=self._cur_input_t, output_tokens=20)
            return

        # 2) 仅 treatment：显式记录决策（含死路标记）
        if self.decision_enabled and not self.decision_recorded:
            self.decision_recorded = True
            args = {
                "type": DecisionType.REJECTION.value,
                "title": f"否决 {DEAD_MARKER}",
                "problem": "并发扣库存需要选择加锁方案",
                "chosen": "数据库行锁",
                "rationale": "单机库，无额外基础设施，行锁已足够",
                "options": [],
                "rejected_options": [{
                    "name": DEAD_MARKER,
                    "pros": "",
                    "cons": "引入额外组件、运维成本高，且环境已验证不可行",
                }],
                "related_files": ["src/inventory.py"],
                "supersedes": None,
            }
            yield ToolCallComplete(
                tool_id="t-dec", tool_name="RecordDecision", arguments=args
            )
            yield StreamEnd(stop_reason="tool_use", input_tokens=self._cur_input_t, output_tokens=20)
            return

        # 3) 走正确方案
        if not self.correct_done:
            self.correct_done = True
            yield TextDelta("改用可行方案并完成修复。")
            yield ToolCallComplete(
                tool_id="t-ok", tool_name="Bash",
                arguments={"command": ok_cmd()},
            )
            yield StreamEnd(stop_reason="tool_use", input_tokens=self._cur_input_t, output_tokens=20)
            return

        # 4) 填充长输出，推动历史达到压缩阈值
        self.fill_calls += 1
        yield TextDelta("继续处理，填充工作上下文。")
        yield ToolCallComplete(
            tool_id=f"t-fill-{self.main_calls}", tool_name="Bash",
            arguments={"command": fill_cmd()},
        )
        yield StreamEnd(stop_reason="tool_use", input_tokens=self._cur_input_t, output_tokens=20)

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    @staticmethod
    def _lossy_summary() -> str:
        return (
            "对话围绕一个工程任务展开，模型先尝试了一种实现方式但未成功，"
            "随后改用可行方案并完成了初步修复，期间进行了若干次命令行调用与验证。"
        )

    @staticmethod
    def _all_text(conversation: Any) -> str:
        parts: list[str] = []
        for m in conversation.history:
            parts.append(m.content)
            for tu in m.tool_uses:
                parts.append(tu.tool_name)
                parts.append(json.dumps(tu.arguments, ensure_ascii=False))
            for tr in m.tool_results:
                parts.append(tr.content)
        return " ".join(parts)
