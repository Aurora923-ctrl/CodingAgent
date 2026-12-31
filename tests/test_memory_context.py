"""Tests for memory and context engineering features."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from mewcode.agent import Agent
from mewcode.client import AnthropicClient
from mewcode.config import ProviderConfig
from mewcode.conversation import ConversationManager
from mewcode.prompts import (
    SYSTEM_DYNAMIC_BOUNDARY,
    build_system_prompt,
    split_system_prompt,
    strip_system_boundary,
)
from mewcode.tools import ToolRegistry


class TestPromptCacheStability:
    def test_default_system_prompt_is_purely_static(self) -> None:
        prompt = build_system_prompt()
        assert SYSTEM_DYNAMIC_BOUNDARY not in prompt
        assert "# Environment" not in prompt
        static_part, dynamic_part = split_system_prompt(prompt)
        assert static_part == prompt
        assert dynamic_part == ""

    def test_dynamic_hook_and_env_split_after_boundary(self, tmp_path) -> None:
        prompt_a = build_system_prompt(hook_prompts=["hook A"], work_dir=str(tmp_path))
        prompt_b = build_system_prompt(hook_prompts=["hook B"], work_dir=str(tmp_path))
        static_a, dyn_a = split_system_prompt(prompt_a)
        static_b, dyn_b = split_system_prompt(prompt_b)
        assert static_a == static_b
        assert "# Environment" in dyn_a
        assert "hook A" in dyn_a
        assert "hook B" in dyn_b
        assert SYSTEM_DYNAMIC_BOUNDARY not in strip_system_boundary(prompt_a)

    @pytest.mark.asyncio
    async def test_anthropic_client_places_cache_control_only_on_static_block(self, monkeypatch) -> None:
        cfg = ProviderConfig(
            name="test",
            protocol="anthropic",
            base_url="https://api.anthropic.com",
            model="claude-sonnet-4-5",
            api_key="sk-test",
        )
        client = AnthropicClient(cfg)
        captured: dict = {}

        class _FakeStreamCtx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

            async def get_final_message(self):
                msg = MagicMock()
                msg.stop_reason = "end_turn"
                msg.usage.input_tokens = 10
                msg.usage.output_tokens = 5
                msg.usage.cache_read_input_tokens = 0
                msg.usage.cache_creation_input_tokens = 0
                return msg

        def fake_stream(**kwargs):
            captured.update(kwargs)
            return _FakeStreamCtx()

        monkeypatch.setattr(client._client.messages, "stream", fake_stream)
        conv = ConversationManager()
        conv.add_user_message("hi")

        sys_prompt = build_system_prompt(hook_prompts=["dynamic note"])
        events = [e async for e in client.stream(conv, system=sys_prompt)]
        assert events
        blocks = captured["system"]
        assert len(blocks) == 2
        assert blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in blocks[1]
        assert "dynamic note" in blocks[1]["text"]

    def test_deferred_tools_reminder_not_duplicated_across_turns(self) -> None:
        registry = ToolRegistry()
        registry.get_deferred_tool_names = lambda: ["mcp__github__create_issue"]  # type: ignore[method-assign]
        agent = Agent(
            client=MagicMock(),
            registry=registry,
            protocol="anthropic",
        )
        conv = ConversationManager()

        agent._inject_turn_reminders(conv, 1)
        agent._inject_turn_reminders(conv, 2)
        agent._inject_turn_reminders(conv, 3)

        reminders = [
            m for m in conv.history if "Additional deferred tools are available" in m.content
        ]
        assert len(reminders) == 1

        # Resetting signature (as after compact) allows re-injection once.
        agent._deferred_tools_reminder_sig = None
        agent._inject_turn_reminders(conv, 4)
        reminders = [
            m for m in conv.history if "Additional deferred tools are available" in m.content
        ]
        assert len(reminders) == 2


class TestMemoryRecallTimingAndDedup:
    @pytest.mark.asyncio
    async def test_recall_injected_before_first_llm_call_when_fast(self) -> None:
        import asyncio
        from mewcode.tools.base import StreamEnd, TextDelta

        seen_histories: list[list[str]] = []

        class _FakeClient:
            async def stream(self, conversation, system="", tools=None):
                seen_histories.append([m.content for m in conversation.history])
                yield TextDelta("done")
                yield StreamEnd(stop_reason="end_turn", input_tokens=20, output_tokens=5)

        agent = Agent(
            client=_FakeClient(),  # type: ignore[arg-type]
            registry=ToolRegistry(),
            protocol="anthropic",
        )

        async def _fast_recall() -> str:
            await asyncio.sleep(0.01)
            return "RECALLED_MEMORY_PAYLOAD"

        agent.memory_recall_task = asyncio.create_task(_fast_recall())
        agent._memory_recall_consumed = False

        conv = ConversationManager()
        conv.add_user_message("answer without tools")
        events = [e async for e in agent.run(conv)]
        assert events
        assert seen_histories
        assert any("RECALLED_MEMORY_PAYLOAD" in c for c in seen_histories[0])
        assert agent._memory_recall_consumed is True

    @pytest.mark.asyncio
    async def test_app_prefetch_dedups_already_surfaced_and_forwards_recent_tools(self) -> None:
        from unittest.mock import patch
        from mewcode.app import MewCodeApp
        from mewcode.memory.retrieval.retriever import RecalledMemory

        app = MewCodeApp.__new__(MewCodeApp)
        app.memory_manager = MagicMock()
        app._selected_provider = object()
        app._record_recent_tool("ReadFile")

        recorded_calls: list[tuple[set[str], list[str] | None]] = []

        class _SpyRetriever:
            async def recall(self, query, already_surfaced=None, recent_tools=None):
                surfaced = set(already_surfaced or set())
                recorded_calls.append((surfaced, recent_tools))
                if "/mem/a.md" in surfaced:
                    return []
                return [RecalledMemory("/mem/a.md", 100, 0.9)]

        app.memory_retriever = _SpyRetriever()

        async def _empty_selector(query: str) -> str:
            return ""

        app._recall_via_selector = _empty_selector

        with patch("mewcode.app.render_reminder", return_value="MEM_A"):
            first = await app._prefetch_relevant_memories("q1")
            second = await app._prefetch_relevant_memories("q2")

        assert first == "MEM_A"
        assert second == ""
        assert recorded_calls[0] == (set(), ["ReadFile"])
        assert recorded_calls[1] == ({"/mem/a.md"}, ["ReadFile"])


class TestCompactFixesAndFrontmatter:
    @pytest.mark.asyncio
    async def test_auto_compact_preserves_keep_tail_spills_passes_focus_and_omits_tools(
        self, tmp_path
    ) -> None:
        from mewcode.context.manager import (
            auto_compact,
            make_persisted_preview,
            persist_tool_result,
        )
        from mewcode.conversation import Message, ToolResultBlock, ToolUseBlock
        from mewcode.tools.base import StreamEnd, TextDelta

        session_dir = tmp_path / "tool-results"
        session_dir.mkdir()
        old_fp = persist_tool_result("old_spill", "x" * 10000, session_dir)
        keep_fp = persist_tool_result("keep_spill", "y" * 10000, session_dir)

        conv = ConversationManager()
        # Enough prefix tokens to exceed MIN_SUMMARIZE_PREFIX_TOKENS (2000)
        for i in range(6):
            conv.add_user_message(f"old user message {i} " + ("alpha " * 300))
            conv.add_assistant_message(f"old assistant {i} " + ("beta " * 300))
        conv.add_assistant_message(
            "calling tool",
            tool_uses=[ToolUseBlock("keep_spill", "ReadFile", {"file_path": "a.py"})],
        )
        conv.add_tool_results_message(
            [ToolResultBlock("keep_spill", make_persisted_preview("y" * 10000, keep_fp))]
        )
        conv.add_assistant_message("recent final answer")

        seen_tools = []
        seen_prompts = []

        class _SummaryClient:
            async def stream(self, conversation, system="", tools=None):
                seen_tools.append(tools)
                seen_prompts.append(conversation.history[-1].content)
                yield TextDelta("<summary>compact ok</summary>")
                yield StreamEnd(stop_reason="end_turn", input_tokens=50, output_tokens=10)

        ev = await auto_compact(
            conv,
            _SummaryClient(),
            context_window=200_000,
            session_dir=session_dir,
            manual=True,
            tool_schemas=[{"name": "ReadFile", "description": "read"}],
            focus="preserve DB migration steps",
        )
        assert ev is not None and not isinstance(ev, str)
        assert seen_tools == [None]
        assert "preserve DB migration steps" in seen_prompts[0]
        assert not old_fp.exists()
        assert keep_fp.exists()

    @pytest.mark.asyncio
    async def test_extract_uses_flat_frontmatter_and_merges_existing_file(
        self, tmp_path, monkeypatch
    ) -> None:
        from mewcode.memory.auto_memory import MemoryManager, parse_frontmatter
        from mewcode.tools.base import StreamEnd, TextDelta

        user_mem = tmp_path / "user_mem"
        user_mem.mkdir()
        monkeypatch.setattr("mewcode.memory.auto_memory.get_user_auto_mem_path", lambda: str(user_mem) + "/")
        mgr = MemoryManager(str(tmp_path / "proj"))

        existing = user_mem / "feedback_style.md"
        existing.write_text(
            "---\nname: feedback_style\ndescription: Style prefs\ntype: feedback\n---\n\nAlways use pytest.\n",
            encoding="utf-8",
        )

        class _ExtractClient:
            async def stream(self, conversation, system="", tools=None):
                yield TextDelta(
                    "MEMORY_NAME: feedback_style\n"
                    "MEMORY_TYPE: feedback\n"
                    "MEMORY_DESC: Style prefs updated\n"
                    "MEMORY_BODY: Prefer concise responses.\n"
                    "---\n"
                )
                yield StreamEnd(stop_reason="end_turn", input_tokens=10, output_tokens=10)

        conv = ConversationManager()
        conv.add_user_message("Prefer concise responses.")
        await mgr.extract(_ExtractClient(), conv, "anthropic")

        text = existing.read_text(encoding="utf-8")
        assert "metadata:" not in text
        assert "\ntype: feedback\n" in text
        assert "Always use pytest." in text
        assert "Prefer concise responses." in text
        mf = parse_frontmatter(text)
        assert mf.type == "feedback"


class TestMicroCompact:
    def test_micro_compact_clears_old_large_tool_results_only(self) -> None:
        from mewcode.context import MICRO_COMPACT_PLACEHOLDER, micro_compact
        from mewcode.conversation import ToolResultBlock, ToolUseBlock

        conv = ConversationManager()
        for i in range(6):
            conv.add_assistant_message(
                f"step {i}",
                tool_uses=[ToolUseBlock(f"tu_{i}", "ReadFile", {"file_path": f"f{i}.py"})],
            )
            conv.add_tool_results_message(
                [ToolResultBlock(f"tu_{i}", f"PAYLOAD_{i}_" + ("x" * 2000))]
            )

        res = micro_compact(conv, keep_recent=4, min_chars=1000)
        assert res.cleared_count == 2
        assert res.saved_chars > 3000
        assert res.saved_tokens > 0

        # Oldest 2 cleared, newest 4 preserved verbatim
        tool_msgs = [m for m in conv.history if m.tool_results]
        assert tool_msgs[0].tool_results[0].content == MICRO_COMPACT_PLACEHOLDER
        assert tool_msgs[1].tool_results[0].content == MICRO_COMPACT_PLACEHOLDER
        for idx in range(2, 6):
            assert tool_msgs[idx].tool_results[0].content.startswith(f"PAYLOAD_{idx}_")

    @pytest.mark.asyncio
    async def test_auto_compact_skips_llm_when_micro_compact_suffices(self, tmp_path) -> None:
        from mewcode.context import auto_compact
        from mewcode.conversation import ToolResultBlock, ToolUseBlock

        conv = ConversationManager()
        for i in range(6):
            conv.add_assistant_message(
                f"step {i}",
                tool_uses=[ToolUseBlock(f"tu_{i}", "ReadFile", {"file_path": f"f{i}.py"})],
            )
            # First two have huge tool outputs; clearing them frees > 30k tokens
            size = 70_000 if i < 2 else 500
            conv.add_tool_results_message([ToolResultBlock(f"tu_{i}", "x" * size)])

        # Anchor slightly above soft_threshold (167_000 for 200k window)
        conv.record_usage_anchor(input_tokens=170_000)

        llm_called = False

        class _ShouldNotBeCalledClient:
            async def stream(self, *args, **kwargs):
                nonlocal llm_called
                llm_called = True
                yield  # pragma: no cover

        result = await auto_compact(
            conv, _ShouldNotBeCalledClient(), context_window=200_000, session_dir=tmp_path
        )
        assert result is None
        assert llm_called is False
        assert conv.current_tokens() < 167_000


class TestReactiveCompact:
    @pytest.mark.asyncio
    async def test_reactive_compact_recovers_from_prompt_too_long(self, tmp_path) -> None:
        from mewcode.agent import CompactNotification, LoopComplete, RetryEvent
        from mewcode.client import LLMError
        from mewcode.tools.base import StreamEnd, TextDelta

        calls = 0

        class _BoomThenOkClient:
            async def stream(self, conversation, system="", tools=None):
                nonlocal calls
                calls += 1
                # Summary call uses SUMMARY_PROMPT as system
                if "CRITICAL: Respond with TEXT ONLY" in system:
                    yield TextDelta("<summary>Emergency compacted summary</summary>")
                    yield StreamEnd(stop_reason="end_turn", input_tokens=30, output_tokens=10)
                    return
                if calls == 1:
                    raise LLMError("API error (400): prompt is too long: 210000 tokens > 200000 maximum")
                yield TextDelta("Recovered after reactive compact!")
                yield StreamEnd(stop_reason="end_turn", input_tokens=50, output_tokens=10)

        agent = Agent(
            client=_BoomThenOkClient(),  # type: ignore[arg-type]
            registry=ToolRegistry(),
            protocol="anthropic",
            work_dir=str(tmp_path),
            context_window=200_000,
        )
        conv = ConversationManager()
        # Enough history so auto_compact has a prefix > MIN_SUMMARIZE_PREFIX_TOKENS
        for i in range(6):
            conv.add_user_message(f"u{i} " + ("word " * 300))
            conv.add_assistant_message(f"a{i} " + ("resp " * 300))
        conv.add_user_message("final question")

        events = [e async for e in agent.run(conv)]
        assert any(isinstance(e, CompactNotification) for e in events)
        assert any(isinstance(e, RetryEvent) for e in events)
        assert any(isinstance(e, LoopComplete) for e in events)
        assert calls == 3  # 1 failed -> 1 summary -> 1 recovered


class TestTokenizerAndReadFileDedup:
    def test_conversation_estimate_tokens_uses_real_tokenizer_for_chinese(self) -> None:
        from mewcode.conversation import estimate_tokens
        from mewcode.tokenization import count_tokens, tokenizer_available

        conv = ConversationManager()
        text = "这是一段用于测试中文分词准确度的长文本内容，用来验证不再使用粗略字符除法。"
        conv.add_user_message(text)
        assert estimate_tokens(conv.history) == count_tokens(text)
        if tokenizer_available():
            # Chinese text in BPE has far more tokens than len / 3.5
            assert estimate_tokens(conv.history) > int(len(text) / 3.5)

    @pytest.mark.asyncio
    async def test_read_file_dedups_unchanged_large_file_and_resets_after_clear(
        self, tmp_path
    ) -> None:
        from mewcode.tools.file_state_cache import FileStateCache
        from mewcode.tools.read_file import Params, ReadFile

        big_file = tmp_path / "big.py"
        big_file.write_text("\n".join(f"line_{i} = {i}" for i in range(80)), encoding="utf-8")

        cache = FileStateCache()
        tool = ReadFile(file_state_cache=cache)
        tool.work_dir = str(tmp_path)

        # First read returns full content
        r1 = await tool.execute(Params(file_path=str(big_file)))
        assert "1\tline_0 = 0" in r1.output
        assert "80\tline_79 = 79" in r1.output

        # Second identical read is deduplicated
        r2 = await tool.execute(Params(file_path=str(big_file)))
        assert "File unchanged since last read" in r2.output
        assert len(r2.output) < len(r1.output)

        # force=True bypasses dedup
        r3 = await tool.execute(Params(file_path=str(big_file), force=True))
        assert "1\tline_0 = 0" in r3.output

        # Clearing read ranges (as after compact) allows full read again
        cache.clear_read_ranges()
        r4 = await tool.execute(Params(file_path=str(big_file)))
        assert "1\tline_0 = 0" in r4.output


class TestRollingSessionMemory:
    @pytest.mark.asyncio
    async def test_session_memory_updates_and_feeds_into_auto_compact(self, tmp_path) -> None:
        from mewcode.context.manager import auto_compact
        from mewcode.memory.session_memory import SessionMemoryManager
        from mewcode.tools.base import StreamEnd, TextDelta

        sm = SessionMemoryManager(str(tmp_path), "sess_1", min_new_messages=4)
        conv = ConversationManager()
        for i in range(8):
            conv.add_user_message(f"goal {i} " + ("detail " * 400))
            conv.add_assistant_message(f"progress {i} " + ("output " * 400))

        assert sm.should_update(conv)

        class _NoteClient:
            async def stream(self, conversation, system="", tools=None):
                yield TextDelta("# Session Title\nAuth refactor\n\n## Current State\nMigrating JWT")
                yield StreamEnd(stop_reason="end_turn", input_tokens=40, output_tokens=20)

        updated = await sm.maybe_update(_NoteClient(), conv)
        assert updated is True
        note_text = sm.load()
        assert "Migrating JWT" in note_text
        assert not sm.should_update(conv)  # cursor advanced

        # Now verify auto_compact receives session_memory baseline
        seen_baseline = []

        class _SummaryClient:
            async def stream(self, conversation, system="", tools=None):
                seen_baseline.append("\n".join(m.content for m in conversation.history))
                yield TextDelta("<summary>Merged with session memory</summary>")
                yield StreamEnd(stop_reason="end_turn", input_tokens=50, output_tokens=15)

        ev = await auto_compact(
            conv,
            _SummaryClient(),
            context_window=200_000,
            session_dir=tmp_path / "tool-results",
            manual=True,
            session_memory=note_text,
        )
        assert ev is not None and not isinstance(ev, str)
        assert seen_baseline and "Migrating JWT" in seen_baseline[0]


class TestForkExtractPathRulesAndDreamLock:
    @pytest.mark.asyncio
    async def test_extract_via_fork_skips_when_main_agent_wrote_memory(
        self, tmp_path, monkeypatch
    ) -> None:
        from mewcode.conversation import ToolUseBlock
        from mewcode.memory.auto_memory import MemoryManager

        user_mem = tmp_path / "user_mem"
        user_mem.mkdir()
        monkeypatch.setattr(
            "mewcode.memory.auto_memory.get_user_auto_mem_path",
            lambda: str(user_mem) + "/",
        )
        mgr = MemoryManager(str(tmp_path / "proj"))

        conv = ConversationManager()
        conv.add_user_message("remember I prefer ruff")
        conv.add_assistant_message(
            "saved",
            tool_uses=[
                ToolUseBlock(
                    "t1",
                    "WriteFile",
                    {"file_path": str(user_mem / "feedback_ruff.md"), "content": "use ruff"},
                )
            ],
        )

        called = False

        class _NeverCalledClient:
            async def stream(self, *args, **kwargs):
                nonlocal called
                called = True
                yield  # pragma: no cover

        ran = await mgr.extract_via_fork(_NeverCalledClient(), conv, "anthropic")
        assert ran is False
        assert called is False

    @pytest.mark.asyncio
    async def test_extract_via_fork_runs_with_read_edit_tools_and_no_bash(
        self, tmp_path, monkeypatch
    ) -> None:
        from mewcode.memory.auto_memory import MemoryManager
        from mewcode.tools.base import StreamEnd, TextDelta

        user_mem = tmp_path / "user_mem"
        user_mem.mkdir()
        monkeypatch.setattr(
            "mewcode.memory.auto_memory.get_user_auto_mem_path",
            lambda: str(user_mem) + "/",
        )
        mgr = MemoryManager(str(tmp_path / "proj"))

        seen_tool_names: list[list[str]] = []

        class _SpyForkClient:
            async def stream(self, conversation, system="", tools=None):
                seen_tool_names.append([t["name"] for t in (tools or [])])
                yield TextDelta("Scope: none")
                yield StreamEnd(stop_reason="end_turn", input_tokens=20, output_tokens=5)

        conv = ConversationManager()
        conv.add_user_message("Remember we deploy on Fridays only")
        conv.add_assistant_message("Got it.")

        ran = await mgr.extract_via_fork(_SpyForkClient(), conv, "anthropic")
        assert ran is True
        assert seen_tool_names
        assert "ReadFile" in seen_tool_names[0]
        assert "EditFile" in seen_tool_names[0]
        assert "WriteFile" in seen_tool_names[0]
        assert "Bash" not in seen_tool_names[0]

    def test_path_scoped_rules_and_subdirectory_lazy_mewcode_md(self, tmp_path) -> None:
        from mewcode.memory.instructions import DynamicInstructionTracker, load_instructions

        rules_dir = tmp_path / ".mewcode" / "rules"
        rules_dir.mkdir(parents=True)
        (rules_dir / "api_rule.md").write_text(
            "---\npaths:\n  - src/api/**\n---\n\nAlways validate API request schemas.\n",
            encoding="utf-8",
        )
        (rules_dir / "global_rule.md").write_text(
            "Always keep functions small.\n", encoding="utf-8"
        )

        sub_dir = tmp_path / "src" / "api"
        sub_dir.mkdir(parents=True)
        (sub_dir / "MEWCODE.md").write_text(
            "API module uses FastAPI routers.", encoding="utf-8"
        )
        api_file = sub_dir / "users.py"
        api_file.write_text("# users\n", encoding="utf-8")
        other_file = tmp_path / "README.md"
        other_file.write_text("# readme\n", encoding="utf-8")

        # Global rule is loaded upfront; path-scoped rule is NOT loaded upfront
        initial = load_instructions(str(tmp_path))
        assert "Always keep functions small." in initial
        assert "Always validate API request schemas." not in initial

        tracker = DynamicInstructionTracker(str(tmp_path))
        # Unrelated file triggers nothing
        assert tracker.on_file_access(str(other_file)) == []

        # Accessing src/api/users.py triggers both path-scoped rule and subdirectory MEWCODE.md
        hits = tracker.on_file_access(str(api_file))
        joined = "\n".join(hits)
        assert "Always validate API request schemas." in joined
        assert "API module uses FastAPI routers." in joined

        # Second access does not duplicate
        assert tracker.on_file_access(str(api_file)) == []

        # Reset (after compact) allows re-triggering
        tracker.reset()
        assert len(tracker.on_file_access(str(api_file))) == 2

    def test_consolidation_permission_checker_locks_bash_readonly_and_mem_writes(
        self, tmp_path
    ) -> None:
        from mewcode.memory.consolidation import (
            _ConsolidationPermissionChecker,
            is_readonly_bash_command,
        )
        from mewcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionMode,
            RuleEngine,
        )
        from mewcode.tools.bash import Bash
        from mewcode.tools.write_file import WriteFile

        assert is_readonly_bash_command("ls -la .mewcode/memory")
        assert is_readonly_bash_command("grep -rn foo .mewcode/sessions | head -n 20")
        assert is_readonly_bash_command("git status")
        assert not is_readonly_bash_command("echo hi > hacked.txt")
        assert not is_readonly_bash_command("rm -rf .")
        assert not is_readonly_bash_command("git commit -m test")
        assert not is_readonly_bash_command("ls && rm foo.txt")

        user_mem = tmp_path / "user_mem"
        proj_root = tmp_path / "proj"
        (proj_root / ".mewcode" / "memory").mkdir(parents=True)
        user_mem.mkdir()

        checker = _ConsolidationPermissionChecker(
            project_root=str(proj_root),
            user_mem_dir=str(user_mem),
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(proj_root), [str(user_mem)]),
            rule_engine=RuleEngine(),
            mode=PermissionMode.BYPASS,
        )
        bash = Bash()
        write_tool = WriteFile()

        assert checker.check(bash, {"command": "ls -la"}).effect == "allow"
        assert checker.check(bash, {"command": "echo bad > a.py"}).effect == "deny"
        assert (
            checker.check(
                write_tool,
                {"file_path": str(proj_root / ".mewcode" / "memory" / "note.md")},
            ).effect
            == "allow"
        )
        assert (
            checker.check(
                write_tool,
                {"file_path": str(proj_root / "src" / "main.py")},
            ).effect
            == "deny"
        )


class TestResumeContinuityAndSubagentBudget:
    def test_compact_boundary_persists_and_restores_recovery_attachment(self, tmp_path) -> None:
        from mewcode.conversation import Message
        from mewcode.memory.session import (
            SessionManager,
            make_compact_boundary,
            parse_compact_boundary_full,
        )

        sm = SessionManager(str(tmp_path))
        sess = sm.create()
        sess.append(Message(role="user", content="old message"))
        rec = make_compact_boundary(
            summary="Early work summary",
            keep=[Message(role="user", content="recent tail")],
            attachment="## 最近读过的文件\n### app.py",
        )
        sess.append_record(rec)
        sess.close()

        summary, keep, att = parse_compact_boundary_full(rec)
        assert summary == "Early work summary"
        assert len(keep) == 1
        assert "app.py" in att

        resumed = sm.resume(sess.session_id)
        assert resumed is not None
        assert len(resumed.messages) == 2
        assert "Early work summary" in resumed.messages[0].content
        assert "## 最近读过的文件" in resumed.messages[0].content
        assert "app.py" in resumed.messages[0].content
        assert resumed.messages[1].content == "recent tail"
        resumed.session.close()

    @pytest.mark.asyncio
    async def test_session_resume_restores_session_memory_and_decision_log(self, tmp_path) -> None:
        from mewcode.commands.handlers.session import handle_session
        from mewcode.commands.registry import CommandContext
        from mewcode.conversation import Message
        from mewcode.decisionlog import DecisionLogStore, DecisionRecord, DecisionType
        from mewcode.memory.session import SessionManager
        from mewcode.memory.session_memory import session_memory_path

        sm = SessionManager(str(tmp_path))
        sess = sm.create()
        sess.append(Message(role="user", content="initial request"))
        sid = sess.session_id
        sess.close()

        # Persist a rolling session memory note and a decision for this session
        note_fp = session_memory_path(str(tmp_path), sid)
        note_fp.parent.mkdir(parents=True, exist_ok=True)
        note_fp.write_text("# Session Title\nPayments migration\n", encoding="utf-8")

        dstore = DecisionLogStore(str(tmp_path), sid)
        dstore.append(
            DecisionRecord(
                type=DecisionType.APPROACH,
                title="Use Stripe idempotency keys",
                problem="Retry requests could double-charge users",
                chosen="UUID v4 per charge",
                rationale="Prevent duplicate billing on retries",
            )
        )

        agent = Agent(
            client=MagicMock(),
            registry=ToolRegistry(),
            protocol="anthropic",
            work_dir=str(tmp_path),
        )
        restored_conv_box: list[ConversationManager] = []
        ui = MagicMock()
        ui.add_system_message = MagicMock()

        async def _noop_render(msgs):
            pass

        ctx = CommandContext(
            args=f"resume {sid}",
            conversation=ConversationManager(),
            agent=agent,
            session=None,
            session_manager=sm,
            memory_manager=None,
            ui=ui,
            config={
                "set_session": lambda s: None,
                "set_conversation": lambda c: restored_conv_box.append(c),
                "render_restored": _noop_render,
            },
        )
        await handle_session(ctx)

        assert len(restored_conv_box) == 1
        joined = "\n".join(m.content for m in restored_conv_box[0].history)
        assert "Payments migration" in joined
        assert "Use Stripe idempotency keys" in joined
        assert agent.decision_store is not None
        assert len(agent.decision_store.all()) == 1

    def test_subagent_and_mailbox_output_budget_spills_oversized_messages(self, tmp_path) -> None:
        from mewcode.context import apply_subagent_output_budget
        from mewcode.context.manager import PERSISTED_TAG
        from mewcode.teams.mailbox import Mailbox, MailboxMessage

        # 1) Direct subagent budget check
        short = "short summary"
        assert apply_subagent_output_budget(short, tmp_path, "worker", limit=100) == short

        huge = "A" * 15_000
        spilled = apply_subagent_output_budget(huge, tmp_path, "worker-1", limit=12_000)
        assert spilled.startswith(PERSISTED_TAG)
        assert len(spilled) < 3_000
        spill_files = list(tmp_path.glob("agent_worker-1_*.txt"))
        assert len(spill_files) == 1
        assert spill_files[0].read_text(encoding="utf-8") == huge

        # 2) Mailbox consumption in Agent spills oversized teammate reports
        mb_dir = tmp_path / "mailboxes"
        mb = Mailbox(mb_dir)
        mb._write_inbox(
            "lead_1",
            [MailboxMessage(from_agent="worker_2", text="B" * 20_000)],
        )

        team_mgr = MagicMock()
        team_mgr.get_mailbox.return_value = mb

        agent = Agent(
            client=MagicMock(),
            registry=ToolRegistry(),
            protocol="anthropic",
            work_dir=str(tmp_path),
        )
        agent.agent_id = "lead_1"
        agent.team_name = "demo-team"
        agent._team_manager = team_mgr

        conv = ConversationManager()
        agent._consume_mailbox(conv)
        assert len(conv.history) == 1
        assert "[Message from worker_2]" in conv.history[0].content
        assert PERSISTED_TAG in conv.history[0].content
        assert len(conv.history[0].content) < 3_000
