"""编码工具增强、静态诊断、轨迹防护与 Worktree 合入回归测试。

覆盖：
1. Grep / Glob 异步非阻塞检索（rg + Python 原地剪枝兜底，跳过 node_modules 与二进制文件，支持截断）；
2. EditFile 原子多 Hunk、replace_all、行尾空白容错、失败最相似行窗口提示；
3. Post-Edit 静态诊断直注（EditFile / WriteFile 写入 Python 语法错误时毫秒级返回诊断）；
4. TrajectoryGuard 鬼打墙检测（连续相同失败调用打断）与 Token/成本预算熔断；
5. WorktreeDiff / WorktreeIntegrate（无副作用冲突预检 + 安全合入 + Coordinator 白名单）；
6. FileHistory 新建文件 /rewind 回滚清理 Bug 修复。
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from pydantic import BaseModel

from mewcode.agent import Agent, AgentRunIncompleteError, ErrorEvent
from mewcode.agents.tool_filter import COORDINATOR_MODE_ALLOWED_TOOLS
from mewcode.client import LLMClient
from mewcode.conversation import ConversationManager
from mewcode.filehistory import FileHistory
from mewcode.tools import ToolRegistry
from mewcode.tools.base import (
    StreamEnd,
    StreamEvent,
    TextDelta,
    Tool,
    ToolCallComplete,
    ToolErrorCode,
    ToolResult,
)
from mewcode.tools.edit_file import EditFile, EditOperation, Params as EditParams
from mewcode.tools.glob import Glob, Params as GlobParams
from mewcode.tools.grep import Grep, Params as GrepParams
from mewcode.tools.worktree_integrate import (
    WorktreeDiffParams,
    WorktreeDiffTool,
    WorktreeIntegrateParams,
    WorktreeIntegrateTool,
)
from mewcode.tools.write_file import WriteFile, Params as WriteParams
from mewcode.trajectory_guard import TrajectoryGuard
from mewcode.worktree.manager import WorktreeManager


# ---------------------------------------------------------------------------
# 1. Grep / Glob 异步非阻塞检索
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grep_skips_ignored_dirs_and_binary_files(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("needle = 1\nother = 2\nneedle = 3\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("needle = 999\n", encoding="utf-8")
    (tmp_path / "src" / "bin.dat").write_bytes(b"\x00\x01needle\x00\x02")

    # 强制测试 Python 原地剪枝兜底路径
    monkeypatch.setattr("mewcode.tools.grep.shutil.which", lambda _name: None)

    grep = Grep()
    res = await grep.execute(GrepParams(pattern="needle", path=str(tmp_path), max_results=1))
    assert not res.is_error
    assert "node_modules" not in res.output
    assert "bin.dat" not in res.output
    assert "app.py:1:needle = 1" in res.output
    assert "truncated at 1 matches" in res.output


@pytest.mark.asyncio
async def test_glob_prunes_skip_dirs_and_respects_max_results(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one.py").write_text("x=1\n", encoding="utf-8")
    (tmp_path / "a" / "two.py").write_text("x=2\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.py").write_text("x=3\n", encoding="utf-8")

    glob_tool = Glob()
    res = await glob_tool.execute(GlobParams(pattern="**/*.py", path=str(tmp_path), max_results=1))
    assert not res.is_error
    assert "node_modules" not in res.output
    assert "truncated at 1 files" in res.output


# ---------------------------------------------------------------------------
# 2. EditFile 原子多 Hunk、空白容错、相似行提示 & Post-Edit 静态诊断
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edit_file_atomic_multi_hunk_rolls_back_on_failure(tmp_path: Path):
    f = tmp_path / "mod.py"
    original = "a = 1\nb = 2\nc = 3\n"
    f.write_text(original, encoding="utf-8")

    tool = EditFile()
    # 第二个 hunk 故意失败，文件必须完全不被修改
    res_fail = await tool.execute(
        EditParams(
            file_path=str(f),
            edits=[
                EditOperation(old_string="a = 1", new_string="a = 10"),
                EditOperation(old_string="z = 999", new_string="z = 0"),
            ],
        )
    )
    assert res_fail.is_error
    assert f.read_text(encoding="utf-8") == original

    # 全部合法时一次性原子落盘
    res_ok = await tool.execute(
        EditParams(
            file_path=str(f),
            edits=[
                EditOperation(old_string="a = 1", new_string="a = 10"),
                EditOperation(old_string="c = 3", new_string="c = 30"),
            ],
        )
    )
    assert not res_ok.is_error
    assert f.read_text(encoding="utf-8") == "a = 10\nb = 2\nc = 30\n"


@pytest.mark.asyncio
async def test_edit_file_trailing_whitespace_tolerance_and_closest_hint(tmp_path: Path):
    f = tmp_path / "ws.py"
    f.write_text("def greet(name):   \n    return f'hi {name}'  \n", encoding="utf-8")

    tool = EditFile()
    # 忽略行尾空白仍可唯一匹配成功
    res = await tool.execute(
        EditParams(
            file_path=str(f),
            old_string="def greet(name):\n    return f'hi {name}'",
            new_string="def greet(name):\n    return f'hello {name}'",
        )
    )
    assert not res.is_error
    assert "hello {name}" in f.read_text(encoding="utf-8")

    # 故意拼错一个词，应返回最接近的行号窗口提示
    res_miss = await tool.execute(
        EditParams(
            file_path=str(f),
            old_string="def greet(user_name):\n    return f'hello {name}'",
            new_string="pass",
        )
    )
    assert res_miss.is_error
    assert "Closest match in file" in res_miss.output
    assert "def greet(name):" in res_miss.output


@pytest.mark.asyncio
async def test_post_edit_diagnostics_reports_python_syntax_error(tmp_path: Path):
    f = tmp_path / "broken.py"
    f.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    edit_tool = EditFile()
    res = await edit_tool.execute(
        EditParams(
            file_path=str(f),
            old_string="def add(a, b):",
            new_string="def add(a, b)",  # 缺少冒号
        )
    )
    assert not res.is_error
    assert "[Post-Edit Diagnostics]" in res.output
    assert "SyntaxError" in res.output

    write_tool = WriteFile()
    f2 = tmp_path / "broken2.py"
    res2 = await write_tool.execute(
        WriteParams(file_path=str(f2), content="if True\n    pass\n")
    )
    assert not res2.is_error
    assert "[Post-Edit Diagnostics]" in res2.output
    assert "SyntaxError" in res2.output


# ---------------------------------------------------------------------------
# 3. TrajectoryGuard 鬼打墙检测与预算熔断
# ---------------------------------------------------------------------------


class _DummyParams(BaseModel):
    x: int = 1


class _AlwaysFailTool(Tool):
    name = "AlwaysFail"
    description = "always fails"
    params_model = _DummyParams
    category = "read"

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult.failure("boom", ToolErrorCode.EXECUTION_FAILED)


class _ScriptedClient(LLMClient):
    model = "claude-sonnet-4-6"

    def __init__(self, turns: list[list[StreamEvent]]) -> None:
        self._turns = list(turns)
        self.seen_messages: list[list[Any]] = []

    async def stream(
        self,
        conversation: ConversationManager,
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.seen_messages.append(conversation.get_messages())
        for ev in self._turns.pop(0):
            yield ev


@pytest.mark.asyncio
async def test_trajectory_guard_detects_identical_failure_doom_loop(tmp_path: Path):
    client = _ScriptedClient([
        [ToolCallComplete("c1", "AlwaysFail", {"x": 1}), StreamEnd("tool_use", 10, 5)],
        [ToolCallComplete("c2", "AlwaysFail", {"x": 1}), StreamEnd("tool_use", 10, 5)],
        [ToolCallComplete("c3", "AlwaysFail", {"x": 1}), StreamEnd("tool_use", 10, 5)],
        [TextDelta("pivoting strategy"), StreamEnd("end_turn", 10, 5)],
    ])
    reg = ToolRegistry()
    reg.register(_AlwaysFailTool())
    agent = Agent(
        client,
        reg,
        "anthropic",
        work_dir=str(tmp_path),
        trajectory_guard=TrajectoryGuard(max_identical_failures=3),
    )
    conv = ConversationManager()
    conv.add_user_message("try it")

    async for _ in agent.run(conv):
        pass

    # 第 4 轮 LLM 请求必须收到 Loop guard 打断提醒
    assert any("Loop guard triggered" in m.content for m in client.seen_messages[3])


@pytest.mark.asyncio
async def test_trajectory_guard_halts_when_token_budget_exceeded(tmp_path: Path):
    client = _ScriptedClient([
        [ToolCallComplete("c1", "AlwaysFail", {"x": 1}), StreamEnd("tool_use", 600, 500)],
        [TextDelta("never reached"), StreamEnd("end_turn", 10, 5)],
    ])
    reg = ToolRegistry()
    reg.register(_AlwaysFailTool())
    agent = Agent(
        client,
        reg,
        "anthropic",
        work_dir=str(tmp_path),
        trajectory_guard=TrajectoryGuard(max_total_tokens=1000),
    )
    conv = ConversationManager()
    conv.add_user_message("run")

    events = [ev async for ev in agent.run(conv)]
    assert any(isinstance(ev, ErrorEvent) and "budget exceeded" in ev.message.lower() for ev in events)

    # 非交互模式应抛出 AgentRunIncompleteError("budget_exceeded")
    client2 = _ScriptedClient([
        [ToolCallComplete("c1", "AlwaysFail", {"x": 1}), StreamEnd("tool_use", 600, 500)],
    ])
    agent2 = Agent(
        client2,
        reg,
        "anthropic",
        work_dir=str(tmp_path),
        trajectory_guard=TrajectoryGuard(max_total_tokens=1000),
    )
    with pytest.raises(AgentRunIncompleteError) as exc_info:
        await agent2.run_to_completion("run")
    assert exc_info.value.reason == "budget_exceeded"


# ---------------------------------------------------------------------------
# 4. WorktreeDiff / WorktreeIntegrate（无副作用冲突预检 + 安全合入）
# ---------------------------------------------------------------------------


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@mewcode.dev"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "MewCode Test"], cwd=repo, check=True, capture_output=True)
    (repo / "app.py").write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)


@pytest.mark.asyncio
async def test_worktree_diff_and_integrate_clean_and_conflict(tmp_path: Path):
    assert "WorktreeDiff" in COORDINATOR_MODE_ALLOWED_TOOLS
    assert "WorktreeIntegrate" in COORDINATOR_MODE_ALLOWED_TOOLS

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    wm = WorktreeManager(repo_root=str(repo))
    diff_tool = WorktreeDiffTool(wm)
    integrate_tool = WorktreeIntegrateTool(wm)

    # 1. 创建无冲突分支并合入
    wt_clean = await wm.create("team-a/worker1", "HEAD")
    (Path(wt_clean.path) / "feature.py").write_text("def feat():\n    return 42\n", encoding="utf-8")
    subprocess.run(["git", "add", "feature.py"], cwd=wt_clean.path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add feature"], cwd=wt_clean.path, check=True, capture_output=True)

    diff_res = await diff_tool.execute(WorktreeDiffParams(worktree="team-a/worker1"))
    assert not diff_res.is_error
    assert "feature.py" in diff_res.output

    merge_res = await integrate_tool.execute(
        WorktreeIntegrateParams(worktree="team-a/worker1", strategy="merge")
    )
    assert not merge_res.is_error
    assert (repo / "feature.py").exists()

    # 2. 构造冲突分支：主分支和 worktree 同时改 app.py 同一行
    wt_conflict = await wm.create("team-a/worker2", "HEAD")
    (Path(wt_conflict.path) / "app.py").write_text("value = 200\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=wt_conflict.path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "worker2 change"], cwd=wt_conflict.path, check=True, capture_output=True)

    (repo / "app.py").write_text("value = 100\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "main change"], cwd=repo, check=True, capture_output=True)

    conflict_res = await integrate_tool.execute(
        WorktreeIntegrateParams(worktree="team-a/worker2", strategy="merge")
    )
    assert conflict_res.is_error
    assert conflict_res.error_code is ToolErrorCode.PRECONDITION_FAILED
    assert "conflict" in conflict_res.output.lower()
    # 主工作区必须保持干净，没有被污染
    assert (repo / "app.py").read_text(encoding="utf-8") == "value = 100\n"


# ---------------------------------------------------------------------------
# 5. FileHistory 新建文件 /rewind Bug 修复
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_file_history_rewind_deletes_newly_created_file(tmp_path: Path):
    fh = FileHistory(str(tmp_path), "sess-1")
    write_tool = WriteFile(file_history=fh)
    new_file = tmp_path / "brand_new.py"
    assert not new_file.exists()

    res = await write_tool.execute(WriteParams(file_path=str(new_file), content="x = 1\n"))
    assert not res.is_error
    assert new_file.exists()

    fh.make_snapshot(1, "created brand_new.py")
    changed = fh.rewind(0)
    assert str(new_file.resolve()) in changed
    assert not new_file.exists()
