"""EvalRunner 调度与独立 Trace 采集的单元测试。

用 fake backend / fake agent 隔离真实 git 与 LLM，聚焦验证执行流程、
Trace 产出、清理与异常处理。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mewcode.agent import LLMRequestStart, UsageEvent
from mewcode.eval.isolation import IsolatedEnvironment
from mewcode.eval.judge import JudgeScore
from mewcode.eval.runner import EvalRunner, _dict_to_event
from mewcode.eval.schema import EvalTask


class _FakeBackend:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)
        self._counter = 0
        self.cleaned: list[str] = []

    async def create(self, task_id: str, base_commit: str) -> IsolatedEnvironment:
        self._counter += 1
        env_path = self._root / f"env-{self._counter}"
        env_path.mkdir()
        return IsolatedEnvironment(
            name=f"job-{task_id}", path=str(env_path)
        )

    async def cleanup(self, name: str) -> None:
        self.cleaned.append(name)


class _FakeAgent:
    def __init__(self) -> None:
        self.session_id = ""

    async def run_to_completion(self, task: str, event_callback=None) -> str:
        if event_callback:
            event_callback({"type": "stream_text", "text": "working"})
            event_callback(
                {
                    "type": "usage",
                    "usage": {
                        "inputTokens": 1000,
                        "outputTokens": 500,
                    },
                }
            )
            event_callback({"type": "turn_complete", "turn": 1})
            event_callback({"type": "loop_complete", "turns": 1})
        return "final answer"


class _FailingAgent:
    def __init__(self) -> None:
        self.session_id = ""

    async def run_to_completion(self, task: str, event_callback=None) -> str:
        raise RuntimeError("boom")


class _FakeJudgeScore:
    def to_dict(self) -> dict:
        return {
            "judge_model": "judge-x",
            "weighted_score": 4.0,
            "passed": True,
        }


class _FakeJudge:
    def __init__(self) -> None:
        self.calls = 0
        self.last_changed_files: list[str] | None = None

    async def score(
        self,
        task_prompt,
        agent_output,
        diff="",
        changed_files=None,
    ) -> _FakeJudgeScore:
        self.calls += 1
        self.last_changed_files = changed_files
        return _FakeJudgeScore()


def _task(task_id: str) -> EvalTask:
    return EvalTask(id=task_id, category="bugfix", prompt="fix it")


def _runner(tmp_path: Path, agent_cls: type) -> tuple[EvalRunner, _FakeBackend]:
    backend = _FakeBackend(tmp_path / "envs")
    runner = EvalRunner(
        repo_root=str(tmp_path),
        client=object(),
        protocol="anthropic",
        model="claude-test",
        backend=backend,
        agent_factory=lambda work_dir: agent_cls(),
    )
    return runner, backend


@pytest.mark.asyncio
async def test_run_single_produces_independent_trace(tmp_path: Path):
    runner, backend = _runner(tmp_path, _FakeAgent)

    result = await runner.run_single(_task("task1"))

    assert result.success is True
    assert result.output_text == "final answer"
    assert result.check_report is not None
    assert result.check_report["end_status"] == "completed"
    assert result.judge_report is None

    trace_file = Path(result.trace_dir) / "trace.jsonl"
    assert trace_file.exists()
    lines = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").strip().split("\n")
    ]
    kinds = {line["kind"] for line in lines}
    assert {"session", "llm"}.issubset(kinds)
    # 资源文件同步产出
    assert (Path(result.trace_dir) / "resource.json").exists()
    # 隔离环境在结束后被清理
    assert backend.cleaned == ["job-task1"]


@pytest.mark.asyncio
async def test_run_batch(tmp_path: Path):
    runner, _ = _runner(tmp_path, _FakeAgent)

    results = await runner.run([_task("a"), _task("b")])

    assert len(results) == 2
    assert all(r.success for r in results)
    # 每个任务的 trace 独立
    trace_dirs = {r.trace_dir for r in results}
    assert len(trace_dirs) == 2


@pytest.mark.asyncio
async def test_run_single_handles_failure(tmp_path: Path):
    runner, backend = _runner(tmp_path, _FailingAgent)

    result = await runner.run_single(_task("taskx"))

    assert result.success is False
    assert "boom" in result.error
    assert result.check_report["end_status"] == "error"
    # 即使失败也执行了清理
    assert backend.cleaned == ["job-taskx"]


@pytest.mark.asyncio
async def test_run_single_invokes_judge(tmp_path: Path):
    backend = _FakeBackend(tmp_path / "envs")
    judge = _FakeJudge()
    runner = EvalRunner(
        repo_root=str(tmp_path),
        client=object(),
        protocol="anthropic",
        model="claude-test",
        backend=backend,
        agent_factory=lambda work_dir: _FakeAgent(),
        judge=judge,
    )

    result = await runner.run_single(_task("taskj"))

    assert judge.calls == 1
    assert result.judge_report is not None
    assert result.judge_report["passed"] is True
    assert result.judge_report["judge_model"] == "judge-x"


def _real_judge_score(model: str) -> JudgeScore:
    dims = {
        "correctness": 5,
        "adherence": 4,
        "code_quality": 4,
        "minimalism": 4,
        "testing": 4,
    }
    weighted = sum(dims.values()) / len(dims)
    return JudgeScore(
        rubric_version=1,
        judge_model=model,
        dimension_scores=dims,
        weighted_score=weighted,
        pass_threshold=4,
        passed=True,
        rationale={key: "fine" for key in dims},
        raw_response="{}",
    )


class _FakePanelJudge:
    def __init__(self, model: str) -> None:
        self._model = model

    async def score(
        self, task_prompt, agent_output, diff="", changed_files=None
    ) -> JudgeScore:
        return _real_judge_score(self._model)


@pytest.mark.asyncio
async def test_run_single_panel_judges(tmp_path: Path):
    backend = _FakeBackend(tmp_path / "envs")
    runner = EvalRunner(
        repo_root=str(tmp_path),
        client=object(),
        protocol="anthropic",
        model="claude-test",
        backend=backend,
        agent_factory=lambda work_dir: _FakeAgent(),
        judges=[_FakePanelJudge("judge-a"), _FakePanelJudge("judge-b")],
    )

    result = await runner.run_single(_task("taskp"))

    report = result.judge_report
    assert report["judge_model"] == "panel(2)"
    assert len(report["judges"]) == 2
    assert report["panel_agreement"]["panel_size"] == 2
    assert "cohen_kappa" in report["panel_agreement"]
    assert isinstance(report["weighted_score"], float)


def test_dict_to_event_handles_request_start_and_cache():
    start = _dict_to_event({"type": "llm_request_start"})
    assert isinstance(start, LLMRequestStart)

    usage = _dict_to_event(
        {
            "type": "usage",
            "usage": {
                "inputTokens": 411,
                "outputTokens": 30,
                "cacheRead": 2048,
                "cacheCreation": 0,
            },
        }
    )
    assert isinstance(usage, UsageEvent)
    assert usage.cache_read == 2048
    assert usage.cache_creation == 0


def test_dict_to_event_preserves_compact_boundary():
    from mewcode.agent import CompactNotification

    sentinel = object()
    ev = _dict_to_event(
        {
            "type": "compact",
            "beforeTokens": 50000,
            "hasBoundary": True,
            "boundary": sentinel,
        }
    )
    assert isinstance(ev, CompactNotification)
    assert ev.before_tokens == 50000
    assert ev.boundary is sentinel


@pytest.mark.asyncio
async def test_run_single_setup_timeout_fails_and_cleans_up(tmp_path: Path):
    import sys

    backend = _FakeBackend(tmp_path / "envs")
    runner = EvalRunner(
        repo_root=str(tmp_path),
        client=object(),
        protocol="anthropic",
        model="claude-test",
        backend=backend,
        agent_factory=lambda work_dir: _FakeAgent(),
        setup_timeout_seconds=1,
    )
    task = EvalTask(
        id="setup-timeout",
        category="bugfix",
        prompt="fix it",
        setup=[f'"{sys.executable}" -c "import time; time.sleep(5)"'],
    )

    result = await runner.run_single(task)

    assert result.success is False
    assert "TimeoutError" in result.error
    assert backend.cleaned == ["job-setup-timeout"]


@pytest.mark.asyncio
async def test_run_single_setup_nonzero_exit_fails_fast(tmp_path: Path):
    import sys

    backend = _FakeBackend(tmp_path / "envs")
    runner = EvalRunner(
        repo_root=str(tmp_path),
        client=object(),
        protocol="anthropic",
        model="claude-test",
        backend=backend,
        agent_factory=lambda work_dir: _FakeAgent(),
    )
    task = EvalTask(
        id="setup-fail",
        category="bugfix",
        prompt="fix it",
        setup=[f'"{sys.executable}" -c "import sys; sys.exit(2)"'],
    )

    result = await runner.run_single(task)

    assert result.success is False
    assert "exit 2" in result.error
    assert backend.cleaned == ["job-setup-fail"]


def test_make_default_agent_fails_closed_when_sandbox_unavailable(
    tmp_path: Path, monkeypatch
):
    import mewcode.jobs.runtime as runtime_mod

    monkeypatch.setattr(
        runtime_mod,
        "configure_os_sandbox",
        lambda agent, cfg: "sandbox binary missing",
    )
    runner = EvalRunner(
        repo_root=str(tmp_path),
        client=object(),
        protocol="anthropic",
        model="claude-test",
        enable_sandbox=True,
    )

    with pytest.raises(RuntimeError, match="sandbox binary missing"):
        runner._make_default_agent(str(tmp_path))
