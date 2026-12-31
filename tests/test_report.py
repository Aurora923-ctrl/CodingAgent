"""静态 HTML 报告的单元测试。"""

from __future__ import annotations

from pathlib import Path

from mewcode.eval.report import render_html


def _metrics(task_id: str = "task1", judge_weighted=4.2) -> dict:
    return {
        "task_count": 1,
        "success_count": 1,
        "success_rate": 1.0,
        "avg_turns": 3.0,
        "median_turns": 3.0,
        "avg_tokens": 1500.0,
        "median_tokens": 1500.0,
        "avg_cost_usd": 0.01,
        "total_cost_usd": 0.01,
        "tool_calls": 1,
        "tool_failures": 0,
        "tool_failure_rate": 0.0,
        "tool_breakdown": [
            {
                "tool": "bash",
                "calls": 1,
                "failures": 0,
                "failure_rate_pct": 0.0,
            }
        ],
        "compacted_count": 0,
        "compact_quality_loss": None,
        "cache_hit_rate": None,
        "ttft_p50": 120.0,
        "ttft_p95": 120.0,
        "wall_time_p50": 1500.0,
        "wall_time_p95": 1500.0,
        "error_rate": 0.0,
        "retry_rate": 0.0,
        "per_task": [
            {
                "task_id": task_id,
                "success": True,
                "end_status": "completed",
                "turns": 3,
                "tokens": 1500,
                "cost_usd": 0.01,
                "wall_time_ms": 1500.0,
                "compacted": False,
                "tool_calls": 1,
                "tool_failures": 0,
                "judge_weighted": judge_weighted,
            }
        ],
    }


def test_render_html_creates_file(tmp_path: Path):
    output = tmp_path / "report.html"
    returned = render_html(_metrics(), output)

    assert returned == output
    assert output.exists()
    document = output.read_text(encoding="utf-8")
    assert "MewCode 离线评测报告" in document
    assert "task1" in document
    assert "北极星指标" in document


def test_tool_breakdown_rendered(tmp_path: Path):
    output = tmp_path / "report.html"
    render_html(_metrics(), output)

    document = output.read_text(encoding="utf-8")
    assert "bash" in document
    assert "工具失败下钻" in document


def test_html_escapes_dynamic_text(tmp_path: Path):
    malicious = "<script>alert(1)</script>"
    output = tmp_path / "report.html"
    render_html(_metrics(task_id=malicious), output)

    document = output.read_text(encoding="utf-8")
    assert malicious not in document
    assert "&lt;script&gt;" in document


def test_none_judge_shows_na(tmp_path: Path):
    output = tmp_path / "report.html"
    render_html(_metrics(judge_weighted=None), output)

    document = output.read_text(encoding="utf-8")
    assert "N/A" in document
