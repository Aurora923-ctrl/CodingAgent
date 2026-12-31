"""静态 HTML 评测报告：无外部依赖，浏览器直接打开即可。

渲染内容：KPI 摘要卡片、北极星指标表、工具失败下钻表、每任务明细表。
所有动态文本经 ``html.escape`` 转义，避免注入；折叠使用原生 ``<details>``，
不依赖任何 CDN 或脚本框架，保证离线可打开。
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

_STYLES = """
:root {
  --accent: #0f766e;
  --border: #e2e8f0;
  --muted: #64748b;
  --bg: #f8fafc;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 32px; background: var(--bg);
  color: #0f172a;
  font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue",
    "PingFang SC", "Microsoft YaHei", sans-serif;
  line-height: 1.5;
}
h1 { font-size: 24px; margin: 0 0 4px; }
.subtitle { color: var(--muted); margin: 0 0 24px; font-size: 14px; }
.cards {
  display: grid; gap: 16px;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  margin-bottom: 28px;
}
.card {
  background: #fff; border: 1px solid var(--border);
  border-radius: 10px; padding: 16px;
}
.card .label { color: var(--muted); font-size: 13px; }
.card .value { font-size: 26px; font-weight: 650; margin-top: 6px; }
.card .value.accent { color: var(--accent); }
section { margin-bottom: 28px; }
h2 { font-size: 17px; margin: 0 0 12px; }
table { width: 100%; border-collapse: collapse; background: #fff;
  border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
th, td { text-align: left; padding: 10px 12px; font-size: 14px;
  border-bottom: 1px solid var(--border); }
th { background: #f1f5f9; font-weight: 600; }
tr:last-child td { border-bottom: none; }
td.na { color: var(--muted); }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px;
  font-size: 12px; font-weight: 600; }
.badge.ok { background: #dcfce7; color: #166534; }
.badge.fail { background: #fee2e2; color: #991b1b; }
details { background: #fff; border: 1px solid var(--border);
  border-radius: 10px; padding: 12px 16px; }
summary { cursor: pointer; font-weight: 600; }
pre { white-space: pre-wrap; word-break: break-word; font-size: 13px;
  color: #334155; margin: 12px 0 0; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _na(value: Any) -> str:
    if value is None:
        return '<td class="na">N/A</td>'
    return f"<td>{_esc(value)}</td>"


def _pct(ratio: float | None) -> str:
    if ratio is None:
        return "N/A"
    return f"{ratio * 100:.2f}%"


def _badge(ok: bool) -> str:
    if ok:
        return '<span class="badge ok">通过</span>'
    return '<span class="badge fail">未通过</span>'


def _kpi_cards(metrics: dict) -> str:
    cards = [
        ("评测任务数", metrics["task_count"], False),
        ("任务成功率", _pct(metrics["success_rate"]), True),
        ("缓存命中率", _pct(metrics["cache_hit_rate"]), True),
        ("平均轮次", metrics["avg_turns"], False),
        ("平均成本 (USD)", metrics["avg_cost_usd"], False),
        ("工具失败率", _pct(metrics["tool_failure_rate"]), False),
    ]
    html_cards = []
    for label, value, accent in cards:
        cls = "value accent" if accent else "value"
        html_cards.append(
            '<div class="card">'
            f'<div class="label">{_esc(label)}</div>'
            f'<div class="{cls}">{_esc(value)}</div>'
            "</div>"
        )
    return '<div class="cards">' + "".join(html_cards) + "</div>"


def _north_star_table(metrics: dict) -> str:
    rows = [
        ("任务成功率", _pct(metrics["success_rate"])),
        ("成功 / 总数", f"{metrics['success_count']} / {metrics['task_count']}"),
        ("平均轮次（中位数）",
         f"{metrics['avg_turns']}（{metrics['median_turns']}）"),
        ("平均 Token（中位数）",
         f"{metrics['avg_tokens']}（{metrics['median_tokens']}）"),
        ("平均 / 总美元成本",
         f"{metrics['avg_cost_usd']} / {metrics['total_cost_usd']}"),
        ("工具失败率", _pct(metrics["tool_failure_rate"])),
        ("触发压缩任务数", metrics["compacted_count"]),
        ("压缩质量损失",
         "N/A" if metrics["compact_quality_loss"] is None
         else metrics["compact_quality_loss"]),
        ("缓存命中率", _pct(metrics["cache_hit_rate"])),
        ("TTFT P50 / P95 (ms)",
         f"{metrics['ttft_p50']} / {metrics['ttft_p95']}"),
        ("任务时长 P50 / P95 (ms)",
         f"{metrics['wall_time_p50']} / {metrics['wall_time_p95']}"),
        ("错误率", _pct(metrics["error_rate"])),
        ("平均每任务重试次数", metrics["retry_rate"]),
    ]
    body = "".join(
        f"<tr><td>{_esc(name)}</td><td>{_esc(value)}</td></tr>"
        for name, value in rows
    )
    return (
        "<section><h2>北极星指标</h2><table>"
        "<tr><th>指标</th><th>值</th></tr>"
        f"{body}</table></section>"
    )


def _tool_table(metrics: dict) -> str:
    if not metrics["tool_breakdown"]:
        return (
            "<section><h2>工具失败下钻</h2>"
            '<p class="subtitle">本次评测没有工具调用。</p></section>'
        )
    body = "".join(
        "<tr>"
        f"<td>{_esc(row['tool'])}</td>"
        f"<td>{_esc(row['calls'])}</td>"
        f"<td>{_esc(row['failures'])}</td>"
        f"<td>{_esc(row['failure_rate_pct'])}%</td>"
        "</tr>"
        for row in metrics["tool_breakdown"]
    )
    return (
        "<section><h2>工具失败下钻</h2><table>"
        "<tr><th>工具</th><th>调用数</th><th>失败数</th>"
        "<th>失败率</th></tr>"
        f"{body}</table></section>"
    )


def _per_task_table(metrics: dict) -> str:
    body = "".join(
        "<tr>"
        f"<td>{_esc(row['task_id'])}</td>"
        f"<td>{_badge(row['success'])}</td>"
        f"<td>{_esc(row['end_status'])}</td>"
        f"<td>{_esc(row['turns'])}</td>"
        f"<td>{_esc(row['tokens'])}</td>"
        f"<td>{_esc(row['cost_usd'])}</td>"
        f"<td>{_esc(row['wall_time_ms'])}</td>"
        f"<td>{_esc('是' if row['compacted'] else '否')}</td>"
        f"<td>{_esc(_pct(row.get('cache_hit_rate')))}</td>"
        f"<td>{_esc(row['tool_calls'])}/{_esc(row['tool_failures'])}</td>"
        f"{_na(row['judge_weighted'])}"
        "</tr>"
        for row in metrics["per_task"]
    )
    return (
        "<section><h2>每任务明细（下钻）</h2><table>"
        "<tr><th>任务</th><th>结果</th><th>结束状态</th><th>轮次</th>"
        "<th>Token</th><th>成本</th><th>时长(ms)</th><th>压缩</th>"
        "<th>缓存命中率</th>"
        "<th>工具调用/失败</th><th>Judge 加权分</th></tr>"
        f"{body}</table></section>"
    )


def _judge_panel_section(metrics: dict) -> str:
    panels = metrics.get("judge_panels")
    if not panels:
        return ""

    blocks = []
    for panel in panels:
        agreement = panel["panel_agreement"]

        pair_rows = "".join(
            "<tr>"
            f"<td>{_esc(pair['judge_a'])} ↔ {_esc(pair['judge_b'])}</td>"
            f"<td>{_esc(pair['n'])}</td>"
            f"<td>{_esc(pair['agreement_rate'])}</td>"
            f"<td>{_esc(pair['cohen_kappa'])}</td>"
            f"<td>{_esc(pair['spearman_rho'])}</td>"
            "</tr>"
            for pair in agreement["pairwise"]
        )
        agreement_table = (
            "<table><tr><th>裁判组合</th><th>样本数</th>"
            "<th>原始一致率</th><th>Cohen's Kappa</th>"
            "<th>Spearman</th></tr>"
            f"{pair_rows}</table>"
        )

        dim_keys = list(panel["judges"][0]["dimension_scores"].keys())
        header = (
            "<tr><th>裁判模型</th><th>加权分</th>"
            + "".join(f"<th>{_esc(key)}</th>" for key in dim_keys)
            + "<th>结论</th></tr>"
        )
        judge_rows = "".join(
            "<tr>"
            f"<td>{_esc(judge['judge_model'])}</td>"
            f"<td>{_esc(judge['weighted_score'])}</td>"
            + "".join(
                f"<td>{_esc(judge['dimension_scores'][key])}</td>"
                for key in dim_keys
            )
            + f"<td>{_badge(judge['passed'])}</td>"
            "</tr>"
            for judge in panel["judges"]
        )
        judges_table = (
            f"<table>{header}{judge_rows}</table>"
        )

        blocks.append(
            f'<p class="subtitle">任务 {_esc(panel["task_id"])} · '
            f"裁判团平均加权分 {_esc(panel['mean_weighted_score'])} · "
            f"标签单位：{_esc(agreement.get('label_unit', ''))}</p>"
            f"{agreement_table}"
            '<p class="subtitle">各裁判独立打分（维度分）</p>'
            f"{judges_table}"
        )

    return (
        "<section><h2>裁判团评审与一致性校准</h2>"
        + "".join(blocks)
        + "</section>"
    )


def render_html(metrics: dict, output_path: str | Path) -> Path:
    """渲染静态 HTML 报告并返回输出路径。"""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    document = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN"><head><meta charset="utf-8">'
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>MewCode 评测报告</title>"
        f"<style>{_STYLES}</style></head><body>"
        "<h1>MewCode 离线评测报告</h1>"
        f'<p class="subtitle">任务数：{_esc(metrics["task_count"])}'
        " · 客观判据 + LLM-as-Judge</p>"
        f"{_kpi_cards(metrics)}"
        f"{_north_star_table(metrics)}"
        f"{_tool_table(metrics)}"
        f"{_per_task_table(metrics)}"
        f"{_judge_panel_section(metrics)}"
        "<details><summary>查看原始指标 JSON</summary>"
        f"<pre>{_esc(metrics)}</pre></details>"
        "</body></html>"
    )
    output.write_text(document, encoding="utf-8")
    return output
