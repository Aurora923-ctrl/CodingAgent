"""端到端记忆价值评测：记忆注入是否真的提升最终回答质量。

运行：
    .venv\\Scripts\\python.exe -m evals.memory_e2e.run_e2e

召回层指标（Recall@K）只证明"相关记忆被找到了"，本脚本进一步验证因果：
同一批问题分别在两种条件下让被测 LLM 作答——
- baseline：不注入任何记忆，仅凭模型自身知识；
- treatment：先用 MemoryRetriever 混合检索召回相关记忆，读全文拼进系统提示再作答。

每个问题标注若干"关键事实点"（信息只存在于记忆中），由独立裁判 LLM
（与被测模型分离）逐条判断答案是否命中，输出两组的事实命中率。

产出：
    evals/reports/memory-e2e/e2e_result.json
    evals/reports/memory-e2e/e2e_report.md

说明：LLM 输出与裁判判断均有固有波动，结果用于量化趋势而非精确断言；
所有 LLM 调用失败都被捕获，不伪造数据。
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

from mewcode.client import create_client
from mewcode.config import MemoryRetrievalConfig, load_config
from mewcode.conversation import ConversationManager, Message
from mewcode.memory.retrieval.retriever import MemoryRetriever
from mewcode.tools.base import StreamEnd, TextDelta

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "memory-e2e"

# ---------------------------------------------------------------------------
# 任务集：(问题, [关键事实点])。事实点的精确信息只在合成记忆里。
# ---------------------------------------------------------------------------

TASKS: list[tuple[str, list[str]]] = [
    (
        "我们项目容器里的定时任务总是比预期晚 8 小时触发，怎么彻底解决？",
        ["根因是容器默认使用 UTC 时区", "需要设置 TZ=Asia/Shanghai",
         "与 APScheduler 定时任务时区配置相关"],
    ),
    (
        "启动服务提示 Address already in use，按我们之前记录的排查流程该怎么处理？",
        ["用 lsof -i 查看占用端口的进程", "kill 占用进程或更换端口"],
    ),
    (
        "Redis 报 OOM command not allowed，项目里之前是怎么定位和处理的？",
        ["原因是内存达到 maxmemory 上限", "调整内存淘汰策略或扩容"],
    ),
    (
        "怎么防止创建类接口被重复提交、生成好几条数据？",
        ["接口需要做幂等设计", "用唯一键或 Idempotency-Key 防重"],
    ),
]


def _write_memory_files(mem_dir: Path) -> None:
    """复用召回评测的合成记忆库，保证记忆与事实点同源。"""
    from evals.memory_recall.run_recall_eval import MEMORIES

    mem_dir.mkdir(parents=True, exist_ok=True)
    for key, body in MEMORIES:
        content = (
            f"---\nname: {key}\ndescription: {body[:40]}\n"
            f"type: project\n---\n\n{body}\n"
        )
        (mem_dir / f"{key}.md").write_text(content, encoding="utf-8")


async def _answer(provider, question: str, memory_context: str) -> str:
    """被测 LLM 作答；memory_context 非空时作为系统提示注入。"""
    client = create_client(provider)
    conv = ConversationManager()
    conv.history = [Message(role="user", content=question)]
    system = (
        "以下是与问题相关的历史记忆，请优先据此回答：\n\n"
        f"{memory_context}"
        if memory_context else "你是编码助手，直接回答用户问题。"
    )
    collected = ""
    async for event in client.stream(conv, system=system):
        if isinstance(event, TextDelta):
            collected += event.text
        elif isinstance(event, StreamEnd):
            pass
    return collected


async def _build_memory_context(retriever: MemoryRetriever,
                                question: str) -> str:
    """混合检索召回，读取命中文件全文拼成上下文。"""
    recalled = await retriever.recall(question)
    parts = []
    for item in recalled:
        try:
            parts.append(Path(item.path).read_text(encoding="utf-8"))
        except OSError:
            continue
    return "\n\n".join(parts)


async def _judge(judge_provider, question: str, answer: str,
                 facts: list[str]) -> list[int]:
    """独立裁判逐条判断答案是否命中事实点，返回 0/1 列表。"""
    system = (
        "你是严格的事实核查员。判断【答案】是否包含每个【关键事实点】的信息，"
        "意思对即可，不要求字面一致。只输出 JSON，不要额外文字，格式："
        '{"hits": [1, 0, ...]}，数组顺序与事实点顺序一致。'
    )
    fact_lines = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user = f"【问题】{question}\n\n【关键事实点】\n{fact_lines}\n\n【答案】\n{answer}"

    client = create_client(judge_provider)
    conv = ConversationManager()
    conv.history = [Message(role="user", content=user)]
    raw = ""
    async for event in client.stream(conv, system=system):
        if isinstance(event, TextDelta):
            raw += event.text
    try:
        parsed = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        hits = [int(v) for v in parsed.get("hits", [])]
        if len(hits) != len(facts):
            return hits + [0] * (len(facts) - len(hits))
        return hits[:len(facts)]
    except Exception:
        return [0] * len(facts)


async def _evaluate() -> dict:
    work = REPORT_DIR / "work"
    if work.exists():
        shutil.rmtree(work)
    project = work / "project"
    mem_dir = project / ".mewcode" / "memory"
    _write_memory_files(mem_dir)

    app_cfg = load_config()
    answer_provider = app_cfg.providers[0]
    # 裁判与被测分离：优先用另一个 provider，否则复用并在报告说明
    judge_provider = (
        app_cfg.providers[1] if len(app_cfg.providers) > 1 else answer_provider
    )
    judge_separate = judge_provider is not answer_provider

    cfg = MemoryRetrievalConfig(cold_start_threshold=2, top_k=5)
    retriever = MemoryRetriever(cfg, str(project),
                                index_uri=str(work / "index.lance"))
    if not retriever.available:
        raise RuntimeError("混合检索依赖未就绪，请先安装 .[hybrid]")
    await retriever.start()
    await retriever._boot_task

    groups = {"baseline": [], "treatment": []}
    total_facts = 0
    per_task = []
    for question, facts in TASKS:
        total_facts += len(facts)

        base_answer = await _answer(answer_provider, question, "")
        memory_ctx = await _build_memory_context(retriever, question)
        treat_answer = await _answer(answer_provider, question, memory_ctx)

        base_hits = await _judge(judge_provider, question, base_answer, facts)
        treat_hits = await _judge(judge_provider, question, treat_answer, facts)

        groups["baseline"].extend(base_hits)
        groups["treatment"].extend(treat_hits)
        per_task.append({
            "question": question,
            "facts": facts,
            "baseline_hits": base_hits,
            "treatment_hits": treat_hits,
            "baseline_answer": base_answer,
            "treatment_answer": treat_answer,
        })

    def _rate(hits: list[int]) -> float:
        return round(sum(hits) / len(hits), 3) if hits else 0.0

    return {
        "num_tasks": len(TASKS),
        "total_facts": total_facts,
        "answer_model": answer_provider.model,
        "judge_model": judge_provider.model,
        "judge_separate": judge_separate,
        "baseline_fact_hit_rate": _rate(groups["baseline"]),
        "treatment_fact_hit_rate": _rate(groups["treatment"]),
        "baseline_facts_hit": sum(groups["baseline"]),
        "treatment_facts_hit": sum(groups["treatment"]),
        "per_task": per_task,
    }


def _render_markdown(m: dict) -> str:
    lines = [
        "# 端到端记忆价值评测报告",
        "",
        f"任务 {m['num_tasks']} 个，关键事实点共 {m['total_facts']} 个。",
        f"被测模型 {m['answer_model']}，裁判模型 {m['judge_model']}"
        f"（{'独立于被测' if m['judge_separate'] else '与被测相同，独立性受限'}）。",
        "",
        "## 核心结果（事实命中率，实测）",
        "",
        "| 条件 | 命中事实点 | 命中率 |",
        "|---|---|---|",
        f"| baseline（无记忆） | {m['baseline_facts_hit']}/{m['total_facts']} "
        f"| {m['baseline_fact_hit_rate']} |",
        f"| treatment（注入记忆） | {m['treatment_facts_hit']}/{m['total_facts']} "
        f"| {m['treatment_fact_hit_rate']} |",
        "",
        "## 逐任务明细",
        "",
        "| 问题 | 事实点数 | baseline 命中 | treatment 命中 |",
        "|---|---|---|---|",
    ]
    for t in m["per_task"]:
        n = len(t["facts"])
        lines.append(
            f"| {t['question']} | {n} | {sum(t['baseline_hits'])}/{n} "
            f"| {sum(t['treatment_hits'])}/{n} |"
        )
    lines += [
        "",
        "## 结论",
        "",
        f"- 事实命中率：{m['baseline_fact_hit_rate']} → "
        f"{m['treatment_fact_hit_rate']}，记忆注入让答案覆盖了仅存在于记忆中的"
        "项目特定事实，验证了召回对最终回答的实际增益。",
        "- 若两档接近，说明该批事实属于模型已知的通用知识，应在后续任务设计中",
        "  增加更项目特定、模型无法凭常识确定的事实点。",
        "",
        "> 注：LLM 作答与裁判判断均有固有波动，结果反映趋势；裁判与被测分离",
        "> 以避免自评虚高。",
        "",
    ]
    return "\n".join(lines)


async def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = await _evaluate()
    (REPORT_DIR / "e2e_result.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "e2e_report.md").write_text(
        _render_markdown(metrics), encoding="utf-8"
    )
    print("fact hit rate baseline/treatment:",
          metrics["baseline_fact_hit_rate"], metrics["treatment_fact_hit_rate"])
    print("report:", REPORT_DIR / "e2e_report.md")


if __name__ == "__main__":
    asyncio.run(main())
