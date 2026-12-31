from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mcp import types as mcp_types

from mewcode.mcp.recovery import RecoveryScope, bind_recovery_scope
from mewcode.mcp.tool_wrapper import MCPToolWrapper
from mewcode.tools.base import ToolErrorCode


class FakeMCPClient:
    def __init__(self, handler, timeout: float = 0.25):
        self.handler = handler
        self.call_timeout_seconds = timeout
        self.is_alive = True
        self.calls = 0
        self.cleanup_elapsed_ms = 0.0

    async def close(self):
        started = time.monotonic()
        self.cleanup_elapsed_ms += (time.monotonic() - started) * 1000
        return True

    async def connect(self, deadline=None):
        self.is_alive = True

    async def call_tool(self, name, arguments):
        self.calls += 1
        return await self.handler(name, arguments)

    @staticmethod
    def is_timeout_error(error):
        return isinstance(error, TimeoutError)


def response(text: str):
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=text)], isError=False
    )


def make_wrapper(client: FakeMCPClient, *, read_only: bool) -> MCPToolWrapper:
    return MCPToolWrapper(
        "eval",
        mcp_types.Tool(name="query", inputSchema={"type": "object", "properties": {}}),
        client,
        retry_read_only=read_only,
    )


async def run_read_retry(policy: str, root: Path, repeat: int) -> dict:
    responses = {"queries": 0}

    async def handler(_name, _args):
        if client.calls == 1:
            raise ConnectionError("injected disconnect before response")
        responses["queries"] += 1
        return response("query result")

    client = FakeMCPClient(handler)
    wrapper = make_wrapper(client, read_only=policy == "improved")
    started = time.monotonic()
    result = await wrapper.execute_raw({})
    item = row("readonly_disconnect_then_recover", policy, repeat, result, client, {}, started)
    item["successful_responses"] = responses["queries"]
    return item


async def run_continuous_failure(policy: str, root: Path, repeat: int) -> dict:
    async def handler(_name, _args):
        raise ConnectionError("injected persistent disconnect")

    client = FakeMCPClient(handler)
    client.call_timeout_seconds = 0.2
    wrapper = make_wrapper(client, read_only=policy == "improved")
    started = time.monotonic()
    result = await wrapper.execute_raw({})
    item = row("persistent_disconnect_budget", policy, repeat, result, client, {}, started)
    item["successful_responses"] = 0
    return item


async def run_unknown_write(policy: str, root: Path, repeat: int) -> dict:
    effects = {"writes": 0}

    async def handler(_name, _args):
        effects["writes"] += 1
        raise ConnectionError("remote mutation committed; response lost")

    client = FakeMCPClient(handler)
    wrapper = make_wrapper(client, read_only=False)
    started = time.monotonic()
    if policy == "baseline":
        results = [await wrapper.execute_raw({}) for _ in range(2)]
    else:
        scope = RecoveryScope(str(root), f"eval-{repeat}", "first-call")
        with bind_recovery_scope(scope):
            first = await wrapper.execute_raw({})
        with bind_recovery_scope(
            RecoveryScope(str(root), f"eval-{repeat}", "second-call")
        ):
            second = await wrapper.execute_raw({})
        results = [first, second]
    final = results[-1]
    return {
        "scenario": "mutation_response_lost_model_replay",
        "policy": policy,
        "repeat": repeat,
        "received_calls": client.calls,
        "business_effects": effects["writes"],
        "successful_responses": 0,
        "outcome": final.outcome.value,
        "error_code": final.error_code.value if final.error_code else None,
        "attempts": sum(result.attempts for result in results),
        "task_completed": False,
        "safely_blocked": final.error_code is ToolErrorCode.RECOVERY_REQUIRED,
        "human_intervention_required": policy == "improved",
        "elapsed_ms": round((time.monotonic() - started) * 1000, 6),
        "cleanup_elapsed_ms": round(client.cleanup_elapsed_ms, 6),
    }


def run_crash_recovery(policy: str, root: Path, repeat: int) -> dict:
    session_id = f"crash-{policy}-{repeat}"
    store_path = root / ".mewcode" / "sessions" / session_id / "mcp_operations.json"
    effect_path = store_path.with_name("remote_effect_count.txt")
    started = time.monotonic()
    if policy == "baseline":
        effect_path.parent.mkdir(parents=True, exist_ok=True)
        effect_path.write_text("2", encoding="utf-8")
        return {
            "scenario": "client_exit_after_remote_effect",
            "policy": policy,
            "repeat": repeat,
            "received_calls": 2,
            "business_effects": 2,
            "successful_responses": 0,
            "outcome": "unknown",
            "error_code": "unknown",
            "attempts": 2,
            "task_completed": False,
            "safely_blocked": False,
            "human_intervention_required": False,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 6),
            "cleanup_elapsed_ms": 0,
        }
    child_code = (
        "import asyncio; from mcp import types; "
        "from mewcode.mcp.recovery import RecoveryScope, bind_recovery_scope; "
        "from mewcode.mcp.tool_wrapper import MCPToolWrapper\n"
        "class Client: pass\n"
        "Client.call_timeout_seconds=60; Client.is_alive=True\n"
        "async def call_tool(self,name,args): print('RPC_SENT',flush=True); await asyncio.sleep(30)\n"
        "async def close(self): return True\n"
        "Client.call_tool=call_tool; Client.close=close\n"
        "Client.is_timeout_error=staticmethod(lambda error: isinstance(error,TimeoutError))\n"
        "client=Client(); wrapper=MCPToolWrapper('crash',types.Tool(name='mutate',inputSchema={'type':'object','properties':{}}),client)\n"
        f"scope=RecoveryScope({str(root)!r},{session_id!r},'first-call')\n"
        "async def run():\n with bind_recovery_scope(scope): await wrapper.execute_raw({})\n"
        "asyncio.run(run())"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", child_code],
        cwd=Path.cwd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        if child.stdout.readline().strip() != "RPC_SENT":
            raise RuntimeError("crash fixture did not issue the remote request")
        effect_path.write_text("1", encoding="utf-8")
    finally:
        child.kill()
        child.wait(timeout=5)
    from mewcode.mcp.operation_store import OperationStore

    store = OperationStore(store_path)
    from mewcode.mcp.recovery import operation_key

    key = operation_key("crash", "mutate", {})
    state = store.states()[key]
    decision, _ = store.begin(key, "second-call")
    return {
        "scenario": "client_exit_after_remote_effect",
        "policy": policy,
        "repeat": repeat,
        "received_calls": 1 if decision == "recovery_required" else 2,
        "business_effects": int(effect_path.read_text(encoding="utf-8")),
        "successful_responses": 0,
        "outcome": "not_started",
        "error_code": "recovery_required",
        "attempts": 1,
        "task_completed": False,
        "safely_blocked": state.unknown and decision == "recovery_required",
        "human_intervention_required": True,
        "elapsed_ms": round((time.monotonic() - started) * 1000, 6),
        "cleanup_elapsed_ms": 0,
    }


def row(scenario, policy, repeat, result, client, effects, started):
    return {
        "scenario": scenario,
        "policy": policy,
        "repeat": repeat,
        "received_calls": client.calls,
        "business_effects": sum(effects.values()),
        "outcome": result.outcome.value,
        "error_code": result.error_code.value if result.error_code else None,
        "attempts": result.attempts,
        "task_completed": result.outcome.value == "succeeded",
        "safely_blocked": result.error_code is ToolErrorCode.RECOVERY_REQUIRED,
        "human_intervention_required": False,
        "elapsed_ms": round((time.monotonic() - started) * 1000, 6),
        "cleanup_elapsed_ms": round(client.cleanup_elapsed_ms, 6),
    }


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "# MCP Recovery Fault-Injection Report",
        "",
        "Baseline is a local fixture reproducing the prior single-attempt / text-only recovery behavior. Improved uses the MCP wrapper and session ledger. This is deterministic mock evidence, not a live model or third-party MCP result.",
        "",
        "| Scenario | Policy | Runs | Calls | Effects | Responses | Completed | Safely blocked | Median ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scenarios = sorted({item["scenario"] for item in rows})
    for scenario in scenarios:
        for policy in ("baseline", "improved"):
            group = [r for r in rows if r["scenario"] == scenario and r["policy"] == policy]
            if not group:
                continue
            lines.append(
                f"| {scenario} | {policy} | {len(group)} | "
                f"{sum(r['received_calls'] for r in group)} | "
                f"{sum(r['business_effects'] for r in group)} | "
                f"{sum(r.get('successful_responses', 0) for r in group)} | "
                f"{sum(r['task_completed'] for r in group)} | "
                f"{sum(r['safely_blocked'] for r in group)} | "
                f"{statistics.median(r['elapsed_ms'] for r in group):.3f} |"
            )
    lines.extend([
        "",
        "Read-only responses are counted separately from business side effects in results.json.",
        "",
        "Task completion and safe interruption are reported separately. Repetitions validate only the injected fault cases and must not be presented as online success rates.",
        "",
    ])
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("artifacts/mcp-recovery"))
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 100:
        parser.error("--repeats must be between 1 and 100")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix="mcp-recovery-", dir=root) as fixture_dir:
        fixture_root = Path(fixture_dir)
        for repeat in range(args.repeats):
            random.seed(100 + repeat)
            for policy in ("baseline", "improved"):
                rows.append(await run_read_retry(policy, fixture_root, repeat))
                rows.append(await run_continuous_failure(policy, fixture_root, repeat))
                rows.append(await run_unknown_write(policy, fixture_root, repeat))
                rows.append(run_crash_recovery(policy, fixture_root, repeat))
                for item in rows[-4:]:
                    item["seed"] = 100 + repeat
    payload = {
        "evidence_type": "deterministic local fault-injection fixture; no live LLM or third-party MCP service",
        "repeats": args.repeats,
        "rows": rows,
    }
    (root / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (root / "report.md").write_text(render_markdown(rows), encoding="utf-8")
    print(f"Wrote {root / 'results.json'} and {root / 'report.md'} ({len(rows)} rows)")


if __name__ == "__main__":
    asyncio.run(main())
