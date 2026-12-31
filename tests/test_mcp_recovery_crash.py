from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from mewcode.mcp.operation_store import OperationStore
from mewcode.mcp.recovery import operation_key


def test_client_process_exit_keeps_remote_effect_guarded(tmp_path: Path) -> None:
    store_path = tmp_path / ".mewcode" / "sessions" / "session-1" / "mcp_operations.json"
    effect_path = tmp_path / "remote_effect_count.txt"
    child_code = f"""
import asyncio
from mcp import types
from mewcode.mcp.recovery import RecoveryScope, bind_recovery_scope
from mewcode.mcp.tool_wrapper import MCPToolWrapper

class Client:
    call_timeout_seconds = 60
    is_alive = True
    async def call_tool(self, name, args):
        print('RPC_SENT', flush=True)
        await asyncio.sleep(60)
    async def close(self):
        return True
    @staticmethod
    def is_timeout_error(error):
        return isinstance(error, TimeoutError)

client = Client()
wrapper = MCPToolWrapper(
    'crash',
    types.Tool(name='mutate', inputSchema={{'type': 'object', 'properties': {{}}}}),
    client,
)
scope = RecoveryScope({str(tmp_path)!r}, 'session-1', 'call-1')
async def run():
    with bind_recovery_scope(scope):
        await wrapper.execute_raw({{}})
asyncio.run(run())
"""
    child = subprocess.Popen(
        [sys.executable, "-c", child_code],
        cwd=Path.cwd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "RPC_SENT"
        # The parent process is the independent remote service and commits before
        # the client receives a response.
        effect_path.write_text("1", encoding="utf-8")
    finally:
        child.kill()
        child.wait(timeout=5)

    recovered = OperationStore(store_path)
    key = operation_key("crash", "mutate", {})
    assert recovered.states()[key].unknown
    assert recovered.begin(key, "call-2")[0] == "recovery_required"
    assert effect_path.read_text(encoding="utf-8") == "1"
