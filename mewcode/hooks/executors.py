from __future__ import annotations

import asyncio
import logging
from urllib.request import Request, urlopen
from urllib.error import URLError

from mewcode.hooks.models import Action, ActionResult, HookContext

log = logging.getLogger(__name__)


async def execute_command(action: Action, ctx: HookContext, job_manager=None) -> ActionResult:
    from dataclasses import replace
    from mewcode.jobs.context import current_context
    command = ctx.expand(action.command)
    if job_manager is None:
        return ActionResult(output="Command runner unavailable", success=False)
    context = job_manager._context(current_context())
    context = replace(context, origin="command_hook")
    try:
        job = await job_manager.start(
            command, cwd=context.cwd or job_manager.work_dir,
            mode="foreground", timeout=action.timeout, context=context,
        )
        await job_manager.wait(job)
        if job.finish_reason == "timed_out":
            return ActionResult(
                output=f"Command timed out after {action.timeout}s: {command}",
                success=False,
            )
        if job.finish_reason == "resource_limited":
            import json
            return ActionResult(output=json.dumps({"error": {
                "code": "execution_resource_limit_exceeded",
                "resource_limit_kind": job.resource_limit_kind,
                "effective_resource_limits": job.effective_resource_limits,
                "evidence": job.resource_limit_evidence,
                "exit_code": job.exit_code,
                "cleanup_status": job.cleanup_status,
                "retryable": False,
            }}, ensure_ascii=False), success=False)
        output = "".join(job.tail(0)).strip()
        if job.output_truncated:
            output = "[output truncated]\n" + output
        if job.capture_error or job.cleanup_error:
            output += f"\nExecution error: {job.capture_error or job.cleanup_error}"
        return ActionResult(output=output, success=job.exit_code == 0 and job.finish_reason == "exited"
                            and job.cleanup_status == "succeeded" and not job.capture_error)
    except Exception as e:
        from mewcode.jobs.manager import execution_error_output
        structured = execution_error_output(e)
        if structured:
            return ActionResult(output=structured, success=False)
        return ActionResult(output=f"Command execution error: {e}", success=False)


async def execute_prompt(action: Action, ctx: HookContext) -> ActionResult:
    message = ctx.expand(action.message)
    return ActionResult(output=message, success=True)


async def execute_http(action: Action, ctx: HookContext) -> ActionResult:
    url = ctx.expand(action.url)
    body = ctx.expand(action.body) if action.body else None
    method = action.method or "POST"

    headers = dict(action.headers)
    for k, v in headers.items():
        headers[k] = ctx.expand(v)
    if body and "Content-Type" not in headers:
        headers["Content-Type"] = "application/json"


    def _do_request() -> ActionResult:
        try:
            data = body.encode() if body else None
            req = Request(url, data=data, headers=headers, method=method)
            with urlopen(req, timeout=30) as resp:
                resp_body = resp.read().decode(errors="replace")[:500]
                return ActionResult(
                    output=f"HTTP {resp.status}: {resp_body}",
                    success=200 <= resp.status < 300,
                )
        except URLError as e:
            return ActionResult(output=f"HTTP error: {e}", success=False)
        except Exception as e:
            return ActionResult(output=f"HTTP error: {e}", success=False)

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _do_request)


async def execute_agent(action: Action, ctx: HookContext) -> ActionResult:
    prompt = ctx.expand(action.prompt)
    log.info("Agent executor stub called with prompt: %s", prompt[:100])
    return ActionResult(
        output="agent executor not yet implemented",
        success=True,
    )


_EXECUTOR_MAP = {
    "command": execute_command,
    "prompt": execute_prompt,
    "http": execute_http,
    "agent": execute_agent,
}


async def execute_action(action: Action, ctx: HookContext, job_manager=None) -> ActionResult:
    if action.type == "command":
        return await execute_command(action, ctx, job_manager)
    executor = _EXECUTOR_MAP.get(action.type)
    if executor is None:
        return ActionResult(
            output=f"Unknown action type: {action.type}",
            success=False,
        )
    return await executor(action, ctx)
