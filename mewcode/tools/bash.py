from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from mewcode.tools.base import Tool, ToolErrorCode, ToolResult

if TYPE_CHECKING:
    from mewcode.jobs.manager import JobManager
    from mewcode.sandbox import Sandbox, SandboxConfig

MAX_TIMEOUT = 600

# 特殊命令的退出码语义映射
# 这些命令的 exit code 1 不代表错误，只有 >= 阈值才算真正的错误
# 例如 grep 返回 1 仅表示"没有匹配行"，不是执行出错
_COMMAND_ERROR_THRESHOLDS: dict[str, int] = {
    "grep": 2,   # exit 1 = 没有匹配到内容
    "egrep": 2,
    "fgrep": 2,
    "rg": 2,     # ripgrep，与 grep 语义一致
    "diff": 2,   # exit 1 = 文件内容有差异
    "find": 2,   # exit 1 = 部分成功（如权限不足跳过某些目录）
    "test": 2,   # exit 1 = 条件为假
    "[": 2,      # test 的别名形式
}


def _extract_last_command_name(command: str) -> str | None:
    """从命令字符串中提取最后一个管道段的基础命令名。

    管道中最后一个命令决定了整体退出码，所以只看最后一段。
    例如 "cat file | grep pattern" → "grep"
    """
    # 按管道符拆分，取最后一段
    last_segment = command.rsplit("|", maxsplit=1)[-1].strip()
    if not last_segment:
        return None

    # 跳过常见的环境变量赋值前缀，如 "FOO=bar command ..."
    # 也要处理 sudo/env 等包装命令
    try:
        tokens = shlex.split(last_segment)
    except ValueError:
        # shlex 解析失败时，用简单的空格分割兜底
        tokens = last_segment.split()

    for token in tokens:
        # 跳过形如 VAR=VALUE 的环境变量赋值
        if re.match(r"^[A-Za-z_]\w*=", token):
            continue
        # 取 basename（去掉路径前缀，如 /usr/bin/grep → grep）
        base = token.rsplit("/", maxsplit=1)[-1]
        return base

    return None


def _interpret_exit_code(command: str, exit_code: int) -> bool:
    """根据命令语义判断退出码是否代表真正的错误。

    返回 True 表示是错误，False 表示不是错误。
    """
    if exit_code == 0:
        return False

    cmd_name = _extract_last_command_name(command)
    if cmd_name and cmd_name in _COMMAND_ERROR_THRESHOLDS:
        # 只有退出码 >= 阈值时才视为错误
        return exit_code >= _COMMAND_ERROR_THRESHOLDS[cmd_name]

    # 默认行为：非零退出码即为错误
    return True


# 特殊命令的退出码提示信息
# 帮助 LLM 理解非零退出码的含义，而不是简单地标记为错误
_EXIT_CODE_HINTS: dict[str, str] = {
    "grep": "no matches found",
    "egrep": "no matches found",
    "fgrep": "no matches found",
    "rg": "no matches found",
    "diff": "files differ",
    "find": "some directories were inaccessible",
    "test": "condition is false",
    "[": "condition is false",
}


def _exit_code_hint(command: str, exit_code: int) -> str:
    """为非零退出码生成可读提示。

    对于特殊命令（grep/diff/test 等），附加语义说明让 LLM 理解退出码含义。
    普通命令只显示退出码数字。
    """
    cmd_name = _extract_last_command_name(command)
    hint = _EXIT_CODE_HINTS.get(cmd_name, "") if cmd_name else ""
    if hint:
        return f"Exit code {exit_code} ({hint})"
    return f"Exit code {exit_code}"


class Params(BaseModel):
    command: str = Field(description="Shell command to execute")
    timeout: int = Field(default=120, gt=0, description="Timeout in seconds (max 600)")
    run_in_background: bool = Field(
        default=False,
        description="Run as a long-running background job; returns job_id immediately",
    )


class Bash(Tool):
    name = "Bash"
    description = "Execute a shell command and return stdout and stderr."
    params_model = Params
    category = "command"

    # 工作目录，为 None 时使用当前进程的工作目录
    work_dir: str | None = None

    # OS 级沙箱实例和配置（由外部注入，为 None 时不启用沙箱）
    sandbox: Sandbox | None = None
    sandbox_config: SandboxConfig | None = None

    # 后台任务管理器与工作目录提供者（由 App/Remote 装配时注入，默认 None）
    job_manager: JobManager | None = None
    cwd_provider: Callable[[], str] | None = None

    def _resolve_cwd(self) -> str | None:
        """cwd 统一来源：cwd_provider 优先，缺失时回退到 work_dir（可能为 None）。"""
        if self.cwd_provider is not None:
            return self.cwd_provider()
        return self.work_dir

    async def execute(self, params: Params) -> ToolResult:
        cwd = self._resolve_cwd()
        if self.job_manager is None:
            return ToolResult.not_started(
                "Error: command runner unavailable", ToolErrorCode.UNAVAILABLE
            )
        timeout = min(params.timeout, MAX_TIMEOUT)
        try:
            job = await self.job_manager.start(
                params.command, cwd=cwd, sandbox=self.sandbox,
                sandbox_config=self.sandbox_config,
                mode="background" if params.run_in_background else "foreground",
                timeout=None if params.run_in_background else timeout,
            )
        except Exception as e:
            from mewcode.jobs.manager import ExecutionAdmissionError, ResourceSetupError
            from mewcode.sandbox import SandboxUnavailableError

            if isinstance(e, ExecutionAdmissionError):
                return ToolResult.not_started(
                    "Command was not started because execution capacity is unavailable.",
                    ToolErrorCode.RESOURCE_EXHAUSTED,
                )
            if isinstance(e, ResourceSetupError):
                return ToolResult.not_started(
                    "Command was not started because required process resources could not be prepared.",
                    ToolErrorCode.RESOURCE_SETUP_FAILED,
                )
            if isinstance(e, SandboxUnavailableError):
                return ToolResult.not_started(
                    "Command was not started because the required OS sandbox is unavailable.",
                    ToolErrorCode.UNAVAILABLE,
                )
            return ToolResult.unknown(
                "Command startup failed without reliable evidence of whether it began.",
                ToolErrorCode.INTERNAL_ERROR,
            )

        if params.run_in_background:
            return ToolResult(output=self._format_started(job))

        try:
            await self.job_manager.wait(job)
        except Exception:
            return ToolResult.unknown(
                "Command started, but its final execution state could not be collected.",
                ToolErrorCode.EXECUTION_FAILED,
            )
        if job.finish_reason == "timed_out":
            if job.cleanup_status == "succeeded":
                return ToolResult.failure(
                    f"Error: command timed out after {timeout}s",
                    ToolErrorCode.TIMEOUT,
                )
            return ToolResult.unknown(
                f"Command timed out after {timeout}s and process cleanup was not confirmed.",
                ToolErrorCode.TIMEOUT,
            )
        if job.finish_reason == "resource_limited":
            import json
            output = json.dumps({"error": {
                "code": "execution_resource_limit_exceeded",
                "resource_limit_kind": job.resource_limit_kind,
                "effective_resource_limits": job.effective_resource_limits,
                "evidence": job.resource_limit_evidence,
                "exit_code": job.exit_code,
                "cleanup_status": job.cleanup_status,
                "retryable": False,
            }}, ensure_ascii=False)
            if job.cleanup_status == "succeeded":
                return ToolResult.failure(output, ToolErrorCode.RESOURCE_LIMIT_EXCEEDED)
            return ToolResult.unknown(output, ToolErrorCode.RESOURCE_LIMIT_EXCEEDED)
        output = "".join(job.tail(0))
        if job.output_truncated:
            output = "[output truncated]\n" + output
        if job.cleanup_status != "succeeded":
            return ToolResult.unknown(
                f"{output}\nCommand ended, but process cleanup was not confirmed.",
                ToolErrorCode.EXECUTION_FAILED,
            )
        if job.capture_error:
            if job.finish_reason == "exited" and job.exit_code is not None:
                return ToolResult.failure(
                    f"{output}\nCommand exited, but output collection was incomplete.",
                    ToolErrorCode.EXECUTION_FAILED,
                )
            return ToolResult.unknown(
                f"{output}\nCommand output and final state could not be confirmed.",
                ToolErrorCode.EXECUTION_FAILED,
            )
        if job.finish_reason != "exited":
            return ToolResult.failure(
                f"{output}\nExecution stopped: {job.finish_reason}",
                ToolErrorCode.EXECUTION_FAILED,
            )

        if job.exit_code is None:
            return ToolResult.unknown(
                f"{output}\nCommand ended without a trustworthy exit code.",
                ToolErrorCode.EXECUTION_FAILED,
            )

        exit_code = job.exit_code
        if exit_code != 0:
            hint = _exit_code_hint(params.command, exit_code)
            if output:
                output = f"{output.rstrip()}\n\n{hint}"
            else:
                output = hint
            if _interpret_exit_code(params.command, exit_code):
                return ToolResult.failure(
                    output, ToolErrorCode.EXECUTION_FAILED
                )
            return ToolResult(output=output)

        if not output:
            output = "(no output)"

        return ToolResult(output=output)

    def _format_started(self, job) -> str:
        """后台启动后给模型的人可读确认信息。"""
        return (
            "Background job started.\n"
            f"  job_id: {job.job_id}\n"
            f"  status: {job.status.value}\n"
            f"  command: {job.command}\n"
            f"  log file: {job.log_path}\n"
            "Use BashOutput with job_id to inspect output, BashKill to stop it."
        )

