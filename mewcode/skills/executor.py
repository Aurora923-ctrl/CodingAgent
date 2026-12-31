from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from mewcode.conversation import ConversationManager, Message
from mewcode.skills.parser import SkillDef, substitute_arguments

if TYPE_CHECKING:
    from mewcode.agent import Agent, AgentEvent
    from mewcode.client import LLMClient

log = logging.getLogger(__name__)

FORK_RECENT_COUNT = 5


class SkillExecutor:


    def __init__(
        self,
        agent: Agent,
        client: LLMClient,
        protocol: str,
    ) -> None:
        self.agent = agent
        self.client = client
        self.protocol = protocol
        self._fork_tasks: set[asyncio.Task] = set()
        self._closing = False

    def start_fork(self, skill: SkillDef, args: str, on_result) -> bool:
        if self._closing:
            return False

        async def run() -> None:
            result = await self.execute_fork(skill, args)
            if not self._closing:
                on_result(result)

        task = asyncio.create_task(run())
        self._fork_tasks.add(task)
        task.add_done_callback(self._fork_tasks.discard)
        return True

    async def close(self) -> None:
        self._closing = True
        tasks = list(self._fork_tasks)
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                log.error("A background Skill fork ended with an unexpected error")


    def execute_inline(self, skill: SkillDef, args: str) -> None:
        prompt = substitute_arguments(skill.prompt_body, args)
        self.agent.activate_skill(skill.name, prompt)
        if getattr(self.agent, "recovery_state", None) is not None:
            self.agent.recovery_state.record_skill_invocation(skill.name, prompt)


    async def execute_fork(self, skill: SkillDef, args: str):
        prompt = substitute_arguments(skill.prompt_body, args)
        if getattr(self.agent, "recovery_state", None) is not None:
            self.agent.recovery_state.record_skill_invocation(
                skill.name, skill.prompt_body
            )

        fork_conv = ConversationManager()

        context_messages = self._build_fork_context(skill.context)
        for msg in context_messages:
            if msg.role == "user":
                fork_conv.add_user_message(msg.content)
            else:
                fork_conv.add_assistant_message(msg.content)

        fork_conv.add_user_message(prompt)

        from mewcode.agent import Agent as AgentClass
        from mewcode.tools import ToolRegistry
        from mewcode.tools.base import ToolErrorCode, ToolResult

        parent_checker = self.agent.permission_checker
        checker = None
        if parent_checker is not None:
            import copy

            checker = copy.copy(parent_checker)
            checker.plan_file_path = parent_checker.plan_file_path

        fork_agent = AgentClass(
            client=self.client,
            registry=ToolRegistry(),
            protocol=self.protocol,
            work_dir=self.agent.work_dir,
            max_iterations=self.agent.max_iterations,
            permission_checker=checker,
            context_window=self.agent.context_window,
            instructions_content=self.agent.instructions_content,
            hook_engine=self.agent.hook_engine,
        )
        fork_agent.parent_id = self.agent.agent_id
        fork_agent.job_manager = self.agent.execution_manager
        fork_agent.session_id = self.agent.session_id
        fork_agent.trace_id = self.agent.trace_id or self.agent.agent_id

        from mewcode.agents.tool_filter import clone_registry_for_fork, clone_tools_for_workdir
        from mewcode.tools.load_skill import LoadSkill

        registry = clone_registry_for_fork(self.agent.registry, child_agent=fork_agent)
        registry._tools.pop("AskUserQuestion", None)
        registry._disabled.discard("AskUserQuestion")
        registry._discovered.discard("AskUserQuestion")
        if fork_agent.work_dir:
            registry = clone_tools_for_workdir(registry, fork_agent.work_dir)
        fork_agent.registry = registry
        fork_agent._full_registry = registry

        for tool in registry.list_tools():
            if tool.name == "ToolSearch" and hasattr(tool, "_registry"):
                tool._registry = registry
            elif tool.name == "mcp_call" and hasattr(tool, "_registry"):
                tool._registry = registry
            elif isinstance(tool, LoadSkill):
                tool._agent = fork_agent
                tool.set_executor(SkillExecutor(fork_agent, self.client, self.protocol))
        fork_agent.activate_skill(skill.name, prompt)

        try:
            answer = await fork_agent.run_to_completion("", fork_conv)
        except asyncio.CancelledError:
            try:
                await fork_agent.close_executions()
            except Exception:
                log.error("Skill fork cleanup failed while propagating cancellation")
            raise
        except Exception:
            try:
                await fork_agent.close_executions()
            except Exception:
                log.error("Skill fork cleanup failed after an earlier error")
            return ToolResult.failure(
                f"Skill '{skill.name}' fork execution did not complete normally.",
                ToolErrorCode.EXECUTION_FAILED,
            )
        try:
            await fork_agent.close_executions()
        except Exception:
            return ToolResult.unknown(
                f"Skill '{skill.name}' returned, but child process cleanup was not confirmed.",
                ToolErrorCode.EXECUTION_FAILED,
            )
        return ToolResult(output=answer)


    def _build_fork_context(self, mode: str) -> list[Message]:
        if mode == "none":
            return []

        conversation = getattr(self.agent, "_current_conversation", None)
        history = conversation.history if conversation is not None else []
        if not history:
            main_history = []
        else:
            main_history = history

        if mode == "recent":
            content_messages = [
                m for m in main_history
                if m.content and not m.tool_results
            ]
            return content_messages[-FORK_RECENT_COUNT:]

        if mode == "full":
            content_messages = [
                m for m in main_history
                if m.content and not m.tool_results
            ]
            if not content_messages:
                return []
            summary_parts = []
            for m in content_messages:
                prefix = "User" if m.role == "user" else "Assistant"
                text = m.content[:200]
                if len(m.content) > 200:
                    text += "..."
                summary_parts.append(f"{prefix}: {text}")
            summary = "## Previous conversation summary\n\n" + "\n\n".join(summary_parts)
            return [Message(role="user", content=summary)]

        return []
