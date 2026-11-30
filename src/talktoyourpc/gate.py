from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool, ToolException

from talktoyourpc.approvals import Approvals
from talktoyourpc.journal import ActionFailed, Journal
from talktoyourpc.policy import Policy
from talktoyourpc.records import TargetKind, TaskStatus


class ActionBlocked(RuntimeError):
    """The policy or the gate's checks refuse this action."""


class ActionDeclined(RuntimeError):
    """You said no, or did not answer in time."""


class Gate:
    def __init__(self, policy: Policy, journal: Journal, approvals: Approvals):
        self.policy = policy
        self.journal = journal
        self.approvals = approvals
        self.store = journal.store

    async def act(
        self,
        task_id: int,
        step: int,
        tool: str,
        args: dict[str, Any],
        action: Callable[[], Awaitable[Any]],
    ) -> Any:
        task = self.store.get_task(task_id)
        if task is None or task.status != TaskStatus.RUNNING:
            raise ActionBlocked(f"T{task_id} is not running, so it cannot act.")
        if self.policy.is_blocked(tool):
            raise ActionBlocked(f"{tool} is never allowed.")
        self._check_window(task_id, args)
        self._check_described(tool, args)

        risk = self.policy.risk_of(tool, args)
        if self.policy.needs_you(tool, args, risk):
            summary = f"{describe(tool, args)} (for: {task.request})"
            twice = risk in self.policy.confirm_twice
            if not await self.approvals.request(task_id, summary, confirm_twice=twice):
                raise ActionDeclined(f"You declined: {summary}")
        return await self.journal.act(task_id, step, tool, args, risk, action)

    def _check_window(self, task_id: int, args: dict[str, Any]):
        if "window" not in args:
            return
        target = self.store.find_target(TargetKind.WINDOW, str(args["window"]))
        if target and target.owner_task not in (None, task_id):
            raise ActionBlocked(f"{target.label} belongs to T{target.owner_task}.")

    def _check_described(self, tool: str, args: dict[str, Any]):
        field = self.policy.described_by.get(tool)
        if field and not str(args.get(field, "")).strip():
            raise ActionBlocked(f"Say in {field} what you act on, such as 'Search button'.")


def gated_tools(gate: Gate, tools: list[BaseTool], task_id: int, step: int) -> list[BaseTool]:
    """The same tools, each call checked by the gate and written to the journal.

    A refused or failed call comes back to the agent as text, so it can try another way within
    the step. Your no is different: it stops the step, and the task with it.
    """
    return [_gated(gate, tool, task_id, step) for tool in tools]


def _gated(gate: Gate, tool: BaseTool, task_id: int, step: int) -> BaseTool:
    async def call(**args):
        async def action():
            try:
                return await tool.ainvoke(args)
            except ToolException as error:
                raise ActionFailed(str(error)) from error

        try:
            return await gate.act(task_id, step, tool.name, args, action)
        except (ActionBlocked, ActionFailed) as error:
            return f"Not done: {error}"

    return StructuredTool.from_function(
        coroutine=call, name=tool.name, description=tool.description, args_schema=tool.args_schema
    )


def describe(tool: str, args: dict[str, Any]) -> str:
    """A short line you can say yes or no to, such as: browser_click element="Place order"."""
    hidden = {"ref", "target"}  # element references like e45 mean nothing to you
    shown = " ".join(f'{key}="{_short(value)}"' for key, value in args.items() if key not in hidden)
    return f"{tool} {shown}".strip()


def _short(value: Any, limit: int = 80) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."
