from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool, ToolException

from talktoyourpc.approvals import Approvals
from talktoyourpc.journal import ActionFailed, Journal
from talktoyourpc.policy import Policy
from talktoyourpc.records import TaskStatus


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
        self._check_target(task_id, args)

        risk = self.policy.risk_of(tool, args)
        if risk in self.policy.needs_approval:
            summary = describe(tool, args)
            if not await self.approvals.request(task_id, summary):
                raise ActionDeclined(f"You declined: {summary}")
        return await self.journal.act(task_id, step, tool, args, risk, action)

    def _check_target(self, task_id: int, args: dict[str, Any]):
        label = args.get("target")
        if label is None:
            return
        number = str(label).upper().lstrip("WB")
        target = self.store.get_target(int(number)) if number.isdigit() else None
        if target is None or target.label != str(label).upper():
            raise ActionBlocked(f"There is no window or tab {label}.")
        if target.owner_task != task_id:
            raise ActionBlocked(f"{target.label} belongs to another task.")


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
    shown = " ".join(f'{key}="{value}"' for key, value in args.items() if key != "ref")
    return f"{tool} {shown}".strip()
