"""The action journal: every tool call is written down before it runs and after it returns.

    intended -> done -> verified    the step passed its check
                     -> failed      the step failed its check
             -> failed              the tool answered that it did not do it
             -> unknown             the call broke, so nobody knows whether it happened

After a crash, an action still marked intended or unknown is the one to look at before doing
anything again (Step 8). Clicking "Place order" twice is worse than stopping to ask.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from talktoyourpc.config import get_settings
from talktoyourpc.records import ActionStatus, JournalEntry, Risk
from talktoyourpc.runlog import RunLog
from talktoyourpc.store import Store

# Actions that must never be repeated without you: placing an order, sending, deleting.
NEEDS_YOU = {Risk.COMMIT, Risk.DESTRUCTIVE}


def as_text(result: Any) -> str:
    """A tool's answer as plain text.

    MCP tools answer with a list of content blocks, such as
    [{"type": "text", "text": "Volume 52%"}]. This keeps the text and names anything else.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, dict):
                parts.append(f"[{block.get('type', 'content')}]")
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return repr(result)


class ActionFailed(RuntimeError):
    """The tool answered and said the action did not happen."""


class Journal:
    def __init__(
        self, store: Store, run_log: RunLog | None = None, result_chars: int | None = None
    ):
        self.store = store
        self.run_log = run_log
        if result_chars is None:
            result_chars = get_settings().journal_result_chars
        self.result_chars = result_chars

    async def act(
        self,
        task_id: int,
        step: int,
        tool: str,
        args: dict[str, Any],
        risk: Risk,
        action: Callable[[], Awaitable[Any]],
    ) -> Any:
        entry = self.store.record_action(task_id, step, tool, args, risk)
        try:
            result = await action()
        except ActionFailed as error:
            self._settle(entry.id, task_id, tool, ActionStatus.FAILED, str(error))
            raise
        except Exception as error:
            self._settle(
                entry.id, task_id, tool, ActionStatus.UNKNOWN, f"{type(error).__name__}: {error}"
            )
            raise
        self._settle(entry.id, task_id, tool, ActionStatus.DONE, self._short(result))
        return result

    def settle_step(self, task_id: int, step: int, passed: bool) -> int:
        """The step was checked, so its actions become verified or failed.

        The check also settles an unknown action, because it looked at what is really there.
        An unknown commit is the exception: only you can say whether the order went through.
        """
        status = ActionStatus.VERIFIED if passed else ActionStatus.FAILED
        to_settle = [
            entry
            for entry in self.store.step_actions(task_id, step)
            if entry.status == ActionStatus.DONE
            or (entry.status == ActionStatus.UNKNOWN and entry.risk not in NEEDS_YOU)
        ]
        for entry in to_settle:
            self._settle(entry.id, task_id, entry.tool, status)
        return len(to_settle)

    def unknown_effects(self, task_id: int, step: int) -> list[JournalEntry]:
        """Actions of this step that may or may not have changed something."""
        return [
            entry
            for entry in self.store.step_actions(task_id, step)
            if entry.status == ActionStatus.UNKNOWN and entry.risk != Risk.READ
        ]

    def mark_interrupted(self, task_id: int) -> int:
        """After a restart, an action that never reported back is unknown, not intended."""
        cut_off = [
            entry
            for entry in self.store.unsettled_actions(task_id)
            if entry.status == ActionStatus.INTENDED
        ]
        for entry in cut_off:
            self._settle(entry.id, task_id, entry.tool, ActionStatus.UNKNOWN, "app restarted")
        return len(cut_off)

    def _settle(self, entry_id: int, task_id: int, tool: str, status: ActionStatus, result=None):
        self.store.update_action(entry_id, status, result)
        if self.run_log:
            self.run_log.write("action", f"T{task_id}", entry=entry_id, tool=tool, status=status)

    def _short(self, result: Any) -> str:
        text = as_text(result)
        if len(text) <= self.result_chars:
            return text
        return text[: self.result_chars] + f"... ({len(text)} characters)"
