import asyncio
from dataclasses import dataclass
from enum import StrEnum

from talktoyourpc.config import get_settings
from talktoyourpc.lifecycle import TaskLifecycle
from talktoyourpc.records import TaskStatus

CONFIRM_WORD = "confirm"


class Stage(StrEnum):
    APPROVE = "approve"
    CONFIRM = "confirm"


@dataclass
class PendingApproval:
    task_id: int
    summary: str
    stage: Stage
    answer: asyncio.Future
    then_confirm: bool = False
    approved_in_turn: int | None = None


class Approvals:
    def __init__(self, lifecycle: TaskLifecycle, timeout: float | None = None):
        self.lifecycle = lifecycle
        self.store = lifecycle.store
        if timeout is None:
            timeout = get_settings().approval_timeout
        self.timeout = timeout
        self.pending: dict[int, PendingApproval] = {}

    async def request(self, task_id: int, summary: str, confirm_twice: bool = False) -> bool:
        self.lifecycle.move(task_id, TaskStatus.WAITING_USER, reason=f"approval: {summary}")
        approved, turn = await self._ask(
            task_id, summary, Stage.APPROVE, then_confirm=confirm_twice
        )
        if approved and confirm_twice:
            approved, _ = await self._ask(task_id, summary, Stage.CONFIRM, approved_in_turn=turn)
        reason = "you approved" if approved else "you declined"
        self.store.set_board_line(task_id, f"{reason}: {summary}")
        self.lifecycle.move(task_id, TaskStatus.RUNNING, reason=reason)
        return approved

    def answer(self, task_id: int, approved: bool, said: str = "", turn: int = 0) -> str:
        """Your answer, with your own words and the number of the message you said them in."""
        waiting = self.pending.get(task_id)
        if waiting is None:
            return f"T{task_id} is not waiting for an approval."
        if approved and waiting.stage == Stage.CONFIRM:
            if waiting.approved_in_turn is not None and turn <= waiting.approved_in_turn:
                return "Not confirmed yet: read the details back and wait for the user's answer."
            if CONFIRM_WORD not in said.lower():
                return f'Not confirmed: the user has to say "{CONFIRM_WORD}". Ask them to.'
        waiting.answer.set_result((approved, turn))
        if not approved:
            return f"T{task_id} will not do it: {waiting.summary}"
        if waiting.then_confirm:
            return f'Approved. Now read back the details and ask the user to say "{CONFIRM_WORD}".'
        return f"T{task_id} may go ahead: {waiting.summary}"

    async def _ask(
        self,
        task_id: int,
        summary: str,
        stage: Stage,
        then_confirm: bool = False,
        approved_in_turn: int | None = None,
    ) -> tuple[bool, int]:
        answer = asyncio.get_running_loop().create_future()
        self.pending[task_id] = PendingApproval(
            task_id, summary, stage, answer, then_confirm, approved_in_turn
        )
        if stage == Stage.CONFIRM:
            board_line = f'waiting for you to say "{CONFIRM_WORD}": {summary}'
        else:
            board_line = f"waiting for your approval: {summary}"
        self.store.set_board_line(task_id, board_line)
        try:
            return await asyncio.wait_for(answer, self.timeout)
        except TimeoutError:
            return False, 0
        finally:
            self.pending.pop(task_id, None)
