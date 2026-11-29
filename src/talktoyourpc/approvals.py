import asyncio
from dataclasses import dataclass

from talktoyourpc.config import get_settings
from talktoyourpc.lifecycle import TaskLifecycle
from talktoyourpc.records import TaskStatus


@dataclass
class PendingApproval:
    task_id: int
    summary: str
    answer: asyncio.Future


class Approvals:
    def __init__(self, lifecycle: TaskLifecycle, timeout: float | None = None):
        self.lifecycle = lifecycle
        self.store = lifecycle.store
        if timeout is None:
            timeout = get_settings().approval_timeout
        self.timeout = timeout
        self.pending: dict[int, PendingApproval] = {}

    async def request(self, task_id: int, summary: str) -> bool:
        answer = asyncio.get_running_loop().create_future()
        self.pending[task_id] = PendingApproval(task_id, summary, answer)
        self.store.set_board_line(task_id, f"waiting for your approval: {summary}")
        self.lifecycle.move(task_id, TaskStatus.WAITING_USER, reason=f"approval: {summary}")
        try:
            approved = await asyncio.wait_for(answer, self.timeout)
        except TimeoutError:
            approved = False
        finally:
            self.pending.pop(task_id, None)
        reason = "you approved" if approved else "you declined"
        self.store.set_board_line(task_id, f"{reason}: {summary}")
        self.lifecycle.move(task_id, TaskStatus.RUNNING, reason=reason)
        return approved

    def answer(self, task_id: int, approved: bool) -> str:
        waiting = self.pending.get(task_id)
        if waiting is None:
            return f"T{task_id} is not waiting for an approval."
        waiting.answer.set_result(approved)
        return f"T{task_id} {'may go ahead' if approved else 'will not do it'}: {waiting.summary}"
