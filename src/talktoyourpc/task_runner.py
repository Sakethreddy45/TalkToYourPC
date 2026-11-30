import asyncio
import contextlib

from talktoyourpc.lifecycle import TaskLifecycle
from talktoyourpc.procedures import ProcedureBook
from talktoyourpc.records import Task, TaskStatus
from talktoyourpc.runlog import RunLog
from talktoyourpc.task_graph import Outcome, TaskGraph

# A task in one of these is working through its plan: a follow-up waits in its inbox and is read
# at the next step boundary. A task in any other live status starts a new run with it instead.
WORKING = {TaskStatus.PLANNING, TaskStatus.RUNNING, TaskStatus.WAITING_RESOURCE}


class UnknownTask(LookupError):
    """The coordinator named a task that does not exist or is already closed."""


class TaskRunner:
    def __init__(
        self,
        task_graph: TaskGraph,
        lifecycle: TaskLifecycle,
        session: str,
        run_log: RunLog | None = None,
        procedures: ProcedureBook | None = None,
    ):
        self.task_graph = task_graph
        self.lifecycle = lifecycle
        self.store = lifecycle.store
        self.session = session
        self.run_log = run_log
        self.procedures = procedures
        self.running: dict[int, asyncio.Task] = {}

    def start(self, request: str, procedure_id: str | None = None) -> Task:
        if procedure_id and not (self.procedures and self.procedures.get(procedure_id)):
            procedure_id = None
        task = self.store.create_task(self.session, request, procedure_id)
        self.running[task.id] = asyncio.create_task(self._first_run(task, request))
        return task

    def follow_up(self, task_id: int, instruction: str) -> str:
        task = self._live_task(task_id)
        if task.status in WORKING:
            self.store.push_instruction(task_id, instruction)
            return f"{task.thread_id} is working; it will read this at its next step."
        self.lifecycle.move(task_id, TaskStatus.PLANNING, reason="follow-up")
        self._launch(task, instruction)
        return f"{task.thread_id} is planning the follow-up."

    def recover(self) -> list[Task]:
        """At startup: mark unfinished tasks interrupted and carry each on in the background."""
        self.lifecycle.interrupt_unfinished()
        interrupted = [t for t in self.store.live_tasks() if t.status == TaskStatus.INTERRUPTED]
        for task in interrupted:
            self.running[task.id] = asyncio.create_task(self._resume(task))
        return interrupted

    async def cancel(self, task_id: int) -> str:
        task = self._live_task(task_id)
        run = self.running.pop(task_id, None)
        if run:
            run.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run
        self.lifecycle.move(task_id, TaskStatus.CLOSED, reason="cancelled")
        return f"{task.thread_id} is cancelled."

    async def stop_all(self):
        """The app is closing: stop every run but leave the tasks open. Next start, recover()
        marks them interrupted and carries them on from their checkpoints."""
        runs = list(self.running.values())
        for run in runs:
            run.cancel()
        await asyncio.gather(*runs, return_exceptions=True)
        self.running.clear()

    async def wait_all(self):
        """Wait for every running task to finish. Used by tests and on shutdown."""
        while self.running:
            await asyncio.gather(*self.running.values(), return_exceptions=True)

    def _live_task(self, task_id: int) -> Task:
        task = self.store.get_task(task_id)
        if task is None or task.status == TaskStatus.CLOSED:
            raise UnknownTask(f"There is no open task T{task_id}.")
        return task

    def _launch(self, task: Task, request: str):
        self.running[task.id] = asyncio.create_task(self._run(task, request))

    async def _run(self, task: Task, request: str):
        await self._guarded(task, self.task_graph.run(task, request))

    async def _first_run(self, task: Task, request: str):
        """The run a procedure was picked for: its outcome is the procedure's track record."""
        final = await self._guarded(task, self.task_graph.run(task, request))
        if task.procedure_id and self.procedures and final:
            outcome = final.get("outcome")
            if outcome in (Outcome.DONE, Outcome.FAILED):
                self.procedures.record(task.procedure_id, worked=outcome == Outcome.DONE)

    async def _resume(self, task: Task):
        await self._guarded(task, self.task_graph.resume(task))

    async def _guarded(self, task: Task, work):
        try:
            return await work
        except Exception as error:
            # A bug in a task must not take the whole app down: the task fails, the rest go on.
            if self.run_log:
                self.run_log.write("task_crashed", task.thread_id, error=repr(error))
            self.lifecycle.move(task.id, TaskStatus.FAILED, reason=f"crashed: {error}")
        finally:
            self.running.pop(task.id, None)
