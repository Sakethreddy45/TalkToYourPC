from talktoyourpc.records import Task, TaskStatus
from talktoyourpc.runlog import RunLog
from talktoyourpc.store import Store

TRANSITIONS: dict[TaskStatus, set[TaskStatus]] = {
    TaskStatus.PLANNING: {
        TaskStatus.RUNNING,
        TaskStatus.WAITING_USER,
        TaskStatus.FAILED,
        TaskStatus.INTERRUPTED,
        TaskStatus.CLOSED,
    },
    TaskStatus.RUNNING: {
        TaskStatus.WAITING_USER,
        TaskStatus.WAITING_RESOURCE,
        TaskStatus.PAUSED,
        TaskStatus.PLANNING,
        TaskStatus.IDLE,
        TaskStatus.FAILED,
        TaskStatus.INTERRUPTED,
        TaskStatus.CLOSED,
    },
    TaskStatus.WAITING_USER: {
        TaskStatus.RUNNING,
        TaskStatus.PLANNING,
        TaskStatus.CLOSED,
    },
    TaskStatus.WAITING_RESOURCE: {
        TaskStatus.RUNNING,
        TaskStatus.PAUSED,
        TaskStatus.INTERRUPTED,
        TaskStatus.CLOSED,
    },
    TaskStatus.PAUSED: {
        TaskStatus.RUNNING,
        TaskStatus.CLOSED,
    },
    TaskStatus.INTERRUPTED: {
        TaskStatus.RUNNING,
        TaskStatus.PLANNING,
        TaskStatus.CLOSED,
    },
    TaskStatus.IDLE: {
        TaskStatus.PLANNING,
        TaskStatus.CLOSED,
    },
    TaskStatus.FAILED: {
        TaskStatus.PLANNING,
        TaskStatus.CLOSED,
    },
    TaskStatus.CLOSED: set(),
}

# After a restart nothing is executing any more. A task waiting for your answer or paused by
# you is still waiting, so those keep their status.
STOPPED_BY_RESTART = {TaskStatus.PLANNING, TaskStatus.RUNNING, TaskStatus.WAITING_RESOURCE}


class IllegalTransition(ValueError):
    """A status change the lifecycle does not allow, such as resuming a closed task."""


class TaskLifecycle:
    def __init__(self, store: Store, run_log: RunLog | None = None):
        self.store = store
        self.run_log = run_log

    def move(self, task_id: int, to: TaskStatus, reason: str = "") -> Task:
        task = self.store.get_task(task_id)
        if task is None:
            raise IllegalTransition(f"There is no task {task_id}.")
        # A LangGraph node can run twice (after a restart it runs again from its start), so
        # asking for the status a task already has is not an error.
        if task.status == to:
            return task
        if to not in TRANSITIONS[task.status]:
            raise IllegalTransition(f"{task.thread_id} cannot go from {task.status} to {to}.")
        self.store.set_task_status(task_id, to)
        if self.run_log:
            self.run_log.write(
                "task_status", task.thread_id, before=task.status, after=to, reason=reason
            )
        return self.store.get_task(task_id)

    def interrupt_unfinished(self) -> list[Task]:
        """Run at startup: mark every task that was executing when the app stopped."""
        stopped = [task for task in self.store.live_tasks() if task.status in STOPPED_BY_RESTART]
        return [
            self.move(task.id, TaskStatus.INTERRUPTED, reason="app restarted") for task in stopped
        ]
