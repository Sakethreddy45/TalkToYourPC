from talktoyourpc.lifecycle import TaskLifecycle
from talktoyourpc.records import Task, TaskStatus
from talktoyourpc.task_graph import TaskGraph


async def recover_tasks(task_graph: TaskGraph, lifecycle: TaskLifecycle) -> list[Task]:
    lifecycle.interrupt_unfinished()
    interrupted = [
        task for task in lifecycle.store.live_tasks() if task.status == TaskStatus.INTERRUPTED
    ]
    for task in interrupted:
        await task_graph.resume(task)
    return [lifecycle.store.get_task(task.id) for task in interrupted]
