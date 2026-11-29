from talktoyourpc.store import Store


def task_board(store: Store) -> str:
    lines = ["Tasks:"]
    tasks = store.live_tasks()
    if not tasks:
        lines.append("(none)")
    for task in tasks:
        parts = [f"{task.thread_id} [{task.status}] {task.request}"]
        if task.board_line:
            parts.append(task.board_line)
        owned = store.targets_owned_by(task.id)
        if owned:
            parts.append("owns " + ", ".join(f"{t.label} {t.title or t.app}" for t in owned))
        lines.append(" | ".join(parts))

    free = [target for target in store.all_targets() if target.owner_task is None]
    if free:
        lines += ["", "Windows and tabs no task owns:"]
        lines += [f"{t.label} {t.app} {t.title}".rstrip() for t in free]
    return "\n".join(lines)
