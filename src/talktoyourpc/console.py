import asyncio

from talktoyourpc.board import task_board
from talktoyourpc.brain import Brain, open_brain
from talktoyourpc.coordinator import Turn

HELP = 'Type a request. "board" shows the task board, "quit" stops.'


async def run_console():
    async with open_brain() as brain:
        print(f"TalkToYourPC is listening. {HELP}")
        watcher = asyncio.create_task(_watch_board(brain))
        try:
            while True:
                said = (await asyncio.to_thread(input, "\nyou> ")).strip()
                if said in ("quit", "exit"):
                    break
                if said == "board":
                    print(task_board(brain.store))
                elif said:
                    _show(await brain.coordinator.hear(said))
        finally:
            watcher.cancel()


def _show(turn: Turn):
    if turn.question:
        options = f" ({' / '.join(turn.options)})" if turn.options else ""
        print(f"pc> {turn.question}{options}")
    else:
        print(f"pc> {turn.reply or '(no reply)'}")


async def _watch_board(brain: Brain, every: float = 1.0):
    """Print each task's board line whenever it changes."""
    seen: dict[int, str] = {}
    while True:
        for task in brain.store.live_tasks():
            line = f"[{task.status}] {task.board_line}"
            if task.board_line and seen.get(task.id) != line:
                seen[task.id] = line
                print(f"\n  {task.thread_id} {line}")
        await asyncio.sleep(every)
