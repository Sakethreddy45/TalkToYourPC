from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from talktoyourpc.config import get_settings


@asynccontextmanager
async def open_checkpoints(path: Path | None = None) -> AsyncIterator[AsyncSqliteSaver]:
    path = path or get_settings().checkpoint_db
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield saver
