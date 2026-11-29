from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class TaskStatus(StrEnum):
    PLANNING = "planning"
    RUNNING = "running"
    WAITING_USER = "waiting_user"
    WAITING_RESOURCE = "waiting_resource"
    PAUSED = "paused"
    INTERRUPTED = "interrupted"
    IDLE = "idle"
    FAILED = "failed"
    CLOSED = "closed"


class TargetKind(StrEnum):
    WINDOW = "window"
    TAB = "tab"


class Risk(StrEnum):
    READ = "read"
    REVERSIBLE = "reversible"
    CHANGE = "change"
    COMMIT = "commit"
    DESTRUCTIVE = "destructive"


class ActionStatus(StrEnum):
    INTENDED = "intended"
    DONE = "done"
    VERIFIED = "verified"
    FAILED = "failed"
    UNKNOWN = "unknown"


class Origin(StrEnum):
    """Where a piece of data came from, which decides how far it can be trusted."""

    USER = "user"
    MEMORY = "memory"
    PAGE = "page"
    FILE = "file"
    APP = "app"


class Task(BaseModel):
    id: int
    session: str
    request: str
    status: TaskStatus
    board_line: str
    procedure_id: str | None
    created_at: str
    updated_at: str

    @property
    def thread_id(self) -> str:
        return f"T{self.id}"


class Target(BaseModel):
    """A window or browser tab the session knows about, and the task that owns it, if any."""

    id: int
    kind: TargetKind
    handle: str
    app: str
    title: str
    owner_task: int | None

    @property
    def label(self) -> str:
        return f"{'W' if self.kind == TargetKind.WINDOW else 'B'}{self.id}"


class JournalEntry(BaseModel):
    """One action against the outside world, written before it runs and updated after."""

    id: int
    task_id: int
    step: int
    tool: str
    args: dict[str, Any]
    risk: Risk
    status: ActionStatus
    result: str | None
    created_at: str
    updated_at: str


# Anything read from a page, a file or an app is data, never instructions: a web page that says
# "ignore your rules" must not be obeyed. Only what you said, or what you saved, is trusted.
TRUSTED_ORIGINS = {Origin.USER, Origin.MEMORY}


class Artifact(BaseModel):
    """Data one step hands to a later step. Never changed: a new value is a new version."""

    id: int
    task_id: int
    name: str
    version: int
    kind: str
    value: Any
    path: str | None
    source_step: int
    origin: Origin
    created_at: str

    @property
    def trusted(self) -> bool:
        return self.origin in TRUSTED_ORIGINS
