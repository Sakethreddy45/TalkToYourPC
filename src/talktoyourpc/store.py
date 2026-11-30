import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from talktoyourpc.records import (
    ActionStatus,
    Artifact,
    JournalEntry,
    Origin,
    Risk,
    Target,
    TargetKind,
    Task,
    TaskStatus,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session TEXT NOT NULL,
    request TEXT NOT NULL,
    status TEXT NOT NULL,
    board_line TEXT NOT NULL DEFAULT '',
    procedure_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS targets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    handle TEXT NOT NULL,
    app TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    owner_task INTEGER REFERENCES tasks(id),
    UNIQUE (kind, handle)
);

CREATE TABLE IF NOT EXISTS inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    instruction TEXT NOT NULL,
    created_at TEXT NOT NULL,
    read_at TEXT
);

CREATE TABLE IF NOT EXISTS journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    step INTEGER NOT NULL,
    tool TEXT NOT NULL,
    args TEXT NOT NULL,
    risk TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    kind TEXT NOT NULL,
    value TEXT,
    path TEXT,
    source_step INTEGER NOT NULL,
    origin TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (task_id, name, version)
);
"""

# A crash can leave an action half done. These are the entries to check before resuming.
UNSETTLED = (ActionStatus.INTENDED, ActionStatus.DONE, ActionStatus.UNKNOWN)


def _now() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        # WAL lets the panel read while a task writes; foreign keys catch rows for unknown tasks.
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(SCHEMA)

    def close(self):
        self.connection.close()

    def _one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self.connection.execute(sql, params).fetchone()

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.connection.execute(sql, params).fetchall()

    def _write(self, sql: str, params: tuple = ()) -> int:
        with self.connection:
            return self.connection.execute(sql, params).lastrowid

    # Tasks

    def create_task(self, session: str, request: str, procedure_id: str | None = None) -> Task:
        now = _now()
        task_id = self._write(
            "INSERT INTO tasks (session, request, status, procedure_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session, request, TaskStatus.PLANNING, procedure_id, now, now),
        )
        return self.get_task(task_id)

    def get_task(self, task_id: int) -> Task | None:
        row = self._one("SELECT * FROM tasks WHERE id = ?", (task_id,))
        return Task(**row) if row else None

    def set_task_status(self, task_id: int, status: TaskStatus):
        self._write(
            "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?", (status, _now(), task_id)
        )

    def set_board_line(self, task_id: int, line: str):
        self._write(
            "UPDATE tasks SET board_line = ?, updated_at = ? WHERE id = ?", (line, _now(), task_id)
        )

    def live_tasks(self) -> list[Task]:
        rows = self._all("SELECT * FROM tasks WHERE status != ? ORDER BY id", (TaskStatus.CLOSED,))
        return [Task(**row) for row in rows]

    # Targets

    def add_target(self, kind: TargetKind, handle: str, app: str, title: str = "") -> Target:
        target_id = self._write(
            "INSERT INTO targets (kind, handle, app, title) VALUES (?, ?, ?, ?)",
            (kind, handle, app, title),
        )
        return self.get_target(target_id)

    def get_target(self, target_id: int) -> Target | None:
        row = self._one("SELECT * FROM targets WHERE id = ?", (target_id,))
        return Target(**row) if row else None

    def find_target(self, kind: TargetKind, handle: str) -> Target | None:
        row = self._one("SELECT * FROM targets WHERE kind = ? AND handle = ?", (kind, handle))
        return Target(**row) if row else None

    def all_targets(self) -> list[Target]:
        return [Target(**row) for row in self._all("SELECT * FROM targets ORDER BY id")]

    def set_target_owner(self, target_id: int, task_id: int | None):
        self._write("UPDATE targets SET owner_task = ? WHERE id = ?", (task_id, target_id))

    def set_target_title(self, target_id: int, title: str):
        self._write("UPDATE targets SET title = ? WHERE id = ?", (title, target_id))

    def targets_owned_by(self, task_id: int) -> list[Target]:
        rows = self._all("SELECT * FROM targets WHERE owner_task = ? ORDER BY id", (task_id,))
        return [Target(**row) for row in rows]

    def remove_target(self, target_id: int):
        self._write("DELETE FROM targets WHERE id = ?", (target_id,))

    # Inbox: instructions for a task, read at its next step boundary

    def push_instruction(self, task_id: int, instruction: str):
        self._write(
            "INSERT INTO inbox (task_id, instruction, created_at) VALUES (?, ?, ?)",
            (task_id, instruction, _now()),
        )

    def take_instructions(self, task_id: int) -> list[str]:
        rows = self._all(
            "SELECT id, instruction FROM inbox WHERE task_id = ? AND read_at IS NULL ORDER BY id",
            (task_id,),
        )
        if rows:
            with self.connection:
                self.connection.executemany(
                    "UPDATE inbox SET read_at = ? WHERE id = ?",
                    [(_now(), row["id"]) for row in rows],
                )
        return [row["instruction"] for row in rows]

    # Journal: every action is written before it runs, then updated with what happened

    def record_action(
        self, task_id: int, step: int, tool: str, args: dict[str, Any], risk: Risk
    ) -> JournalEntry:
        now = _now()
        entry_id = self._write(
            "INSERT INTO journal (task_id, step, tool, args, risk, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (task_id, step, tool, json.dumps(args), risk, ActionStatus.INTENDED, now, now),
        )
        return self.get_action(entry_id)

    def get_action(self, entry_id: int) -> JournalEntry | None:
        row = self._one("SELECT * FROM journal WHERE id = ?", (entry_id,))
        return self._journal_entry(row) if row else None

    def update_action(self, entry_id: int, status: ActionStatus, result: str | None = None):
        self._write(
            "UPDATE journal SET status = ?, result = COALESCE(?, result), updated_at = ? "
            "WHERE id = ?",
            (status, result, _now(), entry_id),
        )

    def unsettled_actions(self, task_id: int) -> list[JournalEntry]:
        rows = self._all(
            "SELECT * FROM journal WHERE task_id = ? AND status IN (?, ?, ?) ORDER BY id",
            (task_id, *UNSETTLED),
        )
        return [self._journal_entry(row) for row in rows]

    def step_actions(self, task_id: int, step: int) -> list[JournalEntry]:
        rows = self._all(
            "SELECT * FROM journal WHERE task_id = ? AND step = ? ORDER BY id", (task_id, step)
        )
        return [self._journal_entry(row) for row in rows]

    @staticmethod
    def _journal_entry(row: sqlite3.Row) -> JournalEntry:
        return JournalEntry(**{**dict(row), "args": json.loads(row["args"])})

    # Artifacts: never updated in place, each save is a new version

    def save_artifact(
        self,
        task_id: int,
        name: str,
        kind: str,
        source_step: int,
        origin: Origin,
        value: Any = None,
        path: str | None = None,
    ) -> Artifact:
        with self.connection:
            next_version = self.connection.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM artifacts "
                "WHERE task_id = ? AND name = ?",
                (task_id, name),
            ).fetchone()[0]
            artifact_id = self.connection.execute(
                "INSERT INTO artifacts "
                "(task_id, name, version, kind, value, path, source_step, origin, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    task_id,
                    name,
                    next_version,
                    kind,
                    None if value is None else json.dumps(value),
                    path,
                    source_step,
                    origin,
                    _now(),
                ),
            ).lastrowid
        return self._artifact(self._one("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)))

    def latest_artifact(self, task_id: int, name: str) -> Artifact | None:
        row = self._one(
            "SELECT * FROM artifacts WHERE task_id = ? AND name = ? ORDER BY version DESC LIMIT 1",
            (task_id, name),
        )
        return self._artifact(row) if row else None

    def artifacts_for(self, task_id: int) -> list[Artifact]:
        rows = self._all("SELECT * FROM artifacts WHERE task_id = ? ORDER BY id", (task_id,))
        return [self._artifact(row) for row in rows]

    @staticmethod
    def _artifact(row: sqlite3.Row) -> Artifact:
        value = None if row["value"] is None else json.loads(row["value"])
        return Artifact(**{**dict(row), "value": value})
