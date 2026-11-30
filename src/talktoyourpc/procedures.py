import re
from datetime import date
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel

from talktoyourpc.config import get_settings
from talktoyourpc.task_graph import PlanStep

_FRONT = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


class ProcedureStatus(StrEnum):
    CANDIDATE = "candidate"
    TRUSTED = "trusted"
    RETIRED = "retired"


class Procedure(BaseModel):
    id: str
    name: str
    request: str
    status: ProcedureStatus = ProcedureStatus.CANDIDATE
    uses: int = 0
    successes: int = 0
    failures: int = 0
    failures_in_a_row: int = 0
    saved: str = ""
    steps: str = ""

    def catalog_line(self) -> str:
        used = f", used {self.uses} times" if self.uses else ""
        return f"{self.id}: {self.name} ({self.status}{used})"


class ProcedureBook:
    def __init__(self, folder: Path | None = None, max_failures: int | None = None):
        if folder is None:
            folder = get_settings().procedures_dir
        if max_failures is None:
            max_failures = get_settings().procedure_max_failures
        self.folder = folder
        self.max_failures = max_failures
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, request: str, steps: list[PlanStep]) -> Procedure:
        if not steps:
            raise ValueError("There are no finished steps to save.")
        written = "\n".join(
            f"{n}. [{step.agent}] {step.instruction}\n   Done when: {step.done_when}"
            for n, step in enumerate(steps, 1)
        )
        procedure = Procedure(
            id=f"P{self._next_number()}",
            name=" ".join(name.split()),
            request=request,
            saved=date.today().isoformat(),
            steps=written,
        )
        self._write(procedure)
        return procedure

    def get(self, procedure_id: str) -> Procedure | None:
        path = self.folder / f"{procedure_id.strip().upper()}.md"
        return self._read(path) if path.exists() else None

    def all(self) -> list[Procedure]:
        found = [self._read(path) for path in self.folder.glob("P*.md")]
        return sorted(found, key=lambda procedure: int(procedure.id[1:]))

    def catalog(self) -> str:
        """One line per procedure that can still be used."""
        usable = [p for p in self.all() if p.status != ProcedureStatus.RETIRED]
        return "\n".join(procedure.catalog_line() for procedure in usable)

    def record(self, procedure_id: str, worked: bool) -> Procedure | None:
        """A task that used the procedure finished: count it, and promote or retire it."""
        procedure = self.get(procedure_id)
        if procedure is None or procedure.status == ProcedureStatus.RETIRED:
            return procedure
        procedure.uses += 1
        if worked:
            procedure.successes += 1
            procedure.failures_in_a_row = 0
            procedure.status = ProcedureStatus.TRUSTED
        else:
            procedure.failures += 1
            procedure.failures_in_a_row += 1
            new = procedure.status == ProcedureStatus.CANDIDATE
            if new or procedure.failures_in_a_row >= self.max_failures:
                procedure.status = ProcedureStatus.RETIRED
        self._write(procedure)
        return procedure

    def _next_number(self) -> int:
        numbers = [
            int(path.stem[1:]) for path in self.folder.glob("P*.md") if path.stem[1:].isdigit()
        ]
        return max(numbers, default=0) + 1

    def _write(self, procedure: Procedure):
        front = yaml.safe_dump(
            procedure.model_dump(mode="json", exclude={"steps"}), sort_keys=False
        )
        text = f"---\n{front}---\n{procedure.steps}\n"
        (self.folder / f"{procedure.id}.md").write_text(text, encoding="utf-8")

    def _read(self, path: Path) -> Procedure:
        found = _FRONT.match(path.read_text(encoding="utf-8").replace("\r\n", "\n"))
        if not found:
            raise ValueError(f"{path.name} has no front matter between --- lines.")
        return Procedure(**yaml.safe_load(found[1]), steps=found[2].strip())
