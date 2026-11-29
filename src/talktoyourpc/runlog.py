import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from talktoyourpc.config import get_settings

AGENT_TAG = "agent:"


class RunLog:
    def __init__(self, session_id: str | None = None, directory: Path | None = None):
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.directory = directory or get_settings().log_dir / "runs"
        self.directory.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self.directory / f"{datetime.now():%Y-%m-%d}.jsonl"

    def write(self, event: str, thread_id: str | None = None, **data: Any) -> None:
        record = {
            "time": datetime.now().isoformat(timespec="milliseconds"),
            "session": self.session_id,
            "thread": thread_id,
            "event": event,
            **data,
        }
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, default=str) + "\n")

    @contextmanager
    def timed(self, event: str, thread_id: str | None = None, **data: Any):
        """Log how long a block took, and its error if it failed.

        The block can add fields to the yielded dict, such as a short summary of the result.
        """
        details = dict(data)
        started = time.perf_counter()
        try:
            yield details
        except Exception as error:
            details["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            details["seconds"] = round(time.perf_counter() - started, 3)
            self.write(event, thread_id, **details)


def read_events(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _agent_from(tags: list[str] | None) -> str:
    for tag in tags or []:
        if tag.startswith(AGENT_TAG):
            return tag.removeprefix(AGENT_TAG)
    return "unknown"


class ModelCallLogger(BaseCallbackHandler):
    """Logs every model call: which agent made it, the model, tokens in, cached and out, seconds.

    Passed in a call's config, LangChain hands it to every model call made inside that call,
    including the ones deep inside a LangGraph graph.
    """

    def __init__(self, run_log: RunLog, thread_id: str | None = None):
        self.run_log = run_log
        self.thread_id = thread_id
        self._started: dict[UUID, tuple[float, str]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, tags=None, **kwargs):
        self._started[run_id] = (time.perf_counter(), _agent_from(tags))

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs):
        started, agent = self._started.pop(run_id, (time.perf_counter(), "unknown"))
        message = response.generations[0][0].message
        usage = message.usage_metadata or {}
        self.run_log.write(
            "model_call",
            self.thread_id,
            agent=agent,
            model=message.response_metadata.get("model_name"),
            input_tokens=usage.get("input_tokens", 0),
            cached_tokens=usage.get("input_token_details", {}).get("cache_read", 0),
            output_tokens=usage.get("output_tokens", 0),
            seconds=round(time.perf_counter() - started, 3),
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs):
        started, agent = self._started.pop(run_id, (time.perf_counter(), "unknown"))
        self.run_log.write(
            "model_error",
            self.thread_id,
            agent=agent,
            error=f"{type(error).__name__}: {error}",
            seconds=round(time.perf_counter() - started, 3),
        )
