import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)


if os.environ.get("OPENAI_BASE_URL") == "":
    del os.environ["OPENAI_BASE_URL"]


class MissingSetting(RuntimeError):
    """A required setting is missing from the environment."""


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise MissingSetting(f"{name} is not set. Add it to your .env file (see .env.example).")
    return value


def _optional(name: str, default: str | None = None) -> str | None:
    return os.getenv(name, "").strip() or default


# Folders the file tools may touch, separated by ";" on Windows (":" elsewhere).
DEFAULT_FOLDERS = os.pathsep.join(["~/Documents", "~/Desktop", "~/Downloads"])


def _folders(value: str) -> list[Path]:
    return [Path(part).expanduser() for part in value.split(os.pathsep) if part.strip()]


@dataclass(frozen=True)
class AgentModel:
    """Which model an agent runs on, and how hard it thinks (None means the model's default)."""

    role: str
    name: str
    reasoning_effort: str | None


def _agent_model(agent: str) -> AgentModel:
    return AgentModel(
        role=agent.lower(),
        name=_required(f"{agent}_MODEL"),
        reasoning_effort=_optional(f"{agent}_REASONING_EFFORT"),
    )


@dataclass(frozen=True)
class Settings:
    coordinator: AgentModel
    planner: AgentModel
    task_agent: AgentModel
    evaluator: AgentModel
    research: AgentModel
    replan_reasoning_effort: str | None
    openai_base_url: str | None
    model_timeout: float
    model_max_retries: int
    log_dir: Path
    state_db: Path
    checkpoint_db: Path
    lease_seconds: float
    lease_wait_seconds: float
    max_step_attempts: int
    max_replans: int
    graph_recursion_limit: int
    journal_result_chars: int
    coordinator_recursion_limit: int
    policy_file: Path
    approval_timeout: float
    mcp_servers_file: Path
    allowed_folders: list[Path]
    agent_max_tool_calls: int
    agent_keep_observations: int
    agent_observation_chars: int
    evidence_chars: int
    research_recursion_limit: int
    facts_file: Path
    facts_in_context: int
    procedures_dir: Path
    procedure_max_failures: int
    context_soft_tokens: int
    context_hard_tokens: int
    compaction_keep_turns: int


@lru_cache
def get_settings() -> Settings:
    """Read the settings once; every module asks for them here instead of reading os.environ."""
    return Settings(
        coordinator=_agent_model("COORDINATOR"),
        planner=_agent_model("PLANNER"),
        task_agent=_agent_model("TASK_AGENT"),
        evaluator=_agent_model("EVALUATOR"),
        research=_agent_model("RESEARCH"),
        replan_reasoning_effort=_optional("REPLAN_REASONING_EFFORT"),
        openai_base_url=_optional("OPENAI_BASE_URL"),
        model_timeout=float(_optional("MODEL_TIMEOUT_SECONDS", "60")),
        model_max_retries=int(_optional("MODEL_MAX_RETRIES", "2")),
        log_dir=Path(_optional("LOG_DIR", "logs")),
        state_db=Path(_optional("STATE_DB", "data/state.sqlite")),
        checkpoint_db=Path(_optional("CHECKPOINT_DB", "data/checkpoints.sqlite")),
        lease_seconds=float(_optional("LEASE_SECONDS", "30")),
        lease_wait_seconds=float(_optional("LEASE_WAIT_SECONDS", "10")),
        max_step_attempts=int(_optional("MAX_STEP_ATTEMPTS", "2")),
        max_replans=int(_optional("MAX_REPLANS", "1")),
        graph_recursion_limit=int(_optional("GRAPH_RECURSION_LIMIT", "200")),
        journal_result_chars=int(_optional("JOURNAL_RESULT_CHARS", "1000")),
        coordinator_recursion_limit=int(_optional("COORDINATOR_RECURSION_LIMIT", "12")),
        policy_file=Path(_optional("POLICY_FILE", "policy.yaml")),
        approval_timeout=float(_optional("APPROVAL_TIMEOUT_SECONDS", "300")),
        mcp_servers_file=Path(_optional("MCP_SERVERS_FILE", "mcp_servers.yaml")),
        allowed_folders=_folders(_optional("ALLOWED_FOLDERS", DEFAULT_FOLDERS)),
        agent_max_tool_calls=int(_optional("AGENT_MAX_TOOL_CALLS", "25")),
        agent_keep_observations=int(_optional("AGENT_KEEP_OBSERVATIONS", "2")),
        agent_observation_chars=int(_optional("AGENT_OBSERVATION_CHARS", "1500")),
        evidence_chars=int(_optional("EVIDENCE_CHARS", "12000")),
        research_recursion_limit=int(_optional("RESEARCH_RECURSION_LIMIT", "10")),
        facts_file=Path(_optional("FACTS_FILE", "data/facts.json")),
        facts_in_context=int(_optional("FACTS_IN_CONTEXT", "40")),
        procedures_dir=Path(_optional("PROCEDURES_DIR", "data/procedures")),
        procedure_max_failures=int(_optional("PROCEDURE_MAX_FAILURES", "2")),
        context_soft_tokens=int(_optional("CONTEXT_SOFT_TOKENS", "60000")),
        context_hard_tokens=int(_optional("CONTEXT_HARD_TOKENS", "150000")),
        compaction_keep_turns=int(_optional("COMPACTION_KEEP_TURNS", "6")),
    )
