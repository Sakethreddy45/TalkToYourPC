import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from talktoyourpc.config import get_settings
from talktoyourpc.records import Risk

# Risk in order from harmless to serious, so two risks can be compared.
RISK_ORDER = [Risk.READ, Risk.REVERSIBLE, Risk.CHANGE, Risk.COMMIT, Risk.DESTRUCTIVE]


class Policy(BaseModel):
    needs_approval: set[Risk]
    default_risk: Risk
    blocked: set[str] = set()
    commit_word_tools: set[str] = set()
    commit_words: list[str] = []
    described_by: dict[str, str] = {}
    confirm_twice: set[Risk] = set()
    ask_before: set[str] = set()
    ask_if_exists: dict[str, str] = {}
    tools: dict[str, Risk] = {}

    @classmethod
    def load(cls, path: Path | None = None) -> "Policy":
        path = path or get_settings().policy_file
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def risk_of(self, tool: str, args: dict[str, Any]) -> Risk:
        risk = self.tools.get(tool, self.default_risk)
        if tool not in self.commit_word_tools:
            return risk
        mentioned = json.dumps(args).lower()
        below_commit = RISK_ORDER.index(risk) < RISK_ORDER.index(Risk.COMMIT)
        if below_commit and any(word in mentioned for word in self.commit_words):
            return Risk.COMMIT
        return risk

    def is_blocked(self, tool: str) -> bool:
        return tool in self.blocked

    def needs_you(self, tool: str, args: dict[str, Any], risk: Risk) -> bool:
        """Whether this action waits for your yes. Changing or moving a file you already have
        does; creating a new one does not."""
        if risk in self.needs_approval or tool in self.ask_before:
            return True
        field = self.ask_if_exists.get(tool)
        return bool(field and args.get(field) and Path(str(args[field])).expanduser().exists())
