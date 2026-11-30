import json
import re
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from talktoyourpc.config import get_settings

_SECRETS = [
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),  # card numbers
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # social security numbers
    re.compile(
        r"\b(password|passcode|passwd|pin|cvv|cvc|security code|one[- ]time code|otp|"
        r"api key|secret|token|recovery code)\b",
        re.IGNORECASE,
    ),
]


class SecretRefused(ValueError):
    """The fact looks like a secret, which is never written to memory."""


class Fact(BaseModel):
    id: str
    text: str
    saved: str


class FactBook:
    def __init__(self, path: Path | None = None, in_context: int | None = None):
        if path is None:
            path = get_settings().facts_file
        if in_context is None:
            in_context = get_settings().facts_in_context
        self.path = path
        self.in_context = in_context
        self.facts: list[Fact] = self._load()

    def remember(self, text: str) -> Fact:
        text = " ".join(text.split())
        if not text:
            raise ValueError("There is nothing to remember.")
        if any(pattern.search(text) for pattern in _SECRETS):
            raise SecretRefused("That looks like a secret. Secrets are never saved to memory.")
        same = next((fact for fact in self.facts if fact.text.lower() == text.lower()), None)
        if same:
            return same
        fact = Fact(id=f"F{self._next_number()}", text=text, saved=date.today().isoformat())
        self.facts.append(fact)
        self._save()
        return fact

    def forget(self, fact_id: str) -> bool:
        kept = [fact for fact in self.facts if fact.id.upper() != fact_id.strip().upper()]
        forgot = len(kept) < len(self.facts)
        self.facts = kept
        self._save()
        return forgot

    def search(self, query: str, limit: int = 5) -> list[Fact]:
        """Facts sharing the most words with the query, best first."""
        wanted = _words(query)
        scored = [(len(wanted & _words(fact.text)), fact) for fact in self.facts]
        return [fact for score, fact in sorted(scored, key=lambda pair: -pair[0]) if score][:limit]

    def for_context(self) -> str:
        recent = self.facts[-self.in_context :] if self.in_context else []
        return "\n".join(f"{fact.id}: {fact.text}" for fact in recent)

    def _next_number(self) -> int:
        return max((int(fact.id[1:]) for fact in self.facts), default=0) + 1

    def _load(self) -> list[Fact]:
        if not self.path.exists():
            return []
        return [Fact(**item) for item in json.loads(self.path.read_text(encoding="utf-8"))]

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [fact.model_dump() for fact in self.facts]
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 2}
