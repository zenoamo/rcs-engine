"""Thicker language layer: grammar induction, compositional
semantics, dialogue state, and intention inference.

No pretrained model: word categories and patterns are induced
from observed sentences paired with structured meanings.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field


@dataclass
class DialogueEngine:
    # word -> role counts (subject/action/object/question...)
    roles: dict[str, Counter] = field(
        default_factory=lambda: defaultdict(Counter)
    )
    patterns: Counter = field(default_factory=Counter)
    facts: set[tuple[str, str, str]] = field(default_factory=set)
    history: list[str] = field(default_factory=list)
    last_subject: str | None = None

    def learn_sentence(self, tokens: list[str],
                       meaning: tuple[str, str, str]) -> None:
        """Observe a sentence with its (subject, action, object)."""
        subject, action, obj = meaning
        for token, role in zip(tokens, ("subject", "action", "object")):
            self.roles[token][role] += 1
        self.patterns[tuple(self.role_of(t) or "?" for t in tokens)] += 1
        self.facts.add(meaning)

    def role_of(self, token: str) -> str | None:
        counter = self.roles.get(token)
        return counter.most_common(1)[0][0] if counter else None

    def parse(self, tokens: list[str]) -> tuple[str, str, str] | None:
        """Compose meaning from induced roles; pronouns resolve
        against dialogue state."""
        parts: dict[str, str] = {}
        for token in tokens:
            if token in ("it", "that", "それ"):
                if self.last_subject:
                    parts.setdefault("subject", self.last_subject)
                continue
            role = self.role_of(token)
            if role:
                parts[role] = token
        if len(parts) == 3:
            meaning = (parts["subject"], parts["action"], parts["object"])
            self.last_subject = meaning[0]
            return meaning
        return None

    def generate(self, meaning: tuple[str, str, str]) -> str:
        return " ".join(meaning)

    def answer(self, tokens: list[str]) -> str:
        """Answer a who/what question from stored facts."""
        self.history.append(" ".join(tokens))
        known = [t for t in tokens if self.role_of(t)]
        for fact in self.facts:
            if all(k in fact for k in known) and known:
                missing = [f for f in fact if f not in known]
                if missing:
                    return missing[0]
        return "unknown"

    def intention(self, tokens: list[str]) -> str:
        text = " ".join(tokens)
        if any(w in text for w in ("?", "か", "who", "what", "なぜ")):
            return "question"
        if any(w in text for w in ("please", "して", "ください")):
            return "request"
        return "statement"
