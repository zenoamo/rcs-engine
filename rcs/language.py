"""Language interface: structure from text, without borrowed knowledge.

Token co-occurrence is observed from supplied text only. Unknown
words get a context profile from their neighbours; nothing here uses
an external language model's knowledge, and anything derived is
inference over the observed corpus, not world knowledge.
"""

from __future__ import annotations

import re
from collections import Counter

_TOKEN = re.compile(r"[A-Za-z]+|[぀-ヿ一-鿿]")


def tokenize(text: str) -> tuple[str, ...]:
    """Simple multilingual tokenisation: words, or single CJK chars."""
    return tuple(token.lower() for token in _TOKEN.findall(text))


class LanguageInterface:
    """Co-occurrence structure learned from observed text."""

    def __init__(self) -> None:
        self._contexts: dict[str, Counter[str]] = {}
        self._seen: Counter[str] = Counter()

    def observe_text(self, text: str) -> tuple[str, ...]:
        tokens = tokenize(text)
        for index, token in enumerate(tokens):
            self._seen[token] += 1
            context = self._contexts.setdefault(token, Counter())
            if index > 0:
                context[tokens[index - 1]] += 1
            if index + 1 < len(tokens):
                context[tokens[index + 1]] += 1
        return tokens

    def known(self, token: str) -> bool:
        return token.lower() in self._seen

    def context_profile(self, token: str) -> dict[str, int]:
        """Neighbour counts for a token, known or newly encountered."""
        return dict(self._contexts.get(token.lower(), Counter()))

    def similar_tokens(self, token: str) -> tuple[tuple[str, int], ...]:
        """Tokens sharing context neighbours with ``token``."""
        profile = self._contexts.get(token.lower(), Counter())
        scored = []
        for other, context in self._contexts.items():
            if other == token.lower():
                continue
            overlap = sum(
                min(count, context.get(neighbour, 0))
                for neighbour, count in profile.items()
            )
            if overlap:
                scored.append((other, overlap))
        return tuple(sorted(scored, key=lambda item: -item[1]))
