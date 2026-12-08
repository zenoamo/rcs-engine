"""Handle unknown words by context similarity and analogy.

An unknown term is placed by the company it keeps: contexts are
compared with known terms, and the nearest known category is
offered as a hypothesis, never as a fact.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict


class UnknownWordHandler:
    def __init__(self) -> None:
        self.contexts: dict[str, Counter] = defaultdict(Counter)
        self.categories: dict[str, str] = {}

    def observe(self, word: str, context: list[str],
                category: str | None = None) -> None:
        for token in context:
            if token != word:
                self.contexts[word][token] += 1
        if category:
            self.categories[word] = category

    def _similarity(self, a: Counter, b: Counter) -> float:
        keys = set(a) | set(b)
        if not keys:
            return 0.0
        dot = sum(a[k] * b[k] for k in keys)
        norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(
            sum(v * v for v in b.values())
        )
        return dot / norm if norm else 0.0

    def infer(self, word: str) -> tuple[str, float, str] | None:
        """Return (hypothesized category, confidence, nearest word)."""
        if word not in self.contexts:
            return None
        best = None
        for known, category in self.categories.items():
            if known == word:
                continue
            score = self._similarity(
                self.contexts[word], self.contexts[known]
            )
            if best is None or score > best[1]:
                best = (category, score, known)
        return best
