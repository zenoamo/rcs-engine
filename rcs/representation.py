"""Representation learning from observed structure (no neural net).

Each state gets a small structural feature vector — degrees, relation
type counts, transition counts — discovered from observations rather
than predefined semantics. Similarity is cosine similarity over those
vectors, so structurally alike states end up close.
"""

from __future__ import annotations

import math
from collections import Counter

from .relation import RelationEngine
from .transition import TransitionEngine


class RepresentationEngine:
    """Structural feature vectors and similarity for states."""

    def __init__(
        self,
        relations: RelationEngine,
        transitions: TransitionEngine,
    ) -> None:
        self._relations = relations
        self._transitions = transitions

    def vector(self, state_id: str) -> dict[str, float]:
        features: Counter[str] = Counter()
        for relation in self._relations.all():
            if relation.source == state_id:
                features["rel_out"] += 1
                features[f"rel_out:{relation.relation_type}"] += 1
            if relation.target == state_id:
                features["rel_in"] += 1
                features[f"rel_in:{relation.relation_type}"] += 1
        for transition in self._transitions.get_transitions():
            if transition.before == state_id:
                features["trans_out"] += 1
            if transition.after == state_id:
                features["trans_in"] += 1
        return dict(features)

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity of structural vectors, in [0, 1]."""
        va, vb = self.vector(a), self.vector(b)
        if not va or not vb:
            return 0.0
        dot = sum(va[key] * vb.get(key, 0.0) for key in va)
        norm_a = math.sqrt(sum(v * v for v in va.values()))
        norm_b = math.sqrt(sum(v * v for v in vb.values()))
        return dot / (norm_a * norm_b)

    def most_similar(
        self, state_id: str, candidates: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        scored = [
            (candidate, self.similarity(state_id, candidate))
            for candidate in candidates
            if candidate != state_id
        ]
        return tuple(sorted(scored, key=lambda item: -item[1]))
