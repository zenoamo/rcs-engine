"""Relations and observations for the RCS Engine (Phase 1).

A relation records that two states were observed together in some way.
It deliberately does **not** claim causation: ``relation_type`` defaults
to ``"related_to"`` and any stronger interpretation is left to later
phases (probabilistic / causal modelling) with explicit evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class Relation:
    """A directed, typed link between two state ids."""

    source: str
    target: str
    relation_type: str = "related_to"
    confidence: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source or not self.target:
            raise ValueError("Relation source and target must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class Observation:
    """One recorded observation: the evidence behind a relation."""

    id: int
    relation: Relation


class RelationEngine:
    """Stores relations and the observations that support them."""

    def __init__(self) -> None:
        self._relations: dict[tuple[str, str, str], Relation] = {}
        self._observations: list[Observation] = []

    def add(self, relation: Relation) -> Observation:
        """Add (or replace) a relation and record it as an observation."""
        key = (relation.source, relation.target, relation.relation_type)
        self._relations[key] = relation
        observation = Observation(id=len(self._observations), relation=relation)
        self._observations.append(observation)
        return observation

    def update(
        self,
        source: str,
        target: str,
        relation_type: str = "related_to",
        *,
        confidence: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Relation:
        """Change an existing relation's confidence and/or metadata."""
        key = (source, target, relation_type)
        old = self._relations.get(key)
        if old is None:
            raise KeyError(f"No relation {source!r} -> {target!r} ({relation_type})")
        new = Relation(
            source=source,
            target=target,
            relation_type=relation_type,
            confidence=old.confidence if confidence is None else confidence,
            metadata={**old.metadata, **(metadata or {})},
        )
        self._relations[key] = new
        return new

    def remove(
        self, source: str, target: str, relation_type: str = "related_to"
    ) -> bool:
        """Remove a relation. Observations are kept as historical evidence."""
        return self._relations.pop((source, target, relation_type), None) is not None

    def outgoing(self, state_id: str) -> tuple[Relation, ...]:
        """Relations leaving ``state_id``."""
        return tuple(r for r in self._relations.values() if r.source == state_id)

    def incoming(self, state_id: str) -> tuple[Relation, ...]:
        """Relations entering ``state_id`` (its observed predecessors)."""
        return tuple(r for r in self._relations.values() if r.target == state_id)

    def all(self) -> tuple[Relation, ...]:
        return tuple(self._relations.values())

    def observations(self) -> tuple[Observation, ...]:
        return tuple(self._observations)
