"""Relations and observations for the RCS Engine (Phase 2).

A relation records that two states were observed together in some way.
It deliberately does **not** claim causation: ``relation_type`` defaults
to ``"related_to"``, unknown relation types are accepted as plain
strings, and any stronger interpretation is left to later phases
(probabilistic / causal modelling) with explicit evidence.

Phase 2 adds relation chaining (paths), neighbour lookup, and common
chain-pattern detection. A path existing does not mean its start
directly causes its end.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Mapping

Direction = Literal["outgoing", "incoming", "both"]


@dataclass(frozen=True)
class Relation:
    """A directed, typed link between two state ids.

    ``observed_from`` names where the observation came from (a sensor, a
    dataset, a person, ...). ``inferred`` marks relations produced by
    inference rather than direct observation, so the two are never
    silently mixed.
    """

    source: str
    target: str
    relation_type: str = "related_to"
    confidence: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    observed_from: str | None = None
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    inferred: bool = False

    def __post_init__(self) -> None:
        if not self.source or not self.target:
            raise ValueError("Relation source and target must be non-empty")
        if not self.relation_type:
            raise ValueError("relation_type must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class Observation:
    """One recorded observation: the evidence behind a relation."""

    id: int
    relation: Relation


@dataclass(frozen=True)
class RelationPattern:
    """A chain structure shared by several disjoint examples.

    ``relation_types`` is the abstract structure (e.g. two ``related_to``
    links in a row); ``examples`` are concrete state paths exhibiting
    it. No human-language meaning is attached at this stage.
    """

    relation_types: tuple[str, ...]
    examples: tuple[tuple[str, ...], ...]

    @property
    def length(self) -> int:
        """Number of states in the chain."""
        return len(self.relation_types) + 1

    @property
    def support(self) -> int:
        """Number of disjoint examples found."""
        return len(self.examples)


class RelationEngine:
    """Stores relations and the observations that support them."""

    def __init__(self) -> None:
        self._relations: dict[tuple[str, str, str], Relation] = {}
        self._observations: list[Observation] = []

    # -- registration ----------------------------------------------------
    def add(self, relation: Relation) -> Observation:
        """Add (or replace) a relation and record it as an observation."""
        key = (relation.source, relation.target, relation.relation_type)
        self._relations[key] = relation
        observation = Observation(id=len(self._observations), relation=relation)
        self._observations.append(observation)
        return observation

    def add_relation(
        self,
        source: str,
        target: str,
        relation_type: str = "related_to",
        *,
        confidence: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
        observed_from: str | None = None,
        inferred: bool = False,
    ) -> Relation:
        """Register a relation. Unknown relation types are accepted."""
        relation = Relation(
            source=source,
            target=target,
            relation_type=relation_type,
            confidence=confidence,
            metadata=dict(metadata or {}),
            observed_from=observed_from,
            inferred=inferred,
        )
        self.add(relation)
        return relation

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
            observed_from=old.observed_from,
            created_at=old.created_at,
            inferred=old.inferred,
        )
        self._relations[key] = new
        return new

    def remove(
        self, source: str, target: str, relation_type: str = "related_to"
    ) -> bool:
        """Remove a relation. Observations are kept as historical evidence."""
        return self._relations.pop((source, target, relation_type), None) is not None

    # -- retrieval -------------------------------------------------------
    def outgoing(self, state_id: str) -> tuple[Relation, ...]:
        """Relations leaving ``state_id``."""
        return tuple(r for r in self._relations.values() if r.source == state_id)

    def incoming(self, state_id: str) -> tuple[Relation, ...]:
        """Relations entering ``state_id`` (its observed predecessors)."""
        return tuple(r for r in self._relations.values() if r.target == state_id)

    def get_relations(
        self, state_id: str | None = None, *, direction: Direction = "both"
    ) -> tuple[Relation, ...]:
        """All relations, or those touching ``state_id`` in ``direction``."""
        if state_id is None:
            return self.all()
        if direction == "outgoing":
            return self.outgoing(state_id)
        if direction == "incoming":
            return self.incoming(state_id)
        return tuple(
            r
            for r in self._relations.values()
            if r.source == state_id or r.target == state_id
        )

    def get_neighbors(
        self, state_id: str, *, direction: Direction = "both"
    ) -> tuple[str, ...]:
        """State ids adjacent to ``state_id``, in registration order."""
        neighbors: list[str] = []
        for relation in self.get_relations(state_id, direction=direction):
            other = (
                relation.target if relation.source == state_id else relation.source
            )
            if other not in neighbors:
                neighbors.append(other)
        return tuple(neighbors)

    def all(self) -> tuple[Relation, ...]:
        return tuple(self._relations.values())

    def observations(self) -> tuple[Observation, ...]:
        return tuple(self._observations)

    # -- chaining --------------------------------------------------------
    def find_path(
        self, start: str, goal: str, *, max_depth: int | None = None
    ) -> tuple[str, ...] | None:
        """Shortest observed path from ``start`` to ``goal``, if any.

        Breadth-first search over directed relations. ``None`` means no
        observed chain connects them — nothing is invented.
        """
        if start == goal:
            return (start,)
        queue: deque[tuple[str, ...]] = deque([(start,)])
        visited = {start}
        while queue:
            path = queue.popleft()
            if max_depth is not None and len(path) - 1 >= max_depth:
                continue
            for relation in self.outgoing(path[-1]):
                nxt = relation.target
                if nxt in visited:
                    continue
                new_path = (*path, nxt)
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append(new_path)
        return None

    def find_all_paths(
        self, start: str, goal: str, *, max_depth: int | None = None
    ) -> tuple[tuple[str, ...], ...]:
        """All simple paths from ``start`` to ``goal``.

        States never repeat within a path, so cycles cannot loop.
        """
        paths: list[tuple[str, ...]] = []

        def walk(path: tuple[str, ...]) -> None:
            if path[-1] == goal:
                if len(path) > 1:
                    paths.append(path)
                return
            if max_depth is not None and len(path) - 1 >= max_depth:
                return
            for relation in self.outgoing(path[-1]):
                if relation.target not in path:
                    walk((*path, relation.target))

        walk((start,))
        return tuple(paths)

    # -- pattern detection -----------------------------------------------
    def detect_common_patterns(
        self, *, path_length: int = 3, min_support: int = 2
    ) -> tuple[RelationPattern, ...]:
        """Find chain structures shared by disjoint examples.

        Enumerates simple paths of ``path_length`` states, groups them
        by their sequence of relation types, and keeps groups with at
        least ``min_support`` node-disjoint examples. Overlapping
        sub-paths of one long chain therefore do not count as a
        "common" pattern by themselves.
        """
        if path_length < 2:
            raise ValueError("path_length must be at least 2")

        groups: dict[tuple[str, ...], list[tuple[str, ...]]] = {}

        def walk(path: tuple[str, ...], types: tuple[str, ...]) -> None:
            if len(path) == path_length:
                groups.setdefault(types, []).append(path)
                return
            for relation in self.outgoing(path[-1]):
                if relation.target not in path:
                    walk(
                        (*path, relation.target),
                        (*types, relation.relation_type),
                    )

        starts = {r.source for r in self._relations.values()}
        for start in sorted(starts):
            walk((start,), ())

        patterns: list[RelationPattern] = []
        for types, examples in groups.items():
            disjoint: list[tuple[str, ...]] = []
            used: set[str] = set()
            for example in examples:
                if used.isdisjoint(example):
                    disjoint.append(example)
                    used.update(example)
            if len(disjoint) >= min_support:
                patterns.append(
                    RelationPattern(
                        relation_types=types, examples=tuple(disjoint)
                    )
                )
        return tuple(patterns)
