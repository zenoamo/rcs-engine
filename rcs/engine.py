"""RCS Engine facade (Phase 1).

Phase 1 scope: register observations, identify states, store and update
relations, retrieve data, and explore relation paths backward from a
goal. A found path is *structural evidence only* — it does not prove a
causal relationship. That distinction is carried in ``BackwardResult``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .relation import Observation, Relation, RelationEngine
from .state import State, StateEngine


@dataclass(frozen=True)
class BackwardResult:
    """Result of backward path exploration from a goal state.

    ``paths`` are observed relation paths ending at ``target``.
    ``causal_claim`` is always ``False`` in Phase 1: path existence and
    causal proof are different things.
    """

    target: str
    paths: tuple[tuple[str, ...], ...]
    evidence: tuple[Observation, ...]
    causal_claim: bool = False
    note: str = (
        "Paths show observed relational structure only; "
        "they do not prove causation."
    )


class RCSEngine:
    """Relational Causal Space Engine — Phase 1 minimal core."""

    def __init__(self) -> None:
        self.states = StateEngine()
        self.relations = RelationEngine()

    # -- observation -----------------------------------------------------
    def observe(
        self,
        source: str,
        target: str,
        relation_type: str = "related_to",
        *,
        confidence: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> Observation:
        """Observe a relation between two states, registering both."""
        self.states.register(source)
        self.states.register(target)
        relation = Relation(
            source=source,
            target=target,
            relation_type=relation_type,
            confidence=confidence,
            metadata=dict(metadata or {}),
        )
        return self.relations.add(relation)

    def add_state(
        self, state_id: str, features: Mapping[str, Any] | None = None
    ) -> State:
        """Register a state (optionally with observed features)."""
        return self.states.register(state_id, features)

    def update_relation(
        self,
        source: str,
        target: str,
        relation_type: str = "related_to",
        *,
        confidence: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Relation:
        """Change an existing relation after the fact."""
        return self.relations.update(
            source,
            target,
            relation_type,
            confidence=confidence,
            metadata=metadata,
        )

    # -- retrieval -------------------------------------------------------
    def get_state(self, state_id: str) -> State | None:
        return self.states.get(state_id)

    def predecessors(self, state_id: str) -> tuple[str, ...]:
        """Observed immediate predecessors of a state."""
        return tuple(r.source for r in self.relations.incoming(state_id))

    def successors(self, state_id: str) -> tuple[str, ...]:
        """Observed immediate successors of a state."""
        return tuple(r.target for r in self.relations.outgoing(state_id))

    # -- backward exploration --------------------------------------------
    def solve_backward(
        self, target: str, *, max_depth: int | None = None
    ) -> BackwardResult:
        """Explore observed paths that end at ``target``.

        Returns maximal simple paths (no repeated states) ending at the
        target, found by walking relations in reverse. Cycles are cut by
        the no-repeat rule. This is path exploration, not causal proof.
        """
        if target not in self.states:
            return BackwardResult(target=target, paths=(), evidence=())

        paths: list[tuple[str, ...]] = []

        def walk(current: str, suffix: tuple[str, ...]) -> None:
            if max_depth is not None and len(suffix) > max_depth:
                return
            preds = [p for p in self.predecessors(current) if p not in suffix]
            if not preds:
                if len(suffix) > 1:
                    paths.append(suffix)
                return
            for pred in preds:
                walk(pred, (pred, *suffix))

        walk(target, (target,))

        used = {
            (path[i], path[i + 1])
            for path in paths
            for i in range(len(path) - 1)
        }
        evidence = tuple(
            obs
            for obs in self.relations.observations()
            if (obs.relation.source, obs.relation.target) in used
        )
        return BackwardResult(
            target=target, paths=tuple(paths), evidence=evidence
        )
