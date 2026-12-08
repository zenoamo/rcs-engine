"""Concept discovery from structure, without human-given names.

Concepts start as internal structural signatures: chain patterns,
branching (one-to-many), merging (many-to-one) and cycles found in
relations and transitions. A candidate carries its examples and a
support-based score; new observations can strengthen or weaken it.
No language meaning is attached.
"""

from __future__ import annotations

from dataclasses import dataclass

from .provenance import KnowledgeKind
from .relation import RelationEngine
from .transition import TransitionEngine


@dataclass(frozen=True)
class ConceptCandidate:
    signature: str
    examples: tuple[tuple[str, ...], ...]
    score: float
    kind: KnowledgeKind = KnowledgeKind.HYPOTHESIS

    @property
    def support(self) -> int:
        return len(self.examples)


class ConceptDiscoveryEngine:
    """Extract abstract structural concept candidates."""

    def __init__(
        self,
        relations: RelationEngine,
        transitions: TransitionEngine,
    ) -> None:
        self._relations = relations
        self._transitions = transitions

    def discover(self) -> tuple[ConceptCandidate, ...]:
        candidates: list[ConceptCandidate] = []

        for pattern in self._relations.detect_common_patterns():
            candidates.append(
                ConceptCandidate(
                    signature="chain:" + ">".join(pattern.relation_types),
                    examples=pattern.examples,
                    score=pattern.support / (pattern.support + 1),
                )
            )

        outgoing: dict[str, set[str]] = {}
        incoming: dict[str, set[str]] = {}
        for transition in self._transitions.get_transitions():
            if transition.inferred:
                continue
            outgoing.setdefault(transition.before, set()).add(
                transition.after
            )
            incoming.setdefault(transition.after, set()).add(
                transition.before
            )

        branching = tuple(
            (state, *sorted(targets))
            for state, targets in sorted(outgoing.items())
            if len(targets) >= 2
        )
        if branching:
            candidates.append(
                ConceptCandidate(
                    signature="branching:one-to-many",
                    examples=branching,
                    score=len(branching) / (len(branching) + 1),
                )
            )

        merging = tuple(
            (*sorted(sources), state)
            for state, sources in sorted(incoming.items())
            if len(sources) >= 2
        )
        if merging:
            candidates.append(
                ConceptCandidate(
                    signature="merging:many-to-one",
                    examples=merging,
                    score=len(merging) / (len(merging) + 1),
                )
            )

        cycles = tuple(
            (state, state)
            for state, targets in sorted(outgoing.items())
            if any(state in outgoing.get(target, set()) for target in targets)
        )
        if cycles:
            candidates.append(
                ConceptCandidate(
                    signature="cycle:return",
                    examples=cycles,
                    score=len(cycles) / (len(cycles) + 1),
                )
            )

        return tuple(
            sorted(candidates, key=lambda c: (-c.score, c.signature))
        )
