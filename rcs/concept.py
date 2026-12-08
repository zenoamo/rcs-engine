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


@dataclass(frozen=True)
class LatentConcept:
    """Abstract concept: internal structure, no human name required."""

    concept_id: str
    structure: tuple[str, ...]
    examples: tuple[tuple[str, ...], ...]
    exceptions: tuple[tuple[str, ...], ...] = ()
    history: tuple[str, ...] = ("discovered",)
    kind: KnowledgeKind = KnowledgeKind.HYPOTHESIS

    @property
    def confidence(self) -> float:
        total = len(self.examples) + len(self.exceptions)
        return len(self.examples) / (total + 1) if total else 0.0

    def applies_to(self, chain: tuple[str, ...]) -> bool:
        """A chain concept applies to same-length chains (structure)."""
        return len(chain) == len(self.structure) + 1

    def revise(
        self, chain: tuple[str, ...], *, applied: bool
    ) -> "LatentConcept":
        """Record novel data as example or exception; never force-fit."""
        if applied:
            return LatentConcept(
                self.concept_id, self.structure,
                (*self.examples, chain), self.exceptions,
                (*self.history, "supported_by_novel_data"),
            )
        return LatentConcept(
            self.concept_id, self.structure, self.examples,
            (*self.exceptions, chain),
            (*self.history, "exception_recorded"),
        )

    def quality(self) -> dict[str, float]:
        total = len(self.examples) + len(self.exceptions)
        return {
            "support": float(len(self.examples)),
            "exception_rate": (
                len(self.exceptions) / total if total else 0.0
            ),
            "confidence": self.confidence,
        }


def _form_concepts(self) -> tuple[LatentConcept, ...]:
    concepts = []
    for index, candidate in enumerate(self.discover()):
        if candidate.signature.startswith("chain:"):
            structure = tuple(
                candidate.signature.removeprefix("chain:").split(">")
            )
            concepts.append(
                LatentConcept(
                    concept_id=f"concept-{index}",
                    structure=structure,
                    examples=candidate.examples,
                )
            )
    return tuple(concepts)


def _concept_relationships(self, concepts):
    """Structural similarity / generalization between concepts."""
    relations = []
    for i, a in enumerate(concepts):
        for b in concepts[i + 1:]:
            if a.structure == b.structure:
                relations.append((a.concept_id, "similar_to", b.concept_id))
            elif len(a.structure) < len(b.structure):
                relations.append(
                    (a.concept_id, "generalizes", b.concept_id)
                )
    return tuple(relations)


ConceptDiscoveryEngine.form_concepts = _form_concepts
ConceptDiscoveryEngine.concept_relationships = _concept_relationships
