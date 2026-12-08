"""Autonomous research loop over the other engines.

Observation -> Representation -> Pattern Discovery -> Concept
Formation -> World Model -> Prediction -> Comparison -> Revision.
Each stage records provenance, so what was observed, inferred,
predicted or merely hypothesised stays distinguishable.
"""

from __future__ import annotations

from dataclasses import dataclass

from .concept import ConceptCandidate, ConceptDiscoveryEngine
from .provenance import KnowledgeKind, ProvenanceLog
from .self_learning import EvaluationReport, SelfLearningEngine
from .transition import TransitionEngine


@dataclass(frozen=True)
class ResearchCycleReport:
    concepts: tuple[ConceptCandidate, ...]
    evaluation: EvaluationReport
    provenance_counts: dict[str, int]


class ResearchLoop:
    """One pass of the autonomous understanding cycle."""

    def __init__(
        self,
        transitions: TransitionEngine,
        concepts: ConceptDiscoveryEngine,
        self_learning: SelfLearningEngine,
        provenance: ProvenanceLog,
    ) -> None:
        self._transitions = transitions
        self._concepts = concepts
        self._self_learning = self_learning
        self._provenance = provenance

    def observe_transition(
        self, before: str, after: str, condition: str | None = None
    ) -> None:
        """Observe, predict-first, compare, then learn (revision)."""
        record = self._self_learning.observe_and_evaluate(
            before, after, condition
        )
        self._provenance.record(
            KnowledgeKind.OBSERVED,
            f"{before}->{after}",
            source="research_loop",
        )
        if record.predicted is not None:
            self._provenance.record(
                KnowledgeKind.PREDICTED,
                f"{before}->{record.predicted}",
                source="research_loop",
                confidence=record.predicted_probability,
            )

    def run_cycle(self) -> ResearchCycleReport:
        concepts = self._concepts.discover()
        for concept in concepts:
            self._provenance.record(
                KnowledgeKind.HYPOTHESIS,
                concept.signature,
                source="concept_discovery",
                confidence=concept.score,
            )
        counts = {
            kind.value: len(self._provenance.by_kind(kind))
            for kind in KnowledgeKind
        }
        return ResearchCycleReport(
            concepts=concepts,
            evaluation=self._self_learning.evaluate(),
            provenance_counts=counts,
        )


def _unified_cycle(self, before, after, condition=None):
    """Phase 6-9 unified cycle for one new observation.

    Predict first, compare with the observation, learn, then report
    concepts and evaluation. Prediction never counts as observation.
    """
    self.observe_transition(before, after, condition)
    return self.run_cycle()


ResearchLoop.unified_cycle = _unified_cycle
