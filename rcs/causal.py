"""Causal hypothesis candidates — never causal conclusions.

Observed transitions and relations can *suggest* causal hypotheses,
but correlation and temporal order do not prove causation. Every
hypothesis here is marked unidentified unless intervention data is
supplied, possible confounders are listed, and observation is kept
distinct from intervention.
"""

from __future__ import annotations

from dataclasses import dataclass

from .provenance import KnowledgeKind
from .relation import RelationEngine
from .transition import TransitionEngine


@dataclass(frozen=True)
class CausalHypothesis:
    cause: str
    effect: str
    support: int
    possible_confounders: tuple[str, ...]
    identifiable: bool
    contradicting: int = 0
    confidence: float = 0.0
    alternative_explanations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ("temporal_order_only",)
    kind: KnowledgeKind = KnowledgeKind.HYPOTHESIS
    note: str = (
        "Hypothesis from observed transitions only; correlation and "
        "temporal order do not prove causation."
    )


class CausalDiscoveryEngine:
    """Generate and compare causal hypothesis candidates."""

    def __init__(
        self,
        transitions: TransitionEngine,
        relations: RelationEngine,
    ) -> None:
        self._transitions = transitions
        self._relations = relations
        self._interventions: set[tuple[str, str]] = set()

    def record_intervention(self, cause: str, effect: str) -> None:
        """Record that an actual intervention was performed.

        Only intervention evidence can make a hypothesis identifiable;
        passive observation cannot.
        """
        self._interventions.add((cause, effect))

    def hypotheses(self) -> tuple[CausalHypothesis, ...]:
        counts: dict[tuple[str, str], int] = {}
        for transition in self._transitions.get_transitions():
            if transition.inferred:
                continue
            key = (transition.before, transition.after)
            counts[key] = counts.get(key, 0) + 1

        # A state related to both sides is a possible confounder.
        related: dict[str, set[str]] = {}
        for relation in self._relations.all():
            related.setdefault(relation.source, set()).add(relation.target)
            related.setdefault(relation.target, set()).add(relation.source)

        result = []
        for (cause, effect), support in sorted(counts.items()):
            confounders = tuple(
                sorted(
                    (related.get(cause, set()) & related.get(effect, set()))
                    - {cause, effect}
                )
            )
            contradicting = sum(
                count
                for (c, e), count in counts.items()
                if c == cause and e != effect
            )
            alternatives = tuple(
                f"common_cause:{name}" for name in confounders
            ) + ("reverse_direction", "coincidence")
            result.append(
                CausalHypothesis(
                    cause=cause,
                    effect=effect,
                    support=support,
                    possible_confounders=confounders,
                    identifiable=(cause, effect) in self._interventions,
                    contradicting=contradicting,
                    confidence=support / (support + contradicting + 1),
                    alternative_explanations=alternatives,
                )
            )
        return tuple(result)


@dataclass(frozen=True)
class StructuralCausalModel:
    """SCM sketch: causal graph edges plus per-variable mechanisms.

    Structure and mechanism are kept separate; mechanisms are
    descriptions of how a variable is generated, not proof.
    """

    edges: tuple[tuple[str, str], ...]
    mechanisms: dict[str, str]


def _scm(self) -> StructuralCausalModel:
    hypotheses = self.hypotheses()
    return StructuralCausalModel(
        edges=tuple((h.cause, h.effect) for h in hypotheses),
        mechanisms={
            h.effect: f"hypothesised function of {h.cause} and noise"
            for h in hypotheses
        },
    )


def _intervention_prediction(self, cause, effect):
    """Predict under intervention, distinct from observation."""
    identifiable = (cause, effect) in self._interventions
    return {
        "cause": cause,
        "effect": effect,
        "kind": "intervention",
        "identifiable": identifiable,
        "note": (
            "Intervention prediction; not an observational forecast."
            if identifiable
            else "Not identifiable from observations alone."
        ),
    }


CausalDiscoveryEngine.scm = _scm
CausalDiscoveryEngine.intervention_prediction = _intervention_prediction
