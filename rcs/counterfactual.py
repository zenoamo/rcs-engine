"""Counterfactuals: what the model predicts under changed conditions.

Results are marked COUNTERFACTUAL and kept distinct from anything
actually observed. With no observations under the hypothetical
condition, the answer is "unknown", not an invented outcome.
"""

from __future__ import annotations

from dataclasses import dataclass

from .probabilistic import DistributionEstimate, ProbabilisticEngine
from .provenance import KnowledgeKind


@dataclass(frozen=True)
class CounterfactualResult:
    source: str
    actual_condition: str | None
    hypothetical_condition: str | None
    distribution: DistributionEstimate
    kind: KnowledgeKind = KnowledgeKind.COUNTERFACTUAL
    note: str = (
        "Hypothetical outcome under a changed condition; "
        "not an observed result."
    )


class CounterfactualEngine:
    """Compare predicted outcomes across conditions."""

    def __init__(self, probabilistic: ProbabilisticEngine) -> None:
        self._probabilistic = probabilistic

    def what_if(
        self,
        source: str,
        *,
        actual_condition: str | None,
        hypothetical_condition: str | None,
    ) -> CounterfactualResult:
        distribution = self._probabilistic.estimate_distribution(
            source, hypothetical_condition
        )
        return CounterfactualResult(
            source=source,
            actual_condition=actual_condition,
            hypothetical_condition=hypothetical_condition,
            distribution=distribution,
        )
