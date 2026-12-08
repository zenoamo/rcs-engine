"""Probabilistic reasoning over observed transitions.

Transition probabilities are estimated with a Dirichlet prior
(Bayesian smoothing), so a handful of observations never yields
certainty and unseen successors keep a small, explicit probability
mass instead of being treated as impossible or invented as facts.
Observation count, recorded confidence and estimated probability are
reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass

from .transition import TransitionEngine


@dataclass(frozen=True)
class ProbabilityEstimate:
    state: str
    probability: float
    support: int
    mean_confidence: float


@dataclass(frozen=True)
class DistributionEstimate:
    source: str
    condition: str | None
    estimates: tuple[ProbabilityEstimate, ...]
    total_observations: int
    unknown_probability: float
    uncertainty: float


class ProbabilisticEngine:
    """Dirichlet-smoothed transition probability estimation."""

    def __init__(
        self, transitions: TransitionEngine, *, prior: float = 1.0
    ) -> None:
        if prior <= 0:
            raise ValueError("prior must be positive")
        self._transitions = transitions
        self._prior = prior

    def estimate_distribution(
        self, state_id: str, condition: str | None = None
    ) -> DistributionEstimate:
        matching = [
            t
            for t in self._transitions.get_transitions()
            if t.before == state_id
            and not t.inferred
            and (condition is None or t.condition == condition)
        ]
        total = len(matching)
        grouped: dict[str, list[float]] = {}
        for transition in matching:
            grouped.setdefault(transition.after, []).append(
                transition.confidence
            )
        # One extra pseudo-category represents "some unseen successor".
        denominator = total + self._prior * (len(grouped) + 1)
        estimates = tuple(
            sorted(
                (
                    ProbabilityEstimate(
                        state=after,
                        probability=(len(confidences) + self._prior)
                        / denominator,
                        support=len(confidences),
                        mean_confidence=sum(confidences) / len(confidences),
                    )
                    for after, confidences in grouped.items()
                ),
                key=lambda e: (-e.probability, e.state),
            )
        )
        return DistributionEstimate(
            source=state_id,
            condition=condition,
            estimates=estimates,
            total_observations=total,
            unknown_probability=self._prior / denominator,
            uncertainty=1.0 / (1.0 + total),
        )

    def conditional_probability(
        self, before: str, after: str, condition: str | None = None
    ) -> float:
        """Smoothed P(after | before, condition) from observations."""
        distribution = self.estimate_distribution(before, condition)
        for estimate in distribution.estimates:
            if estimate.state == after:
                return estimate.probability
        return distribution.unknown_probability
