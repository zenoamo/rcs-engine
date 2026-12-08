"""Probabilistic reasoning over observed transitions.

Transition probabilities are estimated with a Dirichlet prior
(Bayesian smoothing), so a handful of observations never yields
certainty and unseen successors keep a small, explicit probability
mass instead of being treated as impossible or invented as facts.
Observation count, recorded confidence and estimated probability are
reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .transition import TransitionEngine


@dataclass(frozen=True)
class ProbabilityEstimate:
    state: str
    probability: float
    support: int
    mean_confidence: float
    empirical_probability: float = 0.0


@dataclass(frozen=True)
class DistributionEstimate:
    source: str
    condition: str | None
    estimates: tuple[ProbabilityEstimate, ...]
    total_observations: int
    unknown_probability: float
    uncertainty: float
    uncertainty_kinds: tuple[str, ...] = ()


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
                        empirical_probability=(
                            len(confidences) / total if total else 0.0
                        ),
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
            uncertainty_kinds=self._uncertainty_kinds(
                state_id, condition, total, grouped
            ),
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


    def _uncertainty_kinds(self, state_id, condition, total, grouped):
        kinds = []
        if total == 0:
            kinds.append("unobserved_condition" if condition else "unknown_outcome")
            kinds.append("observation_shortage")
        elif total < 5:
            kinds.append("observation_shortage")
        if len(grouped) > 1:
            kinds.append("multiple_plausible_hypotheses")
        kinds.append("unknown_outcomes")
        return tuple(kinds)

    def multi_step_probability(self, path, condition=None):
        """Path probability under explicit Markov assumption.

        The product of step probabilities is only valid if each step
        depends solely on the current state (Markov / conditional
        independence); that assumption is returned with the result.
        """
        probability = 1.0
        for before, after in zip(path, path[1:]):
            probability *= self.conditional_probability(
                before, after, condition
            )
        return {
            "path": tuple(path),
            "probability": probability,
            "assumptions": ("markov", "conditional_independence"),
        }

    def backward_probability(self, predecessor, goal, *, prior=None):
        """P(predecessor | goal) via Bayes, only if a prior is given.

        Without a prior over predecessors the reverse probability is
        not fabricated: probability is None and support is returned.
        """
        support = sum(
            1
            for t in self._transitions.get_transitions()
            if t.before == predecessor and t.after == goal and not t.inferred
        )
        if prior is None:
            return {
                "predecessor": predecessor,
                "goal": goal,
                "probability": None,
                "support": support,
                "note": "No prior supplied; reverse probability not asserted.",
            }
        numerator = self.conditional_probability(predecessor, goal) * prior.get(
            predecessor, 0.0
        )
        denominator = sum(
            self.conditional_probability(candidate, goal) * weight
            for candidate, weight in prior.items()
        )
        return {
            "predecessor": predecessor,
            "goal": goal,
            "probability": numerator / denominator if denominator else None,
            "support": support,
            "note": "Bayes with supplied prior.",
        }
