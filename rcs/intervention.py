"""Active intervention: design experiments that separate hypotheses.

Each hypothesis predicts an outcome per candidate intervention.
The best experiment is the one whose predicted outcomes disagree
most across hypotheses (maximum expected information gain proxy).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Experiment:
    intervention: str
    disagreement: float
    predictions: dict[str, str]


class InterventionPlanner:
    def plan(
        self, hypotheses: dict[str, dict[str, str]]
    ) -> Experiment | None:
        """hypotheses: name -> {intervention: predicted_outcome}."""
        interventions = sorted(
            {i for preds in hypotheses.values() for i in preds}
        )
        best: Experiment | None = None
        for intervention in interventions:
            predictions = {
                name: preds[intervention]
                for name, preds in hypotheses.items()
                if intervention in preds
            }
            pairs = list(combinations(predictions.values(), 2))
            disagreement = (
                sum(a != b for a, b in pairs) / len(pairs) if pairs else 0.0
            )
            if best is None or disagreement > best.disagreement:
                best = Experiment(intervention, disagreement, predictions)
        return best

    @staticmethod
    def eliminate(
        hypotheses: dict[str, dict[str, str]],
        intervention: str,
        observed_outcome: str,
    ) -> tuple[str, ...]:
        """Hypotheses surviving an intervention result."""
        return tuple(
            name
            for name, preds in hypotheses.items()
            if preds.get(intervention) == observed_outcome
        )
