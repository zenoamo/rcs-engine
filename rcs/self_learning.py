"""Self-learning loop: predict, observe, compare, revise.

Predictions are recorded before the observation arrives and are never
reused as observed facts. Evaluation data is kept separate from the
transitions used for learning: evaluating does not train the model
unless ``learn=True`` is passed explicitly after scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

from .transition import TransitionEngine


@dataclass(frozen=True)
class PredictionRecord:
    source: str
    condition: str | None
    predicted: str | None
    predicted_probability: float
    actual: str
    correct: bool


@dataclass(frozen=True)
class EvaluationReport:
    total: int
    accuracy: float
    mean_predicted_probability: float
    calibration_error: float


class SelfLearningEngine:
    """Predict-observe-compare loop over a TransitionEngine."""

    def __init__(self, transitions: TransitionEngine) -> None:
        self._transitions = transitions
        self._records: list[PredictionRecord] = []

    def observe_and_evaluate(
        self,
        before: str,
        after: str,
        condition: str | None = None,
        *,
        learn: bool = True,
    ) -> PredictionRecord:
        """Score the current prediction, then optionally learn from it."""
        prediction = self._transitions.predict_next(before, condition)
        if prediction.candidates:
            top = prediction.candidates[0]
            predicted, probability = top.state, top.probability
        else:
            predicted, probability = None, 0.0
        record = PredictionRecord(
            source=before,
            condition=condition,
            predicted=predicted,
            predicted_probability=probability,
            actual=after,
            correct=predicted == after,
        )
        self._records.append(record)
        if learn:
            self._transitions.add_transition(before, after, condition)
        return record

    def evaluate(self) -> EvaluationReport:
        total = len(self._records)
        if total == 0:
            return EvaluationReport(0, 0.0, 0.0, 0.0)
        accuracy = sum(r.correct for r in self._records) / total
        mean_probability = (
            sum(r.predicted_probability for r in self._records) / total
        )
        return EvaluationReport(
            total=total,
            accuracy=accuracy,
            mean_predicted_probability=mean_probability,
            calibration_error=abs(mean_probability - accuracy),
        )

    def records(self) -> tuple[PredictionRecord, ...]:
        return tuple(self._records)
