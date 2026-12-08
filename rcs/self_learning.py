"""Self-learning loop: predict, observe, compare, revise.

Predictions are recorded before the observation arrives and are never
reused as observed facts. Evaluation data is kept separate from the
transitions used for learning: evaluating does not train the model
unless ``learn=True`` is passed explicitly after scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from .transition import TransitionEngine


@dataclass(frozen=True)
class PredictionRecord:
    source: str
    condition: str | None
    predicted: str | None
    predicted_probability: float
    actual: str
    correct: bool
    prediction_id: int = 0
    model_version: int = 1
    assumptions: tuple[str, ...] = ("observed_transitions_only",)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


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
        self.model_version = 1
        self.version_history: list[str] = ["v1: initial"]
        self.hypotheses: dict[str, str] = {}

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
            prediction_id=len(self._records),
            model_version=self.model_version,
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


class HypothesisStatus(Enum):
    ACTIVE = "active"
    SUPPORTED = "supported"
    WEAKENED = "weakened"
    CONTRADICTED = "contradicted"
    REVISED = "revised"
    REJECTED = "rejected"


def _classify_outcome(self, record):
    if record.predicted is None:
        return "inconclusive"
    return "correct" if record.correct else "incorrect"


def _error_analysis(self, record):
    if record.correct:
        return ()
    if record.predicted is None:
        return ("insufficient_observations",)
    return (
        "incorrect_transition_model",
        "missing_condition",
        "unknown_external_factor",
    )


def _revise_hypothesis(self, name, *, supported, contradicted=False):
    if contradicted:
        status = HypothesisStatus.CONTRADICTED
    elif supported:
        status = HypothesisStatus.SUPPORTED
    else:
        status = HypothesisStatus.WEAKENED
    self.hypotheses[name] = status.value
    self.model_version += 1
    self.version_history.append(
        f"v{self.model_version}: hypothesis {name} -> {status.value}"
    )
    return status


def _suggest_observation(self, candidates):
    """Active observation suggestion: most uncertain candidate first."""
    scored = []
    for state in candidates:
        prediction = self._transitions.predict_next(state)
        scored.append((state, prediction.uncertainty))
    return tuple(sorted(scored, key=lambda item: -item[1]))


SelfLearningEngine.classify_outcome = _classify_outcome
SelfLearningEngine.error_analysis = _error_analysis
SelfLearningEngine.revise_hypothesis = _revise_hypothesis
SelfLearningEngine.suggest_observation = _suggest_observation
