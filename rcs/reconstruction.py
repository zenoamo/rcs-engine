"""Rule reconstruction: discard an old rule system for a new one.

Incremental learning cannot escape a rule change: old observations
outvote new ones for a long time. This module watches recent
prediction accuracy; when it collapses, it rebuilds the model from
recent observations only, compares old vs new on the recent window,
and adopts the new rule system only if it actually explains recent
data better. The discarded system is recorded, not silently lost.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ReconstructionEvent:
    at_observation: int
    recent_accuracy_before: float
    old_model_recent_accuracy: float
    new_model_recent_accuracy: float
    adopted: bool
    discarded_observations: int


@dataclass
class RuleReconstructor:
    window: int = 20
    collapse_threshold: float = 0.5
    min_observations: int = 30

    _counts: dict = field(default_factory=lambda: defaultdict(Counter))
    _history: list[tuple[str, str | None, str]] = field(
        default_factory=list
    )
    _recent_correct: list[bool] = field(default_factory=list)
    events: list[ReconstructionEvent] = field(default_factory=list)
    generation: int = 1

    def predict(self, before: str, condition: str | None = None) -> str | None:
        counter = self._counts.get((before, condition))
        if not counter:
            return None
        return counter.most_common(1)[0][0]

    @staticmethod
    def _accuracy(counts: dict, rows: list) -> float:
        if not rows:
            return 0.0
        correct = 0
        for before, condition, after in rows:
            counter = counts.get((before, condition))
            if counter and counter.most_common(1)[0][0] == after:
                correct += 1
        return correct / len(rows)

    def observe(
        self, before: str, after: str, condition: str | None = None
    ) -> bool:
        """Predict, score, learn; reconstruct if accuracy collapsed."""
        predicted = self.predict(before, condition)
        correct = predicted == after
        self._history.append((before, condition, after))
        self._recent_correct.append(correct)
        self._counts[(before, condition)][after] += 1
        self._maybe_reconstruct()
        return correct

    def _maybe_reconstruct(self) -> None:
        if len(self._history) < self.min_observations:
            return
        recent = self._recent_correct[-self.window :]
        if len(recent) < self.window:
            return
        recent_accuracy = sum(recent) / len(recent)
        if recent_accuracy >= self.collapse_threshold:
            return

        recent_rows = self._history[-self.window :]
        new_counts: dict = defaultdict(Counter)
        for before, condition, after in recent_rows:
            new_counts[(before, condition)][after] += 1

        old_acc = self._accuracy(self._counts, recent_rows)
        new_acc = self._accuracy(new_counts, recent_rows)
        adopted = new_acc > old_acc
        self.events.append(
            ReconstructionEvent(
                at_observation=len(self._history),
                recent_accuracy_before=recent_accuracy,
                old_model_recent_accuracy=old_acc,
                new_model_recent_accuracy=new_acc,
                adopted=adopted,
                discarded_observations=(
                    len(self._history) - self.window if adopted else 0
                ),
            )
        )
        if adopted:
            # Discard the old rule system entirely; keep only the
            # recent window as the seed of the new one.
            self._counts = new_counts
            self._history = list(recent_rows)
            self._recent_correct = [True] * len(recent_rows)
            self.generation += 1
