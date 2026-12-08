"""State transitions for the RCS Engine (Phase 3).

The Relation Engine (Phase 2) records how states relate; this module
records how states *change*. The two are independent: a relation
existing never implies a transition exists, and vice versa.

Observed transitions are facts. ``predict_next`` returns a model
prediction built from those facts, and the result type keeps the two
apart: candidates carry their supporting observation count, and a
state with no observations is reported as unpredictable rather than
filled in with an invented successor.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

Direction = Literal["outgoing", "incoming", "both"]


@dataclass(frozen=True)
class StateTransition:
    """One observed (or inferred) change from one state to another.

    ``condition`` is the operation or condition under which the change
    happened, as a free-form string; unknown conditions are accepted.
    Repeated identical transitions are separate observations and are
    counted separately.
    """

    before: str
    after: str
    condition: str | None = None
    observed_from: str | None = None
    confidence: float = 1.0
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    inferred: bool = False

    def __post_init__(self) -> None:
        if not self.before or not self.after:
            raise ValueError("Transition before/after must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class TransitionCandidate:
    """A possible next state, with the evidence behind it.

    ``probability`` is the empirical frequency among matching observed
    transitions; ``support`` is how many observations back it and
    ``mean_confidence`` their average recorded confidence. Count and
    confidence are kept separate on purpose.
    """

    state: str
    probability: float
    support: int
    mean_confidence: float
    transitions: tuple[StateTransition, ...]


@dataclass(frozen=True)
class PredictionResult:
    """Model prediction for the next state — not an observed fact."""

    source: str
    condition: str | None
    candidates: tuple[TransitionCandidate, ...]
    total_observations: int
    uncertainty: float
    note: str = (
        "Prediction from observed transitions only; "
        "it is not an observed fact."
    )

    @property
    def predictable(self) -> bool:
        """False when there is no observation to predict from."""
        return bool(self.candidates)


class TransitionEngine:
    """Records state transitions and predicts from their distribution."""

    def __init__(self) -> None:
        self._transitions: list[StateTransition] = []

    # -- registration ----------------------------------------------------
    def add_transition(
        self,
        before: str,
        after: str,
        condition: str | None = None,
        *,
        observed_from: str | None = None,
        confidence: float = 1.0,
        inferred: bool = False,
    ) -> StateTransition:
        """Record one transition observation."""
        transition = StateTransition(
            before=before,
            after=after,
            condition=condition,
            observed_from=observed_from,
            confidence=confidence,
            inferred=inferred,
        )
        self._transitions.append(transition)
        return transition

    # -- retrieval -------------------------------------------------------
    def get_transitions(
        self, state_id: str | None = None, *, direction: Direction = "both"
    ) -> tuple[StateTransition, ...]:
        """All transitions, or those touching ``state_id``."""
        if state_id is None:
            return tuple(self._transitions)
        if direction == "outgoing":
            return tuple(t for t in self._transitions if t.before == state_id)
        if direction == "incoming":
            return tuple(t for t in self._transitions if t.after == state_id)
        return tuple(
            t
            for t in self._transitions
            if t.before == state_id or t.after == state_id
        )

    def get_successors(
        self, state_id: str, *, condition: str | None = None
    ) -> tuple[str, ...]:
        """Distinct states observed after ``state_id``."""
        result: list[str] = []
        for transition in self._transitions:
            if transition.before != state_id:
                continue
            if condition is not None and transition.condition != condition:
                continue
            if transition.after not in result:
                result.append(transition.after)
        return tuple(result)

    def get_predecessors(
        self, state_id: str, *, condition: str | None = None
    ) -> tuple[str, ...]:
        """Distinct states observed before ``state_id``."""
        result: list[str] = []
        for transition in self._transitions:
            if transition.after != state_id:
                continue
            if condition is not None and transition.condition != condition:
                continue
            if transition.before not in result:
                result.append(transition.before)
        return tuple(result)

    # -- prediction ------------------------------------------------------
    def predict_next(
        self, state_id: str, condition: str | None = None
    ) -> PredictionResult:
        """Predict next-state candidates from observed transitions.

        Only transitions recorded as observations (``inferred=False``)
        count as evidence. With no matching observation the result is
        unpredictable; no successor is invented. Multiple successors
        are all returned as candidates, never collapsed to one.
        """
        matching = [
            t
            for t in self._transitions
            if t.before == state_id
            and not t.inferred
            and (condition is None or t.condition == condition)
        ]
        total = len(matching)
        if total == 0:
            return PredictionResult(
                source=state_id,
                condition=condition,
                candidates=(),
                total_observations=0,
                uncertainty=1.0,
                note="No observed transition; prediction not possible.",
            )

        grouped: dict[str, list[StateTransition]] = {}
        for transition in matching:
            grouped.setdefault(transition.after, []).append(transition)

        candidates = tuple(
            sorted(
                (
                    TransitionCandidate(
                        state=after,
                        probability=len(items) / total,
                        support=len(items),
                        mean_confidence=(
                            sum(t.confidence for t in items) / len(items)
                        ),
                        transitions=tuple(items),
                    )
                    for after, items in grouped.items()
                ),
                key=lambda c: (-c.probability, c.state),
            )
        )

        # Uncertainty combines outcome spread (entropy) with sample
        # size, so a handful of observations never reads as certainty.
        entropy = -sum(
            c.probability * math.log2(c.probability) for c in candidates
        )
        max_entropy = math.log2(len(candidates)) if len(candidates) > 1 else 1.0
        spread = entropy / max_entropy if len(candidates) > 1 else 0.0
        sample_uncertainty = 1.0 / (1.0 + total)
        uncertainty = min(1.0, 0.5 * spread + 0.5 * sample_uncertainty * 2)

        return PredictionResult(
            source=state_id,
            condition=condition,
            candidates=candidates,
            total_observations=total,
            uncertainty=uncertainty,
        )

    # -- path search -----------------------------------------------------
    def find_transition_path(
        self, start: str, goal: str, *, max_depth: int | None = None
    ) -> tuple[str, ...] | None:
        """Shortest chain of observed transitions from start to goal."""
        if start == goal:
            return (start,)
        queue: deque[tuple[str, ...]] = deque([(start,)])
        visited = {start}
        while queue:
            path = queue.popleft()
            if max_depth is not None and len(path) - 1 >= max_depth:
                continue
            for nxt in self.get_successors(path[-1]):
                if nxt in visited:
                    continue
                new_path = (*path, nxt)
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append(new_path)
        return None
