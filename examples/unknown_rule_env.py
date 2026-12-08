"""Autonomous learning test in an environment with a hidden rule.

The environment has a rule the engine is never told: under condition
"push" states cycle A->B->C->D->A, under "pull" they cycle in
reverse. The engine only receives observations, predicts before each
observation, and learns from the difference. Accuracy should rise
from chance/unknown to perfect on this deterministic rule, while
provenance keeps predictions separate from observations.
"""

from __future__ import annotations

import random

from rcs.engine import RCSEngine
from rcs.provenance import KnowledgeKind


class HiddenRuleEnvironment:
    """Deterministic hidden rule, unknown to the engine."""

    _ORDER = ("A", "B", "C", "D")

    def step(self, state: str, condition: str) -> str:
        index = self._ORDER.index(state)
        if condition == "push":
            return self._ORDER[(index + 1) % len(self._ORDER)]
        if condition == "pull":
            return self._ORDER[(index - 1) % len(self._ORDER)]
        return state


def run_episode(steps: int = 80, seed: int = 42) -> dict[str, object]:
    env = HiddenRuleEnvironment()
    engine = RCSEngine()
    rng = random.Random(seed)
    state = "A"
    records = []
    for _ in range(steps):
        condition = rng.choice(("push", "pull"))
        actual = env.step(state, condition)
        record = engine.self_learning.observe_and_evaluate(
            state, actual, condition
        )
        engine.provenance.record(
            KnowledgeKind.OBSERVED,
            f"{state}->{actual}",
            source="hidden_rule_env",
        )
        records.append(record)
        state = actual

    half = steps // 2
    first = sum(r.correct for r in records[:half]) / half
    second = sum(r.correct for r in records[half:]) / (steps - half)

    # Held-out check: every state/condition combination, no learning.
    held_out_correct = 0
    held_out_total = 0
    for start in ("A", "B", "C", "D"):
        for condition in ("push", "pull"):
            prediction = engine.predict_next(start, condition)
            held_out_total += 1
            if (
                prediction.candidates
                and prediction.candidates[0].state
                == env.step(start, condition)
            ):
                held_out_correct += 1

    return {
        "first_half_accuracy": first,
        "second_half_accuracy": second,
        "held_out_accuracy": held_out_correct / held_out_total,
        "evaluation": engine.self_learning.evaluate(),
        "concepts": engine.concepts.discover(),
    }


def main() -> None:
    result = run_episode()
    print(f"first half accuracy:  {result['first_half_accuracy']:.2f}")
    print(f"second half accuracy: {result['second_half_accuracy']:.2f}")
    print(f"held-out accuracy:    {result['held_out_accuracy']:.2f}")
    print(f"evaluation: {result['evaluation']}")


if __name__ == "__main__":
    main()
