"""Rule change mid-episode: can the engine abandon its old rules?

Phase 1 rule: push cycles A->B->C->D->A, pull reverses.
Phase 2 rule (unannounced): push and pull swap meanings.
Incremental learning keeps voting with old observations; the
reconstructor should detect the collapse, discard the old system,
and recover.
"""

from __future__ import annotations

import random

from rcs.reconstruction import RuleReconstructor

ORDER = ("A", "B", "C", "D")


def step(state: str, condition: str, swapped: bool) -> str:
    index = ORDER.index(state)
    forward = (condition == "push") != swapped
    return ORDER[(index + 1) % 4] if forward else ORDER[(index - 1) % 4]


def run(steps_per_phase: int = 80, seed: int = 42) -> dict:
    rng = random.Random(seed)
    conditions = [rng.choice(("push", "pull")) for _ in range(steps_per_phase * 2)]
    results = {}
    for name, reconstructor in (
        ("with_reconstruction", RuleReconstructor()),
        ("without_reconstruction", RuleReconstructor(collapse_threshold=-1.0)),
    ):
        state = "A"
        correct = []
        for i, condition in enumerate(conditions):
            actual = step(state, condition, swapped=i >= steps_per_phase)
            correct.append(reconstructor.observe(state, actual, condition))
            state = actual
        results[name] = {
            "phase1_accuracy": sum(correct[:steps_per_phase]) / steps_per_phase,
            "phase2_accuracy": sum(correct[steps_per_phase:]) / steps_per_phase,
            "phase2_late_accuracy": sum(correct[-40:]) / 40,
            "reconstructions": len(
                [e for e in reconstructor.events if e.adopted]
            ),
            "generation": reconstructor.generation,
        }
    return results


def main() -> None:
    for name, result in run().items():
        print(name, result)


if __name__ == "__main__":
    main()
