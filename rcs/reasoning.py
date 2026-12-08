"""Deep reasoning upgrades.

- Beam search over reasoning paths with scoring
- Self-consistency: multiple paths vote on the answer
- Hypothesis ranking by fit minus complexity (MDL spirit)
- Counterfactual check: would the conclusion survive a change?
"""

from __future__ import annotations

from collections import Counter


def beam_search(start, expand, score, beam_width: int = 5,
                depth: int = 5):
    """Keep the best partial paths at each depth."""
    beam = [(score(start), (start,))]
    for _ in range(depth):
        candidates = []
        for _, path in beam:
            for nxt in expand(path[-1]):
                new_path = path + (nxt,)
                candidates.append((score(new_path), new_path))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = candidates[:beam_width]
    return beam[0][1] if beam else (start,)


def self_consistency(answers: list) -> tuple[object, float]:
    """Majority vote with agreement ratio as confidence."""
    if not answers:
        return None, 0.0
    answer, count = Counter(answers).most_common(1)[0]
    return answer, count / len(answers)


def rank_hypotheses(hypotheses: list[dict]) -> list[dict]:
    """Rank by fit penalized by complexity."""
    return sorted(
        hypotheses,
        key=lambda h: h["fit"] - 0.1 * h["complexity"],
        reverse=True,
    )


def counterfactual_robust(conclusion, changed_inputs: list) -> float:
    """Fraction of changed inputs keeping the same conclusion."""
    if not changed_inputs:
        return 0.0
    base = conclusion(changed_inputs[0])
    same = sum(conclusion(x) == base for x in changed_inputs)
    return same / len(changed_inputs)
