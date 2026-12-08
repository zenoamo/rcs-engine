"""Confidence calibration: temperature scaling and ECE.

Overconfidence (mean confidence well above accuracy) is measured
with expected calibration error and corrected with temperature
scaling fitted on validation data only. Temperature scaling divides
scores by T > 1 to soften probabilities; it never changes the
argmax, so accuracy is unchanged while confidence becomes honest.
"""

from __future__ import annotations

import math


def softmax(scores: dict[int, float], temperature: float = 1.0) -> dict[int, float]:
    scaled = {k: v / temperature for k, v in scores.items()}
    peak = max(scaled.values())
    weights = {k: math.exp(v - peak) for k, v in scaled.items()}
    total = sum(weights.values())
    return {k: w / total for k, w in weights.items()}


def expected_calibration_error(
    confidences: list[float], correct: list[bool], bins: int = 10
) -> float:
    if not confidences:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [
            (c, ok)
            for c, ok in zip(confidences, correct)
            if lo <= c < hi or (b == bins - 1 and c == 1.0)
        ]
        if not members:
            continue
        mean_conf = sum(c for c, _ in members) / len(members)
        mean_acc = sum(ok for _, ok in members) / len(members)
        ece += len(members) / len(confidences) * abs(mean_conf - mean_acc)
    return ece


def fit_temperature(
    scored_rows: list[tuple[dict[int, float], int]],
    candidates: tuple[float, ...] = (
        0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0,
    ),
) -> float:
    """Pick T minimising negative log-likelihood on validation rows."""
    best_t, best_nll = 1.0, math.inf
    for temperature in candidates:
        nll = 0.0
        for scores, label in scored_rows:
            probs = softmax(scores, temperature)
            nll -= math.log(max(probs.get(label, 1e-12), 1e-12))
        if nll < best_nll:
            best_t, best_nll = temperature, nll
    return best_t
