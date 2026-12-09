"""Separate three claims that are often conflated as 'singularity'.

1. Invention speed rises: useful-invention events per generation increase.
2. Inventions facilitate later inventions: module-derived offspring succeed
   more often than non-module offspring, and the module condition beats its
   ablation on later improvement.
3. Improvement keeps accelerating: the improvement rate itself has a
   sustained positive second derivative, not merely a positive slope.

These are different statements.  A system can satisfy any one without the
others, especially because capability scores are bounded and saturate.
"""

from __future__ import annotations

from statistics import mean
from typing import Dict, Iterable, List, Sequence

from rcs.modular_invention import simulate


def _slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = mean(xs), mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0


def _quadratic_coefficient(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares coefficient of x^2 (half the fitted acceleration)."""
    if len(xs) < 3:
        return 0.0
    # Normal equations for y = a + b x + c x^2, solved by Gaussian elimination.
    powers = [sum(x ** k for x in xs) for k in range(5)]
    rhs = [sum(ys), sum(x * y for x, y in zip(xs, ys)),
           sum(x * x * y for x, y in zip(xs, ys))]
    matrix = [
        [powers[0], powers[1], powers[2], rhs[0]],
        [powers[1], powers[2], powers[3], rhs[1]],
        [powers[2], powers[3], powers[4], rhs[2]],
    ]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(matrix[r][col]))
        if abs(matrix[pivot][col]) < 1e-12:
            return 0.0
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        divisor = matrix[col][col]
        matrix[col] = [v / divisor for v in matrix[col]]
        for row in range(3):
            if row != col:
                factor = matrix[row][col]
                matrix[row] = [v - factor * pv for v, pv in zip(matrix[row], matrix[col])]
    return matrix[2][3]


def analyze_run(run: Dict[str, object], window: int = 25) -> Dict[str, object]:
    series = run["series"]
    events = run["invention_events"]
    generations = int(series[-1]["generation"]) if series else 0
    windows = max(1, generations // window)

    # 1. Speed: invention events per window, and its trend.
    event_rates = [
        sum(1 for e in events if w * window < e["generation"] <= (w + 1) * window)
        / window
        for w in range(windows)
    ]
    speed_slope = _slope(list(range(windows)), event_rates)

    # 2. Facilitation: immediate offspring success by origin.  This is a
    # mechanism-level comparison inside the same run and environment.
    outcomes = run["child_outcomes"]
    success_rates = {
        origin: (data["success"] / data["total"] if data["total"] else 0.0)
        for origin, data in outcomes.items()
    }
    non_module_total = sum(
        outcomes[o]["total"] for o in ("recombine", "mutation")
    )
    non_module_success = sum(
        outcomes[o]["success"] for o in ("recombine", "mutation")
    )
    non_module_rate = (
        non_module_success / non_module_total if non_module_total else 0.0
    )
    facilitation = (
        success_rates.get("module", 0.0) - non_module_rate
        if outcomes.get("module", {}).get("total") else 0.0
    )

    # 3. Acceleration: change in archive-total improvement rate between
    # windows, plus the quadratic term over the whole trajectory.
    archive_by_window = []
    for w in range(windows):
        end = min(generations, (w + 1) * window)
        archive_by_window.append(series[end - 1]["archive_total"])
    improvement_rates = []
    previous = series[0]["archive_total"] if series else 0.0
    for value in archive_by_window:
        improvement_rates.append((value - previous) / window)
        previous = value
    xs = [row["generation"] / window for row in series]
    ys = [row["archive_total"] for row in series]
    quadratic = _quadratic_coefficient(xs, ys)
    rate_slope = _slope(list(range(len(improvement_rates))), improvement_rates)

    return {
        "event_rates_per_generation": [round(v, 4) for v in event_rates],
        "speed_slope_per_window": speed_slope,
        "speed_rising": speed_slope > 0,
        "child_success_rates": {k: round(v, 4) for k, v in success_rates.items()},
        "facilitation_advantage": facilitation,
        "facilitation_positive": facilitation > 0,
        "improvement_rates_per_generation": [
            round(v, 5) for v in improvement_rates
        ],
        "improvement_rate_slope": rate_slope,
        "quadratic_coefficient": quadratic,
        "accelerating": rate_slope > 0 and quadratic > 0,
        "archive_total": round(ys[-1], 3) if ys else 0.0,
        "inventions": len(events),
    }


def measure(seeds: Iterable[int] = range(5), generations: int = 200,
            population: int = 140) -> Dict[str, Dict[str, object]]:
    """Aggregate the three measurements over seeds, with module ablation."""
    result: Dict[str, Dict[str, object]] = {}
    conditions = (
        ("with_modules", True, "credit"),
        ("with_modules_legacy", True, "legacy"),
        ("without_modules", False, "credit"),
    )
    for label, enabled, policy in conditions:
        analyses = [
            analyze_run(simulate(generations, population, seed, enabled, policy))
            for seed in seeds
        ]
        result[label] = {
            "runs": analyses,
            "mean_speed_slope": mean(a["speed_slope_per_window"] for a in analyses),
            "speed_rising_runs": sum(a["speed_rising"] for a in analyses),
            "mean_facilitation_advantage": mean(
                a["facilitation_advantage"] for a in analyses
            ),
            "facilitation_positive_runs": sum(
                a["facilitation_positive"] for a in analyses
            ),
            "mean_improvement_rate_slope": mean(
                a["improvement_rate_slope"] for a in analyses
            ),
            "mean_quadratic_coefficient": mean(
                a["quadratic_coefficient"] for a in analyses
            ),
            "accelerating_runs": sum(a["accelerating"] for a in analyses),
            "mean_archive_total": mean(a["archive_total"] for a in analyses),
            "mean_inventions": mean(a["inventions"] for a in analyses),
            "mean_child_success_rates": {
                origin: mean(a["child_success_rates"][origin] for a in analyses)
                for origin in ("module", "recombine", "mutation")
            },
        }
    return result


if __name__ == "__main__":
    measured = measure()
    for label, summary in measured.items():
        print(label)
        for key, value in summary.items():
            if key != "runs":
                print(" ", key, value)
