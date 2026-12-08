"""Learning-free synthesis: rule induction from examples,
MDL compression scoring, and symbolic regression.

Understanding by search and compression, not gradient training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Rule:
    name: str
    apply: object  # callable
    complexity: int


def synthesize_rule(examples: list[tuple[list, list]]) -> Rule | None:
    """Find the simplest list transform fitting all examples."""
    candidates = [
        Rule("identity", lambda xs: list(xs), 1),
        Rule("reverse", lambda xs: list(reversed(xs)), 2),
        Rule("sort", lambda xs: sorted(xs), 2),
        Rule("sort_desc", lambda xs: sorted(xs, reverse=True), 3),
        Rule("double_each", lambda xs: [x * 2 for x in xs], 3),
        Rule("increment_each", lambda xs: [x + 1 for x in xs], 3),
        Rule("unique", lambda xs: list(dict.fromkeys(xs)), 3),
        Rule("rotate_left", lambda xs: xs[1:] + xs[:1], 3),
    ]
    fitting = [
        r for r in candidates
        if all(r.apply(list(inp)) == list(out) for inp, out in examples)
    ]
    return min(fitting, key=lambda r: r.complexity) if fitting else None


def mdl_score(data: list, model_complexity: int,
              errors: int) -> float:
    """Minimum description length: model + data given model."""
    return model_complexity + errors * math.log2(max(len(data), 2))


def symbolic_regression(xs: list[float],
                        ys: list[float]) -> tuple[str, object] | None:
    """Discover a simple formula y = f(x) by search."""
    formulas = [
        ("y = x", lambda x: x),
        ("y = 2x", lambda x: 2 * x),
        ("y = x + 1", lambda x: x + 1),
        ("y = x^2", lambda x: x * x),
        ("y = x^2 + 1", lambda x: x * x + 1),
        ("y = 2x + 1", lambda x: 2 * x + 1),
        ("y = 3x", lambda x: 3 * x),
    ]
    for name, f in formulas:
        if all(abs(f(x) - y) < 1e-9 for x, y in zip(xs, ys)):
            return name, f
    return None
