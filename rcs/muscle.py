"""Muscle upgrades: stronger reasoning parts.

- A* planner with heuristic
- Negation-aware dialogue facts
- Partial analogy with confidence
- Backdoor-style causal adjustment estimate
"""

from __future__ import annotations

import heapq
from collections import defaultdict


def astar_plan(transitions, start: str, goal: str,
               heuristic=None):
    """A* over observed transitions."""
    heuristic = heuristic or (lambda s: 0)
    frontier = [(heuristic(start), 0, start, ())]
    seen = {start: 0}
    while frontier:
        _, cost, state, path = heapq.heappop(frontier)
        if state == goal:
            return path
        for t in transitions.get_transitions():
            if t.before != state or t.inferred:
                continue
            new_cost = cost + 1
            if seen.get(t.after, 10 ** 9) <= new_cost:
                continue
            seen[t.after] = new_cost
            heapq.heappush(
                frontier,
                (new_cost + heuristic(t.after), new_cost, t.after,
                 path + ((state, t.condition),)),
            )
    return None


class NegationFacts:
    """Facts with negation; contradictions are flagged."""

    def __init__(self) -> None:
        self.positive: set[tuple] = set()
        self.negative: set[tuple] = set()

    def add(self, fact: tuple, negated: bool = False) -> None:
        (self.negative if negated else self.positive).add(fact)

    def holds(self, fact: tuple) -> bool | None:
        if fact in self.positive and fact in self.negative:
            return None  # contradiction: unknown
        if fact in self.positive:
            return True
        if fact in self.negative:
            return False
        return None


def partial_analogy(source: list[tuple], target: list[tuple]):
    """Fraction of source relation types present in target."""
    source_types = {r[1] for r in source}
    target_types = {r[1] for r in target}
    if not source_types:
        return 0.0, set()
    matched = source_types & target_types
    return len(matched) / len(source_types), source_types - target_types


def adjusted_effect(records: list[dict], treatment: str,
                    outcome: str, confounder: str) -> float | None:
    """Stratified (backdoor) estimate of treatment effect."""
    strata: dict = defaultdict(lambda: defaultdict(list))
    for r in records:
        strata[r[confounder]][r[treatment]].append(r[outcome])
    total, weight = 0.0, 0
    for groups in strata.values():
        if True not in groups or False not in groups:
            continue
        diff = (sum(groups[True]) / len(groups[True])
                - sum(groups[False]) / len(groups[False]))
        n = len(groups[True]) + len(groups[False])
        total += diff * n
        weight += n
    return total / weight if weight else None
