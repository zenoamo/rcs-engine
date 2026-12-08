"""Backward reasoning over observed transitions (Phase 4).

Starting from a goal state, this searches *observed* transitions in
reverse and returns a candidate set of predecessor states and paths.
Transitions need not be uniquely invertible, so multiple candidates
are kept. The path ``score`` is a ranking heuristic built from support
counts and recorded confidence — it is explicitly **not** a reverse
probability: without a prior distribution, P(predecessor | goal)
cannot be derived by flipping the forward probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .transition import StateTransition, TransitionEngine


@dataclass(frozen=True)
class BackwardPath:
    """One candidate path ending at the goal, with its evidence."""

    states: tuple[str, ...]
    transitions: tuple[StateTransition, ...]
    support_counts: tuple[int, ...]
    mean_confidences: tuple[float, ...]
    score: float

    @property
    def depth(self) -> int:
        """Number of transitions in the path."""
        return len(self.states) - 1


@dataclass(frozen=True)
class BackwardSearchResult:
    """Candidate predecessors and paths for a goal state.

    This is an inference result over observed transitions, not an
    observed fact and not a causal claim.
    """

    target: str
    predecessors: tuple[str, ...]
    paths: tuple[BackwardPath, ...]
    max_depth: int
    uncertainty: float
    causal_claim: bool = False
    note: str = (
        "Candidates from observed transitions only. Scores rank "
        "candidates; they are not reverse probabilities, and no "
        "causation is claimed."
    )


class BackwardReasoningEngine:
    """Goal-directed reverse search over a TransitionEngine."""

    def __init__(self, transitions: TransitionEngine) -> None:
        self._transitions = transitions

    # -- edge aggregation --------------------------------------------------
    def _edges(
        self,
        *,
        condition: str | None,
        min_confidence: float,
        observed_only: bool,
    ) -> dict[tuple[str, str], tuple[StateTransition, ...]]:
        grouped: dict[tuple[str, str], list[StateTransition]] = {}
        for transition in self._transitions.get_transitions():
            if condition is not None and transition.condition != condition:
                continue
            if transition.confidence < min_confidence:
                continue
            if observed_only and transition.inferred:
                continue
            grouped.setdefault(
                (transition.before, transition.after), []
            ).append(transition)
        return {key: tuple(items) for key, items in grouped.items()}

    # -- basic queries -----------------------------------------------------
    def get_possible_predecessors(
        self,
        target: str,
        *,
        condition: str | None = None,
        min_confidence: float = 0.0,
        observed_only: bool = True,
    ) -> tuple[str, ...]:
        """Direct predecessor candidates of ``target``."""
        edges = self._edges(
            condition=condition,
            min_confidence=min_confidence,
            observed_only=observed_only,
        )
        return tuple(
            before for (before, after) in edges if after == target
        )

    def find_backward_paths(
        self,
        target: str,
        *,
        max_depth: int = 5,
        max_candidates: int | None = None,
        condition: str | None = None,
        min_confidence: float = 0.0,
        observed_only: bool = True,
    ) -> tuple[BackwardPath, ...]:
        """Maximal simple paths ending at ``target``, best score first.

        States never repeat within a path, so cycles terminate.
        """
        edges = self._edges(
            condition=condition,
            min_confidence=min_confidence,
            observed_only=observed_only,
        )
        incoming: dict[str, list[str]] = {}
        for before, after in edges:
            incoming.setdefault(after, []).append(before)

        raw_paths: list[tuple[str, ...]] = []

        def walk(suffix: tuple[str, ...]) -> None:
            depth = len(suffix) - 1
            preds = [
                p for p in incoming.get(suffix[0], []) if p not in suffix
            ]
            if depth >= max_depth or not preds:
                if depth > 0:
                    raw_paths.append(suffix)
                return
            for pred in preds:
                walk((pred, *suffix))

        walk((target,))

        paths = [self._build_path(states, edges) for states in raw_paths]
        paths.sort(key=lambda p: (-p.score, p.states))
        if max_candidates is not None:
            paths = paths[:max_candidates]
        return tuple(paths)

    def find_backward_chains(
        self, target: str, **kwargs: object
    ) -> tuple[tuple[str, ...], ...]:
        """State chains only, from :meth:`find_backward_paths`."""
        return tuple(
            path.states
            for path in self.find_backward_paths(target, **kwargs)  # type: ignore[arg-type]
        )

    @staticmethod
    def _build_path(
        states: tuple[str, ...],
        edges: dict[tuple[str, str], tuple[StateTransition, ...]],
    ) -> BackwardPath:
        transitions: list[StateTransition] = []
        support_counts: list[int] = []
        mean_confidences: list[float] = []
        for before, after in zip(states, states[1:]):
            items = edges[(before, after)]
            transitions.extend(items)
            support_counts.append(len(items))
            mean_confidences.append(
                sum(t.confidence for t in items) / len(items)
            )
        # Ranking heuristic only: confidence tempered by support.
        factors = [
            confidence * support / (support + 1)
            for confidence, support in zip(mean_confidences, support_counts)
        ]
        score = math.prod(factors) ** (1.0 / len(factors)) if factors else 0.0
        return BackwardPath(
            states=states,
            transitions=tuple(transitions),
            support_counts=tuple(support_counts),
            mean_confidences=tuple(mean_confidences),
            score=score,
        )

    # -- top-level search ----------------------------------------------------
    def solve_backward(
        self,
        target: str,
        *,
        max_depth: int = 5,
        max_candidates: int | None = None,
        condition: str | None = None,
        min_confidence: float = 0.0,
        observed_only: bool = True,
    ) -> BackwardSearchResult:
        """Search backward from ``target`` and return all candidates."""
        predecessors = self.get_possible_predecessors(
            target,
            condition=condition,
            min_confidence=min_confidence,
            observed_only=observed_only,
        )
        paths = self.find_backward_paths(
            target,
            max_depth=max_depth,
            max_candidates=max_candidates,
            condition=condition,
            min_confidence=min_confidence,
            observed_only=observed_only,
        )
        if paths:
            total_support = sum(
                sum(path.support_counts) for path in paths
            )
            uncertainty = 1.0 / (1.0 + total_support)
            if len(paths) > 1:
                uncertainty = min(1.0, uncertainty + 0.25)
        else:
            uncertainty = 1.0
        return BackwardSearchResult(
            target=target,
            predecessors=predecessors,
            paths=paths,
            max_depth=max_depth,
            uncertainty=uncertainty,
        )

    @staticmethod
    def explain_backward_result(result: BackwardSearchResult) -> str:
        """Human-readable explanation distinguishing fact from inference."""
        lines = [
            f"Goal: {result.target}",
            f"Direct predecessor candidates: "
            f"{', '.join(result.predecessors) or '(none)'}",
        ]
        if not result.paths:
            lines.append(
                "No observed transition path reaches the goal; "
                "nothing is inferred."
            )
        for path in result.paths:
            lines.append(
                f"- {' -> '.join(path.states)} "
                f"(depth {path.depth}, score {path.score:.3f}, "
                f"support {path.support_counts}, "
                f"mean confidence "
                f"{tuple(round(c, 3) for c in path.mean_confidences)})"
            )
        lines.append(
            f"Uncertainty: {result.uncertainty:.3f}. {result.note}"
        )
        return "\n".join(lines)
