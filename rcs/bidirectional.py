"""Bidirectional reasoning: forward reachability meets backward search."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .backward import BackwardReasoningEngine
from .transition import TransitionEngine


@dataclass(frozen=True)
class BidirectionalResult:
    start: str
    goal: str
    reachable: bool
    forward_path: tuple[str, ...] | None
    backward_chains: tuple[tuple[str, ...], ...]
    meeting_states: tuple[str, ...]
    explanation: str


class BidirectionalEngine:
    """Compare forward paths from a start with backward paths to a goal."""

    def __init__(
        self,
        transitions: TransitionEngine,
        backward: BackwardReasoningEngine,
    ) -> None:
        self._transitions = transitions
        self._backward = backward

    def reachable_from(
        self, start: str, *, max_depth: int = 10
    ) -> tuple[str, ...]:
        """States reachable from ``start`` via observed transitions."""
        seen = {start}
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        while queue:
            state, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for nxt in self._transitions.get_successors(state):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, depth + 1))
        return tuple(sorted(seen))

    def analyze(
        self, start: str, goal: str, *, max_depth: int = 10
    ) -> BidirectionalResult:
        forward_path = self._transitions.find_transition_path(
            start, goal, max_depth=max_depth
        )
        backward_chains = self._backward.find_backward_chains(
            goal, max_depth=max_depth
        )
        forward_states = set(self.reachable_from(start, max_depth=max_depth))
        backward_states = {
            state for chain in backward_chains for state in chain
        }
        meeting = tuple(sorted(forward_states & backward_states))
        reachable = forward_path is not None
        explanation = (
            f"{'Reachable' if reachable else 'Not reachable'} from "
            f"{start} to {goal} via observed transitions; "
            f"{len(backward_chains)} backward candidate chain(s), "
            f"meeting states: {', '.join(meeting) or '(none)'}. "
            "Reachability is structural, not a causal claim."
        )
        return BidirectionalResult(
            start=start,
            goal=goal,
            reachable=reachable,
            forward_path=forward_path,
            backward_chains=backward_chains,
            meeting_states=meeting,
            explanation=explanation,
        )
