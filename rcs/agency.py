"""Agency parts: planning, curiosity, grounding, self/other models,
long-term memory recall, and meta-learning.

Each part is small and independently testable; together they turn
prediction into goal-directed, self-aware learning.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field


class Planner:
    """Goal-directed planning over observed transitions (BFS)."""

    def __init__(self, transitions) -> None:
        self._transitions = transitions

    def plan(self, start: str, goal: str) -> tuple[tuple[str, str | None], ...] | None:
        """Return ((state, condition), ...) steps from start to goal."""
        if start == goal:
            return ()
        queue = deque([start])
        parent: dict[str, tuple[str, str | None]] = {}
        seen = {start}
        while queue:
            state = queue.popleft()
            for t in self._transitions.get_transitions():
                if t.before != state or t.inferred:
                    continue
                if t.after in seen:
                    continue
                seen.add(t.after)
                parent[t.after] = (state, t.condition)
                if t.after == goal:
                    steps = []
                    node = goal
                    while node != start:
                        prev, condition = parent[node]
                        steps.append((prev, condition))
                        node = prev
                    return tuple(reversed(steps))
                queue.append(t.after)
        return None


class Curiosity:
    """Intrinsic motivation: seek states with high prediction error."""

    def __init__(self) -> None:
        self._errors: dict[str, list[bool]] = defaultdict(list)

    def record(self, state: str, correct: bool) -> None:
        self._errors[state].append(correct)

    def score(self, state: str) -> float:
        history = self._errors.get(state, [])
        if not history:
            return 1.0  # never visited: maximally curious
        return 1.0 - sum(history) / len(history)

    def most_curious(self, candidates: list[str]) -> str | None:
        if not candidates:
            return None
        return max(candidates, key=self.score)


class LanguageGrounding:
    """Bind words to concepts/relations from co-observation."""

    def __init__(self) -> None:
        self._bindings: dict[str, Counter] = defaultdict(Counter)

    def observe(self, word: str, concept: str) -> None:
        self._bindings[word][concept] += 1

    def ground(self, word: str) -> tuple[str, float] | None:
        counter = self._bindings.get(word)
        if not counter:
            return None
        concept, count = counter.most_common(1)[0]
        return concept, count / sum(counter.values())


@dataclass
class SelfModel:
    """Tracks own accuracy per domain; knows what it does not know."""

    _results: dict[str, list[bool]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def record(self, domain: str, correct: bool) -> None:
        self._results[domain].append(correct)

    def competence(self, domain: str) -> float | None:
        history = self._results.get(domain)
        if not history:
            return None
        return sum(history) / len(history)

    def knows(self, domain: str, threshold: float = 0.8) -> bool:
        competence = self.competence(domain)
        return competence is not None and competence >= threshold


class LongTermMemory:
    """Store episodes; recall by shared tokens (associative)."""

    def __init__(self) -> None:
        self._episodes: list[tuple[frozenset[str], str]] = []

    def store(self, tokens: set[str], content: str) -> None:
        self._episodes.append((frozenset(tokens), content))

    def recall(self, tokens: set[str], limit: int = 3) -> list[str]:
        scored = sorted(
            self._episodes,
            key=lambda e: len(e[0] & tokens),
            reverse=True,
        )
        return [c for t, c in scored[:limit] if t & tokens]


class OtherAgentModel:
    """Model another agent's beliefs from their observed choices."""

    def __init__(self) -> None:
        self._choices: dict[str, Counter] = defaultdict(Counter)

    def observe_choice(self, agent: str, situation: str, choice: str) -> None:
        self._choices[(agent, situation)][choice] += 1

    def predict_choice(self, agent: str, situation: str) -> str | None:
        counter = self._choices.get((agent, situation))
        if not counter:
            return None
        return counter.most_common(1)[0][0]


@dataclass
class MetaLearner:
    """Learning to learn: track observations needed per domain."""

    _episodes: list[int] = field(default_factory=list)

    def record_episode(self, observations_to_learn: int) -> None:
        self._episodes.append(observations_to_learn)

    def expected_observations(self) -> float | None:
        if not self._episodes:
            return None
        return sum(self._episodes) / len(self._episodes)

    def improving(self) -> bool:
        if len(self._episodes) < 2:
            return False
        half = len(self._episodes) // 2
        first = sum(self._episodes[:half]) / half
        rest = self._episodes[half:]
        return sum(rest) / len(rest) < first
