"""Integrated agent loop: perceive -> predict -> act -> learn.

Combines the causal/world model, planner, curiosity, self-model,
long-term memory, and unified domains into one autonomous cycle.
This is an assembly of the parts, not a claim of general intelligence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .engine import RCSEngine
from .unified import UnifiedEngine


@dataclass
class StepReport:
    state: str
    action: str | None
    predicted: str | None
    observed: str
    correct: bool | None


@dataclass
class RCSAgent:
    engine: RCSEngine = field(default_factory=RCSEngine)
    world: UnifiedEngine = field(default_factory=UnifiedEngine)
    state: str = "start"
    history: list[StepReport] = field(default_factory=list)

    def choose_action(self, actions: list[str],
                      goal: str | None = None) -> str | None:
        if goal is not None:
            plan = self.engine.planner.plan(self.state, goal)
            if plan:
                _, condition = plan[0]
                if condition in actions:
                    return condition
        # curiosity: prefer actions whose outcome is least known
        return max(
            actions,
            key=lambda a: self.engine.curiosity.score(
                f"{self.state}:{a}"
            ),
            default=None,
        )

    def step(self, action: str, observed_next: str) -> StepReport:
        prediction = self.engine.predict_next(
            self.state, condition=action
        )
        predicted = (
            prediction.candidates[0].state
            if prediction.predictable and prediction.candidates
            else None
        )
        correct = None if predicted is None else predicted == observed_next
        if correct is not None:
            self.engine.curiosity.record(
                f"{self.state}:{action}", correct
            )
            self.engine.self_model.record("world", correct)
        self.engine.add_transition(
            self.state, observed_next, condition=action
        )
        self.engine.long_term_memory.store(
            {self.state, action, observed_next},
            f"{self.state}-{action}->{observed_next}",
        )
        self.world.mark(f"{self.state}-{action}->{observed_next}")
        report = StepReport(
            self.state, action, predicted, observed_next, correct
        )
        self.history.append(report)
        self.state = observed_next
        return report

    def accuracy(self) -> float | None:
        scored = [r for r in self.history if r.correct is not None]
        if not scored:
            return None
        return sum(r.correct for r in scored) / len(scored)
