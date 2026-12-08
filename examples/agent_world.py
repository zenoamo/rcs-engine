"""Autonomous agent in an unknown-rule world.

Hidden rule (never told to the agent): push cycles A->B->C->D->A,
pull reverses. The agent chooses actions by curiosity, predicts,
observes, learns, then plans to a goal.
"""

from __future__ import annotations

import random

from rcs.agent import RCSAgent

ORDER = ["A", "B", "C", "D"]


def env(state: str, action: str) -> str:
    i = ORDER.index(state)
    return ORDER[(i + 1) % 4] if action == "push" else ORDER[(i - 1) % 4]


def main() -> None:
    agent = RCSAgent(state="A")
    rng = random.Random(42)
    for _ in range(80):
        action = agent.choose_action(["push", "pull"]) or "push"
        agent.step(action, env(agent.state, action))
    half = len(agent.history) // 2
    def acc(rows):
        scored = [r for r in rows if r.correct is not None]
        return sum(r.correct for r in scored) / len(scored)
    print(f"first-half accuracy: {acc(agent.history[:half]):.2f}")
    print(f"second-half accuracy: {acc(agent.history[half:]):.2f}")
    print(f"self-model competence: "
          f"{agent.engine.self_model.competence('world'):.2f}")
    plan = agent.engine.planner.plan(agent.state, "D")
    print(f"plan {agent.state} -> D: {plan}")


if __name__ == "__main__":
    main()
