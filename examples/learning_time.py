"""Learning time: agent in a 3x3 gridworld with unknown dynamics.

Actions move the agent; walls block. The agent is never told the
rules. We measure prediction accuracy over time and planning to
a goal after learning.
"""

from __future__ import annotations

import random

from rcs.agent import RCSAgent

ACTIONS = ["north", "south", "east", "west"]
DELTA = {"north": (0, 1), "south": (0, -1),
         "east": (1, 0), "west": (-1, 0)}


def env(state: str, action: str) -> str:
    x, y = map(int, state.split(","))
    dx, dy = DELTA[action]
    nx, ny = min(2, max(0, x + dx)), min(2, max(0, y + dy))
    return f"{nx},{ny}"


def main() -> None:
    agent = RCSAgent(state="0,0")
    rng = random.Random(42)
    for step in range(300):
        action = agent.choose_action(ACTIONS) or rng.choice(ACTIONS)
        agent.step(action, env(agent.state, action))
    chunks = [agent.history[i:i + 100] for i in range(0, 300, 100)]
    for i, chunk in enumerate(chunks):
        scored = [r for r in chunk if r.correct is not None]
        acc = sum(r.correct for r in scored) / len(scored)
        print(f"steps {i * 100 + 1}-{i * 100 + 100}: accuracy {acc:.2f}")
    print(f"self-model competence: "
          f"{agent.engine.self_model.competence('world'):.2f}")
    plan = agent.engine.planner.plan(agent.state, "2,2")
    print(f"plan {agent.state} -> 2,2: {plan}")


if __name__ == "__main__":
    main()
