"""Integrated agent loop."""

import unittest

from examples.agent_world import env
from rcs.agent import RCSAgent


class TestAgent(unittest.TestCase):
    def test_agent_learns_and_plans(self):
        agent = RCSAgent(state="A")
        for _ in range(80):
            action = agent.choose_action(["push", "pull"]) or "push"
            agent.step(action, env(agent.state, action))
        self.assertGreater(agent.accuracy(), 0.8)
        plan = agent.engine.planner.plan(agent.state, "D")
        self.assertIsNotNone(plan)


if __name__ == "__main__":
    unittest.main()
