"""Innate survival foundations."""

import unittest

from rcs.survival import SurvivalAgent


class TestSurvival(unittest.TestCase):
    def test_innate_valence_and_memory(self):
        agent = SurvivalAgent()
        self.assertEqual(
            agent.choose({"a": "fire", "b": "fruit"}), "b"
        )
        agent.step("danger", "shiny rock")
        # remembered danger is avoided even though signal is neutral
        self.assertEqual(
            agent.choose({"a": "shiny rock", "b": "unknown"}), "b"
        )

    def test_survives_by_seeking_food(self):
        agent = SurvivalAgent(energy=30)
        for _ in range(50):
            action = agent.choose({"eat": "food", "wait": "nothing"})
            agent.step("food" if action == "eat" else "none",
                       "food" if action == "eat" else "nothing")
        self.assertTrue(agent.alive)


if __name__ == "__main__":
    unittest.main()
