"""Muscle upgrades."""

import unittest

from rcs.engine import RCSEngine
from rcs.muscle import (NegationFacts, adjusted_effect, astar_plan,
                        partial_analogy)


class TestMuscle(unittest.TestCase):
    def test_astar_and_negation(self):
        engine = RCSEngine()
        engine.add_transition("A", "B", condition="push")
        engine.add_transition("B", "C", condition="push")
        self.assertEqual(
            astar_plan(engine.transitions, "A", "C"),
            (("A", "push"), ("B", "push")),
        )
        facts = NegationFacts()
        facts.add(("cat", "eats", "fish"))
        facts.add(("cat", "eats", "dog"), negated=True)
        self.assertTrue(facts.holds(("cat", "eats", "fish")))
        self.assertFalse(facts.holds(("cat", "eats", "dog")))

    def test_analogy_and_adjustment(self):
        score, missing = partial_analogy(
            [("sun", "orbits", "planet"), ("sun", "attracts", "planet")],
            [("nucleus", "orbits", "electron")],
        )
        self.assertEqual(score, 0.5)
        self.assertEqual(missing, {"attracts"})
        records = [
            {"t": True, "y": 10, "c": "a"}, {"t": False, "y": 0, "c": "a"},
            {"t": True, "y": 20, "c": "b"}, {"t": False, "y": 10, "c": "b"},
        ]
        self.assertEqual(adjusted_effect(records, "t", "y", "c"), 10.0)


if __name__ == "__main__":
    unittest.main()
