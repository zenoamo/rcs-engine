"""Autonomous learning in a hidden-rule environment."""

import unittest

from examples.unknown_rule_env import run_episode


class TestUnknownRule(unittest.TestCase):
    def test_accuracy_improves_and_generalizes(self):
        result = run_episode(steps=80, seed=42)
        self.assertGreater(
            result["second_half_accuracy"],
            result["first_half_accuracy"],
        )
        self.assertGreaterEqual(result["second_half_accuracy"], 0.95)
        self.assertEqual(result["held_out_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
