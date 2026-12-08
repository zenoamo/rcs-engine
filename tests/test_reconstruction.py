"""Rule reconstruction after an unannounced rule change."""

import unittest

from examples.rule_change_env import run


class TestReconstruction(unittest.TestCase):
    def test_recovers_after_rule_change(self):
        results = run()
        with_r = results["with_reconstruction"]
        without = results["without_reconstruction"]
        self.assertGreaterEqual(with_r["reconstructions"], 1)
        self.assertGreater(
            with_r["phase2_late_accuracy"],
            without["phase2_late_accuracy"],
        )
        self.assertGreaterEqual(with_r["phase2_late_accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
