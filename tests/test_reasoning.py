"""Deep reasoning."""

import unittest

from rcs.reasoning import (beam_search, counterfactual_robust,
                           rank_hypotheses, self_consistency)


class TestReasoning(unittest.TestCase):
    def test_beam_and_consistency(self):
        graph = {"A": ["B", "C"], "B": ["D"], "C": ["E"],
                 "D": [], "E": []}
        path = beam_search(
            "A", lambda s: graph.get(s, []),
            lambda p: len(p) + (10 if p[-1] == "D" else 0),
            depth=3,
        )
        self.assertEqual(path[-1], "D")
        answer, confidence = self_consistency(["x", "x", "y"])
        self.assertEqual(answer, "x")
        self.assertAlmostEqual(confidence, 2 / 3)

    def test_ranking_and_counterfactual(self):
        ranked = rank_hypotheses([
            {"name": "simple", "fit": 0.9, "complexity": 1},
            {"name": "complex", "fit": 0.95, "complexity": 10},
        ])
        self.assertEqual(ranked[0]["name"], "simple")
        robustness = counterfactual_robust(
            lambda x: x > 0, [1, 2, -1, 3]
        )
        self.assertEqual(robustness, 0.75)


if __name__ == "__main__":
    unittest.main()
