"""Multiplicative layer scoring."""

import unittest

from rcs.multiplicative import LayerScores


class TestMultiplicative(unittest.TestCase):
    def test_weak_layer_collapses_score(self):
        strong = LayerScores(0.9, 0.9, 0.9, 0.9, 0.9)
        weak_context = LayerScores(0.9, 0.0, 0.9, 0.9, 0.9)
        self.assertGreater(strong.product(), weak_context.product() * 3)
        self.assertEqual(weak_context.weakest(), "context")
        self.assertTrue(strong.accept())
        self.assertFalse(weak_context.accept(threshold=0.5))


if __name__ == "__main__":
    unittest.main()
