"""Learning-free synthesis."""

import unittest

from rcs.synthesis import mdl_score, symbolic_regression, synthesize_rule


class TestSynthesis(unittest.TestCase):
    def test_rule_from_examples(self):
        rule = synthesize_rule([([1, 2, 3], [3, 2, 1]),
                                ([4, 5], [5, 4])])
        self.assertEqual(rule.name, "reverse")
        self.assertEqual(rule.apply([7, 8, 9]), [9, 8, 7])

    def test_symbolic_regression_and_mdl(self):
        name, f = symbolic_regression([1, 2, 3], [2, 5, 10])
        self.assertEqual(name, "y = x^2 + 1")
        self.assertEqual(f(4), 17)
        self.assertLess(mdl_score([1] * 100, 5, 0),
                        mdl_score([1] * 100, 5, 10))


if __name__ == "__main__":
    unittest.main()
