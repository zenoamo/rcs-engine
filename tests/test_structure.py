"""Structure hierarchy and error-driven rediscovery."""

import unittest

from rcs.engine import RCSEngine


class TestStructure(unittest.TestCase):
    def test_hierarchy_generalizes(self):
        engine = RCSEngine()
        ancestors = engine.hierarchy.ancestors(("a", "b", "c"))
        self.assertEqual(ancestors[0], ("a", "b", "c"))
        self.assertEqual(ancestors[-1], ("*", "*", "*"))
        self.assertTrue(
            engine.hierarchy.is_generalization(
                ("a", "*", "c"), ("a", "b", "c")
            )
        )
        self.assertFalse(
            engine.hierarchy.is_generalization(
                ("a", "*", "c"), ("x", "b", "c")
            )
        )

    def test_error_triggers_rediscovery(self):
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("A", "C")
        engine.rediscovery.snapshot()
        record = engine.self_learning.observe_and_evaluate("A", "Z")
        self.assertFalse(record.correct)
        report = engine.rediscovery.on_prediction(record)
        self.assertTrue(report.triggered)
        self.assertTrue(report.error_causes)
        self.assertIsNotNone(report.hierarchy)
        self.assertEqual(report.hierarchy.signature, "structure")

    def test_correct_prediction_does_not_trigger(self):
        engine = RCSEngine()
        engine.add_transition("A", "B")
        record = engine.self_learning.observe_and_evaluate("A", "B")
        report = engine.rediscovery.on_prediction(record)
        self.assertFalse(report.triggered)


if __name__ == "__main__":
    unittest.main()
