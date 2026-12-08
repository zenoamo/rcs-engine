"""Phase 3 tests: Transition Engine / World Model basics."""

import unittest

from rcs.engine import RCSEngine


class TestPhase3(unittest.TestCase):
    def test_register_transition(self) -> None:
        engine = RCSEngine()
        transition = engine.add_transition(
            "A", "B", "X", observed_from="sensor-1", confidence=0.9
        )

        self.assertEqual(transition.before, "A")
        self.assertEqual(transition.after, "B")
        self.assertEqual(transition.condition, "X")
        self.assertFalse(transition.inferred)
        self.assertEqual(len(engine.get_transitions()), 1)
        self.assertIsNotNone(engine.get_state("B"))

    def test_successors_and_predecessors(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("A", "C")
        engine.add_transition("D", "B")

        self.assertEqual(engine.get_successors("A"), ("B", "C"))
        self.assertEqual(engine.get_predecessors("B"), ("A", "D"))

    def test_distribution_aggregation(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B", "X")
        engine.add_transition("A", "B", "X")
        engine.add_transition("A", "C", "X")

        result = engine.predict_next("A", "X")

        self.assertTrue(result.predictable)
        self.assertEqual(result.total_observations, 3)
        by_state = {c.state: c for c in result.candidates}
        self.assertAlmostEqual(by_state["B"].probability, 2 / 3)
        self.assertAlmostEqual(by_state["C"].probability, 1 / 3)
        self.assertEqual(by_state["B"].support, 2)
        self.assertGreater(result.uncertainty, 0.0)

    def test_multiple_candidates_not_collapsed(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("A", "C")

        result = engine.predict_next("A")
        self.assertEqual({c.state for c in result.candidates}, {"B", "C"})

    def test_unpredictable_without_observations(self) -> None:
        engine = RCSEngine()

        result = engine.predict_next("nowhere")
        self.assertFalse(result.predictable)
        self.assertEqual(result.candidates, ())
        self.assertEqual(result.total_observations, 0)

    def test_cycle_path_search_terminates(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("B", "A")
        engine.add_transition("B", "C")

        self.assertEqual(
            engine.find_transition_path("A", "C"), ("A", "B", "C")
        )

    def test_relation_does_not_imply_transition(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")

        # Relation exists, but no transition was observed.
        self.assertFalse(engine.predict_next("A").predictable)
        self.assertEqual(engine.get_successors("A"), ())
        # Relation Engine behaviour is unchanged.
        self.assertEqual(engine.find_path("A", "B"), ("A", "B"))

    def test_transition_does_not_imply_relation(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")

        self.assertIsNone(engine.find_path("A", "B"))
        self.assertTrue(engine.predict_next("A").predictable)

    def test_inferred_transition_not_evidence(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B", inferred=True)

        self.assertFalse(engine.predict_next("A").predictable)


if __name__ == "__main__":
    unittest.main()
