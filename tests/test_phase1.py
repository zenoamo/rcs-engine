"""Phase 1 tests: observation, identity, relations, backward paths."""

import unittest

from rcs.engine import RCSEngine


class TestPhase1(unittest.TestCase):
    def test_backward_path_a_to_d(self) -> None:
        engine = RCSEngine()
        engine.observe("A", "B")
        engine.observe("B", "C")
        engine.observe("C", "D")

        result = engine.solve_backward("D")

        self.assertEqual(result.paths, (("A", "B", "C", "D"),))
        self.assertEqual(len(result.evidence), 3)
        # A path is not causal proof.
        self.assertFalse(result.causal_claim)

    def test_state_identity_and_features(self) -> None:
        engine = RCSEngine()
        engine.add_state("A", {"temperature": 20})
        engine.add_state("A", {"humidity": 40})

        state = engine.get_state("A")
        self.assertIsNotNone(state)
        assert state is not None
        self.assertEqual(state.features, {"temperature": 20, "humidity": 40})
        self.assertIsNone(engine.get_state("unknown"))

    def test_relation_can_be_updated_later(self) -> None:
        engine = RCSEngine()
        engine.observe("A", "B", confidence=0.5)
        updated = engine.update_relation("A", "B", confidence=0.9)

        self.assertEqual(updated.confidence, 0.9)
        self.assertEqual(engine.predecessors("B"), ("A",))
        self.assertEqual(engine.successors("A"), ("B",))

    def test_branching_and_cycles(self) -> None:
        engine = RCSEngine()
        engine.observe("A", "C")
        engine.observe("B", "C")
        engine.observe("C", "A")  # cycle must not loop forever

        result = engine.solve_backward("C")

        self.assertIn(("A", "C"), result.paths)
        self.assertIn(("B", "C"), result.paths)

    def test_unknown_target(self) -> None:
        engine = RCSEngine()
        result = engine.solve_backward("nowhere")
        self.assertEqual(result.paths, ())
        self.assertFalse(result.causal_claim)


if __name__ == "__main__":
    unittest.main()
