"""Phase 4 tests: Backward Reasoning Engine."""

import unittest

from rcs.engine import RCSEngine


def chain_engine() -> RCSEngine:
    engine = RCSEngine()
    engine.add_transition("A", "B")
    engine.add_transition("B", "C")
    engine.add_transition("C", "D")
    return engine


class TestPhase4(unittest.TestCase):
    def test_direct_predecessor(self) -> None:
        engine = chain_engine()
        self.assertEqual(engine.get_possible_predecessors("D"), ("C",))

    def test_multi_step_predecessors(self) -> None:
        engine = chain_engine()
        result = engine.solve_backward("D", source="transitions")

        self.assertEqual(result.predecessors, ("C",))
        self.assertEqual(
            [path.states for path in result.paths], [("A", "B", "C", "D")]
        )
        self.assertEqual(result.paths[0].depth, 3)
        self.assertFalse(result.causal_claim)

    def test_multiple_paths_kept(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "C")
        engine.add_transition("B", "C")
        engine.add_transition("X", "A")

        result = engine.solve_backward("C", source="transitions")
        chains = {path.states for path in result.paths}
        self.assertEqual(chains, {("X", "A", "C"), ("B", "C")})
        self.assertEqual(set(result.predecessors), {"A", "B"})

    def test_no_invented_path(self) -> None:
        engine = chain_engine()
        result = engine.solve_backward("A", source="transitions")

        self.assertEqual(result.paths, ())
        self.assertEqual(result.predecessors, ())
        self.assertEqual(result.uncertainty, 1.0)

    def test_cycle_terminates(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("B", "A")
        engine.add_transition("B", "C")

        chains = engine.find_backward_chains("C")
        self.assertIn(("A", "B", "C"), chains)

    def test_max_depth(self) -> None:
        engine = chain_engine()
        paths = engine.find_backward_paths("D", max_depth=2)

        self.assertEqual([p.states for p in paths], [("B", "C", "D")])

    def test_condition_filter(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "C", "X")
        engine.add_transition("B", "C", "Y")

        self.assertEqual(
            engine.get_possible_predecessors("C", condition="X"), ("A",)
        )

    def test_inferred_transitions(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B", inferred=True)

        self.assertEqual(engine.get_possible_predecessors("B"), ())
        self.assertEqual(
            engine.get_possible_predecessors("B", observed_only=False),
            ("A",),
        )

    def test_support_and_explanation(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B", confidence=0.8)
        engine.add_transition("A", "B", confidence=0.6)

        result = engine.solve_backward("B", source="transitions")
        path = result.paths[0]
        self.assertEqual(path.support_counts, (2,))
        self.assertAlmostEqual(path.mean_confidences[0], 0.7)
        explanation = engine.explain_backward_result(result)
        self.assertIn("A -> B", explanation)
        self.assertIn("not reverse probabilities", explanation)

    def test_phase1_solve_backward_unchanged(self) -> None:
        engine = RCSEngine()
        engine.observe("A", "B")
        engine.observe("B", "C")

        result = engine.solve_backward("C")
        self.assertEqual(result.paths, (("A", "B", "C"),))


if __name__ == "__main__":
    unittest.main()
