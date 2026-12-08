"""Phase 5 tests: autonomous world-understanding modules."""

import unittest

from rcs.engine import RCSEngine
from rcs.provenance import KnowledgeKind


class TestPhase5(unittest.TestCase):
    def test_bidirectional(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("B", "C")

        result = engine.bidirectional.analyze("A", "C")
        self.assertTrue(result.reachable)
        self.assertEqual(result.forward_path, ("A", "B", "C"))
        self.assertIn("B", result.meeting_states)
        self.assertFalse(engine.bidirectional.analyze("C", "A").reachable)

    def test_probabilistic_smoothing(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B", "X")
        engine.add_transition("A", "B", "X")
        engine.add_transition("A", "C", "X")

        distribution = engine.probabilistic.estimate_distribution("A", "X")
        by_state = {e.state: e for e in distribution.estimates}
        # Smoothed: never 1.0, unseen successor keeps explicit mass.
        self.assertLess(by_state["B"].probability, 2 / 3 + 0.01)
        self.assertGreater(distribution.unknown_probability, 0.0)
        self.assertEqual(by_state["B"].support, 2)
        total = (
            sum(e.probability for e in distribution.estimates)
            + distribution.unknown_probability
        )
        self.assertAlmostEqual(total, 1.0)

    def test_causal_hypothesis_not_conclusion(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_relation("Z", "A")
        engine.add_relation("Z", "B")

        hypotheses = engine.causal.hypotheses()
        self.assertEqual(len(hypotheses), 1)
        hypothesis = hypotheses[0]
        self.assertFalse(hypothesis.identifiable)
        self.assertEqual(hypothesis.possible_confounders, ("Z",))
        self.assertIs(hypothesis.kind, KnowledgeKind.HYPOTHESIS)

        engine.causal.record_intervention("A", "B")
        self.assertTrue(engine.causal.hypotheses()[0].identifiable)

    def test_concept_discovery(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")
        engine.add_relation("B", "C")
        engine.add_relation("X", "Y")
        engine.add_relation("Y", "Z")
        engine.add_transition("A", "B")
        engine.add_transition("A", "C")
        engine.add_transition("B", "A")

        signatures = {c.signature for c in engine.concepts.discover()}
        self.assertTrue(any(s.startswith("chain:") for s in signatures))
        self.assertIn("branching:one-to-many", signatures)
        self.assertIn("cycle:return", signatures)

    def test_representation_similarity(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")
        engine.add_relation("X", "Y")

        self.assertGreater(engine.representation.similarity("A", "X"), 0.9)
        self.assertEqual(engine.representation.similarity("A", "nowhere"), 0.0)

    def test_self_learning_loop(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("A", "B")

        record = engine.self_learning.observe_and_evaluate("A", "B")
        self.assertTrue(record.correct)
        report = engine.self_learning.evaluate()
        self.assertEqual(report.total, 1)
        self.assertEqual(report.accuracy, 1.0)

    def test_counterfactual_marked(self) -> None:
        engine = RCSEngine()
        engine.add_transition("A", "B", "X")
        engine.add_transition("A", "C", "Y")

        result = engine.counterfactual.what_if(
            "A", actual_condition="X", hypothetical_condition="Y"
        )
        self.assertIs(result.kind, KnowledgeKind.COUNTERFACTUAL)
        states = {e.state for e in result.distribution.estimates}
        self.assertEqual(states, {"C"})

    def test_language_interface(self) -> None:
        engine = RCSEngine()
        engine.language.observe_text("the cat sat")
        engine.language.observe_text("the dog sat")

        self.assertTrue(engine.language.known("cat"))
        similar = dict(engine.language.similar_tokens("cat"))
        self.assertIn("dog", similar)

    def test_research_loop_provenance(self) -> None:
        engine = RCSEngine()
        engine.research_loop.observe_transition("A", "B")
        engine.research_loop.observe_transition("A", "C")
        engine.research_loop.observe_transition("A", "B")

        report = engine.research_loop.run_cycle()
        self.assertEqual(report.provenance_counts["observed"], 3)
        self.assertGreaterEqual(report.provenance_counts["predicted"], 1)
        self.assertEqual(report.evaluation.total, 3)


if __name__ == "__main__":
    unittest.main()
