"""Phase 6-9 tests."""

import unittest

from rcs.engine import RCSEngine


class TestPhase6(unittest.TestCase):
    def test_empirical_vs_posterior(self):
        engine = RCSEngine()
        for _ in range(7):
            engine.add_transition("A", "B")
        for _ in range(3):
            engine.add_transition("A", "C")
        dist = engine.probabilistic.estimate_distribution("A")
        by = {e.state: e for e in dist.estimates}
        self.assertAlmostEqual(by["B"].empirical_probability, 0.7)
        self.assertNotAlmostEqual(by["B"].probability, 0.7)

    def test_no_data_and_unknown(self):
        engine = RCSEngine()
        dist = engine.probabilistic.estimate_distribution("nowhere")
        self.assertEqual(dist.total_observations, 0)
        self.assertIn("observation_shortage", dist.uncertainty_kinds)
        self.assertEqual(dist.unknown_probability, 1.0)

    def test_multi_step_and_backward(self):
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("B", "C")
        result = engine.probabilistic.multi_step_probability(("A", "B", "C"))
        self.assertIn("markov", result["assumptions"])
        no_prior = engine.probabilistic.backward_probability("A", "B")
        self.assertIsNone(no_prior["probability"])
        self.assertEqual(no_prior["support"], 1)
        with_prior = engine.probabilistic.backward_probability(
            "A", "B", prior={"A": 0.5, "X": 0.5}
        )
        self.assertIsNotNone(with_prior["probability"])


class TestPhase7(unittest.TestCase):
    def test_hypothesis_fields_and_scm(self):
        engine = RCSEngine()
        engine.add_transition("A", "B")
        engine.add_transition("A", "C")
        hypotheses = engine.causal.hypotheses()
        ab = [h for h in hypotheses if h.effect == "B"][0]
        self.assertEqual(ab.contradicting, 1)
        self.assertTrue(ab.alternative_explanations)
        self.assertFalse(ab.identifiable)
        scm = engine.causal.scm()
        self.assertIn(("A", "B"), scm.edges)
        intervention = engine.causal.intervention_prediction("A", "B")
        self.assertEqual(intervention["kind"], "intervention")
        self.assertFalse(intervention["identifiable"])


class TestPhase8(unittest.TestCase):
    def _engine_with_chains(self):
        engine = RCSEngine()
        for chain in (("X", "Y", "Z"), ("P", "Q", "R"), ("M", "N", "O")):
            engine.add_relation(chain[0], chain[1])
            engine.add_relation(chain[1], chain[2])
        return engine

    def test_concept_generalization_to_novel_data(self):
        engine = self._engine_with_chains()
        concepts = engine.concepts.form_concepts()
        self.assertTrue(concepts)
        concept = concepts[0]
        # Novel example not used in discovery.
        self.assertTrue(concept.applies_to(("S", "T", "U")))
        revised = concept.revise(("S", "T", "U"), applied=True)
        self.assertIn(("S", "T", "U"), revised.examples)
        exception = concept.revise(("S", "T"), applied=False)
        self.assertEqual(len(exception.exceptions), 1)
        self.assertIn("exception_rate", concept.quality())


class TestPhase9(unittest.TestCase):
    def test_prediction_tracking_and_revision(self):
        engine = RCSEngine()
        engine.add_transition("A", "B")
        record = engine.self_learning.observe_and_evaluate("A", "C")
        self.assertFalse(record.correct)
        self.assertEqual(record.prediction_id, 0)
        self.assertTrue(engine.self_learning.error_analysis(record))
        status = engine.self_learning.revise_hypothesis(
            "A->B", supported=False
        )
        self.assertEqual(status.value, "weakened")
        self.assertGreater(engine.self_learning.model_version, 1)
        suggestions = engine.self_learning.suggest_observation(("A", "Z"))
        self.assertEqual(suggestions[0][0], "Z")

    def test_unified_cycle(self):
        engine = RCSEngine()
        engine.add_relation("X", "Y")
        engine.add_relation("Y", "Z")
        engine.add_relation("P", "Q")
        engine.add_relation("Q", "R")
        report = engine.research_loop.unified_cycle("A", "B")
        self.assertEqual(report.provenance_counts["observed"], 1)
        self.assertEqual(report.evaluation.total, 1)


if __name__ == "__main__":
    unittest.main()
