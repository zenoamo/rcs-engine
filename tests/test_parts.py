"""Analogy, intervention, refinement, consolidation."""

import unittest

from rcs.concept import LatentConcept
from rcs.engine import RCSEngine


class TestParts(unittest.TestCase):
    def setUp(self):
        self.engine = RCSEngine()

    def test_analogy_transfers_structure(self):
        source = [("sun", "attracts", "planet"), ("planet", "orbits", "sun")]
        target = [("nucleus", "attracts", "electron")]
        result = self.engine.analogy.map_domains(source, target)
        self.assertEqual(result.mapping["sun"], "nucleus")
        self.assertIn(("electron", "orbits", "nucleus"), result.transferred)

    def test_intervention_separates_hypotheses(self):
        hypotheses = {
            "causal": {"push": "moves", "wait": "stays"},
            "coincidence": {"push": "stays", "wait": "stays"},
        }
        experiment = self.engine.intervention.plan(hypotheses)
        self.assertEqual(experiment.intervention, "push")
        survivors = self.engine.intervention.eliminate(
            hypotheses, "push", "moves"
        )
        self.assertEqual(survivors, ("causal",))

    def test_concept_split_and_merge(self):
        concept = LatentConcept(
            concept_id="c1",
            structure=("a", "b"),
            examples=(("a", "b"),),
            exceptions=(("a", "x"),),
        )
        children = self.engine.refiner.split(concept)
        self.assertGreaterEqual(len(children), 2)
        merged = self.engine.refiner.merge(
            LatentConcept("c1", ("a", "b"), (("a", "b"),)),
            LatentConcept("c2", ("a", "c"), (("a", "c"),)),
        )
        self.assertEqual(merged.structure, ("a", "*"))

    def test_consolidation_compresses_and_prunes(self):
        observations = [("A", None, "B")] * 5 + [("X", None, "Y")]
        report = self.engine.consolidator.consolidate(observations)
        self.assertEqual(report.patterns_after, 1)
        self.assertEqual(report.pruned, 1)
        self.assertLess(report.compression_ratio, 0.5)


if __name__ == "__main__":
    unittest.main()
