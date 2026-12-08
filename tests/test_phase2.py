"""Phase 2 tests: Relation Engine chaining and pattern detection."""

import unittest

from rcs.engine import RCSEngine


class TestPhase2(unittest.TestCase):
    def test_register_multiple_relations(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B", observed_from="sensor-1")
        engine.add_relation("B", "C", "unknown_relation_type")

        relations = engine.get_relations()
        self.assertEqual(len(relations), 2)
        self.assertEqual(relations[0].observed_from, "sensor-1")
        self.assertIsNotNone(relations[0].created_at)
        self.assertFalse(relations[0].inferred)
        # States are registered with the State Engine too.
        self.assertIsNotNone(engine.get_state("C"))

    def test_neighbors(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")
        engine.add_relation("C", "B")
        engine.add_relation("B", "D")

        self.assertEqual(engine.get_neighbors("B", direction="incoming"), ("A", "C"))
        self.assertEqual(engine.get_neighbors("B", direction="outgoing"), ("D",))
        self.assertEqual(set(engine.get_neighbors("B")), {"A", "C", "D"})
        self.assertEqual(len(engine.get_relations("B")), 3)

    def test_chain_path(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")
        engine.add_relation("B", "C")
        engine.add_relation("C", "D")

        self.assertEqual(engine.find_path("A", "D"), ("A", "B", "C", "D"))

    def test_multiple_paths(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")
        engine.add_relation("A", "C")
        engine.add_relation("B", "D")
        engine.add_relation("C", "D")

        paths = engine.find_all_paths("A", "D")
        self.assertEqual(set(paths), {("A", "B", "D"), ("A", "C", "D")})

    def test_common_pattern(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")
        engine.add_relation("B", "C")
        engine.add_relation("X", "Y")
        engine.add_relation("Y", "Z")

        patterns = engine.detect_common_patterns()
        self.assertEqual(len(patterns), 1)
        pattern = patterns[0]
        self.assertEqual(pattern.length, 3)
        self.assertEqual(pattern.support, 2)
        self.assertEqual(set(pattern.examples), {("A", "B", "C"), ("X", "Y", "Z")})

    def test_no_invented_path(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")

        self.assertIsNone(engine.find_path("B", "A"))
        self.assertEqual(engine.find_all_paths("A", "Z"), ())

    def test_cycle_does_not_loop(self) -> None:
        engine = RCSEngine()
        engine.add_relation("A", "B")
        engine.add_relation("B", "A")
        engine.add_relation("B", "C")

        self.assertEqual(engine.find_path("A", "C"), ("A", "B", "C"))
        self.assertEqual(engine.find_all_paths("A", "C"), (("A", "B", "C"),))
        engine.detect_common_patterns()  # must terminate

    def test_inferred_relation_is_marked(self) -> None:
        engine = RCSEngine()
        relation = engine.add_relation("A", "C", inferred=True, confidence=0.4)

        self.assertTrue(relation.inferred)
        self.assertEqual(relation.confidence, 0.4)


if __name__ == "__main__":
    unittest.main()
