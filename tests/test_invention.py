import random
import unittest

from rcs.invention import evaluate, invent, random_assembly, recombine


class TestOpenEndedInvention(unittest.TestCase):
    def test_no_technology_tree_is_needed_for_multiple_capabilities(self):
        archive = invent(generations=45, population=180, seed=7)
        useful = [name for name, item in archive.items() if item["score"] >= 0.25]
        self.assertGreaterEqual(len(useful), 6, archive)

    def test_recombination_combines_parent_substructures(self):
        rng = random.Random(1)
        a = random_assembly(rng)
        b = random_assembly(rng)
        child = recombine(a, b, rng)
        self.assertGreaterEqual(len(child.parts), 2)
        self.assertIn("best", evaluate(child))


if __name__ == "__main__":
    unittest.main()
