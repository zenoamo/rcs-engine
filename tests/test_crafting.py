import unittest
from rcs.crafting import discover, similarity
class TestCrafting(unittest.TestCase):
    def test_discovers(self):
        self.assertGreaterEqual(len(discover(200)),3)
    def test_similarity(self):
        self.assertGreater(similarity("wood","plank"),similarity("wood","flint"))
if __name__=="__main__":
    unittest.main()
