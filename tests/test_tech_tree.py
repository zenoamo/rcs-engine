import unittest
from rcs.tech_tree import simulate, TECH
class TestTech(unittest.TestCase):
    def test_full_tree(self):
        self.assertEqual(len(simulate()),len(TECH))
if __name__=="__main__":
    unittest.main()
