import unittest
from rcs.civilization import simulate
class TestCiv(unittest.TestCase):
    def test_emerges(self):
        r=simulate(); self.assertGreaterEqual(len(r["discovered"]),5)
if __name__=="__main__":
    unittest.main()
