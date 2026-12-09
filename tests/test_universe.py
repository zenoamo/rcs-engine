import unittest
from rcs.universe import Universe
class TestUniverse(unittest.TestCase):
    def test_runs(self):
        r=Universe(n=20).run(100); self.assertEqual(r["particles"],20)
    def test_gravity_clusters(self):
        weak=Universe(G=0.0).run(500)["spread"]
        strong=Universe(G=2.0).run(500)["spread"]
        self.assertLess(strong,weak)
if __name__=="__main__":
    unittest.main()
