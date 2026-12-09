import unittest
from rcs.dynamics import local_chunks, topology_signature, boundary_search

class TestDynamics(unittest.TestCase):
    def test_chunks(self):
        cells={(0,0),(1,0),(2,0)}
        self.assertTrue(local_chunks(cells))
    def test_support_signature(self):
        cells={(x,3) for x in range(5)}
        self.assertEqual(topology_signature(cells,2)["stop_height"],4)
    def test_boundary_found(self):
        cells={(x,3) for x in range(3)}
        _,b=boundary_search(cells,list(range(6)))
        self.assertTrue(b)

if __name__=="__main__":
    unittest.main()
