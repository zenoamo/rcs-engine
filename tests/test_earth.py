import unittest
from rcs.earth import run
class TestEarth(unittest.TestCase):
    def test_run(self):
        r=run(10); self.assertEqual(r["years"],10)
if __name__=="__main__":
    unittest.main()
