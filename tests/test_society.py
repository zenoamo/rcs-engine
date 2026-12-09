import unittest
from rcs.society import Society
class TestSociety(unittest.TestCase):
    def test_run(self):
        r=Society().run(50); self.assertTrue(r["roles"])
if __name__=="__main__":
    unittest.main()
