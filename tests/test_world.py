import unittest
from rcs.world import World
class TestWorld(unittest.TestCase):
    def test_runs(self):
        r=World().run(500)
        self.assertEqual(r["time"],500)
    def test_day_night(self):
        w=World(); self.assertTrue(w.is_day); w.time=20; self.assertFalse(w.is_day)
if __name__=="__main__":
    unittest.main()
