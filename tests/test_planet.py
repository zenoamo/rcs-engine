import unittest
from rcs.planet import Planet
class TestPlanet(unittest.TestCase):
    def test_year(self):
        r=Planet().run(365); self.assertEqual(r["days"],365)
        self.assertGreater(r["temp_max"],r["temp_min"])
if __name__=="__main__":
    unittest.main()
