import unittest
from rcs.planet_systems import Atmosphere, Ocean, Tectonics, Evolution
class TestSystems(unittest.TestCase):
    def test_all(self):
        self.assertIsInstance(Atmosphere().wind(0.2),float)
        self.assertIsInstance(Ocean().current(0.2,20),float)
        self.assertEqual(len(Tectonics().step()),7)
        self.assertIsInstance(Evolution().generation(),float)
if __name__=="__main__":
    unittest.main()
