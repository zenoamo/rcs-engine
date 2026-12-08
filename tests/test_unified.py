"""Unified engine: six domains in one core."""

import unittest

from rcs.unified import UnifiedEngine


class TestUnified(unittest.TestCase):
    def test_physics_and_time(self):
        engine = UnifiedEngine()
        engine.add_body("ball", 0, 10)
        engine.mark("drop")
        engine.step(0.5)
        self.assertLess(engine.bodies["ball"].y, 10)
        engine.mark("landed-check")
        self.assertTrue(engine.before("drop", "landed-check"))

    def test_social_language_value_body(self):
        engine = UnifiedEngine()
        engine.set_belief("bob", "rain", 0.8)
        engine.observe_norm("help", True)
        engine.observe_norm("help", True)
        self.assertEqual(engine.norm_score("help"), 2)
        engine.learn_word("inu", "dog")
        self.assertEqual(engine.referent("inu"), "dog")
        engine.set_value("ramen", 10)
        engine.set_value("salad", 3)
        self.assertEqual(engine.choose(["ramen", "salad"]), "ramen")
        engine.add_body("me", 0, 0)
        engine.act("me", 1, 2)
        self.assertEqual(engine.bodies["me"].vx, 1)
        engine.sense("temp", 36.5)
        self.assertEqual(engine.sensors["temp"], 36.5)


if __name__ == "__main__":
    unittest.main()
