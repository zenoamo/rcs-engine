"""Agency parts: planner, curiosity, grounding, models, memory."""

import unittest

from rcs.engine import RCSEngine


class TestAgency(unittest.TestCase):
    def setUp(self):
        self.engine = RCSEngine()

    def test_planner_finds_path_to_goal(self):
        self.engine.add_transition("A", "B", condition="push")
        self.engine.add_transition("B", "C", condition="push")
        plan = self.engine.planner.plan("A", "C")
        self.assertEqual(plan, (("A", "push"), ("B", "push")))
        self.assertIsNone(self.engine.planner.plan("C", "A"))

    def test_curiosity_seeks_errors_and_unknowns(self):
        self.engine.curiosity.record("known", True)
        self.engine.curiosity.record("hard", False)
        self.assertEqual(
            self.engine.curiosity.most_curious(["known", "hard"]),
            "hard",
        )
        self.assertEqual(
            self.engine.curiosity.most_curious(["known", "new"]), "new"
        )

    def test_grounding_and_self_model(self):
        for _ in range(3):
            self.engine.grounding.observe("inu", "dog-concept")
        self.engine.grounding.observe("inu", "cat-concept")
        concept, confidence = self.engine.grounding.ground("inu")
        self.assertEqual(concept, "dog-concept")
        self.assertGreater(confidence, 0.5)
        self.assertFalse(self.engine.self_model.knows("physics"))
        for _ in range(9):
            self.engine.self_model.record("physics", True)
        self.engine.self_model.record("physics", False)
        self.assertTrue(self.engine.self_model.knows("physics"))

    def test_memory_other_agent_and_meta(self):
        self.engine.long_term_memory.store({"rain", "umbrella"}, "wet day")
        self.engine.long_term_memory.store({"sun"}, "bright day")
        self.assertEqual(
            self.engine.long_term_memory.recall({"rain"})[0], "wet day"
        )
        self.engine.other_agents.observe_choice("bob", "lunch", "ramen")
        self.engine.other_agents.observe_choice("bob", "lunch", "ramen")
        self.assertEqual(
            self.engine.other_agents.predict_choice("bob", "lunch"),
            "ramen",
        )
        for n in (100, 80, 40, 30):
            self.engine.meta_learner.record_episode(n)
        self.assertTrue(self.engine.meta_learner.improving())


if __name__ == "__main__":
    unittest.main()
