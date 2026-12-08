"""Dialogue layer: induction, composition, answering."""

import unittest

from rcs.dialogue import DialogueEngine


class TestDialogue(unittest.TestCase):
    def setUp(self):
        self.d = DialogueEngine()
        self.d.learn_sentence(["cat", "chases", "mouse"],
                              ("cat", "chases", "mouse"))
        self.d.learn_sentence(["dog", "chases", "cat"],
                              ("dog", "chases", "cat"))
        self.d.learn_sentence(["cat", "eats", "fish"],
                              ("cat", "eats", "fish"))

    def test_roles_induced_and_parse_composes(self):
        self.assertEqual(self.d.role_of("cat"), "subject")
        self.assertEqual(
            self.d.parse(["dog", "eats", "fish"]),
            ("dog", "eats", "fish"),
        )

    def test_answer_and_intention(self):
        self.assertEqual(self.d.answer(["cat", "eats"]), "fish")
        self.assertEqual(self.d.intention(["who", "eats", "?"]),
                         "question")
        self.assertEqual(self.d.generate(("cat", "eats", "fish")),
                         "cat eats fish")


if __name__ == "__main__":
    unittest.main()
