"""Conversational assembly."""

import unittest

from rcs.conversation import ConversationalAgent


class TestConversation(unittest.TestCase):
    def test_talk(self):
        agent = ConversationalAgent()
        agent.teach(["cat", "eats", "fish"], ("cat", "eats", "fish"))
        agent.teach(["dog", "eats", "meat"], ("dog", "eats", "meat"))
        self.assertEqual(agent.talk(["cat", "eats", "?"]), "fish")
        self.assertIn("dog", agent.talk(["dog", "eats", "fish"]))
        self.assertEqual(agent.talk(["zebra", "?"]), "分からない")


if __name__ == "__main__":
    unittest.main()
