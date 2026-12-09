"""Semantic layer."""

import unittest

from rcs.semantics import SemanticGraph


class TestSemantics(unittest.TestCase):
    def test_extract_and_describe(self):
        graph = SemanticGraph()
        learned = graph.learn_text(
            "パリは世界屈指の観光都市です。地理学は学問です。"
        )
        self.assertEqual(learned, 2)
        self.assertEqual(
            graph.describe("パリ"), "パリは世界屈指の観光都市です"
        )
        self.assertEqual(graph.describe("未知"), "分からない")


if __name__ == "__main__":
    unittest.main()
