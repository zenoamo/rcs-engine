"""Unknown-word inference."""

import unittest

from rcs.unknown import UnknownWordHandler


class TestUnknown(unittest.TestCase):
    def test_infer_category_by_context(self):
        handler = UnknownWordHandler()
        handler.observe("cat", ["animal", "pet", "fur"], "animal")
        handler.observe("dog", ["animal", "pet", "bark"], "animal")
        handler.observe("car", ["vehicle", "road", "wheel"], "vehicle")
        handler.observe("zebra", ["animal", "fur", "stripe"])
        category, confidence, nearest = handler.infer("zebra")
        self.assertEqual(category, "animal")
        self.assertGreater(confidence, 0)


if __name__ == "__main__":
    unittest.main()
