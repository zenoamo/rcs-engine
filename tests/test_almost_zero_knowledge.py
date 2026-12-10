import random
import unittest

from rcs.almost_zero_knowledge import (
    learn_almost_zero_knowledge,
    reconstruct,
    share,
    verify_commitment,
)

TRAIN = (
    [("cup", "contains", "water")] * 8
    + [("box", "contains", "toy")] * 6
    + [("cat", "on", "mat")] * 2
    + [("dog", "near", "tree")]
)
TEST = [("jar", "contains", "jam")] * 7 + [("bird", "on", "branch")] * 3
CANDIDATES = ["contains", "on", "near"]


class TestAlmostZeroKnowledge(unittest.TestCase):
    def test_shares_reconstruct_and_single_share_hides_value(self):
        rng = random.Random(0)
        shares = share(42, 3, rng)
        self.assertEqual(reconstruct(shares), 42)
        self.assertNotEqual(shares[0], 42)
        self.assertNotEqual(reconstruct(shares[:2]), 42)

    def test_discovers_concept_and_threshold_bit(self):
        transcript, concept, _, _ = learn_almost_zero_knowledge(
            TRAIN, TEST, CANDIDATES, threshold=0.5, rng=random.Random(1)
        )
        self.assertEqual(concept, "contains")
        self.assertTrue(transcript.threshold_met)

    def test_threshold_bit_can_be_false(self):
        transcript, _, _, _ = learn_almost_zero_knowledge(
            TRAIN, TEST, CANDIDATES, threshold=0.9, rng=random.Random(1)
        )
        self.assertFalse(transcript.threshold_met)

    def test_public_transcript_leaks_no_concept_or_counts(self):
        transcript, concept, _, _ = learn_almost_zero_knowledge(
            TRAIN, TEST, CANDIDATES, rng=random.Random(2)
        )
        public = repr(transcript)
        self.assertNotIn(concept, public)
        # No field carries an exact count or exact support value.
        self.assertFalse(hasattr(transcript, "count"))
        self.assertFalse(hasattr(transcript, "support"))
        self.assertIsInstance(transcript.threshold_met, bool)

    def test_commitment_opening_and_tamper(self):
        transcript, concept, _, concept_salt = learn_almost_zero_knowledge(
            TRAIN, TEST, CANDIDATES, rng=random.Random(3)
        )
        self.assertTrue(
            verify_commitment(concept, concept_salt, transcript.concept_commitment)
        )
        self.assertFalse(
            verify_commitment("on", concept_salt, transcript.concept_commitment)
        )


if __name__ == "__main__":
    unittest.main()
