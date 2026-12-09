import unittest

from rcs.structural_distillation import Claim, audit, audit_claims, distill

EVIDENCE = {
    "source1": (
        "水は液体である。"
        "一部の鳥は渡り鳥である。"
        "薬Aは症状と相関する。"
        "塔の高さは100メートルである。"
        "彗星は氷である可能性がある。"
    )
}


class TestStructuralDistillation(unittest.TestCase):
    def verdicts(self, answer):
        report = audit(answer, EVIDENCE)
        return report, [f.verdict for f in report.findings]

    def test_supported_claim_passes(self):
        report, verdicts = self.verdicts("水は液体である。")
        self.assertEqual(verdicts, ["supported"])
        self.assertTrue(report.passed)

    def test_negation_flip_is_contradicted(self):
        _, verdicts = self.verdicts("水は液体ではない。")
        self.assertEqual(verdicts, ["contradicted"])

    def test_numeric_mismatch_is_contradicted(self):
        _, verdicts = self.verdicts("塔の高さは200メートルである。")
        self.assertEqual(verdicts, ["contradicted"])

    def test_overgeneralization_is_flagged(self):
        _, verdicts = self.verdicts("すべての鳥は渡り鳥である。")
        self.assertEqual(verdicts, ["overgeneralized"])

    def test_certainty_inflation_is_flagged(self):
        _, verdicts = self.verdicts("彗星は氷である。")
        self.assertEqual(verdicts, ["certainty_inflation"])

    def test_causal_overclaim_from_association(self):
        _, verdicts = self.verdicts("薬Aは症状を引き起こす。")
        self.assertEqual(verdicts, ["causal_overclaim"])

    def test_unsupported_claim_is_flagged(self):
        _, verdicts = self.verdicts("月はチーズである。")
        self.assertEqual(verdicts, ["unsupported"])

    def test_unparsed_sentence_never_passes_silently(self):
        report, _ = self.verdicts("水は液体である。なんとなくすごい感じがする。")
        self.assertEqual(len(report.unparsed), 1)
        self.assertFalse(report.passed)
        self.assertLess(report.coverage, 1.0)

    def test_internal_inconsistency_is_flagged(self):
        report, _ = self.verdicts("水は液体である。水は液体ではない。")
        self.assertEqual(len(report.internal_inconsistencies), 1)
        self.assertFalse(report.passed)

    def test_direction_swap_is_contradicted(self):
        answer = [Claim("症状", "causes", "薬A")]
        evidence = [Claim("薬A", "causes", "症状", source_id="s")]
        report = audit_claims(answer, evidence)
        self.assertEqual(report.findings[0].verdict, "contradicted")

    def test_structured_claims_from_an_extractor(self):
        answer = [Claim.from_dict(
            {"subject": "水", "relation": "is", "object": "液体"})]
        evidence = distill(EVIDENCE["source1"], "source1").claims
        report = audit_claims(answer, evidence)
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
