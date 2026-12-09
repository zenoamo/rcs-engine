"""Structural Distillation: audit an LLM-style answer against evidence."""
from rcs.structural_distillation import audit

EVIDENCE = {
    "paper": (
        "水は液体である。"
        "一部の鳥は渡り鳥である。"
        "薬Aは症状と相関する。"
        "塔の高さは100メートルである。"
    )
}

ANSWER = (
    "水は液体である。"          # supported
    "すべての鳥は渡り鳥である。"  # overgeneralized
    "薬Aは症状を引き起こす。"    # causal overclaim
    "塔の高さは200メートルである。"  # numeric contradiction
    "月はチーズである。"          # unsupported
)

if __name__ == "__main__":
    report = audit(ANSWER, EVIDENCE)
    for finding in report.findings:
        print(finding.verdict, "|", finding.claim.text,
              "|", "; ".join(finding.reasons))
    print(report.summary())
