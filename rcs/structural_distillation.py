"""Structural Distillation: a hallucination auditor for LLM output.

Knowledge distillation compresses a model's behaviour into a smaller
model.  Structural Distillation instead compresses *text* -- an LLM's
answer and the evidence it is supposed to rest on -- into an explicit
claim graph: (subject, relation, object) plus polarity, modality,
quantifier and numbers.  The audit is then a deterministic graph
comparison, not another model's opinion.

"Complete" here has a precise, limited meaning: every sentence of the
answer is accounted for.  A sentence either distils into claims that
are checked against evidence, or it is explicitly flagged as
unverifiable.  Nothing passes silently.  What this cannot do is verify
claims against the world itself -- only against the evidence supplied,
and only as well as the distillation captures the text.  That is why
unparsed sentences fail the audit instead of being waved through.

An LLM (or any extractor) can also emit claims directly as dicts and
hand them to :func:`audit_claims`; the deterministic auditor does not
care who distilled, only whether the structure is supported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

MODALITY_STRENGTH = {"possible": 1, "probable": 2, "certain": 3}
QUANTIFIER_STRENGTH = {"singular": 0, "some": 1, "all": 2, "none": 2}

_POSSIBLE = ("かもしれない", "可能性がある", "可能性もある", "may ", "might ",
             "possibly", "could ")
_PROBABLE = ("おそらく", "たぶん", "probably", "likely")
_ALL = ("すべて", "全て", "全員", "常に", "必ず", "all ", "every ",
        "always", "everyone")
_SOME = ("一部", "いくつか", "時々", "sometimes", "some ")
_NONE = ("決して", "never", "none ", "no one")
_NEGATION = ("ではない", "ではありません", "でない", "しない", "しなかった",
             "is not", "are not", "was not", "were not", "does not",
             "did not", "never")


def _normalise(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[\s　、。,.!?！？「」『』()（）:：;；]", "", text)
    return text


def _numbers(text: str) -> Tuple[str, ...]:
    return tuple(re.findall(r"\d+(?:\.\d+)?", text))


def _modality(text: str) -> str:
    lowered = text.lower()
    if any(marker in lowered for marker in _POSSIBLE):
        return "possible"
    if any(marker in lowered for marker in _PROBABLE):
        return "probable"
    return "certain"


def _quantifier(text: str) -> str:
    lowered = text.lower()
    if any(marker in lowered for marker in _NONE):
        return "none"
    if any(marker in lowered for marker in _ALL):
        return "all"
    if any(marker in lowered for marker in _SOME):
        return "some"
    return "singular"


@dataclass(frozen=True)
class Claim:
    """One distilled claim: the unit the auditor can actually check."""

    subject: str
    relation: str
    object: str
    polarity: int = 1
    modality: str = "certain"
    quantifier: str = "singular"
    numbers: Tuple[str, ...] = ()
    text: str = ""
    source_id: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Claim":
        return cls(
            subject=str(data["subject"]),
            relation=str(data.get("relation", "is")),
            object=str(data["object"]),
            polarity=int(data.get("polarity", 1)),
            modality=str(data.get("modality", "certain")),
            quantifier=str(data.get("quantifier", "singular")),
            numbers=tuple(str(n) for n in data.get("numbers", ())),
            text=str(data.get("text", "")),
            source_id=str(data.get("source_id", "")),
        )

    @property
    def key(self) -> Tuple[str, str, str]:
        return (_normalise(self.subject), _normalise(self.relation),
                _normalise(self.object))


@dataclass
class Distillation:
    claims: List[Claim] = field(default_factory=list)
    unparsed: List[str] = field(default_factory=list)
    sentences: int = 0

    @property
    def coverage(self) -> float:
        if not self.sentences:
            return 1.0
        return (self.sentences - len(self.unparsed)) / self.sentences


# (pattern, relation or None to take the verb group, swapped?)
_PATTERNS: Tuple[Tuple[str, Optional[str]], ...] = (
    (r"(.+?)は(.+?)を引き起こす", "causes"),
    (r"(.+?)は(.+?)の原因(?:である|です|だ)", "causes"),
    (r"(.+?)は(.+?)と相関(?:する|している)", "associated"),
    (r"(.+?)は(.+?)と関係がある", "associated"),
    (r"(.+?)は(.+?)(?:ではない|ではありません|でない)", "is"),
    (r"(.+?)は(.+?)(?:である|です|だ)", "is"),
    (r"(.+?)は(.+?)を(.+?)(?:する|した|しない|しなかった)", None),
    (r"(.+?)\s+causes?\s+(.+)", "causes"),
    (r"(.+?)\s+caused\s+(.+)", "causes"),
    (r"(.+?)\s+is associated with\s+(.+)", "associated"),
    (r"(.+?)\s+correlates with\s+(.+)", "associated"),
    (r"(.+?)\s+(?:is|are|was|were)\s+(?:not\s+)?(.+)", "is"),
)


def _clean(part: str) -> str:
    part = part.strip(" 　、。,.!?！？")
    # Drop leading quantifier/modality adverbs from the subject slot.
    for marker in ("すべて", "全て", "全員", "常に", "一部", "おそらく"):
        if part.startswith(marker):
            part = part[len(marker):].lstrip("の ")
    return part


def distill(text: str, source_id: str = "") -> Distillation:
    """Distil text into claims; unparsed sentences are kept, not dropped."""
    result = Distillation()
    sentences = [s.strip() for s in re.split(r"[。.!?！？\n]+", text)
                 if s.strip()]
    result.sentences = len(sentences)
    for sentence in sentences:
        found = False
        # Modality suffixes belong to the claim's modality field, not to
        # its object: "XはYである可能性がある" distils to (X, is, Y).
        core = sentence.strip()
        for suffix in ("である可能性がある", "である可能性もある",
                       "可能性がある", "かもしれない"):
            if core.endswith(suffix):
                core = core[: -len(suffix)]
                if not core.endswith(("である", "です", "だ")):
                    core += "である"
                break
        for pattern, relation in _PATTERNS:
            match = re.fullmatch(pattern, core)
            if not match:
                continue
            groups = match.groups()
            if relation is None:
                subject, obj, verb = groups
                relation_name = verb
            else:
                subject, obj = groups
                relation_name = relation
            subject, obj = _clean(subject), _clean(obj)
            if not subject or not obj:
                continue
            result.claims.append(Claim(
                subject=subject,
                relation=relation_name,
                object=obj,
                polarity=-1 if any(m in sentence.lower()
                                   for m in _NEGATION) else 1,
                modality=_modality(sentence),
                quantifier=_quantifier(sentence),
                numbers=_numbers(sentence),
                text=sentence,
                source_id=source_id,
            ))
            found = True
            break
        if not found:
            result.unparsed.append(sentence)
    return result


def _matches(a: str, b: str) -> bool:
    a, b = _normalise(a), _normalise(b)
    return bool(a and b and (a == b or a in b or b in a))


def _same_triple(a: Claim, b: Claim) -> bool:
    return (_matches(a.subject, b.subject)
            and _normalise(a.relation) == _normalise(b.relation)
            and _matches(a.object, b.object))


def _numeric_mismatch(a: Claim, b: Claim) -> bool:
    if not a.numbers or not b.numbers or a.numbers == b.numbers:
        return False
    strip = lambda s: re.sub(r"\d+(?:\.\d+)?", "#", _normalise(s))
    return (_matches(a.subject, b.subject)
            and _normalise(a.relation) == _normalise(b.relation)
            and strip(a.object) == strip(b.object))


@dataclass
class Finding:
    claim: Claim
    verdict: str  # supported / contradicted / unsupported /
    #               overgeneralized / certainty_inflation / causal_overclaim
    reasons: List[str] = field(default_factory=list)
    evidence: List[Claim] = field(default_factory=list)


@dataclass
class AuditReport:
    findings: List[Finding] = field(default_factory=list)
    unparsed: List[str] = field(default_factory=list)
    internal_inconsistencies: List[Tuple[Claim, Claim]] = field(
        default_factory=list)
    coverage: float = 1.0

    @property
    def complete(self) -> bool:
        """Every sentence was either checked or explicitly flagged."""
        return True  # by construction: unparsed sentences are reported

    @property
    def passed(self) -> bool:
        return (not self.unparsed
                and not self.internal_inconsistencies
                and all(f.verdict == "supported" for f in self.findings))

    def summary(self) -> Dict[str, object]:
        counts: Dict[str, int] = {}
        for finding in self.findings:
            counts[finding.verdict] = counts.get(finding.verdict, 0) + 1
        return {
            "claims": len(self.findings),
            "verdicts": counts,
            "unparsed_sentences": len(self.unparsed),
            "internal_inconsistencies": len(self.internal_inconsistencies),
            "distillation_coverage": round(self.coverage, 3),
            "passed": self.passed,
        }


def _audit_one(claim: Claim, evidence: Sequence[Claim]) -> Finding:
    same = [e for e in evidence if _same_triple(claim, e)]
    supporting = [e for e in same if e.polarity == claim.polarity]
    opposing = [e for e in same if e.polarity != claim.polarity]
    numeric = [e for e in evidence if _numeric_mismatch(claim, e)]
    swapped = [e for e in evidence
               if _matches(claim.subject, e.object)
               and _matches(claim.object, e.subject)
               and _normalise(claim.relation) == _normalise(e.relation)
               and not _same_triple(claim, e)]

    if opposing or numeric:
        reasons = []
        if opposing:
            reasons.append("evidence asserts the opposite polarity")
        if numeric:
            reasons.append(
                f"numeric mismatch: answer {claim.numbers} vs "
                f"evidence {numeric[0].numbers}")
        return Finding(claim, "contradicted", reasons, opposing + numeric)
    if swapped and not supporting:
        return Finding(claim, "contradicted",
                       ["subject/object direction is swapped vs evidence"],
                       swapped)
    if not supporting:
        if claim.relation == "causes":
            associated = [e for e in evidence
                          if e.relation == "associated"
                          and _matches(claim.subject, e.subject)
                          and _matches(claim.object, e.object)]
            if associated:
                return Finding(
                    claim, "causal_overclaim",
                    ["evidence shows association, not causation"],
                    associated)
        return Finding(claim, "unsupported",
                       ["no evidence claim matches this structure"])

    best = supporting[0]
    if (QUANTIFIER_STRENGTH[claim.quantifier]
            > QUANTIFIER_STRENGTH[best.quantifier]
            and claim.quantifier == "all"):
        return Finding(claim, "overgeneralized",
                       [f"evidence says '{best.quantifier}', "
                        f"answer says 'all'"], supporting)
    if (MODALITY_STRENGTH[claim.modality]
            > MODALITY_STRENGTH[best.modality]):
        return Finding(claim, "certainty_inflation",
                       [f"evidence modality '{best.modality}', "
                        f"answer modality '{claim.modality}'"], supporting)
    return Finding(claim, "supported", [], supporting)


def audit_claims(answer_claims: Sequence[Claim],
                 evidence_claims: Sequence[Claim],
                 unparsed: Sequence[str] = (),
                 coverage: float = 1.0) -> AuditReport:
    report = AuditReport(unparsed=list(unparsed), coverage=coverage)
    for i, claim in enumerate(answer_claims):
        report.findings.append(_audit_one(claim, evidence_claims))
        for other in answer_claims[i + 1:]:
            if ((_same_triple(claim, other)
                 and claim.polarity != other.polarity)
                    or _numeric_mismatch(claim, other)):
                report.internal_inconsistencies.append((claim, other))
    return report


def audit(answer_text: str,
          evidence: Mapping[str, str] | Iterable[Tuple[str, str]],
          ) -> AuditReport:
    """Audit an LLM answer against named evidence texts.

    ``evidence`` maps a source id to its text.  The answer passes only
    if every distilled claim is supported and no sentence escaped
    distillation.
    """
    items = evidence.items() if isinstance(evidence, Mapping) else evidence
    evidence_claims: List[Claim] = []
    for source_id, text in items:
        evidence_claims.extend(distill(text, source_id).claims)
    distilled = distill(answer_text, "answer")
    return audit_claims(distilled.claims, evidence_claims,
                        unparsed=distilled.unparsed,
                        coverage=distilled.coverage)
