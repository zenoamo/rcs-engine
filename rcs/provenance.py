"""Knowledge provenance: where every piece of information came from.

Observed facts, inferences, predictions, hypotheses and counterfactuals
must never be silently mixed. Every engine that produces new
information can record it here with its kind, source and confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class KnowledgeKind(Enum):
    OBSERVED = "observed"
    INFERRED = "inferred"
    PREDICTED = "predicted"
    HYPOTHESIS = "hypothesis"
    COUNTERFACTUAL = "counterfactual"


@dataclass(frozen=True)
class ProvenanceRecord:
    kind: KnowledgeKind
    subject: str
    source: str
    confidence: float = 1.0
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ProvenanceLog:
    """Append-only log classifying information by origin."""

    def __init__(self) -> None:
        self._records: list[ProvenanceRecord] = []

    def record(
        self,
        kind: KnowledgeKind,
        subject: str,
        source: str,
        confidence: float = 1.0,
    ) -> ProvenanceRecord:
        entry = ProvenanceRecord(
            kind=kind, subject=subject, source=source, confidence=confidence
        )
        self._records.append(entry)
        return entry

    def by_kind(
        self, kind: KnowledgeKind
    ) -> tuple[ProvenanceRecord, ...]:
        return tuple(r for r in self._records if r.kind is kind)

    def all(self) -> tuple[ProvenanceRecord, ...]:
        return tuple(self._records)
