"""Memory consolidation: replay, compress, prune.

Repeated observations collapse into counts; one-off noise below a
support threshold is pruned. The report states the compression
ratio and which predictions survive consolidation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class ConsolidationReport:
    observations_before: int
    patterns_after: int
    compression_ratio: float
    pruned: int
    kept: tuple[tuple[str, str | None, str], ...]


class MemoryConsolidator:
    def __init__(self, min_support: int = 2) -> None:
        self.min_support = min_support

    def consolidate(
        self, observations: list[tuple[str, str | None, str]]
    ) -> ConsolidationReport:
        counts = Counter(observations)
        kept = tuple(
            pattern for pattern, n in counts.items()
            if n >= self.min_support
        )
        return ConsolidationReport(
            observations_before=len(observations),
            patterns_after=len(kept),
            compression_ratio=(
                len(kept) / len(observations) if observations else 0.0
            ),
            pruned=len(counts) - len(kept),
            kept=kept,
        )
