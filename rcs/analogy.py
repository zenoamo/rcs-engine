"""Analogy: carry a discovered structure into another domain.

Given source relations and a partial target, find a mapping that
preserves relation types, then transfer source relations that have
no target counterpart yet as hypotheses (never as observations).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnalogyResult:
    mapping: dict[str, str]
    transferred: tuple[tuple[str, str, str], ...]
    score: float


class AnalogyEngine:
    def map_domains(
        self,
        source: list[tuple[str, str, str]],
        target: list[tuple[str, str, str]],
    ) -> AnalogyResult:
        """source/target items are (from, relation_type, to)."""
        target_set = set(target)
        source_nodes = sorted({n for a, _, b in source for n in (a, b)})
        target_nodes = sorted({n for a, _, b in target for n in (a, b)})
        best: dict[str, str] = {}
        best_score = -1

        def score(mapping: dict[str, str]) -> int:
            return sum(
                (mapping.get(a), rel, mapping.get(b)) in target_set
                for a, rel, b in source
                if a in mapping and b in mapping
            )

        def search(i: int, mapping: dict[str, str], used: set[str]) -> None:
            nonlocal best, best_score
            if i == len(source_nodes):
                s = score(mapping)
                if s > best_score:
                    best, best_score = dict(mapping), s
                return
            node = source_nodes[i]
            for candidate in target_nodes:
                if candidate in used:
                    continue
                mapping[node] = candidate
                used.add(candidate)
                search(i + 1, mapping, used)
                del mapping[node]
                used.discard(candidate)

        if source_nodes and len(target_nodes) >= len(source_nodes):
            search(0, {}, set())
        transferred = tuple(
            (best[a], rel, best[b])
            for a, rel, b in source
            if a in best and b in best
            and (best[a], rel, best[b]) not in target_set
        )
        return AnalogyResult(
            mapping=best,
            transferred=transferred,
            score=(best_score / len(source)) if source and best_score >= 0 else 0.0,
        )
