"""Concept split and merge.

Split: a concept with many exceptions is divided by the structure
of its exceptions. Merge: two concepts whose structures mostly
agree become one more general concept (disagreeing positions are
wildcarded).
"""

from __future__ import annotations

from .concept import LatentConcept


class ConceptRefiner:
    def split(self, concept: LatentConcept) -> tuple[LatentConcept, ...]:
        if not concept.exceptions:
            return (concept,)
        kept = LatentConcept(
            concept_id=concept.concept_id,
            structure=concept.structure,
            examples=concept.examples,
            history=concept.history + ("split:kept",),
        )
        exception_structures = {
            tuple("*" if e[i] != concept.structure[i] else e[i]
                  for i in range(min(len(e), len(concept.structure))))
            for e in concept.exceptions
        }
        children = [kept]
        for i, structure in enumerate(sorted(exception_structures)):
            children.append(
                LatentConcept(
                    concept_id=f"{concept.concept_id}.x{i}",
                    structure=structure,
                    examples=tuple(
                        e for e in concept.exceptions
                        if all(s == "*" or s == v
                               for s, v in zip(structure, e))
                    ),
                    history=("split:from_exceptions",),
                )
            )
        return tuple(children)

    def merge(
        self, a: LatentConcept, b: LatentConcept
    ) -> LatentConcept | None:
        if len(a.structure) != len(b.structure):
            return None
        merged = tuple(
            x if x == y else "*" for x, y in zip(a.structure, b.structure)
        )
        if merged.count("*") > len(merged) // 2:
            return None  # too different; merging would say nothing
        return LatentConcept(
            concept_id=f"{a.concept_id}+{b.concept_id}",
            structure=merged,
            examples=a.examples + b.examples,
            exceptions=a.exceptions + b.exceptions,
            history=a.history + b.history + ("merged",),
        )
