"""Structure hierarchy and error-driven structure rediscovery.

Two ideas:

1. Hierarchy: discovered structural concepts are organised from
   general to specific (root -> kind -> signature), and latent
   concept structures generalise by wildcarding positions, so a
   specific structure sits under a more general parent.

2. Rediscovery: a prediction error is a signal that the current
   structure may be incomplete. On error, concept discovery runs
   again and signatures that were not known before are reported as
   rediscovered structure, together with the error analysis. A
   correct prediction triggers nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .concept import ConceptCandidate, ConceptDiscoveryEngine
from .self_learning import PredictionRecord, SelfLearningEngine


@dataclass(frozen=True)
class StructureNode:
    signature: str
    level: int
    children: tuple["StructureNode", ...] = ()
    support: int = 0


class StructureHierarchy:
    """General-to-specific organisation of structural concepts."""

    @staticmethod
    def kind_of(signature: str) -> str:
        return signature.split(":", 1)[0]

    def build(
        self, concepts: tuple[ConceptCandidate, ...]
    ) -> StructureNode:
        by_kind: dict[str, list[ConceptCandidate]] = {}
        for concept in concepts:
            by_kind.setdefault(self.kind_of(concept.signature), []).append(
                concept
            )
        kind_nodes = []
        for kind in sorted(by_kind):
            leaves = tuple(
                StructureNode(
                    signature=c.signature,
                    level=2,
                    support=c.support,
                )
                for c in sorted(
                    by_kind[kind], key=lambda c: c.signature
                )
            )
            kind_nodes.append(
                StructureNode(
                    signature=kind,
                    level=1,
                    children=leaves,
                    support=sum(leaf.support for leaf in leaves),
                )
            )
        return StructureNode(
            signature="structure",
            level=0,
            children=tuple(kind_nodes),
            support=sum(node.support for node in kind_nodes),
        )

    @staticmethod
    def generalize(structure: tuple[str, ...]) -> tuple[str, ...]:
        """Parent structure: last position wildcarded."""
        if not structure:
            return structure
        return structure[:-1] + ("*",)

    def ancestors(
        self, structure: tuple[str, ...]
    ) -> tuple[tuple[str, ...], ...]:
        """Chain from most specific to most general."""
        chain = [structure]
        current = structure
        while any(part != "*" for part in current):
            # wildcard the rightmost concrete position
            idx = max(
                i for i, part in enumerate(current) if part != "*"
            )
            current = current[:idx] + ("*",) + current[idx + 1 :]
            chain.append(current)
        return tuple(chain)

    @staticmethod
    def is_generalization(
        general: tuple[str, ...], specific: tuple[str, ...]
    ) -> bool:
        return len(general) == len(specific) and all(
            g == "*" or g == s for g, s in zip(general, specific)
        )


@dataclass(frozen=True)
class RediscoveryReport:
    triggered: bool
    new_signatures: tuple[str, ...]
    known_signatures: tuple[str, ...]
    error_causes: tuple[str, ...]
    hierarchy: StructureNode | None


@dataclass
class ErrorDrivenRediscovery:
    """Prediction error -> re-run discovery -> report new structure."""

    concepts: ConceptDiscoveryEngine
    self_learning: SelfLearningEngine
    hierarchy_builder: StructureHierarchy = field(
        default_factory=StructureHierarchy
    )
    _known: set[str] = field(default_factory=set)
    reports: list[RediscoveryReport] = field(default_factory=list)

    def snapshot(self) -> tuple[str, ...]:
        """Record currently known signatures without an error."""
        self._known = {
            c.signature for c in self.concepts.discover()
        }
        return tuple(sorted(self._known))

    def on_prediction(
        self, record: PredictionRecord
    ) -> RediscoveryReport:
        if record.correct:
            report = RediscoveryReport(
                triggered=False,
                new_signatures=(),
                known_signatures=tuple(sorted(self._known)),
                error_causes=(),
                hierarchy=None,
            )
            self.reports.append(report)
            return report

        discovered = self.concepts.discover()
        signatures = {c.signature for c in discovered}
        new = tuple(sorted(signatures - self._known))
        self._known |= signatures
        report = RediscoveryReport(
            triggered=True,
            new_signatures=new,
            known_signatures=tuple(sorted(self._known)),
            error_causes=self.self_learning.error_analysis(record),
            hierarchy=self.hierarchy_builder.build(discovered),
        )
        self.reports.append(report)
        return report
