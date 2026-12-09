"""Meaning/structure layer.

Text -> semantic triples -> graph -> answer generation.
Meaning is represented as (subject, relation, object) frames,
not character sequences, so answers stay coherent.
"""

from __future__ import annotations

import re
from collections import defaultdict


class SemanticGraph:
    def __init__(self) -> None:
        self.triples: set[tuple[str, str, str]] = set()
        self.by_subject: dict[str, list[tuple[str, str]]] = defaultdict(list)

    def add(self, subject: str, relation: str, obj: str) -> None:
        triple = (subject, relation, obj)
        if triple not in self.triples:
            self.triples.add(triple)
            self.by_subject[subject].append((relation, obj))

    def learn_text(self, text: str) -> int:
        """Extract triples from simple Japanese/English patterns."""
        count = 0
        # Japanese: XはYである/です/だ
        for subject, obj in re.findall(
            r"([^\s、。]{2,30})は([^。]{2,60}?)(?:である|です|だ)[。]", text
        ):
            self.add(subject.strip(), "is", obj.strip())
            count += 1
        # Japanese: XはYをZする (rough)
        for subject, obj, verb in re.findall(
            r"([^\s、。]{2,20})は([^\s、。]{2,20})を([^\s、。]{2,20})[。]", text
        ):
            self.add(subject.strip(), verb.strip(), obj.strip())
            count += 1
        # English: X is Y.
        for subject, obj in re.findall(
            r"\b([A-Z][a-z]+) is ([a-z ]{2,40})[.]", text
        ):
            self.add(subject, "is", obj.strip())
            count += 1
        return count

    def describe(self, subject: str) -> str:
        facts = self.by_subject.get(subject)
        if not facts:
            return "分からない"
        relation, obj = facts[0]
        if relation == "is":
            return f"{subject}は{obj}です"
        return f"{subject}は{obj}を{relation}"

    def related(self, subject: str) -> list[str]:
        return [obj for _, obj in self.by_subject.get(subject, [])]
