"""Multiplicative layer scoring.

Interpretation strength is a product of layer scores
(structure x context x intention x memory x confidence),
so a near-zero layer collapses the whole interpretation
instead of being averaged away. A floor keeps one weak
layer from killing everything outright.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class LayerScores:
    structure: float
    context: float
    intention: float
    memory: float
    confidence: float

    def product(self, floor: float = 0.1) -> float:
        values = [self.structure, self.context, self.intention,
                  self.memory, self.confidence]
        result = 1.0
        for value in values:
            clamped = min(1.0, max(0.0, value))
            result *= floor + (1.0 - floor) * clamped
        return result

    def weakest(self) -> str:
        layers = {
            "structure": self.structure,
            "context": self.context,
            "intention": self.intention,
            "memory": self.memory,
            "confidence": self.confidence,
        }
        return min(layers, key=layers.get)

    def accept(self, threshold: float = 0.2) -> bool:
        return self.product() >= threshold
