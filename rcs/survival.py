"""Innate survival foundations: core priors before any learning.

Nothing is taught. The agent starts with:
- homeostasis: energy decays, must be replenished
- valence priors: approach food-like, avoid hazard-like signals
- object permanence: unseen things are remembered, not erased
- caution under uncertainty: unknown outcomes are treated as risky
- exploration when safe, exploitation when hungry
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SurvivalAgent:
    energy: float = 50.0
    max_energy: float = 100.0
    memory: dict[str, str] = field(default_factory=dict)
    alive: bool = True
    steps: int = 0

    # innate valence: signals that look like food / danger
    FOOD_HINTS = ("food", "eat", "fruit", "water", "食", "水")
    DANGER_HINTS = ("fire", "poison", "danger", "hurt", "火", "毒", "危険")

    def valence(self, signal: str) -> float:
        text = signal.lower()
        if any(h in text for h in self.FOOD_HINTS):
            return 1.0
        if any(h in text for h in self.DANGER_HINTS):
            return -1.0
        return 0.0  # unknown: neutral but treated cautiously

    def choose(self, options: dict[str, str]) -> str | None:
        """Pick an action by innate valence + remembered outcomes."""
        if not options:
            return None
        hungry = self.energy < self.max_energy * 0.4
        best, best_score = None, -1e9
        for action, signal in options.items():
            remembered = self.memory.get(signal)
            if remembered == "food":
                score = 10.0
            elif remembered == "danger":
                score = -10.0
            else:
                v = self.valence(signal)
                # unknown is risky when hungry, worth exploring when safe
                score = v * (5.0 if hungry else 2.0) + (0.5 if v == 0 and not hungry else -0.5 if v == 0 else 0.0)
            if score > best_score:
                best, best_score = action, score
        return best

    def step(self, outcome: str, signal: str) -> None:
        """Apply an outcome; remember it (object permanence)."""
        self.steps += 1
        self.energy -= 1.0
        if outcome == "food":
            self.energy = min(self.max_energy, self.energy + 20.0)
            self.memory[signal] = "food"
        elif outcome == "danger":
            self.energy -= 15.0
            self.memory[signal] = "danger"
        if self.energy <= 0:
            self.alive = False
