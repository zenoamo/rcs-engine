"""Unified engine: spatial, temporal, social, language, value,
and embodiment squeezed into one cognitive core."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field


@dataclass
class Body:
    name: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0


class UnifiedEngine:
    """One engine holding six domains over a shared event log."""

    def __init__(self, gravity: float = -9.8) -> None:
        self.gravity = gravity
        self.time = 0.0
        self.bodies: dict[str, Body] = {}
        self.events: list[tuple[float, str]] = []
        self.beliefs: dict[str, dict[str, float]] = defaultdict(dict)
        self.norms: Counter = Counter()
        self.lexicon: dict[str, Counter] = defaultdict(Counter)
        self.values: dict[str, float] = {}
        self.sensors: dict[str, float] = {}

    # spatial / physical
    def add_body(self, name: str, x: float, y: float,
                 vx: float = 0.0, vy: float = 0.0) -> None:
        self.bodies[name] = Body(name, x, y, vx, vy)

    def step(self, dt: float) -> None:
        for body in self.bodies.values():
            body.vy += self.gravity * dt
            body.x += body.vx * dt
            body.y = max(0.0, body.y + body.vy * dt)
            if body.y == 0.0:
                body.vy = 0.0
        self.time += dt
        self.events.append((self.time, "step"))

    def distance(self, a: str, b: str) -> float:
        ba, bb = self.bodies[a], self.bodies[b]
        return math.hypot(ba.x - bb.x, ba.y - bb.y)

    # temporal
    def before(self, event_a: str, event_b: str) -> bool:
        times = {name: t for t, name in self.events}
        return times.get(event_a, math.inf) < times.get(event_b, -math.inf)

    def mark(self, name: str) -> None:
        self.events.append((self.time, name))

    # social
    def set_belief(self, agent: str, proposition: str,
                   confidence: float) -> None:
        self.beliefs[agent][proposition] = confidence

    def observe_norm(self, action: str, approved: bool) -> None:
        self.norms[action] += 1 if approved else -1

    def norm_score(self, action: str) -> int:
        return self.norms[action]

    # language
    def learn_word(self, word: str, referent: str) -> None:
        self.lexicon[word][referent] += 1

    def referent(self, word: str) -> str | None:
        counter = self.lexicon.get(word)
        return counter.most_common(1)[0][0] if counter else None

    # value
    def set_value(self, outcome: str, value: float) -> None:
        self.values[outcome] = value

    def choose(self, outcomes: list[str]) -> str | None:
        known = [o for o in outcomes if o in self.values]
        return max(known, key=lambda o: self.values[o]) if known else None

    # embodiment
    def sense(self, channel: str, reading: float) -> None:
        self.sensors[channel] = reading
        self.mark(f"sense:{channel}")

    def act(self, body: str, dvx: float, dvy: float) -> None:
        target = self.bodies[body]
        target.vx += dvx
        target.vy += dvy
        self.mark(f"act:{body}")
