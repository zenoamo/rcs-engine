"""State representation for the RCS Engine (Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class State:
    """An observed state.

    Identity is the exact ``id`` string. No semantic meaning is assumed:
    ``"A"`` is just an identifier until relations give it structure.
    ``features`` is an open mapping so later phases can attach observed
    attributes without changing the core type.
    """

    id: str
    features: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("State id must be a non-empty string")


class StateEngine:
    """Registry of observed states, keyed by identity."""

    def __init__(self) -> None:
        self._states: dict[str, State] = {}

    def register(
        self, state_id: str, features: Mapping[str, Any] | None = None
    ) -> State:
        """Register a state, or merge new features into an existing one."""
        existing = self._states.get(state_id)
        if existing is None:
            state = State(id=state_id, features=dict(features or {}))
            self._states[state_id] = state
            return state
        if features:
            merged = {**existing.features, **features}
            state = State(id=state_id, features=merged)
            self._states[state_id] = state
            return state
        return existing

    def get(self, state_id: str) -> State | None:
        """Return a state by id, or ``None`` if it was never observed."""
        return self._states.get(state_id)

    def __contains__(self, state_id: object) -> bool:
        return state_id in self._states

    def all(self) -> tuple[State, ...]:
        """Return all registered states in registration order."""
        return tuple(self._states.values())

    @staticmethod
    def diff(a: State, b: State) -> dict[str, tuple[Any, Any]]:
        """Return feature differences as ``{key: (a_value, b_value)}``."""
        keys = set(a.features) | set(b.features)
        return {
            key: (a.features.get(key), b.features.get(key))
            for key in sorted(keys)
            if a.features.get(key) != b.features.get(key)
        }
