"""Serializable episodic history and empirical transition statistics."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from .environment import Action


@dataclass
class Memory:
    visits: Counter[str] = field(default_factory=Counter)
    transitions: dict[tuple[str, str], Counter[str]] = field(default_factory=dict)
    effects: dict[str, Counter[str]] = field(default_factory=dict)
    recent: deque[str] = field(default_factory=lambda: deque(maxlen=12))
    progress: set[str] = field(default_factory=set)
    terminals: set[str] = field(default_factory=set)
    events: list[dict[str, Any]] = field(default_factory=list)

    def observe(
        self,
        source: str,
        action: Action,
        target: str,
        effect: str,
        advanced: bool,
        terminal: bool,
        event: dict[str, Any],
    ) -> None:
        self.transitions.setdefault((source, action.key()), Counter())[target] += 1
        self.effects.setdefault(action.name, Counter())[effect] += 1
        self.visits[target] += 1
        self.recent.append(target)
        if advanced:
            self.progress.add(target)
        if terminal:
            self.terminals.add(target)
        self.events.append(event)

    def predict(self, source: str, action_key: str) -> tuple[str | None, float, int]:
        outcomes = self.transitions.get((source, action_key))
        if not outcomes:
            return None, 0.0, 0
        target = min(outcomes, key=lambda state: (-outcomes[state], state))
        count = sum(outcomes.values())
        return target, outcomes[target] / (count + 1), count

    def dump(self) -> dict[str, Any]:
        return {
            "visits": dict(self.visits),
            "recent": list(self.recent),
            "transitions": [[a, b, dict(c)] for (a, b), c in self.transitions.items()],
            "effects": {a: dict(c) for a, c in self.effects.items()},
            "progress": sorted(self.progress),
            "terminals": sorted(self.terminals),
            "events": self.events,
        }

    @classmethod
    def load(cls, value: dict[str, Any]) -> Memory:
        return cls(
            Counter(value["visits"]),
            {(a, b): Counter(c) for a, b, c in value["transitions"]},
            {a: Counter(c) for a, c in value["effects"].items()},
            deque(value["recent"], maxlen=12),
            set(value["progress"]),
            set(value["terminals"]),
            list(value["events"]),
        )
