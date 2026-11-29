"""Budgeted graph search over empirical transitions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .environment import Action
from .memory import Memory


@dataclass(frozen=True)
class Plan:
    action: Action
    destination: str
    horizon: int
    confidence: float
    expanded: int
    goal: str


def plan(
    memory: Memory,
    source: str,
    legal: tuple[Action, ...],
    budget: int,
    horizon: int = 6,
    allow_frontier: bool = True,
) -> Plan | None:
    if not budget:
        return None
    edges: dict[str, list[str]] = {}
    for state, action in memory.transitions:
        edges.setdefault(state, []).append(action)
    queue: deque[tuple[str, Action | None, int, float]] = deque([(source, None, 0, 1.0)])
    seen = {source}
    best: tuple[tuple[int, int, int, float, str], Action, str, int, float, str] | None = None
    expanded = 0
    while queue and expanded < budget:
        state, first, depth, confidence = queue.popleft()
        expanded += 1
        if first is not None:
            untried = sum((state, a.key()) not in memory.transitions for a in legal)
            progress = state in memory.progress and state not in memory.terminals
            if progress or (allow_frontier and untried and state not in memory.terminals):
                goal = "observed_level_progress" if progress else "untried_actions"
                rank = (0 if progress else 1, memory.visits[state], depth, -confidence, state)
                if best is None or rank < best[0]:
                    best = (rank, first, state, depth, confidence, goal)
            if depth >= horizon or state in memory.terminals:
                continue
        actions = {a.key(): a for a in legal} if first is None else {}
        for key in sorted(actions if first is None else edges.get(state, [])):
            target, certainty, _ = memory.predict(state, key)
            if target is not None and target not in seen and certainty >= 0.5:
                seen.add(target)
                queue.append(
                    (
                        target,
                        first if first is not None else actions[key],
                        depth + 1,
                        confidence * certainty,
                    )
                )
    if best is None:
        return None
    _, first_action, destination, steps, certainty, goal = best
    return Plan(first_action, destination, steps, certainty, expanded, goal)
