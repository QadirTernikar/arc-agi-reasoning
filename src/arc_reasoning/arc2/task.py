"""Solver inputs cannot carry the judge's test answers."""

from dataclasses import dataclass
from typing import Any

from .perception import Grid, grid


@dataclass(frozen=True)
class Task:
    task_id: str
    demos: tuple[tuple[Grid, Grid], ...]
    queries: tuple[Grid, ...]


def parse_task(task_id: str, payload: dict[str, Any]) -> Task:
    demos = tuple((grid(pair["input"]), grid(pair["output"])) for pair in payload["train"])
    queries = tuple(grid(pair["input"]) for pair in payload["test"])
    if not demos or not queries:
        raise ValueError("a task needs demonstrations and test inputs")
    return Task(task_id, demos, queries)
