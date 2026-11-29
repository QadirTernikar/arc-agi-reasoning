"""Residual and MDL-inspired scores for candidate programs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import log2

from .dsl import PRIMITIVES, Program
from .perception import Grid, group_shapes, objects, period, shape


@dataclass(frozen=True)
class Ranking:
    loss: float
    complexity: float
    dispersion: float
    regularity: float
    use_mdl: bool

    @property
    def mdl(self) -> float:
        return 12 * self.loss + self.complexity + 2 * self.dispersion + self.regularity

    @property
    def priority(self) -> float:
        return self.mdl if self.use_mdl else 12 * self.loss + 0.01 * self.complexity


def residual(actual: Grid, expected: Grid) -> float:
    h, w = shape(actual)
    y, x = shape(expected)
    overlap = min(h, y) * min(w, x)
    errors = h * w + y * x - 2 * overlap
    errors += sum(
        actual[r][c] != expected[r][c] for r in range(min(h, y)) for c in range(min(w, x))
    )
    return errors / (h * w + y * x - overlap)


@lru_cache(maxsize=2048)
def regularity(value: Grid) -> float:
    h, w = shape(value)
    ph, pw = period(value)
    items = objects(value)
    return 0.5 * ph * pw / (h * w) + 0.5 * len(group_shapes(items)) / max(1, len(items))


@lru_cache(maxsize=8192)
def complexity(program: Program) -> float:
    total = 0.0
    for op in program.ops:
        total += log2(len(PRIMITIVES))
        if op.name == "recolor":
            total += sum(a != idx for idx, a in enumerate(op.args)) * log2(90)
        else:
            total += sum(log2(len(domain)) for domain in PRIMITIVES[op.name].domains)
    return total / 8


def score(
    program: Program,
    actual: tuple[Grid, ...],
    expected: tuple[Grid, ...],
    queries: tuple[Grid, ...],
    use_mdl: bool,
) -> Ranking:
    losses = [residual(a, e) for a, e in zip(actual, expected, strict=False)]
    return Ranking(
        sum(losses) / len(losses),
        complexity(program) if use_mdl else len(program.ops),
        max(losses) - min(losses),
        sum(map(regularity, queries)) / len(queries) if use_mdl and queries else 0,
        use_mdl,
    )
