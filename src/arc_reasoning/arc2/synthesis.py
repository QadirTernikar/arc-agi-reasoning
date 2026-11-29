"""Deterministic budgeted enumerative and beam synthesis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .dsl import Op, Program
from .perception import Grid, background, shape
from .ranking import Ranking, score
from .task import Task

Algorithm = Literal["identity", "geometric", "objects", "dsl", "compression", "hybrid"]
GEOMETRY = (
    Op("rotate", (1,)),
    Op("rotate", (2,)),
    Op("rotate", (3,)),
    Op("reflect", (0,)),
    Op("reflect", (1,)),
    Op("transpose"),
    Op("anti_transpose"),
)


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    depth: int = Field(2, ge=1, le=5)
    beam: int = Field(18, ge=1, le=128)
    candidates: int = Field(1000, ge=1, le=100_000)
    seconds: float = Field(3, gt=0, le=120)
    strategy: Literal["beam", "enumerative"] = "beam"


@dataclass(frozen=True)
class Candidate:
    program: Program
    rank: Ranking

    def record(self) -> dict[str, object]:
        return {
            "program": self.program.to_json(),
            "priority": self.rank.priority,
            **asdict(self.rank),
        }


@dataclass(frozen=True)
class SearchResult:
    attempts: tuple[tuple[Grid, ...], ...]
    selected: tuple[Program, ...]
    examined: int
    pruned: int
    seconds: float
    status: str
    stop_reason: str
    trace: tuple[Candidate, ...]


def _recolor(inputs: tuple[Grid, ...], outputs: tuple[Grid, ...]) -> Op | None:
    mapping: dict[int, int] = {}
    for a, b in zip(inputs, outputs, strict=False):
        if shape(a) != shape(b):
            return None
        for row_a, row_b in zip(a, b, strict=False):
            for color, target in zip(row_a, row_b, strict=False):
                if mapping.setdefault(color, target) != target:
                    return None
    return Op("recolor", tuple(mapping.get(c, c) for c in range(10)))


def _infer_dimensions(inputs: tuple[Grid, ...], outputs: tuple[Grid, ...], fill: int) -> list[Op]:
    """Propose consistent integral expansion and centered padding across all examples."""
    sizes = [(shape(a), shape(b)) for a, b in zip(inputs, outputs, strict=True)]
    ratios = {(y // h, x // w) for (h, w), (y, x) in sizes if y % h == 0 and x % w == 0}
    proposals: list[Op] = []
    if len(ratios) == 1 and all(y % h == 0 and x % w == 0 for (h, w), (y, x) in sizes):
        ratio = next(iter(ratios))
        if ratio != (1, 1):
            proposals.extend((Op("scale", ratio), Op("tile", ratio)))
    margins = {(y - h, x - w) for (h, w), (y, x) in sizes}
    if len(margins) == 1:
        dy, dx = next(iter(margins))
        if min(dy, dx) >= 0 and (dy or dx) and dy % 2 == dx % 2 == 0:
            proposals.append(Op("pad", (dy // 2, dx // 2, fill)))
    return proposals


def _ops(inputs: tuple[Grid, ...], outputs: tuple[Grid, ...], algorithm: Algorithm) -> list[Op]:
    ops = list(GEOMETRY)
    if algorithm == "geometric":
        return ops
    fill = background(inputs[0])
    palette = sorted({c for g in inputs for row in g for c in row} - {fill})
    selectors = [(0, 0), (1, 0), (3, 0), *((2, c) for c in palette)]
    if algorithm == "hybrid":
        induced = _recolor(inputs, outputs)
        if induced:
            ops.insert(0, induced)
    ops.extend(Op(name, pair) for name in ("bbox", "select", "remove") for pair in selectors)
    if algorithm == "objects":
        return ops
    ops.extend(_infer_dimensions(inputs, outputs, fill))
    output_colors = sorted({c for g in outputs for row in g for c in row} - {fill})
    ops.extend(Op("paint_selected", (*pair, c)) for pair, c in product(selectors, output_colors))
    for y, x in ((-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2)):
        ops.extend((Op("translate", (y, x, fill)), Op("duplicate", (0, 0, y, x))))
    for y, x in ((1, 2), (2, 1), (2, 2), (3, 3), (1, 3), (3, 1)):
        ops.extend((Op("scale", (y, x)), Op("tile", (y, x))))
    ops.extend(Op("concat", (axis, flip)) for axis, flip in product(range(2), repeat=2))
    ops.extend(Op("complete", (axis, fill)) for axis in range(2))
    ops.extend(Op("pad", (y, x, fill)) for y, x in ((0, 1), (1, 0), (1, 1)))
    out_shape = shape(outputs[0])
    if all(shape(g) == out_shape for g in outputs):
        h, w = out_shape
        mh, mw = map(min, zip(*(shape(g) for g in inputs), strict=False))
        ops.extend(
            Op("crop", (y, x, y + h, x + w))
            for y, x in product(range(min(4, mh - h + 1)), range(min(4, mw - w + 1)))
        )
    return list(dict.fromkeys(ops))


def solve(
    task: Task,
    algorithm: Algorithm = "hybrid",
    config: SearchConfig | None = None,
    learned_score: Callable[[Program], float] | None = None,
) -> SearchResult:
    config = config or SearchConfig()
    started = perf_counter()
    deadline = started + config.seconds
    inputs, targets = map(tuple, zip(*task.demos, strict=False))
    initial = inputs + task.queries
    n = len(inputs)
    use_mdl = algorithm in {"compression", "hybrid"}
    depth = (
        0
        if algorithm == "identity"
        else 1
        if algorithm in {"objects", "geometric"}
        else config.depth
    )
    examined, pruned = 1, 0
    stop = "exhausted"
    initial_candidate = Candidate(
        Program(), score(Program(), inputs, targets, task.queries, use_mdl)
    )
    frontier = [(initial_candidate, initial)]
    exact = [(initial_candidate, initial)] if initial_candidate.rank.loss == 0 else []
    best = [initial_candidate]
    seen = {initial: initial_candidate}

    @lru_cache(maxsize=4096)
    def key(item: Candidate) -> tuple[float, float, Program]:
        return (
            item.rank.priority,
            -learned_score(item.program) if learned_score else 0.0,
            item.program,
        )

    for _ in range(depth):
        children: list[tuple[Candidate, tuple[Grid, ...]]] = []
        for parent, values in frontier:
            for op in _ops(values[:n], targets, algorithm):
                if perf_counter() >= deadline or examined >= config.candidates:
                    stop = "time_budget" if perf_counter() >= deadline else "candidate_budget"
                    break
                examined += 1
                program = Program((*parent.program.ops, op)).simplified()
                try:
                    next_values = tuple(op.apply(g) for g in values)
                except ValueError:
                    pruned += 1
                    continue
                previous = seen.get(next_values)
                if previous is not None and len(previous.program.ops) < len(program.ops):
                    pruned += 1
                    continue
                candidate = Candidate(
                    program, score(program, next_values[:n], targets, next_values[n:], use_mdl)
                )
                if previous is not None and key(previous) <= key(candidate):
                    pruned += 1
                    continue
                seen[next_values] = candidate
                item = (candidate, next_values)
                children.append(item)
                if candidate.rank.loss == 0:
                    exact.append(item)
            if stop != "exhausted":
                break
        children = [item for item in children if seen[item[1]] == item[0]]
        best = sorted([*best, *(candidate for candidate, _ in children)], key=key)[:20]
        if stop != "exhausted" or not children:
            break
        if config.strategy == "beam":
            children.sort(key=lambda item: key(item[0]))
            frontier = children[: config.beam]
        else:
            frontier = children
    selected = sorted(
        (item for item in exact if seen[item[1]] == item[0]), key=lambda item: key(item[0])
    )
    predictions: list[list[Grid]] = [[] for _ in task.queries]
    programs: list[Program] = []
    for candidate, values in selected:
        contributed = False
        for options, value in zip(predictions, values[n:], strict=False):
            if len(options) < 2 and value not in options:
                options.append(value)
                contributed = True
        if contributed:
            programs.append(candidate.program)
    attempts = tuple(tuple(options) for options in predictions)
    if not selected and algorithm == "identity":
        attempts = tuple((query,) for query in task.queries)
        programs = [Program()]
    status = (
        stop
        if not selected and stop != "exhausted"
        else ("consistent" if selected else "no_consistent_program")
    )
    return SearchResult(
        attempts,
        tuple(programs),
        examined,
        pruned,
        perf_counter() - started,
        status,
        stop,
        tuple(best),
    )
