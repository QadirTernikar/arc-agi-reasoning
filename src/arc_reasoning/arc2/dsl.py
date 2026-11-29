"""Validated grid-to-grid operations and a JSON-only program language."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Any

import numpy as np

from .perception import Grid, Object, background, grid, objects

Domain = tuple[int, ...]
COLOR = tuple(range(10))
OFFSET = tuple(range(-29, 30))
EDGE = tuple(range(30))
FACTOR = tuple(range(1, 31))


@dataclass(frozen=True)
class Primitive:
    domains: tuple[Domain, ...]
    transform: Callable[..., Any]


def _shift(a: Any, dy: int, dx: int, fill: int) -> Any:
    h, w = a.shape
    out = np.full_like(a, fill)
    r, c = max(0, -dy), max(0, -dx)
    b, d = min(h, h - dy), min(w, w - dx)
    if r < b and c < d:
        out[r + dy : b + dy, c + dx : d + dx] = a[r:b, c:d]
    return out


def _box(a: Any, top: int, left: int, bottom: int, right: int) -> Any:
    if not (top < bottom <= a.shape[0] and left < right <= a.shape[1]):
        raise ValueError("crop extends beyond grid")
    return a[top:bottom, left:right]


def _bounded(h: int, w: int) -> None:
    if not (1 <= h <= 30 and 1 <= w <= 30):
        raise ValueError("operation exceeds grid bounds")


def _pad(a: Any, rows: int, cols: int, fill: int) -> Any:
    h, w = a.shape
    _bounded(h + 2 * rows, w + 2 * cols)
    return np.pad(a, ((rows, rows), (cols, cols)), constant_values=fill)


def _repeat(a: Any, y: int, x: int, tiles: bool) -> Any:
    h, w = a.shape
    _bounded(h * y, w * x)
    return np.tile(a, (y, x)) if tiles else a.repeat(y, axis=0).repeat(x, axis=1)


def _recolor(a: Any, *mapping: int) -> Any:
    return np.asarray(mapping)[a]


@lru_cache(maxsize=512)
def _scene(g: Grid) -> tuple[int, tuple[Object, ...]]:
    bg = background(g)
    return bg, objects(g, bg)


def _pick(items: tuple[Object, ...], selector: int, color: int) -> tuple[Object, ...]:
    if not items:
        return ()
    if selector == 0:
        return (max(items, key=lambda item: item.area),)
    if selector == 1:
        return (min(items, key=lambda item: item.area),)
    if selector == 2:
        return tuple(item for item in items if item.color == color)
    return items


def _object_op(a: Any, selector: int, color: int, mode: str, *args: int) -> Any:
    bg, items = _scene(tuple(map(tuple, a.tolist())))
    chosen = _pick(items, selector, color)
    cells = [(r, c, item.color) for item in chosen for r, c in item.cells]
    if not cells:
        raise ValueError("selector matched no objects")
    out = np.full_like(a, bg) if mode in {"crop", "keep"} else a.copy()
    for r, c, original in cells:
        if mode == "duplicate":
            dy, dx = args
            if 0 <= r + dy < a.shape[0] and 0 <= c + dx < a.shape[1]:
                out[r + dy, c + dx] = original
        else:
            out[r, c] = bg if mode == "remove" else args[0] if mode == "paint" else original
    if mode == "crop":
        rows, cols, _ = zip(*cells, strict=False)
        return _box(out, min(rows), min(cols), max(rows) + 1, max(cols) + 1)
    return out


def _symmetry(a: Any, axis: int, fill: int) -> Any:
    mirror = np.flip(a, axis=axis)
    return np.where(a == fill, mirror, a)


def _concat(a: Any, axis: int, mirror: int) -> Any:
    h, w = a.shape
    _bounded(h * (2 if axis == 0 else 1), w * (2 if axis == 1 else 1))
    return np.concatenate((a, np.flip(a, axis=axis) if mirror else a), axis=axis)


SEL = (0, 1, 2, 3)
AXIS = (0, 1)
PRIMITIVES: dict[str, Primitive] = {
    "identity": Primitive((), lambda a: a),
    "rotate": Primitive(((0, 1, 2, 3),), lambda a, k: np.rot90(a, k)),
    "reflect": Primitive((AXIS,), lambda a, axis: np.flip(a, axis=axis)),
    "transpose": Primitive((), lambda a: a.T),
    "anti_transpose": Primitive((), lambda a: a[::-1, ::-1].T),
    "translate": Primitive((OFFSET, OFFSET, COLOR), _shift),
    "crop": Primitive((EDGE, EDGE, FACTOR, FACTOR), _box),
    "pad": Primitive((EDGE, EDGE, COLOR), _pad),
    "recolor": Primitive((COLOR,) * 10, _recolor),
    "scale": Primitive((FACTOR, FACTOR), lambda a, y, x: _repeat(a, y, x, False)),
    "tile": Primitive((FACTOR, FACTOR), lambda a, y, x: _repeat(a, y, x, True)),
    "select": Primitive((SEL, COLOR), lambda a, s, c: _object_op(a, s, c, "keep")),
    "remove": Primitive((SEL, COLOR), lambda a, s, c: _object_op(a, s, c, "remove")),
    "duplicate": Primitive(
        (SEL, COLOR, OFFSET, OFFSET), lambda a, s, c, y, x: _object_op(a, s, c, "duplicate", y, x)
    ),
    "concat": Primitive((AXIS, AXIS), _concat),
    "complete": Primitive((AXIS, COLOR), _symmetry),
    "bbox": Primitive((SEL, COLOR), lambda a, s, c: _object_op(a, s, c, "crop")),
    "paint_selected": Primitive(
        (SEL, COLOR, COLOR), lambda a, s, c, p: _object_op(a, s, c, "paint", p)
    ),
}


@dataclass(frozen=True, order=True)
class Op:
    name: str
    args: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        spec = PRIMITIVES.get(self.name)
        if (
            spec is None
            or len(self.args) != len(spec.domains)
            or any(
                type(value) is not int or value not in domain
                for value, domain in zip(self.args, spec.domains, strict=False)
            )
        ):
            raise ValueError(f"invalid primitive signature: {self.name} {self.args}")

    def apply(self, value: Grid) -> Grid:
        return grid(PRIMITIVES[self.name].transform(np.asarray(value), *self.args).tolist())


@dataclass(frozen=True, order=True)
class Program:
    ops: tuple[Op, ...] = ()

    def __post_init__(self) -> None:
        if len(self.ops) > 8 or any(not isinstance(op, Op) for op in self.ops):
            raise ValueError("a program must contain at most eight validated operations")

    def simplified(self) -> Program:
        stack: list[Op] = []
        for op in self.ops:
            if (
                op.name == "identity"
                or op == Op("rotate", (0,))
                or op == Op("recolor", tuple(range(10)))
                or (op.name in {"scale", "tile"} and op.args == (1, 1))
                or (op.name == "translate" and op.args[:2] == (0, 0))
                or (op.name == "pad" and op.args[:2] == (0, 0))
            ):
                continue
            if stack and stack[-1].name == op.name:
                previous = stack[-1]
                if op.name == "rotate":
                    stack.pop()
                    turns = (previous.args[0] + op.args[0]) % 4
                    if turns:
                        stack.append(Op("rotate", (turns,)))
                    continue
                if op == previous and op.name in {"reflect", "transpose", "anti_transpose"}:
                    stack.pop()
                    continue
            stack.append(op)
        return Program(tuple(stack))

    def run(self, value: Grid, deadline: float = float("inf")) -> Grid:
        for op in self.ops:
            if perf_counter() >= deadline:
                raise TimeoutError("program time budget exhausted")
            value = op.apply(value)
        return value

    def to_json(self) -> str:
        return json.dumps(
            [[op.name, *op.args] for op in self.simplified().ops], separators=(",", ":")
        )

    @classmethod
    def from_json(cls, text: str) -> Program:
        if len(text) > 4096:
            raise ValueError("program encoding exceeds size limit")
        raw = json.loads(text)
        if not isinstance(raw, list) or any(
            not isinstance(row, list) or not row or not isinstance(row[0], str) for row in raw
        ):
            raise ValueError("program must be a list of operation records")
        return cls(tuple(Op(row[0], tuple(row[1:])) for row in raw)).simplified()
