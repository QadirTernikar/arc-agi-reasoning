"""ARC-AGI-2 grid and object representations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage

Grid = tuple[tuple[int, ...], ...]
Point = tuple[int, int]
Box = tuple[int, int, int, int]


def grid(value: object) -> Grid:
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 30:
        raise ValueError("grid height must be between 1 and 30")
    if not isinstance(value[0], (list, tuple)) or not 1 <= len(value[0]) <= 30:
        raise ValueError("grid width must be between 1 and 30")
    width = len(value[0])
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ValueError("grid must be rectangular")
        if any(type(cell) is not int or not 0 <= cell <= 9 for cell in row):
            raise ValueError("grid cells must be integers from 0 to 9")
    return tuple(tuple(row) for row in value)


def shape(g: Grid) -> Point:
    return len(g), len(g[0])


def frequencies(g: Grid) -> Counter[int]:
    return Counter(cell for row in g for cell in row)


def background(g: Grid) -> int:
    counts = frequencies(g)
    return min(counts, key=lambda c: (-counts[c], c))


@dataclass(frozen=True)
class Object:
    color: int
    cells: tuple[Point, ...]

    @property
    def box(self) -> Box:
        rows, cols = zip(*self.cells, strict=False)
        return min(rows), min(cols), max(rows) + 1, max(cols) + 1

    @property
    def normalized(self) -> tuple[Point, ...]:
        top, left, _, _ = self.box
        return tuple((r - top, c - left) for r, c in self.cells)

    @property
    def area(self) -> int:
        return len(self.cells)


def objects(g: Grid, bg: int | None = None, connectivity: int = 4) -> tuple[Object, ...]:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    bg = background(g) if bg is None else bg
    a = np.asarray(g)
    out: list[Object] = []
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    for color in sorted(set(frequencies(g)) - {bg}):
        labels, _ = ndimage.label(a == color, structure=structure)
        for label, bounds in enumerate(ndimage.find_objects(labels), 1):
            if bounds is None:
                continue
            rs, cs = bounds
            cells = tuple(
                (int(r) + rs.start, int(c) + cs.start)
                for r, c in np.argwhere(labels[bounds] == label)
            )
            out.append(Object(color, cells))
    return tuple(sorted(out, key=lambda o: (o.box, o.color)))


def group_shapes(items: tuple[Object, ...]) -> dict[tuple[Point, ...], list[Object]]:
    groups: dict[tuple[Point, ...], list[Object]] = {}
    for item in items:
        groups.setdefault(item.normalized, []).append(item)
    return groups


def relations(a: Object, b: Object) -> dict[str, Point | bool]:
    r, c, bottom, right = a.box
    s, d, end, edge = b.box
    neighbors = {(x + i, y + j) for x, y in a.cells for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0))}
    return {
        "offset": (s - r, d - c),
        "contains_box": r <= s and c <= d and bottom >= end and right >= edge,
        "adjacent": not neighbors.isdisjoint(b.cells),
    }


def symmetries(g: Grid) -> tuple[str, ...]:
    a = np.asarray(g)
    checks = {
        "horizontal": a[:, ::-1],
        "vertical": a[::-1, :],
        "half_turn": a[::-1, ::-1],
        "diagonal": a.T,
    }
    return tuple(name for name, value in checks.items() if np.array_equal(a, value))


def period(g: Grid) -> Point:
    h, w = shape(g)
    hp = next(p for p in range(1, h + 1) if h % p == 0 and all(g[r] == g[r % p] for r in range(h)))
    wp = next(
        p
        for p in range(1, w + 1)
        if w % p == 0 and all(g[r][c] == g[r][c % p] for r, c in product(range(h), range(w)))
    )
    return hp, wp
