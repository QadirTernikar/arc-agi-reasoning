"""Stable visual state identifiers and component diffs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
from typing import Any

import numpy as np
from scipy import ndimage

from .environment import Action, Frame, Observation


@dataclass(frozen=True, order=True)
class Region:
    color: int
    area: int
    x: int
    y: int


def state_id(obs: Observation) -> str:
    h, w = len(obs.frame), len(obs.frame[0])
    content = bytes([h, w]) + bytes(c for row in obs.frame for c in row)
    context = repr((obs.levels_completed, obs.state, sorted(obs.actions))).encode()
    return blake2b(context + content, digest_size=12).hexdigest()


def regions(frame: Frame) -> tuple[Region, ...]:
    a = np.asarray(frame)
    counts = Counter(a.flat)
    bg = min(counts, key=lambda c: (-counts[c], c))
    out: list[Region] = []
    for color in sorted(set(counts) - {bg}):
        labels, _ = ndimage.label(a == color)
        for idx, bounds in enumerate(ndimage.find_objects(labels), 1):
            if bounds is not None:
                ys, xs = np.where(labels[bounds] == idx)
                center = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
                by, bx = bounds
                out.append(
                    Region(
                        int(color), len(ys), int(xs[center]) + bx.start, int(ys[center]) + by.start
                    )
                )
    return tuple(sorted(out))


def difference(before: Frame, after: Frame) -> dict[str, Any]:
    if (len(before), len(before[0])) != (len(after), len(after[0])):
        return {"shape_changed": True, "changed_cells": None, "motion": []}
    n = sum(x != y for u, v in zip(before, after, strict=False) for x, y in zip(u, v, strict=False))
    if not n:
        return {"shape_changed": False, "changed_cells": 0, "motion": []}
    left, right = regions(before), regions(after)
    motion = []
    for original in left:
        tag = (original.color, original.area)
        if sum((r.color, r.area) == tag for r in left) != 1:
            continue
        matches = [r for r in right if (r.color, r.area) == tag]
        if len(matches) == 1 and original != matches[0]:
            match = matches[0]
            motion.append([original.color, match.x - original.x, match.y - original.y])
    return {"shape_changed": False, "changed_cells": n, "motion": motion}


def legal_actions(obs: Observation, click_budget: int, step: int) -> tuple[Action, ...]:
    out = [Action.model_validate({"name": name}) for name in obs.actions if name != "ACTION6"]
    if "ACTION6" in obs.actions:
        h, w = len(obs.frame), len(obs.frame[0])
        ordered = sorted(regions(obs.frame), key=lambda r: (r.area, r.y, r.x))
        proposals = [(r.x, r.y) for r in ordered[: max(0, click_budget - 1)]]
        position = (step * 67) % (h * w)
        while (position % w, position // w) in proposals:
            position = (position + 1) % (h * w)
            if len(set(proposals)) == h * w:
                break
        proposals.append((position % w, position // w))
        out.extend(Action(name="ACTION6", x=x, y=y) for x, y in dict.fromkeys(proposals))
    return tuple(out)
