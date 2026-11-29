"""Compare matched runs and export paired task/episode differences."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

from arc_reasoning.core.registry import collect, write


def paired(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    comparisons = []
    for left, right in combinations(runs, 2):
        if left["benchmark"] != right["benchmark"] or left["dataset"] != right["dataset"]:
            continue
        if left["code_version"] != right["code_version"] or left["seed"] != right["seed"]:
            continue
        static = left["benchmark"] == "arc2"
        fields = ("task_id",) if static else ("game", "seed")
        metric = "solved" if static else "success"
        a = {tuple(row[f] for f in fields): row for row in left["rows"]}
        b = {tuple(row[f] for f in fields): row for row in right["rows"]}
        if not a or a.keys() != b.keys():
            continue
        l_only = [key for key in a if a[key][metric] and not b[key][metric]]
        r_only = [key for key in a if b[key][metric] and not a[key][metric]]
        comparisons.append(
            {
                "left": left["id"],
                "right": right["id"],
                "outcome": metric,
                "n": len(a),
                "both_succeeded": sum(a[key][metric] and b[key][metric] for key in a),
                "both_failed": sum(not a[key][metric] and not b[key][metric] for key in a),
                "left_only": l_only,
                "right_only": r_only,
                "right_minus_left": (len(r_only) - len(l_only)) / len(a),
            }
        )
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    comparisons = paired(collect(args.results))
    write(args.results / "paired_comparisons.json", comparisons)
    print(f"Wrote {len(comparisons)} matched comparisons")


if __name__ == "__main__":
    main()
