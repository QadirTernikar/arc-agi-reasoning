"""Render measured metrics and measured failure counts from experiment artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from arc_reasoning.core.registry import collect


def main() -> None:
    plt.switch_backend("Agg")
    root = Path("results")
    groups: dict[tuple[str, str], list[dict]] = {}
    for run in collect(root):
        group = run["dataset"].get("split", run["dataset"].get("mode"))
        groups.setdefault((run["benchmark"], group), []).append(run)
    for (benchmark, group), runs in groups.items():
        if benchmark == "arc3" and group != "toy":
            continue
        metric = "tasks_solved" if benchmark == "arc2" else "levels_completed"
        labels = [r["algorithm"] for r in runs]
        counts = [r["metrics"][metric] for r in runs]
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
        bars = left.barh(labels, counts, color="#087f73")
        left.bar_label(bars, padding=3)
        left.set_xlim(0, max(1, max(counts)) * 1.2)
        left.set_xlabel(metric.replace("_", " ").capitalize())
        left.set_title(f"{benchmark.upper()} · {group}")
        right.boxplot(
            [[row["runtime_seconds"] for row in r["rows"]] for r in runs],
            tick_labels=labels,
            orientation="horizontal",
            showfliers=True,
        )
        right.set_xlabel("Runtime per task or episode (s)")
        right.set_title("Runtime distribution")
        fig.savefig(root / f"{benchmark}-{group}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
