"""Offline judging. The solver receives only a Task; hidden test grids stay here."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from ..arc2.perception import Grid, grid
from ..arc2.synthesis import SearchResult
from ..arc2.task import Task, parse_task

Solver = Callable[[Task], SearchResult]


def files_for(root: Path, split: str, seed: int, limit: int) -> list[Path]:
    location = "evaluation" if split == "public-evaluation" else "training"
    files = sorted((root / "data" / location).glob("*.json"))
    if not files:
        raise ValueError(f"no public task files in {root / 'data' / location}")
    if split != "public-evaluation":
        files = [
            p
            for p in files
            if (int(hashlib.sha256(p.stem.encode()).hexdigest(), 16) % 5 == 0)
            == (split == "validation")
        ]
    return sorted(files, key=lambda p: hashlib.sha256(f"{seed}:{p.stem}".encode()).digest())[:limit]


def dataset_hash(files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def exact_matches(
    attempts: tuple[tuple[Grid, ...], ...], answers: tuple[Grid, ...]
) -> tuple[bool, ...]:
    if len(attempts) != len(answers) or any(len(options) > 2 for options in attempts):
        raise ValueError("expected 0–2 predictions for each test input")
    return tuple(answer in options for options, answer in zip(attempts, answers, strict=False))


def evaluate_file(path: Path, solver: Solver) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    task = parse_task(path.stem, payload)
    # Decode labels only after the prediction is finalized.
    start = perf_counter()
    result = solver(task)
    runtime = perf_counter() - start
    answers = tuple(grid(pair["output"]) for pair in payload["test"])
    matches = exact_matches(result.attempts, answers)
    solved = all(matches)
    failure = (
        None
        if solved
        else (
            "no_query_prediction"
            if not all(result.attempts) and result.status == "consistent"
            else "test_mismatch"
            if all(result.attempts)
            else result.status
        )
    )
    return {
        "task_id": task.task_id,
        "solved": solved,
        "test_matches": sum(matches),
        "query_count": len(matches),
        "candidates": result.examined,
        "pruned": result.pruned,
        "runtime_seconds": runtime,
        "search_seconds": result.seconds,
        "failure": failure,
        "search_status": result.status,
        "stop_reason": result.stop_reason,
        "predictions": result.attempts,
        "programs": [p.to_json() for p in result.selected],
        "trace": [c.record() for c in result.trace],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    solved = sum(row["solved"] for row in rows)
    consistent = [row for row in rows if row["search_status"] == "consistent"]
    return {
        "task_count": len(rows),
        "tasks_solved": solved,
        "task_exact_match": solved / len(rows),
        "query_exact_match": sum(r["test_matches"] for r in rows)
        / sum(r["query_count"] for r in rows),
        "mean_search_seconds": sum(r["search_seconds"] for r in rows) / len(rows),
        "candidate_count": sum(r["candidates"] for r in rows),
        "consistent_tasks": len(consistent),
        "consistent_tasks_solved": sum(r["solved"] for r in consistent),
        "search_stops": dict(Counter(r["stop_reason"] for r in rows)),
        "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
    }
