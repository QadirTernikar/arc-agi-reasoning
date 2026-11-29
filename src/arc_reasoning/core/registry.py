"""Artifact identity, provenance and atomic on-disk writes."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

LOG = logging.getLogger("arc_reasoning")
SCHEMA = 1


def git_revision(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=4,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_version() -> dict[str, Any]:
    package = Path(__file__).resolve().parents[1]
    hashed = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        hashed.update(path.relative_to(package).as_posix().encode())
        hashed.update(path.read_bytes())
    return {"git_base": git_revision(package), "source_sha256": hashed.hexdigest()}


def metadata(
    benchmark: str, algorithm: str, config: dict[str, Any], dataset: dict[str, Any], seed: int
) -> dict[str, Any]:
    identity = {
        "schema": SCHEMA,
        "benchmark": benchmark,
        "algorithm": algorithm,
        "config": config,
        "dataset": dataset,
        "seed": seed,
        "code_version": code_version(),
    }
    versions: dict[str, str] = {}
    for name in ("arc-reasoning-lab", "numpy", "scipy", "pydantic", "arc-agi", "arcengine"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    identity["dependencies"] = versions
    identity["hardware"] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    return {
        "id": f"{benchmark}-{algorithm}-{digest}",
        **identity,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        tmp = Path(handle.name)
        try:
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
        except BaseException:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save(
    root: Path,
    run: dict[str, Any],
    rows: list[dict[str, Any]],
    replays: list[dict[str, Any]] | None = None,
) -> None:
    target = root / run["id"]
    scalar = [
        {k: v for k, v in row.items() if isinstance(v, (str, int, float, bool)) or v is None}
        for row in rows
    ]
    target.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=target, delete=False, encoding="utf-8", newline="") as handle:
        tmp = Path(handle.name)
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for row in scalar for k in row))
        )
        writer.writeheader()
        writer.writerows(scalar)
    tmp.replace(target / "metrics.csv")
    if replays is not None:
        write(target / "replays.json", replays)
    write(target / "run.json", {**run, "rows": rows})
    LOG.info(json.dumps({"event": "experiment_saved", "id": run["id"], "rows": len(rows)}))


def collect(root: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/run.json"))]
