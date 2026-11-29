"""Typed benchmark configurations and common experiment execution."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..arc2.synthesis import Algorithm, SearchConfig, solve
from ..arc3.agent import AgentConfig, Policy, run_episode
from ..arc3.environment import AdapterError, ToyEnvironment
from ..evaluation.interactive import aggregate, make_sdk, open_sdk
from ..evaluation.static import dataset_hash, evaluate_file, files_for, summarize
from .registry import git_revision, metadata, save


class StaticConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Path = Path("data/ARC-AGI-2")
    split: Literal["development", "validation", "public-evaluation"] = "validation"
    limit: int = Field(24, ge=1, le=1000)
    seed: int = 1729
    algorithm: Algorithm = "hybrid"
    search: SearchConfig = Field(default_factory=SearchConfig)


class InteractiveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["toy", "offline", "online"] = "toy"
    games: list[str] = Field(default_factory=lambda: ["maze", "switches"], min_length=1)
    environments_dir: str = "environment_files"
    episodes: int = Field(3, ge=1, le=20)
    seed: int = 1729
    algorithm: Policy = "combined"
    agent: AgentConfig = Field(default_factory=AgentConfig)


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("configuration must contain a mapping")
    return payload


def static(config: StaticConfig, root: Path, refresh: bool = False) -> dict[str, Any]:
    files = files_for(config.dataset, config.split, config.seed, config.limit)
    dataset = {
        "version": git_revision(config.dataset) if (config.dataset / ".git").exists() else None,
        "sha256": dataset_hash(files),
        "split": config.split,
        "ids": [p.stem for p in files],
        "protocol": "all test grids exact, at most 2 attempts per test input",
    }
    meta = metadata("arc2", config.algorithm, config.model_dump(mode="json"), dataset, config.seed)
    cached = root / meta["id"] / "run.json"
    if cached.exists() and (cached.parent / "metrics.csv").exists() and not refresh:
        return json.loads(cached.read_text(encoding="utf-8"))
    start = perf_counter()
    rows = [
        evaluate_file(path, lambda task: solve(task, config.algorithm, config.search))
        for path in files
    ]
    run = {**meta, "runtime_seconds": perf_counter() - start, "metrics": summarize(rows)}
    save(root, run, rows)
    return {**run, "rows": rows}


def interactive(config: InteractiveConfig, root: Path, refresh: bool = False) -> dict[str, Any]:
    started = perf_counter()
    arcade, game_action = (
        open_sdk(config.mode, config.environments_dir) if config.mode != "toy" else (None, None)
    )
    games = list(config.games)
    if arcade is not None:
        available_ids = sorted(entry.game_id for entry in arcade.get_environments())
        resolved = [
            next((a for a in available_ids if a == g or a.split("-")[0] == g), g) for g in games
        ]
        games = resolved
    dataset: dict[str, Any] = {
        "mode": config.mode,
        "games": games,
        "episodes_per_game": config.episodes,
        "version": "independent-toy-v1" if arcade is None else "SDK game IDs",
    }
    env_root = Path(config.environments_dir)
    if config.mode == "offline":
        local_files = sorted(
            p for p in env_root.rglob("*") if p.is_file() and p.suffix in {".py", ".json"}
        )
        dataset["sdk_environment_files_sha256"] = sha256(
            b"".join(
                p.relative_to(env_root).as_posix().encode() + sha256(p.read_bytes()).digest()
                for p in local_files
            )
        ).hexdigest()
    meta = metadata("arc3", config.algorithm, config.model_dump(mode="json"), dataset, config.seed)
    cached = root / meta["id"] / "run.json"
    if (
        cached.exists()
        and (cached.parent / "metrics.csv").exists()
        and (cached.parent / "replays.json").exists()
        and not refresh
        and config.mode != "online"
    ):
        return json.loads(cached.read_text(encoding="utf-8"))
    rows = []
    replays = []
    scorecard = None
    try:
        for game in games:
            for index in range(config.episodes):
                seed = config.seed + index
                try:
                    env = (
                        ToyEnvironment(game, seed)
                        if arcade is None
                        else make_sdk(arcade, game_action, game, seed)
                    )
                    replay = run_episode(env, config.algorithm, seed, config.agent)
                except AdapterError as exc:
                    replay = {
                        "schema": 1,
                        "initial": None,
                        "memory": {"events": []},
                        "error": str(exc),
                        "metrics": {
                            "success": False,
                            "levels_completed": 0,
                            "levels_attempted": 0,
                            "action_count": 0,
                            "action_budget": config.agent.actions,
                            "planning_seconds": 0,
                            "exploration_actions": 0,
                            "unique_states": 0,
                            "novel_states_per_action": 0,
                            "memory_json_bytes": 0,
                            "runtime_seconds": 0,
                            "failure": "environment_unavailable",
                        },
                    }
                rows.append({"game": game, "seed": seed, **replay["metrics"]})
                replays.append({"game": game, "seed": seed, **replay})
    finally:
        if arcade is not None:
            scorecard = arcade.close_scorecard()
    metrics = aggregate(rows)
    metrics["sdk_scorecard_score"] = scorecard.score if scorecard is not None else None
    run = {**meta, "runtime_seconds": perf_counter() - started, "metrics": metrics}
    save(root, run, rows, replays)
    return {**run, "rows": rows}
