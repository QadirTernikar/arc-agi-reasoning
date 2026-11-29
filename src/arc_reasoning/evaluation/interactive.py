"""Interactive metrics and optional SDK scorecard ingestion."""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..arc3.environment import AdapterError, OfficialEnvironment


def open_sdk(mode: str, environments_dir: str) -> tuple[Any, Any]:
    try:
        from arc_agi import Arcade, OperationMode
        from arcengine import GameAction
    except ImportError as exc:
        raise AdapterError(
            "official SDK requires Python 3.12+ and pip install -e .[official]"
        ) from exc
    return Arcade(
        operation_mode=OperationMode[mode.upper()], environments_dir=environments_dir
    ), GameAction


def make_sdk(arcade: Any, game_action: Any, game: str, seed: int) -> OfficialEnvironment:
    wrapper = arcade.make(game, seed=seed)
    if wrapper is None:
        raise AdapterError(f"SDK game {game} unavailable in the configured mode")
    return OfficialEnvironment(wrapper, game_action)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "games_attempted": len({r["game"] for r in rows}),
        "episodes": len(rows),
        "successful_episodes": sum(r["success"] for r in rows),
        "levels_completed": sum(r["levels_completed"] for r in rows),
        "levels_attempted": sum(r["levels_attempted"] for r in rows),
        "action_count": sum(r["action_count"] for r in rows),
        "action_budget": sum(r["action_budget"] for r in rows),
        "planning_seconds": sum(r["planning_seconds"] for r in rows),
        "mean_novel_states_per_action": sum(r["novel_states_per_action"] for r in rows) / len(rows),
        "peak_memory_json_bytes": max(r["memory_json_bytes"] for r in rows),
        "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
    }
