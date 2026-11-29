"""Fetch permitted public games in SDK NORMAL mode, which executes locally."""

import logging
from pathlib import Path

from arc_agi import Arcade, OperationMode


def main() -> None:
    logger = logging.getLogger("arc_reasoning.public_games")
    logger.setLevel(logging.WARNING)
    arcade = Arcade(
        operation_mode=OperationMode.NORMAL, environments_dir="environment_files", logger=logger
    )
    available = {game.game_id.split("-", 1)[0] for game in arcade.get_environments()}
    games = ("ls20", "ft09")
    try:
        for game in games:
            if game not in available:
                raise SystemExit(
                    f"Public game {game} is unavailable through the configured SDK access"
                )
            env = arcade.make(game, seed=0)
            if env is None:
                raise SystemExit(f"Public game {game} could not be downloaded")
            print(f"Public environment ready: {game}", flush=True)
    finally:
        arcade.close_scorecard()
    if not list(Path("environment_files").rglob("metadata.json")):
        raise SystemExit("SDK did not provide local game metadata")


if __name__ == "__main__":
    main()
