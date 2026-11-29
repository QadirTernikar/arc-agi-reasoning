"""Validated observation boundary for ARC-AGI-3 and local development games."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

Frame = tuple[tuple[int, ...], ...]
GameStatus = Literal["NOT_PLAYED", "NOT_FINISHED", "WIN", "GAME_OVER"]


class Action(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    name: Literal["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION6", "ACTION7"]
    x: int | None = Field(None, ge=0, le=63)
    y: int | None = Field(None, ge=0, le=63)

    @model_validator(mode="after")
    def coordinates(self) -> Action:
        has_data = self.x is not None or self.y is not None
        if self.name == "ACTION6":
            if self.x is None or self.y is None:
                raise ValueError("ACTION6 requires x and y")
        elif has_data:
            raise ValueError("only ACTION6 accepts coordinates")
        return self

    def key(self) -> str:
        return self.name if self.x is None else f"{self.name}:{self.x}:{self.y}"


class Observation(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    frames: tuple[Frame, ...]
    state: GameStatus
    levels_completed: int = Field(ge=0)
    win_levels: int = Field(ge=0)
    actions: tuple[str, ...]

    @model_validator(mode="after")
    def valid(self) -> Observation:
        if self.levels_completed > self.win_levels:
            raise ValueError("completed levels exceed total")
        if not self.frames:
            raise ValueError("expected at least one frame")
        for frame in self.frames:
            if not frame or not frame[0] or len(frame) > 64 or len(frame[0]) > 64:
                raise ValueError("invalid frame dimensions")
            if any(len(r) != len(frame[0]) or any(not 0 <= c <= 15 for c in r) for r in frame):
                raise ValueError("invalid frame shape or palette")
        if any(action not in ACTION_NAMES for action in self.actions):
            raise ValueError("unknown action name")
        return self

    @property
    def frame(self) -> Frame:
        return self.frames[-1]


ACTION_NAMES = tuple(f"ACTION{i}" for i in range(1, 8))


class Environment(Protocol):
    def reset(self) -> Observation: ...
    def step(self, action: Action) -> Observation: ...


class AdapterError(RuntimeError):
    """A required observation or game was unavailable."""


def from_sdk(raw: Any, action_space: Any) -> Observation:
    if raw is None:
        raise AdapterError("SDK returned no observation")
    return Observation(
        frames=tuple(
            tuple(tuple(int(cell) for cell in row) for row in frame) for frame in raw.frame
        ),
        state=raw.state.name,
        levels_completed=raw.levels_completed,
        win_levels=raw.win_levels,
        actions=tuple(a.name for a in action_space if a.name != "RESET"),
    )


@dataclass
class OfficialEnvironment:
    wrapper: Any
    game_action: Any

    def reset(self) -> Observation:
        raw = self.wrapper.reset()
        return from_sdk(raw, self.wrapper.action_space)

    def step(self, action: Action) -> Observation:
        valid_actions = {a.name for a in self.wrapper.action_space}
        if action.name not in valid_actions:
            raise ValueError("action is outside the current SDK action space")
        payload = {"x": action.x, "y": action.y} if action.name == "ACTION6" else None
        raw = self.wrapper.step(self.game_action[action.name], data=payload)
        return from_sdk(raw, self.wrapper.action_space)


class ToyEnvironment:
    """Two independent game mechanics with undisclosed action effects."""

    def __init__(self, game: str, seed: int = 0):
        if game not in {"maze", "switches"}:
            raise ValueError("unknown local game")
        self.game = game
        self.seed = seed
        self.level = 0
        self.pos = (1, 1)
        self.bits = 0
        self.actions = ACTION_NAMES[:4] if game == "maze" else ("ACTION1", "ACTION2", "ACTION6")

    def reset(self) -> Observation:
        self.level, self.pos, self.bits = 0, (1, 1), 0
        return self._observe()

    def _walls(self) -> set[tuple[int, int]]:
        return (
            {(2, 2), (3, 2), (4, 2)}
            if (self.seed + self.level) % 2 == 0
            else {(2, 4), (3, 4), (4, 4)}
        )

    def _observe(self) -> Observation:
        board = [[0 for _ in range(7)] for _ in range(7)]
        if self.game == "maze":
            for r in range(7):
                for c in range(7):
                    if r in (0, 6) or c in (0, 6) or (r, c) in self._walls():
                        board[r][c] = 3
            board[5][5] = 2
            board[self.pos[0]][self.pos[1]] = 1
        else:
            for i, c in enumerate((1, 3, 5)):
                board[3][c] = 2 if self.bits & (1 << i) else 1
                board[1][c] = 4 if (7 if self.level == 0 else 5) & (1 << i) else 6
        return Observation(
            frames=(tuple(map(tuple, board)),),
            levels_completed=self.level,
            win_levels=2,
            actions=self.actions,
            state="WIN" if self.level == 2 else "NOT_FINISHED",
        )

    def step(self, action: Action) -> Observation:
        if self.level == 2 or action.name not in self.actions:
            raise ValueError("invalid action for current toy state")
        if self.game == "maze":
            offsets = ((-1, 0), (0, -1), (1, 0), (0, 1))
            dy, dx = offsets[(self.actions.index(action.name) + self.seed) % 4]
            target = (self.pos[0] + dy, self.pos[1] + dx)
            if all(1 <= v <= 5 for v in target) and target not in self._walls():
                self.pos = target
            won = self.pos == (5, 5)
        else:
            if action.name == "ACTION1":
                self.bits ^= 3
            elif action.name == "ACTION2":
                self.bits ^= 6
            elif action.y == 3 and action.x in (1, 3, 5):
                self.bits ^= 1 << ((action.x - 1) // 2)
            won = self.bits == (7 if self.level == 0 else 5)
        if won:
            self.level += 1
            if self.level < 2:
                self.pos, self.bits = (1, 1), 0
        return self._observe()
