"""Exploration policies with bounded model-based planning and replay logs."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from math import sqrt
from random import Random
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .environment import Action, AdapterError, Environment, Observation
from .memory import Memory
from .perception import difference, legal_actions, state_id
from .planning import plan

Policy = Literal["random", "novelty", "memory", "planner", "combined"]
Provider = Callable[[dict[str, Any]], dict[str, Any]]


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: int = Field(80, ge=1, le=10000)
    plan_nodes: int = Field(48, ge=0, le=500)
    click_proposals: int = Field(8, ge=1, le=64)
    seconds: float = Field(20, gt=0, le=1800)
    epsilon: float = Field(0.08, ge=0, le=1)
    stagnation: int = Field(12, ge=2, le=200)


def provider_action(
    provider: Provider, observation: Observation, legal: tuple[Action, ...]
) -> Action | None:
    response = provider(
        {
            "frame": observation.frame,
            "level": observation.levels_completed,
            "allowed": [a.model_dump(exclude_none=True) for a in legal],
        }
    )
    try:
        proposed = Action.model_validate(response)
    except ValidationError:
        return None
    return proposed if proposed in legal else None


def run_episode(
    env: Environment,
    policy: Policy,
    seed: int,
    config: AgentConfig,
    provider: Provider | None = None,
) -> dict[str, Any]:
    started = perf_counter()
    random = Random(seed)
    obs = env.reset()
    initial = obs.model_dump(mode="json")
    source = state_id(obs)
    memory = Memory()
    memory.visits[source] += 1
    memory.recent.append(source)
    stagnation = 0
    planning_seconds = 0.0
    explored = 0
    attempted_levels: set[int] = set()
    failure = "action_budget"
    for step in range(1, config.actions + 1):
        if obs.state in {"WIN", "GAME_OVER"}:
            break
        if perf_counter() - started >= config.seconds:
            failure = "time_budget"
            break
        legal = legal_actions(obs, config.click_proposals, step)
        if not legal:
            failure = "no_legal_actions"
            break
        repeated = memory.recent.count(source) >= 3
        recovery = stagnation >= config.stagnation or repeated
        available = {a.key(): memory.predict(source, a.key()) for a in legal}
        proposed = provider_action(provider, obs, legal) if provider else None
        planned = None
        decision = "novelty"
        if (
            policy in {"planner", "combined"}
            and not proposed
            and (policy == "planner" or recovery or all(v[2] for v in available.values()))
        ):
            t = perf_counter()
            planned = plan(memory, source, legal, config.plan_nodes)
            planning_seconds += perf_counter() - t
        if proposed is not None:
            action, decision = proposed, "provider"
        elif policy == "random" or (policy == "combined" and random.random() < config.epsilon):
            action, decision = random.choice(legal), "random"
        elif planned is not None:
            action, decision = planned.action, "plan"
        else:

            def priority(
                a: Action,
                current: str = source,
                outcomes: dict[str, tuple[str | None, float, int]] = available,
            ) -> tuple[float, float]:
                target, _, count = outcomes[a.key()]
                if policy == "novelty":
                    seen_count = sum(memory.effects.get(a.name, {}).values())
                    return 1 / sqrt(1 + seen_count), random.random()
                novelty = 1 / sqrt(1 + count)
                if target == current:
                    novelty -= 0.6
                elif target:
                    novelty += 0.25 / sqrt(1 + memory.visits[target])
                return novelty, random.random()

            action = max(legal, key=priority)
            if recovery:
                decision = "loop_recovery"
        expected, confidence, count = available[action.key()]
        if decision != "plan":
            explored += 1
        event: dict[str, Any] = {
            "step": step,
            "observation_id": source,
            "action": action.model_dump(exclude_none=True),
            "expected_outcome": expected,
            "confidence": confidence,
            "observations_of_action": count,
            "decision": decision,
            "planning_budget": config.plan_nodes,
            "remaining_budget": config.actions - step,
            "stagnation": stagnation,
            "hypothesis": (
                planned.goal
                if planned and decision == "plan"
                else "revisit_empirical_outcome"
                if count
                else "probe_unknown_action"
            ),
            "plan": asdict(planned) | {"action": planned.action.model_dump(exclude_none=True)}
            if planned and decision == "plan"
            else None,
        }
        try:
            attempted_levels.add(obs.levels_completed + 1)
            after = env.step(action)
        except AdapterError:
            failure = "environment_error"
            event["actual_outcome"] = failure
            memory.events.append(event)
            break
        target = state_id(after)
        changed = difference(obs.frame, after.frame)
        advanced = after.levels_completed > obs.levels_completed
        event.update(
            actual_outcome=target,
            difference=changed,
            advanced=advanced,
            observation=after.model_dump(mode="json"),
        )
        stagnation = 0 if advanced or target not in memory.visits else stagnation + 1
        effect = (
            "progress"
            if advanced
            else "unchanged"
            if source == target
            else f"motion:{changed['motion']}"
            if changed["motion"]
            else "state_change"
        )
        memory.observe(
            source, action, target, effect, advanced, after.state in {"WIN", "GAME_OVER"}, event
        )
        obs, source = after, target
    completed, actions = obs.levels_completed, len(memory.events)
    summary = memory.dump()
    return {
        "schema": 1,
        "initial": initial,
        "memory": summary,
        "metrics": {
            "success": obs.state == "WIN",
            "levels_completed": completed,
            "levels_attempted": len(attempted_levels),
            "action_count": actions,
            "action_budget": config.actions,
            "planning_seconds": planning_seconds,
            "exploration_actions": explored,
            "unique_states": len(memory.visits),
            "novel_states_per_action": (len(memory.visits) - 1) / max(1, actions),
            "memory_json_bytes": len(json.dumps(summary, separators=(",", ":")).encode()),
            "runtime_seconds": perf_counter() - started,
            "failure": None
            if obs.state == "WIN"
            else "game_over"
            if obs.state == "GAME_OVER"
            else failure,
        },
    }
