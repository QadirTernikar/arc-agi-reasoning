import json
from enum import Enum
from itertools import pairwise
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from arc_reasoning.arc3.agent import AgentConfig, provider_action, run_episode
from arc_reasoning.arc3.environment import (
    Action,
    AdapterError,
    OfficialEnvironment,
    ToyEnvironment,
    from_sdk,
)
from arc_reasoning.arc3.memory import Memory
from arc_reasoning.arc3.perception import difference, legal_actions, state_id
from arc_reasoning.arc3.planning import plan


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "RESET"},
        {"name": "ACTION6"},
        {"name": "ACTION6", "x": 3, "y": 64},
        {"name": "ACTION1", "x": 0},
        {"name": "ACTION6", "x": "1", "y": 2},
        {"name": "ACTION2", "execute": "arbitrary"},
    ],
)
def test_action_validation(payload):
    with pytest.raises(ValidationError):
        Action.model_validate(payload)


def test_perception_and_provider():
    env = ToyEnvironment("maze")
    before = env.reset()
    after = env.step(Action(name="ACTION4"))
    assert state_id(before) != state_id(after)
    assert difference(before.frame, after.frame)["motion"] == [[1, 1, 0]]
    obs = ToyEnvironment("switches").reset()
    legal = legal_actions(obs, 8, 0)
    assert Action(name="ACTION6", x=1, y=3) in legal
    assert provider_action(lambda _: {"name": "ACTION7"}, obs, legal) is None
    assert provider_action(lambda _: {"name": "ACTION2"}, obs, legal) in legal


def test_empirical_planning_and_memory():
    mem = Memory()
    first, second = Action(name="ACTION1"), Action(name="ACTION2")
    mem.observe("a", first, "b", "motion", False, False, {})
    mem.observe("b", second, "c", "progress", True, False, {})
    clone = Memory.load(json.loads(json.dumps(mem.dump())))
    assert clone.dump() == mem.dump()
    assert clone.predict("a", first.key()) == ("b", 0.5, 1)
    assert plan(clone, "a", (first, second), 0) is None
    assert plan(clone, "a", (first, second), 1) is None
    chosen = plan(clone, "a", (first, second), 3)
    assert chosen and (chosen.action, chosen.destination, chosen.horizon) == (first, "c", 2)


@pytest.mark.integration
@pytest.mark.parametrize("game", ["maze", "switches"])
def test_episode_and_replay(game):
    cfg = AgentConfig(actions=25, plan_nodes=8)
    replay = run_episode(ToyEnvironment(game, 3), "combined", 3, cfg)
    after = json.loads(json.dumps(replay))
    events = after["memory"]["events"]
    assert len(events) == after["metrics"]["action_count"] <= 25
    assert events[0]["remaining_budget"] == 24 and events[0]["step"] == 1
    assert all(e["actual_outcome"] == nxt["observation_id"] for e, nxt in pairwise(events))
    assert Memory.load(after["memory"]).dump() == after["memory"]


def test_sdk_contract():
    actions = Enum("GameAction", {"RESET": 0, "ACTION1": 1, "ACTION6": 6})
    states = Enum("GameState", {"NOT_FINISHED": 1})
    raw = SimpleNamespace(
        frame=[[[15, 2]]], state=states.NOT_FINISHED, levels_completed=0, win_levels=2
    )

    class Wrapper:
        action_space = (actions.RESET, actions.ACTION1, actions.ACTION6)

        def reset(self):
            return raw

        def step(self, action, data):
            assert action == actions.ACTION6
            assert data == {"x": 63, "y": 0}
            return raw

    env = OfficialEnvironment(Wrapper(), actions)
    assert env.reset().actions == ("ACTION1", "ACTION6")
    assert env.step(Action(name="ACTION6", x=63, y=0)).frame == ((15, 2),)
    with pytest.raises(ValueError):
        env.step(Action(name="ACTION7"))
    with pytest.raises(AdapterError):
        from_sdk(None, ())
    with pytest.raises(ValidationError):
        from_sdk(SimpleNamespace(**(vars(raw) | {"frame": [[[16]]]})), Wrapper.action_space)


def test_error_trace():
    class Broken(ToyEnvironment):
        def step(self, action):
            raise AdapterError("expected test failure")

    replay = run_episode(Broken("maze"), "memory", 1, AgentConfig(actions=2))
    assert replay["metrics"]["failure"] == "environment_error"
    assert replay["memory"]["events"][0]["actual_outcome"] == "environment_error"
