from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from arc_reasoning.arc2.dsl import Op, Program
from arc_reasoning.arc2.perception import (
    background,
    frequencies,
    grid,
    group_shapes,
    objects,
    period,
    relations,
    symmetries,
)
from arc_reasoning.arc2.ranking import complexity, residual, score
from arc_reasoning.arc2.synthesis import SearchConfig, solve
from arc_reasoning.arc2.task import Task, parse_task
from arc_reasoning.evaluation.static import evaluate_file, exact_matches, files_for

G = grid([[0, 1, 0], [0, 0, 0], [2, 2, 0]])
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/rotate_recolor.json"


@pytest.mark.parametrize(
    "raw", [[], [[]], [[0], [0, 1]], [[True]], [[10]], [[-1]], [[1.0]], [[0] * 31]]
)
def test_invalid_grid(raw):
    with pytest.raises(ValueError):
        grid(raw)


def test_perception():
    assert frequencies(G) == {0: 6, 1: 1, 2: 2}
    assert background(G) == 0
    small, large = objects(G)
    assert (large.box, large.area, large.normalized) == ((2, 0, 3, 2), 2, ((0, 0), (0, 1)))
    assert len(group_shapes((small, large))) == 2
    assert relations(small, large) == {"contains_box": False, "adjacent": False, "offset": (2, -1)}
    assert relations(large, large)["contains_box"]
    assert relations(*objects(grid([[1, 2], [0, 0]])))["adjacent"]
    diagonal = grid([[1, 0], [0, 1]])
    assert len(objects(diagonal, 0, 4)) == 2 and len(objects(diagonal, 0, 8)) == 1
    assert group_shapes(objects(diagonal, 0))[((0, 0),)][0].area == 1
    assert "diagonal" in symmetries(diagonal)
    assert period(grid([[1, 2, 1, 2], [1, 2, 1, 2]])) == (1, 2)
    with pytest.raises(ValueError):
        objects(G, connectivity=5)


@pytest.mark.parametrize(
    ("op", "value", "expected"),
    [
        (Op("identity"), [[2]], [[2]]),
        (Op("rotate", (1,)), [[1, 2]], [[2], [1]]),
        (Op("reflect", (1,)), [[1, 2]], [[2, 1]]),
        (Op("transpose"), [[1, 2]], [[1], [2]]),
        (Op("anti_transpose"), [[1, 2]], [[2], [1]]),
        (Op("translate", (0, 1, 0)), [[1, 2]], [[0, 1]]),
        (Op("crop", (0, 1, 1, 2)), [[1, 2]], [[2]]),
        (Op("pad", (0, 1, 3)), [[1, 2]], [[3, 1, 2, 3]]),
        (Op("recolor", (0, 2, 1, 3, 4, 5, 6, 7, 8, 9)), [[1, 2]], [[2, 1]]),
        (Op("scale", (1, 2)), [[1, 2]], [[1, 1, 2, 2]]),
        (Op("tile", (1, 2)), [[1, 2]], [[1, 2, 1, 2]]),
        (Op("select", (2, 1)), G, [[0, 1, 0], [0, 0, 0], [0, 0, 0]]),
        (Op("remove", (2, 1)), G, [[0, 0, 0], [0, 0, 0], [2, 2, 0]]),
        (Op("duplicate", (1, 0, 1, 0)), G, [[0, 1, 0], [0, 1, 0], [2, 2, 0]]),
        (Op("concat", (1, 1)), [[1, 2]], [[1, 2, 2, 1]]),
        (Op("complete", (1, 0)), [[1, 0, 0]], [[1, 0, 1]]),
        (Op("bbox", (0, 0)), G, [[2, 2]]),
        (Op("paint_selected", (1, 0, 4)), G, [[0, 4, 0], [0, 0, 0], [2, 2, 0]]),
    ],
)
def test_primitives(op, value, expected):
    assert op.apply(grid(value)) == grid(expected)


@given(st.lists(st.lists(st.integers(0, 9), min_size=4, max_size=4), min_size=1, max_size=10))
def test_rotation_group(raw):
    original = grid(raw)
    turns = Program((Op("rotate", (1,)),) * 4)
    assert turns.run(original) == original
    assert turns.simplified() == Program()


def test_dsl_boundary():
    p = Program.from_json('[["rotate",1],["rotate",2],["identity"]]')
    assert p == Program((Op("rotate", (3,)),))
    assert Program.from_json(p.to_json()) == p
    for value in ('[["eval","1"]]', '[["rotate",true]]', '[["crop",0,0,0,0]]', '{"ops":[]}'):
        with pytest.raises(ValueError):
            Program.from_json(value)
    with pytest.raises(TimeoutError):
        p.run(G, perf_counter() - 1)
    with pytest.raises(ValueError):
        Op("tile", (30, 30)).apply(G)


def test_ranking():
    same, different = grid([[1, 1, 1, 1]]), grid([[1, 2, 3, 4]])
    assert residual(same, same) == 0
    assert residual(same, grid([[1, 1]])) == 0.5
    assert complexity(Program()) < complexity(Program((Op("rotate", (1,)),)))
    assert (
        score(Program(), (G,), (G,), (same,), True).mdl
        < score(Program(), (G,), (G,), (different,), True).mdl
    )


@pytest.mark.integration
def test_composition_and_search_pruning():
    task = parse_task("rotate", json.loads(EXAMPLE.read_text()))
    result = solve(task, "hybrid")
    assert result.status == "consistent"
    assert result.pruned > 0
    assert any(len(p.ops) == 2 for p in result.selected)
    assert evaluate_file(EXAMPLE, solve)["solved"]
    assert not evaluate_file(EXAMPLE, lambda task: solve(task, "geometric"))["solved"]
    capped = solve(task, "dsl", SearchConfig(candidates=1, strategy="enumerative"))
    assert capped.status == "candidate_budget"
    assert capped.attempts == ((),)
    task = Task("rot", ((grid([[1, 2, 3]]), grid([[3], [2], [1]])),), (grid([[4, 5]]),))
    assert solve(task, "geometric", SearchConfig(strategy="enumerative")).attempts[0]


def test_attempt_limit_and_multi_input():
    a, b = grid([[1]]), grid([[2]])
    assert exact_matches(((b, a), (a,)), (a, b)) == (True, False)
    with pytest.raises(ValueError):
        exact_matches(((b, a, b),), (a,))


def test_no_answer_leakage(tmp_path):
    payload = json.loads(EXAMPLE.read_text())
    payload["test"][0]["output"] = [[9]]
    private = tmp_path / "test.json"
    private.write_text(json.dumps(payload))
    seen = []

    def spy(task):
        assert set(vars(task)) == {"task_id", "demos", "queries"}
        seen.append(task.queries)
        return solve(task)

    assert not evaluate_file(private, spy)["solved"]
    assert seen[0] == parse_task("source", json.loads(EXAMPLE.read_text())).queries


@pytest.mark.integration
def test_official_public_file():
    root = Path("data/ARC-AGI-2")
    if not root.exists():
        pytest.skip("optional official public data checkout unavailable")
    (path,) = files_for(root, "validation", 1729, 1)
    row = evaluate_file(path, lambda task: solve(task, "identity"))
    assert row["query_count"] >= 1 and row["candidates"] == 1
    assert path not in files_for(root, "development", 1729, 1000)
