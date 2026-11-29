import json
from pathlib import Path

import pytest

from arc_reasoning.arc2.dsl import Op, Program
from arc_reasoning.arc2.synthesis import solve
from arc_reasoning.arc2.task import parse_task


def test_optional_encoder():
    torch = pytest.importorskip("torch")
    from arc_reasoning.arc2.neural import TransformerRanker, tokenize

    task = parse_task("example", json.loads(Path("examples/rotate_recolor.json").read_text()))
    program = Program((Op("rotate", (1,)),))
    model = TransformerRanker(width=16)
    value = model(torch.tensor([tokenize(task, program)]))
    assert value.shape == (1,)
    value.square().mean().backward()
    assert model.head.weight.grad is not None
    assert solve(task, "geometric", learned_score=model.scorer(task)).examined > 0
