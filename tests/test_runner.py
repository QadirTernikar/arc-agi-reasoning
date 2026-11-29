import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from arc_reasoning.cli import app
from arc_reasoning.core.registry import collect
from arc_reasoning.core.runner import InteractiveConfig, StaticConfig, interactive, static


@pytest.mark.integration
def test_cli_and_registry(tmp_path):
    cli = CliRunner()
    config = tmp_path / "toy.yaml"
    config.write_text("games: [switches]\nepisodes: 1\nseed: 3\nagent: {actions: 5}\n")
    output = tmp_path / "results"
    result = cli.invoke(
        app, ["arc3", "evaluate", "--config", str(config), "--results", str(output)]
    )
    assert result.exit_code == 0, result.output
    (first,) = collect(output)
    assert first["dataset"]["mode"] == "toy"
    assert first["metrics"]["sdk_scorecard_score"] is None
    target = output / first["id"]
    assert (target / "metrics.csv").is_file()
    assert json.loads((target / "replays.json").read_text())[0]["initial"]
    cached = interactive(
        InteractiveConfig(games=["switches"], episodes=1, seed=3, agent={"actions": 5}), output
    )
    assert cached["created_utc"] == first["created_utc"]
    assert cli.invoke(app, ["experiments", "compare", "--results", str(output)]).exit_code == 0


@pytest.mark.integration
def test_static_artifacts(tmp_path):
    training = tmp_path / "data/training"
    training.mkdir(parents=True)
    sample = Path("examples/rotate_recolor.json").read_bytes()
    for i in range(10):
        (training / f"{i}.json").write_bytes(sample)
    run = static(StaticConfig(dataset=tmp_path, split="development", limit=2), tmp_path / "results")
    assert run["metrics"]["task_count"] == run["metrics"]["tasks_solved"] == 2
    assert all("answers" not in row for row in run["rows"])
