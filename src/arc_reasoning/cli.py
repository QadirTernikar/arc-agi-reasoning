"""Command-line entry points used by the documented experiments."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from .core.registry import collect
from .core.runner import InteractiveConfig, StaticConfig, interactive, load_config, static

app = typer.Typer(no_args_is_help=True)
arc2 = typer.Typer(no_args_is_help=True)
arc3 = typer.Typer(no_args_is_help=True)
experiments = typer.Typer(no_args_is_help=True)
app.add_typer(arc2, name="arc2")
app.add_typer(arc3, name="arc3")
app.add_typer(experiments, name="experiments")


@arc2.command("evaluate")
def arc2_evaluate(
    config: Annotated[Path, typer.Option(exists=True)],
    results: Path = Path("results"),
    refresh: bool = False,
) -> None:
    """Score an ARC-AGI-2 experiment using two attempts per test input."""
    run = static(StaticConfig.model_validate(load_config(config)), results, refresh)
    typer.echo(json.dumps({key: run[key] for key in ("id", "metrics")}, indent=2))


@arc3.command("evaluate")
def arc3_evaluate(
    config: Annotated[Path, typer.Option(exists=True)],
    results: Path = Path("results"),
    refresh: bool = False,
) -> None:
    """Run interaction and save an observation/action replay."""
    run = interactive(InteractiveConfig.model_validate(load_config(config)), results, refresh)
    typer.echo(json.dumps({key: run[key] for key in ("id", "metrics")}, indent=2))
    if all(r["failure"] == "environment_unavailable" for r in run["rows"]):
        raise typer.Exit(2)


@experiments.command("compare")
def compare(results: Path = Path("results")) -> None:
    """Compare recorded metrics with explicit dataset or environment labels."""
    for run in collect(results):
        group = run["dataset"].get("split", run["dataset"].get("mode"))
        typer.echo(json.dumps({"id": run["id"], "dataset_group": group, "metrics": run["metrics"]}))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    app()


if __name__ == "__main__":
    main()
