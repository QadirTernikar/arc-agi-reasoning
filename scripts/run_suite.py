"""Run the fixed validation and local agent matrices; opt in to public evaluation."""

import argparse
import json
from pathlib import Path

from arc_reasoning.core.runner import (
    InteractiveConfig,
    StaticConfig,
    interactive,
    load_config,
    static,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    arc2 = ["identity", "geometric", "objects", "dsl", "compression", "hybrid"]
    if args.public:
        arc2 += ["public_identity", "public_hybrid"]
    for name in arc2:
        config = StaticConfig.model_validate(load_config(Path(f"configs/arc2_{name}.yaml")))
        run = static(config, args.results, args.refresh)
        print(json.dumps({"id": run["id"], "metrics": run["metrics"]}), flush=True)
    for name in ["random", "novelty", "memory", "planner", "agent"]:
        config3 = InteractiveConfig.model_validate(load_config(Path(f"configs/arc3_{name}.yaml")))
        run = interactive(config3, args.results, args.refresh)
        print(json.dumps({"id": run["id"], "metrics": run["metrics"]}), flush=True)


if __name__ == "__main__":
    main()
