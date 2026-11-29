# Experiment artifacts

Each measured run contains `run.json` (provenance, metrics, row details and static candidate traces) and `metrics.csv` (scalar per-task or per-episode metrics). Toy runs also include `replays.json`. The PNG plots were generated from these records. Read [the reproduction guide](../docs/EXPERIMENT_REPRODUCTION.md) for exact settings.

Official game execution is reproduced locally with the SDK. Reported smoke metrics are summarized in the verification report. The `official-smoke/` replay directory and the downloaded game assets are local and ignored.

