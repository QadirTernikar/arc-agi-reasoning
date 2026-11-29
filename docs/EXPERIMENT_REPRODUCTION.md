# Experiment reproduction

Run all commands from the repository root. Python 3.12 is the tested setup for the whole platform and required by the current official SDK. Core static solving and toy interaction also run under Python 3.10.

## Environment and public data

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools
python -m pip install -e ".[dev]"
git clone https://github.com/arcprize/ARC-AGI-2.git data/ARC-AGI-2
git -C data/ARC-AGI-2 checkout f3283f727488ad98fe575ea6a5ac981e4a188e49
```

On Linux/macOS use `python3.12 -m venv .venv` and `source .venv/bin/activate`. On Windows you can run `& .\.venv\Scripts\python.exe` directly when script activation is unavailable.

## Static validation, public evaluation and toy agent matrix

```text
python scripts/run_controls.py
python scripts/run_suite.py --public
arc-reasoning experiments compare --results results/
python scripts/plot_results.py
python scripts/paired_analysis.py
```

The control suite generates twelve grammar-aligned synthetic tasks with seed 914 and two test inputs per task. Scores on these controls measure implementation behavior for known transform families. On Windows, add `-c experiments/windows-py312-constraints.txt` to the install command to reuse the recorded packages. [Recorded constraints](../experiments/windows-py312-constraints.txt)

The suite reads the YAML files under `configs/`. It runs six static variants on a fixed 24-task validation subset, two static variants on all 120 public evaluation tasks, and five local agent variants on four seeds (1729–1732) for each of two toy games. ARC-AGI-2 validation IDs satisfy SHA-256(task ID) mod 5 = 0 within public training. The experimental suite reads public evaluation files only in its explicit public stage. The upstream README's task-success section specifies two trials, although a later format paragraph mentions three. This evaluator uses the explicit two-trial success criterion. Seeded task selection orders IDs by SHA-256(seed and ID). Use `--results reruns` to compare new measurements without replacing supplied artifacts. Use `--refresh` to ignore a matching cache. [ARC-AGI-2 upstream](https://github.com/arcprize/ARC-AGI-2)

Static hybrid and compression search use two operations, a beam of 18, a cap of 1,000 candidates and an 8-second wall-clock guard per task. Static baselines use zero or one operation where specified. Toy episodes permit 80 actions and 48 planning nodes per planning call. See the exact configuration recorded in each JSON. Dataset and source hashes, Python/package versions, seed and hardware are in `run.json`. Runtime is sensitive to hardware, dependency versions, process load and cache warmth.

Individual runs can be reproduced with the corresponding YAML:

```text
arc-reasoning arc2 evaluate --config configs/arc2_hybrid.yaml
arc-reasoning arc2 evaluate --config configs/arc2_public_hybrid.yaml
arc-reasoning arc3 evaluate --config configs/arc3_agent.yaml
```

## Official ARC-AGI-3 offline smoke test

```text
python -m pip install -e ".[official]"
python scripts/fetch_public_games.py
arc-reasoning arc3 evaluate --config configs/arc3_official.yaml --results official-smoke/
```

The download helper uses the official toolkit in NORMAL mode to obtain public game files. The evaluation then runs in OFFLINE mode, so local actions do not submit competition results. This run uses LS20 and FT09, one episode per game, seed 0, 80 actions each. Online mode is available via `configs/arc3_online.yaml`; the online SDK can create scorecards on ARC Prize infrastructure. See the upstream access terms before using it. [Official SDK modes](https://docs.arcprize.org/local-vs-online)

## Code, notebooks and viewer

```text
python -m ruff check .
python -m ruff format --check src app scripts tests
python -m mypy src
python -m pytest --cov=arc_reasoning --cov-report=term-missing
python -m build
python scripts/check_notebooks.py
streamlit run app/main.py --server.address 127.0.0.1 --server.port 8767
```

With Edge installed, run `python -m pip install playwright` and `python scripts/check_dashboard.py` while the app is running. With a Chromium browser installed through Playwright, use the appropriate supported browser channel or a system Edge installation. The notebook checker runs each notebook in a fresh local Python kernel from the repository root. To use JupyterLab interactively, install `jupyterlab` in the same environment and open a notebook under `notebooks/`.

The optional neural smoke test exercises tokenization, CPU forward/backward, and integration into candidate ranking. Install `.[neural]` and run `python -m pytest tests/test_neural.py`. A learned-ranking benchmark requires separately trained weights and is outside the reported experiments.

