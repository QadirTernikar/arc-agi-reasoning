# ARC Reasoning Lab — Neuro-Symbolic Solving and Interactive Agentic Intelligence

**Mohammed Qadir Ternikar**

ARC Reasoning Lab is an experimental, CPU-first framework for neuro-symbolic reasoning and interactive agent research. Its purpose is to study which search and exploration methods transfer to new tasks under fixed budgets. The recorded public results establish the current limits of the implementation.

![Static and interactive data flow](docs/architecture/data-flow.svg)

| Benchmark | Input to the system | Evaluation in this lab |
| --- | --- | --- |
| ARC-AGI-2 | Demonstration input/output grids and unlabeled test inputs | Exact dimensions and colors on every test input, up to two trials per input |
| ARC-AGI-3 | A sequence of observed frame stacks, outcome feedback and an advertised action menu | Offline SDK scorecard for two official games, with local diagnostic metrics and a distinct toy policy comparison |

## Research framework

- **Static program synthesis.** Extract monochromatic components, compose a typed 18-operation DSL, induce color maps from demonstrations, and compare bounded enumeration and beam search. The compression-inspired ranker balances demonstration error, program complexity, and output structure.
- **Interactive agents.** Compare random, novelty-driven, memory-based, and planning policies. Episodic memory records empirical state-action outcomes. The planner uses bounded lookahead over observed transitions, with loop detection and fixed action budgets.
- **Evaluation and dashboard.** An offline judge keeps test labels outside the solver. Seeded experiment configs capture runtime, failure categories, candidate traces, and replay events. Streamlit displays grid predictions, agent decisions, and measured comparisons.

The default experiments run on CPU without model downloads or paid inference.

The earlier ARC Prize work and manuscript are documented as historical context. The framework below was implemented independently, and the tables report the experiments recorded in this repository. [Historical research](docs/HISTORICAL_RESEARCH.md) · [Research provenance](docs/RESEARCH_PROVENANCE.md)

## Measured results

### ARC-AGI-2 task exact match

| Solver | Synthetic controls | Validation subset | Public evaluation |
| --- | ---: | ---: | ---: |
| Identity | 1/12 | 0/24 | 0/120 |
| Geometry | 3/12 | 0/24 | — |
| Object search | 5/12 | 0/24 | — |
| DSL synthesis | 8/12 | 0/24 | — |
| Compression-ranked synthesis | 8/12 | 0/24 | — |
| Hybrid | 11/12 | 0/24 | 0/120 |

The 12 synthetic controls were generated with known DSL programs. The validation subset comes from public training. The public evaluation column covers all 120 official public evaluation tasks and was run for identity and hybrid. The hybrid hit its candidate cap on 116 public tasks and its time limit on 4. [Public hybrid run](results/arc2-hybrid-9e56781b636561c4/run.json)

### ARC-AGI-3

| Toy policy | Full wins / episodes | Levels completed | Actions |
| --- | ---: | ---: | ---: |
| Random | 3/8 | 9 | 484 |
| Novelty | 4/8 | 8 | 391 |
| Memory | 4/8 | 12 | 398 |
| Planner | 1/8 | 3 | 569 |
| Combined | 1/8 | 5 | 581 |

The toy matrix uses the same eight seeded scenarios for each policy. Memory exploration completed the most levels. The official SDK offline smoke test on LS20 and FT09 completed **0 levels in 160 actions** and returned an SDK scorecard of **0.0** for those two games. [Official smoke summary](results/official-sdk-smoke.json)

[All experiment artifacts](results/) · [Paired comparisons](results/paired_comparisons.json) · [Controlled static chart](results/arc2-controlled-synthetic.png) · [Toy agent chart](results/arc3-toy.png)

## Quick start on Windows

From the project root, with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools
python -m pip install -e ".[dev]"
streamlit run app/main.py --server.address 127.0.0.1
```

The dashboard opens with a synthetic rotate-and-recolor puzzle and recorded experiment artifacts. Follow [the first-session tutorial](docs/tutorials/FIRST_SESSION.md) to inspect the exact program, replay an agent action and read its measurable rationale.

### Reproduce the research

```powershell
git clone https://github.com/arcprize/ARC-AGI-2.git data/ARC-AGI-2
git -C data/ARC-AGI-2 checkout f3283f727488ad98fe575ea6a5ac981e4a188e49
arc-reasoning arc2 evaluate --config configs/arc2_hybrid.yaml
arc-reasoning arc3 evaluate --config configs/arc3_agent.yaml
python scripts/run_suite.py --public
arc-reasoning experiments compare --results results/
python scripts/plot_results.py
python scripts/paired_analysis.py
```

Use `python -m pip install -e ".[official]"` for the official SDK. The [reproduction guide](docs/EXPERIMENT_REPRODUCTION.md) gives the exact offline download and evaluation commands, seeds and limits.

## Dashboard

![Streamlit research overview](docs/screenshots/overview.png)

[Task explorer](docs/screenshots/task-explorer.png) · [Environment replay](docs/screenshots/environment-explorer.png) · [Experiment comparison](docs/screenshots/experiments.png)

## Learn the implementation

- [Learning guide](docs/LEARNING_GUIDE.md) with 25 topics, worked examples, code references and interview checks.
- [Architecture deep dive](docs/ARCHITECTURE_DEEP_DIVE.md) with module responsibilities and call graphs.
- [Research methods](docs/RESEARCH_METHODS.md) with the scoring formula, complexity and ablation design.
- [Interview preparation](docs/INTERVIEW_PREPARATION.md) with 45 questions and answers.
- [Nine executable notebooks](notebooks/) covering grids, synthesis, evaluation, agent memory, planning and replay.
- [Historical research](docs/HISTORICAL_RESEARCH.md) and [research provenance](docs/RESEARCH_PROVENANCE.md) documenting the earlier manuscript and the sources for this implementation.

## Verification

```powershell
python -m ruff check .
python -m ruff format --check src app scripts tests
python -m mypy src
python -m pytest --cov=arc_reasoning --cov-report=term-missing
python -m build
python scripts/check_notebooks.py
```

See the [local verification report](docs/VERIFICATION_REPORT.md) for checks, results and outstanding work. The GitHub Actions workflow checks lint, types, unit and integration tests, packaging, dependencies and secrets without running the full experiment suite.

## Limitations

The finite DSL lacks many ARC rules, including semantic symbol interpretation and richer object-to-object compositional effects. A consistent program can still generalize incorrectly. The interactive agent relies on exact visible partitions and sparse progress signals. Its local graph cannot plan through an undiscovered action, and its click coverage can miss key coordinates. The optional PyTorch ranker has a tested architecture and no trained performance results. The provider-neutral action interface has no measured paid-model runs. Official scorecards in this repository describe a two-game offline smoke test.

## References and license

- [ARC-AGI-2 official data and format](https://github.com/arcprize/ARC-AGI-2) · [ARC-AGI-2 paper](https://arxiv.org/abs/2505.11831)
- [ARC-AGI-3 official SDK docs](https://docs.arcprize.org/) · [ARC-AGI-3 methodology](https://docs.arcprize.org/methodology) · [ARC Prize 2026](https://arcprize.org/competitions/2026)
- [Rissanen, Modeling by shortest data description](https://doi.org/10.1016/0005-1098(78)90005-5)

Lab-authored code is [MIT-licensed](LICENSE). Benchmark data, game assets and dependencies retain their [upstream terms](docs/RESEARCH_PROVENANCE.md).
