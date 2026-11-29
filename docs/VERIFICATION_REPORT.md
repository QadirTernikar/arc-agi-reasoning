# Local verification report

Verified November 29, 2026 on Windows with Python 3.12.16. The existing Git history was retained. Changes are available for local review.

## Executed experiments

| Solver | Synthetic controls | Validation subset | Public evaluation |
| --- | ---: | ---: | ---: |
| Identity | 1/12 | 0/24 | 0/120 |
| Geometry | 3/12 | 0/24 | — |
| Object search | 5/12 | 0/24 | — |
| DSL synthesis | 8/12 | 0/24 | — |
| Compression-ranked synthesis | 8/12 | 0/24 | — |
| Hybrid | 11/12 | 0/24 | 0/120 |

The controls measure known grammar mechanisms. Adding global color induction solved the three recolor controls missed by the compression variant. Both variants missed `crop_scale` with the configured budget. The control program requires a smaller intermediate crop than the observed final output, a pattern the current proposal generator handles poorly. [Hybrid controls](../results/arc2-hybrid-906bb3a7d4fbe49a/run.json)

On validation, task `b230c067` fit demonstrations with the two-step program below and missed its test grid. The judge retained the score and the rejected prediction without publishing the expected grid. [Hybrid validation trace](../results/arc2-hybrid-321a97c3d8f56e5a/run.json)

```json
[["paint_selected",1,0,2],["recolor",0,1,2,3,4,5,6,7,1,9]]
```

On all 120 public evaluation tasks, hybrid found 0 consistent programs. It examined 118,385 candidates in 310.7 seconds of aggregate wall time. It reached the 1,000-candidate ceiling on 116 tasks and the 8-second guard on 4. These are bounded local measurements. The 0 score alone cannot identify whether more search or a different grammar would improve results. [Public hybrid trace](../results/arc2-hybrid-9e56781b636561c4/run.json)

| Toy policy | Full wins / episodes | Levels completed | Actions |
| --- | ---: | ---: | ---: |
| Random | 3/8 | 9 | 484 |
| Novelty | 4/8 | 8 | 391 |
| Memory | 4/8 | 12 | 398 |
| Planner | 1/8 | 3 | 569 |
| Combined | 1/8 | 5 | 581 |

The combined policy selected a planned move 406 times in 581 actions. It yielded 0.125 novel states per action on average, versus 0.414 for memory exploration. Seven combined episodes exhausted the action budget. These measurements support an investigation of whether prioritizing known routes displaces local discovery. They do not establish that cause. [Combined replay](../results/arc3-combined-c77077d84b9a50f5/replays.json) · [Memory replay](../results/arc3-memory-62f148dc92d99321/replays.json)

The official toolkit smoke ran one episode each of `ls20-9607627b` and `ft09-0d8bbf25` in OFFLINE mode. Each used 80 actions. The two episodes attempted 2 levels, completed 0, and received an SDK scorecard of 0.0. The replay imagery stays in the ignored local output directory. [Official smoke summary](../results/official-sdk-smoke.json)

## Verification status

| Check | Outcome |
| --- | --- |
| Editable install and compatibility | Python 3.12 install verified with dev, official SDK and neural extras. The base 3.10 environment ran 48 tests and skipped optional PyTorch. |
| Static analysis | Ruff lint and format check passed. mypy checked 23 source files. |
| Test suite | 49 passed on Python 3.12, 92% package statement coverage. Includes the optional CPU transformer, official static data, answer-boundary checks and SDK contract fixtures. |
| Package build | Wheel and source distribution built locally. |
| Official public interactive smoke | Two allowed games fetched with the SDK and executed locally. |
| Local dashboard | All five views passed an Edge browser check. Four screenshots are under [docs/screenshots](screenshots/). |
| Educational notebooks | All nine ran in local IPython kernels and produced display output. |
| Dependencies | The Python 3.12 environment had no known findings in pip-audit. An initial Python 3.10 development environment reported transitive advisories. The project recommends Python 3.12 for development and the dashboard. |
| Secret scan | Gitleaks ran on the initial Git history and the publication file set with zero findings. |
| Data and artifacts | Public ARC-AGI-2 and public ARC-AGI-3 game files remain ignored. Results include reproducible metrics, predictions, and toy replay imagery. Static answers, official replay imagery, private data, credentials and model weights are absent from the publication set. |

## Unverified and remaining work

The project has no measured trained neural-ranking or provider-assisted performance. The two-game official run verifies the SDK adapter and provides a scoped offline scorecard. A broader official benchmark and hosted GitHub Actions runs remain unverified. Source-level limits include a finite grid grammar, visible-state aliasing, coordinate proposal coverage and bounded planning over observed edges. No work was blocked for the recorded CPU experiments and local publication preparation. GitHub publishing awaits author review.

[Reproduction commands](EXPERIMENT_REPRODUCTION.md) · [Research methods](RESEARCH_METHODS.md) · [Historical provenance](HISTORICAL_RESEARCH.md)

