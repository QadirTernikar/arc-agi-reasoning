# Architecture deep dive

```mermaid
flowchart LR
    Y[YAML] --> C[CLI and typed runner]
    C --> E2[Static offline judge]
    E2 --> T[Blind task]
    T --> S[Budgeted synthesizer]
    S --> D[Typed grid DSL]
    D --> O[Object perception]
    S --> R[Candidate ranking]
    S --> E2
    C --> E3[Interactive evaluation]
    E3 --> I[SDK or toy adapter]
    I --> A[Episode policy]
    A --> M[Episodic memory]
    M --> P[Empirical planner]
    P --> A
    E2 --> J[Experiment registry]
    A --> J
    J --> V[Streamlit and notebooks]
```

## Static packages

- **arc2/task.py** defines the immutable Task with task ID, demonstrations and test inputs. `parse_task` parses that interface from the ARC JSON structure.
- **arc2/perception.py** validates and hashes grids as tuples. `shape`, `frequencies` and `background` extract base statistics. `objects` uses SciPy labeling with adjustable connectivity. `Object` exposes area, exclusive box and normalized support. `group_shapes` indexes by normalized support. `relations` gives offsets, box containment and four-neighbor adjacency. `period` and `symmetries` test exact repeated structure.
- **arc2/dsl.py** defines a finite `Primitive` registry. `Op` validates one signature and executes NumPy transforms. `Program` composes them, validates maximum sequence length, serializes/deserializes and simplifies identities and inverse pairs. `_shift` clips using slice overlap, `_box` checks crop bounds, and `_repeat` enforces output size before scaling or tiling. `_pick` and `_object_op` select by area/color, crop, retain, remove, duplicate or repaint. `_symmetry` paints background from a reflected raster. `_concat` appends a whole raster or its reflection.
- **arc2/synthesis.py** defines `SearchConfig` and `SearchResult`. `_recolor` checks a shared mapping over aligned demonstrations. `_infer_dimensions` proposes shared integer expansion and padding. `_ops` generates candidates from dimensions, palette, objects and geometry. `solve` applies operations to prefix output vectors, removes invalid or dominated vectors, retains bounded frontiers, and selects distinct predictions from zero-loss candidates. `Candidate.record` exports ranking terms.
- **arc2/ranking.py** computes `residual` over the union of grid footprints. `regularity` uses exact periods and shape classes. `complexity` prices finite opcode and parameter domains. `score` produces `Ranking` and its actual search priority.
- **arc2/neural.py** uses `tokenize` to serialize the first four demonstrations and each program. `TransformerRanker.forward` embeds tokens and positions, masks padding and returns one scalar per batch item. `scorer` binds a Task and connects the optional scorer to the synthesis tie-break.
- **evaluation/static.py** uses `files_for` to partition public training by ID and choose a seeded subset, retains an ordered content digest and passes a blind Task to `evaluate_file`'s solver. `exact_matches` checks shape, colors and guess count. `summarize` reports task, query and demonstration consistency denominators.

```mermaid
sequenceDiagram
    participant Judge
    participant Solver
    participant DSL
    Judge->>Solver: Blind Task
    loop Depth and candidate budget
        Solver->>DSL: Apply next Op to intermediate grids
        DSL-->>Solver: Valid outputs or domain error
    end
    Solver-->>Judge: Up to two distinct predictions per query
    Judge->>Judge: Decode labels and score all queries
```

## Interactive packages

- **arc3/environment.py** defines immutable validated `Action` and `Observation` models. `Environment` is the reset/step protocol. `from_sdk` converts the raw frame stack and enum states. `OfficialEnvironment` checks the current action menu and forwards click data. `ToyEnvironment` owns two independent rule engines behind the same interface.
- **arc3/perception.py** hashes visible state, progress and action menu in `state_id`. `regions` extracts components and representative coordinates. `difference` detects changes and unambiguous displacement. `legal_actions` adds bounded spatial click proposals to the simple legal actions.
- **arc3/memory.py** stores visits, recent history, exact transition counters, action effect summaries and episode events. `Memory.observe` updates all of them. `predict` returns modal outcome, confidence and observations. `dump` and `load` round-trip keys, counters and events.
- **arc3/planning.py** defines `Plan` and bounded `plan`. It builds an adjacency index from past state-action pairs, searches modal transitions and returns the first action of the best reachable objective.
- **arc3/agent.py** defines resource bounds in `AgentConfig`. `provider_action` validates an optional provider's response against the legal proposal set. `run_episode` applies the selected policy, monitors loops and budgets, records actual and expected outcomes and returns an inspection-ready replay.
- **evaluation/interactive.py** opens the optional SDK via `open_sdk`, wraps games with `make_sdk`, and `aggregate` pools game counts, level progress, actions, novelty, planning time, serialized memory and failure categories.

```mermaid
sequenceDiagram
    participant Env
    participant Agent
    participant Memory
    participant Planner
    Env-->>Agent: Initial frame and legal menu
    loop Action and time budget
        Agent->>Memory: Predict observed action outcomes
        Agent->>Planner: Find a known route
        Agent->>Env: Validated action
        Env-->>Agent: Frame stack and progress
        Agent->>Memory: Empirical transition and replay event
    end
```

## Shared support and rendering

- **core/runner.py** uses validated configuration and safe YAML loading, derives experiment metadata, checks the cache, runs the chosen evaluation, and finalizes SDK scorecards in interactive mode.
- **core/registry.py** hashes Python sources and connects them to the Git base, dependency versions, dataset and configuration. `write` replaces JSON atomically. `save` writes metrics CSV and optional replay data before the final run marker. `collect` reads completed markers.
- **cli.py** owns the Typer route tree for both evaluation flows and experiment comparison.
- **visualization/grids.py** maps discrete colors and object bounds into Plotly. **app/main.py** presents architecture, static puzzles, replays, outcome comparisons and research methods. The app reads artifact records directly. **scripts/** contain benchmark orchestration, paired analysis, notebooks and browser checks.

