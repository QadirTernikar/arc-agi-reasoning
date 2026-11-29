# Research methods

## Static task search

Synthesis starts from the empty program and uses demonstration outputs to constrain the proposal palette, integer expansion ratios, padding, fixed crops and optional global color induction. Each proposed operation is applied to an intermediate vector containing every demonstration and query. Invalid operations are pruned. Search also prunes equivalent intermediate vectors and retains a parsimonious representative. Including query predictions in this vector allows demo-equivalent candidates to survive when they predict distinct answers. A candidate needs zero demonstration loss before it can supply guesses, except for the unconditional identity baseline.

For an actual grid with area A and target area B, let O denote the area of their top-left aligned overlap and M count differing cells inside it. The lab uses these quantities for ranking.

```text
ell = (A + B − 2O + M) / (A + B − O)
L   = mean_i ell_i
D   = max_i ell_i − min_i ell_i
C   = sum_over_ops(log2(number of opcodes) + parameter_bits) / 8
R   = mean_queries(0.5 × period_area / grid_area
                 + 0.5 × shape_class_count / max(1, object_count))
J   = 12L + C + 2D + R
```

Parameter bits are log₂(domain size) per argument, except global recoloring charges log₂90 per changed mapping. The query regularity term uses predicted grids. No query labels enter ranking. Repeated output patterns and repeated shapes lower the ranking cost and can misrank irregular solutions. L and D vanish on exact demo fits. The formula is a heuristic with weighted proxies. The residual-ranked comparison uses 12L + 0.01 × operation count.

Breadth-first enumeration keeps all surviving children at a layer. Beam mode keeps the best K. If B bounds generated children and d bounds depth, enumeration visits O(B^d) nodes before the hard cap and beam visits O(dKB). Each candidate executes on every grid. Object and grid cost depend on area and palette. Period checks scan the raster for candidate divisors. The deadline is cooperative. The evaluation judge applies the two-trial limit per query and requires all queries to match for task credit. [ARC-AGI-2 format and task success criterion](https://github.com/arcprize/ARC-AGI-2)

The ablation ladder compares identity, geometry, one-step object search, residual-ranked composition, MDL-ranked composition and hybrid with global color induction. DSL versus compression holds the grammar and budget fixed. Compression versus hybrid adds induction. Objects versus DSL changes grammar and depth jointly, so that comparison estimates a bundled intervention.

## Interactive state and planning

The agent receives frame stacks and advertised action names through its adapter. It uses the final frame, level and menu for observation IDs. In consecutive frames it matches uniquely identifiable components by (color, area), giving a conservative motion signal. No game internals are provided to the policy. Click proposals sample components and one rotating coverage cell.

Memory tracks empirical N(s,a,s′) per full action and summarizes visual effects per action name. The modal successor has confidence N(s,a,mode)/(1+N(s,a)). Random samples the bounded proposals. Novelty discounts globally frequent action names. Memory chooses underexplored state/action pairs with 1/√(1+N(s,a)), penalizes predicted self-loops and favors transitions to less-visited states. The planner searches the modal graph, prioritizes observed progress or reachable frontiers, ignores terminal targets and bounds the expansion count and horizon. Path confidence is the product of edge confidences. Combined tries locally unknown actions first, switches to the planner when actions are known or a loop is detected, and allows seeded epsilon exploration.

Graph construction is linear in stored transition keys for each call. The planner approximates a future state's action menu using the current spatial proposals. On click games, a nominal frontier can therefore be an artifact of the proposal set. Searching unknown edges is impossible under this model. Earlier level landmarks may be unreachable once new levels begin. State aliasing can make empirical transitions unreliable. Reported memory is the serialized JSON size, not process RSS, and synchronous adapter calls can exceed the cooperative wall-clock guard.

The two toy games test motion discovery and a coordinate-dependent toggling problem. Episode outcomes, level progress, novelty yield and action budgets are local diagnostics. The official smoke uses two real SDK games in offline mode. The local toolkit scorecard is recorded separately and scoped to the tested games. Official benchmark scoring compares completed levels against human action baselines. [ARC-AGI-3 scoring methodology](https://docs.arcprize.org/methodology)

## Research interpretation

The public training collection supplies a hash-based validation partition. The public evaluation collection is scored separately with fixed configurations. Public task results describe local offline exact match. Multi-query task rate can be lower than query rate. Compare candidates, stop reasons and fit-to-test transfer alongside scores.

The neural module uses masked attention for optional learned tie-breaking. Its tests demonstrate tokenization, gradients and execution with the symbolic acceptance gate. Performance with trained weights and provider-assisted gameplay remains unmeasured.

