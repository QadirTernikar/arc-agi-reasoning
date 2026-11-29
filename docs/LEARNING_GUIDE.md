# Learning guide

Start with the [first-session tutorial](tutorials/FIRST_SESSION.md). Each topic follows a value through the implemented system.

## 1. Intelligence and generalization

Learn a rule from a few examples and transfer it to a new input.

**Technical view.** Induce h from D={(xᵢ,yᵢ)} and predict h(x*). Within-task transfer and transfer across new tasks are distinct.

**Worked example.** Two rows rotated to columns suggest a quarter-turn. Test a 2×3 asymmetric grid to distinguish rotate from transpose.

**Code and data flow.** solve consumes demonstrations and unlabelled queries and returns executable programs plus trial grids. [Source](../src/arc_reasoning/arc2/synthesis.py)

**Failure mode.** Several programs fit demonstrations and disagree on the query.

**Interview.** Does perfect demo fit prove transfer? No. Exact fit only eliminates inconsistent hypotheses.

## 2. Why ARC challenges neural networks

A novel puzzle can express a rule absent from prior examples.

**Technical view.** A task-indexed predictor h_D must infer which features are causal from a small conditional dataset. A fixed label prior can fail under role shifts.

**Worked example.** Color 2 can mark a foreground component in one task and a control token in the next.

**Code and data flow.** parse_task builds D and queries. A learned model would condition on D and may never read test outputs. [Source](../src/arc_reasoning/arc2/task.py)

**Failure mode.** A model can appear to generalize by memorizing public evaluation tasks.

**Interview.** Can standard data augmentation solve this? It can encode known equivariances. It cannot enumerate all contextual rules.

## 3. Grid representations

A grid is a rectangular array of discrete colors.

**Technical view.** ARC-AGI-2 grids belong to {0,…,9}^(H×W), with 1≤H,W≤30. Tuple equality and hashing preserve both shape and values.

**Worked example.** [[1,2,3]] has shape (1,3). Transposing gives [[1],[2],[3]] with shape (3,1).

**Code and data flow.** grid validates raw values and returns an immutable tuple. shape and frequencies summarize it. [Source](../src/arc_reasoning/arc2/perception.py)

**Failure mode.** Ragged arrays, bools and colors above nine trigger errors.

**Interview.** Why use nested tuples? They provide immutable, value-based keys for equivalent search states.

## 4. Connected components and objects

Cells with equal color form groups when they touch.

**Technical view.** Label the induced adjacency graph per non-background color. Four-neighbor adjacency is Manhattan distance one. Eight-neighbor connectivity includes diagonals.

**Worked example.** [[1,0],[0,1]] contains two color-1 objects with four-connectivity and one with eight-connectivity.

**Code and data flow.** objects emits components with exclusive bounding boxes. Object.normalized subtracts the top-left offset. relations reports adjacency, displacement and containment of bounds. [Source](../src/arc_reasoning/arc2/perception.py)

**Failure mode.** A foreground majority can defeat the modal background. Box containment does not imply geometric enclosure.

**Interview.** Why store normalized supports? Objects can share geometry across positions and colors.

## 5. Symbolic transformations

A primitive applies one exact grid operation.

**Technical view.** Each registered operation is a partial function G→G with finite integer parameters and validated output shape.

**Worked example.** translate(0,1,0) on [[1,2]] returns [[0,1]] because the second cell leaves the canvas.

**Code and data flow.** Op.apply dispatches to a registered NumPy transform. _shift copies the intersection and _object_op selects by area or color. [Source](../src/arc_reasoning/arc2/dsl.py)

**Failure mode.** A shift can clip data. A selector may match nothing and invalidate the branch.

**Interview.** How does scaling differ from tiling? Scaling duplicates cells. Tiling repeats the entire pattern.

## 6. Domain-specific languages

Write programs using only available grid verbs.

**Technical view.** A typed sequence composes Grid→Grid functions. The operation registry maps opcodes to finite parameter domains.

**Worked example.** A JSON program with rotate 1 then rotate 2 simplifies to a single rotate 3.

**Code and data flow.** Program.from_json validates shape and signatures, simplified removes local identities, and run applies the resulting sequence. [Source](../src/arc_reasoning/arc2/dsl.py)

**Failure mode.** Legal parameters can still fail on a particular grid. Canonicalization is local.

**Interview.** Why avoid evaluating Python expressions? A closed registry gives safe parsing, repeatability and a finite search space.

## 7. Program synthesis

Search for a program that explains each example pair.

**Technical view.** Find p∈P with p(xᵢ)=yᵢ for every demonstration. Carry the vector of intermediate outputs so composition can be executed incrementally.

**Worked example.** Rotate the synthetic 2×3 example and induce a new color map on the aligned results. Both operations are necessary.

**Code and data flow.** solve builds prefixes. _ops generates valid candidates. _recolor checks color consistency across aligned demos. [Source](../src/arc_reasoning/arc2/synthesis.py)

**Failure mode.** Grammar, ranking or compute bounds may rule out the correct program.

**Interview.** Why include query outputs in deduplication? Programs agreeing on demonstrations may behave differently on queries.

## 8. Enumerative search

Try every surviving possibility at one depth before the next.

**Technical view.** With branching B and depth d, enumeration has O(B^d) candidate visits before hard limits.

**Worked example.** With candidates=1, the initial empty program consumes the only visit. One-step candidates are never reached.

**Code and data flow.** SearchConfig.strategy=enumerative retains all surviving children when a depth finishes. [Source](../src/arc_reasoning/arc2/synthesis.py)

**Failure mode.** Dynamic proposal generation samples a grammar. It does not enumerate all mathematically valid transforms.

**Interview.** Is search complete? Only within the generated finite grammar if the budgets permit full enumeration.

## 9. Beam search

Keep a fixed number of useful partial programs.

**Technical view.** Sort by a deterministic rank and keep K states per depth. For fixed branching, expansion count is O(dKB).

**Worked example.** With beam width one, a currently lower-error delete may displace a rotation that becomes exact after recoloring.

**Code and data flow.** solve ranks child output vectors and retains the first K in beam mode. [Source](../src/arc_reasoning/arc2/synthesis.py)

**Failure mode.** A lost prefix cannot be recovered in a later layer.

**Interview.** How would you test sensitivity? Run a paired width sweep on validation and report runtime and solved overlap.

## 10. Heuristic search

Prefer prefixes that produce something resembling the demonstration targets.

**Technical view.** Residual counts wrong overlap cells and uncovered cells over the union of the two aligned grid footprints.

**Worked example.** [[1,2]] against [[1]] has one uncovered cell over two union cells, for residual 0.5.

**Code and data flow.** residual returns a normalized mismatch and score aggregates it across all demonstrations. [Source](../src/arc_reasoning/arc2/ranking.py)

**Failure mode.** Fixed top-left alignment overpenalizes shifted copies. A larger mismatch can be one operation from an exact fit.

**Interview.** Is residual admissible for A*? No. A single primitive may change arbitrarily many cells.

## 11. Minimum Description Length

Prefer concise explanations when they fit the data.

**Technical view.** The lab uses J=12L+C+2D+R. C approximates opcode and parameter cost. L, D and R are mismatch, dispersion and regularity proxies.

**Worked example.** A rotation costs (log₂18+log₂4)/8≈0.77. A recolor charges extra bits for each changed mapping.

**Code and data flow.** complexity prices signatures. regularity uses period area and repeated shapes. Ranking.mdl computes J. [Source](../src/arc_reasoning/arc2/ranking.py)

**Failure mode.** A visually simple grid can be the wrong answer. J lacks a full probabilistic coding interpretation.

**Interview.** Why MDL-inspired? Only the program term directly resembles a code length.

## 12. Candidate ranking

Decide which valid predictions deserve the available trials.

**Technical view.** Order by priority, optional learned tie-break, and canonical program. A separate zero-residual gate is required for synthesis acceptance.

**Worked example.** Two competing rotations fit a symmetric demo and disagree on a query, so both outputs may use distinct trial slots.

**Code and data flow.** Candidate.record exports actual rank features. solve collects up to two unique grids per query. [Source](../src/arc_reasoning/arc2/synthesis.py)

**Failure mode.** Query regularity can give an undeserved priority to repetitive outputs.

**Interview.** Why deduplicate query guesses? Identical trials supply identical information and waste an opportunity.

## 13. Hybrid reasoning

Combine direct inference, object operations and compositional search.

**Technical view.** The variants increase grammar and budget scope, then change priority and add global color induction. DSL versus compression isolates ranking.

**Worked example.** Hybrid can infer a color map once a rotation aligns pixels. Pure geometry cannot change color.

**Code and data flow.** _ops combines geometry, shape/palette limits and object operations. _recolor proposes a global map only in hybrid mode. [Source](../src/arc_reasoning/arc2/synthesis.py)

**Failure mode.** Objects versus DSL changes both grammar and depth. Its score difference has multiple causes.

**Interview.** Why does identity copy even when demos differ? It is a simple negative control. The fitting solvers abstain without a consistent program.

## 14. Neuro-symbolic integration

A learned score can help choose an explicit program.

**Technical view.** TransformerRanker computes hθ(D,p) from token embeddings and positional attention. The optional hook supplies a tie-break after the primary rank.

**Worked example.** Generate tokens for a rotation, run the CPU encoder and backpropagate from a scalar loss.

**Code and data flow.** tokenize encodes bounded grids and operations. forward pools masked tokens. scorer binds a Task for solve. [Source](../src/arc_reasoning/arc2/neural.py)

**Failure mode.** Truncated grids lose information and untrained weights provide no performance evidence.

**Interview.** Why keep symbolic validation? A scalar preference cannot enforce exact demonstration matches.

## 15. Interactive environments

Every action can change what the agent sees next.

**Technical view.** The agent observes oₜ, chooses aₜ∈A(oₜ), receives a frame stack and progress/status feedback. Dynamics may be partially observable.

**Worked example.** ACTION6 supplies x and y in [0,63]. The adapter also checks that the game currently advertises it.

**Code and data flow.** Observation validates frames and level counters. OfficialEnvironment converts SDK reset and step results using from_sdk. [Source](../src/arc_reasoning/arc3/environment.py)

**Failure mode.** An unavailable game or missing frame must be surfaced as an integration failure.

**Interview.** Why use an adapter? A common reset/step interface isolates SDK changes and permits toy testing.

## 16. Agent perception

Recognize visible states and estimate changes.

**Technical view.** Hash the final image, dimensions, progress and menu. Match only unique color-and-area component signatures for displacement.

**Worked example.** Move right in the toy maze. Two pixels change and the player displacement is (+1,0).

**Code and data flow.** state_id hashes visible state. regions finds components. difference emits shape, cell and motion changes. [Source](../src/arc_reasoning/arc3/perception.py)

**Failure mode.** An identical-looking state may hide different internal variables. Changes in object area break matching.

**Interview.** Why keep multiple frames in replay? Transient evidence can be inspected even when the current policy uses the final frame.

## 17. Exploration and exploitation

Spend actions learning effects or following a learned route.

**Technical view.** Memory prioritizes 1/√(1+n(s,a)), penalizes predicted self-loops, and rewards low-visit successors. Combined introduces seeded epsilon moves.

**Worked example.** If a click repeatedly gives no change, its state-action score falls. An untested action becomes more attractive.

**Code and data flow.** run_episode constructs validated candidates and chooses random, novelty, memory or planned actions. [Source](../src/arc_reasoning/arc3/agent.py)

**Failure mode.** Visual novelty is not necessarily progress. A new animation may consume a budget without discovery.

**Interview.** What does epsilon do? It allocates a configured probability to a seeded random proposal.

## 18. Transition models

Remember how an action tends to change a visible state.

**Technical view.** For each (s,a), count outcomes N(s,a,s′). Predict the mode with confidence Nmode/(Ntotal+1).

**Worked example.** Observing a→b twice gives confidence 2/3. A third a→c outcome lowers it to 1/2.

**Code and data flow.** Memory.observe updates exact counters and action effects. predict returns the mode, confidence and samples. [Source](../src/arc_reasoning/arc3/memory.py)

**Failure mode.** Aliased observations can have unstable outcomes and the confidence is not globally calibrated.

**Interview.** How do effects differ from transitions? Effects pool by action name for diagnostics. Transitions are keyed by a full action in a state.

## 19. Goal inference

Use progress feedback to prioritize discovered routes.

**Technical view.** Mark outcomes associated with increased levels. Rank observed nonterminal progress above reachable states with untried actions.

**Worked example.** Suppose a previously discovered route led to a level increase. The planner can prioritize that recorded landmark when it is reachable.

**Code and data flow.** plan inspects empirical paths and labels the target as progress or frontier. [Source](../src/arc_reasoning/arc3/planning.py)

**Failure mode.** Because state includes level, earlier goals may be unreachable. The policy does not infer latent win conditions.

**Interview.** Does it use colors as hard-coded toy goals? No. Goal rules are in the environment. Policy uses progress counters and observed state changes.

## 20. Episodic memory

Record the events required to explain a run.

**Technical view.** The serialized envelope stores visits, sparse transitions, effects, recent IDs, flags and observation/action events.

**Worked example.** Dump memory, round-trip through JSON and reload it. Predicting a known action gives the same transition count.

**Code and data flow.** Memory.dump turns counters and tuple keys into portable values. load rebuilds them. [Source](../src/arc_reasoning/arc3/memory.py)

**Failure mode.** Full frame stacks grow with resolution and episode length. JSON size omits memory overhead.

**Interview.** What is reused during a run? The policy reuses compressed transition counts and effect summaries.

## 21. Planning

Check where known actions can lead before moving.

**Technical view.** BFS follows modal edges with confidence at least 0.5. It bounds expansions and path length. Path confidence multiplies edge values.

**Worked example.** Given a→b→c and c an observed progress state, three allowed expansions recover a two-step route.

**Code and data flow.** plan returns a first Action, destination, horizon, confidence and expansion count, or no route. [Source](../src/arc_reasoning/arc3/planning.py)

**Failure mode.** State-only deduplication can retain a weaker path. Unknown edges cannot be planned through.

**Interview.** Why choose BFS? Actions have a uniform step cost and unseen game heuristics are unreliable.

## 22. Action budgets and efficiency

Measure how many interactions an agent needed.

**Technical view.** Local novelty productivity is (unique states−1)/max(1,actions). Official RHAE has a different denominator based on human reference actions.

**Worked example.** Five distinct states from eight actions yields 0.5 novel states per action even if no level was completed.

**Code and data flow.** AgentConfig sets action, click and planning ceilings. run_episode checks time and logs remaining actions. [Source](../src/arc_reasoning/arc3/agent.py)

**Failure mode.** A synchronous environment call can outlast the wall-clock guard. More novelty can reward incidental visuals.

**Interview.** What makes a fair comparison? Hold games, versions, seeds, legal proposals and action budgets fixed.

## 23. Benchmark evaluation

Measure exact predictions and game efficiency with their own protocols.

**Technical view.** Static success is a conjunction across queries, each with at most two guesses. Official interactive scoring comes from a toolkit scorecard.

**Worked example.** If one of two static queries is wrong, task accuracy is zero while query accuracy is 50%.

**Code and data flow.** evaluate_file calls the solver first, decodes expected answers, and scores exact_matches. summarize combines integer denominators. [Source](../src/arc_reasoning/evaluation/static.py)

**Failure mode.** Treating query and task accuracy as comparable inflates success on multi-query tasks.

**Interview.** Does toy success contribute to official ARC-AGI-3? No. Local toys have no official human baseline or benchmark aggregation.

## 24. Scientific reproducibility

Record all inputs and limits behind a measured result.

**Technical view.** Metadata anchors a run to hashes of source and sorted dataset bytes plus algorithm, config, environment and seed.

**Worked example.** Change the beam from 18 to 19. The canonical configuration changes the run ID even if its solved set does not.

**Code and data flow.** metadata derives the identity. save writes CSV, replay and JSON, with run.json as the final cache marker. [Source](../src/arc_reasoning/core/registry.py)

**Failure mode.** Machine load can alter a wall-clock-limited run. An identical hash alone cannot establish scientific validity.

**Interview.** Why keep a validation split? Use it for development while preserving a distinct final public evaluation.

## 25. Limitations and research directions

Use measured failures to decide what needs work.

**Technical view.** A no-consistent-program failure suggests grammar or search constraints. A test mismatch after demo fit suggests underspecification, weak priors or ambiguity.

**Worked example.** When a larger beam fits more demos but solves fewer queries, inspect selected programs and how the held-out predictions differ.

**Code and data flow.** evaluate_file records failure status and trace. summarize reports consistent-fit and solved denominators. [Source](../src/arc_reasoning/evaluation/static.py)

**Failure mode.** Adding verbs can harm search under a fixed cap. Toy wins can conceal failures in official games.

**Interview.** What study would you run next? Preregister one grammar or state-representation change and measure it on paired validation before another public run.

