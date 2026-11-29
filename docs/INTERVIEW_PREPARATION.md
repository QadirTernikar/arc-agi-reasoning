# Interview preparation

Use the [learning guide](LEARNING_GUIDE.md) and the experiments to explain each answer with observable evidence.

## 1. Does perfect demo fit prove transfer?

No. Exact fit only eliminates inconsistent hypotheses.

## 2. Can standard data augmentation solve this?

It can encode known equivariances. It cannot enumerate all contextual rules.

## 3. Why use nested tuples?

They provide immutable, value-based keys for equivalent search states.

## 4. Why store normalized supports?

Objects can share geometry across positions and colors.

## 5. How does scaling differ from tiling?

Scaling duplicates cells. Tiling repeats the entire pattern.

## 6. Why avoid evaluating Python expressions?

A closed registry gives safe parsing, repeatability and a finite search space.

## 7. Why include query outputs in deduplication?

Programs agreeing on demonstrations may behave differently on queries.

## 8. Is search complete?

Only within the generated finite grammar if the budgets permit full enumeration.

## 9. How would you test sensitivity?

Run a paired width sweep on validation and report runtime and solved overlap.

## 10. Is residual admissible for A*?

No. A single primitive may change arbitrarily many cells.

## 11. Why MDL-inspired?

Only the program term directly resembles a code length.

## 12. Why deduplicate query guesses?

Identical trials supply identical information and waste an opportunity.

## 13. Why does identity copy even when demos differ?

It is a simple negative control. The fitting solvers abstain without a consistent program.

## 14. Why keep symbolic validation?

A scalar preference cannot enforce exact demonstration matches.

## 15. Why use an adapter?

A common reset/step interface isolates SDK changes and permits toy testing.

## 16. Why keep multiple frames in replay?

Transient evidence can be inspected even when the current policy uses the final frame.

## 17. What does epsilon do?

It allocates a configured probability to a seeded random proposal.

## 18. How do effects differ from transitions?

Effects pool by action name for diagnostics. Transitions are keyed by a full action in a state.

## 19. Does it use colors as hard-coded toy goals?

No. Goal rules are in the environment. Policy uses progress counters and observed state changes.

## 20. What is reused during a run?

The policy reuses compressed transition counts and effect summaries.

## 21. Why choose BFS?

Actions have a uniform step cost and unseen game heuristics are unreliable.

## 22. What makes a fair comparison?

Hold games, versions, seeds, legal proposals and action budgets fixed.

## 23. Does toy success contribute to official ARC-AGI-3?

No. Local toys have no official human baseline or benchmark aggregation.

## 24. Why keep a validation split?

Use it for development while preserving a distinct final public evaluation.

## 25. What study would you run next?

Preregister one grammar or state-representation change and measure it on paired validation before another public run.

## 26. How do you implement non-wrapping translation?

Fill the destination, compute the intersection under the offset and copy just those slices. Rolling incorrectly moves clipped pixels to the opposite edge.

## 27. How can connected components be written without SciPy?

Maintain a visited bitmap and queue. For each unseen foreground cell, traverse equal-color neighbors and mark when enqueuing. Work is linear in the fixed-degree raster graph.

## 28. What does a visible-state key omit?

It omits game internals, previous actions and transient animation frames. Add history features if empirical evidence shows unstable outcomes for the same key.

## 29. How would you detect label leakage?

Replace test labels with sentinel grids and use a spy solver. Its Task and predictions should stay constant. The judge's score can change.

## 30. What breaks if deduplication hashes only demos?

Two programs with identical demos and different test predictions collapse. Hash all intermediate values the solver actually receives.

## 31. What is the benefit of immutable grid tuples?

They provide value equality and safe hashing. Reused mutable arrays would make equivalence and cached results unreliable.

## 32. Which budget is most reproducible?

Deterministic candidate counts. Treat the wall-clock ceiling as protection and report whether it truncated search.

## 33. How do you isolate the ranking formula?

Compare DSL with compression. Keep IDs, seeds, grammar, depth, beam and candidate cap constant. Compare paired solved IDs and time.

## 34. How could you estimate uncertainty?

Bootstrap the same task IDs jointly for each competing solver and compute the paired difference. Report the sampling design and small-set limitations.

## 35. What does a zero official SDK scorecard mean here?

The two tested games completed no levels under the configured budget. It is a result for that smoke subset under its offline scorecard.

## 36. How do you restrict a provider to game actions?

Supply only frame, level and allowed actions. Parse the reply through Action and reject it when the parsed candidate is outside the available set.

## 37. Why can planning fail despite a large graph?

Modal transitions can hide stochastic outcomes, key aliasing or an incorrect observation model. Discovery paths may end in irrelevant states.

## 38. How do you improve click proposals?

Use candidates across object scales and persist spatial coverage. Check whether changed coverage helps on validation episodes with similar action budgets.

## 39. What happens when frame dimensions change?

difference reports shape_changed and omits pixel counts and motion. Misaligned coordinates would create fictional tracklets.

## 40. When would you train the ranker?

After defining development-only candidate labels, independent validation by task ID, a CPU or GPU budget and a frozen symbolic control.

## 41. What is atomic about the artifact registry?

Each JSON file is replaced atomically and the run marker is last. Concurrent forced rewrites of the same identity can still briefly mix sibling artifacts.

## 42. Which evidence belongs in a current results table?

Versioned local runs with explicit denominators and settings. Historical recollections belong in provenance.

## 43. How do you add a primitive safely?

Define finite domains, validate grid effects and test boundaries. Make candidate generation opt into the op and measure branch impact on validation.

## 44. Why store game versions as well as seeds?

Version changes can change dynamics even at the same seed. Both identify the conditions needed for a repeatable run.

## 45. How do you make benchmarks comparable?

Compare on identical cases with identical policies for budgets and aggregate definitions. Keep static task exact match, interactive completion and RHAE distinct.

