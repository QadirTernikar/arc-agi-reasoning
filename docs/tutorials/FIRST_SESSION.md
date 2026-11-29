# First session

1. Open [grid fundamentals](../../notebooks/01_grid_fundamentals.ipynb) and check that a single visual pattern can be encoded with fewer cells.
2. Open [connected components](../../notebooks/02_object_components.ipynb). Change four-neighbor to eight-neighbor connectivity and explain which grouping changes.
3. In the dashboard's Task explorer, use the synthetic example and expand the search trace. Translate the JSON program into two plain instructions. Check both demonstration pairs manually.
4. Use [the synthesis notebook](../../notebooks/04_program_synthesis.ipynb) to compare beam and enumeration under the same candidate cap. Then invoke the code in [the ranking notebook](../../notebooks/05_compression_ranking.ipynb) to inspect the query regularity prior.
5. In Environment explorer, open a switches replay and move the slider. Compare the predicted state ID, actual state ID and action outcome. Find an exploration step that produced no change.
6. Reproduce a validation run with the exact command in [the reproduction guide](../EXPERIMENT_REPRODUCTION.md). Explain the difference between finding a program consistent with the demos and scoring a task.
7. Open [interview preparation](../INTERVIEW_PREPARATION.md) and answer questions 1, 7, 18, 21 and 24 using the code and measured artifacts.

