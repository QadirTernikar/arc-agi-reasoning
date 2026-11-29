# Research provenance

| Class | Provenance |
| --- | --- |
| Earlier manuscript and score recollections | [Historical research](HISTORICAL_RESEARCH.md) |
| Lab-authored code | Grid signatures and executor, candidate generation, custom ranking formula, offline scoring boundary, agent policies, toy environments, artifact registry, visualizations and teaching material |
| Established methods independently implemented or invoked | Connected components via SciPy, beam search, breadth-first search, empirical transition counts, epsilon exploration, masked attention via PyTorch |
| ARC-AGI-2 reference and public data | ARC Prize Foundation upstream, Apache-2.0. Local Git checkout is ignored. [Upstream](https://github.com/arcprize/ARC-AGI-2) |
| ARC-AGI-3 SDK | ARC Prize Foundation Toolkit, MIT. Public game content is obtained through the documented SDK and remains subject to its own upstream usage terms. [Toolkit](https://github.com/arcprize/ARC-AGI) |
| Competition scope | The 2026 competition has separate static and interactive tracks. Lab measurements use public resources and local toys. [ARC Prize 2026](https://arcprize.org/competitions/2026) |

The package license covers lab-authored files. Dependencies retain their own licenses. The experiment release retains static predictions and task identifiers while excluding test label grids. Official game files and screenshot-bearing official replay traces stay in ignored local directories.

The ranking is a project-specific heuristic inspired by established description-length ideas. It makes no algorithmic priority claim and does not reproduce CompressARC. The interactive policies combine standard exploration and graph search methods in an independent implementation. [Modeling by shortest data description](https://doi.org/10.1016/0005-1098(78)90005-5)

