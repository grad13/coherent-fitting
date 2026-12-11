# `Paper/Witnesses/TwoStageTanh/Setting/`

Layer 1 — Pure concrete parameter, 1024-sample 4-cluster 3-class dataset, and macro initial-weight definitions (**0** `lemma`/`theorem`, zero imports from `Validate/` or `Main.lean`).

| File | Lines | Responsibility |
|---|---|---|
| [`Model.lean`](Model.lean) | 39 | `2 → 4 → 3` `.tanh` Model Architecture (`tsModel`) & Cyclic `batchSize = 512`, `η = 1 / 200` Optimizer (`tsOpt`) |
| [`Dataset.lean`](Dataset.lean) | 77 | 4-Cluster 1024-Sample 3-Class Dataset (`tsProto`, `tsProtoX`, `tsProtoY`, `tsX`, `tsY`), `tsSetting`, Clean/Noisy Pools (`tsCleanPool`, `tsNoisyPool`, `tsNoisySupport`) |
| [`InitialWeights.lean`](InitialWeights.lean) | 207 | Macro Initial Parameters (`tsSeedEps`, `tsTheta0`), Closed-Form Prototype/Sample Forward Definitions, and 54-Wall Coordinate Box-Cone (`tsBoxBounds`, `tsConeGradCap`, `tsInBoxCone`) |
