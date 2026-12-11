# `Paper/Witnesses/TwoClassReLU/Setting/`

Layer 1 — Pure concrete parameter, 256-sample 3-cluster dataset, initial-weight, and box-cone definitions (**0** `lemma`/`theorem`, zero imports from `Validate/` or `Main.lean`).

| File | Responsibility |
|---|---|
| [`Model.lean`](Model.lean) | `1 → 2 → 2` `.relu` Model Architecture (`witnessModel`) & Cyclic `batchSize = 64`, `η = 1 / 200` Optimizer (`witnessOpt`) |
| [`Dataset.lean`](Dataset.lean) | 3-Cluster 256-Sample Dataset (`witnessProto`, `witnessProtoX = [1/2, 3/4, 1/2]`, `witnessX`, `witnessY`), `witnessSetting`, Clean/Noisy Pools (`witnessCleanPool`, `witnessNoisyPool`) |
| [`InitialWeights.lean`](InitialWeights.lean) | Initial Weights (`witnessSeedEps = 2⁻⁴⁰`, `witnessTheta0`, `witnessThetaSym`), Swap Subspace (`witnessU0`), Forward Observables & 20 Coordinate-Normalized Box-Cone Inequalities (`witnessConeVec`, `witnessConeThresh`, `witnessInBoxCone`) |
