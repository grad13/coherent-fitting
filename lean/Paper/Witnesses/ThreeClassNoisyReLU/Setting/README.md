# `Paper/Witnesses/ThreeClassNoisyReLU/Setting/`

Layer 1 — Pure concrete parameter, 256-sample 3-cluster 3-class dataset, initial-weight, and box-cone definitions (**0** `lemma`/`theorem`, zero imports from `Validate/` or `Main.lean`).

| File | Responsibility |
|---|---|
| [`Model.lean`](Model.lean) | `1 → 2 → 3` `.relu` Model Architecture (`witness2Model`) & Cyclic `batchSize = 64`, `η = 1 / 200` Optimizer (`witness2Opt`) |
| [`Dataset.lean`](Dataset.lean) | 3-Cluster 256-Sample 3-Class Dataset (`witness2Proto`, `witness2ProtoX = [1/2, 3/4, 1/2]`, `witness2ProtoY = [0, 0, 2]`, `witness2X`, `witness2Y`), `witness2Setting`, Clean/Noisy Pools (`witness2CleanPool`, `witness2NoisyPool`) |
| [`InitialWeights.lean`](InitialWeights.lean) | Initial Weights (`witness2SeedEps = 2⁻⁴⁵`, `witness2Theta0`, `witness2ThetaSym`), Swap Subspace (`witness2U0`), Forward/Margin/Softmax Observables & 26 Coordinate-Normalized Box-Cone Inequalities (`witness2ConeVec`, `witness2ConeThresh`, `witness2InBoxCone`) |
