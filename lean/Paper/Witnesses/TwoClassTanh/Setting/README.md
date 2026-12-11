# `Paper/Witnesses/TwoClassTanh/Setting/`

Layer 1 — Pure concrete parameter, 256-sample 3-cluster dataset, initial-weight, and 25-wall linear box-cone definitions (**0** `lemma`/`theorem`, zero imports from `Validate/` or `Main.lean`).

| File | Responsibility |
|---|---|
| [`Model.lean`](Model.lean) | `2 → 2 → 2` `.tanh` Model Architecture (`tanhModel`) & Cyclic `batchSize = 64`, `η = 1 / 200` Optimizer (`tanhOpt`) |
| [`Dataset.lean`](Dataset.lean) | 3-Cluster 256-Sample Dataset (`0..127 ↦ ![1, 1/64]`, `128..254 ↦ ![5/4, -1/64]`, `255 ↦ ![1, 1/64], Y = 1`), `tanhSetting`, & `tanhCleanPool` / `tanhNoisyPool` |
| [`InitialWeights.lean`](InitialWeights.lean) | Macro Initial Parameters (`tanhSeedEps = 2⁻⁴⁰`, `tanhTheta0`, `tanhThetaSym`), Swap Subspace (`tanhU0`), Closed-Form Forward Observables, & 25 Normalized Linear Box-Cone Vectors (`tanhInBoxCone`, `G_cone = 1`) |
