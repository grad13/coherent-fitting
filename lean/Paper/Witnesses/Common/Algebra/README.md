# `Paper/Witnesses/Common/Algebra/`

Shared Azuma/horizon step bounds, prototype-cluster pool reductions, Euclidean norms, `Real.exp`/logistic, and `Real.tanh` bounds (zero witness-specific code).

| File | Lines | Responsibility |
|---|---|---|
| [`AzumaHorizonBounds.lean`](AzumaHorizonBounds.lean) | 248 | Shared `A4` Azuma–Hoeffding tail bounds (`δ_corridor`, `δ_ret`, `δ_noisy`) and `canonicalStageStepCount` / `canonicalCumSteps` horizon upper bounds |
| [`ClusterPoolSums.lean`](ClusterPoolSums.lean) | 263 | Prototype-cluster sum reductions (`Fin n` → `Fin m`), complete-graph Poincaré spectral gap (`lam_in = n²`), `finitePoolBatchProb` helpers, and §4 `NonDegenerateWitnessGate` |
| [`EuclideanNorms.lean`](EuclideanNorms.lean) | 254 | Shared Euclidean norm, coordinate-projection, `k_copy = 2` commutator/Taylor, exponential linear error, and `K = 1` joint-success probability helpers |
| [`LogisticExpBounds.lean`](LogisticExpBounds.lean) | 220 | Shared Logistic & `Real.exp` Bounds |
| [`TanhBounds.lean`](TanhBounds.lean) | 247 | Shared `Real.tanh` Analytic Bounds |
