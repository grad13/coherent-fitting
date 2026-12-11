# `Paper/Witnesses/Common/` — Layer 0: Shared Witness Toolkit

Reusable generic algebra, 2-layer MLP backprop/subspace/witness-builder, smoothness, and holonomy lemmas shared across all constructive witnesses (`14` single-responsibility `.lean` files across `4` subdirectories, **0** witness-specific definitions, **0** imports of any witness).

| Sub-Directory | Files | Responsibility |
|---|---|---|
| [`Algebra/`](Algebra/README.md) | `AzumaHorizonBounds.lean`, `ClusterPoolSums.lean`, `EuclideanNorms.lean`, `LogisticExpBounds.lean`, `TanhBounds.lean` | Azuma/horizon bounds, cluster-pool reductions, Euclidean norms, `Real.exp`/logistic bounds, and `Real.tanh` calculus |
| [`TwoLayer/`](TwoLayer/README.md) | `BackpropIdentities.lean`, `CompleteGraphPoincare.lean`, `LinearConeDrift.lean`, `SwapSubspaceGeometry.lean`, `WitnessAssumptionBuilders.lean` | 2-layer forward/backprop identities, swap-symmetry subspaces, linear box-cone drift, complete-graph Poincaré, and macro `A1`–`A3` builders |
| [`Smoothness/`](Smoothness/README.md) | `LogitDerivatives.lean`, `TransverseBounds.lean` | 2-layer logit `HasFDerivAt` and transverse/noisy-step bounds |
| [`Holonomy/`](Holonomy/README.md) | `CommutatorDecomposition.lean`, `CopyAllocationError.lean` | `sgdComm` gradient-difference identities and `k = 2` allocation error |
