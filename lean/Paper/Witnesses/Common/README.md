# `Paper/Witnesses/Common/` — Shared Witness Gates & Complete-Graph Poincaré Toolkit

Reusable witness non-degeneracy gates, prototype-cluster reductions, and complete-graph
`DataGraphPoincare` builders shared across constructive witnesses.

| File / Sub-Directory | Responsibility |
|---|---|
| `NonDegenerateWitnessGateV2.lean` | `NonDegenerateWitnessGate_v2` quantitative macro non-degeneracy gate |
| [`Algebra/`](Algebra/README.md) | `ClusterPoolSums.lean` — prototype-cluster sum reductions, `completeGraphMatrix`, and exact `lam_in = n²` spectral gap |
| [`TwoLayer/`](TwoLayer/README.md) | `CompleteGraphPoincare.lean` — `CompleteGraphPoincareSpec` and `witness_mkDataGraphPoincare_completeGraph` builder |
