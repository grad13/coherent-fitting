# `Paper/Witnesses/Common/TwoLayer/`

Shared 2-layer MLP forward/backprop identities, swap-symmetry subspace geometry, linear box-cone drift, complete-graph Poincaré, and macro witness builders (`A2`, `A1`, `A3`).

| File | Lines | Responsibility |
|---|---|---|
| [`BackpropIdentities.lean`](BackpropIdentities.lean) | 208 | Shared 2-Layer Forward, Backprop & Batch-1 Helpers |
| [`CompleteGraphPoincare.lean`](CompleteGraphPoincare.lean) | 217 | Complete-Graph `DataGraphPoincare` Builder (`CompleteGraphPoincareSpec`, `witness_mkDataGraphPoincare_completeGraph`, and `M_frob_sq_sup` bounds) |
| [`LinearConeDrift.lean`](LinearConeDrift.lean) | 276 | Shared Linear Box-Cone Step & Drift Builder (`linearConeCoord`, `linear_cone_step_diff`, `linear_cone_hcone_step_bd`, `linear_cone_hcone_affine_lb`) |
| [`SwapSubspaceGeometry.lean`](SwapSubspaceGeometry.lean) | 445 | Hidden-Unit Swap Subspace, Projection & `k_copy = 2` Layout |
| [`WitnessAssumptionBuilders.lean`](WitnessAssumptionBuilders.lean) | 224 | Shared Macro Witness Builders (`witness_mkA2_constE0`, `witness_mkA1_of_bounds`, `witness_mkA3_of_bounds`, `witness_mkNonDegenerateGate`) |
