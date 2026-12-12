# `Paper/Witnesses/Common/TwoLayer/` — Shared `DataGraphPoincare` Witness Builders

- `CompleteGraphPoincare.lean`: `CompleteGraphPoincareSpec` and
  `witness_mkDataGraphPoincare_completeGraph` instantiating `DataGraphPoincare setting arch` on
  `completeGraphMatrix setting.data.n_samples` (`lam_in = n_samples ^ 2`), together with
  `M_frob_sq_sup` upper-bound helpers from gradient norms, pairwise differences, and prototype
  cluster differences.
- `ValleyGraphPoincare.lean`: Label-free input-metric two-scale valley affinity matrix
  `valleyAffinityMatrix`, Poincaré spectral gap `lam_in = ε_br * n_samples ^ 2`
  (`valleyAffinityMatrix_spectral_gap`), `M_frob_sq_sup` norm cap
  (`witness_M_frob_sq_sup_valleyGraph_le_of_norm`), and `ValleyGraphPoincareSpec` /
  `witness_mkDataGraphPoincare_valleyGraph` builder.
