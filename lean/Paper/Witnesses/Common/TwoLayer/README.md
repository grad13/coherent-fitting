# `Paper/Witnesses/Common/TwoLayer/` — Shared `DataGraphPoincare` Witness Builders

- `CompleteGraphPoincare.lean`: `CompleteGraphPoincareSpec` and
  `witness_mkDataGraphPoincare_completeGraph` instantiating `DataGraphPoincare setting arch` on
  `completeGraphMatrix setting.data.n_samples` (`lam_in = n_samples ^ 2`), together with
  `M_frob_sq_sup` upper-bound helpers from gradient norms, pairwise differences, and prototype
  cluster differences.
