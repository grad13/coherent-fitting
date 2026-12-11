# `Paper/Math/Spectral/` — Chapter 2 Standalone Singular-Valley Spectral Theory

Formalizes the generalized Schur complement for singular-valley Gauss–Newton blocks, constructive
Moore–Penrose pseudoinverses, stochastic mini-batch double suppression, and softmax Fisher `Jx` bounds.
(`Ch2_SingularValley.lean` proves `stableRank` confinement via `Math/Ratchet/MasterRatchet.lean`;
the modules here are **standalone chapter-section theorems** imported by `Paper.lean`.)

## Files (3 — all standalone chapter-section modules)

| File | Status | Key Declarations & Role |
|---|---|---|
| `SchurSingularValley.lean` | Standalone | `generalizedSchurComplement`, `theorem_2_1_generalized_schur_complement_singular_valley`, `theorem_2_2_poincare_cross_hessian_double_suppression` |
| `SpectralMoorePenroseCore.lean` | Standalone | `symmMoorePenrose`, `theorem_2_1_generalized_schur_complement_constructed_pinv`, `theorem_2_2_stochastic_minibatch_double_suppression` |
| `SpectralMoorePenrose.lean` | Standalone | `softmaxHessian`, `softmaxHessian_quad_bounds`, `proposition_2_3_softmax_fisher_Jx_bound` |
