# `Paper/Math/Poincare/` — Chapter 4 Graph Dirichlet & Continuum Box Poincaré Theory

Formalizes the finite-pool reversible graph Dirichlet Poincaré–Cross-Hessian inequality
(`GraphDirichletPoincare.lean` in `Ch5` core) plus **4 standalone** modules on Witten Laplacians,
positive-definite Kronecker splitting, continuum box Neumann IBP, and 1D ReLU kink obstructions.

## Files (5 — 1 `Ch5` core, 4 standalone)

| File | Status | Key Declarations & Role |
|---|---|---|
| `GraphDirichletPoincare.lean` | `Ch5` core | `graphLaplacian`, `reversibleLaplacianLin`, `weightedVecDirichlet`, `theorem_4_1_poincare_cross_hessian`, `theorem_4_1_laplacian_poincare_vector` |
| `WittenAndKron.lean` | Standalone | `wittenLaplacian1D`, `wittenLaplacian1D_neumann_integral_ibp`, `crossHessianToMatrix` |
| `PositiveDefiniteKron.lean` | Standalone | `posDef_isUnit_and_mul_inv`, `theorem_4_2_posDef_stochastic_double_suppression` |
| `BoxPoincareCore.lean` | Standalone | `boxSet`, `boxMeasure`, `wittenLaplacian_box_neumann_ibp`, `ContinuumBoxMeanZeroSpectralGap` |
| `ContinuumBoxPoincare.lean` | Standalone | `theorem_4_1_continuum_box_poincare_no_boundary_bc`, `relu_kink_breaks_naive_interior_poincare_1d` |
