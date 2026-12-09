module

public import Paper.Ch2.SchurSingularValley
public import Paper.Ch2.SpectralMoorePenrose

/-!
# Chapter 2 — Cross-Hessian `M`, Edge of Stability, and Subspace Lock-On

Standalone Lean 4 formalisation of the exact Chapter 2 statements:
1. `theorem_2_1_generalized_schur_complement_singular_valley`:
   Generalized Schur complement on singular valleys (`G_θ ⪰ 0` possibly singular,
   Moore–Penrose pseudoinverse `G_θ⁺`): the joint block matrix `[[G_θ, M], [Mᵀ, G_x]]`
   is positive semidefinite iff `ran(M) ⊆ ran(G_θ)` and `G_x - Mᵀ G_θ⁺ M ⪰ 0`;
   conversely, whenever `ran(M) ⊄ ran(G_θ)` (kernel leakage), the joint block matrix
   acquires a strictly negative quadratic form regardless of `G_x`.
2. `theorem_2_2_poincare_cross_hessian_double_suppression`:
   Poincaré–Cross-Hessian inequality `Var_p(g) ≤ λ₁⁻¹ * E_p[‖M‖_F²]` and
   multiplicative double suppression by `(λ₁ * m)⁻¹` in squared norm
   (and `(√λ₁ * √m)⁻¹` in norm) over a mini-batch of size `m`.
3. `proposition_2_3_gauss_newton_upper_bound_and_Jx_growth`:
   Gauss–Newton upper bounds on `σ₁(M_GN)` and `‖M_GN‖_F` for `H_GN = A_θᵀ A_θ`,
   `M_GN = A_θᵀ A_x`, and implied growth of `A_x = H_z^{1/2} J_x` or second-order
   residual `R_θx` when `λ_max(H_GN)` is pinned at the EoS ceiling `2 / η`.
-/
