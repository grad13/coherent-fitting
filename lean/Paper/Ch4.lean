module

public import Paper.Ch4.GraphDirichletPoincare
public import Paper.Ch4.WittenAndKron
public import Paper.Ch4.PositiveDefiniteKron
public import Paper.Ch4.ContinuumBoxPoincare

/-!
# Chapter 4 — Data-Space Geometry: Weighted Data Laplacian, Label Bundling, and Kron Reduction

Standalone Lean 4 formalisation of the exact Chapter 4 statements:
1. `normalizedDirichletEnergy_bounds`: `0 ≤ E_hat_U(Y) ≤ 2` for symmetric non-negative `W_U`.
2. `theorem_4_1_poincare_cross_hessian`: Poincaré–Cross-Hessian inequality
   `Var_p(g) ≤ λ₁⁻¹ * E_p[‖M‖_F²]`.
3. `theorem_4_2_kron_pythagorean_and_double_suppression`:
   (a) Exact Schur-complement / Kron reduction (`L_eff = L_ΓΓ - L_ΓI L_II⁻¹ L_IΓ`) and
       harmonic-lift (`f_I* = -L_II⁻¹ L_IΓ f_Γ`) Dirichlet-energy Pythagorean split:
       `E_{L_fine}(f_Γ, f_I* + δf_I) = E_{L_eff}(f_Γ) + E_{L_II}(δf_I)`.
   (b) Orthogonal coarse-vs.-fine gradient decomposition (`g = g_coarse + g_fine`,
       `⟨g_coarse, g_fine⟩ = 0`) and double suppression by `(λ_in * m_k)⁻¹`
       (and `λ_in^{-1/2} m_k^{-1/2}` in norm).
-/
