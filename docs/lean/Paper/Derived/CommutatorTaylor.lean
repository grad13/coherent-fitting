module

public import Paper.Math.DynamicEoS.C11CommutatorRemainder
import Mathlib.Tactic

/-!
# Paper.Derived.CommutatorTaylor — Layer-2 Commutator Taylor Remainder & Dichotomy Holonomy Pinch

Derives the second-order `C^{2,1}` SGD commutator Taylor remainder and the additive-remainder
dichotomy holonomy pinch theorem, eliminating the multiplicative `hsubEoS_taylor` assumption
(and its `a_j = 1/k` degeneracy) from `Paper/Assumptions/A1/`:
- `directional_step_taylor_remainder_on_segment`: integration-free Hilbert `C^{1,1}` directional
  remainder on a single line segment `[v, v - d]`.
- `sgdComm_taylor_remainder_bound`: local ball-restricted `O(L_H η^3 G^2)` remainder bound for
  the two-step finite SGD commutator `[T₁, T₂](v) - η^2 (H₂ v (g₁ v) - H₁ v (g₂ v))`.
- `sgdComm_orthComplProj_taylor_remainder_bound`: orthogonal-complement projection corollary.
- `derived_subspace_tube_holonomy_pinch`: additive-remainder dichotomy pinch yielding both cubic
  `O(η^{-4/3})` and near-floor linear `O(η^{-4})` bounds globally, including at `a_j = 1/k`.
- `derived_noncircular_subEoS_compression`: non-circular Sub-EoS tension compression corollary
  with `C_max = (2 * η * L_seg * D_max)^2`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open Paper.Ch1 (IsCCAlloc cancellationTension)
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Local Segment `C^{1,1}` Directional Remainder & 2-Step SGD Commutator Bound -/

/-- **Local Segment `C^{1,1}` Directional Step Remainder (`directional_step_taylor_remainder_on_segment`)**:
If `g : E → E` has Fréchet derivative `H` along the segment `[v, v - d]` and
`‖H (v - s • d) - H v‖ ≤ L_H * ‖(v - s • d) - v‖` for all `s ∈ [0, 1]`, then
`‖g (v - d) - (g v - H v d)‖ ≤ (1 / 2) * L_H * ‖d‖ ^ 2`. -/
lemma directional_step_taylor_remainder_on_segment
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g : E → E) (H : E → (E →L[ℝ] E)) (v d : E) {L_H : ℝ}
    (hL_H : 0 ≤ L_H)
    (hg : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasFDerivAt g (H (v - s • d)) (v - s • d))
    (hLip : ∀ s ∈ Set.Icc (0 : ℝ) 1, ‖H (v - s • d) - H v‖ ≤ L_H * ‖(v - s • d) - v‖) :
    ‖g (v - d) - (g v - H v d)‖ ≤ (1 / 2 : ℝ) * L_H * ‖d‖ ^ 2 := by
  let E_err : E := g (v - d) - (g v - H v d)
  change ‖E_err‖ ≤ (1 / 2 : ℝ) * L_H * ‖d‖ ^ 2
  by_cases hE0 : ‖E_err‖ = 0
  · rw [hE0]; positivity
  · have hE_pos : 0 < ‖E_err‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hE0)
    let u : E := (‖E_err‖⁻¹) • E_err
    have hu_norm : ‖u‖ = 1 := by
      dsimp [u]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hE_pos), inv_mul_cancel₀ hE0]
    have hu_inner : inner ℝ u E_err = ‖E_err‖ := by
      dsimp [u]
      rw [real_inner_smul_left, real_inner_self_eq_norm_sq, sq, ← mul_assoc,
        inv_mul_cancel₀ hE0, one_mul]
    let γ : ℝ → E := fun s => v - s • d
    let ψ : ℝ → E := fun s => g (γ s) - (g v - s • H v d)
    let φ : ℝ → ℝ := fun s => (1 / 2 : ℝ) * s ^ 2 * L_H * ‖d‖ ^ 2 - inner ℝ u (ψ s)
    let φ' : ℝ → ℝ := fun s => s * L_H * ‖d‖ ^ 2 + inner ℝ u ((H (γ s) - H v) d)
    have hφ_deriv : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivAt φ (φ' s) s := by
      intro s hs
      have hγ : HasDerivAt γ (-d) s := by
        dsimp [γ]; simpa using ((hasDerivAt_id s).smul_const d).const_sub v
      have hgγ : HasDerivAt (fun t => g (γ t)) (H (γ s) (-d)) s := (hg s hs).comp_hasDerivAt s hγ
      have hlin : HasDerivAt (fun t : ℝ => g v - t • H v d) (-(H v d)) s := by
        simpa using ((hasDerivAt_id s).smul_const (H v d)).const_sub (g v)
      have hψ : HasDerivAt ψ (-((H (γ s) - H v) d)) s :=
        (hgγ.sub hlin).congr_deriv (by rw [map_neg, sub_apply]; abel)
      have hinn : HasDerivAt (fun t => inner ℝ u (ψ t)) (-inner ℝ u ((H (γ s) - H v) d)) s :=
        (HasDerivAt.inner ℝ (hasDerivAt_const s u) hψ).congr_deriv
          (by rw [inner_zero_left, add_zero, inner_neg_right])
      have hquad : HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * t ^ 2 * L_H * ‖d‖ ^ 2)
          (s * L_H * ‖d‖ ^ 2) s :=
        ((((hasDerivAt_pow 2 s).const_mul ((1 : ℝ) / 2)).mul_const L_H).mul_const (‖d‖ ^ 2)).congr_deriv
          (by ring)
      exact (hquad.sub hinn).congr_deriv (by dsimp [φ']; ring)
    have hφ'_nn : ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ φ' s := by
      intro s hs
      have hdist : ‖γ s - v‖ = s * ‖d‖ := by
        rw [show γ s - v = -(s • d) by dsimp [γ]; abel, norm_neg, norm_smul, Real.norm_eq_abs,
          abs_of_nonneg hs.1]
      have hop : ‖(H (γ s) - H v) d‖ ≤ s * L_H * ‖d‖ ^ 2 := calc
        ‖(H (γ s) - H v) d‖ ≤ ‖H (γ s) - H v‖ * ‖d‖ := ContinuousLinearMap.le_opNorm _ _
        _ ≤ (L_H * ‖γ s - v‖) * ‖d‖ := mul_le_mul_of_nonneg_right (hLip s hs) (norm_nonneg _)
        _ = s * L_H * ‖d‖ ^ 2 := by rw [hdist]; ring
      have hcs : |inner ℝ u ((H (γ s) - H v) d)| ≤ s * L_H * ‖d‖ ^ 2 := by
        calc |inner ℝ u ((H (γ s) - H v) d)| ≤ ‖u‖ * ‖(H (γ s) - H v) d‖ := abs_real_inner_le_norm _ _
          _ = ‖(H (γ s) - H v) d‖ := by rw [hu_norm, one_mul]
          _ ≤ s * L_H * ‖d‖ ^ 2 := hop
      dsimp [φ']; linarith [neg_abs_le (inner ℝ u ((H (γ s) - H v) d))]
    have hdiff_all : DifferentiableOn ℝ φ (Set.Icc (0 : ℝ) 1) :=
      fun s hs => (hφ_deriv s hs).differentiableAt.differentiableWithinAt
    have hmono := monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) 1) hdiff_all.continuousOn
      (hdiff_all.mono interior_subset) (fun s hs => by
        rw [(hφ_deriv s (interior_subset hs)).deriv]; exact hφ'_nn s (interior_subset hs))
    have h01 : φ 0 ≤ φ 1 := hmono (by norm_num) (by norm_num) (by norm_num)
    have hφ0 : φ 0 = 0 := by simp [φ, ψ, γ]
    have hφ1 : φ 1 = (1 / 2 : ℝ) * L_H * ‖d‖ ^ 2 - ‖E_err‖ := by
      dsimp [φ]; rw [show ψ 1 = E_err by simp [ψ, γ, E_err], hu_inner]; ring
    linarith

/-- **Two-Step SGD Commutator Second-Order Taylor Remainder (`sgdComm_taylor_remainder_bound`)**:
On the closed ball `B(v, η * G)` around `v`, if `g₁, g₂ : E → E` have Fréchet derivatives
`H₁, H₂ : E → (E →L[ℝ] E)` with `‖H_i w - H_i v‖ ≤ L_H * ‖w - v‖` and `‖g_i v‖ ≤ G`, then:
`‖sgdComm g₁ g₂ η v - (η ^ 2) • (H₂ v (g₁ v) - H₁ v (g₂ v))‖ ≤ L_H * η ^ 3 * G ^ 2`. -/
theorem sgdComm_taylor_remainder_bound
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g₁ g₂ : E → E) (H₁ H₂ : E → (E →L[ℝ] E)) (v : E)
    {η L_H G : ℝ} (hη : 0 ≤ η) (hL_H : 0 ≤ L_H)
    (hg₁_norm : ‖g₁ v‖ ≤ G) (hg₂_norm : ‖g₂ v‖ ≤ G)
    (hg₁ : ∀ w : E, ‖w - v‖ ≤ η * G → HasFDerivAt g₁ (H₁ w) w)
    (hg₂ : ∀ w : E, ‖w - v‖ ≤ η * G → HasFDerivAt g₂ (H₂ w) w)
    (hLip₁ : ∀ w : E, ‖w - v‖ ≤ η * G → ‖H₁ w - H₁ v‖ ≤ L_H * ‖w - v‖)
    (hLip₂ : ∀ w : E, ‖w - v‖ ≤ η * G → ‖H₂ w - H₂ v‖ ≤ L_H * ‖w - v‖) :
    ‖sgdComm g₁ g₂ η v - (η ^ 2) • (H₂ v (g₁ v) - H₁ v (g₂ v))‖ ≤
      L_H * η ^ 3 * G ^ 2 := by
  have hseg : ∀ u : E, ‖u‖ ≤ G → ∀ s ∈ Set.Icc (0 : ℝ) 1, ‖(v - s • (η • u)) - v‖ ≤ η * G := by
    intro u hu s hs
    have hsub : (v - s • (η • u)) - v = -(s • (η • u)) := by abel
    rw [hsub, norm_neg, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg hs.1, abs_of_nonneg hη]
    calc s * (η * ‖u‖) ≤ 1 * (η * G) :=
          mul_le_mul hs.2 (mul_le_mul_of_nonneg_left hu hη)
            (mul_nonneg hη (norm_nonneg _)) zero_le_one
      _ = η * G := one_mul _
  let r₁ : E := g₁ (v - η • g₂ v) - (g₁ v - H₁ v (η • g₂ v))
  let r₂ : E := g₂ (v - η • g₁ v) - (g₂ v - H₂ v (η • g₁ v))
  have hr₁ : ‖r₁‖ ≤ (1 / 2 : ℝ) * L_H * ‖η • g₂ v‖ ^ 2 :=
    directional_step_taylor_remainder_on_segment g₁ H₁ v (η • g₂ v) hL_H
      (fun s hs => hg₁ _ (hseg _ hg₂_norm s hs)) (fun s hs => hLip₁ _ (hseg _ hg₂_norm s hs))
  have hr₂ : ‖r₂‖ ≤ (1 / 2 : ℝ) * L_H * ‖η • g₁ v‖ ^ 2 :=
    directional_step_taylor_remainder_on_segment g₂ H₂ v (η • g₁ v) hL_H
      (fun s hs => hg₂ _ (hseg _ hg₁_norm s hs)) (fun s hs => hLip₂ _ (hseg _ hg₁_norm s hs))
  have hR_eq :
      sgdComm g₁ g₂ η v - (η ^ 2) • (H₂ v (g₁ v) - H₁ v (g₂ v)) = η • r₁ - η • r₂ := by
    simp only [r₁, r₂, Paper.Math.DynamicEoS.sgdComm_eq_eta_sub_diff, map_smul, sq, mul_smul,
      smul_sub]
    abel
  rw [hR_eq]
  have htri := norm_sub_le (η • r₁) (η • r₂)
  rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη] at htri
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη, mul_pow] at hr₁ hr₂
  have h1 : ‖r₁‖ ≤ (1 / 2 : ℝ) * L_H * η ^ 2 * G ^ 2 := by
    have hm := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hg₂_norm 2) (sq_nonneg η))
      (show 0 ≤ (1 / 2 : ℝ) * L_H by positivity)
    linarith
  have h2 : ‖r₂‖ ≤ (1 / 2 : ℝ) * L_H * η ^ 2 * G ^ 2 := by
    have hm := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hg₁_norm 2) (sq_nonneg η))
      (show 0 ≤ (1 / 2 : ℝ) * L_H by positivity)
    linarith
  have hm₁ := mul_le_mul_of_nonneg_left h1 hη
  have hm₂ := mul_le_mul_of_nonneg_left h2 hη
  have hsum_eq :
      η * ((1 / 2 : ℝ) * L_H * η ^ 2 * G ^ 2) + η * ((1 / 2 : ℝ) * L_H * η ^ 2 * G ^ 2) =
        L_H * η ^ 3 * G ^ 2 := by ring
  linarith

/-- Orthogonal-complement projection corollary of `sgdComm_taylor_remainder_bound`. -/
theorem sgdComm_orthComplProj_taylor_remainder_bound
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    (g₁ g₂ : E → E) (H₁ H₂ : E → (E →L[ℝ] E)) (v : E)
    {η L_H G : ℝ} (hη : 0 ≤ η) (hL_H : 0 ≤ L_H)
    (hg₁_norm : ‖g₁ v‖ ≤ G) (hg₂_norm : ‖g₂ v‖ ≤ G)
    (hg₁ : ∀ w : E, ‖w - v‖ ≤ η * G → HasFDerivAt g₁ (H₁ w) w)
    (hg₂ : ∀ w : E, ‖w - v‖ ≤ η * G → HasFDerivAt g₂ (H₂ w) w)
    (hLip₁ : ∀ w : E, ‖w - v‖ ≤ η * G → ‖H₁ w - H₁ v‖ ≤ L_H * ‖w - v‖)
    (hLip₂ : ∀ w : E, ‖w - v‖ ≤ η * G → ‖H₂ w - H₂ v‖ ≤ L_H * ‖w - v‖) :
    ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η v) -
      Paper.Math.DynamicEoS.orthComplProj U_s
        ((η ^ 2) • (H₂ v (g₁ v) - H₁ v (g₂ v)))‖ ≤ L_H * η ^ 3 * G ^ 2 := by
  rw [← (Paper.Math.DynamicEoS.orthComplProj_properties U_s).1]
  exact ((Paper.Math.DynamicEoS.orthComplProj_properties U_s).2.2 _).trans
    (sgdComm_taylor_remainder_bound g₁ g₂ H₁ H₂ v hη hL_H hg₁_norm hg₂_norm hg₁ hg₂ hLip₁ hLip₂)

/-! ## Section 2: Additive-Remainder Dichotomy Holonomy Pinch -/

private lemma l2_norm_sub_le {F : Type*} [NormedAddCommGroup F] {k : ℕ}
    (x y : Fin k → F) :
    Real.sqrt (∑ j : Fin k, ‖x j - y j‖ ^ 2) ≤
      Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2) + Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2) := by
  set A : ℝ := Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2)
  set B : ℝ := Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2)
  have hA_nn : 0 ≤ A := Real.sqrt_nonneg _
  have hB_nn : 0 ≤ B := Real.sqrt_nonneg _
  have hpt : ∀ j : Fin k, ‖x j - y j‖ ^ 2 ≤ ‖x j‖ ^ 2 + 2 * (‖x j‖ * ‖y j‖) + ‖y j‖ ^ 2 := fun j => by
    have hpow := pow_le_pow_left₀ (norm_nonneg _) (norm_sub_le (x j) (y j)) 2
    linarith [show (‖x j‖ + ‖y j‖) ^ 2 = ‖x j‖ ^ 2 + 2 * (‖x j‖ * ‖y j‖) + ‖y j‖ ^ 2 by ring]
  have hcs_sq : (∑ j : Fin k, ‖x j‖ * ‖y j‖) ^ 2 ≤ A ^ 2 * B ^ 2 := by
    dsimp [A, B]
    rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _),
      Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => ‖x j‖) (fun j => ‖y j‖)
  have hcs : ∑ j : Fin k, ‖x j‖ * ‖y j‖ ≤ A * B := by
    have h1 := Real.sqrt_le_sqrt hcs_sq
    rw [Real.sqrt_sq (Finset.sum_nonneg fun _ _ => mul_nonneg (norm_nonneg _) (norm_nonneg _)),
      ← mul_pow, Real.sqrt_sq (mul_nonneg hA_nn hB_nn)] at h1
    exact h1
  have hsum_ub : ∑ j : Fin k, ‖x j - y j‖ ^ 2 ≤ (A + B) ^ 2 := by
    have hs := Finset.sum_le_sum fun (j : Fin k) (_ : j ∈ Finset.univ) => hpt j
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum] at hs
    have hAsq : ∑ j : Fin k, ‖x j‖ ^ 2 = A ^ 2 :=
      (Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)).symm
    have hBsq : ∑ j : Fin k, ‖y j‖ ^ 2 = B ^ 2 :=
      (Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)).symm
    nlinarith
  exact (Real.sqrt_le_sqrt hsum_ub).trans_eq (Real.sqrt_sq (add_nonneg hA_nn hB_nn))

/-- **Additive-Remainder Dichotomy Holonomy Pinch (`derived_subspace_tube_holonomy_pinch`)**:
Given an additive `L²` Taylor + tube remainder bound
`√(∑ j, ‖comm_perp j - (η^2 * τ_k(a) * (a j - 1/k)) • u_hol‖^2) ≤ η^2 * R_taylor`
and commutator energy ceiling `∑ j, ‖comm_perp j‖^2 ≤ C_max`, proves via the Case 1 / Case 2
dichotomy that BOTH cubic and near-floor linear pinches hold globally — **including at
`a_j = 1/k` (`τ_k(a) = 1/k`)** with no multiplicative `√(τ_k(a) - 1/k)` degeneracy:
1. `0 ≤ τ_k(a) - 1/k`;
2. `(τ_k(a) - 1/k)^3 ≤ max ((2 * k * R_taylor / √E₀)^6) (4 * C_max / (η^4 * E₀))`;
3. `τ_k(a) - 1/k ≤ max ((2 * k * R_taylor / √E₀)^2) ((4 * C_max / (η^4 * E₀))^(1/3))`;
4. `τ_k(a) - 1/k ≤ max ((2 * k * R_taylor / √E₀)^2) (4 * k^2 * C_max / (η^4 * E₀))`. -/
theorem derived_subspace_tube_holonomy_pinch
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    {k : ℕ} (hk : 2 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    {η E₀ R_taylor C_max : ℝ}
    (hη : 0 < η) (hE₀ : 0 < E₀) (_hR_nn : 0 ≤ R_taylor) (hC_nn : 0 ≤ C_max)
    (u_hol : F) (hu_hol : ‖u_hol‖ = Real.sqrt E₀)
    (comm_perp : Fin k → F)
    (hcomm_ub : ∑ j : Fin k, ‖comm_perp j‖ ^ 2 ≤ C_max)
    (htaylor :
      Real.sqrt (∑ j : Fin k,
          ‖comm_perp j -
            (η ^ 2 * cancellationTension a * (a j - 1 / (k : ℝ))) • u_hol‖ ^ 2) ≤
        η ^ 2 * R_taylor) :
    0 ≤ cancellationTension a - 1 / (k : ℝ) ∧
    (cancellationTension a - 1 / (k : ℝ)) ^ 3 ≤
      max ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 6) (4 * C_max / (η ^ 4 * E₀)) ∧
    cancellationTension a - 1 / (k : ℝ) ≤
      max ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 2)
        ((4 * C_max / (η ^ 4 * E₀)) ^ ((1 : ℝ) / 3)) ∧
    cancellationTension a - 1 / (k : ℝ) ≤
      max ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 2)
        (4 * (k : ℝ) ^ 2 * C_max / (η ^ 4 * E₀)) := by
  have hk1 : 1 ≤ k := by omega
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hcc := Paper.Math.DynamicEoS.ccAlloc_normal_tension_inequalities hk1 ha
  set τ : ℝ := cancellationTension a
  set Δ : ℝ := τ - 1 / (k : ℝ)
  set Δ_tay : ℝ := (2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 2
  have hΔ_nn : 0 ≤ Δ := hcc.2.1
  have hτ_ge : 1 / (k : ℝ) ≤ τ := hcc.2.2.1
  have hτ_nn : 0 ≤ τ := le_trans (by positivity) hτ_ge
  have hsqrtE_pos : 0 < Real.sqrt E₀ := Real.sqrt_pos.mpr hE₀
  have hden_pos : 0 < η ^ 4 * E₀ := mul_pos (pow_pos hη 4) hE₀
  by_cases hcase : τ * Real.sqrt Δ * Real.sqrt E₀ ≤ 2 * R_taylor
  · -- Case 1: tension is already within the Taylor-remainder floor Δ_tay
    have hlb : (1 / (k : ℝ)) * Real.sqrt Δ * Real.sqrt E₀ ≤ 2 * R_taylor := by
      have hm := mul_le_mul_of_nonneg_right hτ_ge (mul_nonneg (Real.sqrt_nonneg Δ) hsqrtE_pos.le)
      rw [← mul_assoc, ← mul_assoc] at hm
      linarith
    have hmul_k : Real.sqrt Δ * Real.sqrt E₀ ≤ 2 * (k : ℝ) * R_taylor := by
      have hm := mul_le_mul_of_nonneg_left hlb hk_pos.le
      have hlhs : (k : ℝ) * ((1 / (k : ℝ)) * Real.sqrt Δ * Real.sqrt E₀) =
          Real.sqrt Δ * Real.sqrt E₀ := by field_simp [hk_pos.ne']
      have hrhs : (k : ℝ) * (2 * R_taylor) = 2 * (k : ℝ) * R_taylor := by ring
      rwa [hlhs, hrhs] at hm
    have hsqrtΔ_le : Real.sqrt Δ ≤ 2 * (k : ℝ) * R_taylor / Real.sqrt E₀ :=
      (le_div_iff₀ hsqrtE_pos).mpr hmul_k
    have hΔ_le : Δ ≤ Δ_tay := by
      have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg Δ) hsqrtΔ_le 2
      rwa [Real.sq_sqrt hΔ_nn] at hsq
    have hΔ_cub : Δ ^ 3 ≤ (2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 6 := by
      have h3 := pow_le_pow_left₀ hΔ_nn hΔ_le 3
      have hrhs : Δ_tay ^ 3 = (2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 6 := by
        dsimp [Δ_tay]; ring
      rwa [hrhs] at h3
    exact ⟨hΔ_nn, hΔ_cub.trans (le_max_left _ _), hΔ_le.trans (le_max_left _ _),
      hΔ_le.trans (le_max_left _ _)⟩
  · -- Case 2: leading holonomy term dominates 2 * R_taylor; apply L² reverse triangle inequality
    have hlt : 2 * R_taylor < τ * Real.sqrt Δ * Real.sqrt E₀ := lt_of_not_ge hcase
    have hR_half :
        η ^ 2 * R_taylor ≤ (1 / 2 : ℝ) * (η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀) := by
      have hhalf : R_taylor ≤ (1 / 2 : ℝ) * (τ * Real.sqrt Δ * Real.sqrt E₀) := by linarith
      have hm := mul_le_mul_of_nonneg_left hhalf (sq_nonneg η)
      have hrhs : η ^ 2 * ((1 / 2 : ℝ) * (τ * Real.sqrt Δ * Real.sqrt E₀)) =
          (1 / 2 : ℝ) * (η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀) := by ring
      linarith
    let v_gn : Fin k → F := fun j => (η ^ 2 * τ * (a j - 1 / (k : ℝ))) • u_hol
    let err : Fin k → F := fun j => comm_perp j - v_gn j
    have hv_gn_sq : ∑ j : Fin k, ‖v_gn j‖ ^ 2 = η ^ 4 * τ ^ 2 * Δ * E₀ := by
      have hpt : ∀ j : Fin k, ‖v_gn j‖ ^ 2 = (η ^ 4 * τ ^ 2 * E₀) * (a j - 1 / (k : ℝ)) ^ 2 :=
        fun j => by
          dsimp [v_gn]; rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, hu_hol, Real.sq_sqrt hE₀.le]
          ring
      simp_rw [hpt, ← Finset.mul_sum, hcc.1]; ring
    have hv_gn_sqrt :
        Real.sqrt (∑ j : Fin k, ‖v_gn j‖ ^ 2) = η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀ := by
      rw [hv_gn_sq]
      have hsq_eq : (η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀) ^ 2 = η ^ 4 * τ ^ 2 * Δ * E₀ := by
        calc (η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀) ^ 2
            = η ^ 4 * τ ^ 2 * (Real.sqrt Δ) ^ 2 * (Real.sqrt E₀) ^ 2 := by ring
          _ = η ^ 4 * τ ^ 2 * Δ * E₀ := by rw [Real.sq_sqrt hΔ_nn, Real.sq_sqrt hE₀.le]
      rw [← hsq_eq, Real.sqrt_sq (by positivity)]
    have hl2 : Real.sqrt (∑ j : Fin k, ‖v_gn j‖ ^ 2) ≤
        Real.sqrt (∑ j : Fin k, ‖comm_perp j‖ ^ 2) + Real.sqrt (∑ j : Fin k, ‖err j‖ ^ 2) := by
      have hv_eq : ∀ j : Fin k, v_gn j = comm_perp j - err j := fun j => by dsimp [err]; abel
      simp_rw [hv_eq]; exact l2_norm_sub_le comm_perp err
    have herr_ub : Real.sqrt (∑ j : Fin k, ‖err j‖ ^ 2) ≤ η ^ 2 * R_taylor := htaylor
    have hcomm_half_lb :
        (1 / 2 : ℝ) * (η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀) ≤
          Real.sqrt (∑ j : Fin k, ‖comm_perp j‖ ^ 2) := by
      linarith [hl2, hv_gn_sqrt, herr_ub, hR_half]
    have hhol_lb : (1 / 4 : ℝ) * η ^ 4 * τ ^ 2 * Δ * E₀ ≤ ∑ j : Fin k, ‖comm_perp j‖ ^ 2 := by
      have hpow := pow_le_pow_left₀ (by positivity) hcomm_half_lb 2
      rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hpow
      have hlhs : ((1 / 2 : ℝ) * (η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀)) ^ 2 =
          (1 / 4 : ℝ) * η ^ 4 * τ ^ 2 * Δ * E₀ := by
        calc ((1 / 2 : ℝ) * (η ^ 2 * τ * Real.sqrt Δ * Real.sqrt E₀)) ^ 2
            = (1 / 4 : ℝ) * η ^ 4 * τ ^ 2 * (Real.sqrt Δ) ^ 2 * (Real.sqrt E₀) ^ 2 := by ring
          _ = (1 / 4 : ℝ) * η ^ 4 * τ ^ 2 * Δ * E₀ := by
              rw [Real.sq_sqrt hΔ_nn, Real.sq_sqrt hE₀.le]
      rwa [hlhs] at hpow
    have hmixed : τ ^ 2 * Δ ≤ 4 * C_max / (η ^ 4 * E₀) := by
      rw [le_div_iff₀ hden_pos]
      have hchain := hhol_lb.trans hcomm_ub
      linarith [show τ ^ 2 * Δ * (η ^ 4 * E₀) = 4 * ((1 / 4 : ℝ) * η ^ 4 * τ ^ 2 * Δ * E₀) by ring]
    have hcub : Δ ^ 3 ≤ 4 * C_max / (η ^ 4 * E₀) := hcc.2.2.2.1.trans hmixed
    have hrpow : Δ ≤ (4 * C_max / (η ^ 4 * E₀)) ^ ((1 : ℝ) / 3) :=
      Paper.Math.DynamicEoS.le_rpow_one_third_of_cube_le
        (div_nonneg (by positivity) hden_pos.le) hΔ_nn hcub
    have hlin : Δ ≤ 4 * (k : ℝ) ^ 2 * C_max / (η ^ 4 * E₀) := by
      have hm := mul_le_mul_of_nonneg_left (hcc.2.2.2.2.trans hmixed) (sq_nonneg (k : ℝ))
      rw [show (k : ℝ) ^ 2 * ((1 / (k : ℝ) ^ 2) * Δ) = Δ by field_simp [hk_pos.ne'],
        show (k : ℝ) ^ 2 * (4 * C_max / (η ^ 4 * E₀)) =
          4 * (k : ℝ) ^ 2 * C_max / (η ^ 4 * E₀) by ring] at hm
      exact hm
    exact ⟨hΔ_nn, hcub.trans (le_max_right _ _), hrpow.trans (le_max_right _ _),
      hlin.trans (le_max_right _ _)⟩

/-! ## Section 3: Non-Circular Sub-EoS Tension Compression Corollary -/

/-- **Non-Circular Sub-EoS Tension Compression (`derived_noncircular_subEoS_compression`)**:
Instantiates `derived_subspace_tube_holonomy_pinch` with the non-circular time-`t` commutator
energy ceiling `C_max = (2 * η * L_seg * D_max) ^ 2` derived solely from time-`t` step
displacement `η * ‖g_i θ‖ ≤ D_max` and segment Lipschitz constant `L_seg` (zero `t + 1` or
`t + 2` tube premise):
1. `‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ (2 * η * L_seg * D_max) ^ 2`;
2. Cubic power pinch:
   `(τ_k(a) - 1/k)^3 ≤ max ((2 * k * R_taylor / √E₀)^6) (16 * L_seg^2 * D_max^2 / (η^2 * E₀))`;
3. Cubic root pinch:
   `τ_k(a) - 1/k ≤ max ((2 * k * R_taylor / √E₀)^2) ((16 * L_seg^2 * D_max^2 / (η^2 * E₀))^(1/3))`;
4. Near-floor linear pinch:
   `τ_k(a) - 1/k ≤ max ((2 * k * R_taylor / √E₀)^2) (16 * k^2 * L_seg^2 * D_max^2 / (η^2 * E₀))`;
5. Strict compression below zero-padding `τ_k = 1` whenever both branches are `< 1 - 1/k`. -/
theorem derived_noncircular_subEoS_compression
    {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    {k : ℕ} (hk : 2 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (g₁ g₂ : E → E) (θ : E) (u_hol : F) (comm_perp : Fin k → F)
    {η L_seg D_max E₀ R_taylor : ℝ}
    (hη : 0 < η) (hL_seg : 0 ≤ L_seg) (_hD_max : 0 ≤ D_max)
    (hE₀ : 0 < E₀) (hR_nn : 0 ≤ R_taylor)
    (hdisp₁ : η * ‖g₁ θ‖ ≤ D_max) (hdisp₂ : η * ‖g₂ θ‖ ≤ D_max)
    (hlip₁ : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ L_seg * ‖η • g₂ θ‖)
    (hlip₂ : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ L_seg * ‖η • g₁ θ‖)
    (hu_hol : ‖u_hol‖ = Real.sqrt E₀)
    (hblock_proj :
      ∑ j : Fin k, ‖comm_perp j‖ ^ 2 ≤
        ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2)
    (htaylor :
      Real.sqrt (∑ j : Fin k,
          ‖comm_perp j -
            (η ^ 2 * cancellationTension a * (a j - 1 / (k : ℝ))) • u_hol‖ ^ 2) ≤
        η ^ 2 * R_taylor) :
    ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤
      (2 * η * L_seg * D_max) ^ 2 ∧
    (cancellationTension a - 1 / (k : ℝ)) ^ 3 ≤
      max ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 6)
        (16 * L_seg ^ 2 * D_max ^ 2 / (η ^ 2 * E₀)) ∧
    cancellationTension a - 1 / (k : ℝ) ≤
      max ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 2)
        ((16 * L_seg ^ 2 * D_max ^ 2 / (η ^ 2 * E₀)) ^ ((1 : ℝ) / 3)) ∧
    cancellationTension a - 1 / (k : ℝ) ≤
      max ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 2)
        (16 * (k : ℝ) ^ 2 * L_seg ^ 2 * D_max ^ 2 / (η ^ 2 * E₀)) ∧
    ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 2 < 1 - 1 / (k : ℝ) →
      16 * (k : ℝ) ^ 2 * L_seg ^ 2 * D_max ^ 2 < (1 - 1 / (k : ℝ)) * (η ^ 2 * E₀) →
      1 / (k : ℝ) ≤ cancellationTension a ∧ cancellationTension a < 1) := by
  have hcomm_full : ‖sgdComm g₁ g₂ η θ‖ ≤ 2 * η * L_seg * D_max := by
    rw [Paper.Math.DynamicEoS.sgdComm_eq_eta_sub_diff]
    have htri := norm_sub_le (η • (g₁ (θ - η • g₂ θ) - g₁ θ))
      (η • (g₂ (θ - η • g₁ θ) - g₂ θ))
    rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos hη] at htri
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη] at hlip₁ hlip₂
    have h1 : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ L_seg * D_max :=
      hlip₁.trans (mul_le_mul_of_nonneg_left hdisp₂ hL_seg)
    have h2 : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ L_seg * D_max :=
      hlip₂.trans (mul_le_mul_of_nonneg_left hdisp₁ hL_seg)
    have hm1 := mul_le_mul_of_nonneg_left h1 hη.le
    have hm2 := mul_le_mul_of_nonneg_left h2 hη.le
    linarith [show η * (L_seg * D_max) + η * (L_seg * D_max) = 2 * η * L_seg * D_max by ring]
  have hcomm_perp_ub :
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤
        (2 * η * L_seg * D_max) ^ 2 := by
    have hle :=
      ((Paper.Math.DynamicEoS.orthComplProj_properties U_s).2.2 (sgdComm g₁ g₂ η θ)).trans
        hcomm_full
    exact pow_le_pow_left₀ (norm_nonneg _) hle 2
  have hpinch := derived_subspace_tube_holonomy_pinch hk ha hη hE₀ hR_nn
    (sq_nonneg (2 * η * L_seg * D_max)) u_hol hu_hol comm_perp
    (hblock_proj.trans hcomm_perp_ub) htaylor
  have hsimp₁ :
      4 * (2 * η * L_seg * D_max) ^ 2 / (η ^ 4 * E₀) =
        16 * L_seg ^ 2 * D_max ^ 2 / (η ^ 2 * E₀) := by
    field_simp [hη.ne', hE₀.ne']
    ring
  have hsimp₂ :
      4 * (k : ℝ) ^ 2 * (2 * η * L_seg * D_max) ^ 2 / (η ^ 4 * E₀) =
        16 * (k : ℝ) ^ 2 * L_seg ^ 2 * D_max ^ 2 / (η ^ 2 * E₀) := by
    field_simp [hη.ne', hE₀.ne']
    ring
  rcases hpinch with ⟨hΔ_nn, hcub, hrpow, hlin⟩
  rw [hsimp₁] at hcub hrpow
  rw [hsimp₂] at hlin
  refine ⟨hcomm_perp_ub, hcub, hrpow, hlin, ?_⟩
  intro htay_lt hseg_lt
  have hden2_pos : 0 < η ^ 2 * E₀ := mul_pos (pow_pos hη 2) hE₀
  have hseg_div : 16 * (k : ℝ) ^ 2 * L_seg ^ 2 * D_max ^ 2 / (η ^ 2 * E₀) < 1 - 1 / (k : ℝ) :=
    (div_lt_iff₀ hden2_pos).mpr hseg_lt
  have hmax_lt :
      max ((2 * (k : ℝ) * R_taylor / Real.sqrt E₀) ^ 2)
        (16 * (k : ℝ) ^ 2 * L_seg ^ 2 * D_max ^ 2 / (η ^ 2 * E₀)) < 1 - 1 / (k : ℝ) :=
    max_lt htay_lt hseg_div
  have hΔ_lt : cancellationTension a - 1 / (k : ℝ) < 1 - 1 / (k : ℝ) :=
    lt_of_le_of_lt hlin hmax_lt
  exact ⟨by linarith, by linarith⟩

end
end
end Paper.CoherentFitting
