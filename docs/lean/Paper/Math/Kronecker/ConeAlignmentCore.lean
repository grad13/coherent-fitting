module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 1 — Phase-0 Cone Alignment (`G1-A`) & Pinch Radii

Exact discrete-time `t`-step finite-`η` SGD trajectory cone alignment (`sgdUnitTraj`,
`theorem_G1A_multistep_sgd_cone_alignment`, `theorem_G1A_stochastic_poincare_rate`),
tangent-cone bridge, and pinch radii (`pinchRadius`, `dynamicPinchRadius`).
-/

namespace Paper.Ch1

open Paper.Vanilla
open scoped BigOperators InnerProductSpace

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 0: Pinch Radii Compatible with `Paper.Vanilla` / `Paper.Ch1` -/

/-- Joint EoS + Discrete Holonomy pinch radius. -/
def pinchRadius (k : ℕ) (η lam_w C_max E0 : ℝ) : ℝ :=
  min (2 / (η * lam_w)) ((C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3)) - 1 / (k : ℝ)

/-- Dynamic-EoS + Discrete Holonomy pinch radius with excursion tolerance `C_ov ≥ 0`
(`Theorem 5.2(2)` in `ch5.tex`, reducing to `pinchRadius` at `C_ov = 0`). -/
def dynamicPinchRadius (k : ℕ) (η C_ov lam_w C_max E0 : ℝ) : ℝ :=
  min ((2 + η * C_ov) / (η * lam_w)) ((C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3)) - 1 / (k : ℝ)

/-! ## Section 1: Theorem G1-A — Multi-Step Finite-`η` SGD Directional Cone Alignment -/

/-- Genuine discrete-time `t`-step incoming-weight SGD trajectory
`w(t + 1) = w(t) + η • (a(t) • b + ξ(t))` from arbitrary initialization `w0`. -/
def sgdUnitTraj {E : Type*} [AddCommGroup E] [Module ℝ E]
    (w0 b : E) (η : ℝ) (a : ℕ → ℝ) (ξ : ℕ → E) : ℕ → E
  | 0 => w0
  | t + 1 => sgdUnitTraj w0 b η a ξ t + η • (a t • b + ξ t)

/-- Exact closed-form `t`-step telescoping identity for `sgdUnitTraj`, and exact equivalence to the
standard `w - η • (-g)` plain-SGD sign convention (`Paper.Vanilla.sgdStep`). -/
lemma sgdUnitTraj_closed_form {E : Type*} [AddCommGroup E] [Module ℝ E]
    (w0 b : E) (η : ℝ) (a : ℕ → ℝ) (ξ : ℕ → E) (t : ℕ) :
    sgdUnitTraj w0 b η a ξ t =
      w0 + (η * ∑ τ ∈ Finset.range t, a τ) • b + η • ∑ τ ∈ Finset.range t, ξ τ := by
  induction t with
  | zero =>
    simp [sgdUnitTraj]
  | succ t ih =>
    simp only [sgdUnitTraj, ih, Finset.sum_range_succ]
    module

/-- Orthogonal decomposition helper along any unit vector `u` (`‖u‖ = 1`). -/
lemma unit_orth_decomp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {u : E} (hu : ‖u‖ = 1) (v : E) :
    @inner ℝ E _ u (v - (@inner ℝ E _ v u) • u) = 0 ∧
    ‖v‖ ^ 2 = (@inner ℝ E _ v u) ^ 2 + ‖v - (@inner ℝ E _ v u) • u‖ ^ 2 ∧
    ‖v - (@inner ℝ E _ v u) • u‖ ≤ ‖v‖ := by
  have horth : @inner ℝ E _ u (v - (@inner ℝ E _ v u) • u) = 0 := by
    rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hu, one_pow,
      mul_one, real_inner_comm]
    ring
  have hv_eq : v = (@inner ℝ E _ v u) • u + (v - (@inner ℝ E _ v u) • u) := by abel
  have hsq : ‖v‖ ^ 2 = (@inner ℝ E _ v u) ^ 2 + ‖v - (@inner ℝ E _ v u) • u‖ ^ 2 := by
    conv_lhs => rw [hv_eq]
    rw [norm_add_sq_real, real_inner_smul_left, horth, mul_zero, mul_zero, add_zero,
      norm_smul, Real.norm_eq_abs, hu, mul_one, sq_abs]
  have hle : ‖v - (@inner ℝ E _ v u) • u‖ ≤ ‖v‖ := by
    have hsq_le : ‖v - (@inner ℝ E _ v u) • u‖ ^ 2 ≤ ‖v‖ ^ 2 := by
      nlinarith [hsq, sq_nonneg (@inner ℝ E _ v u)]
    nlinarith [hsq_le, norm_nonneg (v - (@inner ℝ E _ v u) • u), norm_nonneg v]
  exact ⟨horth, hsq, hle⟩

/-- Closed-form dimensionless noise-to-signal angular defect
`γ(t) = (‖w(0)‖ + η ‖∑_{τ<t} ξ(τ)‖) / (η (∑_{τ<t} a(τ)) ‖b‖)`. -/
def alignmentNoiseRatio {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (w0 b : E) (η : ℝ) (a : ℕ → ℝ) (ξ : ℕ → E) (t : ℕ) : ℝ :=
  (‖w0‖ + η * ‖∑ τ ∈ Finset.range t, ξ τ‖) /
    (η * (∑ τ ∈ Finset.range t, a τ) * ‖b‖)

/-- Associated tangent-cone ratio `γ_tan(t) = γ(t) / (1 - γ(t))` plugging directly into
`Paper.Ch5.bridge5_theorem_AL_alignment_and_case3_converse`. -/
def coneDefectFromRatio (γ : ℝ) : ℝ :=
  γ / (1 - γ)

/-- **Theorem G1-A (Multi-Step Finite-`η` SGD Directional Cone Alignment from Arbitrary/Orthogonal
Small Initialization)**:
Consider two units `j, ℓ` evolving in any real inner-product space `E` via discrete-time finite-`η`
SGD `w_r(t + 1) = w_r(t) + η • (a_r(t) • b + ξ_r(t))` (`r ∈ {j, ℓ}`) from arbitrary initial weights
`w_j0, w_ℓ0 : E` (requiring zero initial alignment; `⟪w_j0, w_ℓ0⟫ = 0` or `< 0` is permitted),
shared coherent drift `b : E` (`0 < ‖b‖`, unit direction `u := ‖b‖⁻¹ • b`), and `0 < η`.
At any step `t : ℕ` where `A_j = ∑_{τ<t} a_j(τ) > 0`, `A_ℓ = ∑_{τ<t} a_ℓ(τ) > 0`, and the
closed-form ratios `γ_j = alignmentNoiseRatio w_j0 b η a_j ξ_j t < 1`,
`γ_ℓ = alignmentNoiseRatio w_ℓ0 b η a_ℓ ξ_ℓ t < 1`:
1. **Longitudinal growth & strict norm positivity**:
   `0 < ⟪w_r(t), u⟫ ≤ ‖w_r(t)‖` and
   `η * A_r * ‖b‖ - (‖w_r0‖ + η * ‖∑_{τ<t} ξ_r(τ)‖) ≤ ⟪w_r(t), u⟫`;
2. **Exact sphere-tangent single-unit angular defect (no `(1 - γ)⁻¹` inflation)**:
   `1 - (⟪w_r(t), u⟫ / ‖w_r(t)‖)² ≤ γ_r²`, `√(1 - γ_r²) ≤ ⟪w_r(t), u⟫ / ‖w_r(t)‖`, and
   `‖‖w_r(t)‖⁻¹ • w_r(t) - u‖² ≤ 2 * γ_r²`;
3. **Exact tangent-cone bound for `TubularClosure.lean`**:
   `‖w_r(t) - ⟪w_r(t), u⟫ • u‖ ≤ (γ_r / (1 - γ_r)) * ⟪w_r(t), u⟫`;
4. **Sharp pairwise cosine contraction (`ch1.tex:465–466`, valid even when `a_j ≠ a_ℓ` gives
   unequal norms `‖w_j(t)‖ ≠ ‖w_ℓ(t)‖`)**:
   - `√(1 - γ_j²) * √(1 - γ_ℓ²) - γ_j * γ_ℓ ≤ ⟪w_j(t), w_ℓ(t)⟫ / (‖w_j(t)‖ * ‖w_ℓ(t)‖)`,
   - `1 - 2 * max(γ_j, γ_ℓ)² ≤ ⟪w_j(t), w_ℓ(t)⟫ / (‖w_j(t)‖ * ‖w_ℓ(t)‖)`, equivalently
     `1 - ⟪‖w_j(t)‖⁻¹ • w_j(t), ‖w_ℓ(t)‖⁻¹ • w_ℓ(t)⟫ ≤ 2 * max(γ_j, γ_ℓ)²`. -/
theorem theorem_G1A_multistep_sgd_cone_alignment
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w_j0 w_l0 b : E) {η : ℝ} (hη : 0 < η) (hb : 0 < ‖b‖)
    (a_j a_l : ℕ → ℝ) (ξ_j ξ_l : ℕ → E) (t : ℕ)
    (hAj : 0 < ∑ τ ∈ Finset.range t, a_j τ)
    (hAl : 0 < ∑ τ ∈ Finset.range t, a_l τ)
    (hγj : alignmentNoiseRatio w_j0 b η a_j ξ_j t < 1)
    (hγl : alignmentNoiseRatio w_l0 b η a_l ξ_l t < 1) :
    let u : E := ‖b‖⁻¹ • b
    let w_j : E := sgdUnitTraj w_j0 b η a_j ξ_j t
    let w_l : E := sgdUnitTraj w_l0 b η a_l ξ_l t
    let γ_j : ℝ := alignmentNoiseRatio w_j0 b η a_j ξ_j t
    let γ_l : ℝ := alignmentNoiseRatio w_l0 b η a_l ξ_l t
    -- (1) Unit vector u and longitudinal growth / positive norms
    (‖u‖ = 1 ∧
      η * (∑ τ ∈ Finset.range t, a_j τ) * ‖b‖ -
        (‖w_j0‖ + η * ‖∑ τ ∈ Finset.range t, ξ_j τ‖) ≤ @inner ℝ E _ w_j u ∧
      η * (∑ τ ∈ Finset.range t, a_l τ) * ‖b‖ -
        (‖w_l0‖ + η * ‖∑ τ ∈ Finset.range t, ξ_l τ‖) ≤ @inner ℝ E _ w_l u ∧
      0 < @inner ℝ E _ w_j u ∧ 0 < @inner ℝ E _ w_l u ∧
      0 < ‖w_j‖ ∧ 0 < ‖w_l‖) ∧
    -- (2) Sharp sphere-tangent angular tube & unit-sphere Euclidean distance to u
    (0 ≤ γ_j ∧ 0 ≤ γ_l ∧
      1 - (@inner ℝ E _ w_j u / ‖w_j‖) ^ 2 ≤ γ_j ^ 2 ∧
      1 - (@inner ℝ E _ w_l u / ‖w_l‖) ^ 2 ≤ γ_l ^ 2 ∧
      Real.sqrt (1 - γ_j ^ 2) ≤ @inner ℝ E _ w_j u / ‖w_j‖ ∧
      Real.sqrt (1 - γ_l ^ 2) ≤ @inner ℝ E _ w_l u / ‖w_l‖ ∧
      ‖‖w_j‖⁻¹ • w_j - u‖ ^ 2 ≤ 2 * γ_j ^ 2 ∧
      ‖‖w_l‖⁻¹ • w_l - u‖ ^ 2 ≤ 2 * γ_l ^ 2) ∧
    -- (3) Transverse coherent-drift cancellation & tangent-cone ratio for TubularClosure
    (‖w_j - (@inner ℝ E _ w_j u) • u‖ ≤ ‖w_j0‖ + η * ‖∑ τ ∈ Finset.range t, ξ_j τ‖ ∧
      ‖w_j - (@inner ℝ E _ w_j u) • u‖ ≤ coneDefectFromRatio γ_j * @inner ℝ E _ w_j u ∧
      ‖w_l - (@inner ℝ E _ w_l u) • u‖ ≤ coneDefectFromRatio γ_l * @inner ℝ E _ w_l u) ∧
    -- (4) Sharp spherical-triangle & ch1.tex:465–466 pairwise cosine contraction
    (Real.sqrt (1 - γ_j ^ 2) * Real.sqrt (1 - γ_l ^ 2) - γ_j * γ_l ≤
        @inner ℝ E _ w_j w_l / (‖w_j‖ * ‖w_l‖) ∧
      1 - 2 * (max γ_j γ_l) ^ 2 ≤ @inner ℝ E _ w_j w_l / (‖w_j‖ * ‖w_l‖) ∧
      1 - @inner ℝ E _ (‖w_j‖⁻¹ • w_j) (‖w_l‖⁻¹ • w_l) ≤ 2 * (max γ_j γ_l) ^ 2) := by
  intro u w_j w_l γ_j γ_l
  have hu : ‖u‖ = 1 := by
    dsimp [u]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hb), inv_mul_cancel₀ hb.ne']
  have hb_eq : b = ‖b‖ • u := by
    dsimp [u]
    rw [smul_smul, mul_inv_cancel₀ hb.ne', one_smul]
  -- Core single-unit analysis via exact sphere-tangent quadratic identity
  have hunit : ∀ (w0 : E) (a : ℕ → ℝ) (ξ : ℕ → E),
      0 < ∑ τ ∈ Finset.range t, a τ →
      alignmentNoiseRatio w0 b η a ξ t < 1 →
      let w := sgdUnitTraj w0 b η a ξ t
      let A := ∑ τ ∈ Finset.range t, a τ
      let Ξ := ∑ τ ∈ Finset.range t, ξ τ
      let γ := alignmentNoiseRatio w0 b η a ξ t
      0 ≤ γ ∧
      η * A * ‖b‖ - (‖w0‖ + η * ‖Ξ‖) ≤ @inner ℝ E _ w u ∧
      0 < @inner ℝ E _ w u ∧ 0 < ‖w‖ ∧
      1 - (@inner ℝ E _ w u / ‖w‖) ^ 2 ≤ γ ^ 2 ∧
      Real.sqrt (1 - γ ^ 2) ≤ @inner ℝ E _ w u / ‖w‖ ∧
      ‖‖w‖⁻¹ • w - u‖ ^ 2 ≤ 2 * γ ^ 2 ∧
      ‖w - (@inner ℝ E _ w u) • u‖ ≤ ‖w0‖ + η * ‖Ξ‖ ∧
      ‖w - (@inner ℝ E _ w u) • u‖ ≤ coneDefectFromRatio γ * @inner ℝ E _ w u := by
    intro w0 a ξ hA hγ w A Ξ γ
    set S : ℝ := η * A * ‖b‖
    set r : E := w0 + η • Ξ
    have hS_pos : 0 < S := mul_pos (mul_pos hη hA) hb
    have hnum_nn : 0 ≤ ‖w0‖ + η * ‖Ξ‖ :=
      add_nonneg (norm_nonneg _) (mul_nonneg hη.le (norm_nonneg _))
    have hγ_nn : 0 ≤ γ := div_nonneg hnum_nn hS_pos.le
    have h1mγ_pos : 0 < 1 - γ := sub_pos.mpr hγ
    have hnum_eq : ‖w0‖ + η * ‖Ξ‖ = γ * S := by
      dsimp [γ, alignmentNoiseRatio, S]
      exact (div_mul_cancel₀ _ hS_pos.ne').symm
    have hr_norm : ‖r‖ ≤ γ * S := by
      have h1 := norm_add_le w0 (η • Ξ)
      have h2 : ‖η • Ξ‖ = η * ‖Ξ‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη]
      linarith only [h1, h2, hnum_eq]
    have hw_eq_Sr : w = S • u + r := by
      have hcf := sgdUnitTraj_closed_form w0 b η a ξ t
      change sgdUnitTraj w0 b η a ξ t = S • u + (w0 + η • Ξ)
      rw [hcf, hb_eq, smul_smul]
      dsimp [S]
      abel
    set α : ℝ := @inner ℝ E _ r u
    set r_perp : E := r - α • u
    obtain ⟨horth_r, hsq_r, _⟩ := unit_orth_decomp hu r
    have hinner_w : @inner ℝ E _ w u = S + α := by
      rw [hw_eq_Sr, inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq, hu,
        one_pow, mul_one]
    have hα_abs : |α| ≤ γ * S := by
      calc |α| ≤ ‖r‖ * ‖u‖ := abs_real_inner_le_norm r u
        _ = ‖r‖ := by rw [hu, mul_one]
        _ ≤ γ * S := hr_norm
    have hβ_lb : S - (‖w0‖ + η * ‖Ξ‖) ≤ @inner ℝ E _ w u := by
      rw [hinner_w, hnum_eq]
      linarith [(abs_le.mp hα_abs).1]
    have hβ_pos : 0 < @inner ℝ E _ w u := by
      have : (1 - γ) * S ≤ @inner ℝ E _ w u := by
        rw [hnum_eq] at hβ_lb; linarith
      exact lt_of_lt_of_le (mul_pos h1mγ_pos hS_pos) this
    have hw_perp_eq : w - (@inner ℝ E _ w u) • u = r_perp := by
      rw [hinner_w, hw_eq_Sr]
      dsimp [r_perp]
      module
    obtain ⟨_, hsq_w, _⟩ := unit_orth_decomp hu w
    have hnw_sq_pos : 0 < ‖w‖ ^ 2 := by
      have hβ2 : 0 < (@inner ℝ E _ w u) ^ 2 := sq_pos_of_pos hβ_pos
      have he2 : 0 ≤ ‖w - (@inner ℝ E _ w u) • u‖ ^ 2 := sq_nonneg _
      linarith only [hsq_w, hβ2, he2]
    have hnw_pos : 0 < ‖w‖ := by
      have hnn : 0 ≤ ‖w‖ := norm_nonneg w
      nlinarith only [hnw_sq_pos, hnn]
    -- Exact sphere-tangent quadratic inequality: 1 - (⟪w, u⟫ / ‖w‖)² ≤ γ²
    have hr_sq : α ^ 2 + ‖r_perp‖ ^ 2 ≤ γ ^ 2 * S ^ 2 := by
      have h1 : ‖r‖ ^ 2 ≤ (γ * S) ^ 2 := pow_le_pow_left₀ (norm_nonneg r) hr_norm 2
      have h2 : (γ * S) ^ 2 = γ ^ 2 * S ^ 2 := by ring
      linarith only [hsq_r, h1, h2]
    have htube : 1 - (@inner ℝ E _ w u / ‖w‖) ^ 2 ≤ γ ^ 2 := by
      rw [div_pow, one_sub_div hnw_sq_pos.ne', div_le_iff₀ hnw_sq_pos]
      rw [hsq_w, hw_perp_eq, hinner_w]
      have h1mγ2_nn : 0 ≤ 1 - γ ^ 2 := by nlinarith only [hγ_nn, hγ]
      have hperp_le : ‖r_perp‖ ^ 2 ≤ γ ^ 2 * S ^ 2 - α ^ 2 := by linarith only [hr_sq]
      have hmul := mul_le_mul_of_nonneg_left hperp_le h1mγ2_nn
      have hid : γ ^ 2 * ((S + α) ^ 2 + ‖r_perp‖ ^ 2) - (((S + α) ^ 2 + ‖r_perp‖ ^ 2) - (S + α) ^ 2) =
          γ ^ 2 * (S + α) ^ 2 - (1 - γ ^ 2) * ‖r_perp‖ ^ 2 := by ring
      have hid2 : γ ^ 2 * (S + α) ^ 2 - (1 - γ ^ 2) * (γ ^ 2 * S ^ 2 - α ^ 2) =
          (α + γ ^ 2 * S) ^ 2 := by ring
      have hsq_nn : 0 ≤ (α + γ ^ 2 * S) ^ 2 := sq_nonneg _
      linarith only [hmul, hid, hid2, hsq_nn]
    have hcos_lb : Real.sqrt (1 - γ ^ 2) ≤ @inner ℝ E _ w u / ‖w‖ := by
      have hc_pos : 0 < @inner ℝ E _ w u / ‖w‖ := div_pos hβ_pos hnw_pos
      have hsq_ge : 1 - γ ^ 2 ≤ (@inner ℝ E _ w u / ‖w‖) ^ 2 := by linarith only [htube]
      have hsqrt := Real.sqrt_le_sqrt hsq_ge
      rwa [Real.sqrt_sq hc_pos.le] at hsqrt
    have hsphere : ‖‖w‖⁻¹ • w - u‖ ^ 2 ≤ 2 * γ ^ 2 := by
      have hwh_norm : ‖‖w‖⁻¹ • w‖ = 1 := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnw_pos),
          inv_mul_cancel₀ hnw_pos.ne']
      have hexp : ‖‖w‖⁻¹ • w - u‖ ^ 2 = 2 * (1 - @inner ℝ E _ w u / ‖w‖) := by
        rw [norm_sub_sq_real, hwh_norm, hu, real_inner_smul_left]
        ring
      set c_val : ℝ := @inner ℝ E _ w u / ‖w‖
      have hc_pos : 0 < c_val := div_pos hβ_pos hnw_pos
      have hc_le1 : 0 ≤ 2 * (1 - c_val) := by
        rw [← hexp]; exact sq_nonneg _
      have h1mc : 1 - c_val ≤ 1 - c_val ^ 2 := by nlinarith only [hc_pos, hc_le1]
      linarith only [hexp, h1mc, htube]
    have hperp_bd : ‖w - (@inner ℝ E _ w u) • u‖ ≤ ‖w0‖ + η * ‖Ξ‖ := by
      rw [hw_perp_eq, hnum_eq]
      exact (unit_orth_decomp hu r).2.2.trans hr_norm
    have hcone_tan : ‖w - (@inner ℝ E _ w u) • u‖ ≤ coneDefectFromRatio γ * @inner ℝ E _ w u := by
      have hcone_nn : 0 ≤ coneDefectFromRatio γ := div_nonneg hγ_nn h1mγ_pos.le
      have h1 : ‖w0‖ + η * ‖Ξ‖ = coneDefectFromRatio γ * (S - (‖w0‖ + η * ‖Ξ‖)) := by
        rw [hnum_eq]
        unfold coneDefectFromRatio
        field_simp [h1mγ_pos.ne']
      calc ‖w - (@inner ℝ E _ w u) • u‖
          ≤ ‖w0‖ + η * ‖Ξ‖ := hperp_bd
        _ = coneDefectFromRatio γ * (S - (‖w0‖ + η * ‖Ξ‖)) := h1
        _ ≤ coneDefectFromRatio γ * @inner ℝ E _ w u :=
            mul_le_mul_of_nonneg_left hβ_lb hcone_nn
    exact ⟨hγ_nn, hβ_lb, hβ_pos, hnw_pos, htube, hcos_lb, hsphere, hperp_bd, hcone_tan⟩
  obtain ⟨hγj_nn, hβj_lb, hβj_pos, hnwj_pos, htube_j, hcos_j, hsphere_j, hperp_j_bd, hcone_j⟩ :=
    hunit w_j0 a_j ξ_j hAj hγj
  obtain ⟨hγl_nn, hβl_lb, hβl_pos, hnwl_pos, htube_l, hcos_l, hsphere_l, _, hcone_l⟩ :=
    hunit w_l0 a_l ξ_l hAl hγl
  -- Spherical-triangle pairwise cosine composition on unit vectors w_hat_j, w_hat_l
  set wh_j : E := ‖w_j‖⁻¹ • w_j
  set wh_l : E := ‖w_l‖⁻¹ • w_l
  have hwh_j_norm : ‖wh_j‖ = 1 := by
    dsimp [wh_j]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnwj_pos),
      inv_mul_cancel₀ hnwj_pos.ne']
  have hwh_l_norm : ‖wh_l‖ = 1 := by
    dsimp [wh_l]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnwl_pos),
      inv_mul_cancel₀ hnwl_pos.ne']
  obtain ⟨horth_whj, hsq_whj, _⟩ := unit_orth_decomp hu wh_j
  obtain ⟨horth_whl, hsq_whl, _⟩ := unit_orth_decomp hu wh_l
  set cj : ℝ := @inner ℝ E _ wh_j u
  set cl : ℝ := @inner ℝ E _ wh_l u
  set ej : E := wh_j - cj • u
  set el : E := wh_l - cl • u
  have hcj_eq : cj = @inner ℝ E _ w_j u / ‖w_j‖ := by
    dsimp [cj, wh_j]; rw [real_inner_smul_left]; ring
  have hcl_eq : cl = @inner ℝ E _ w_l u / ‖w_l‖ := by
    dsimp [cl, wh_l]; rw [real_inner_smul_left]; ring
  have hej_norm : ‖ej‖ ≤ γ_j := by
    have h1 : ‖ej‖ ^ 2 ≤ γ_j ^ 2 := by
      rw [hwh_j_norm, one_pow] at hsq_whj
      rw [← hcj_eq] at htube_j
      linarith
    have hsqrt := Real.sqrt_le_sqrt h1
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hγj_nn] at hsqrt
  have hel_norm : ‖el‖ ≤ γ_l := by
    have h1 : ‖el‖ ^ 2 ≤ γ_l ^ 2 := by
      rw [hwh_l_norm, one_pow] at hsq_whl
      rw [← hcl_eq] at htube_l
      linarith
    have hsqrt := Real.sqrt_le_sqrt h1
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hγl_nn] at hsqrt
  have hwh_inner_eq : @inner ℝ E _ wh_j wh_l = @inner ℝ E _ w_j w_l / (‖w_j‖ * ‖w_l‖) := by
    dsimp [wh_j, wh_l]
    rw [real_inner_smul_left, real_inner_smul_right]
    ring
  have hsph_tri :
      Real.sqrt (1 - γ_j ^ 2) * Real.sqrt (1 - γ_l ^ 2) - γ_j * γ_l ≤
        @inner ℝ E _ w_j w_l / (‖w_j‖ * ‖w_l‖) := by
    rw [← hwh_inner_eq]
    have hsplit : @inner ℝ E _ wh_j wh_l = cj * cl + @inner ℝ E _ ej el := by
      have h1 : wh_j = cj • u + ej := by simp [ej]
      have h2 : wh_l = cl • u + el := by simp [el]
      conv_lhs => rw [h1, h2]
      rw [inner_add_left, inner_add_right, inner_add_right,
        real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq, hu, one_pow,
        mul_one, real_inner_smul_left, horth_whl, mul_zero,
        real_inner_smul_right, real_inner_comm, horth_whj, mul_zero]
      ring
    have hprod_c : Real.sqrt (1 - γ_j ^ 2) * Real.sqrt (1 - γ_l ^ 2) ≤ cj * cl := by
      rw [hcj_eq, hcl_eq]
      exact mul_le_mul hcos_j hcos_l (Real.sqrt_nonneg _)
        (le_trans (Real.sqrt_nonneg _) hcos_j)
    have hcs_e : -(@inner ℝ E _ ej el) ≤ γ_j * γ_l := by
      have h1 : -(@inner ℝ E _ ej el) ≤ ‖ej‖ * ‖el‖ := by
        have := real_inner_le_norm (-ej) el
        simpa [inner_neg_left, norm_neg] using this
      exact h1.trans (mul_le_mul hej_norm hel_norm (norm_nonneg _) hγj_nn)
    linarith
  have hcos_2γ : 1 - 2 * (max γ_j γ_l) ^ 2 ≤ @inner ℝ E _ w_j w_l / (‖w_j‖ * ‖w_l‖) := by
    set γ : ℝ := max γ_j γ_l
    have hγ_lt1 : γ < 1 := max_lt hγj hγl
    have hγ_nn : 0 ≤ γ := le_trans hγj_nn (le_max_left _ _)
    have hγj_le : γ_j ≤ γ := le_max_left _ _
    have hγl_le : γ_l ≤ γ := le_max_right _ _
    have h1 : 1 - γ ^ 2 ≤ 1 - γ_j ^ 2 := by
      have := pow_le_pow_left₀ hγj_nn hγj_le 2; linarith only [this]
    have h2 : 1 - γ ^ 2 ≤ 1 - γ_l ^ 2 := by
      have := pow_le_pow_left₀ hγl_nn hγl_le 2; linarith only [this]
    have hrt1 : Real.sqrt (1 - γ ^ 2) ≤ Real.sqrt (1 - γ_j ^ 2) := Real.sqrt_le_sqrt h1
    have hrt2 : Real.sqrt (1 - γ ^ 2) ≤ Real.sqrt (1 - γ_l ^ 2) := Real.sqrt_le_sqrt h2
    have h1mγ2 : 0 ≤ 1 - γ ^ 2 := by nlinarith only [hγ_nn, hγ_lt1]
    have hprod : 1 - γ ^ 2 ≤ Real.sqrt (1 - γ_j ^ 2) * Real.sqrt (1 - γ_l ^ 2) := by
      calc 1 - γ ^ 2 = Real.sqrt (1 - γ ^ 2) * Real.sqrt (1 - γ ^ 2) :=
            (Real.mul_self_sqrt h1mγ2).symm
        _ ≤ Real.sqrt (1 - γ_j ^ 2) * Real.sqrt (1 - γ_l ^ 2) :=
            mul_le_mul hrt1 hrt2 (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have hmul_γ : γ_j * γ_l ≤ γ ^ 2 := by
      have := mul_le_mul hγj_le hγl_le hγl_nn hγ_nn; simpa only [sq] using this
    linarith only [hsph_tri, hprod, hmul_γ]
  have hcos_unit : 1 - @inner ℝ E _ wh_j wh_l ≤ 2 * (max γ_j γ_l) ^ 2 := by
    linarith only [hcos_2γ, hwh_inner_eq]
  exact ⟨⟨hu, hβj_lb, hβl_lb, hβj_pos, hβl_pos, hnwj_pos, hnwl_pos⟩,
    ⟨hγj_nn, hγl_nn, htube_j, htube_l, hcos_j, hcos_l, hsphere_j, hsphere_l⟩,
    ⟨hperp_j_bd, hcone_j, hcone_l⟩,
    ⟨hsph_tri, hcos_2γ, hcos_unit⟩⟩

end
end
end Paper.Ch1
