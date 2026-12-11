module

public import Paper.Math.Core.Base
import Mathlib.Tactic

/-!
# Paper.Derived.OriginSoftmaxExpansion — Lemma II.1 (Origin Softmax Expansion & Phase-0 Dynamics)

Self-contained Layer-2 formalization of **Lemma II.1** (Layer-0 imports only):
1. **Origin Softmax Expansion**:
   - Elementary `Real.exp` linear upper bound `Real.exp u ≤ 1 + (3 / 2) * u` for `0 ≤ u ≤ 1 / 2`
     (proved purely from `Real.add_one_le_exp` without calculus).
   - For any logit vector `z : Fin C → ℝ` with `∀ k, |z k| ≤ ε` (`0 ≤ ε ≤ 1 / 4`, hence in
     particular `0 ≤ ε ≤ 1 / 8`), `|vanillaSoftmax z c - 1 / C| ≤ (3 / C) * ε`.
   - Initialization corollary at `C = 3`: `|f c| ≤ 2 * σ_a * σ_w * R_x ≤ 1 / 16` implies
     `|vanillaSoftmax f c - 1 / 3| ≤ 2 * σ_a * σ_w * R_x ≤ 1 / 16`.
2. **Exact Hyperbolic Eigen-Factorization for the 2-Layer ReLU Readout-Heavy Pair**:
   - 1-step eigen-coordinates `P = a + u`, `Q = a - u` with `P * Q = a² - u² = -Δ`:
     under `u' = u + s * a`, `a' = a + s * u`, we have `P' = P * (1 + s)`, `Q' = Q * (1 - s)`,
     and `P' * Q' = (P * Q) * (1 - s²)`.
   - Multi-step sequence recursion `P (t + 1) = P t * (1 + s t)`, `Q (t + 1) = Q t * (1 - s t)`
     (covering `s t = c_η * Q_t`), showing `P t * Q t` remains positive and decreases strictly
     monotonically whenever `0 < s t < 1`.
   - General `InnerProductSpace ℝ E` readout-heavy imbalance contraction under one ReLU SGD step.
3. **Phase-0 Relative Angular Dominance & Coarse Drift Lower Bound**:
   - Exact ratio `(‖Δw‖ / ‖w‖) / (|Δa| / |a|) = (|a| / ‖w‖)²` along aligned directions,
     general Cauchy–Schwarz lower bound `(|a| / ‖w‖)² ≤ (‖Δw‖ / ‖w‖) / (|Δa| / |a|)`, and
     the `≥ 64` readout-heavy dominance bound whenever `‖w‖ ≤ |a| / 8`.
   - Phase-0 coarse expected drift constant `μ_P0 = (7 / 24) * p_min - (1 / 2) * δ_p - ε_cl ≥ 11 / 1152 > 0`
     and dynamic angular-compression ratio bound.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Origin Softmax Expansion (Lemma II.1, Part 1) -/

/-- Elementary exponential upper bound on `[0, 1/2]`: `Real.exp u ≤ 1 + (3 / 2) * u`,
proved purely from `Real.add_one_le_exp (-(u / 3))` and an exact nonnegative polynomial identity. -/
lemma exp_le_one_add_three_halves {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u ≤ 1 / 2) :
    Real.exp u ≤ 1 + (3 / 2) * u := by
  have h1 : 1 - u / 3 ≤ Real.exp (-(u / 3)) := by
    linarith [Real.add_one_le_exp (-(u / 3))]
  have hbase_pos : 0 < 1 - u / 3 := by linarith
  have hmul1 : Real.exp (u / 3) * (1 - u / 3) ≤ 1 := by
    calc Real.exp (u / 3) * (1 - u / 3)
        ≤ Real.exp (u / 3) * Real.exp (-(u / 3)) :=
          mul_le_mul_of_nonneg_left h1 (Real.exp_pos (u / 3)).le
      _ = Real.exp (u / 3 + -(u / 3)) := (Real.exp_add (u / 3) (-(u / 3))).symm
      _ = 1 := by rw [add_neg_cancel, Real.exp_zero]
  have hpow3 : Real.exp u * (1 - u / 3) ^ 3 ≤ 1 := by
    have hnn : 0 ≤ Real.exp (u / 3) * (1 - u / 3) :=
      mul_nonneg (Real.exp_pos (u / 3)).le hbase_pos.le
    have h3 := pow_le_pow_left₀ hnn hmul1 3
    rw [mul_pow, one_pow, ← Real.exp_nat_mul] at h3
    have harg : ((3 : ℕ) : ℝ) * (u / 3) = u := by push_cast; ring
    rwa [harg] at h3
  have hpoly : 1 ≤ (1 + (3 / 2) * u) * (1 - u / 3) ^ 3 := by
    have hfact : (1 + (3 / 2) * u) * (1 - u / 3) ^ 3 - 1 =
        u * ((1 - 2 * u) * (27 - 9 * u) + u ^ 2 * (7 - 3 * u)) / 54 := by ring
    have hterm1 : 0 ≤ (1 - 2 * u) * (27 - 9 * u) := by nlinarith
    have hterm2 : 0 ≤ u ^ 2 * (7 - 3 * u) := by nlinarith [sq_nonneg u]
    have hnum : 0 ≤ u * ((1 - 2 * u) * (27 - 9 * u) + u ^ 2 * (7 - 3 * u)) :=
      mul_nonneg hu0 (add_nonneg hterm1 hterm2)
    linarith
  have hcube_pos : 0 < (1 - u / 3) ^ 3 := pow_pos hbase_pos 3
  nlinarith

/-- Elementary lower bound `1 - (3 / 2) * u ≤ Real.exp (-u)` for all `0 ≤ u`. -/
lemma one_sub_three_halves_le_exp_neg {u : ℝ} (hu0 : 0 ≤ u) :
    1 - (3 / 2) * u ≤ Real.exp (-u) := by
  linarith [Real.add_one_le_exp (-u)]

/-- **Lemma II.1 (Origin Softmax Expansion)**:
For any `z : Fin C → ℝ` with `∀ k, |z k| ≤ ε` and `0 ≤ ε ≤ 1 / 4`, every softmax coordinate
satisfies `|vanillaSoftmax z c - 1 / C| ≤ (3 / C) * ε`. -/
theorem origin_softmax_expansion {C : ℕ} (z : Fin C → ℝ) (c : Fin C)
    {ε : ℝ} (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1 / 4) (hz : ∀ k : Fin C, |z k| ≤ ε) :
    |vanillaSoftmax z c - 1 / (C : ℝ)| ≤ (3 / (C : ℝ)) * ε := by
  have hC_pos_nat : 0 < C := lt_of_le_of_lt (Nat.zero_le c.val) c.isLt
  have hC_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC_pos_nat
  have hZ_lo : (C : ℝ) * Real.exp (-ε) ≤ ∑ k : Fin C, Real.exp (z k) := by
    calc (C : ℝ) * Real.exp (-ε)
        = ∑ _k : Fin C, Real.exp (-ε) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ ≤ ∑ k : Fin C, Real.exp (z k) :=
          Finset.sum_le_sum fun k _ => Real.exp_le_exp.mpr (abs_le.mp (hz k)).1
  have hZ_hi : ∑ k : Fin C, Real.exp (z k) ≤ (C : ℝ) * Real.exp ε := by
    calc ∑ k : Fin C, Real.exp (z k)
        ≤ ∑ _k : Fin C, Real.exp ε :=
          Finset.sum_le_sum fun k _ => Real.exp_le_exp.mpr (abs_le.mp (hz k)).2
      _ = (C : ℝ) * Real.exp ε := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hZ_pos : 0 < ∑ k : Fin C, Real.exp (z k) :=
    lt_of_lt_of_le (mul_pos hC_pos (Real.exp_pos (-ε))) hZ_lo
  have hsm_hi : vanillaSoftmax z c ≤ (1 / (C : ℝ)) * Real.exp (2 * ε) := by
    unfold vanillaSoftmax
    have hnum : Real.exp (z c) ≤ Real.exp ε := Real.exp_le_exp.mpr (abs_le.mp (hz c)).2
    have hden_pos : 0 < (C : ℝ) * Real.exp (-ε) := mul_pos hC_pos (Real.exp_pos (-ε))
    calc Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)
        ≤ Real.exp ε / ((C : ℝ) * Real.exp (-ε)) :=
          div_le_div₀ (Real.exp_pos ε).le hnum hden_pos hZ_lo
      _ = (1 / (C : ℝ)) * Real.exp (2 * ε) := by
          rw [Real.exp_neg, show (2 : ℝ) * ε = ε + ε by ring, Real.exp_add]
          field_simp [hC_pos.ne', (Real.exp_pos ε).ne']
  have hsm_lo : (1 / (C : ℝ)) * Real.exp (-(2 * ε)) ≤ vanillaSoftmax z c := by
    unfold vanillaSoftmax
    have hnum : Real.exp (-ε) ≤ Real.exp (z c) := Real.exp_le_exp.mpr (abs_le.mp (hz c)).1
    have hden_pos : 0 < (C : ℝ) * Real.exp ε := mul_pos hC_pos (Real.exp_pos ε)
    calc (1 / (C : ℝ)) * Real.exp (-(2 * ε))
        = Real.exp (-ε) / ((C : ℝ) * Real.exp ε) := by
          rw [show -(2 * ε) = -ε + -ε by ring, Real.exp_add, Real.exp_neg]
          field_simp [hC_pos.ne', (Real.exp_pos ε).ne']
      _ ≤ Real.exp (z c) / ∑ k : Fin C, Real.exp (z k) :=
          div_le_div₀ (Real.exp_pos (z c)).le hnum hZ_pos hZ_hi
  have hexp_hi : Real.exp (2 * ε) ≤ 1 + 3 * ε := by
    have h := exp_le_one_add_three_halves (by linarith : 0 ≤ 2 * ε) (by linarith : 2 * ε ≤ 1 / 2)
    linarith
  have hexp_lo : 1 - 3 * ε ≤ Real.exp (-(2 * ε)) := by
    have h := one_sub_three_halves_le_exp_neg (by linarith : 0 ≤ 2 * ε)
    linarith
  have hC_inv_nn : 0 ≤ 1 / (C : ℝ) := div_nonneg zero_le_one hC_pos.le
  rw [abs_le]
  constructor
  · have h1 := mul_le_mul_of_nonneg_left hexp_lo hC_inv_nn
    linarith [show (1 / (C : ℝ)) * (1 - 3 * ε) = 1 / (C : ℝ) - (3 / (C : ℝ)) * ε by ring]
  · have h2 := mul_le_mul_of_nonneg_left hexp_hi hC_inv_nn
    linarith [show (1 / (C : ℝ)) * (1 + 3 * ε) = 1 / (C : ℝ) + (3 / (C : ℝ)) * ε by ring]

/-- Specialization of `origin_softmax_expansion` to the `0 ≤ ε ≤ 1 / 8` regime. -/
theorem origin_softmax_expansion_eighth {C : ℕ} (z : Fin C → ℝ) (c : Fin C)
    {ε : ℝ} (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1 / 8) (hz : ∀ k : Fin C, |z k| ≤ ε) :
    |vanillaSoftmax z c - 1 / (C : ℝ)| ≤ (3 / (C : ℝ)) * ε :=
  origin_softmax_expansion z c hε0 (by linarith) hz

/-- Specialization of `origin_softmax_expansion` to `C = 3` classes under (A5) initialization:
`|f c| ≤ 2 * σ_a * σ_w * R_x ≤ 1 / 16` implies `|vanillaSoftmax f c - 1 / 3| ≤ 2 * σ_a * σ_w * R_x ≤ 1 / 16`. -/
theorem origin_softmax_expansion_three_class (z : Fin 3 → ℝ) (c : Fin 3)
    {σ_a σ_w R_x : ℝ} (hσa : 0 ≤ σ_a) (hσw : 0 ≤ σ_w) (hRx : 1 ≤ R_x)
    (hprod : σ_a * σ_w * R_x ^ 2 ≤ 1 / 32)
    (hz : ∀ k : Fin 3, |z k| ≤ 2 * σ_a * σ_w * R_x) :
    |vanillaSoftmax z c - 1 / 3| ≤ 2 * σ_a * σ_w * R_x ∧
      2 * σ_a * σ_w * R_x ≤ 1 / 16 := by
  have hε0 : 0 ≤ 2 * σ_a * σ_w * R_x := by positivity
  have hε16 : 2 * σ_a * σ_w * R_x ≤ 1 / 16 := by
    have hle : σ_a * σ_w * R_x ≤ σ_a * σ_w * R_x ^ 2 := by
      have hRx_sq : R_x ≤ R_x ^ 2 := by nlinarith
      have hsw : 0 ≤ σ_a * σ_w := mul_nonneg hσa hσw
      nlinarith
    linarith
  have h := origin_softmax_expansion z c hε0 (by linarith) hz
  refine ⟨?_, hε16⟩
  simpa [show (3 : ℝ) / ((3 : ℕ) : ℝ) = 1 by norm_num] using h

/-! ## Section 2: Exact Hyperbolic Eigen-Factorization (2-Layer ReLU Readout-Heavy Pair) -/

/-- **Exact 1-Step Hyperbolic Eigen-Factorization**:
For scalar readout `a` and aligned incoming projection `u` under the 1-step update
`u' = u + s * a`, `a' = a + s * u`, the eigen-coordinates `P = a + u` and `Q = a - u` satisfy
`P' = P * (1 + s)`, `Q' = Q * (1 - s)`, and `P' * Q' = (a² - u²) * (1 - s²)`. -/
theorem hyperbolic_eigen_factorization_step (a u s : ℝ) :
    let u' := u + s * a
    let a' := a + s * u
    (a' + u' = (a + u) * (1 + s)) ∧
    (a' - u' = (a - u) * (1 - s)) ∧
    ((a' + u') * (a' - u') = (a' ^ 2 - u' ^ 2)) ∧
    (a' ^ 2 - u' ^ 2 = (a ^ 2 - u ^ 2) * (1 - s ^ 2)) := by
  dsimp only
  refine ⟨by ring, by ring, by ring, by ring⟩

/-- **Strict Monotonic Contraction of Hyperbolic Product `P * Q = a² - u²`**:
Whenever `a² - u² > 0` (readout-heavy) and `0 < s < 1`, one hyperbolic step preserves positivity
and strictly shrinks `a² - u²` toward `0`. -/
theorem hyperbolic_eigen_step_strict_decrease {a u s : ℝ}
    (hheavy : 0 < a ^ 2 - u ^ 2) (hs0 : 0 < s) (hs1 : s < 1) :
    let u' := u + s * a
    let a' := a + s * u
    0 < a' ^ 2 - u' ^ 2 ∧ a' ^ 2 - u' ^ 2 < a ^ 2 - u ^ 2 := by
  dsimp only
  have hfac : (a + s * u) ^ 2 - (u + s * a) ^ 2 = (a ^ 2 - u ^ 2) * (1 - s ^ 2) := by ring
  rw [hfac]
  have hs2_pos : 0 < s ^ 2 := sq_pos_of_pos hs0
  have hs2_lt1 : s ^ 2 < 1 := by nlinarith
  exact ⟨mul_pos hheavy (sub_pos.mpr hs2_lt1), by nlinarith⟩

/-- **Discrete Hyperbolic Eigen-Recursion Monotonicity**:
For any sequences `P Q s : ℕ → ℝ` satisfying `P (t + 1) = P t * (1 + s t)` and
`Q (t + 1) = Q t * (1 - s t)` (for instance `s t = c_η * Q_t`), the product `P t * Q t`
obeys `P (t + 1) * Q (t + 1) = (P t * Q t) * (1 - (s t)²)` and decreases strictly monotonically
while remaining positive whenever `0 < P 0 * Q 0` and `0 < s t < 1`. -/
theorem hyperbolic_eigen_sequence_monotone (P Q s : ℕ → ℝ)
    (hP : ∀ t, P (t + 1) = P t * (1 + s t))
    (hQ : ∀ t, Q (t + 1) = Q t * (1 - s t)) :
    (∀ t, P (t + 1) * Q (t + 1) = (P t * Q t) * (1 - (s t) ^ 2)) ∧
    (∀ t, 0 < P t * Q t → 0 < s t → s t < 1 →
      0 < P (t + 1) * Q (t + 1) ∧ P (t + 1) * Q (t + 1) < P t * Q t) := by
  have hstep : ∀ t, P (t + 1) * Q (t + 1) = (P t * Q t) * (1 - (s t) ^ 2) := by
    intro t
    rw [hP t, hQ t]
    ring
  refine ⟨hstep, fun t hpos hs0 hs1 => ?_⟩
  rw [hstep t]
  have hs2_pos : 0 < (s t) ^ 2 := sq_pos_of_pos hs0
  have hs2_lt1 : (s t) ^ 2 < 1 := by nlinarith
  exact ⟨mul_pos hpos (sub_pos.mpr hs2_lt1), by nlinarith⟩

/-- Multi-step positivity and monotonic decrease along `t` steps of the hyperbolic eigen-recursion. -/
theorem hyperbolic_eigen_sequence_trajectory (P Q s : ℕ → ℝ)
    (hP : ∀ t, P (t + 1) = P t * (1 + s t))
    (hQ : ∀ t, Q (t + 1) = Q t * (1 - s t))
    (h0 : 0 < P 0 * Q 0) (hs : ∀ k, 0 < s k ∧ s k < 1) :
    ∀ t : ℕ, 0 < P t * Q t ∧ P t * Q t ≤ P 0 * Q 0 := by
  have hmono := (hyperbolic_eigen_sequence_monotone P Q s hP hQ).2
  intro t
  induction t with
  | zero => exact ⟨h0, le_rfl⟩
  | succ t ih =>
    have hstep := hmono t ih.1 (hs t).1 (hs t).2
    exact ⟨hstep.1, le_trans hstep.2.le ih.2⟩

/-- **General `InnerProductSpace ℝ E` Readout-Heavy Imbalance Contraction**:
Under one ReLU SGD step `w' = w - η • (a • q)`, `a' = a - η * ⟪w, q⟫`, the readout-heavy excess
`a² - ‖w‖²` satisfies `(a')² - ‖w'‖² ≤ (a² - ‖w‖²) * (1 - η² * ‖q‖²)`. -/
theorem relu_readout_heavy_imbalance_contraction {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w q : E) (a η : ℝ) :
    (a - η * inner ℝ w q) ^ 2 - ‖w - η • (a • q)‖ ^ 2 ≤
      (a ^ 2 - ‖w‖ ^ 2) * (1 - η ^ 2 * ‖q‖ ^ 2) := by
  have h1 : ‖w - η • (a • q)‖ ^ 2 =
      ‖w‖ ^ 2 - 2 * (η * a) * inner ℝ w q + η ^ 2 * a ^ 2 * ‖q‖ ^ 2 := by
    rw [norm_sub_sq_real, inner_smul_right, inner_smul_right, norm_smul, norm_smul,
      Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
    ring
  have hcs : (inner ℝ w q) ^ 2 ≤ ‖w‖ ^ 2 * ‖q‖ ^ 2 := by
    have h := abs_real_inner_le_norm w q
    have hsq := pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs, mul_pow] at hsq
    exact hsq
  have hη : 0 ≤ η ^ 2 := sq_nonneg η
  rw [h1]
  nlinarith

/-! ## Section 3: Phase-0 Relative Angular Dominance & Coarse Drift Lower Bound -/

/-- **Phase-0 Relative Angular Dominance (General Cauchy–Schwarz Form)**:
Under `Δw = -η • (a • q)` and `Δa = -η * ⟪w, q⟫`, the relative incoming weight motion dominates
the relative readout motion by at least `(|a| / ‖w‖)²`:
`(|a| / ‖w‖)² * (|Δa| / |a|) ≤ ‖Δw‖ / ‖w‖`. -/
theorem phase0_relative_angular_dominance_mul {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w q : E) (a η : ℝ) (hw : 0 < ‖w‖) (ha : a ≠ 0) :
    let Δw : E := -(η • (a • q))
    let Δa : ℝ := -(η * inner ℝ w q)
    (|a| / ‖w‖) ^ 2 * (|Δa| / |a|) ≤ ‖Δw‖ / ‖w‖ := by
  intro Δw Δa
  have hΔw : ‖Δw‖ = |η| * |a| * ‖q‖ := by
    dsimp [Δw]
    rw [norm_neg, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, mul_assoc]
  have hΔa : |Δa| = |η| * |inner ℝ w q| := by
    dsimp [Δa]
    rw [abs_neg, abs_mul]
  have hcs : |inner ℝ w q| ≤ ‖w‖ * ‖q‖ := abs_real_inner_le_norm w q
  have ha_pos : 0 < |a| := abs_pos.mpr ha
  rw [hΔw, hΔa]
  have hlhs : (|a| / ‖w‖) ^ 2 * (|η| * |inner ℝ w q| / |a|) =
      (|η| * |a| / ‖w‖ ^ 2) * |inner ℝ w q| := by
    field_simp [hw.ne', ha_pos.ne']
  have hrhs : |η| * |a| * ‖q‖ / ‖w‖ = (|η| * |a| / ‖w‖ ^ 2) * (‖w‖ * ‖q‖) := by
    field_simp [hw.ne']
  rw [hlhs, hrhs]
  exact mul_le_mul_of_nonneg_left hcs (by positivity)

/-- **Phase-0 Relative Angular Dominance (Ratio Form & Exact Aligned Equality)**:
When `η ≠ 0`, `a ≠ 0`, `0 < ‖w‖`, and `⟪w, q⟫ ≠ 0`:
1. `(|a| / ‖w‖)² ≤ (‖Δw‖ / ‖w‖) / (|Δa| / |a|)`;
2. Equality holds whenever `|⟪w, q⟫| = ‖w‖ * ‖q‖`;
3. Whenever `‖w‖ ≤ |a| / 8`, `(‖Δw‖ / ‖w‖) / (|Δa| / |a|) ≥ 64`. -/
theorem phase0_relative_angular_dominance_ratio {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w q : E) (a η : ℝ) (hw : 0 < ‖w‖) (ha : a ≠ 0) (hη : η ≠ 0) (hwq : inner ℝ w q ≠ 0) :
    let Δw : E := -(η • (a • q))
    let Δa : ℝ := -(η * inner ℝ w q)
    ((|a| / ‖w‖) ^ 2 ≤ (‖Δw‖ / ‖w‖) / (|Δa| / |a|)) ∧
    (|inner ℝ w q| = ‖w‖ * ‖q‖ → (‖Δw‖ / ‖w‖) / (|Δa| / |a|) = (|a| / ‖w‖) ^ 2) ∧
    (‖w‖ ≤ |a| / 8 → (64 : ℝ) ≤ (‖Δw‖ / ‖w‖) / (|Δa| / |a|)) := by
  intro Δw Δa
  have ha_pos : 0 < |a| := abs_pos.mpr ha
  have hΔa_pos : 0 < |Δa| := by
    dsimp [Δa]
    rw [abs_neg, abs_mul]
    exact mul_pos (abs_pos.mpr hη) (abs_pos.mpr hwq)
  have hden_pos : 0 < |Δa| / |a| := div_pos hΔa_pos ha_pos
  have hratio_ge : (|a| / ‖w‖) ^ 2 ≤ (‖Δw‖ / ‖w‖) / (|Δa| / |a|) := by
    rw [le_div_iff₀ hden_pos]
    exact phase0_relative_angular_dominance_mul w q a η hw ha
  refine ⟨hratio_ge, ?_, ?_⟩
  · intro halign
    have hΔw : ‖Δw‖ = |η| * |a| * ‖q‖ := by
      dsimp [Δw]
      rw [norm_neg, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, mul_assoc]
    have hΔa : |Δa| = |η| * (‖w‖ * ‖q‖) := by
      dsimp [Δa]
      rw [abs_neg, abs_mul, halign]
    have hq_pos : 0 < ‖q‖ := by
      by_contra hq0
      have hq_eq : ‖q‖ = 0 := le_antisymm (not_lt.mp hq0) (norm_nonneg q)
      rw [hq_eq, mul_zero] at halign
      exact hwq (abs_eq_zero.mp halign)
    rw [hΔw, hΔa]
    field_simp [hw.ne', ha_pos.ne', (abs_pos.mpr hη).ne', hq_pos.ne']
  · intro h8
    have hge8 : (8 : ℝ) ≤ |a| / ‖w‖ := by
      rw [le_div_iff₀ hw]
      linarith
    have hge64 : (64 : ℝ) ≤ (|a| / ‖w‖) ^ 2 := by nlinarith
    exact le_trans hge64 hratio_ge

/-- **Lemma II.1 (Phase-0 Coarse Drift Constant Positivity)**:
Under (A2)–(A5) (`p_min ≥ 1/6`, `ρ ≤ p_min / 8`, `δ_p ≤ 1/16`, `ε_cl ≤ 1/128`),
the worst-case Phase-0 coarse expected drift rate `μ_P0 = (7 / 24) * p_min - (1 / 2) * δ_p - ε_cl`
satisfies `11 / 1152 ≤ μ_P0` (strictly positive). -/
theorem phase0_coarse_drift_pos {p_min ρ δ_p ε_cl : ℝ}
    (hp : 1 / 6 ≤ p_min) (hρ : ρ ≤ p_min / 8) (hδ : δ_p ≤ 1 / 16) (hε : ε_cl ≤ 1 / 128) :
    let μ_P0 := (7 / 24) * p_min - (1 / 2) * δ_p - ε_cl
    (11 / 1152 : ℝ) ≤ μ_P0 ∧
      μ_P0 ≤ (1 / 3) * p_min - (1 / 3) * ρ - (1 / 2) * δ_p - ε_cl := by
  dsimp only
  constructor <;> linarith

end
end
end Paper.CoherentFitting
