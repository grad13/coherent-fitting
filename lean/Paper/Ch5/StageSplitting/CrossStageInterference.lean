module

public import Paper.Shared
public import Paper.Ch5.StageSplitting.TwoStageSplitting
public import Paper.Ch5.StageSplitting.DiscreteClosureAndMulticlass
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic

/-!
# Chapter 5 (StageSplitting.4) — Nonlinear Symmetric-Split Cross-Stage Interference (`tanh` & `ReLU`)

Discharges `κ_ret`, `hrepair`, and `hm_ret` from first principles for concrete `VanillaActivation`
(`.tanh` and `.relu`) under symmetric 2-copy stage splitting, wired directly to
`Paper.Shared.VanillaActivation`, `Paper.Shared.relu`, `Paper.Ch5Bridge5C.ceProb`, and
`Paper.Ch5Bridge5C.ce_notch_retention_uniform`.
-/

namespace Paper.Ch5Bridge5C

open Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Quadratic Taylor-Remainder Calculus Helper -/

/-- Quadratic Taylor-remainder bound from a linear derivative bound:
if `f 0 = 0`, `f` has derivative `f' s` on `[0, ∞)`, and `|f' s| ≤ C * s` for all `0 ≤ s`,
then `|f u| ≤ (C / 2) * u ^ 2` for all `0 ≤ u`. -/
lemma abs_le_half_mul_sq_of_abs_deriv_le
    {f f' : ℝ → ℝ} {C : ℝ}
    (hf0 : f 0 = 0)
    (hderiv : ∀ s : ℝ, 0 ≤ s → HasDerivAt f (f' s) s)
    (hbound : ∀ s : ℝ, 0 ≤ s → |f' s| ≤ C * s) :
    ∀ u : ℝ, 0 ≤ u → |f u| ≤ (C / 2) * u ^ 2 := by
  intro u hu
  let g_pos : ℝ → ℝ := fun s => (C / 2) * (s * s) - f s
  let g_neg : ℝ → ℝ := fun s => (C / 2) * (s * s) + f s
  have hsq_deriv : ∀ s : ℝ, HasDerivAt (fun t : ℝ => (C / 2) * (t * t)) (C * s) s := by
    intro s
    have hss : HasDerivAt (fun t : ℝ => t * t) (s + s) s := by
      refine ((hasDerivAt_id s).mul (hasDerivAt_id s)).congr_deriv ?_
      dsimp [id]; ring
    exact (hss.const_mul (C / 2)).congr_deriv (by ring)
  have hpos_mono : MonotoneOn g_pos (Set.Ici (0 : ℝ)) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ))
    · intro s hs
      exact (((hsq_deriv s).sub (hderiv s hs)).continuousAt).continuousWithinAt
    · intro s hs
      have hs0 : 0 ≤ s := interior_subset hs
      exact ((hsq_deriv s).sub (hderiv s hs0)).hasDerivWithinAt
    · intro s hs
      have hs0 : 0 ≤ s := interior_subset hs
      have hb := (abs_le.mp (hbound s hs0)).2
      linarith
  have hneg_mono : MonotoneOn g_neg (Set.Ici (0 : ℝ)) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ))
    · intro s hs
      exact (((hsq_deriv s).add (hderiv s hs)).continuousAt).continuousWithinAt
    · intro s hs
      have hs0 : 0 ≤ s := interior_subset hs
      exact ((hsq_deriv s).add (hderiv s hs0)).hasDerivWithinAt
    · intro s hs
      have hs0 : 0 ≤ s := interior_subset hs
      have hb := (abs_le.mp (hbound s hs0)).1
      linarith
  have h0_mem : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr le_rfl
  have hu_mem : u ∈ Set.Ici (0 : ℝ) := hu
  have h1 : g_pos 0 ≤ g_pos u := hpos_mono h0_mem hu_mem hu
  have h2 : g_neg 0 ≤ g_neg u := hneg_mono h0_mem hu_mem hu
  dsimp [g_pos, g_neg] at h1 h2
  rw [hf0] at h1 h2
  rw [abs_le]
  constructor <;> nlinarith

/-! ## Section 3 (Theorem G3-B): Concrete Nonlinear (`tanh` & `ReLU`) Symmetric-Split Cross-Stage Interference Bound & `κ_ret` / `hrepair` Discharge -/

/-- **Exact First-Order & Fine-Readout Cancellation Identity for Symmetric 2-Copy Stage Splitting
(`symmetric_split_coarse_projection_perturbation_eq`)**:
For any activation `σ : ℝ → ℝ` (specifically `Real.tanh` or `relu`), when Stage 1 splits a coarse
2-copy feature `(v₀ / 2, w_bar), (v₀ / 2, w_bar)` symmetrically as
`w₁ = w_bar + Δw`, `w₂ = w_bar - Δw`, `v₁ = (1 / 2) • v₀ + Δv`, `v₂ = (1 / 2) • v₀ - Δv`
with fine readout orthogonal to the coarse readout direction (`inner ℝ u_coarse Δv = 0`, which
holds automatically whenever `u_coarse = c • v₀` and `inner ℝ v₀ Δv = 0`), both the `Δv` component
and all odd-order terms in `δz = inner ℝ Δw x` cancel identically:
`⟨u_coarse, σ(⟨w₁, x⟩) • v₁ + σ(⟨w₂, x⟩) • v₂ - σ(⟨w_bar, x⟩) • v₀⟩`
`= ⟨u_coarse, v₀⟩ * ((σ(⟨w_bar, x⟩ + ⟨Δw, x⟩) + σ(⟨w_bar, x⟩ - ⟨Δw, x⟩)) / 2 - σ(⟨w_bar, x⟩))`. -/
theorem symmetric_split_coarse_projection_perturbation_eq
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (σ : ℝ → ℝ) (w_bar Δw x : W) (u_coarse v₀ Δv : V)
    (horth : inner ℝ u_coarse Δv = 0) :
    let w₁ := w_bar + Δw
    let w₂ := w_bar - Δw
    let v₁ := (1 / 2 : ℝ) • v₀ + Δv
    let v₂ := (1 / 2 : ℝ) • v₀ - Δv
    let z_bar := inner ℝ w_bar x
    let δz := inner ℝ Δw x
    inner ℝ u_coarse (σ (inner ℝ w₁ x) • v₁ + σ (inner ℝ w₂ x) • v₂ - σ z_bar • v₀) =
      inner ℝ u_coarse v₀ * ((σ (z_bar + δz) + σ (z_bar - δz)) / 2 - σ z_bar) := by
  dsimp only
  rw [inner_add_left, inner_sub_left, inner_sub_right, inner_add_right,
    inner_smul_right, inner_smul_right, inner_smul_right,
    inner_add_right, inner_sub_right, inner_smul_right, horth]
  ring

/-- Helper: parallel coarse projection `u_coarse = c • v₀` with `⟨v₀, Δv⟩ = 0` implies `⟨u_coarse, Δv⟩ = 0`. -/
lemma inner_coarse_orth_of_parallel
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {u_coarse v₀ Δv : V} {c : ℝ}
    (hpar : u_coarse = c • v₀) (horth_v : inner ℝ v₀ Δv = 0) :
    inner ℝ u_coarse Δv = 0 := by
  rw [hpar, real_inner_smul_left, horth_v, mul_zero]

/-! ### Part 3A: Concrete `tanh` Second-Derivative, `1`-Lipschitz `tanh'`, & Quadratic Interference Bound -/

lemma hasDerivAt_tanh_real (z : ℝ) :
    HasDerivAt Real.tanh (1 - (Real.tanh z) ^ 2) z := by
  have hdef : Real.tanh = fun t => Real.sinh t / Real.cosh t := by
    ext t; exact Real.tanh_eq_sinh_div_cosh t
  have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
  have h := (Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hc
  rw [hdef]
  refine h.congr_deriv ?_
  dsimp only
  field_simp [hc]

lemma abs_tanh_lt_one_real (z : ℝ) : |Real.tanh z| < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, abs_div, abs_of_pos (Real.cosh_pos z),
    div_lt_one (Real.cosh_pos z), Real.sinh_eq, Real.cosh_eq, abs_lt]
  have h1 : 0 < Real.exp z := Real.exp_pos z
  have h2 : 0 < Real.exp (-z) := Real.exp_pos (-z)
  constructor <;> linarith

/-- Exact second-derivative bound `|tanh''(z)| = |2 * tanh(z) * (1 - tanh(z)^2)| ≤ 1` for all `z : ℝ`,
established via the explicit sum-of-squares polynomial factorizations
`1 ∓ 2 t (1 - t^2) = 2 (1 ± t) (t ∓ 1/2)^2 + (1/2) (1 ∓ t) ≥ 0` on `t ∈ [-1, 1]`. -/
lemma abs_tanh_second_deriv_le_one (z : ℝ) :
    |2 * Real.tanh z * (1 - (Real.tanh z) ^ 2)| ≤ 1 := by
  set t : ℝ := Real.tanh z
  have ht_abs : |t| ≤ 1 := (abs_tanh_lt_one_real z).le
  obtain ⟨ht_lo, ht_hi⟩ := abs_le.mp ht_abs
  have hsos_hi : 0 ≤ 1 - 2 * t * (1 - t ^ 2) := by
    have hid : 1 - 2 * t * (1 - t ^ 2) =
        2 * (1 + t) * (t - 1 / 2) ^ 2 + (1 / 2 : ℝ) * (1 - t) := by ring
    rw [hid]
    have h1 : 0 ≤ 1 + t := by linarith
    have h2 : 0 ≤ 1 - t := by linarith
    positivity
  have hsos_lo : 0 ≤ 1 + 2 * t * (1 - t ^ 2) := by
    have hid : 1 + 2 * t * (1 - t ^ 2) =
        2 * (1 - t) * (t + 1 / 2) ^ 2 + (1 / 2 : ℝ) * (1 + t) := by ring
    rw [hid]
    have h1 : 0 ≤ 1 + t := by linarith
    have h2 : 0 ≤ 1 - t := by linarith
    positivity
  rw [abs_le]
  constructor <;> linarith

/-- `tanh'(z) = 1 - tanh(z)^2` is globally `1`-Lipschitz on `ℝ`. -/
lemma tanh_deriv_one_lipschitz (z₁ z₂ : ℝ) :
    |(1 - (Real.tanh z₁) ^ 2) - (1 - (Real.tanh z₂) ^ 2)| ≤ |z₁ - z₂| := by
  let g : ℝ → ℝ := fun t => 1 - (Real.tanh t) ^ 2
  let g' : ℝ → ℝ := fun t => -(2 * Real.tanh t * (1 - (Real.tanh t) ^ 2))
  have hderiv : ∀ t ∈ (Set.univ : Set ℝ), HasDerivWithinAt g (g' t) Set.univ t := by
    intro t _
    have hsq : HasDerivAt (fun u : ℝ => (Real.tanh u) ^ 2)
        (2 * (Real.tanh t) ^ (2 - 1) * (1 - (Real.tanh t) ^ 2)) t :=
      (hasDerivAt_tanh_real t).pow 2
    have h1 : HasDerivAt (fun u : ℝ => 1 - (Real.tanh u) ^ 2)
        (0 - 2 * (Real.tanh t) ^ (2 - 1) * (1 - (Real.tanh t) ^ 2)) t :=
      (hasDerivAt_const t (1 : ℝ)).sub hsq
    have hsub : HasDerivAt g (g' t) t := h1.congr_deriv (by dsimp only [g']; ring)
    exact hsub.hasDerivWithinAt
  have hbound : ∀ t ∈ (Set.univ : Set ℝ), ‖g' t‖ ≤ (1 : ℝ) := by
    intro t _
    rw [Real.norm_eq_abs]
    dsimp only [g']
    rw [abs_neg]
    exact abs_tanh_second_deriv_le_one t
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hderiv hbound convex_univ (Set.mem_univ z₂) (Set.mem_univ z₁)
  simpa [g, Real.norm_eq_abs] using hmv

/-- **Sharp Scalar `tanh` Quadratic Symmetric-Split Bound (`tanh_second_diff_le_half_sq`)**:
For all `z_bar, δz : ℝ`:
`|(tanh(z_bar + δz) + tanh(z_bar - δz)) / 2 - tanh(z_bar)| ≤ (1 / 2) * δz^2`,
and for any two split offsets `δ₁, δ₂` in `[-r_max, r_max]` (`0 ≤ r_max`), the 1-step increment
satisfies `|Φ(δ₁) - Φ(δ₂)| ≤ r_max * |δ₁ - δ₂|`. -/
theorem tanh_second_diff_le_half_sq (z_bar δz : ℝ) :
    |(Real.tanh (z_bar + δz) + Real.tanh (z_bar - δz)) / 2 - Real.tanh z_bar| ≤
      (1 / 2 : ℝ) * δz ^ 2 := by
  let Φ : ℝ → ℝ := fun s => (Real.tanh (z_bar + s) + Real.tanh (z_bar - s)) / 2 - Real.tanh z_bar
  let Φ' : ℝ → ℝ := fun s =>
    ((1 - (Real.tanh (z_bar + s)) ^ 2) - (1 - (Real.tanh (z_bar - s)) ^ 2)) / 2
  have hΦ0 : Φ 0 = 0 := by
    dsimp [Φ]; simp
  have hΦ_deriv : ∀ s : ℝ, 0 ≤ s → HasDerivAt Φ (Φ' s) s := by
    intro s _
    have hplus : HasDerivAt (fun t : ℝ => Real.tanh (z_bar + t))
        (1 - (Real.tanh (z_bar + s)) ^ 2) s := by
      have h1 : HasDerivAt (fun t : ℝ => z_bar + t) 1 s :=
        ((hasDerivAt_const s z_bar).add (hasDerivAt_id s)).congr_deriv (by ring)
      exact ((hasDerivAt_tanh_real (z_bar + s)).comp s h1).congr_deriv (by ring)
    have hminus : HasDerivAt (fun t : ℝ => Real.tanh (z_bar - t))
        (-(1 - (Real.tanh (z_bar - s)) ^ 2)) s := by
      have h1 : HasDerivAt (fun t : ℝ => z_bar - t) (-1) s :=
        ((hasDerivAt_const s z_bar).sub (hasDerivAt_id s)).congr_deriv (by ring)
      exact ((hasDerivAt_tanh_real (z_bar - s)).comp s h1).congr_deriv (by ring)
    have hsum := ((hplus.add hminus).div_const (2 : ℝ)).sub (hasDerivAt_const s (Real.tanh z_bar))
    exact hsum.congr_deriv (by dsimp [Φ']; ring)
  have hΦ'_bound : ∀ s : ℝ, 0 ≤ s → |Φ' s| ≤ (1 : ℝ) * s := by
    intro s hs
    dsimp [Φ']
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have hlip := tanh_deriv_one_lipschitz (z_bar + s) (z_bar - s)
    have hdiff : (z_bar + s) - (z_bar - s) = 2 * s := by ring
    rw [hdiff, abs_of_nonneg (by linarith : 0 ≤ 2 * s)] at hlip
    linarith
  have hnonneg := abs_le_half_mul_sq_of_abs_deriv_le hΦ0 hΦ_deriv hΦ'_bound |δz| (abs_nonneg δz)
  have hΦ_even : Φ |δz| = Φ δz := by
    rcases le_or_gt 0 δz with hnn | hneg
    · rw [abs_of_nonneg hnn]
    · rw [abs_of_neg hneg]
      dsimp [Φ]
      have h1 : z_bar + -δz = z_bar - δz := by ring
      have h2 : z_bar - -δz = z_bar + δz := by ring
      rw [h1, h2, add_comm (Real.tanh (z_bar - δz)) (Real.tanh (z_bar + δz))]
  rw [hΦ_even, sq_abs] at hnonneg
  simpa [Φ] using hnonneg

lemma tanh_second_diff_step_lipschitz (z_bar δ₁ δ₂ r_max : ℝ)
    (hδ₁ : |δ₁| ≤ r_max) (hδ₂ : |δ₂| ≤ r_max) :
    |((Real.tanh (z_bar + δ₁) + Real.tanh (z_bar - δ₁)) / 2 - Real.tanh z_bar) -
        ((Real.tanh (z_bar + δ₂) + Real.tanh (z_bar - δ₂)) / 2 - Real.tanh z_bar)| ≤
      r_max * |δ₁ - δ₂| := by
  let Φ : ℝ → ℝ := fun s => (Real.tanh (z_bar + s) + Real.tanh (z_bar - s)) / 2 - Real.tanh z_bar
  let Φ' : ℝ → ℝ := fun s =>
    ((1 - (Real.tanh (z_bar + s)) ^ 2) - (1 - (Real.tanh (z_bar - s)) ^ 2)) / 2
  have hderiv : ∀ s ∈ Set.Icc (-r_max) r_max,
      HasDerivWithinAt Φ (Φ' s) (Set.Icc (-r_max) r_max) s := by
    intro s _
    have hplus : HasDerivAt (fun t : ℝ => Real.tanh (z_bar + t))
        (1 - (Real.tanh (z_bar + s)) ^ 2) s := by
      have h1 : HasDerivAt (fun t : ℝ => z_bar + t) 1 s :=
        ((hasDerivAt_const s z_bar).add (hasDerivAt_id s)).congr_deriv (by ring)
      exact ((hasDerivAt_tanh_real (z_bar + s)).comp s h1).congr_deriv (by ring)
    have hminus : HasDerivAt (fun t : ℝ => Real.tanh (z_bar - t))
        (-(1 - (Real.tanh (z_bar - s)) ^ 2)) s := by
      have h1 : HasDerivAt (fun t : ℝ => z_bar - t) (-1) s :=
        ((hasDerivAt_const s z_bar).sub (hasDerivAt_id s)).congr_deriv (by ring)
      exact ((hasDerivAt_tanh_real (z_bar - s)).comp s h1).congr_deriv (by ring)
    have hsum := ((hplus.add hminus).div_const (2 : ℝ)).sub (hasDerivAt_const s (Real.tanh z_bar))
    exact (hsum.congr_deriv (by dsimp [Φ']; ring)).hasDerivWithinAt
  have hbound : ∀ s ∈ Set.Icc (-r_max) r_max, ‖Φ' s‖ ≤ r_max := by
    intro s hs
    have hs_abs : |s| ≤ r_max := abs_le.mpr hs
    rw [Real.norm_eq_abs]
    dsimp [Φ']
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have hlip := tanh_deriv_one_lipschitz (z_bar + s) (z_bar - s)
    have hdiff : (z_bar + s) - (z_bar - s) = 2 * s := by ring
    rw [hdiff, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at hlip
    linarith
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hderiv hbound (convex_Icc (-r_max) r_max) (abs_le.mp hδ₂) (abs_le.mp hδ₁)
  simpa [Φ, Real.norm_eq_abs] using hmv

/-- **Theorem G3-B1 (`tanh_symmetric_split_coarse_interference_bound`)**:
Complete nonlinear cross-stage non-interference bound for `Real.tanh` under symmetric 2-copy
stage splitting `w₁ = w_bar + Δw`, `w₂ = w_bar - Δw`, `v₁ = (1/2) • v₀ + Δv`, `v₂ = (1/2) • v₀ - Δv`
with `⟨u_coarse, Δv⟩ = 0`:
1. Exact quadratic functional bound:
   `|⟨u_coarse, tanh(⟨w₁, x⟩) • v₁ + tanh(⟨w₂, x⟩) • v₂ - tanh(⟨w_bar, x⟩) • v₀⟩|`
   `≤ (1 / 2) * |⟨u_coarse, v₀⟩| * ‖Δw‖^2 * ‖x‖^2 ≤ (1 / 2) * ‖u_coarse‖ * ‖v₀‖ * ‖Δw‖^2 * ‖x‖^2`;
2. 1-step SGD split-update bound: for `Δw' = Δw - η • g_Δw` (`0 ≤ η`, `‖Δw‖ ≤ r_split`,
   `‖Δw'‖ ≤ r_split`, `‖g_Δw‖ ≤ G_Δ`, `‖x‖ ≤ R_x`), the 1-step coarse projection shift is bounded
   by `η * (|⟨u_coarse, v₀⟩| * r_split * G_Δ * R_x^2)`. -/
theorem tanh_symmetric_split_coarse_interference_bound
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (w_bar Δw x : W) (u_coarse v₀ Δv : V)
    (horth : inner ℝ u_coarse Δv = 0) :
    let v₁ := (1 / 2 : ℝ) • v₀ + Δv
    let v₂ := (1 / 2 : ℝ) • v₀ - Δv
    let Δf_coarse := fun dw : W =>
      inner ℝ u_coarse
        (Real.tanh (inner ℝ (w_bar + dw) x) • v₁ +
          Real.tanh (inner ℝ (w_bar - dw) x) • v₂ -
          Real.tanh (inner ℝ w_bar x) • v₀)
    (|Δf_coarse Δw| ≤ (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ ^ 2 * ‖x‖ ^ 2 ∧
      |Δf_coarse Δw| ≤ (1 / 2 : ℝ) * ‖u_coarse‖ * ‖v₀‖ * ‖Δw‖ ^ 2 * ‖x‖ ^ 2) ∧
    (∀ (g_Δw : W) {η r_split G_Δ R_x : ℝ},
      0 ≤ η → 0 ≤ r_split → 0 ≤ R_x →
      ‖Δw‖ ≤ r_split → ‖Δw - η • g_Δw‖ ≤ r_split →
      ‖g_Δw‖ ≤ G_Δ → ‖x‖ ≤ R_x →
      |Δf_coarse (Δw - η • g_Δw) - Δf_coarse Δw| ≤
        η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2)) := by
  intro v₁ v₂ Δf_coarse
  have hid : ∀ dw : W,
      Δf_coarse dw =
        inner ℝ u_coarse v₀ *
          ((Real.tanh (inner ℝ w_bar x + inner ℝ dw x) +
              Real.tanh (inner ℝ w_bar x - inner ℝ dw x)) / 2 -
            Real.tanh (inner ℝ w_bar x)) :=
    fun dw => symmetric_split_coarse_projection_perturbation_eq Real.tanh w_bar dw x
      u_coarse v₀ Δv horth
  have hcs_wx : |inner ℝ Δw x| ≤ ‖Δw‖ * ‖x‖ := abs_real_inner_le_norm Δw x
  have hsq_wx : (inner ℝ Δw x) ^ 2 ≤ ‖Δw‖ ^ 2 * ‖x‖ ^ 2 := by
    have h1 : |inner ℝ Δw x| ^ 2 ≤ (‖Δw‖ * ‖x‖) ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg _) hcs_wx 2
    rwa [sq_abs, mul_pow] at h1
  have hquad := tanh_second_diff_le_half_sq (inner ℝ w_bar x) (inner ℝ Δw x)
  have hb1 : |Δf_coarse Δw| ≤ (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ ^ 2 * ‖x‖ ^ 2 := by
    rw [hid Δw, abs_mul]
    calc |inner ℝ u_coarse v₀| *
          |(Real.tanh (inner ℝ w_bar x + inner ℝ Δw x) +
              Real.tanh (inner ℝ w_bar x - inner ℝ Δw x)) / 2 -
            Real.tanh (inner ℝ w_bar x)|
        ≤ |inner ℝ u_coarse v₀| * ((1 / 2 : ℝ) * (inner ℝ Δw x) ^ 2) :=
          mul_le_mul_of_nonneg_left hquad (abs_nonneg _)
      _ ≤ |inner ℝ u_coarse v₀| * ((1 / 2 : ℝ) * (‖Δw‖ ^ 2 * ‖x‖ ^ 2)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsq_wx (by norm_num)) (abs_nonneg _)
      _ = (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ ^ 2 * ‖x‖ ^ 2 := by ring
  have hb2 : |Δf_coarse Δw| ≤ (1 / 2 : ℝ) * ‖u_coarse‖ * ‖v₀‖ * ‖Δw‖ ^ 2 * ‖x‖ ^ 2 := by
    have hcs_uv : |inner ℝ u_coarse v₀| ≤ ‖u_coarse‖ * ‖v₀‖ :=
      abs_real_inner_le_norm u_coarse v₀
    calc |Δf_coarse Δw|
        ≤ (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ ^ 2 * ‖x‖ ^ 2 := hb1
      _ = ((1 / 2 : ℝ) * ‖Δw‖ ^ 2 * ‖x‖ ^ 2) * |inner ℝ u_coarse v₀| := by ring
      _ ≤ ((1 / 2 : ℝ) * ‖Δw‖ ^ 2 * ‖x‖ ^ 2) * (‖u_coarse‖ * ‖v₀‖) :=
          mul_le_mul_of_nonneg_left hcs_uv (by positivity)
      _ = (1 / 2 : ℝ) * ‖u_coarse‖ * ‖v₀‖ * ‖Δw‖ ^ 2 * ‖x‖ ^ 2 := by ring
  refine ⟨⟨hb1, hb2⟩, ?_⟩
  intro g_Δw η r_split G_Δ R_x hη hr_split hR_x hdw1 hdw2 hg hx
  have hG_nn : 0 ≤ G_Δ := le_trans (norm_nonneg g_Δw) hg
  rw [hid (Δw - η • g_Δw), hid Δw, ← mul_sub, abs_mul]
  set r_max : ℝ := r_split * R_x
  have hδ1 : |inner ℝ (Δw - η • g_Δw) x| ≤ r_max :=
    (abs_real_inner_le_norm _ x).trans (mul_le_mul hdw2 hx (norm_nonneg x) hr_split)
  have hδ2 : |inner ℝ Δw x| ≤ r_max :=
    (abs_real_inner_le_norm _ x).trans (mul_le_mul hdw1 hx (norm_nonneg x) hr_split)
  have hstep_lip := tanh_second_diff_step_lipschitz (inner ℝ w_bar x)
    (inner ℝ (Δw - η • g_Δw) x) (inner ℝ Δw x) r_max hδ1 hδ2
  have hdiff_inner :
      |inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x| ≤ η * (G_Δ * R_x) := by
    have heq : inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x = -(η * inner ℝ g_Δw x) := by
      rw [inner_sub_left, real_inner_smul_left]; ring
    rw [heq, abs_neg, abs_mul, abs_of_nonneg hη]
    exact mul_le_mul_of_nonneg_left
      ((abs_real_inner_le_norm g_Δw x).trans (mul_le_mul hg hx (norm_nonneg x) hG_nn)) hη
  have hr_max_nn : 0 ≤ r_max := mul_nonneg hr_split hR_x
  calc |inner ℝ u_coarse v₀| *
        |((Real.tanh (inner ℝ w_bar x + inner ℝ (Δw - η • g_Δw) x) +
            Real.tanh (inner ℝ w_bar x - inner ℝ (Δw - η • g_Δw) x)) / 2 -
          Real.tanh (inner ℝ w_bar x)) -
          ((Real.tanh (inner ℝ w_bar x + inner ℝ Δw x) +
            Real.tanh (inner ℝ w_bar x - inner ℝ Δw x)) / 2 -
          Real.tanh (inner ℝ w_bar x))|
      ≤ |inner ℝ u_coarse v₀| * (r_max * |inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x|) :=
        mul_le_mul_of_nonneg_left hstep_lip (abs_nonneg _)
    _ ≤ |inner ℝ u_coarse v₀| * (r_max * (η * (G_Δ * R_x))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdiff_inner hr_max_nn) (abs_nonneg _)
    _ = η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) := by
        dsimp [r_max]; ring

/-! ### Part 3B: Concrete `ReLU` Exact Kink-Slab Dichotomy & Zero-Outside-Slab Interference Bound -/

/-- **Exact Closed-Form `ReLU` Symmetric-Split Formula (`relu_second_diff_exact_formula`)**:
For all `z_bar, δz : ℝ`,
`(relu(z_bar + δz) + relu(z_bar - δz)) / 2 - relu(z_bar) = (1 / 2) * relu(|δz| - |z_bar|)`:
- **Identically `0`** whenever `|δz| ≤ |z_bar|` (outside the kink slab);
- **Exactly `(|δz| - |z_bar|) / 2 ∈ (0, |δz| / 2]`** whenever `|z_bar| < |δz|` (inside the kink slab). -/
theorem relu_second_diff_exact_formula (z_bar δz : ℝ) :
    ((relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar =
      (1 / 2 : ℝ) * relu (|δz| - |z_bar|)) ∧
    (|δz| ≤ |z_bar| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar = 0) ∧
    (|z_bar| < |δz| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar =
        (|δz| - |z_bar|) / 2) ∧
    |(relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar| ≤
      (1 / 2 : ℝ) * |δz| * (if |z_bar| < |δz| then 1 else 0) := by
  have hexact :
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar =
        (1 / 2 : ℝ) * relu (|δz| - |z_bar|) := by
    unfold relu
    rcases le_or_gt 0 z_bar with hz | hz <;> rcases le_or_gt 0 δz with hd | hd
    · rw [abs_of_nonneg hd, abs_of_nonneg hz, max_eq_left (by linarith : 0 ≤ z_bar + δz),
        max_eq_left hz]
      by_cases hcmp : δz ≤ z_bar
      · rw [max_eq_left (by linarith : 0 ≤ z_bar - δz),
          max_eq_right (by linarith : δz - z_bar ≤ 0)]
        ring
      · rw [max_eq_right (by linarith : z_bar - δz ≤ 0),
          max_eq_left (by linarith : 0 ≤ δz - z_bar)]
        ring
    · rw [abs_of_neg hd, abs_of_nonneg hz, max_eq_left (by linarith : 0 ≤ z_bar - δz),
        max_eq_left hz]
      by_cases hcmp : -δz ≤ z_bar
      · rw [max_eq_left (by linarith : 0 ≤ z_bar + δz),
          max_eq_right (by linarith : -δz - z_bar ≤ 0)]
        ring
      · rw [max_eq_right (by linarith : z_bar + δz ≤ 0),
          max_eq_left (by linarith : 0 ≤ -δz - z_bar)]
        ring
    · rw [abs_of_nonneg hd, abs_of_neg hz, max_eq_right (by linarith : z_bar - δz ≤ 0),
        max_eq_right hz.le]
      by_cases hcmp : δz ≤ -z_bar
      · rw [max_eq_right (by linarith : z_bar + δz ≤ 0),
          max_eq_right (by linarith : δz - -z_bar ≤ 0)]
        ring
      · rw [max_eq_left (by linarith : 0 ≤ z_bar + δz),
          max_eq_left (by linarith : 0 ≤ δz - -z_bar)]
        ring
    · rw [abs_of_neg hd, abs_of_neg hz, max_eq_right (by linarith : z_bar + δz ≤ 0),
        max_eq_right hz.le]
      by_cases hcmp : -δz ≤ -z_bar
      · rw [max_eq_right (by linarith : z_bar - δz ≤ 0),
          max_eq_right (by linarith : -δz - -z_bar ≤ 0)]
        ring
      · rw [max_eq_left (by linarith : 0 ≤ z_bar - δz),
          max_eq_left (by linarith : 0 ≤ -δz - -z_bar)]
        ring
  have hout : |δz| ≤ |z_bar| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar = 0 := by
    intro hle
    rw [hexact]
    unfold relu
    rw [max_eq_right (by linarith : |δz| - |z_bar| ≤ 0), mul_zero]
  have hin : |z_bar| < |δz| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar = (|δz| - |z_bar|) / 2 := by
    intro hlt
    rw [hexact]
    unfold relu
    rw [max_eq_left (by linarith : 0 ≤ |δz| - |z_bar|)]
    ring
  refine ⟨hexact, hout, hin, ?_⟩
  by_cases hlt : |z_bar| < |δz|
  · simp only [hlt, ↓reduceIte, mul_one]
    rw [hin hlt, abs_of_nonneg (by linarith)]
    have hz_nn : 0 ≤ |z_bar| := abs_nonneg z_bar
    linarith
  · simp only [hlt, ↓reduceIte, mul_zero]
    rw [hout (not_lt.mp hlt), abs_zero]

lemma relu_one_lipschitz (a b : ℝ) : |relu a - relu b| ≤ |a - b| := by
  unfold relu
  rcases le_or_gt 0 a with ha | ha <;> rcases le_or_gt 0 b with hb | hb
  · rw [max_eq_left ha, max_eq_left hb]
  · rw [max_eq_left ha, max_eq_right hb.le, sub_zero, abs_of_nonneg ha,
      abs_of_nonneg (by linarith)]
    linarith
  · rw [max_eq_right ha.le, max_eq_left hb, zero_sub, abs_neg, abs_of_nonneg hb,
      abs_of_nonpos (by linarith)]
    linarith
  · rw [max_eq_right ha.le, max_eq_right hb.le, sub_self, abs_zero]
    exact abs_nonneg _

lemma relu_second_diff_step_slab_bound (z_bar δ₁ δ₂ r_max : ℝ)
    (hδ₁ : |δ₁| ≤ r_max) (hδ₂ : |δ₂| ≤ r_max) :
    |((relu (z_bar + δ₁) + relu (z_bar - δ₁)) / 2 - relu z_bar) -
        ((relu (z_bar + δ₂) + relu (z_bar - δ₂)) / 2 - relu z_bar)| ≤
      (1 / 2 : ℝ) * |δ₁ - δ₂| * (if |z_bar| < r_max then 1 else 0) := by
  by_cases hslab : |z_bar| < r_max
  · simp only [hslab, ↓reduceIte, mul_one]
    rw [(relu_second_diff_exact_formula z_bar δ₁).1,
      (relu_second_diff_exact_formula z_bar δ₂).1, ← mul_sub, abs_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    calc |relu (|δ₁| - |z_bar|) - relu (|δ₂| - |z_bar|)|
        ≤ |(|δ₁| - |z_bar|) - (|δ₂| - |z_bar|)| := relu_one_lipschitz _ _
      _ = |(|δ₁| - |δ₂|)| := by ring_nf
      _ ≤ |δ₁ - δ₂| := abs_abs_sub_abs_le_abs_sub δ₁ δ₂
  · simp only [hslab, ↓reduceIte, mul_zero]
    have hge : r_max ≤ |z_bar| := not_lt.mp hslab
    rw [(relu_second_diff_exact_formula z_bar δ₁).2.1 (hδ₁.trans hge),
      (relu_second_diff_exact_formula z_bar δ₂).2.1 (hδ₂.trans hge), sub_self, abs_zero]

/-- **Theorem G3-B2 (`relu_symmetric_split_coarse_interference_bound`)**:
Complete nonlinear cross-stage non-interference theorem for `ReLU` under symmetric 2-copy stage
splitting `w₁ = w_bar + Δw`, `w₂ = w_bar - Δw`, `v₁ = (1/2) • v₀ + Δv`, `v₂ = (1/2) • v₀ - Δv`
with `⟨u_coarse, Δv⟩ = 0`:
1. **Identically zero outside the kink slab**: whenever `|⟨Δw, x⟩| ≤ |⟨w_bar, x⟩|`,
   `Δf_coarse(Δw, x) = 0`;
2. **Exact inside-slab bound**: for all `x`,
   `|Δf_coarse(Δw, x)| ≤ (1 / 2) * |⟨u_coarse, v₀⟩| * ‖Δw‖ * ‖x‖ * 1{|⟨w_bar, x⟩| < |⟨Δw, x⟩|}`;
3. **1-step SGD split-update slab bound**: for `Δw' = Δw - η • g_Δw` (`0 ≤ η`,
   `‖Δw‖, ‖Δw'‖ ≤ r_split`, `‖g_Δw‖ ≤ G_Δ`, `‖x‖ ≤ R_x`),
   `|Δf_coarse(Δw', x) - Δf_coarse(Δw, x)| ≤ η * ((1 / 2) * |⟨u_coarse, v₀⟩| * G_Δ * R_x * 1{|⟨w_bar, x⟩| < r_split * R_x})`
   (which vanishes identically whenever `r_split * R_x ≤ |⟨w_bar, x⟩|`). -/
theorem relu_symmetric_split_coarse_interference_bound
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (w_bar Δw x : W) (u_coarse v₀ Δv : V)
    (horth : inner ℝ u_coarse Δv = 0) :
    let v₁ := (1 / 2 : ℝ) • v₀ + Δv
    let v₂ := (1 / 2 : ℝ) • v₀ - Δv
    let Δf_coarse := fun dw : W =>
      inner ℝ u_coarse
        (relu (inner ℝ (w_bar + dw) x) • v₁ +
          relu (inner ℝ (w_bar - dw) x) • v₂ -
          relu (inner ℝ w_bar x) • v₀)
    (|inner ℝ Δw x| ≤ |inner ℝ w_bar x| → Δf_coarse Δw = 0) ∧
    (|Δf_coarse Δw| ≤
      (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ * ‖x‖ *
        (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0)) ∧
    (∀ (g_Δw : W) {η r_split G_Δ R_x : ℝ},
      0 ≤ η → 0 ≤ r_split → 0 ≤ R_x →
      ‖Δw‖ ≤ r_split → ‖Δw - η • g_Δw‖ ≤ r_split →
      ‖g_Δw‖ ≤ G_Δ → ‖x‖ ≤ R_x →
      |Δf_coarse (Δw - η • g_Δw) - Δf_coarse Δw| ≤
        η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
          (if |inner ℝ w_bar x| < r_split * R_x then 1 else 0))) := by
  intro v₁ v₂ Δf_coarse
  have hid : ∀ dw : W,
      Δf_coarse dw =
        inner ℝ u_coarse v₀ *
          ((relu (inner ℝ w_bar x + inner ℝ dw x) +
              relu (inner ℝ w_bar x - inner ℝ dw x)) / 2 -
            relu (inner ℝ w_bar x)) :=
    fun dw => symmetric_split_coarse_projection_perturbation_eq relu w_bar dw x
      u_coarse v₀ Δv horth
  obtain ⟨_, hout, _, hind_le⟩ :=
    relu_second_diff_exact_formula (inner ℝ w_bar x) (inner ℝ Δw x)
  refine ⟨fun hle => by rw [hid Δw, hout hle, mul_zero], ?_, ?_⟩
  · rw [hid Δw, abs_mul]
    have hcs : |inner ℝ Δw x| ≤ ‖Δw‖ * ‖x‖ := abs_real_inner_le_norm Δw x
    have hind_nn : (0 : ℝ) ≤ if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0 := by
      split_ifs <;> norm_num
    calc |inner ℝ u_coarse v₀| *
          |(relu (inner ℝ w_bar x + inner ℝ Δw x) +
              relu (inner ℝ w_bar x - inner ℝ Δw x)) / 2 -
            relu (inner ℝ w_bar x)|
        ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * |inner ℝ Δw x| *
              (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0)) :=
          mul_le_mul_of_nonneg_left hind_le (abs_nonneg _)
      _ ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * (‖Δw‖ * ‖x‖) *
              (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0)) := by
          apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hcs (by norm_num)) hind_nn
      _ = (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ * ‖x‖ *
            (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0) := by ring
  · intro g_Δw η r_split G_Δ R_x hη hr_split _hR_x hdw1 hdw2 hg hx
    have hG_nn : 0 ≤ G_Δ := le_trans (norm_nonneg g_Δw) hg
    rw [hid (Δw - η • g_Δw), hid Δw, ← mul_sub, abs_mul]
    set r_max : ℝ := r_split * R_x
    have hδ1 : |inner ℝ (Δw - η • g_Δw) x| ≤ r_max :=
      (abs_real_inner_le_norm _ x).trans (mul_le_mul hdw2 hx (norm_nonneg x) hr_split)
    have hδ2 : |inner ℝ Δw x| ≤ r_max :=
      (abs_real_inner_le_norm _ x).trans (mul_le_mul hdw1 hx (norm_nonneg x) hr_split)
    have hstep_slab := relu_second_diff_step_slab_bound (inner ℝ w_bar x)
      (inner ℝ (Δw - η • g_Δw) x) (inner ℝ Δw x) r_max hδ1 hδ2
    have hdiff_inner :
        |inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x| ≤ η * (G_Δ * R_x) := by
      have heq : inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x = -(η * inner ℝ g_Δw x) := by
        rw [inner_sub_left, real_inner_smul_left]; ring
      rw [heq, abs_neg, abs_mul, abs_of_nonneg hη]
      exact mul_le_mul_of_nonneg_left
        ((abs_real_inner_le_norm g_Δw x).trans (mul_le_mul hg hx (norm_nonneg x) hG_nn)) hη
    have hind_nn : (0 : ℝ) ≤ if |inner ℝ w_bar x| < r_max then 1 else 0 := by
      split_ifs <;> norm_num
    calc |inner ℝ u_coarse v₀| *
          |((relu (inner ℝ w_bar x + inner ℝ (Δw - η • g_Δw) x) +
              relu (inner ℝ w_bar x - inner ℝ (Δw - η • g_Δw) x)) / 2 -
            relu (inner ℝ w_bar x)) -
            ((relu (inner ℝ w_bar x + inner ℝ Δw x) +
              relu (inner ℝ w_bar x - inner ℝ Δw x)) / 2 -
            relu (inner ℝ w_bar x))|
        ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * |inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x| *
              (if |inner ℝ w_bar x| < r_max then 1 else 0)) :=
          mul_le_mul_of_nonneg_left hstep_slab (abs_nonneg _)
      _ ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * (η * (G_Δ * R_x)) *
              (if |inner ℝ w_bar x| < r_max then 1 else 0)) := by
          apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
          exact mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hdiff_inner (by norm_num)) hind_nn
      _ = η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
            (if |inner ℝ w_bar x| < r_split * R_x then 1 else 0)) := by
          dsimp [r_max]; ring

/-! ### Part 3C: Direct Connection to `κ_ret`, `hrepair`, `hm_ret`, & `ce_notch_retention_uniform` -/

/-- Concrete microscopic cross-stage interference rate `κ_ret` for `VanillaActivation` (`relu` or `tanh`)
over an `n_pool`-point evaluation pool `{X u}` (`‖X u‖ ≤ R_x`) under symmetric 2-copy splitting
inside split tube `‖Δw t‖ ≤ r_split` with split gradient bound `‖g_Δw t‖ ≤ G_Δ`. -/
def concreteCrossStageKappaRet
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {n_pool : ℕ} (act : VanillaActivation)
    (w_bar : W) (X : Fin n_pool → W)
    (c_uv r_split G_Δ R_x : ℝ) : ℝ :=
  match act with
  | .tanh => |c_uv| * r_split * G_Δ * R_x ^ 2
  | .relu =>
      (1 / 2 : ℝ) * |c_uv| * G_Δ * R_x *
        (((Finset.univ.filter (fun u : Fin n_pool =>
            |inner ℝ w_bar (X u)| < r_split * R_x)).card : ℝ) / (n_pool : ℝ))

/-- **Theorem G3-B3 (`nonlinear_cross_stage_retention_discharge`, Discharging `κ_ret`, `hrepair`, & `hm_ret`)**:
Connects the exact nonlinear symmetric-split cross-stage interference bounds for `VanillaActivation`
(`.tanh` and `.relu`) directly to 1-step coarse margin evolution and `ce_notch_retention_uniform`:
for any finite evaluation pool `X : Fin n_pool → W` (`1 ≤ n_pool`, `‖X u‖ ≤ R_x`), symmetric split
trajectory `Δw : ℕ → W` (`Δw (t + 1) = Δw t - η • g_Δw t`, `‖Δw t‖ ≤ r_split`, `‖g_Δw t‖ ≤ G_Δ`),
and coarse margin trajectory `m_coarse t = m_self t + (1 / n_pool) * ∑ u, Δf_coarse (Δw t, X u)`
whose unperturbed coarse mode satisfies self-repair
`m_self t + η * g_self * (1 - ceProb (m_coarse t)) ≤ m_self (t + 1)`:
1. `0 ≤ concreteCrossStageKappaRet act w_bar X ⟨u_coarse, v₀⟩ r_split G_Δ R_x`;
2. Every step `t ≥ t_star` satisfies `hm_ret`:
   `m_coarse t + η * (g_self * (1 - ceProb (m_coarse t)) - κ_ret) ≤ m_coarse (t + 1)`;
3. Whenever `κ_ret ≤ g_self * (1 - ceProb M_buf)` (`hrepair`) and `η * κ_ret < M_buf ≤ M₀ ≤ m_coarse t_star`,
   `ce_notch_retention_uniform` guarantees `0 < M_buf - η * κ_ret` and
   `M_buf - η * κ_ret ≤ m_coarse (t_star + r)` with
   `1 - ceProb (m_coarse (t_star + r)) ≤ exp (-(M_buf - η * κ_ret))` for all `r : ℕ`. -/
theorem nonlinear_cross_stage_retention_discharge
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {n_pool t_star : ℕ} (hn_pool : 1 ≤ n_pool)
    (act : VanillaActivation)
    (w_bar : W) (X : Fin n_pool → W)
    (u_coarse v₀ Δv : V) (horth : inner ℝ u_coarse Δv = 0)
    (Δw g_Δw : ℕ → W) (m_self : ℕ → ℝ)
    {η r_split G_Δ R_x g_self M₀ M_buf : ℝ}
    (hη : 0 < η) (hr_split : 0 ≤ r_split) (hG_Δ : 0 ≤ G_Δ) (hR_x : 0 ≤ R_x)
    (hg_self : 0 < g_self)
    (hX : ∀ u : Fin n_pool, ‖X u‖ ≤ R_x)
    (hΔw_step : ∀ t : ℕ, t_star ≤ t → Δw (t + 1) = Δw t - η • g_Δw t)
    (hΔw_tube : ∀ t : ℕ, t_star ≤ t → ‖Δw t‖ ≤ r_split)
    (hg_bdd : ∀ t : ℕ, t_star ≤ t → ‖g_Δw t‖ ≤ G_Δ)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair :
      concreteCrossStageKappaRet act w_bar X (inner ℝ u_coarse v₀) r_split G_Δ R_x ≤
        g_self * (1 - ceProb M_buf))
    (hbuf :
      η * concreteCrossStageKappaRet act w_bar X (inner ℝ u_coarse v₀) r_split G_Δ R_x < M_buf) :
    let v₁ := (1 / 2 : ℝ) • v₀ + Δv
    let v₂ := (1 / 2 : ℝ) • v₀ - Δv
    let Δf_coarse : W → W → ℝ := fun dw x =>
      inner ℝ u_coarse
        (act.eval (inner ℝ (w_bar + dw) x) • v₁ +
          act.eval (inner ℝ (w_bar - dw) x) • v₂ -
          act.eval (inner ℝ w_bar x) • v₀)
    let m_coarse : ℕ → ℝ := fun t =>
      m_self t + (∑ u : Fin n_pool, Δf_coarse (Δw t) (X u)) / (n_pool : ℝ)
    let κ_ret : ℝ :=
      concreteCrossStageKappaRet act w_bar X (inner ℝ u_coarse v₀) r_split G_Δ R_x
    (M₀ ≤ m_coarse t_star →
      (∀ t : ℕ, t_star ≤ t →
        m_self t + η * (g_self * (1 - ceProb (m_coarse t))) ≤ m_self (t + 1)) →
      0 ≤ κ_ret ∧
      (∀ t : ℕ, t_star ≤ t →
        m_coarse t + η * (g_self * (1 - ceProb (m_coarse t)) - κ_ret) ≤ m_coarse (t + 1)) ∧
      0 < M_buf - η * κ_ret ∧
      (∀ r : ℕ,
        M_buf - η * κ_ret ≤ m_coarse (t_star + r) ∧
        1 - ceProb (m_coarse (t_star + r)) ≤ Real.exp (-(M_buf - η * κ_ret)))) := by
  intro v₁ v₂ Δf_coarse m_coarse κ_ret hinit hself_step
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn_pool)
  have hκ_nn : 0 ≤ κ_ret := by
    dsimp [κ_ret, concreteCrossStageKappaRet]
    cases act with
    | tanh => positivity
    | relu => positivity
  have hinterf_avg : ∀ t : ℕ, t_star ≤ t →
      |((∑ u : Fin n_pool, Δf_coarse (Δw (t + 1)) (X u)) / (n_pool : ℝ)) -
          ((∑ u : Fin n_pool, Δf_coarse (Δw t) (X u)) / (n_pool : ℝ))| ≤
        η * κ_ret := by
    intro t ht
    rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos hn_pos]
    have htri :
        |∑ u : Fin n_pool, (Δf_coarse (Δw (t + 1)) (X u) - Δf_coarse (Δw t) (X u))| ≤
          ∑ u : Fin n_pool, |Δf_coarse (Δw (t + 1)) (X u) - Δf_coarse (Δw t) (X u)| :=
      Finset.abs_sum_le_sum_abs _ _
    have hdw_eq := hΔw_step t ht
    have hdw_curr := hΔw_tube t ht
    have hdw_next : ‖Δw t - η • g_Δw t‖ ≤ r_split := by
      rw [← hdw_eq]
      exact hΔw_tube (t + 1) (Nat.le_succ_of_le ht)
    rw [div_le_iff₀ hn_pos]
    refine (div_le_iff₀ hn_pos).mp ?_
    rw [div_le_iff₀ hn_pos]
    refine htri.trans ?_
    cases act with
    | tanh =>
      dsimp [κ_ret, concreteCrossStageKappaRet, Δf_coarse, VanillaActivation.eval]
      calc ∑ u : Fin n_pool,
            |inner ℝ u_coarse
                (Real.tanh (inner ℝ (w_bar + Δw (t + 1)) (X u)) • v₁ +
                  Real.tanh (inner ℝ (w_bar - Δw (t + 1)) (X u)) • v₂ -
                  Real.tanh (inner ℝ w_bar (X u)) • v₀) -
              inner ℝ u_coarse
                (Real.tanh (inner ℝ (w_bar + Δw t) (X u)) • v₁ +
                  Real.tanh (inner ℝ (w_bar - Δw t) (X u)) • v₂ -
                  Real.tanh (inner ℝ w_bar (X u)) • v₀)|
          ≤ ∑ _u : Fin n_pool, η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) := by
            refine Finset.sum_le_sum fun u _ => ?_
            rw [hdw_eq]
            exact (tanh_symmetric_split_coarse_interference_bound
              w_bar (Δw t) (X u) u_coarse v₀ Δv horth).2
              (g_Δw t) hη.le hr_split hR_x hdw_curr hdw_next (hg_bdd t ht) (hX u)
        _ = η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) * (n_pool : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            ring
    | relu =>
      dsimp [κ_ret, concreteCrossStageKappaRet, Δf_coarse, VanillaActivation.eval]
      have hsum_ind :
          (∑ u : Fin n_pool,
            (if |inner ℝ w_bar (X u)| < r_split * R_x then (1 : ℝ) else 0)) =
            ((Finset.univ.filter (fun u : Fin n_pool =>
              |inner ℝ w_bar (X u)| < r_split * R_x)).card : ℝ) := by
        simp [Finset.sum_boole]
      calc ∑ u : Fin n_pool,
            |inner ℝ u_coarse
                (relu (inner ℝ (w_bar + Δw (t + 1)) (X u)) • v₁ +
                  relu (inner ℝ (w_bar - Δw (t + 1)) (X u)) • v₂ -
                  relu (inner ℝ w_bar (X u)) • v₀) -
              inner ℝ u_coarse
                (relu (inner ℝ (w_bar + Δw t) (X u)) • v₁ +
                  relu (inner ℝ (w_bar - Δw t) (X u)) • v₂ -
                  relu (inner ℝ w_bar (X u)) • v₀)|
          ≤ ∑ u : Fin n_pool,
              η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
                (if |inner ℝ w_bar (X u)| < r_split * R_x then 1 else 0)) := by
            refine Finset.sum_le_sum fun u _ => ?_
            rw [hdw_eq]
            exact (relu_symmetric_split_coarse_interference_bound
              w_bar (Δw t) (X u) u_coarse v₀ Δv horth).2.2
              (g_Δw t) hη.le hr_split hR_x hdw_curr hdw_next (hg_bdd t ht) (hX u)
        _ = η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x) *
              ∑ u : Fin n_pool,
                (if |inner ℝ w_bar (X u)| < r_split * R_x then (1 : ℝ) else 0) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun u _ => by ring
        _ = η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
              (((Finset.univ.filter (fun u : Fin n_pool =>
                |inner ℝ w_bar (X u)| < r_split * R_x)).card : ℝ) / (n_pool : ℝ))) *
              (n_pool : ℝ) := by
            rw [hsum_ind]
            field_simp [hn_pos.ne']
  have hm_step : ∀ t : ℕ, t_star ≤ t →
      m_coarse t + η * (g_self * (1 - ceProb (m_coarse t)) - κ_ret) ≤ m_coarse (t + 1) := by
    intro t ht
    have hself := hself_step t ht
    have hinterf := (abs_le.mp (hinterf_avg t ht)).1
    dsimp [m_coarse] at hself ⊢
    linarith
  have hret := ce_notch_retention_uniform hη hg_self hκ_nn hM_buf_le hrepair hbuf hinit hm_step
  exact ⟨hκ_nn, hm_step, hret.1, hret.2⟩

end
end
end Paper.Ch5Bridge5C
