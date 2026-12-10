module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.Bootstrap.SignalAndVariance
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.3) — Time-Integrated CE-Bihari, ReLU Kink Bootstrap, and Euclidean Grid `ε`-Net Bernstein Bound

Sections 7–9 of Bridge 5A: time-integrated CE-Bihari–LaSalle theorem, stage-local
ReLU kink bootstrap, explicit Euclidean grid `ε`-net covering, and Bernstein union inversion.
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 7: Time-Integrated CE-Bihari–LaSalle Theorem -/

/-- Time-varying scalar upper envelope `M̄(0) = ρ0`, `M̄(τ+1) = M̄(τ) + c(τ) * M̄(τ)^L`. -/
def bihariEnvelopeSeq (L : ℕ) (c : ℕ → ℝ) (ρ0 : ℝ) : ℕ → ℝ
  | 0 => ρ0
  | τ + 1 => bihariEnvelopeSeq L c ρ0 τ + c τ * (bihariEnvelopeSeq L c ρ0 τ) ^ L

lemma bihariEnvelopeSeq_ge_init {L : ℕ} {c : ℕ → ℝ} {ρ0 : ℝ}
    (hc : ∀ τ, 0 ≤ c τ) (hρ : 0 < ρ0) :
    ∀ t, ρ0 ≤ bihariEnvelopeSeq L c ρ0 t := by
  intro t
  induction t with
  | zero => exact le_rfl
  | succ t ih =>
    have hpos : 0 ≤ bihariEnvelopeSeq L c ρ0 t := le_trans hρ.le ih
    have hterm : 0 ≤ c t * (bihariEnvelopeSeq L c ρ0 t) ^ L :=
      mul_nonneg (hc t) (pow_nonneg hpos L)
    dsimp [bihariEnvelopeSeq]
    linarith

lemma sequence_le_bihariEnvelopeSeq {L : ℕ} {c : ℕ → ℝ} {ρ0 : ℝ}
    (hc : ∀ τ, 0 ≤ c τ) (M : ℕ → ℝ) (hM0 : 0 ≤ M 0 ∧ M 0 ≤ ρ0)
    (hstep : ∀ τ, 0 ≤ M (τ + 1) ∧ M (τ + 1) ≤ M τ + c τ * (M τ) ^ L) :
    ∀ t, M t ≤ bihariEnvelopeSeq L c ρ0 t := by
  intro t
  induction t with
  | zero => exact hM0.2
  | succ t ih =>
    have hMt_nn : 0 ≤ M t := by
      cases t with
      | zero => exact hM0.1
      | succ k => exact (hstep k).1
    have hpow : (M t) ^ L ≤ (bihariEnvelopeSeq L c ρ0 t) ^ L :=
      pow_le_pow_left₀ hMt_nn ih L
    have hmul : c t * (M t) ^ L ≤ c t * (bihariEnvelopeSeq L c ρ0 t) ^ L :=
      mul_le_mul_of_nonneg_left hpow (hc t)
    have hst := (hstep t).2
    dsimp [bihariEnvelopeSeq]
    linarith

/-- Time-integrated CE-Bihari–LaSalle bound (`L = 1` linear-growth exponential-sum companion):
`r t ≤ r₀ * exp (R * ∑ τ < t, η * d τ)`. -/
theorem time_integrated_ce_bihari_lasalle_L1
    {η R r₀ : ℝ} (hη : 0 ≤ η) (hR : 0 ≤ R) (hr₀ : 0 < r₀)
    (d r : ℕ → ℝ) (hd : ∀ τ, 0 ≤ d τ)
    (hr0 : r 0 ≤ r₀)
    (hr : ∀ τ, 0 ≤ r τ ∧ r (τ + 1) ≤ r τ + η * d τ * R * r τ) :
    ∀ t : ℕ, r t ≤ r₀ * Real.exp (R * ∑ τ ∈ Finset.range t, η * d τ) := by
  intro t
  induction t with
  | zero =>
    simp only [Finset.range_zero, Finset.sum_empty, mul_zero, Real.exp_zero, mul_one]
    exact hr0
  | succ t ih =>
    have hstep := (hr t).2
    have hfac_nn : 0 ≤ 1 + η * d t * R := by
      have : 0 ≤ η * d t * R := mul_nonneg (mul_nonneg hη (hd t)) hR
      linarith
    have h1 : r (t + 1) ≤ (1 + η * d t * R) * r t := by linarith
    have h2 : (1 + η * d t * R) * r t ≤
        (1 + η * d t * R) * (r₀ * Real.exp (R * ∑ τ ∈ Finset.range t, η * d τ)) :=
      mul_le_mul_of_nonneg_left ih hfac_nn
    have hexp_step : 1 + η * d t * R ≤ Real.exp (R * (η * d t)) := by
      have hle := Real.add_one_le_exp (R * (η * d t))
      linarith
    have hprod_nn : 0 ≤ r₀ * Real.exp (R * ∑ τ ∈ Finset.range t, η * d τ) :=
      mul_nonneg hr₀.le (Real.exp_pos _).le
    have h3 : (1 + η * d t * R) * (r₀ * Real.exp (R * ∑ τ ∈ Finset.range t, η * d τ)) ≤
        Real.exp (R * (η * d t)) * (r₀ * Real.exp (R * ∑ τ ∈ Finset.range t, η * d τ)) :=
      mul_le_mul_of_nonneg_right hexp_step hprod_nn
    have h4 : Real.exp (R * (η * d t)) * (r₀ * Real.exp (R * ∑ τ ∈ Finset.range t, η * d τ)) =
        r₀ * Real.exp (R * ∑ τ ∈ Finset.range (t + 1), η * d τ) := by
      rw [Finset.sum_range_succ, mul_add, Real.exp_add]
      ring
    linarith

/-- **Time-Integrated CE-Bihari–LaSalle Theorem (`L ≥ 2`)**:
Generalizes constant `D_CE` to a time-varying residual sequence `d : ℕ → ℝ`.
Whenever the cumulative CE residual `∑ τ < t, η * d τ` stays uniformly below
`1 / ((L - 1) * R * r₀ ^ (L - 1))` with margin `c_margin > 0` for all `t`,
the trajectory remains uniformly bounded for all `t : ℕ` (`T_spec = ∞`):
`r t ≤ r₀ * c_margin ^ (-1 / ((L : ℝ) - 1))`. -/
theorem time_integrated_ce_bihari_lasalle
    {L : ℕ} (hL : 2 ≤ L) {η R r₀ c_margin : ℝ}
    (hη : 0 < η) (hR : 0 < R) (hr₀ : 0 < r₀) (hc_margin : 0 < c_margin)
    (d r : ℕ → ℝ) (hd : ∀ τ, 0 ≤ d τ)
    (hr0 : r 0 ≤ r₀)
    (hr : ∀ τ, 0 ≤ r τ ∧ r (τ + 1) ≤ r τ + η * d τ * R * (r τ) ^ L)
    (hcum : ∀ t : ℕ,
      (∑ τ ∈ Finset.range t, η * d τ) * ((L : ℝ) - 1) * R * r₀ ^ (L - 1) ≤ 1 - c_margin) :
    ∀ t : ℕ, r t ≤ r₀ * c_margin ^ (-1 / ((L : ℝ) - 1)) := by
  intro t
  set p : ℕ := L - 1 with hp_def
  have hp1 : 1 ≤ p := by omega
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega)
  have hp_cast : (p : ℝ) = (L : ℝ) - 1 := by
    have h1 : 1 ≤ L := by omega
    simp [hp_def, Nat.cast_sub h1]
  have hL_eq : L = p + 1 := by omega
  let c : ℕ → ℝ := fun τ => η * d τ * R
  have hc_nn : ∀ τ, 0 ≤ c τ := fun τ => mul_nonneg (mul_nonneg hη.le (hd τ)) hR.le
  have hM0 : 0 ≤ r 0 ∧ r 0 ≤ r₀ := ⟨(hr 0).1, hr0⟩
  have hstep : ∀ τ, 0 ≤ r (τ + 1) ∧ r (τ + 1) ≤ r τ + c τ * (r τ) ^ L :=
    fun τ => ⟨(hr (τ + 1)).1, (hr τ).2⟩
  have hle_env : r t ≤ bihariEnvelopeSeq L c r₀ t :=
    sequence_le_bihariEnvelopeSeq hc_nn r hM0 hstep t
  have hrec : ∀ n : ℕ, (r₀ ^ p)⁻¹ - (p : ℝ) * (∑ τ ∈ Finset.range n, c τ) ≤
      ((bihariEnvelopeSeq L c r₀ n) ^ p)⁻¹ := by
    intro n
    induction n with
    | zero => simp [bihariEnvelopeSeq]
    | succ n ih =>
      set m : ℝ := bihariEnvelopeSeq L c r₀ n
      have hm_pos : 0 < m := lt_of_lt_of_le hr₀ (bihariEnvelopeSeq_ge_init hc_nn hr₀ n)
      set u : ℝ := c n * m ^ p
      have hu_nn : 0 ≤ u := mul_nonneg (hc_nn n) (pow_nonneg hm_pos.le p)
      have hm_succ : bihariEnvelopeSeq L c r₀ (n + 1) = m * (1 + u) := by
        dsimp [bihariEnvelopeSeq, m, u]
        rw [hL_eq, pow_succ]
        ring
      have hbern := one_sub_mul_le_one_add_pow_inv hp1 hu_nn
      have hmp_pos : 0 < m ^ p := pow_pos hm_pos p
      have hmp_inv_pos : 0 < (m ^ p)⁻¹ := inv_pos.mpr hmp_pos
      have hmul : (m ^ p)⁻¹ * (1 - (p : ℝ) * u) ≤ (m ^ p)⁻¹ * ((1 + u) ^ p)⁻¹ :=
        mul_le_mul_of_nonneg_left hbern hmp_inv_pos.le
      have hlhs : (m ^ p)⁻¹ * (1 - (p : ℝ) * u) = (m ^ p)⁻¹ - (p : ℝ) * c n := by
        dsimp [u]
        have hne : m ^ p ≠ 0 := hmp_pos.ne'
        field_simp [hne]
      have hrhs : (m ^ p)⁻¹ * ((1 + u) ^ p)⁻¹ = ((bihariEnvelopeSeq L c r₀ (n + 1)) ^ p)⁻¹ := by
        rw [hm_succ, mul_pow, mul_inv]
      rw [hlhs, hrhs] at hmul
      rw [Finset.sum_range_succ]
      linarith
  have hrec_t := hrec t
  have hsum_c : ∑ τ ∈ Finset.range t, c τ = (∑ τ ∈ Finset.range t, η * d τ) * R := by
    dsimp [c]
    rw [Finset.sum_mul]
  set D : ℝ := 1 - (p : ℝ) * (∑ τ ∈ Finset.range t, c τ) * r₀ ^ p
  have hD_ge : c_margin ≤ D := by
    have hcum_t := hcum t
    dsimp [D]
    rw [hsum_c, hp_cast]
    linarith
  have hD_pos : 0 < D := lt_of_lt_of_le hc_margin hD_ge
  have hr₀p_pos : 0 < r₀ ^ p := pow_pos hr₀ p
  have hmt_pos : 0 < bihariEnvelopeSeq L c r₀ t :=
    lt_of_lt_of_le hr₀ (bihariEnvelopeSeq_ge_init hc_nn hr₀ t)
  have hfactor : (r₀ ^ p)⁻¹ - (p : ℝ) * (∑ τ ∈ Finset.range t, c τ) = (r₀ ^ p)⁻¹ * D := by
    dsimp [D]
    have hne : r₀ ^ p ≠ 0 := hr₀p_pos.ne'
    field_simp [hne]
  rw [hfactor] at hrec_t
  have hlhs_pos : 0 < (r₀ ^ p)⁻¹ * D := mul_pos (inv_pos.mpr hr₀p_pos) hD_pos
  have hpow_le : (bihariEnvelopeSeq L c r₀ t) ^ p ≤ r₀ ^ p * D⁻¹ := by
    have hanti := inv_anti₀ hlhs_pos hrec_t
    rw [inv_inv, mul_inv, inv_inv] at hanti
    exact hanti
  have hD_inv_le : D⁻¹ ≤ c_margin⁻¹ := inv_anti₀ hc_margin hD_ge
  have hpow_le_margin : (bihariEnvelopeSeq L c r₀ t) ^ p ≤ r₀ ^ p * c_margin⁻¹ :=
    le_trans hpow_le (mul_le_mul_of_nonneg_left hD_inv_le hr₀p_pos.le)
  have hrpow := Real.rpow_le_rpow (pow_nonneg hmt_pos.le p) hpow_le_margin
    (inv_nonneg.mpr hp_pos.le)
  have hlhs_rpow : ((bihariEnvelopeSeq L c r₀ t) ^ p) ^ ((p : ℝ)⁻¹) =
      bihariEnvelopeSeq L c r₀ t := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hmt_pos.le, mul_inv_cancel₀ hp_pos.ne', Real.rpow_one]
  have hrhs_rpow : (r₀ ^ p * c_margin⁻¹) ^ ((p : ℝ)⁻¹) =
      r₀ * c_margin ^ (-1 / ((L : ℝ) - 1)) := by
    rw [Real.mul_rpow (pow_nonneg hr₀.le p) (inv_nonneg.mpr hc_margin.le)]
    have h1 : (r₀ ^ p) ^ ((p : ℝ)⁻¹) = r₀ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hr₀.le, mul_inv_cancel₀ hp_pos.ne', Real.rpow_one]
    have h2 : (c_margin⁻¹) ^ ((p : ℝ)⁻¹) = c_margin ^ (-1 / ((L : ℝ) - 1)) := by
      rw [Real.inv_rpow hc_margin.le, ← Real.rpow_neg hc_margin.le, hp_cast, neg_div, one_div]
    rw [h1, h2]
  rw [hlhs_rpow, hrhs_rpow] at hrpow
  exact le_trans hle_env hrpow

/-- Geometric-decay cumulative CE residual bound:
if `0 < r_dec < 1`, `0 ≤ η`, `0 ≤ d₀`, and `0 ≤ d τ ≤ d₀ * r_dec ^ τ` for all `τ`, then
`∑ τ < t, η * d τ ≤ η * d₀ / (1 - r_dec)` uniformly for all `t : ℕ`. -/
theorem geometric_decay_ce_sum_bound
    {η d₀ r_dec : ℝ} (hη : 0 ≤ η) (hd₀ : 0 ≤ d₀)
    (hr_pos : 0 < r_dec) (hr_lt : r_dec < 1)
    (d : ℕ → ℝ) (hd : ∀ τ, 0 ≤ d τ ∧ d τ ≤ d₀ * r_dec ^ τ) :
    ∀ t : ℕ, ∑ τ ∈ Finset.range t, η * d τ ≤ η * d₀ / (1 - r_dec) := by
  intro t
  have h1mr_pos : 0 < 1 - r_dec := by linarith
  have hgeom : (∑ τ ∈ Finset.range t, r_dec ^ τ) * (1 - r_dec) = 1 - r_dec ^ t := by
    induction t with
    | zero => simp
    | succ k ih =>
      rw [Finset.sum_range_succ, add_mul, ih, pow_succ]
      ring
  have hrpow_nn : 0 ≤ r_dec ^ t := pow_nonneg hr_pos.le t
  have hsum_r_le : ∑ τ ∈ Finset.range t, r_dec ^ τ ≤ 1 / (1 - r_dec) := by
    rw [le_div_iff₀ h1mr_pos, hgeom]
    linarith
  have hstep_le : ∑ τ ∈ Finset.range t, η * d τ ≤
      (η * d₀) * ∑ τ ∈ Finset.range t, r_dec ^ τ := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun τ _ => ?_
    have hmul := mul_le_mul_of_nonneg_left (hd τ).2 hη
    linarith
  have hmul_bound : (η * d₀) * (∑ τ ∈ Finset.range t, r_dec ^ τ) ≤
      (η * d₀) * (1 / (1 - r_dec)) :=
    mul_le_mul_of_nonneg_left hsum_r_le (mul_nonneg hη hd₀)
  have hdiv_eq : (η * d₀) * (1 / (1 - r_dec)) = η * d₀ / (1 - r_dec) := by ring
  linarith

/-- **Exponentially-Decaying CE Residual Sum Bound**:
For `r_dec = exp (-(η * α_coh))` with `0 < η`, `0 < α_coh`, and `0 ≤ d₀`, any residual
sequence satisfying `0 ≤ d τ ≤ d₀ * exp (-(η * α_coh)) ^ τ` obeys both the exact geometric
envelope `∑ τ < t, η * d τ ≤ η * d₀ / (1 - exp (-(η * α_coh)))` and the rational closed-form
bound `η * d₀ / (1 - exp (-(η * α_coh))) ≤ d₀ * (1 + η * α_coh) / α_coh` for all `t : ℕ`. -/
theorem ce_exponential_decay_sum_bound
    {η α_coh d₀ : ℝ} (hη : 0 < η) (hα : 0 < α_coh) (hd₀ : 0 ≤ d₀)
    (d : ℕ → ℝ) (hd : ∀ τ, 0 ≤ d τ ∧ d τ ≤ d₀ * Real.exp (-(η * α_coh)) ^ τ) :
    (∀ t : ℕ, ∑ τ ∈ Finset.range t, η * d τ ≤ η * d₀ / (1 - Real.exp (-(η * α_coh)))) ∧
    η * d₀ / (1 - Real.exp (-(η * α_coh))) ≤ d₀ * (1 + η * α_coh) / α_coh ∧
    (∀ t : ℕ, ∑ τ ∈ Finset.range t, η * d τ ≤ d₀ * (1 + η * α_coh) / α_coh) := by
  set x : ℝ := η * α_coh with hx_def
  have hx : 0 < x := mul_pos hη hα
  have hr_pos : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hr_lt : Real.exp (-x) < 1 := by
    rw [Real.exp_lt_one_iff]
    linarith
  have hgeom := geometric_decay_ce_sum_bound hη.le hd₀ hr_pos hr_lt d hd
  have h1x_pos : 0 < 1 + x := by linarith
  have hexp_ge : 1 + x ≤ Real.exp x := by linarith [Real.add_one_le_exp x]
  have hexp_neg_le : Real.exp (-x) ≤ (1 + x)⁻¹ := by
    rw [Real.exp_neg]
    exact inv_anti₀ h1x_pos hexp_ge
  have h1m_ge : x / (1 + x) ≤ 1 - Real.exp (-x) := by
    have hident : 1 - (1 + x)⁻¹ = x / (1 + x) := by
      field_simp [h1x_pos.ne']
      ring
    linarith
  have hxdiv_pos : 0 < x / (1 + x) := div_pos hx h1x_pos
  have hinv_le : (1 - Real.exp (-x))⁻¹ ≤ (x / (1 + x))⁻¹ := inv_anti₀ hxdiv_pos h1m_ge
  have hrat : η * d₀ / (1 - Real.exp (-x)) ≤ d₀ * (1 + η * α_coh) / α_coh := by
    have hmul := mul_le_mul_of_nonneg_left hinv_le (mul_nonneg hη.le hd₀)
    have hlhs : (η * d₀) * (1 - Real.exp (-x))⁻¹ = η * d₀ / (1 - Real.exp (-x)) := by
      rw [div_eq_mul_inv]
    have hrhs : (η * d₀) * (x / (1 + x))⁻¹ = d₀ * (1 + η * α_coh) / α_coh := by
      rw [inv_div, hx_def]
      field_simp [hη.ne', hα.ne', h1x_pos.ne']
    linarith
  exact ⟨hgeom, hrat, fun t => le_trans (hgeom t) hrat⟩

/-- **Infinite-Horizon Exponential-Margin CE-Bihari–LaSalle Closure (`L ≥ 2`, `T_spec = ∞`)**:
Plugging `ce_exponential_decay_sum_bound` directly into `time_integrated_ce_bihari_lasalle`,
whenever `(d₀ * (1 + η * α_coh) / α_coh) * (L - 1) * R * r₀ ^ (L - 1) ≤ 1 - c_margin`
holds in the initial-scale & coherent-drift regime, the operator-norm envelope stays uniformly
bounded for all discrete steps `t : ℕ`:
`r t ≤ r₀ * c_margin ^ (-1 / ((L : ℝ) - 1))`. -/
theorem ce_exponential_margin_bihari_infinite_horizon
    {L : ℕ} (hL : 2 ≤ L) {η α_coh d₀ R r₀ c_margin : ℝ}
    (hη : 0 < η) (hα : 0 < α_coh) (hd₀ : 0 ≤ d₀)
    (hR : 0 < R) (hr₀ : 0 < r₀) (hc_margin : 0 < c_margin)
    (d r : ℕ → ℝ)
    (hd : ∀ τ, 0 ≤ d τ ∧ d τ ≤ d₀ * Real.exp (-(η * α_coh)) ^ τ)
    (hr0 : r 0 ≤ r₀)
    (hr : ∀ τ, 0 ≤ r τ ∧ r (τ + 1) ≤ r τ + η * d τ * R * (r τ) ^ L)
    (hregime :
      (d₀ * (1 + η * α_coh) / α_coh) * ((L : ℝ) - 1) * R * r₀ ^ (L - 1) ≤ 1 - c_margin) :
    ∀ t : ℕ, r t ≤ r₀ * c_margin ^ (-1 / ((L : ℝ) - 1)) := by
  have hsum := (ce_exponential_decay_sum_bound hη hα hd₀ d hd).2.2
  refine time_integrated_ce_bihari_lasalle hL hη hR hr₀ hc_margin d r (fun τ => (hd τ).1) hr0 hr ?_
  intro t
  have hL1_nn : 0 ≤ (L : ℝ) - 1 := by
    have h1 : (1 : ℝ) ≤ (L : ℝ) := by exact_mod_cast (by omega : 1 ≤ L)
    linarith
  have hfac_nn : 0 ≤ ((L : ℝ) - 1) * R * r₀ ^ (L - 1) :=
    mul_nonneg (mul_nonneg hL1_nn hR.le) (pow_nonneg hr₀.le (L - 1))
  have hmul :
      (∑ τ ∈ Finset.range t, η * d τ) * (((L : ℝ) - 1) * R * r₀ ^ (L - 1)) ≤
        (d₀ * (1 + η * α_coh) / α_coh) * (((L : ℝ) - 1) * R * r₀ ^ (L - 1)) :=
    mul_le_mul_of_nonneg_right (hsum t) hfac_nn
  linarith

private lemma sgd_step_norm_sq_eq
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (x g : F) (η : ℝ) :
    ‖x - η • g‖ ^ 2 = ‖x‖ ^ 2 - 2 * η * inner ℝ x g + η ^ 2 * ‖g‖ ^ 2 := by
  rw [norm_sub_sq_real, inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

/-- **One-Step ReLU Node-Wise Positive-Homogeneity Norm Balance**:
If incoming weight `w : W` and outgoing weight `u : U` satisfy node-wise positive homogeneity
`⟨w, g_w⟩ = ⟨u, g_u⟩`, then one plain SGD step `w⁺ = w - η • g_w`, `u⁺ = u - η • g_u` cancels
the `O(η)` cross terms identically:
`‖u - η • g_u‖² - ‖w - η • g_w‖² = (‖u‖² - ‖w‖²) + η² (‖g_u‖² - ‖g_w‖²)`,
and hence `|(‖u - η • g_u‖² - ‖w - η • g_w‖²) - (‖u‖² - ‖w‖²)| ≤ η² (‖g_u‖² + ‖g_w‖²)`. -/
theorem relu_neuron_norm_balance_one_step
    {U W : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (w g_w : W) (u g_u : U) (η : ℝ)
    (hhom : inner ℝ w g_w = inner ℝ u g_u) :
    (‖u - η • g_u‖ ^ 2 - ‖w - η • g_w‖ ^ 2 =
      (‖u‖ ^ 2 - ‖w‖ ^ 2) + η ^ 2 * (‖g_u‖ ^ 2 - ‖g_w‖ ^ 2)) ∧
    |(‖u - η • g_u‖ ^ 2 - ‖w - η • g_w‖ ^ 2) - (‖u‖ ^ 2 - ‖w‖ ^ 2)| ≤
      η ^ 2 * (‖g_u‖ ^ 2 + ‖g_w‖ ^ 2) := by
  have hu := sgd_step_norm_sq_eq u g_u η
  have hw := sgd_step_norm_sq_eq w g_w η
  have hdiff :
      ‖u - η • g_u‖ ^ 2 - ‖w - η • g_w‖ ^ 2 =
        (‖u‖ ^ 2 - ‖w‖ ^ 2) + η ^ 2 * (‖g_u‖ ^ 2 - ‖g_w‖ ^ 2) := by
    rw [hu, hw, hhom]
    ring
  refine ⟨hdiff, ?_⟩
  have hsub :
      (‖u - η • g_u‖ ^ 2 - ‖w - η • g_w‖ ^ 2) - (‖u‖ ^ 2 - ‖w‖ ^ 2) =
        η ^ 2 * (‖g_u‖ ^ 2 - ‖g_w‖ ^ 2) := by
    linarith
  rw [hsub, abs_mul, abs_of_nonneg (sq_nonneg η)]
  have habs : |‖g_u‖ ^ 2 - ‖g_w‖ ^ 2| ≤ ‖g_u‖ ^ 2 + ‖g_w‖ ^ 2 := by
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg ‖g_u‖, sq_nonneg ‖g_w‖]
  exact mul_le_mul_of_nonneg_left habs (sq_nonneg η)

/-- **Two-Regime Finite-Horizon Euler Parameter-Norm Bound**:
Connects the Euler radial-dissipation regime across both `L_CE t ≥ log_C` loss spikes
(where `η ‖g t‖² ≤ 2 (L + 1) (L_CE t - log_C)` ensures monotone norm contraction) and
`L_CE t < log_C` low-loss descent (where `0 ≤ L_CE t` and `‖g t‖ ≤ G_max` bound the one-step
increment by `2 η (L + 1) log_C + η² G_max²`), yielding for all `t ≤ T_mem`:
`‖θ t‖² ≤ ‖θ 0‖² + t * (2 η (L + 1) log_C + η² G_max²)`. -/
theorem euler_two_regime_finite_horizon_norm_bound
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {L T_mem : ℕ} {η log_C G_max : ℝ}
    (hη : 0 < η) (hlogC : 0 ≤ log_C) (hGmax : 0 ≤ G_max)
    (θ g : ℕ → E) (L_CE : ℕ → ℝ)
    (hstep : ∀ t < T_mem, θ (t + 1) = θ t - η • g t)
    (hloss_nn : ∀ t < T_mem, 0 ≤ L_CE t)
    (heuler : ∀ t < T_mem, ((L : ℝ) + 1) * (L_CE t - log_C) ≤ inner ℝ (θ t) (g t))
    (hregime : ∀ t < T_mem,
      (log_C ≤ L_CE t ∧ η * ‖g t‖ ^ 2 ≤ 2 * ((L : ℝ) + 1) * (L_CE t - log_C)) ∨
      (L_CE t < log_C ∧ ‖g t‖ ≤ G_max)) :
    ∀ t ≤ T_mem,
      ‖θ t‖ ^ 2 ≤ ‖θ 0‖ ^ 2 + (t : ℝ) * (2 * η * ((L : ℝ) + 1) * log_C + η ^ 2 * G_max ^ 2) := by
  set Δ : ℝ := 2 * η * ((L : ℝ) + 1) * log_C + η ^ 2 * G_max ^ 2 with hΔ_def
  have hL1_nn : 0 ≤ (L : ℝ) + 1 := by positivity
  have hΔ_nn : 0 ≤ Δ :=
    add_nonneg (mul_nonneg (mul_nonneg (by linarith) hL1_nn) hlogC)
      (mul_nonneg (sq_nonneg η) (pow_nonneg hGmax 2))
  intro t
  induction t with
  | zero =>
    intro _
    simp
  | succ t ih =>
    intro ht1
    have ht_lt : t < T_mem := Nat.lt_of_succ_le ht1
    have ht_le : t ≤ T_mem := Nat.le_of_lt ht_lt
    have hih := ih ht_le
    have hsq : ‖θ (t + 1)‖ ^ 2 =
        ‖θ t‖ ^ 2 - 2 * η * inner ℝ (θ t) (g t) + η ^ 2 * ‖g t‖ ^ 2 := by
      rw [hstep t ht_lt]
      exact sgd_step_norm_sq_eq (θ t) (g t) η
    have hinc_le : -2 * η * inner ℝ (θ t) (g t) + η ^ 2 * ‖g t‖ ^ 2 ≤ Δ := by
      have heul := heuler t ht_lt
      have h2η_nn : 0 ≤ 2 * η := by linarith
      have h2eul := mul_le_mul_of_nonneg_left heul h2η_nn
      rcases hregime t ht_lt with ⟨_, hg_spike⟩ | ⟨_, hg_low⟩
      · have hη_spike := mul_le_mul_of_nonneg_left hg_spike hη.le
        have hnonpos : -2 * η * inner ℝ (θ t) (g t) + η ^ 2 * ‖g t‖ ^ 2 ≤ 0 := by
          linarith
        linarith
      · have hL_nn := hloss_nn t ht_lt
        have hfloor : -(((L : ℝ) + 1) * log_C) ≤ ((L : ℝ) + 1) * (L_CE t - log_C) := by
          have hprod_nn : 0 ≤ ((L : ℝ) + 1) * L_CE t := mul_nonneg hL1_nn hL_nn
          linarith
        have h2floor := mul_le_mul_of_nonneg_left hfloor h2η_nn
        have hgsq : ‖g t‖ ^ 2 ≤ G_max ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg (g t)) hg_low 2
        have hηgsq : η ^ 2 * ‖g t‖ ^ 2 ≤ η ^ 2 * G_max ^ 2 :=
          mul_le_mul_of_nonneg_left hgsq (sq_nonneg η)
        dsimp [Δ]
        linarith
    push_cast
    linarith

end
end
end Paper.Math.Bootstrap
