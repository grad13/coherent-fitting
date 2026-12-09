module

public import Paper.Shared
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Ch5.MultilayerBootstrap.SignalAndVariance
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.3) — Time-Integrated CE-Bihari, ReLU Kink Bootstrap, and Euclidean Grid `ε`-Net Bernstein Bound

Sections 7–9 of Bridge 5A: time-integrated CE-Bihari–LaSalle theorem, stage-local
ReLU kink bootstrap, explicit Euclidean grid `ε`-net covering, and Bernstein union inversion.
-/

namespace Paper.Ch5Bridge5A

open Paper.Shared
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

/-! ## Section 8: Stage-Local Imaizumi–Fukumizu / Nakada–Imaizumi ReLU Kink Bootstrap
    (Issues 1-2A, 1-2B, 1-2C) -/

/-- **Cellwise Coherent Signal Implies Effective-Normal Transversality (Issue 1-2A)**:
On any upstream polyhedral cell where the coherent valley drive `b_c : W` factors through the
effective input-space normal `A_T_w : X` (representing `(A_c^(ℓ-1))^T w`) and conditioned input
moment `μ_c : X` via `⟨w, b_c⟩ = -⟨A_T_w, μ_c⟩`, any bounded downstream moment `‖μ_c‖ ≤ M_down`
(`0 < M_down`) and positive coherent signal `β_half ≤ |⟨w, b_c⟩|` (`0 < β_half`) force
`β_half / M_down ≤ ‖A_T_w‖` and `0 < ‖A_T_w‖` (hence `A_T_w ≠ 0`, ruling out `A_T_w = 0`
Dirac-atom degeneracy). -/
theorem cellwise_coherent_signal_implies_transversality
    {W X : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    (w b_c : W) (A_T_w μ_c : X) {M_down β_half : ℝ}
    (hadj : inner ℝ w b_c = -inner ℝ A_T_w μ_c)
    (hμ : ‖μ_c‖ ≤ M_down) (hM : 0 < M_down)
    (hcoh : β_half ≤ |inner ℝ w b_c|) (hβ : 0 < β_half) :
    β_half / M_down ≤ ‖A_T_w‖ ∧ 0 < ‖A_T_w‖ ∧ A_T_w ≠ 0 := by
  have habs_eq : |inner ℝ w b_c| = |inner ℝ A_T_w μ_c| := by
    rw [hadj, abs_neg]
  have hcs : |inner ℝ A_T_w μ_c| ≤ ‖A_T_w‖ * ‖μ_c‖ :=
    abs_real_inner_le_norm A_T_w μ_c
  have hmul : ‖A_T_w‖ * ‖μ_c‖ ≤ ‖A_T_w‖ * M_down :=
    mul_le_mul_of_nonneg_left hμ (norm_nonneg A_T_w)
  have hle : β_half ≤ ‖A_T_w‖ * M_down := by linarith
  have hdiv : β_half / M_down ≤ ‖A_T_w‖ := (div_le_iff₀ hM).mpr hle
  have hpos : 0 < ‖A_T_w‖ := lt_of_lt_of_le (div_pos hβ hM) hdiv
  exact ⟨hdiv, hpos, norm_pos_iff.mp hpos⟩

/-- **Multi-Step ReLU Neuron Norm-Balance Trajectory & Finite-Horizon Outgoing Suppression
(Issue 1-2B)**:
Iterating `relu_neuron_norm_balance_one_step` along a plain SGD trajectory (`λ_WD = 0`)
`u (τ + 1) = u τ - η • g_u τ`, `w (τ + 1) = w τ - η • g_w τ` satisfying node-wise positive
homogeneity `⟨w τ, g_w τ⟩ = ⟨u τ, g_u τ⟩` and `‖g_u τ‖² + ‖g_w τ‖² ≤ G_pair_sq` yields for all
`t : ℕ`:
`|(‖u t‖² - ‖w t‖²) - (‖u 0‖² - ‖w 0‖²)| ≤ t * η² * G_pair_sq`,
and whenever `|‖u 0‖² - ‖w 0‖²| ≤ ε_bal_sq` and `t * η ≤ H_mem` (`0 ≤ η`),
`‖u t‖² ≤ ‖w t‖² + ε_bal_sq + H_mem * η * G_pair_sq`. -/
theorem relu_neuron_norm_balance_trajectory
    {U W : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (u g_u : ℕ → U) (w g_w : ℕ → W) (η G_pair_sq : ℝ)
    (hu_step : ∀ τ, u (τ + 1) = u τ - η • g_u τ)
    (hw_step : ∀ τ, w (τ + 1) = w τ - η • g_w τ)
    (hhom : ∀ τ, inner ℝ (w τ) (g_w τ) = inner ℝ (u τ) (g_u τ))
    (hG : ∀ τ, ‖g_u τ‖ ^ 2 + ‖g_w τ‖ ^ 2 ≤ G_pair_sq) :
    (∀ t : ℕ,
      |(‖u t‖ ^ 2 - ‖w t‖ ^ 2) - (‖u 0‖ ^ 2 - ‖w 0‖ ^ 2)| ≤
        (t : ℝ) * η ^ 2 * G_pair_sq) ∧
    (∀ (t : ℕ) {ε_bal_sq H_mem : ℝ},
      0 ≤ η →
      |‖u 0‖ ^ 2 - ‖w 0‖ ^ 2| ≤ ε_bal_sq →
      (t : ℝ) * η ≤ H_mem →
      ‖u t‖ ^ 2 ≤ ‖w t‖ ^ 2 + ε_bal_sq + H_mem * η * G_pair_sq) := by
  have hdrift : ∀ t : ℕ,
      |(‖u t‖ ^ 2 - ‖w t‖ ^ 2) - (‖u 0‖ ^ 2 - ‖w 0‖ ^ 2)| ≤
        (t : ℝ) * η ^ 2 * G_pair_sq := by
    intro t
    induction t with
    | zero =>
      simp
    | succ t ih =>
      have hone := (relu_neuron_norm_balance_one_step (w t) (g_w t) (u t) (g_u t) η (hhom t)).2
      rw [← hu_step t, ← hw_step t] at hone
      have hstep_le :
          |(‖u (t + 1)‖ ^ 2 - ‖w (t + 1)‖ ^ 2) - (‖u t‖ ^ 2 - ‖w t‖ ^ 2)| ≤
            η ^ 2 * G_pair_sq :=
        le_trans hone (mul_le_mul_of_nonneg_left (hG t) (sq_nonneg η))
      have hih_bounds := abs_le.mp ih
      have hstep_bounds := abs_le.mp hstep_le
      rw [abs_le]
      push_cast
      constructor <;> linarith
  refine ⟨hdrift, ?_⟩
  intro t ε_bal_sq H_mem hη hbal hhor
  have hG_nn : 0 ≤ G_pair_sq :=
    le_trans (add_nonneg (sq_nonneg ‖g_u 0‖) (sq_nonneg ‖g_w 0‖)) (hG 0)
  have hηG_nn : 0 ≤ η * G_pair_sq := mul_nonneg hη hG_nn
  have hhor_mul : ((t : ℝ) * η) * (η * G_pair_sq) ≤ H_mem * (η * G_pair_sq) :=
    mul_le_mul_of_nonneg_right hhor hηG_nn
  have hd_upper := (abs_le.mp (hdrift t)).2
  have hb_upper := (abs_le.mp hbal).2
  linarith

/-- **Isospectral Dual-Gram `ε_dead = η^(1/3)` Small-Norm / Large-Norm Kink Tradeoff
(Issue 1-2B)**:
For `0 < η`, setting the small-norm cutoff `ε_dead := η ^ ((1 : ℝ) / 3)` satisfies:
(a) `ε_dead ^ 2 = η ^ ((2 : ℝ) / 3)` and `η / ε_dead = η ^ ((2 : ℝ) / 3)`, and
(b) for any neuron with `0 ≤ w_norm`, norm-balanced outgoing norm squared
`u_sq ≤ w_norm ^ 2 + Δ_bal` (`0 ≤ Δ_bal`), flip rate `0 ≤ ρ_flip ≤ 1` obeying the large-norm
slab bound `ε_dead < w_norm → ρ_flip ≤ C_slab * η / w_norm` (`0 ≤ C_slab`), and readout ceiling
`u_sq ≤ U_max_sq` (`0 ≤ U_max_sq`), the dual-Gram kink perturbation `u_sq * ρ_flip` is bounded
unconditionally (with zero cone assumption on `w_norm ≤ ε_dead`) by
`max (η ^ ((2 : ℝ) / 3) + Δ_bal) (U_max_sq * C_slab * η ^ ((2 : ℝ) / 3))`. -/
theorem dual_gram_eta_one_third_small_norm_tradeoff
    {η w_norm u_sq Δ_bal ρ_flip C_slab U_max_sq : ℝ}
    (hη : 0 < η)
    (hw_nn : 0 ≤ w_norm)
    (hu_bal : u_sq ≤ w_norm ^ 2 + Δ_bal) (hΔ_nn : 0 ≤ Δ_bal)
    (hρ_nn : 0 ≤ ρ_flip) (hρ_le1 : ρ_flip ≤ 1)
    (hC_nn : 0 ≤ C_slab)
    (hslab : η ^ ((1 : ℝ) / 3) < w_norm → ρ_flip ≤ C_slab * η / w_norm)
    (hu_max : u_sq ≤ U_max_sq) (hU_nn : 0 ≤ U_max_sq) :
    let ε_dead := η ^ ((1 : ℝ) / 3)
    (ε_dead ^ 2 = η ^ ((2 : ℝ) / 3) ∧ η / ε_dead = η ^ ((2 : ℝ) / 3)) ∧
    u_sq * ρ_flip ≤
      max (η ^ ((2 : ℝ) / 3) + Δ_bal) (U_max_sq * C_slab * η ^ ((2 : ℝ) / 3)) := by
  dsimp only
  set ε_dead : ℝ := η ^ ((1 : ℝ) / 3) with hε_def
  have hε_pos : 0 < ε_dead := Real.rpow_pos_of_pos hη ((1 : ℝ) / 3)
  have hη23_pos : 0 < η ^ ((2 : ℝ) / 3) := Real.rpow_pos_of_pos hη ((2 : ℝ) / 3)
  have hsq_eq : ε_dead ^ 2 = η ^ ((2 : ℝ) / 3) := by
    rw [hε_def, ← Real.rpow_natCast (η ^ ((1 : ℝ) / 3)) 2, ← Real.rpow_mul hη.le]
    norm_num
  have hdiv_eq : η / ε_dead = η ^ ((2 : ℝ) / 3) := by
    have hprod_eq : η ^ ((2 : ℝ) / 3) * ε_dead = η := by
      rw [hε_def, ← Real.rpow_add hη]
      have h1 : (2 : ℝ) / 3 + (1 : ℝ) / 3 = 1 := by norm_num
      rw [h1, Real.rpow_one]
    calc
      η / ε_dead = (η ^ ((2 : ℝ) / 3) * ε_dead) / ε_dead := by rw [hprod_eq]
      _ = η ^ ((2 : ℝ) / 3) := mul_div_cancel_right₀ _ hε_pos.ne'
  refine ⟨⟨hsq_eq, hdiv_eq⟩, ?_⟩
  by_cases hu_pos : 0 ≤ u_sq
  · by_cases hw_le : w_norm ≤ ε_dead
    · have hw_sq : w_norm ^ 2 ≤ η ^ ((2 : ℝ) / 3) := by
        calc
          w_norm ^ 2 ≤ ε_dead ^ 2 := pow_le_pow_left₀ hw_nn hw_le 2
          _ = η ^ ((2 : ℝ) / 3) := hsq_eq
      have hprod : u_sq * ρ_flip ≤ η ^ ((2 : ℝ) / 3) + Δ_bal := by
        calc
          u_sq * ρ_flip ≤ u_sq * 1 := mul_le_mul_of_nonneg_left hρ_le1 hu_pos
          _ = u_sq := mul_one u_sq
          _ ≤ w_norm ^ 2 + Δ_bal := hu_bal
          _ ≤ η ^ ((2 : ℝ) / 3) + Δ_bal := by linarith
      exact le_trans hprod (le_max_left _ _)
    · have hw_gt : ε_dead < w_norm := lt_of_not_ge hw_le
      have hρ_bound : ρ_flip ≤ C_slab * η ^ ((2 : ℝ) / 3) := by
        calc
          ρ_flip ≤ C_slab * η / w_norm := hslab hw_gt
          _ ≤ C_slab * η / ε_dead :=
            div_le_div_of_nonneg_left (mul_nonneg hC_nn hη.le) hε_pos hw_gt.le
          _ = C_slab * (η / ε_dead) := mul_div_assoc C_slab η ε_dead
          _ = C_slab * η ^ ((2 : ℝ) / 3) := by rw [hdiv_eq]
      have hprod : u_sq * ρ_flip ≤ U_max_sq * C_slab * η ^ ((2 : ℝ) / 3) := by
        calc
          u_sq * ρ_flip ≤ U_max_sq * ρ_flip := mul_le_mul_of_nonneg_right hu_max hρ_nn
          _ ≤ U_max_sq * (C_slab * η ^ ((2 : ℝ) / 3)) :=
            mul_le_mul_of_nonneg_left hρ_bound hU_nn
          _ = U_max_sq * C_slab * η ^ ((2 : ℝ) / 3) := by ring
      exact le_trans hprod (le_max_right _ _)
  · have hu_neg : u_sq ≤ 0 := le_of_not_ge hu_pos
    have hnonpos : u_sq * ρ_flip ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hu_neg hρ_nn
    have hnonneg : 0 ≤ η ^ ((2 : ℝ) / 3) + Δ_bal := add_nonneg hη23_pos.le hΔ_nn
    exact le_trans (le_trans hnonpos hnonneg) (le_max_left _ _)

/-- **Witness-Net Parameter-Lipschitz Slab Inflation (Issue 1-2C)**:
If pre-activation `z_θ` at a data-dependent parameter `θ` lies within `L_z * ε_net` of the
deterministic witness pre-activation `z_net` (`|z_θ - z_net| ≤ L_z * ε_net`), changes by at
most `|Δz_θ| ≤ Δ_step` across one SGD step, and flips sign across the step
(`z_θ * (z_θ + Δz_θ) ≤ 0`), then `|z_net| ≤ Δ_step + L_z * ε_net`. Hence every in-sample gate
flip along any trajectory inside the `ε_net`-neighborhood of `θ_net` falls inside the
deterministic inflated slab of `θ_net`. -/
theorem witness_net_lipschitz_slab_inflation
    {z_θ z_net Δz_θ L_z ε_net Δ_step : ℝ}
    (hlip : |z_θ - z_net| ≤ L_z * ε_net)
    (hstep : |Δz_θ| ≤ Δ_step)
    (hflip : z_θ * (z_θ + Δz_θ) ≤ 0) :
    |z_net| ≤ Δ_step + L_z * ε_net := by
  have hstep_bounds := abs_le.mp hstep
  have hlip_bounds := abs_le.mp hlip
  have hz_bounds : -Δ_step ≤ z_θ ∧ z_θ ≤ Δ_step := by
    rcases lt_trichotomy z_θ 0 with hz_neg | hz_zero | hz_pos
    · have hsum_nn : 0 ≤ z_θ + Δz_θ := by
        by_contra hlt
        push Not at hlt
        have hpos_prod : 0 < z_θ * (z_θ + Δz_θ) := mul_pos_of_neg_of_neg hz_neg hlt
        linarith
      constructor <;> linarith
    · subst hz_zero
      constructor <;> linarith
    · have hsum_np : z_θ + Δz_θ ≤ 0 := by
        by_contra hgt
        push Not at hgt
        have hpos_prod : 0 < z_θ * (z_θ + Δz_θ) := mul_pos hz_pos hgt
        linarith
      constructor <;> linarith
  rw [abs_le]
  constructor <;> linarith

/-! ## Section 9: Stage-Local Intrinsic-Dimension Covering & Bernstein Fast-Rate Flip Bound
    (Issue 1-2C Probability & Metric-Entropy Closure) -/

/-- Explicit finite coordinate grid `ε_net`-cover of the Euclidean radius-`R` ball in `ℝ^{p_s}`,
with per-coordinate mesh `h = ε_net / √p_s` and side point count `N_side = ⌊2 R / h⌋₊ + 1`. -/
def explicitEuclideanGridNet (p_s : ℕ) (R ε_net : ℝ) : Finset (Fin p_s → ℝ) :=
  let h := ε_net / Real.sqrt (p_s : ℝ)
  let N_side := Nat.floor (2 * R / h) + 1
  (Finset.univ : Finset (Fin p_s → Fin N_side)).image
    (fun (k : Fin p_s → Fin N_side) (i : Fin p_s) => -R + ((k i : ℕ) : ℝ) * h)

/-- **Constructive `ε_net`-Cover of the Radius-`R` Ball in `ℝ^{p_s}` (Issue 1-2C)**:
For `1 ≤ p_s`, `0 < R`, and `0 < ε_net`, let `h := ε_net / √p_s` and
`N_side := ⌊2 R / h⌋₊ + 1`. The explicit finite grid `GridNet := explicitEuclideanGridNet p_s R ε_net`
satisfies:
1. `1 ≤ GridNet.card` and `GridNet.card ≤ N_side ^ p_s`,
2. `(GridNet.card : ℝ) ≤ (2 * √p_s * R / ε_net + 1) ^ p_s`, and
3. for every `x : Fin p_s → ℝ` with `∑ i, (x i)² ≤ R²`, there exists `g ∈ GridNet` such that
   `∑ i, (x i - g i)² ≤ ε_net²`. -/
theorem euclidean_subspace_explicit_grid_eps_net
    {p_s : ℕ} (hp : 1 ≤ p_s)
    {R ε_net : ℝ} (hR : 0 < R) (hε : 0 < ε_net) :
    let h := ε_net / Real.sqrt (p_s : ℝ)
    let N_side := Nat.floor (2 * R / h) + 1
    let GridNet := explicitEuclideanGridNet p_s R ε_net
    1 ≤ GridNet.card ∧
    GridNet.card ≤ N_side ^ p_s ∧
    (GridNet.card : ℝ) ≤ (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) ^ p_s ∧
    (∀ x : Fin p_s → ℝ, (∑ i : Fin p_s, (x i) ^ 2 ≤ R ^ 2) →
      ∃ g ∈ GridNet, ∑ i : Fin p_s, (x i - g i) ^ 2 ≤ ε_net ^ 2) := by
  dsimp only
  set h : ℝ := ε_net / Real.sqrt (p_s : ℝ) with hh_def
  set N_side : ℕ := Nat.floor (2 * R / h) + 1 with hN_def
  set GridNet : Finset (Fin p_s → ℝ) := explicitEuclideanGridNet p_s R ε_net with hGrid_def
  have hp_pos : (0 : ℝ) < (p_s : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hp)
  have hsqrt_pos : 0 < Real.sqrt (p_s : ℝ) := Real.sqrt_pos.mpr hp_pos
  have hh_pos : 0 < h := div_pos hε hsqrt_pos
  have hGrid_eq :
      GridNet =
        (Finset.univ : Finset (Fin p_s → Fin N_side)).image
          (fun (k : Fin p_s → Fin N_side) (i : Fin p_s) => -R + ((k i : ℕ) : ℝ) * h) := by
    rfl
  have hcard_ge1 : 1 ≤ GridNet.card := by
    let k0 : Fin p_s → Fin N_side := fun _ => ⟨0, Nat.succ_pos _⟩
    have hmem :
        (fun i : Fin p_s => -R + ((k0 i : ℕ) : ℝ) * h) ∈ GridNet := by
      rw [hGrid_eq]
      exact Finset.mem_image.mpr ⟨k0, Finset.mem_univ k0, rfl⟩
    exact Nat.succ_le_of_lt (Finset.card_pos.mpr ⟨_, hmem⟩)
  have hcard_le : GridNet.card ≤ N_side ^ p_s := by
    rw [hGrid_eq]
    calc
      ((Finset.univ : Finset (Fin p_s → Fin N_side)).image
          (fun (k : Fin p_s → Fin N_side) (i : Fin p_s) => -R + ((k i : ℕ) : ℝ) * h)).card
        ≤ (Finset.univ : Finset (Fin p_s → Fin N_side)).card := Finset.card_image_le
      _ = N_side ^ p_s := by simp
  have hcard_real :
      (GridNet.card : ℝ) ≤ (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) ^ p_s := by
    have hcard_cast : (GridNet.card : ℝ) ≤ (N_side : ℝ) ^ p_s := by
      exact_mod_cast hcard_le
    have hratio_nn : 0 ≤ 2 * R / h := div_nonneg (by linarith) hh_pos.le
    have hfloor_le : (Nat.floor (2 * R / h) : ℝ) ≤ 2 * R / h := Nat.floor_le hratio_nn
    have hratio_eq : 2 * R / h = 2 * Real.sqrt (p_s : ℝ) * R / ε_net := by
      rw [hh_def, div_div_eq_mul_div]
      ring
    have hN_le : (N_side : ℝ) ≤ 2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1 := by
      rw [hN_def]
      push_cast
      linarith
    exact le_trans hcard_cast (pow_le_pow_left₀ (Nat.cast_nonneg N_side) hN_le p_s)
  refine ⟨hcard_ge1, hcard_le, hcard_real, ?_⟩
  intro x hx
  have hcoord_abs : ∀ i : Fin p_s, -R ≤ x i ∧ x i ≤ R := by
    intro i
    have hxi_sq : (x i) ^ 2 ≤ R ^ 2 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)) hx
    have habs_sq : |x i| ^ 2 ≤ R ^ 2 := by simpa [sq_abs] using hxi_sq
    have habs_le : |x i| ≤ R := by
      nlinarith [abs_nonneg (x i)]
    exact abs_le.mp habs_le
  have hscaled_nn : ∀ i : Fin p_s, 0 ≤ (x i + R) / h := by
    intro i
    have hbd := (hcoord_abs i).1
    exact div_nonneg (by linarith) hh_pos.le
  have hscaled_le : ∀ i : Fin p_s, (x i + R) / h ≤ 2 * R / h := by
    intro i
    have hbd := (hcoord_abs i).2
    exact div_le_div_of_nonneg_right (by linarith) hh_pos.le
  have hk_lt : ∀ i : Fin p_s, Nat.floor ((x i + R) / h) < N_side := by
    intro i
    rw [hN_def]
    exact Nat.lt_succ_of_le (Nat.floor_mono (hscaled_le i))
  let k : Fin p_s → Fin N_side := fun i => ⟨Nat.floor ((x i + R) / h), hk_lt i⟩
  let g : Fin p_s → ℝ := fun i => -R + ((k i : ℕ) : ℝ) * h
  have hg_mem : g ∈ GridNet := by
    rw [hGrid_eq]
    exact Finset.mem_image.mpr ⟨k, Finset.mem_univ k, rfl⟩
  refine ⟨g, hg_mem, ?_⟩
  have hcoord_err : ∀ i : Fin p_s, (x i - g i) ^ 2 ≤ h ^ 2 := by
    intro i
    have hfl_le : ((k i : ℕ) : ℝ) ≤ (x i + R) / h := Nat.floor_le (hscaled_nn i)
    have hlt_fl : (x i + R) / h < ((k i : ℕ) : ℝ) + 1 := Nat.lt_floor_add_one ((x i + R) / h)
    have hmul_le : ((k i : ℕ) : ℝ) * h ≤ x i + R := (le_div_iff₀ hh_pos).mp hfl_le
    have hlt_mul : x i + R < (((k i : ℕ) : ℝ) + 1) * h := (div_lt_iff₀ hh_pos).mp hlt_fl
    have hdiff_nn : 0 ≤ x i - g i := by
      dsimp [g]
      linarith
    have hdiff_le : x i - g i ≤ h := by
      dsimp [g]
      linarith
    exact pow_le_pow_left₀ hdiff_nn hdiff_le 2
  calc
    ∑ i : Fin p_s, (x i - g i) ^ 2
      ≤ ∑ _i : Fin p_s, h ^ 2 := Finset.sum_le_sum fun i _ => hcoord_err i
    _ = (p_s : ℝ) * h ^ 2 := by simp
    _ = (p_s : ℝ) * (ε_net ^ 2 / (Real.sqrt (p_s : ℝ)) ^ 2) := by
        rw [hh_def, div_pow]
    _ = (p_s : ℝ) * (ε_net ^ 2 / (p_s : ℝ)) := by
        rw [Real.sq_sqrt hp_pos.le]
    _ = ε_net ^ 2 := mul_div_cancel₀ (ε_net ^ 2) hp_pos.ne'

/-- **Exact Bernstein Quadratic-Linear Fast-Rate Union Inversion (Issue 1-2C)**:
For `1 ≤ M_cov`, `1 ≤ n`, `0 < ζ ≤ M_cov`, and `0 ≤ p_slab`, let
`L_log := log (M_cov / ζ) ≥ 0` and
`t := √(2 p_slab L_log / n) + (2 / 3) L_log / n`. Then:
(a) `L_log ≤ n * t² / (2 * (p_slab + t / 3))` (including the degenerate edge case `L_log = 0`),
(b) `M_cov * exp (-(n * t² / (2 * (p_slab + t / 3)))) ≤ ζ`, and
(c) sharp AM–GM fast-rate linear upper bound:
    `p_slab + t ≤ (3 / 2) * p_slab + (5 / 3) * L_log / n`. -/
theorem bernstein_fast_rate_union_inversion
    {M_cov n : ℕ} {ζ p_slab : ℝ}
    (hM : 1 ≤ M_cov) (hn : 1 ≤ n)
    (hζ : 0 < ζ) (hζ_le : ζ ≤ (M_cov : ℝ))
    (hp : 0 ≤ p_slab) :
    let L_log := Real.log ((M_cov : ℝ) / ζ)
    let t := Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
    L_log ≤ (n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3)) ∧
    (M_cov : ℝ) * Real.exp (-((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3)))) ≤ ζ ∧
    p_slab + t ≤ (3 / 2 : ℝ) * p_slab + (5 / 3 : ℝ) * L_log / (n : ℝ) := by
  dsimp only
  set L_log : ℝ := Real.log ((M_cov : ℝ) / ζ) with hL_def
  set t : ℝ := Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
    with ht_def
  have hM_pos : (0 : ℝ) < (M_cov : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hM)
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hr_pos : 0 < (M_cov : ℝ) / ζ := div_pos hM_pos hζ
  have hr_ge1 : 1 ≤ (M_cov : ℝ) / ζ := (one_le_div hζ).mpr hζ_le
  have hL_nn : 0 ≤ L_log := Real.log_nonneg hr_ge1
  set u : ℝ := L_log / (n : ℝ) with hu_def
  have hu_nn : 0 ≤ u := div_nonneg hL_nn hn_pos.le
  have hL_eq : L_log = (n : ℝ) * u := (mul_div_cancel₀ L_log hn_pos.ne').symm
  set s : ℝ := Real.sqrt (2 * p_slab * L_log / (n : ℝ)) with hs_def
  have hs_nn : 0 ≤ s := Real.sqrt_nonneg _
  have hs_sq : s ^ 2 = 2 * p_slab * u := by
    have harg_nn : 0 ≤ 2 * p_slab * L_log / (n : ℝ) :=
      div_nonneg (mul_nonneg (by linarith) hL_nn) hn_pos.le
    calc
      s ^ 2 = 2 * p_slab * L_log / (n : ℝ) := Real.sq_sqrt harg_nn
      _ = 2 * p_slab * u := by rw [hu_def]; ring
  have ht_eq : t = s + (2 / 3 : ℝ) * u := by
    rw [ht_def, hu_def]
    ring
  have h_part_a : L_log ≤ (n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3)) := by
    rcases eq_or_lt_of_le hL_nn with hL0 | hL_pos
    · have hL_zero : L_log = 0 := hL0.symm
      have ht_zero : t = 0 := by
        rw [ht_def, hs_def, hL_zero]
        simp
      rw [hL_zero, ht_zero]
      simp
    · have hu_pos : 0 < u := div_pos hL_pos hn_pos
      have ht_pos : 0 < t := by
        rw [ht_eq]
        linarith
      have hden_pos : 0 < 2 * (p_slab + t / 3) := by linarith
      rw [le_div_iff₀ hden_pos]
      have hquad : u * (2 * (p_slab + t / 3)) ≤ t ^ 2 := by
        have hdiff : t ^ 2 - u * (2 * (p_slab + t / 3)) = (2 / 3 : ℝ) * s * u := by
          rw [ht_eq]
          calc
            (s + (2 / 3 : ℝ) * u) ^ 2 - u * (2 * (p_slab + (s + (2 / 3 : ℝ) * u) / 3))
              = s ^ 2 - 2 * p_slab * u + (2 / 3 : ℝ) * s * u := by ring
            _ = (2 / 3 : ℝ) * s * u := by rw [hs_sq]; ring
        have hrem_nn : 0 ≤ (2 / 3 : ℝ) * s * u := by positivity
        linarith
      calc
        L_log * (2 * (p_slab + t / 3))
          = (n : ℝ) * (u * (2 * (p_slab + t / 3))) := by rw [hL_eq]; ring
        _ ≤ (n : ℝ) * t ^ 2 := mul_le_mul_of_nonneg_left hquad hn_pos.le
  have h_part_b :
      (M_cov : ℝ) * Real.exp (-((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3)))) ≤ ζ := by
    calc
      (M_cov : ℝ) * Real.exp (-((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3))))
        ≤ (M_cov : ℝ) * Real.exp (-L_log) :=
          mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg h_part_a)) hM_pos.le
      _ = (M_cov : ℝ) * (ζ / (M_cov : ℝ)) := by
          rw [hL_def, Real.exp_neg, Real.exp_log hr_pos, inv_div]
      _ = ζ := mul_div_cancel₀ ζ hM_pos.ne'
  have h_part_c :
      p_slab + t ≤ (3 / 2 : ℝ) * p_slab + (5 / 3 : ℝ) * L_log / (n : ℝ) := by
    have hs_amgm : s ≤ p_slab / 2 + u := by
      rw [hs_def]
      refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
      have harg_eq : 2 * p_slab * L_log / (n : ℝ) = 2 * p_slab * u := by
        rw [hu_def]; ring
      rw [harg_eq]
      nlinarith [sq_nonneg (p_slab / 2 - u)]
    rw [ht_eq]
    have hu_lin : (5 / 3 : ℝ) * L_log / (n : ℝ) = (5 / 3 : ℝ) * u := by
      rw [hu_def]; ring
    linarith
  exact ⟨h_part_a, h_part_b, h_part_c⟩

/-- **Stage-Local Intrinsic-Dimension Bernstein Empirical Gate-Flip Bound (Master Issue 1-2C
Closure)**:
Combines `witness_net_lipschitz_slab_inflation`, `euclidean_subspace_explicit_grid_eps_net` on
the `p_s`-dimensional stage subspace ball of radius `R` (avoiding ambient input dimension `d_0`
and parameter dimension `P`), and `bernstein_fast_rate_union_inversion`:
1. The log-covering complexity of `GridNet := explicitEuclideanGridNet p_s R ε_net` satisfies
   `log (GridNet.card / ζ) ≤ p_s * log (2 * √p_s * R / ε_net + 1) + log (1 / ζ)`.
2. Under single-witness Bernstein tail bounds at threshold `t_grid` on the inflated witness slabs
   `{|z_witness g i| ≤ Δ_step + L_z * (ε_tube + ε_net)}`, the union-bound failure probability sum
   across `GridNet` is at most `ζ`: `∑ g ∈ GridNet, failProb g ≤ ζ`.
3. On the uniform witness-net concentration event, **every** data-dependent parameter trajectory
   point with stage-`s` projection `c_θ` in the radius-`R` ball (`∑ k, (c_θ k)² ≤ R²`),
   off-subspace tube + Lipschitz pre-activation bound
   `|z_θ i - z_witness g i| ≤ L_z * (ε_tube + √(∑ k, (c_θ k - g k)²))`, and one-step change
   `|Δz_θ i| ≤ Δ_step` has empirical in-sample sign-flip rate bounded by
   `(3 / 2) * p_slab + (5 / 3) * (p_s * log (2 * √p_s * R / ε_net + 1) + log (1 / ζ)) / n`. -/
theorem stage_local_intrinsic_dimension_bernstein_flip_bound
    {p_s n : ℕ} (hp : 1 ≤ p_s) (hn : 1 ≤ n)
    {R ε_net ε_tube ζ L_z Δ_step p_slab : ℝ}
    (hR : 0 < R) (hε : 0 < ε_net)
    (hζ : 0 < ζ) (hζ_le : ζ ≤ 1)
    (hL : 0 ≤ L_z) (hp_slab : 0 ≤ p_slab)
    (z_witness : (Fin p_s → ℝ) → Fin n → ℝ)
    (failProb : (Fin p_s → ℝ) → ℝ)
    (hbern :
      let GridNet := explicitEuclideanGridNet p_s R ε_net
      let L_log := Real.log ((GridNet.card : ℝ) / ζ)
      let t_grid :=
        Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
      ∀ g ∈ GridNet,
        failProb g ≤ Real.exp (-((n : ℝ) * t_grid ^ 2 / (2 * (p_slab + t_grid / 3))))) :
    let GridNet := explicitEuclideanGridNet p_s R ε_net
    let L_log := Real.log ((GridNet.card : ℝ) / ζ)
    let t_grid :=
      Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
    (L_log ≤
      (p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) + Real.log (1 / ζ)) ∧
    (∑ g ∈ GridNet, failProb g ≤ ζ) ∧
    ((∀ g ∈ GridNet,
        ((Finset.univ.filter (fun i : Fin n =>
            |z_witness g i| ≤ Δ_step + L_z * (ε_tube + ε_net))).card : ℝ) / (n : ℝ) ≤
          p_slab + t_grid) →
      ∀ (c_θ : Fin p_s → ℝ) (z_θ Δz_θ : Fin n → ℝ),
        (∑ k : Fin p_s, (c_θ k) ^ 2 ≤ R ^ 2) →
        (∀ (g : Fin p_s → ℝ) (i : Fin n),
          |z_θ i - z_witness g i| ≤
            L_z * (ε_tube + Real.sqrt (∑ k : Fin p_s, (c_θ k - g k) ^ 2))) →
        (∀ i : Fin n, |Δz_θ i| ≤ Δ_step) →
        ((Finset.univ.filter (fun i : Fin n =>
            z_θ i * (z_θ i + Δz_θ i) ≤ 0)).card : ℝ) / (n : ℝ) ≤
          (3 / 2 : ℝ) * p_slab +
            (5 / 3 : ℝ) *
              ((p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) +
                Real.log (1 / ζ)) / (n : ℝ)) := by
  dsimp only at hbern ⊢
  set GridNet : Finset (Fin p_s → ℝ) := explicitEuclideanGridNet p_s R ε_net with hGrid_def
  set L_log : ℝ := Real.log ((GridNet.card : ℝ) / ζ) with hL_def
  set t_grid : ℝ :=
    Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ) with ht_def
  obtain ⟨hcard_ge1, _, hcard_real, hcover⟩ :=
    euclidean_subspace_explicit_grid_eps_net hp hR hε
  have hcard_pos : (0 : ℝ) < (GridNet.card : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hcard_ge1)
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hζ_le_card : ζ ≤ (GridNet.card : ℝ) :=
    le_trans hζ_le (by exact_mod_cast hcard_ge1)
  have hlog_bound :
      L_log ≤
        (p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) + Real.log (1 / ζ) := by
    have hlog_card :
        Real.log (GridNet.card : ℝ) ≤
          (p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) := by
      calc
        Real.log (GridNet.card : ℝ)
          ≤ Real.log ((2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) ^ p_s) :=
            Real.log_le_log hcard_pos hcard_real
        _ = (p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) :=
            Real.log_pow (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) p_s
    have hlog_split : L_log = Real.log (GridNet.card : ℝ) + Real.log (1 / ζ) := by
      rw [hL_def, div_eq_mul_one_div]
      exact Real.log_mul hcard_pos.ne' (one_div_pos.mpr hζ).ne'
    linarith
  obtain ⟨_, h_union_inv, h_fast_grid⟩ :=
    bernstein_fast_rate_union_inversion hcard_ge1 hn hζ hζ_le_card hp_slab
  have hunion_sum : ∑ g ∈ GridNet, failProb g ≤ ζ := by
    calc
      ∑ g ∈ GridNet, failProb g
        ≤ ∑ _g ∈ GridNet,
            Real.exp (-((n : ℝ) * t_grid ^ 2 / (2 * (p_slab + t_grid / 3)))) :=
          Finset.sum_le_sum fun g hg => hbern g hg
      _ = (GridNet.card : ℝ) *
            Real.exp (-((n : ℝ) * t_grid ^ 2 / (2 * (p_slab + t_grid / 3)))) := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ζ := h_union_inv
  refine ⟨hlog_bound, hunion_sum, ?_⟩
  intro hgood c_θ z_θ Δz_θ hc_ball hlip hstep
  obtain ⟨g, hg_mem, hg_dist⟩ := hcover c_θ hc_ball
  have hsqrt_dist : Real.sqrt (∑ k : Fin p_s, (c_θ k - g k) ^ 2) ≤ ε_net := by
    calc
      Real.sqrt (∑ k : Fin p_s, (c_θ k - g k) ^ 2)
        ≤ Real.sqrt (ε_net ^ 2) := Real.sqrt_le_sqrt hg_dist
      _ = ε_net := Real.sqrt_sq hε.le
  have hsub :
      Finset.univ.filter (fun i : Fin n => z_θ i * (z_θ i + Δz_θ i) ≤ 0) ⊆
        Finset.univ.filter (fun i : Fin n =>
          |z_witness g i| ≤ Δ_step + L_z * (ε_tube + ε_net)) := by
    intro i hi
    rw [Finset.mem_filter] at hi ⊢
    refine ⟨hi.1, ?_⟩
    have hlip_i : |z_θ i - z_witness g i| ≤ L_z * (ε_tube + ε_net) := by
      calc
        |z_θ i - z_witness g i|
          ≤ L_z * (ε_tube + Real.sqrt (∑ k : Fin p_s, (c_θ k - g k) ^ 2)) := hlip g i
        _ ≤ L_z * (ε_tube + ε_net) :=
            mul_le_mul_of_nonneg_left (add_le_add_right hsqrt_dist ε_tube) hL
    exact witness_net_lipschitz_slab_inflation hlip_i (hstep i) hi.2
  have hcard_filter :
      ((Finset.univ.filter (fun i : Fin n => z_θ i * (z_θ i + Δz_θ i) ≤ 0)).card : ℝ) ≤
        ((Finset.univ.filter (fun i : Fin n =>
          |z_witness g i| ≤ Δ_step + L_z * (ε_tube + ε_net))).card : ℝ) := by
    exact_mod_cast Finset.card_le_card hsub
  have hrate_le_witness :
      ((Finset.univ.filter (fun i : Fin n => z_θ i * (z_θ i + Δz_θ i) ≤ 0)).card : ℝ) /
          (n : ℝ) ≤
        ((Finset.univ.filter (fun i : Fin n =>
          |z_witness g i| ≤ Δ_step + L_z * (ε_tube + ε_net))).card : ℝ) / (n : ℝ) :=
    div_le_div_of_nonneg_right hcard_filter hn_pos.le
  have hcomplexity_div :
      (5 / 3 : ℝ) * L_log / (n : ℝ) ≤
        (5 / 3 : ℝ) *
          ((p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) +
            Real.log (1 / ζ)) / (n : ℝ) := by
    have hmul_le :
        (5 / 3 : ℝ) * L_log ≤
          (5 / 3 : ℝ) *
            ((p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) +
              Real.log (1 / ζ)) :=
      mul_le_mul_of_nonneg_left hlog_bound (by norm_num)
    exact div_le_div_of_nonneg_right hmul_le hn_pos.le
  linarith [hgood g hg_mem, h_fast_grid]

end
end
end Paper.Ch5Bridge5A
