module

public import Paper.Shared
public import Paper.Ch5
public import Paper.Ch5Bridge5C
public import Paper.Ch5.Ratchet.SnrAndMultiBlockTension
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-!
# Paper.Ch5.Ratchet.MartingaleConcentration — Adapted Azuma–Hoeffding Trajectory Concentration & Stochastic Margin Hitting

First-principles finite-horizon (`1 - δ`) product-measure Azuma–Hoeffding concentration on
`Fin N → (Fin m_s → Fin n_pool)` discharging deterministic `hm_grow` for realized stochastic
mini-batch trajectories (`stochastic_multistep_margin_hitting_high_prob` and
`stochastic_multistep_unstopped_margin_growth_high_prob`), wired directly to
`Paper.Ch5.finitePoolBatchProb`, `Paper.Ch5Bridge5C.ceProb`,
`Paper.Ch5Bridge5C.discreteStageStepCount`, and `Paper.Ch5Bridge5C.ce_notch_retention_uniform`.
-/

namespace Paper.Ch5Bridge5D

open Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Quadratic Taylor-remainder bound from a linear derivative bound:
if `f 0 = 0`, `f` has derivative `f' s` on `[0, ∞)`, and `|f' s| ≤ C * s` for all `0 ≤ s`,
then `|f u| ≤ (C / 2) * u ^ 2` for all `0 ≤ u`. -/
private lemma abs_le_half_mul_sq_of_abs_deriv_le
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

/-- Two-point convexity of `Real.exp` proved purely from `Real.add_one_le_exp`. -/
lemma exp_convex_two_point {α β u v : ℝ}
    (hα : 0 ≤ α) (hβ : 0 ≤ β) (hsum : α + β = 1) :
    Real.exp (α * u + β * v) ≤ α * Real.exp u + β * Real.exp v := by
  set w := α * u + β * v
  have hu : u - w + 1 ≤ Real.exp (u - w) := Real.add_one_le_exp (u - w)
  have hv : v - w + 1 ≤ Real.exp (v - w) := Real.add_one_le_exp (v - w)
  have hcomb : 1 ≤ α * Real.exp (u - w) + β * Real.exp (v - w) := by
    have h1 : α * (u - w + 1) + β * (v - w + 1) ≤
        α * Real.exp (u - w) + β * Real.exp (v - w) :=
      add_le_add (mul_le_mul_of_nonneg_left hu hα) (mul_le_mul_of_nonneg_left hv hβ)
    have hlhs : α * (u - w + 1) + β * (v - w + 1) = 1 := by
      calc α * (u - w + 1) + β * (v - w + 1)
          = (α * u + β * v) - (α + β) * w + (α + β) := by ring
        _ = w - 1 * w + 1 := by rw [hsum]
        _ = 1 := by ring
    linarith
  have hmul := mul_le_mul_of_nonneg_right hcomb (Real.exp_pos w).le
  calc Real.exp w
      = 1 * Real.exp w := (one_mul _).symm
    _ ≤ (α * Real.exp (u - w) + β * Real.exp (v - w)) * Real.exp w := hmul
    _ = α * (Real.exp (u - w) * Real.exp w) + β * (Real.exp (v - w) * Real.exp w) := by ring
    _ = α * Real.exp u + β * Real.exp v := by
        rw [← Real.exp_add, ← Real.exp_add, sub_add_cancel, sub_add_cancel]

/-! ## Section 2 (Theorem G3-A): Adapted Multi-Step Azuma–Hoeffding Concentration & Stochastic Margin Hitting -/

/-- Analytic core of Hoeffding's lemma: for `q ∈ [0, 1]` and `u ≥ 0`,
`exp(-u * q) * ((1 - q) + q * exp u) ≤ exp(u^2 / 8)`. -/
lemma hoeffding_cumulant_bound {q u : ℝ}
    (hq0 : 0 ≤ q) (_hq1 : q ≤ 1) (hu : 0 ≤ u) :
    Real.exp (-u * q) * ((1 - q) + q * Real.exp u) ≤ Real.exp (u ^ 2 / 8) := by
  let D : ℝ → ℝ := fun s => (1 - q) + q * Real.exp s
  have hD_ge1 : ∀ s : ℝ, 0 ≤ s → 1 ≤ D s := by
    intro s hs
    dsimp [D]
    have hexp : 1 ≤ Real.exp s := Real.one_le_exp hs
    nlinarith
  have hD_pos : ∀ s : ℝ, 0 ≤ s → 0 < D s := fun s hs =>
    lt_of_lt_of_le zero_lt_one (hD_ge1 s hs)
  let p_fn : ℝ → ℝ := fun s => (q * Real.exp s) / D s
  let p_deriv : ℝ → ℝ := fun s => p_fn s * (1 - p_fn s)
  let ψ : ℝ → ℝ := fun s => Real.log (D s) - s * q
  let ψ' : ℝ → ℝ := fun s => p_fn s - q
  have hD_deriv : ∀ s : ℝ, HasDerivAt D (q * Real.exp s) s := by
    intro s
    have h1 : HasDerivAt (fun t : ℝ => q * Real.exp t) (q * Real.exp s) s :=
      ((Real.hasDerivAt_exp s).const_mul q).congr_deriv (by ring)
    exact ((hasDerivAt_const s (1 - q)).add h1).congr_deriv (by ring)
  have hp_deriv : ∀ s ∈ Set.Ici (0 : ℝ),
      HasDerivWithinAt p_fn (p_deriv s) (Set.Ici (0 : ℝ)) s := by
    intro s hs
    change 0 ≤ s at hs
    have hD_ne : D s ≠ 0 := (hD_pos s hs).ne'
    have hnum : HasDerivAt (fun t : ℝ => q * Real.exp t) (q * Real.exp s) s :=
      ((Real.hasDerivAt_exp s).const_mul q).congr_deriv (by ring)
    have hquot := hnum.div (hD_deriv s) hD_ne
    refine (hquot.congr_deriv ?_).hasDerivWithinAt
    dsimp only [p_deriv, p_fn]
    field_simp [hD_ne]
  have hp_bound : ∀ s ∈ Set.Ici (0 : ℝ), ‖p_deriv s‖ ≤ (1 / 4 : ℝ) := by
    intro s hs
    change 0 ≤ s at hs
    have hp_nn : 0 ≤ p_fn s :=
      div_nonneg (mul_nonneg hq0 (Real.exp_pos s).le) (hD_pos s hs).le
    have hp_le1 : p_fn s ≤ 1 := by
      dsimp [p_fn]
      rw [div_le_one (hD_pos s hs)]
      dsimp [D]
      linarith
    have hprod_nn : 0 ≤ p_deriv s := mul_nonneg hp_nn (sub_nonneg.mpr hp_le1)
    have hprod_le : p_deriv s ≤ (1 / 4 : ℝ) := by
      dsimp [p_deriv]
      nlinarith [sq_nonneg (p_fn s - 1 / 2)]
    rw [Real.norm_eq_abs, abs_of_nonneg hprod_nn]
    exact hprod_le
  have hψ'_bound : ∀ s : ℝ, 0 ≤ s → |ψ' s| ≤ (1 / 4 : ℝ) * s := by
    intro s hs
    have h0_mem : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr le_rfl
    have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      hp_deriv hp_bound (convex_Ici (0 : ℝ)) h0_mem hs
    have hp0 : p_fn 0 = q := by
      dsimp [p_fn, D]
      rw [Real.exp_zero]
      have hden1 : 1 - q + q * 1 = 1 := by ring
      rw [hden1, mul_one, div_one]
    simp only [hp0, Real.norm_eq_abs, sub_zero, abs_of_nonneg hs] at hmv
    exact hmv
  have hψ_deriv : ∀ s : ℝ, 0 ≤ s → HasDerivAt ψ (ψ' s) s := by
    intro s hs
    have hlog : HasDerivAt (fun t : ℝ => Real.log (D t)) (p_fn s) s :=
      (hD_deriv s).log (hD_pos s hs).ne'
    have hlin : HasDerivAt (fun t : ℝ => t * q) q s :=
      ((hasDerivAt_id s).mul_const q).congr_deriv (by ring)
    exact hlog.sub hlin
  have hψ0 : ψ 0 = 0 := by
    dsimp [ψ, D]
    rw [Real.exp_zero]
    have h1 : (1 - q) + q * 1 = 1 := by ring
    rw [h1, Real.log_one]
    ring
  have hψ_quad : |ψ u| ≤ ((1 / 4 : ℝ) / 2) * u ^ 2 :=
    abs_le_half_mul_sq_of_abs_deriv_le hψ0 hψ_deriv hψ'_bound u hu
  have hψ_le : ψ u ≤ u ^ 2 / 8 := by
    have h1 := (abs_le.mp hψ_quad).2
    linarith
  have hexp_ψ : Real.exp (ψ u) ≤ Real.exp (u ^ 2 / 8) :=
    Real.exp_le_exp.mpr hψ_le
  have hexp_eq : Real.exp (ψ u) = Real.exp (-u * q) * D u := by
    dsimp [ψ]
    rw [sub_eq_add_neg, Real.exp_add, Real.exp_log (hD_pos u hu), mul_comm]
    congr 2
    ring
  rwa [← hexp_eq]

/-- **Sharp 1-Step Hoeffding MGF Lemma (`hoeffding_one_step_mgf_le`)**:
For any finite probability distribution `p` on `Ω`, random variable `Z : Ω → ℝ` bounded in `[a, b]`
with `b - a ≤ 2 * R` (`0 ≤ R`), drift lower bound `μ_step ≤ ∑ ω, p ω * Z ω`, and `0 ≤ lam`:
`∑ ω, p ω * exp (-lam * (Z ω - μ_step)) ≤ exp (lam ^ 2 * R ^ 2 / 2)`. -/
lemma hoeffding_one_step_mgf_le
    {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (hp_nn : ∀ ω : Ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    (Z : Ω → ℝ) {a b R μ_step lam : ℝ}
    (_hR : 0 ≤ R) (hba : b - a ≤ 2 * R)
    (hZ_lo : ∀ ω : Ω, a ≤ Z ω) (hZ_hi : ∀ ω : Ω, Z ω ≤ b)
    (hdrift : μ_step ≤ ∑ ω : Ω, p ω * Z ω)
    (hlam : 0 ≤ lam) :
    ∑ ω : Ω, p ω * Real.exp (-lam * (Z ω - μ_step)) ≤
      Real.exp (lam ^ 2 * R ^ 2 / 2) := by
  set μ : ℝ := ∑ ω : Ω, p ω * Z ω
  have hshift_le : ∀ ω : Ω,
      Real.exp (-lam * (Z ω - μ_step)) ≤ Real.exp (-lam * (Z ω - μ)) := by
    intro ω
    apply Real.exp_le_exp.mpr
    have hdiff : 0 ≤ lam * (μ - μ_step) := mul_nonneg hlam (by linarith)
    linarith
  have hsum_shift :
      ∑ ω : Ω, p ω * Real.exp (-lam * (Z ω - μ_step)) ≤
        ∑ ω : Ω, p ω * Real.exp (-lam * (Z ω - μ)) :=
    Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hshift_le ω) (hp_nn ω)
  have hnonempty : Nonempty Ω := by
    by_contra hne
    rw [not_nonempty_iff] at hne
    have h0 : (∑ ω : Ω, p ω) = 0 := Finset.sum_of_isEmpty _
    linarith
  rcases Classical.choice hnonempty with ω₀
  have hab : a ≤ b := le_trans (hZ_lo ω₀) (hZ_hi ω₀)
  rcases eq_or_lt_of_le hab with hab_eq | hab_lt
  · have hZ_const : ∀ ω : Ω, Z ω = a := fun ω =>
      le_antisymm (hab_eq ▸ hZ_hi ω) (hZ_lo ω)
    have hμ_eq : μ = a := by
      dsimp [μ]
      simp_rw [hZ_const, ← Finset.sum_mul, hp_sum, one_mul]
    have hcenter_eq : ∑ ω : Ω, p ω * Real.exp (-lam * (Z ω - μ)) = 1 := by
      simp_rw [hZ_const, hμ_eq, sub_self, mul_zero, Real.exp_zero, mul_one, hp_sum]
    have h1_le : (1 : ℝ) ≤ Real.exp (lam ^ 2 * R ^ 2 / 2) :=
      Real.one_le_exp (by positivity)
    linarith
  · set width : ℝ := b - a
    have hw_pos : 0 < width := sub_pos.mpr hab_lt
    let Y : Ω → ℝ := fun ω => (b - Z ω) / width
    have hY_lo : ∀ ω : Ω, 0 ≤ Y ω := fun ω =>
      div_nonneg (sub_nonneg.mpr (hZ_hi ω)) hw_pos.le
    have hY_hi : ∀ ω : Ω, Y ω ≤ 1 := fun ω => by
      dsimp [Y, width]
      rw [div_le_one hw_pos]
      linarith [hZ_lo ω]
    set q : ℝ := (b - μ) / width
    have hμ_lo : a ≤ μ := by
      calc a = ∑ ω : Ω, p ω * a := by rw [← Finset.sum_mul, hp_sum, one_mul]
        _ ≤ ∑ ω : Ω, p ω * Z ω :=
            Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hZ_lo ω) (hp_nn ω)
    have hμ_hi : μ ≤ b := by
      calc ∑ ω : Ω, p ω * Z ω
          ≤ ∑ ω : Ω, p ω * b :=
            Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hZ_hi ω) (hp_nn ω)
        _ = b := by rw [← Finset.sum_mul, hp_sum, one_mul]
    have hq0 : 0 ≤ q := div_nonneg (sub_nonneg.mpr hμ_hi) hw_pos.le
    have hq1 : q ≤ 1 := by
      dsimp [q, width]
      rw [div_le_one hw_pos]
      linarith
    have hY_mean : ∑ ω : Ω, p ω * Y ω = q := by
      dsimp [Y, q]
      have hpt : ∀ ω : Ω, p ω * ((b - Z ω) / width) = (p ω * b - p ω * Z ω) / width :=
        fun ω => by ring
      simp_rw [hpt, ← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
      rfl
    set u : ℝ := lam * width
    have hu_nn : 0 ≤ u := mul_nonneg hlam hw_pos.le
    have hpt_bound : ∀ ω : Ω,
        Real.exp (-lam * (Z ω - μ)) ≤
          Real.exp (-u * q) * ((1 - Y ω) + Y ω * Real.exp u) := by
      intro ω
      have harg : -lam * (Z ω - μ) = -u * q + u * Y ω := by
        dsimp [u, q, Y, width]
        field_simp [hw_pos.ne']
        ring
      rw [harg, Real.exp_add]
      apply mul_le_mul_of_nonneg_left _ (Real.exp_pos (-u * q)).le
      have hconv := exp_convex_two_point (sub_nonneg.mpr (hY_hi ω)) (hY_lo ω)
        (by ring : (1 - Y ω) + Y ω = 1) (u := 0) (v := u)
      simpa [mul_comm] using hconv
    have hsum_cexp :
        ∑ ω : Ω, p ω * Real.exp (-lam * (Z ω - μ)) ≤
          Real.exp (-u * q) * ((1 - q) + q * Real.exp u) := by
      calc ∑ ω : Ω, p ω * Real.exp (-lam * (Z ω - μ))
          ≤ ∑ ω : Ω, p ω * (Real.exp (-u * q) * ((1 - Y ω) + Y ω * Real.exp u)) :=
            Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt_bound ω) (hp_nn ω)
        _ = Real.exp (-u * q) *
              ∑ ω : Ω, (p ω - p ω * Y ω + (p ω * Y ω) * Real.exp u) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun ω _ => by ring
        _ = Real.exp (-u * q) * ((1 - q) + q * Real.exp u) := by
            congr 1
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum,
              hY_mean]
    have hcum := hoeffding_cumulant_bound hq0 hq1 hu_nn
    have hu_sq : u ^ 2 / 8 ≤ lam ^ 2 * R ^ 2 / 2 := by
      dsimp [u]
      have hw_le : width ^ 2 ≤ (2 * R) ^ 2 :=
        pow_le_pow_left₀ hw_pos.le hba 2
      nlinarith [sq_nonneg lam]
    exact hsum_shift.trans (hsum_cexp.trans (hcum.trans (Real.exp_le_exp.mpr hu_sq)))

/-- Centered specialization of `hoeffding_one_step_mgf_le` when `|Z ω - c| ≤ R`. -/
lemma hoeffding_one_step_mgf_of_abs_sub_le
    {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (hp_nn : ∀ ω : Ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    (Z : Ω → ℝ) {c R μ_step lam : ℝ}
    (hR : 0 ≤ R) (habs : ∀ ω : Ω, |Z ω - c| ≤ R)
    (hdrift : μ_step ≤ ∑ ω : Ω, p ω * Z ω)
    (hlam : 0 ≤ lam) :
    ∑ ω : Ω, p ω * Real.exp (-lam * (Z ω - μ_step)) ≤
      Real.exp (lam ^ 2 * R ^ 2 / 2) := by
  refine hoeffding_one_step_mgf_le p hp_nn hp_sum Z (a := c - R) (b := c + R)
    hR (by linarith) (fun ω => ?_) (fun ω => ?_) hdrift hlam
  · linarith [(abs_le.mp (habs ω)).1]
  · linarith [(abs_le.mp (habs ω)).2]

/-- Product probability measure `P_N(ω) = ∏ k : Fin N, p (ω k)` on `N`-step batch sequences. -/
def prodProb {Ω : Type*} (p : Ω → ℝ) (N : ℕ) (ω : Fin N → Ω) : ℝ :=
  ∏ k : Fin N, p (ω k)

lemma prodProb_nonneg {Ω : Type*} {p : Ω → ℝ} (hp_nn : ∀ ω : Ω, 0 ≤ p ω)
    (N : ℕ) (ω : Fin N → Ω) : 0 ≤ prodProb p N ω :=
  Finset.prod_nonneg fun k _ => hp_nn (ω k)

lemma prodProb_sum_eq_one {Ω : Type*} [Fintype Ω] {p : Ω → ℝ}
    (hp_sum : ∑ ω : Ω, p ω = 1) (N : ℕ) :
    ∑ ω : Fin N → Ω, prodProb p N ω = 1 := by
  unfold prodProb
  rw [← Fintype.prod_sum]
  simp [hp_sum]

lemma prodProb_finitePoolBatchProb_eq (n_pool m_s N : ℕ)
    (ω : Fin N → (Fin m_s → Fin n_pool)) :
    prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_s) N ω =
      ((((n_pool ^ m_s) ^ N : ℕ) : ℝ))⁻¹ := by
  unfold prodProb Paper.Ch5.finitePoolBatchProb
  rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, inv_pow, Nat.cast_pow, Nat.cast_pow]

/-- Append one step `ω_last` at index `Fin.last N` to an `N`-step sequence `ω_init`. -/
def snocSeq {N : ℕ} {Ω : Type*} (ω_init : Fin N → Ω) (ω_last : Ω) (k : Fin (N + 1)) : Ω :=
  if hk : k.val < N then ω_init ⟨k.val, hk⟩ else ω_last

@[simp]
lemma snocSeq_castSucc {N : ℕ} {Ω : Type*} (ω_init : Fin N → Ω) (ω_last : Ω) (k : Fin N) :
    snocSeq ω_init ω_last k.castSucc = ω_init k := by
  dsimp [snocSeq]
  simp [k.isLt]

@[simp]
lemma snocSeq_last {N : ℕ} {Ω : Type*} (ω_init : Fin N → Ω) (ω_last : Ω) :
    snocSeq ω_init ω_last (Fin.last N) = ω_last := by
  dsimp [snocSeq, Fin.last]
  simp

/-- Equivalence `(Fin N → Ω) × Ω ≃ (Fin (N + 1) → Ω)` splitting off the final step `Fin.last N`. -/
def snocEquiv (N : ℕ) (Ω : Type*) : (Fin N → Ω) × Ω ≃ (Fin (N + 1) → Ω) where
  toFun x := snocSeq x.1 x.2
  invFun ω := (fun k => ω k.castSucc, ω (Fin.last N))
  left_inv := fun ⟨ω_init, ω_last⟩ => by
    ext k
    · exact snocSeq_castSucc ω_init ω_last k
    · exact snocSeq_last ω_init ω_last
  right_inv := fun ω => by
    funext k
    dsimp [snocSeq]
    split_ifs with hk
    · congr 1
    · refine congrArg ω (Fin.ext ?_)
      dsimp [Fin.last]
      omega

lemma prodProb_snocSeq {Ω : Type*} (p : Ω → ℝ) {N : ℕ}
    (ω_init : Fin N → Ω) (ω_last : Ω) :
    prodProb p (N + 1) (snocSeq ω_init ω_last) = prodProb p N ω_init * p ω_last := by
  unfold prodProb
  rw [Fin.prod_univ_castSucc]
  simp

/-- **Adapted Multi-Step Azuma–Hoeffding MGF Bound (`adapted_azuma_hoeffding_mgf_le`)**:
By induction on horizon `N : ℕ`, for any adapted step-increment family
`Y : Fin N → (Fin N → Ω) → ℝ` where `Y k ω` depends only on `ω 0, ..., ω k`, and at every step
`k` and prefix `ω_pre`, the conditional draw `u ↦ Y k (Function.update ω_pre k u)` lies in an
interval `[a, b]` of width `b - a ≤ 2 * R_step` (`0 ≤ R_step`) with conditional expectation
`≥ μ_step`, the centered MGF telescopes step-by-step:
`∑ ω : Fin N → Ω, prodProb p N ω * exp (-lam * ∑ k, (Y k ω - μ_step)) ≤ exp (N * lam^2 * R_step^2 / 2)`. -/
theorem adapted_azuma_hoeffding_mgf_le
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (p : Ω → ℝ) (hp_nn : ∀ ω : Ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    {N : ℕ} (Y : Fin N → (Fin N → Ω) → ℝ)
    {μ_step R_step lam : ℝ} (hR : 0 ≤ R_step) (hlam : 0 ≤ lam)
    (hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → Ω),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂)
    (hcond : ∀ (k : Fin N) (ω_pre : Fin N → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y k (Function.update ω_pre k u) ∧ Y k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, p u * Y k (Function.update ω_pre k u)) :
    ∑ ω : Fin N → Ω,
      prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) ≤
      Real.exp ((N : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := by
  have hnonempty : Nonempty Ω := by
    by_contra hne
    rw [not_nonempty_iff] at hne
    have h0 : (∑ ω : Ω, p ω) = 0 := Finset.sum_of_isEmpty _
    linarith
  rcases Classical.choice hnonempty with ω₀
  induction N with
  | zero =>
    simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, Real.exp_zero, mul_one,
      Nat.cast_zero, zero_mul, zero_div]
    rw [prodProb_sum_eq_one hp_sum 0]
  | succ M ih =>
    let Y_init : Fin M → (Fin M → Ω) → ℝ :=
      fun k ω_init => Y k.castSucc (snocSeq ω_init ω₀)
    have hY_cast_indep : ∀ (k : Fin M) (ω_init : Fin M → Ω) (ω_last : Ω),
        Y k.castSucc (snocSeq ω_init ω_last) = Y_init k ω_init := by
      intro k ω_init ω_last
      apply hadapt k.castSucc
      intro j hj
      have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
      dsimp [snocSeq]
      simp [hj_lt]
    have hadapt_init : ∀ (k : Fin M) (ω₁ ω₂ : Fin M → Ω),
        (∀ j : Fin M, j.val ≤ k.val → ω₁ j = ω₂ j) → Y_init k ω₁ = Y_init k ω₂ := by
      intro k ω₁ ω₂ hEq
      dsimp [Y_init]
      apply hadapt k.castSucc
      intro j hj
      have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
      dsimp [snocSeq]
      simp only [hj_lt, ↓reduceDIte]
      exact hEq ⟨j.val, hj_lt⟩ hj
    have hupdate_cast : ∀ (k : Fin M) (ω_init : Fin M → Ω) (u : Ω),
        Y_init k (Function.update ω_init k u) =
          Y k.castSucc (Function.update (snocSeq ω_init ω₀) k.castSucc u) := by
      intro k ω_init u
      dsimp [Y_init]
      apply hadapt k.castSucc
      intro j hj
      have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
      by_cases hjk : j.val = k.val
      · have hj_eq : j = k.castSucc := Fin.ext hjk
        have hfin_eq : (⟨j.val, hj_lt⟩ : Fin M) = k := Fin.ext hjk
        rw [hj_eq, Function.update_self]
        dsimp [snocSeq]
        simp [k.isLt]
      · have hj_ne : j ≠ k.castSucc := fun h => hjk (congrArg Fin.val h)
        have hfin_ne : (⟨j.val, hj_lt⟩ : Fin M) ≠ k := fun h => hjk (congrArg Fin.val h)
        rw [Function.update_of_ne hj_ne]
        dsimp [snocSeq]
        simp [hj_lt, Function.update_of_ne hfin_ne]
    have hcond_init : ∀ (k : Fin M) (ω_init : Fin M → Ω),
        ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
          (∀ u : Ω, a ≤ Y_init k (Function.update ω_init k u) ∧
            Y_init k (Function.update ω_init k u) ≤ b) ∧
          μ_step ≤ ∑ u : Ω, p u * Y_init k (Function.update ω_init k u) := by
      intro k ω_init
      obtain ⟨a, b, hba, hbounds, hdrift⟩ := hcond k.castSucc (snocSeq ω_init ω₀)
      refine ⟨a, b, hba, fun u => ?_, ?_⟩
      · rw [hupdate_cast]
        exact hbounds u
      · simp_rw [hupdate_cast]
        exact hdrift
    have hih := ih Y_init hadapt_init hcond_init
    have hupdate_last : ∀ (ω_init : Fin M → Ω) (u : Ω),
        Function.update (snocSeq ω_init ω₀) (Fin.last M) u = snocSeq ω_init u := by
      intro ω_init u
      funext j
      by_cases hj : j.val < M
      · have hj_ne : j ≠ Fin.last M := by
          intro h
          have : j.val = M := congrArg Fin.val h
          omega
        rw [Function.update_of_ne hj_ne]
        dsimp [snocSeq]
        simp [hj]
      · have hj_eq : j = Fin.last M := by
          apply Fin.ext
          dsimp [Fin.last]
          omega
        rw [hj_eq, Function.update_self, snocSeq_last]
    have hlast_step : ∀ ω_init : Fin M → Ω,
        ∑ u : Ω, p u * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init u) - μ_step)) ≤
          Real.exp (lam ^ 2 * R_step ^ 2 / 2) := by
      intro ω_init
      obtain ⟨a, b, hba, hbounds, hdrift⟩ := hcond (Fin.last M) (snocSeq ω_init ω₀)
      simp_rw [hupdate_last] at hbounds hdrift
      exact hoeffding_one_step_mgf_le p hp_nn hp_sum
        (fun u => Y (Fin.last M) (snocSeq ω_init u)) hR hba
        (fun u => (hbounds u).1) (fun u => (hbounds u).2) hdrift hlam
    rw [← Equiv.sum_comp (snocEquiv M Ω), Fintype.sum_prod_type]
    have hfactor : ∀ ω_init : Fin M → Ω,
        (∑ u : Ω,
          prodProb p (M + 1) (snocSeq ω_init u) *
            Real.exp (-lam * ∑ k : Fin (M + 1), (Y k (snocSeq ω_init u) - μ_step))) =
          (prodProb p M ω_init *
            Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            (∑ u : Ω, p u * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init u) - μ_step))) := by
      intro ω_init
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun u _ => ?_
      rw [prodProb_snocSeq, Fin.sum_univ_castSucc]
      have hprefix_eq :
          ∑ k : Fin M, (Y k.castSucc (snocSeq ω_init u) - μ_step) =
            ∑ k : Fin M, (Y_init k ω_init - μ_step) :=
        Finset.sum_congr rfl fun k _ => by rw [hY_cast_indep]
      rw [hprefix_eq, mul_add, Real.exp_add]
      ring
    dsimp [snocEquiv]
    simp_rw [hfactor]
    calc ∑ ω_init : Fin M → Ω,
          (prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            (∑ u : Ω, p u * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init u) - μ_step)))
        ≤ ∑ ω_init : Fin M → Ω,
            (prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
              Real.exp (lam ^ 2 * R_step ^ 2 / 2) := by
          refine Finset.sum_le_sum fun ω_init _ => ?_
          exact mul_le_mul_of_nonneg_left (hlast_step ω_init)
            (mul_nonneg (prodProb_nonneg hp_nn M ω_init) (Real.exp_pos _).le)
      _ = (∑ ω_init : Fin M → Ω,
            prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            Real.exp (lam ^ 2 * R_step ^ 2 / 2) := (Finset.sum_mul _ _ _).symm
      _ ≤ Real.exp ((M : ℝ) * lam ^ 2 * R_step ^ 2 / 2) *
            Real.exp (lam ^ 2 * R_step ^ 2 / 2) :=
          mul_le_mul_of_nonneg_right hih (Real.exp_pos _).le
      _ = Real.exp (((M + 1 : ℕ) : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := by
          rw [← Real.exp_add]
          congr 1
          push_cast
          ring

/-- **Adapted Multi-Step Azuma–Hoeffding Exponential Lower-Tail Bound
(`adapted_azuma_hoeffding_lower_tail`)**:
Optimizes `lam := Δ_tot / (N * R_step^2) ≥ 0` in `adapted_azuma_hoeffding_mgf_le` to bound the
probability of any lower-tail deviation `∑ k, Y k ω ≤ N * μ_step - Δ_tot` by
`exp (- Δ_tot^2 / (2 * N * R_step^2))`. -/
theorem adapted_azuma_hoeffding_lower_tail
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (p : Ω → ℝ) (hp_nn : ∀ ω : Ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    {N : ℕ} (hN : 1 ≤ N) (Y : Fin N → (Fin N → Ω) → ℝ)
    {μ_step R_step Δ_tot : ℝ} (hR : 0 < R_step) (hΔ : 0 ≤ Δ_tot)
    (hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → Ω),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂)
    (hcond : ∀ (k : Fin N) (ω_pre : Fin N → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y k (Function.update ω_pre k u) ∧ Y k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, p u * Y k (Function.update ω_pre k u))
    (E_fail : Finset (Fin N → Ω))
    (hE_fail : ∀ ω ∈ E_fail, ∑ k : Fin N, Y k ω ≤ (N : ℝ) * μ_step - Δ_tot) :
    ∑ ω ∈ E_fail, prodProb p N ω ≤
      Real.exp (-(Δ_tot ^ 2 / (2 * (N : ℝ) * R_step ^ 2))) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hden_pos : 0 < (N : ℝ) * R_step ^ 2 := mul_pos hN_pos (sq_pos_of_pos hR)
  set lam : ℝ := Δ_tot / ((N : ℝ) * R_step ^ 2)
  have hlam_nn : 0 ≤ lam := div_nonneg hΔ hden_pos.le
  have hmgf := adapted_azuma_hoeffding_mgf_le p hp_nn hp_sum Y hR.le hlam_nn hadapt hcond
  have hmarkov_pt : ∀ ω ∈ E_fail,
      prodProb p N ω * Real.exp (lam * Δ_tot) ≤
        prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) := by
    intro ω hω
    apply mul_le_mul_of_nonneg_left _ (prodProb_nonneg hp_nn N ω)
    apply Real.exp_le_exp.mpr
    have hsum_sub :
        ∑ k : Fin N, (Y k ω - μ_step) = (∑ k : Fin N, Y k ω) - (N : ℝ) * μ_step := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
    have hdev : Δ_tot ≤ -(∑ k : Fin N, (Y k ω - μ_step)) := by
      rw [hsum_sub]
      linarith [hE_fail ω hω]
    have hmul := mul_le_mul_of_nonneg_left hdev hlam_nn
    linarith
  have hmarkov :
      (∑ ω ∈ E_fail, prodProb p N ω) * Real.exp (lam * Δ_tot) ≤
        Real.exp ((N : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := by
    calc (∑ ω ∈ E_fail, prodProb p N ω) * Real.exp (lam * Δ_tot)
        = ∑ ω ∈ E_fail, prodProb p N ω * Real.exp (lam * Δ_tot) := Finset.sum_mul _ _ _
      _ ≤ ∑ ω ∈ E_fail, prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) :=
          Finset.sum_le_sum hmarkov_pt
      _ ≤ ∑ ω : Fin N → Ω,
            prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) :=
          Finset.sum_le_univ_sum_of_nonneg fun ω =>
            mul_nonneg (prodProb_nonneg hp_nn N ω) (Real.exp_pos _).le
      _ ≤ Real.exp ((N : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := hmgf
  have hshift := mul_le_mul_of_nonneg_right hmarkov (Real.exp_pos (-(lam * Δ_tot))).le
  rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one] at hshift
  refine hshift.trans ?_
  rw [← Real.exp_add]
  apply Real.exp_le_exp.mpr
  dsimp [lam]
  have hEq :
      (N : ℝ) * (Δ_tot / ((N : ℝ) * R_step ^ 2)) ^ 2 * R_step ^ 2 / 2 +
          -(Δ_tot / ((N : ℝ) * R_step ^ 2) * Δ_tot) =
        -(Δ_tot ^ 2 / (2 * (N : ℝ) * R_step ^ 2)) := by
    field_simp [hN_pos.ne', hR.ne']
    ring
  linarith

/-- Causal `N`-step stochastic trajectory driven by mini-batch sequence `ω : Fin N → Ω`. -/
def prefixStochTraj {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S) {N : ℕ}
    (ω : Fin N → Ω) : ∀ k : ℕ, k ≤ N → S
  | 0, _ => s₀
  | k + 1, hk =>
      step k (prefixStochTraj step s₀ ω k (Nat.le_of_succ_le hk))
        (ω ⟨k, Nat.lt_of_succ_le hk⟩)

lemma prefixStochTraj_congr {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S) {N : ℕ}
    {ω₁ ω₂ : Fin N → Ω} :
    ∀ (k : ℕ) (hk : k ≤ N),
      (∀ j : Fin N, j.val < k → ω₁ j = ω₂ j) →
      prefixStochTraj step s₀ ω₁ k hk = prefixStochTraj step s₀ ω₂ k hk
  | 0, _, _ => rfl
  | k + 1, hk, hpre => by
      dsimp [prefixStochTraj]
      have hprev := prefixStochTraj_congr step s₀ k (Nat.le_of_succ_le hk)
        (fun j hj => hpre j (Nat.lt_succ_of_lt hj))
      have hcur : ω₁ ⟨k, Nat.lt_of_succ_le hk⟩ = ω₂ ⟨k, Nat.lt_of_succ_le hk⟩ :=
        hpre ⟨k, Nat.lt_of_succ_le hk⟩ (Nat.lt_succ_self k)
      rw [hprev, hcur]

/-- **Theorem G3-A1 (`stochastic_multistep_margin_hitting_high_prob`, Discharging Deterministic `hm_grow`)**:
Genuine multi-step product-measure (`1 - δ`) trajectory closure over `N`-step mini-batch draws
`ω ∈ Fin N → (Fin m_s → Fin n_pool)` (`1 ≤ n_pool`, `1 ≤ m_s`) for an actual realized stochastic
mini-batch trajectory `θ_k(ω) = prefixStochTraj step θ_start ω k hk` whose positive SNR drift
`E_u[Δm k θ u] ≥ η * (β_s / 2)` holds while `m_obs θ < γ₀`, and whose post-saturation dynamics
follow CE notch retention:
1. **Sub-Gaussian hitting-failure tail**:
   `noHitEvent.card / ((n_pool ^ m_s) ^ N) ≤ exp (- (N * (η * (β_s / 4))^2 / (2 * R_step^2))) ≤ δ`;
2. **High-probability (`≥ 1 - δ`) realized hitting & post-hit CE notch retention**:
   for every realized `ω ∈ goodEvent` (measure `≥ 1 - δ`), there exists `k_hit ≤ N` with
   `γ₀ ≤ m_obs (θ_{k_hit}(ω))`, and at step `N`,
   `M_buf - η * κ_ret ≤ m_obs (θ_N(ω))` and `1 - ceProb (m_obs (θ_N(ω))) ≤ exp (-(M_buf - η * κ_ret))`. -/
theorem stochastic_multistep_margin_hitting_high_prob
    {S : Type*} {n_pool m_s N : ℕ}
    (hn_pool : 1 ≤ n_pool) (_hm_s : 1 ≤ m_s)
    (step : ℕ → S → (Fin m_s → Fin n_pool) → S)
    (θ_start : S) (m_obs : S → ℝ)
    (Δm : ℕ → S → (Fin m_s → Fin n_pool) → ℝ)
    {γ₀ η β_s m_low R_step δ g_self κ_ret M_buf : ℝ}
    (hη : 0 < η) (hβ_s : 0 < β_s) (hR : 0 < R_step)
    (hδ_pos : 0 < δ) (_hδ_le : δ ≤ 1)
    (hm_start : m_low ≤ m_obs θ_start)
    (hN_drift : Paper.Ch5Bridge5C.discreteStageStepCount γ₀ η m_low (β_s / 4) ≤ N)
    (hN_conf : 2 * R_step ^ 2 * Real.log (1 / δ) / (η * (β_s / 4)) ^ 2 ≤ (N : ℝ))
    (hstep_grow : ∀ (k : ℕ) (θ : S) (u : Fin m_s → Fin n_pool),
      k < N → m_obs θ < γ₀ → m_obs θ + Δm k θ u ≤ m_obs (step k θ u))
    (hcond_snr : ∀ (k : ℕ) (θ : S),
      k < N → m_obs θ < γ₀ →
      (∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Fin m_s → Fin n_pool, a ≤ Δm k θ u ∧ Δm k θ u ≤ b)) ∧
      η * (β_s / 2) ≤
        ∑ u : Fin m_s → Fin n_pool, Paper.Ch5.finitePoolBatchProb n_pool m_s u * Δm k θ u)
    (hg_self : 0 < g_self) (hκ_ret : 0 ≤ κ_ret)
    (hM_buf_le : M_buf ≤ γ₀)
    (hrepair : κ_ret ≤ g_self * (1 - Paper.Ch5Bridge5C.ceProb M_buf))
    (hbuf : η * κ_ret < M_buf)
    (hstep_ret : ∀ (k : ℕ) (θ : S) (u : Fin m_s → Fin n_pool),
      k < N →
      m_obs θ + η * (g_self * (1 - Paper.Ch5Bridge5C.ceProb (m_obs θ)) - κ_ret) ≤
        m_obs (step k θ u)) :
    let Ω := Fin m_s → Fin n_pool
    let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_s) N
    let totalCard : ℝ := (((n_pool ^ m_s) ^ N : ℕ) : ℝ)
    let noHitEvent : Finset (Fin N → Ω) :=
      Finset.univ.filter (fun ω : Fin N → Ω =>
        ∀ (k : ℕ) (hk : k ≤ N), m_obs (prefixStochTraj step θ_start ω k hk) < γ₀)
    let goodEvent : Finset (Fin N → Ω) := Finset.univ \ noHitEvent
    ((noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
      (noHitEvent.card : ℝ) / totalCard ≤
        Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) ∧
      (noHitEvent.card : ℝ) / totalCard ≤ δ) ∧
    (1 - δ ≤ (goodEvent.card : ℝ) / totalCard ∧
      ∀ ω ∈ goodEvent,
        (∃ (k_hit : ℕ) (hk : k_hit ≤ N),
          γ₀ ≤ m_obs (prefixStochTraj step θ_start ω k_hit hk)) ∧
        M_buf - η * κ_ret ≤ m_obs (prefixStochTraj step θ_start ω N le_rfl) ∧
        1 - Paper.Ch5Bridge5C.ceProb (m_obs (prefixStochTraj step θ_start ω N le_rfl)) ≤
          Real.exp (-(M_buf - η * κ_ret))) := by
  classical
  intro Ω P_N totalCard noHitEvent goodEvent
  have hN_ge1 : 1 ≤ N := le_trans (le_max_left 1 _) hN_drift
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN_ge1)
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn_pool)
  have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_s := pow_pos hn_pos m_s
  have htot_pos : 0 < totalCard := by
    dsimp [totalCard]
    rw [Nat.cast_pow, Nat.cast_pow]
    exact pow_pos hnm_pos N
  let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n_pool m_s
  have hp_nn : ∀ u : Ω, 0 ≤ p u := fun _ => inv_nonneg.mpr hnm_pos.le
  have hp_sum : ∑ u : Ω, p u = 1 := by
    dsimp [p, Paper.Ch5.finitePoolBatchProb, Ω]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  set μ_step : ℝ := η * (β_s / 2)
  let Y_tilde : Fin N → (Fin N → Ω) → ℝ := fun k ω =>
    let θ_k := prefixStochTraj step θ_start ω k.val (Nat.le_of_lt k.isLt)
    if m_obs θ_k < γ₀ then Δm k.val θ_k (ω k) else μ_step
  have hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → Ω),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y_tilde k ω₁ = Y_tilde k ω₂ := by
    intro k ω₁ ω₂ hEq
    dsimp [Y_tilde]
    have hθ_eq :
        prefixStochTraj step θ_start ω₁ k.val (Nat.le_of_lt k.isLt) =
          prefixStochTraj step θ_start ω₂ k.val (Nat.le_of_lt k.isLt) :=
      prefixStochTraj_congr step θ_start k.val (Nat.le_of_lt k.isLt)
        (fun j hj => hEq j (Nat.le_of_lt hj))
    have hcur : ω₁ k = ω₂ k := hEq k le_rfl
    rw [hθ_eq, hcur]
  have hcond : ∀ (k : Fin N) (ω_pre : Fin N → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y_tilde k (Function.update ω_pre k u) ∧
          Y_tilde k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, p u * Y_tilde k (Function.update ω_pre k u) := by
    intro k ω_pre
    set θ_k := prefixStochTraj step θ_start ω_pre k.val (Nat.le_of_lt k.isLt)
    have hθ_upd : ∀ u : Ω,
        prefixStochTraj step θ_start (Function.update ω_pre k u) k.val (Nat.le_of_lt k.isLt) =
          θ_k := by
      intro u
      apply prefixStochTraj_congr
      intro j hj
      have hjk : j ≠ k := fun h => Nat.ne_of_lt hj (congrArg Fin.val h)
      exact Function.update_of_ne hjk u ω_pre
    by_cases hlt : m_obs θ_k < γ₀
    · obtain ⟨⟨a, b, hba, hab⟩, hsnr⟩ := hcond_snr k.val θ_k k.isLt hlt
      have heval : ∀ u : Ω, Y_tilde k (Function.update ω_pre k u) = Δm k.val θ_k u := by
        intro u
        dsimp [Y_tilde]
        simp only [hθ_upd u, hlt, ↓reduceIte, Function.update_self]
      refine ⟨a, b, hba, fun u => ?_, ?_⟩
      · rw [heval u]; exact hab u
      · simp_rw [heval]; exact hsnr
    · have heval : ∀ u : Ω, Y_tilde k (Function.update ω_pre k u) = μ_step := by
        intro u
        dsimp [Y_tilde]
        simp only [hθ_upd u, hlt, ↓reduceIte]
      refine ⟨μ_step, μ_step, by linarith, fun u => by rw [heval u]; exact ⟨le_rfl, le_rfl⟩, ?_⟩
      simp_rw [heval, ← Finset.sum_mul, hp_sum, one_mul]
      exact le_rfl
  set Δ_tot : ℝ := (N : ℝ) * (η * (β_s / 4))
  have hΔ_nn : 0 ≤ Δ_tot := by positivity
  have hN_ceil_le : Nat.ceil ((γ₀ - m_low) / (η * (β_s / 4))) ≤ N :=
    le_trans (le_max_right 1 _) hN_drift
  have hrate4_pos : 0 < η * (β_s / 4) := by positivity
  have hgap_le_Δ : γ₀ - m_low ≤ Δ_tot := by
    have h1 : (γ₀ - m_low) / (η * (β_s / 4)) ≤ (N : ℝ) :=
      le_trans (Nat.le_ceil _) (by exact_mod_cast hN_ceil_le)
    exact (div_le_iff₀ hrate4_pos).mp h1
  have hnoHit_dev : ∀ ω ∈ noHitEvent, ∑ k : Fin N, Y_tilde k ω ≤ (N : ℝ) * μ_step - Δ_tot := by
    intro ω hω
    have hno : ∀ (k : ℕ) (hk : k ≤ N), m_obs (prefixStochTraj step θ_start ω k hk) < γ₀ :=
      (Finset.mem_filter.mp hω).2
    have htele : ∀ (m : ℕ) (hm : m ≤ N),
        m_obs θ_start +
            ∑ k : Fin N, (if k.val < m then Y_tilde k ω else 0) ≤
          m_obs (prefixStochTraj step θ_start ω m hm) := by
      intro m
      induction m with
      | zero =>
        intro _
        simp [prefixStochTraj]
      | succ m ihm =>
        intro hm1
        have hm_le : m ≤ N := Nat.le_of_succ_le hm1
        have hm_lt : m < N := Nat.lt_of_succ_le hm1
        have hprev := ihm hm_le
        let k_m : Fin N := ⟨m, hm_lt⟩
        have hsum_split :
            (∑ k : Fin N, if k.val < m + 1 then Y_tilde k ω else 0) =
              (∑ k : Fin N, if k.val < m then Y_tilde k ω else 0) + Y_tilde k_m ω := by
          have hpt : ∀ k : Fin N,
              (if k.val < m + 1 then Y_tilde k ω else 0) =
                (if k.val < m then Y_tilde k ω else 0) +
                  (if k = k_m then Y_tilde k ω else 0) := by
            intro k
            by_cases hlt_m : k.val < m
            · have hlt_m1 : k.val < m + 1 := Nat.lt_succ_of_lt hlt_m
              have hne : k ≠ k_m := fun h => Nat.ne_of_lt hlt_m (congrArg Fin.val h)
              simp only [hlt_m, hlt_m1, hne, ↓reduceIte, add_zero]
            · by_cases heq_m : k.val = m
              · have hlt_m1 : k.val < m + 1 := by omega
                have heq_fin : k = k_m := Fin.ext heq_m
                simp only [hlt_m, hlt_m1, ↓reduceIte, zero_add]; simp only [heq_fin, ↓reduceIte]
              · have hnot1 : ¬ k.val < m + 1 := by omega
                have hne : k ≠ k_m := fun h => heq_m (congrArg Fin.val h)
                simp only [hlt_m, hnot1, hne, ↓reduceIte, add_zero]
          simp_rw [hpt]
          rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
          simp only [Finset.mem_univ, ↓reduceIte]
        rw [hsum_split]
        have hY_km :
            Y_tilde k_m ω =
              Δm m (prefixStochTraj step θ_start ω m hm_le) (ω k_m) := by
          dsimp [Y_tilde, k_m]
          have hlt_cur := hno m hm_le
          simp only [hlt_cur, ↓reduceIte]
        rw [hY_km]
        have hstep_m := hstep_grow m (prefixStochTraj step θ_start ω m hm_le) (ω k_m)
          hm_lt (hno m hm_le)
        dsimp [prefixStochTraj]
        linarith
    have hfull := htele N le_rfl
    have hsum_all :
        (∑ k : Fin N, if k.val < N then Y_tilde k ω else 0) = ∑ k : Fin N, Y_tilde k ω :=
      Finset.sum_congr rfl fun k _ => by simp [k.isLt]
    rw [hsum_all] at hfull
    have hlt_end : m_obs (prefixStochTraj step θ_start ω N le_rfl) < γ₀ := hno N le_rfl
    have hsum_lt : ∑ k : Fin N, Y_tilde k ω < Δ_tot := by linarith
    have hμ_sub : (N : ℝ) * μ_step - Δ_tot = Δ_tot := by
      dsimp [μ_step, Δ_tot]; ring
    linarith
  have htail := adapted_azuma_hoeffding_lower_tail p hp_nn hp_sum hN_ge1 Y_tilde hR hΔ_nn
    hadapt hcond noHitEvent hnoHit_dev
  have hcard_eq : ∀ E : Finset (Fin N → Ω),
      (E.card : ℝ) / totalCard = ∑ ω ∈ E, P_N ω := by
    intro E
    dsimp [P_N]
    simp_rw [prodProb_finitePoolBatchProb_eq n_pool m_s N]
    rw [Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]
  have hexp_simp :
      -(Δ_tot ^ 2 / (2 * (N : ℝ) * R_step ^ 2)) =
        -((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)) := by
    dsimp [Δ_tot]
    field_simp [hN_pos.ne', hR.ne']
  rw [hexp_simp] at htail
  have htail_le_δ :
      Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) ≤ δ := by
    have hsq_pos : 0 < (η * (β_s / 4)) ^ 2 := sq_pos_of_pos hrate4_pos
    have h2R_pos : 0 < 2 * R_step ^ 2 := by positivity
    have hmul1 : 2 * R_step ^ 2 * Real.log (1 / δ) ≤ (N : ℝ) * (η * (β_s / 4)) ^ 2 :=
      (div_le_iff₀ hsq_pos).mp hN_conf
    have hlog_le : Real.log (1 / δ) ≤ (N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2) := by
      rw [le_div_iff₀ h2R_pos]
      linarith
    have hneg_le : -((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)) ≤ Real.log δ := by
      have hlog_inv : Real.log (1 / δ) = -Real.log δ := by
        rw [one_div, Real.log_inv]
      linarith
    calc Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)))
        ≤ Real.exp (Real.log δ) := Real.exp_le_exp.mpr hneg_le
      _ = δ := Real.exp_log hδ_pos
  have hnoHit_prob : (noHitEvent.card : ℝ) / totalCard ≤
      Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) := by
    rw [hcard_eq noHitEvent]
    exact htail
  have hnoHit_δ : (noHitEvent.card : ℝ) / totalCard ≤ δ := hnoHit_prob.trans htail_le_δ
  have huniv_div : ((Finset.univ : Finset (Fin N → Ω)).card : ℝ) / totalCard = 1 := by
    rw [hcard_eq Finset.univ]
    exact prodProb_sum_eq_one hp_sum N
  have hgood_prob : 1 - δ ≤ (goodEvent.card : ℝ) / totalCard := by
    have hpart_nat :
        goodEvent.card + noHitEvent.card = (Finset.univ : Finset (Fin N → Ω)).card := by
      dsimp [goodEvent]
      exact Finset.card_sdiff_add_card_eq_card (Finset.subset_univ noHitEvent)
    have hpart_real :
        (goodEvent.card : ℝ) + (noHitEvent.card : ℝ) =
          ((Finset.univ : Finset (Fin N → Ω)).card : ℝ) := by
      exact_mod_cast hpart_nat
    have hdiv_sum :
        (goodEvent.card : ℝ) / totalCard + (noHitEvent.card : ℝ) / totalCard = 1 := by
      rw [← add_div, hpart_real, huniv_div]
    linarith
  refine ⟨⟨hcard_eq noHitEvent, hnoHit_prob, hnoHit_δ⟩, hgood_prob, ?_⟩
  intro ω hω_good
  have hω_not_fail : ω ∉ noHitEvent := (Finset.mem_sdiff.mp hω_good).2
  have hex_hit : ∃ (k_hit : ℕ) (hk : k_hit ≤ N),
      γ₀ ≤ m_obs (prefixStochTraj step θ_start ω k_hit hk) := by
    by_contra hno
    apply hω_not_fail
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ ω, fun k hk => ?_⟩
    by_contra hge
    exact hno ⟨k, hk, not_lt.mp hge⟩
  rcases hex_hit with ⟨k_hit, hk_hit, hhit_ge⟩
  -- Extend m_obs(θ_t(ω)) past t = N by self-repairing steps to apply `ce_notch_retention_uniform`
  let m_ext : ℕ → ℝ := fun t =>
    Nat.recOn t (m_obs θ_start) (fun n acc =>
      if hn1 : n + 1 ≤ N then
        m_obs (prefixStochTraj step θ_start ω (n + 1) hn1)
      else
        acc + η * (g_self * (1 - Paper.Ch5Bridge5C.ceProb acc) - κ_ret))
  have hm_ext_eq : ∀ (t : ℕ) (ht : t ≤ N),
      m_ext t = m_obs (prefixStochTraj step θ_start ω t ht) := by
    intro t
    cases t with
    | zero =>
      intro _
      rfl
    | succ n =>
      intro hn1
      dsimp [m_ext]
      simp only [hn1, ↓reduceDIte]
  have hm_ext_step : ∀ t : ℕ, k_hit ≤ t →
      m_ext t + η * (g_self * (1 - Paper.Ch5Bridge5C.ceProb (m_ext t)) - κ_ret) ≤
        m_ext (t + 1) := by
    intro t _
    by_cases ht1 : t + 1 ≤ N
    · have ht_le : t ≤ N := Nat.le_of_succ_le ht1
      have ht_lt : t < N := Nat.lt_of_succ_le ht1
      have hnext : m_ext (t + 1) = m_obs (prefixStochTraj step θ_start ω (t + 1) ht1) :=
        hm_ext_eq (t + 1) ht1
      rw [hm_ext_eq t ht_le, hnext]
      dsimp [prefixStochTraj]
      exact hstep_ret t (prefixStochTraj step θ_start ω t ht_le) (ω ⟨t, ht_lt⟩) ht_lt
    · change m_ext t + η * (g_self * (1 - Paper.Ch5Bridge5C.ceProb (m_ext t)) - κ_ret) ≤
          (if hn1 : t + 1 ≤ N then
            m_obs (prefixStochTraj step θ_start ω (t + 1) hn1)
          else
            m_ext t + η * (g_self * (1 - Paper.Ch5Bridge5C.ceProb (m_ext t)) - κ_ret))
      simp only [ht1, ↓reduceDIte]; exact le_rfl
  have hinit_ext : γ₀ ≤ m_ext k_hit := by
    rw [hm_ext_eq k_hit hk_hit]
    exact hhit_ge
  have hret := Paper.Ch5Bridge5C.ce_notch_retention_uniform hη hg_self hκ_ret hM_buf_le hrepair
    hbuf hinit_ext hm_ext_step
  have hat_N := hret.2 (N - k_hit)
  have hshift : k_hit + (N - k_hit) = N := Nat.add_sub_of_le hk_hit
  rw [hshift, hm_ext_eq N le_rfl] at hat_N
  exact ⟨⟨k_hit, hk_hit, hhit_ge⟩, hat_N.1, hat_N.2⟩

/-- **Theorem G3-A2 (`stochastic_multistep_unstopped_margin_growth_high_prob`)**:
Direct unstopped multi-step trajectory growth bound: when conditional SNR drift
`E_u[Δm k θ u] ≥ η * (β_s / 2)` and step range `≤ 2 * R_step` hold across all `N` steps, the
realized stochastic mini-batch trajectory achieves
`m_obs (θ_N(ω)) ≥ m_obs θ_start + N * (η * (β_s / 4)) ≥ γ₀`
with probability at least `1 - exp (- (N * (η * (β_s / 4))^2 / (2 * R_step^2))) ≥ 1 - δ`. -/
theorem stochastic_multistep_unstopped_margin_growth_high_prob
    {S : Type*} {n_pool m_s N : ℕ}
    (hn_pool : 1 ≤ n_pool) (_hm_s : 1 ≤ m_s)
    (step : ℕ → S → (Fin m_s → Fin n_pool) → S)
    (θ_start : S) (m_obs : S → ℝ)
    (Δm : ℕ → S → (Fin m_s → Fin n_pool) → ℝ)
    {γ₀ η β_s m_low R_step δ : ℝ}
    (hη : 0 < η) (hβ_s : 0 < β_s) (hR : 0 < R_step)
    (hδ_pos : 0 < δ) (_hδ_le : δ ≤ 1)
    (hm_start : m_low ≤ m_obs θ_start)
    (hN_drift : Paper.Ch5Bridge5C.discreteStageStepCount γ₀ η m_low (β_s / 4) ≤ N)
    (hN_conf : 2 * R_step ^ 2 * Real.log (1 / δ) / (η * (β_s / 4)) ^ 2 ≤ (N : ℝ))
    (hstep_grow : ∀ (k : ℕ) (θ : S) (u : Fin m_s → Fin n_pool),
      k < N → m_obs θ + Δm k θ u ≤ m_obs (step k θ u))
    (hcond_snr : ∀ (k : ℕ) (θ : S),
      k < N →
      (∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Fin m_s → Fin n_pool, a ≤ Δm k θ u ∧ Δm k θ u ≤ b)) ∧
      η * (β_s / 2) ≤
        ∑ u : Fin m_s → Fin n_pool, Paper.Ch5.finitePoolBatchProb n_pool m_s u * Δm k θ u) :
    let Ω := Fin m_s → Fin n_pool
    let totalCard : ℝ := (((n_pool ^ m_s) ^ N : ℕ) : ℝ)
    let failEvent : Finset (Fin N → Ω) :=
      Finset.univ.filter (fun ω : Fin N → Ω =>
        m_obs (prefixStochTraj step θ_start ω N le_rfl) <
          m_obs θ_start + (N : ℝ) * (η * (β_s / 4)))
    let goodEvent : Finset (Fin N → Ω) := Finset.univ \ failEvent
    (failEvent.card : ℝ) / totalCard ≤
      Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) ∧
    (failEvent.card : ℝ) / totalCard ≤ δ ∧
    1 - δ ≤ (goodEvent.card : ℝ) / totalCard ∧
    ∀ ω ∈ goodEvent,
      m_obs θ_start + (N : ℝ) * (η * (β_s / 4)) ≤
        m_obs (prefixStochTraj step θ_start ω N le_rfl) ∧
      γ₀ ≤ m_obs (prefixStochTraj step θ_start ω N le_rfl) := by
  classical
  intro Ω totalCard failEvent goodEvent
  have hN_ge1 : 1 ≤ N := le_trans (le_max_left 1 _) hN_drift
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN_ge1)
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn_pool)
  have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_s := pow_pos hn_pos m_s
  let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n_pool m_s
  have hp_nn : ∀ u : Ω, 0 ≤ p u := fun _ => inv_nonneg.mpr hnm_pos.le
  have hp_sum : ∑ u : Ω, p u = 1 := by
    dsimp [p, Paper.Ch5.finitePoolBatchProb, Ω]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  set μ_step : ℝ := η * (β_s / 2)
  let Y : Fin N → (Fin N → Ω) → ℝ := fun k ω =>
    Δm k.val (prefixStochTraj step θ_start ω k.val (Nat.le_of_lt k.isLt)) (ω k)
  have hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → Ω),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂ := by
    intro k ω₁ ω₂ hEq
    dsimp [Y]
    have hθ_eq := prefixStochTraj_congr step θ_start k.val (Nat.le_of_lt k.isLt)
      (fun j hj => hEq j (Nat.le_of_lt hj))
    rw [hθ_eq, hEq k le_rfl]
  have hcond : ∀ (k : Fin N) (ω_pre : Fin N → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y k (Function.update ω_pre k u) ∧ Y k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, p u * Y k (Function.update ω_pre k u) := by
    intro k ω_pre
    set θ_k := prefixStochTraj step θ_start ω_pre k.val (Nat.le_of_lt k.isLt)
    have heval : ∀ u : Ω, Y k (Function.update ω_pre k u) = Δm k.val θ_k u := by
      intro u
      dsimp [Y]
      have hθ_upd :
          prefixStochTraj step θ_start (Function.update ω_pre k u) k.val (Nat.le_of_lt k.isLt) =
            θ_k := by
        apply prefixStochTraj_congr
        intro j hj
        have hjk : j ≠ k := fun h => Nat.ne_of_lt hj (congrArg Fin.val h)
        exact Function.update_of_ne hjk u ω_pre
      rw [hθ_upd, Function.update_self]
    obtain ⟨⟨a, b, hba, hab⟩, hsnr⟩ := hcond_snr k.val θ_k k.isLt
    refine ⟨a, b, hba, fun u => ?_, ?_⟩
    · rw [heval u]; exact hab u
    · simp_rw [heval]; exact hsnr
  set Δ_tot : ℝ := (N : ℝ) * (η * (β_s / 4))
  have hΔ_nn : 0 ≤ Δ_tot := by positivity
  have hrate4_pos : 0 < η * (β_s / 4) := by positivity
  have hN_ceil_le : Nat.ceil ((γ₀ - m_low) / (η * (β_s / 4))) ≤ N :=
    le_trans (le_max_right 1 _) hN_drift
  have hgap_le_Δ : γ₀ - m_low ≤ Δ_tot := by
    have h1 : (γ₀ - m_low) / (η * (β_s / 4)) ≤ (N : ℝ) :=
      le_trans (Nat.le_ceil _) (by exact_mod_cast hN_ceil_le)
    exact (div_le_iff₀ hrate4_pos).mp h1
  have hfail_dev : ∀ ω ∈ failEvent, ∑ k : Fin N, Y k ω ≤ (N : ℝ) * μ_step - Δ_tot := by
    intro ω hω
    have hlt_end := (Finset.mem_filter.mp hω).2
    have htele : ∀ (m : ℕ) (hm : m ≤ N),
        m_obs θ_start + ∑ k : Fin N, (if k.val < m then Y k ω else 0) ≤
          m_obs (prefixStochTraj step θ_start ω m hm) := by
      intro m
      induction m with
      | zero => intro _; simp [prefixStochTraj]
      | succ m ihm =>
        intro hm1
        have hm_le : m ≤ N := Nat.le_of_succ_le hm1
        have hm_lt : m < N := Nat.lt_of_succ_le hm1
        have hprev := ihm hm_le
        let k_m : Fin N := ⟨m, hm_lt⟩
        have hsum_split :
            (∑ k : Fin N, if k.val < m + 1 then Y k ω else 0) =
              (∑ k : Fin N, if k.val < m then Y k ω else 0) + Y k_m ω := by
          have hpt : ∀ k : Fin N,
              (if k.val < m + 1 then Y k ω else 0) =
                (if k.val < m then Y k ω else 0) + (if k = k_m then Y k ω else 0) := by
            intro k
            by_cases hlt_m : k.val < m
            · have hlt_m1 : k.val < m + 1 := Nat.lt_succ_of_lt hlt_m
              have hne : k ≠ k_m := fun h => Nat.ne_of_lt hlt_m (congrArg Fin.val h)
              simp only [hlt_m, hlt_m1, hne, ↓reduceIte, add_zero]
            · by_cases heq_m : k.val = m
              · have hlt_m1 : k.val < m + 1 := by omega
                have heq_fin : k = k_m := Fin.ext heq_m
                simp only [hlt_m, hlt_m1, ↓reduceIte, zero_add]; simp only [heq_fin, ↓reduceIte]
              · have hnot1 : ¬ k.val < m + 1 := by omega
                have hne : k ≠ k_m := fun h => heq_m (congrArg Fin.val h)
                simp only [hlt_m, hnot1, hne, ↓reduceIte, add_zero]
          simp_rw [hpt]
          rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
          simp only [Finset.mem_univ, ↓reduceIte]
        rw [hsum_split]
        have hstep_m := hstep_grow m (prefixStochTraj step θ_start ω m hm_le) (ω k_m) hm_lt
        dsimp [Y, k_m, prefixStochTraj] at *
        linarith
    have hfull := htele N le_rfl
    have hsum_all :
        (∑ k : Fin N, if k.val < N then Y k ω else 0) = ∑ k : Fin N, Y k ω :=
      Finset.sum_congr rfl fun k _ => by simp [k.isLt]
    rw [hsum_all] at hfull
    have hμ_sub : (N : ℝ) * μ_step - Δ_tot = (N : ℝ) * (η * (β_s / 4)) := by
      dsimp [μ_step, Δ_tot]; ring
    linarith
  have htail := adapted_azuma_hoeffding_lower_tail p hp_nn hp_sum hN_ge1 Y hR hΔ_nn
    hadapt hcond failEvent hfail_dev
  have hcard_eq : ∀ E : Finset (Fin N → Ω),
      (E.card : ℝ) / totalCard = ∑ ω ∈ E, prodProb p N ω := by
    intro E
    dsimp [p]
    simp_rw [prodProb_finitePoolBatchProb_eq n_pool m_s N]
    rw [Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]
  have hexp_simp :
      -(Δ_tot ^ 2 / (2 * (N : ℝ) * R_step ^ 2)) =
        -((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)) := by
    dsimp [Δ_tot]
    field_simp [hN_pos.ne', hR.ne']
  rw [hexp_simp] at htail
  have hfail_prob : (failEvent.card : ℝ) / totalCard ≤
      Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) := by
    rw [hcard_eq failEvent]; exact htail
  have htail_le_δ :
      Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) ≤ δ := by
    have hsq_pos : 0 < (η * (β_s / 4)) ^ 2 := sq_pos_of_pos hrate4_pos
    have h2R_pos : 0 < 2 * R_step ^ 2 := by positivity
    have hmul1 : 2 * R_step ^ 2 * Real.log (1 / δ) ≤ (N : ℝ) * (η * (β_s / 4)) ^ 2 :=
      (div_le_iff₀ hsq_pos).mp hN_conf
    have hlog_le : Real.log (1 / δ) ≤ (N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2) := by
      rw [le_div_iff₀ h2R_pos]; linarith
    have hneg_le : -((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)) ≤ Real.log δ := by
      have hlog_inv : Real.log (1 / δ) = -Real.log δ := by rw [one_div, Real.log_inv]
      linarith
    calc Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)))
        ≤ Real.exp (Real.log δ) := Real.exp_le_exp.mpr hneg_le
      _ = δ := Real.exp_log hδ_pos
  have hfail_δ : (failEvent.card : ℝ) / totalCard ≤ δ := hfail_prob.trans htail_le_δ
  have huniv_div : ((Finset.univ : Finset (Fin N → Ω)).card : ℝ) / totalCard = 1 := by
    rw [hcard_eq Finset.univ]; exact prodProb_sum_eq_one hp_sum N
  have hgood_prob : 1 - δ ≤ (goodEvent.card : ℝ) / totalCard := by
    have hpart_nat :
        goodEvent.card + failEvent.card = (Finset.univ : Finset (Fin N → Ω)).card := by
      dsimp [goodEvent]
      exact Finset.card_sdiff_add_card_eq_card (Finset.subset_univ failEvent)
    have hpart_real :
        (goodEvent.card : ℝ) + (failEvent.card : ℝ) =
          ((Finset.univ : Finset (Fin N → Ω)).card : ℝ) := by
      exact_mod_cast hpart_nat
    have hdiv_sum :
        (goodEvent.card : ℝ) / totalCard + (failEvent.card : ℝ) / totalCard = 1 := by
      rw [← add_div, hpart_real, huniv_div]
    linarith
  refine ⟨hfail_prob, hfail_δ, hgood_prob, fun ω hω_good => ?_⟩
  have hnot : ω ∉ failEvent := (Finset.mem_sdiff.mp hω_good).2
  have hge : m_obs θ_start + (N : ℝ) * (η * (β_s / 4)) ≤
      m_obs (prefixStochTraj step θ_start ω N le_rfl) := by
    by_contra hlt
    exact hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, lt_of_not_ge hlt⟩)
  have hgap' : γ₀ - m_low ≤ (N : ℝ) * (η * (β_s / 4)) := hgap_le_Δ
  exact ⟨hge, by linarith⟩

end
end
end Paper.Ch5Bridge5D
