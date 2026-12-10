module

public import Paper.Math.Core.Base
public import Paper.Math.Splitting.MicroscopicDischarges
public import Paper.Math.Splitting.KronDoubleSuppression
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-!
# Paper.Math.Ratchet.HoeffdingProductMeasure — Hoeffding's Lemma & Finite-Horizon Product Measures

First-principles Hoeffding cumulant bound, one-step MGF inequality, and `N`-step product
probability measure `prodProb` / `snocSeq` / `snocEquiv`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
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

end
end
end Paper.CoherentFitting
