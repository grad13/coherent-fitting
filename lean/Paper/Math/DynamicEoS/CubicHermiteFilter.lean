module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.DynamicEoS.PigeonholeAndRadialBootstrap
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.4) — Gap-Free `C^1` Cubic-Hermite Spectral Filter and Theorem 5B.8

Sections 11–12 of Bridge 5B: `C^1` cubic-Hermite spectral filter, constructive return
witnesses, multilayer GN envelope, `C^{1,1}` segment MVT, and gap-free EoS closure.
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 11: Gap-Free `C^1` Cubic-Hermite Spectral Filter & Low-Rank Lipschitz `(H3)` Closure (Issue 1-1, Mechanism A) -/

/-- Exact `C^1` cubic-Hermite spectral ramp on `[a, b]` (`0` on `(-∞, a]`, `1` on `[b, ∞)`, and
`3 s^2 - 2 s^3` with `s = (x - a) / (b - a)` on `(a, b)`), attaining the sharp `C^1` transition
derivative bound `sup φ' = 3 / (2 * (b - a))` at `s = 1 / 2`. -/
def cubicHermiteFilter (a b x : ℝ) : ℝ :=
  if x ≤ a then 0 else if b ≤ x then 1 else
    let s := (x - a) / (b - a)
    3 * s ^ 2 - 2 * s ^ 3

private lemma cubicHermiteFilter_eq_clamped {a b : ℝ} (hab : a < b) (x : ℝ) :
    let s := (max a (min b x) - a) / (b - a)
    cubicHermiteFilter a b x = 3 * s ^ 2 - 2 * s ^ 3 := by
  have hba : b - a ≠ 0 := (sub_pos.mpr hab).ne'
  dsimp [cubicHermiteFilter]
  split_ifs with hxa hbx
  · have hmin : min b x = x := min_eq_right (le_trans hxa hab.le)
    have hmax : max a (min b x) = a := by rw [hmin]; exact max_eq_left hxa
    rw [hmax, sub_self, zero_div]
    norm_num
  · have hmin : min b x = b := min_eq_left hbx
    have hmax : max a (min b x) = b := by rw [hmin]; exact max_eq_right hab.le
    rw [hmax, div_self hba]
    norm_num
  · push Not at hxa hbx
    have hmin : min b x = x := min_eq_right hbx.le
    have hmax : max a (min b x) = x := by rw [hmin]; exact max_eq_right hxa.le
    rw [hmax]

private lemma clamped_unit_bounds {a b : ℝ} (hab : a < b) (x : ℝ) :
    0 ≤ (max a (min b x) - a) / (b - a) ∧ (max a (min b x) - a) / (b - a) ≤ 1 := by
  have hba : 0 < b - a := sub_pos.mpr hab
  have hlo : a ≤ max a (min b x) := le_max_left a (min b x)
  have hhi : max a (min b x) ≤ b := max_le hab.le (min_le_left b x)
  refine ⟨div_nonneg (sub_nonneg.mpr hlo) hba.le, ?_⟩
  rw [div_le_iff₀ hba]
  linarith

private lemma clamped_sub_le_abs (a b u v : ℝ) :
    max a (min b u) - max a (min b v) ≤ |u - v| := by
  have hbound : max a (min b u) ≤ max a (min b v) + |u - v| := by
    refine max_le ?_ ?_
    · linarith [le_max_left a (min b v), abs_nonneg (u - v)]
    · have hmv : min b v ≤ max a (min b v) := le_max_right a (min b v)
      rcases le_total b v with hbv | hvb
      · have hmin_v : min b v = b := min_eq_left hbv
        linarith [min_le_left b u, abs_nonneg (u - v), hmv, hmin_v]
      · have hmin_v : min b v = v := min_eq_right hvb
        linarith [min_le_right b u, le_abs_self (u - v), hmv, hmin_v]
  linarith

/-- **Basic Support, Passband, Range, and Monotonicity of `cubicHermiteFilter`**:
For `a < b`, the `C^1` cubic-Hermite ramp vanishes identically on `(-∞, a]`, equals `1` on `[b, ∞)`,
maps `ℝ` into `[0, 1]`, and is monotonically nondecreasing on `ℝ`. -/
theorem cubicHermiteFilter_properties {a b : ℝ} (hab : a < b) :
    (∀ x ≤ a, cubicHermiteFilter a b x = 0) ∧
    (∀ x, b ≤ x → cubicHermiteFilter a b x = 1) ∧
    (∀ x, 0 ≤ cubicHermiteFilter a b x ∧ cubicHermiteFilter a b x ≤ 1) ∧
    Monotone (cubicHermiteFilter a b) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x hxa
    unfold cubicHermiteFilter
    simp [hxa]
  · intro x hbx
    unfold cubicHermiteFilter
    have hna : ¬ x ≤ a := by linarith
    simp [hna, hbx]
  · intro x
    rw [cubicHermiteFilter_eq_clamped hab x]
    set s := (max a (min b x) - a) / (b - a)
    rcases clamped_unit_bounds hab x with ⟨hs0, hs1⟩
    have hlo : 0 ≤ s ^ 2 * (3 - 2 * s) := mul_nonneg (sq_nonneg s) (by linarith)
    have hhi : 0 ≤ (1 - s) ^ 2 * (1 + 2 * s) := mul_nonneg (sq_nonneg (1 - s)) (by linarith)
    have hid_lo : 3 * s ^ 2 - 2 * s ^ 3 = s ^ 2 * (3 - 2 * s) := by ring
    have hid_hi : 1 - (3 * s ^ 2 - 2 * s ^ 3) = (1 - s) ^ 2 * (1 + 2 * s) := by ring
    exact ⟨by linarith, by linarith⟩
  · intro x y hxy
    rw [cubicHermiteFilter_eq_clamped hab x, cubicHermiteFilter_eq_clamped hab y]
    set s := (max a (min b x) - a) / (b - a)
    set t := (max a (min b y) - a) / (b - a)
    rcases clamped_unit_bounds hab x with ⟨hs0, hs1⟩
    rcases clamped_unit_bounds hab y with ⟨ht0, ht1⟩
    have hba : 0 < b - a := sub_pos.mpr hab
    have hclamp_le : max a (min b x) ≤ max a (min b y) :=
      max_le_max_left a (min_le_min_left b hxy)
    have hst : s ≤ t := div_le_div_of_nonneg_right (by linarith) hba.le
    have hQ_nn : 0 ≤ 3 * (t + s) - 2 * (t ^ 2 + t * s + s ^ 2) := by
      have hid : 3 * (t + s) - 2 * (t ^ 2 + t * s + s ^ 2) =
          t * (3 - 2 * t - s) + s * (3 - 2 * s - t) := by ring
      rw [hid]
      exact add_nonneg (mul_nonneg ht0 (by linarith)) (mul_nonneg hs0 (by linarith))
    have hdiff : (3 * t ^ 2 - 2 * t ^ 3) - (3 * s ^ 2 - 2 * s ^ 3) =
        (t - s) * (3 * (t + s) - 2 * (t ^ 2 + t * s + s ^ 2)) := by ring
    have hprod_nn : 0 ≤ (t - s) * (3 * (t + s) - 2 * (t ^ 2 + t * s + s ^ 2)) :=
      mul_nonneg (sub_nonneg.mpr hst) hQ_nn
    linarith

/-- **Exact Sharp Global Lipschitz Constant `3 / (2 * (b - a))` of `cubicHermiteFilter`**:
For `a < b` and all `x y : ℝ`, `|φ(y) - φ(x)| ≤ (3 / (2 * (b - a))) * |y - x|`, proved purely
algebraically from the exact sum-of-squares difference-quotient identity
`3 / 2 - (3 (t + s) - 2 (t^2 + t s + s^2)) = (3 / 2) (t + s - 1)^2 + (1 / 2) (t - s)^2 ≥ 0`. -/
theorem cubicHermiteFilter_lipschitz {a b : ℝ} (hab : a < b) (x y : ℝ) :
    |cubicHermiteFilter a b y - cubicHermiteFilter a b x| ≤ (3 / (2 * (b - a))) * |y - x| := by
  rw [cubicHermiteFilter_eq_clamped hab y, cubicHermiteFilter_eq_clamped hab x]
  set s := (max a (min b x) - a) / (b - a)
  set t := (max a (min b y) - a) / (b - a)
  rcases clamped_unit_bounds hab x with ⟨hs0, hs1⟩
  rcases clamped_unit_bounds hab y with ⟨ht0, ht1⟩
  have hba : 0 < b - a := sub_pos.mpr hab
  let Q : ℝ := 3 * (t + s) - 2 * (t ^ 2 + t * s + s ^ 2)
  have hQ_nn : 0 ≤ Q := by
    have hid : Q = t * (3 - 2 * t - s) + s * (3 - 2 * s - t) := by dsimp [Q]; ring
    rw [hid]
    exact add_nonneg (mul_nonneg ht0 (by linarith)) (mul_nonneg hs0 (by linarith))
  have hQ_ub : Q ≤ 3 / 2 := by
    have hid : 3 / 2 - Q = (3 / 2) * (t + s - 1) ^ 2 + (1 / 2) * (t - s) ^ 2 := by
      dsimp [Q]; ring
    have hsq : 0 ≤ (3 / 2) * (t + s - 1) ^ 2 + (1 / 2) * (t - s) ^ 2 := by positivity
    linarith
  have hdiff : (3 * t ^ 2 - 2 * t ^ 3) - (3 * s ^ 2 - 2 * s ^ 3) = (t - s) * Q := by
    dsimp [Q]; ring
  have habs_poly : |(3 * t ^ 2 - 2 * t ^ 3) - (3 * s ^ 2 - 2 * s ^ 3)| ≤ (3 / 2) * |t - s| := by
    rw [hdiff, abs_mul, abs_of_nonneg hQ_nn]
    have hmul := mul_le_mul_of_nonneg_left hQ_ub (abs_nonneg (t - s))
    linarith
  have hts_eq : t - s = (max a (min b y) - max a (min b x)) / (b - a) := by
    dsimp [s, t]; ring
  have hclamp_abs : |max a (min b y) - max a (min b x)| ≤ |y - x| := by
    rw [abs_le]
    have h1 := clamped_sub_le_abs a b y x
    have h2 := clamped_sub_le_abs a b x y
    rw [abs_sub_comm] at h2
    exact ⟨by linarith, h1⟩
  have hts_abs : |t - s| ≤ |y - x| / (b - a) := by
    rw [hts_eq, abs_div, abs_of_pos hba]
    exact div_le_div_of_nonneg_right hclamp_abs hba.le
  calc
    |(3 * t ^ 2 - 2 * t ^ 3) - (3 * s ^ 2 - 2 * s ^ 3)|
      ≤ (3 / 2) * |t - s| := habs_poly
    _ ≤ (3 / 2) * (|y - x| / (b - a)) :=
      mul_le_mul_of_nonneg_left hts_abs (by norm_num)
    _ = (3 / (2 * (b - a))) * |y - x| := by
      field_simp [hba.ne']

/-- **Parseval Divided-Difference Frobenius Perturbation & Low-Rank `P`-Independent Lipschitz Bound**:
In the cross-eigenbasis `U i j = ⟨v_i(H₁), v_j(H₂)⟩` where `(H₂ - H₁)_{ij} = (μ_j - λ_i) U_{ij}` and
`(φ(H₂) - φ(H₁))_{ij} = (φ(μ_j) - φ(λ_i)) U_{ij}`, any scalar `L_φ`-Lipschitz filter `φ` satisfies
`‖φ(H₂) - φ(H₁)‖_F^2 ≤ L_φ^2 ‖H₂ - H₁‖_F^2`, and whenever `H₂ - H₁` has effective rank at most
`r_H` (e.g. `r_H ≤ 2 |B| C`, independent of ambient parameter count `P`) so that
`‖H₂ - H₁‖_F^2 ≤ r_H * op_diff^2`, we obtain `‖φ(H₂) - φ(H₁)‖_F ≤ L_φ * √r_H * op_diff` with zero
spectral-gap assumption. -/
theorem divided_difference_frob_and_low_rank_lipschitz
    {ι κ : Type*} [Fintype ι] [Fintype κ]
    (φ : ℝ → ℝ) (lam : ι → ℝ) (mu : κ → ℝ) (U : ι → κ → ℝ)
    {L_φ : ℝ} (hL : 0 ≤ L_φ)
    (hlip : ∀ (i : ι) (j : κ), |φ (mu j) - φ (lam i)| ≤ L_φ * |mu j - lam i|) :
    (∑ i : ι, ∑ j : κ, ((φ (mu j) - φ (lam i)) * U i j) ^ 2 ≤
      L_φ ^ 2 * ∑ i : ι, ∑ j : κ, ((mu j - lam i) * U i j) ^ 2) ∧
    (∀ {r_H op_diff : ℝ}, 0 ≤ r_H → 0 ≤ op_diff →
      ∑ i : ι, ∑ j : κ, ((mu j - lam i) * U i j) ^ 2 ≤ r_H * op_diff ^ 2 →
      Real.sqrt (∑ i : ι, ∑ j : κ, ((φ (mu j) - φ (lam i)) * U i j) ^ 2) ≤
        L_φ * Real.sqrt r_H * op_diff) := by
  have hfrob :
      ∑ i : ι, ∑ j : κ, ((φ (mu j) - φ (lam i)) * U i j) ^ 2 ≤
        L_φ ^ 2 * ∑ i : ι, ∑ j : κ, ((mu j - lam i) * U i j) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have h1 : |φ (mu j) - φ (lam i)| ^ 2 ≤ (L_φ * |mu j - lam i|) ^ 2 := by
      nlinarith [abs_nonneg (φ (mu j) - φ (lam i)), hL, hlip i j]
    have h2 : (φ (mu j) - φ (lam i)) ^ 2 ≤ L_φ ^ 2 * (mu j - lam i) ^ 2 := by
      have hL_abs : (L_φ * |mu j - lam i|) ^ 2 = L_φ ^ 2 * |mu j - lam i| ^ 2 := by ring
      rw [hL_abs, sq_abs, sq_abs] at h1
      exact h1
    calc
      ((φ (mu j) - φ (lam i)) * U i j) ^ 2
        = (φ (mu j) - φ (lam i)) ^ 2 * (U i j) ^ 2 := by ring
      _ ≤ (L_φ ^ 2 * (mu j - lam i) ^ 2) * (U i j) ^ 2 :=
        mul_le_mul_of_nonneg_right h2 (sq_nonneg (U i j))
      _ = L_φ ^ 2 * ((mu j - lam i) * U i j) ^ 2 := by ring
  refine ⟨hfrob, fun {r_H op_diff} hr hop hlr => ?_⟩
  have hprod_nn : 0 ≤ L_φ * Real.sqrt r_H * op_diff := by positivity
  have htot :
      ∑ i : ι, ∑ j : κ, ((φ (mu j) - φ (lam i)) * U i j) ^ 2 ≤
        (L_φ * Real.sqrt r_H * op_diff) ^ 2 := by
    calc
      ∑ i : ι, ∑ j : κ, ((φ (mu j) - φ (lam i)) * U i j) ^ 2
        ≤ L_φ ^ 2 * ∑ i : ι, ∑ j : κ, ((mu j - lam i) * U i j) ^ 2 := hfrob
      _ ≤ L_φ ^ 2 * (r_H * op_diff ^ 2) :=
        mul_le_mul_of_nonneg_left hlr (sq_nonneg L_φ)
      _ = L_φ ^ 2 * (Real.sqrt r_H) ^ 2 * op_diff ^ 2 := by
        rw [Real.sq_sqrt hr]
        ring
      _ = (L_φ * Real.sqrt r_H * op_diff) ^ 2 := by ring
  calc
    Real.sqrt (∑ i : ι, ∑ j : κ, ((φ (mu j) - φ (lam i)) * U i j) ^ 2)
      ≤ Real.sqrt ((L_φ * Real.sqrt r_H * op_diff) ^ 2) := Real.sqrt_le_sqrt htot
    _ = L_φ * Real.sqrt r_H * op_diff := Real.sqrt_sq hprod_nn

/-- **End-to-End Gap-Free Cubic-Hermite Spectral-Filter `(H3)` Closure (`Δ_eff = δ / (3 √r_H)`)**:
Specializing `cubicHermiteFilter` to `[2 / η + δ / 2, 2 / η + δ]` (`b - a = δ / 2`) yields sharp
Lipschitz constant `L_φ = 3 / δ` and effective `P`-independent filter gap
`Δ_eff = δ / (3 * Real.sqrt r_H) > 0`, closing directly into `spectral_weight_amplification_on_eigenbasis`
and `dynamic_gap_resolved_subspace_implies_hH3` across arbitrary eigenvalue crossings and
degeneracies. -/
theorem cubic_hermite_filter_gap_free_hH3
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {ι κ : Type*} [Fintype ι] [Fintype κ]
    (g_t g_next H_gt H_W_gt : V) (W_t W_next : V →L[ℝ] V)
    (lam g_coord : ι → ℝ) (mu : κ → ℝ) (U : ι → κ → ℝ)
    {η δ L₃ r_H G_max E_sat : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (hL₃ : 0 ≤ L₃) (hr_pos : 0 < r_H) (hG : 0 ≤ G_max)
    (hW_norm : ‖W_t‖ ≤ 1)
    (hop_le_frob :
      ‖W_next - W_t‖ ≤
        Real.sqrt (∑ i : ι, ∑ j : κ,
          ((cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (mu j) -
            cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam i)) * U i j) ^ 2))
    (hH_diff_lr :
      ∑ i : ι, ∑ j : κ, ((mu j - lam i) * U i j) ^ 2 ≤ r_H * (L₃ * η * ‖g_t‖) ^ 2)
    (hmvt : ‖g_next - (g_t - η • H_gt)‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2)
    (hW_comm : W_t H_gt = H_W_gt)
    (hWg_parseval :
      ‖W_t g_t‖ ^ 2 =
        ∑ i : ι, (cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam i) * g_coord i) ^ 2)
    (hstep_parseval :
      ‖W_t g_t - η • H_W_gt‖ ^ 2 =
        ∑ i : ι,
          (cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam i) * g_coord i -
            η * (cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam i) *
              lam i * g_coord i)) ^ 2)
    (hg_next_ub : ‖g_next‖ ≤ G_max)
    (hfloor :
      let Δ_eff := δ / (3 * Real.sqrt r_H)
      (2 * ((1 / 2) * η * L₃ * ‖g_t‖ ^ 2 + G_max * L₃ * ‖g_t‖ / Δ_eff) / (δ / 2)) ^ 2 ≤
        ‖W_t g_t‖ ^ 2) :
    let φ := cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ)
    let Δ_eff := δ / (3 * Real.sqrt r_H)
    (∀ x y : ℝ, |φ y - φ x| ≤ (3 / δ) * |y - x|) ∧
    0 < Δ_eff ∧
    ‖W_next - W_t‖ ≤ L₃ * η * ‖g_t‖ / Δ_eff ∧
    (1 + η * (δ / 2)) * ‖W_t g_t‖ ^ 2 ≤ ‖W_next g_next‖ ^ 2 ∧
    min ((1 + η * (δ / 2)) * ‖W_t g_t‖ ^ 2) E_sat ≤ ‖W_next g_next‖ ^ 2 := by
  intro φ Δ_eff
  let a : ℝ := 2 / η + δ / 2
  let b : ℝ := 2 / η + δ
  have hab : a < b := by dsimp [a, b]; linarith
  have hφ_lip : ∀ x y : ℝ, |φ y - φ x| ≤ (3 / δ) * |y - x| := by
    intro x y
    have h := cubicHermiteFilter_lipschitz hab x y
    have h2ba : 2 * (b - a) = δ := by dsimp [a, b]; ring
    rw [h2ba] at h
    exact h
  have hsqrt_pos : 0 < Real.sqrt r_H := Real.sqrt_pos.mpr hr_pos
  have hΔ_pos : 0 < Δ_eff := by dsimp [Δ_eff]; positivity
  have hLφ_nn : 0 ≤ 3 / δ := by positivity
  have hop_nn : 0 ≤ L₃ * η * ‖g_t‖ := by positivity
  have hdd :=
    (divided_difference_frob_and_low_rank_lipschitz φ lam mu U hLφ_nn
      (fun i j => hφ_lip (lam i) (mu j))).2 hr_pos.le hop_nn hH_diff_lr
  have hdk_eq : (3 / δ) * Real.sqrt r_H * (L₃ * η * ‖g_t‖) = L₃ * η * ‖g_t‖ / Δ_eff := by
    dsimp [Δ_eff]
    rw [div_div_eq_mul_div]
    ring
  have hdk : ‖W_next - W_t‖ ≤ L₃ * η * ‖g_t‖ / Δ_eff := by
    calc
      ‖W_next - W_t‖
        ≤ Real.sqrt (∑ i : ι, ∑ j : κ, ((φ (mu j) - φ (lam i)) * U i j) ^ 2) := hop_le_frob
      _ ≤ (3 / δ) * Real.sqrt r_H * (L₃ * η * ‖g_t‖) := hdd
      _ = L₃ * η * ‖g_t‖ / Δ_eff := hdk_eq
  have hw_supp : ∀ i : ι, lam i < 2 / η + δ / 2 → φ (lam i) = 0 :=
    fun i hlt => (cubicHermiteFilter_properties hab).1 (lam i) hlt.le
  have hamp_sq : (1 + η * (δ / 2)) ^ 2 * ‖W_t g_t‖ ^ 2 ≤ ‖W_t g_t - η • H_W_gt‖ ^ 2 := by
    rw [hWg_parseval, hstep_parseval]
    exact spectral_weight_amplification_on_eigenbasis lam (fun i => φ (lam i)) g_coord
      hη (by positivity : 0 < δ / 2) hw_supp
  have hA_nn : 0 ≤ (1 + η * (δ / 2)) * ‖W_t g_t‖ := by positivity
  have hB_nn : 0 ≤ ‖W_t g_t - η • H_W_gt‖ := norm_nonneg _
  have hamp : (1 + η * (δ / 2)) * ‖W_t g_t‖ ≤ ‖W_t g_t - η • H_W_gt‖ := by
    nlinarith [hamp_sq, hA_nn, hB_nn]
  have hhH3 :=
    dynamic_gap_resolved_subspace_implies_hH3 (E_sat := E_sat) g_t g_next H_gt H_W_gt W_t W_next
      hη hδ hL₃ hΔ_pos hG hW_norm hdk hmvt hW_comm hamp hg_next_ub hfloor
  exact ⟨hφ_lip, hΔ_pos, hdk, hhH3.1, hhH3.2⟩

/-! ## Section 12: Constructive Return Witnesses, Multilayer GN Envelope, Integration-Free `C^{1,1}` Segment MVT, and Gap-Free EoS Closure -/

/-- Constructive growth-phase step count `K₁ = ⌈log (E_sat / E_min) / log (1 + η * δ)⌉₊`,
eliminating external `(K₁, hK₁)` return-step witnesses in Lemma 5B.2. -/
def eosGrowSteps (η δ E_min E_sat : ℝ) : ℕ :=
  Nat.ceil (Real.log (E_sat / E_min) / Real.log (1 + η * δ))

/-- Constructive descent-phase step count `K₂ = ⌈((K₁ + 1) * γ_ps) / (c₃ * E_sat - γ_ps)⌉₊`,
eliminating external `(K₂, hK₂)` return-step witnesses in Lemma 5B.2. -/
def eosDescSteps (K₁ : ℕ) (γ_ps c₃ E_sat : ℝ) : ℕ :=
  Nat.ceil (((K₁ : ℝ) + 1) * γ_ps / (c₃ * E_sat - γ_ps))

/-- **Constructive Growth-Phase Step Specification & Step-Size-Uniform `O(1)` Time Bound**:
For `0 < η`, `0 < δ`, `0 < E_min`, and `E_min ≤ E_sat`:
1. `E_sat ≤ (1 + η * δ) ^ (eosGrowSteps η δ E_min E_sat) * E_min` (discharging `hK₁`);
2. `(eosGrowSteps η δ E_min E_sat : ℝ) * η ≤ ((1 + η * δ) / δ) * log (E_sat / E_min) + η`,
   proved via `real_log_one_add_ge_div` (`x / (1 + x) ≤ log (1 + x)`). -/
theorem eosGrowSteps_spec
    {η δ E_min E_sat : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat) :
    E_sat ≤ (1 + η * δ) ^ (eosGrowSteps η δ E_min E_sat) * E_min ∧
    (eosGrowSteps η δ E_min E_sat : ℝ) * η ≤
      ((1 + η * δ) / δ) * Real.log (E_sat / E_min) + η := by
  have hηδ : 0 < η * δ := mul_pos hη hδ
  have h1ηδ : 0 < 1 + η * δ := by linarith
  have hlog_base : 0 < Real.log (1 + η * δ) := Real.log_pos (by linarith)
  have hEsat_pos : 0 < E_sat := lt_of_lt_of_le hEmin hE_le
  have hratio_ge1 : 1 ≤ E_sat / E_min := (one_le_div hEmin).mpr hE_le
  have hratio_pos : 0 < E_sat / E_min := div_pos hEsat_pos hEmin
  have hlog_num_nn : 0 ≤ Real.log (E_sat / E_min) := Real.log_nonneg hratio_ge1
  constructor
  · have hceil : Real.log (E_sat / E_min) / Real.log (1 + η * δ) ≤
        (eosGrowSteps η δ E_min E_sat : ℝ) := Nat.le_ceil _
    have hlog_le : Real.log (E_sat / E_min) ≤
        (eosGrowSteps η δ E_min E_sat : ℝ) * Real.log (1 + η * δ) :=
      (div_le_iff₀ hlog_base).mp hceil
    have hexp := Real.exp_le_exp.mpr hlog_le
    rw [Real.exp_log hratio_pos, Real.exp_nat_mul, Real.exp_log h1ηδ] at hexp
    exact (div_le_iff₀ hEmin).mp hexp
  · have hq_nn : 0 ≤ Real.log (E_sat / E_min) / Real.log (1 + η * δ) :=
      div_nonneg hlog_num_nn hlog_base.le
    have hceil_ub : (eosGrowSteps η δ E_min E_sat : ℝ) ≤
        Real.log (E_sat / E_min) / Real.log (1 + η * δ) + 1 :=
      (Nat.ceil_lt_add_one hq_nn).le
    have hlog_lb : (η * δ) / (1 + η * δ) ≤ Real.log (1 + η * δ) :=
      real_log_one_add_ge_div hηδ.le
    have hfrac_pos : 0 < (η * δ) / (1 + η * δ) := div_pos hηδ h1ηδ
    have hdiv_ub : Real.log (E_sat / E_min) / Real.log (1 + η * δ) ≤
        Real.log (E_sat / E_min) / ((η * δ) / (1 + η * δ)) :=
      div_le_div_of_nonneg_left hlog_num_nn hfrac_pos hlog_lb
    have hceil_div : (eosGrowSteps η δ E_min E_sat : ℝ) ≤
        Real.log (E_sat / E_min) / ((η * δ) / (1 + η * δ)) + 1 := by
      linarith
    have hmul := mul_le_mul_of_nonneg_right hceil_div hη.le
    have hsimp : (Real.log (E_sat / E_min) / ((η * δ) / (1 + η * δ)) + 1) * η =
        ((1 + η * δ) / δ) * Real.log (E_sat / E_min) + η := by
      have hη_ne : η ≠ 0 := hη.ne'
      have hδ_ne : δ ≠ 0 := hδ.ne'
      have h1_ne : 1 + η * δ ≠ 0 := h1ηδ.ne'
      field_simp
    linarith

/-- **Constructive Descent-Phase Step Specification**:
Whenever `0 < c₃ * E_sat - γ_ps`, `eosDescSteps K₁ γ_ps c₃ E_sat` discharges `hK₂`. -/
theorem eosDescSteps_spec
    (K₁ : ℕ) {γ_ps c₃ E_sat : ℝ}
    (hμ : 0 < c₃ * E_sat - γ_ps) :
    ((K₁ : ℝ) + 1) * γ_ps ≤ (eosDescSteps K₁ γ_ps c₃ E_sat : ℝ) * (c₃ * E_sat - γ_ps) := by
  have hceil : ((K₁ : ℝ) + 1) * γ_ps / (c₃ * E_sat - γ_ps) ≤
      (eosDescSteps K₁ γ_ps c₃ E_sat : ℝ) := Nat.le_ceil _
  exact (div_le_iff₀ hμ).mp hceil

/-- **Combined Constructive Return Steps & Explicit `O(1)` Overshoot Ceiling**:
Proves `(hK₁)`, `(hK₂)`, the `O(1)` physical growth duration `(K₁ : ℝ) * η`, and the
explicit step-size-uniform overshoot bound
`C_ov = δ + (K₁ + 1) * η * γ_ps ≤ δ + γ_ps * (((1 + η * δ) / δ) * log (E_sat / E_min) + 2 * η)`. -/
theorem eosGrowSteps_and_eosDescSteps_bounds
    {η δ E_min E_sat γ_ps c₃ : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hγ : 0 ≤ γ_ps) (hμ : 0 < c₃ * E_sat - γ_ps) :
    E_sat ≤ (1 + η * δ) ^ (eosGrowSteps η δ E_min E_sat) * E_min ∧
    ((eosGrowSteps η δ E_min E_sat : ℝ) + 1) * γ_ps ≤
      (eosDescSteps (eosGrowSteps η δ E_min E_sat) γ_ps c₃ E_sat : ℝ) *
        (c₃ * E_sat - γ_ps) ∧
    (eosGrowSteps η δ E_min E_sat : ℝ) * η ≤
      ((1 + η * δ) / δ) * Real.log (E_sat / E_min) + η ∧
    δ + ((eosGrowSteps η δ E_min E_sat : ℝ) + 1) * η * γ_ps ≤
      δ + γ_ps * (((1 + η * δ) / δ) * Real.log (E_sat / E_min) + 2 * η) := by
  obtain ⟨hK₁, hK₁_ub⟩ := eosGrowSteps_spec hη hδ hEmin hE_le
  have hK₂ := eosDescSteps_spec (eosGrowSteps η δ E_min E_sat) hμ
  have hCov : δ + ((eosGrowSteps η δ E_min E_sat : ℝ) + 1) * η * γ_ps ≤
      δ + γ_ps * (((1 + η * δ) / δ) * Real.log (E_sat / E_min) + 2 * η) := by
    have hmul := mul_le_mul_of_nonneg_left hK₁_ub hγ
    linarith
  exact ⟨hK₁, hK₂, hK₁_ub, hCov⟩

/-- Constructive sub-EoS operator-norm envelope radius
`r_EoS = (2 / (η * c_CE * (L + 1) * R^2))^(1 / (2 * L))` for arbitrary depth `L ≥ 1`,
eliminating external `(r_EoS, hEoS_def)` witnesses. -/
def constructedREoS (L : ℕ) (η c_CE R : ℝ) : ℝ :=
  (2 / (η * c_CE * ((L : ℝ) + 1) * R ^ 2)) ^ ((1 : ℝ) / ((2 * L : ℕ) : ℝ))

/-- **Constructive `r_EoS` Positivity & Exact EoS Calibration**:
For `1 ≤ L`, `0 < η`, `0 < c_CE`, and `0 < R`, `constructedREoS L η c_CE R > 0` and
`c_CE * (L + 1) * R^2 * (constructedREoS L η c_CE R)^(2 * L) = 2 / η`. -/
theorem constructedREoS_spec
    (L : ℕ) {η c_CE R : ℝ}
    (hL : 1 ≤ L) (hη : 0 < η) (hcCE : 0 < c_CE) (hR : 0 < R) :
    0 < constructedREoS L η c_CE R ∧
    c_CE * ((L : ℝ) + 1) * R ^ 2 * (constructedREoS L η c_CE R) ^ (2 * L) = 2 / η := by
  let A : ℝ := 2 / (η * c_CE * ((L : ℝ) + 1) * R ^ 2)
  have hA_pos : 0 < A := by dsimp [A]; positivity
  have hr_pos : 0 < constructedREoS L η c_CE R :=
    Real.rpow_pos_of_pos hA_pos _
  have h2L_pos : 0 < 2 * L := by omega
  have h2L_ne : ((2 * L : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr h2L_pos.ne'
  have hpow : (constructedREoS L η c_CE R) ^ (2 * L) = A := by
    dsimp [constructedREoS]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hA_pos.le, one_div_mul_cancel h2L_ne,
      Real.rpow_one]
  refine ⟨hr_pos, ?_⟩
  rw [hpow]
  dsimp [A]
  have hη_ne : η ≠ 0 := hη.ne'
  have hc_ne : c_CE ≠ 0 := hcCE.ne'
  have hR_ne : R ≠ 0 := hR.ne'
  have hL1_ne : (L : ℝ) + 1 ≠ 0 := by positivity
  field_simp

end
end
end Paper.Math.DynamicEoS
