module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Ch5.DynamicEoS.PigeonholeAndRadialBootstrap
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.4) — Gap-Free `C^1` Cubic-Hermite Spectral Filter and Theorem 5B.8

Sections 11–12 of Bridge 5B: `C^1` cubic-Hermite spectral filter, constructive return
witnesses, multilayer GN envelope, `C^{1,1}` segment MVT, and gap-free EoS closure.
-/

namespace Paper.Ch5Bridge5B

open Paper.Shared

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

/-- **Binary Logistic Cross-Entropy Output-Fisher Upper Bound (`c_CE = 1 / 4`)**:
For every scalar probability `p : ℝ`, `p * (1 - p) ≤ 1 / 4`. -/
theorem binary_ce_fisher_le_quarter : ∀ p : ℝ, p * (1 - p) ≤ 1 / 4 := by
  intro p
  nlinarith [sq_nonneg (p - 1 / 2)]

/-- **Multiclass Softmax Cross-Entropy Output-Fisher Upper Bound (`c_CE = 1 / 2`)**:
For every probability distribution `p` on a finite class set `ι` (`0 ≤ p c`, `∑ c, p c = 1`)
and every logit perturbation `z : ι → ℝ`,
`zᵀ (diag(p) - p pᵀ) z = ∑ c, p c * (z c)^2 - (∑ c, p c * z c)^2 ≤ (1 / 2) * ∑ c, (z c)^2`. -/
theorem multiclass_ce_fisher_le_half
    {ι : Type*} [Fintype ι] (p z : ι → ℝ)
    (hp_nn : ∀ c, 0 ≤ p c) (hp_sum : ∑ c, p c = 1) :
    ∑ c, p c * (z c) ^ 2 - (∑ c, p c * z c) ^ 2 ≤ (1 / 2) * ∑ c, (z c) ^ 2 := by
  classical
  suffices hdiff : 0 ≤ ∑ c, (1 - 2 * p c) * (z c) ^ 2 + 2 * (∑ c, p c * z c) ^ 2 by
    have hlin : ∑ c, (1 - 2 * p c) * (z c) ^ 2 =
        ∑ c, (z c) ^ 2 - 2 * ∑ c, p c * (z c) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      ring
    linarith
  by_cases hall : ∀ c, p c ≤ 1 / 2
  · have hsum_nn : 0 ≤ ∑ c, (1 - 2 * p c) * (z c) ^ 2 :=
      Finset.sum_nonneg fun c _ => mul_nonneg (by linarith [hall c]) (sq_nonneg _)
    nlinarith [sq_nonneg (∑ c, p c * z c)]
  · push Not at hall
    obtain ⟨c₀, hc₀⟩ := hall
    let E := Finset.univ.erase c₀
    have hsplit_p : p c₀ + ∑ c ∈ E, p c = 1 := by
      rw [← hp_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ c₀)]
    have hsplit_pz : ∑ c, p c * z c = p c₀ * z c₀ + ∑ c ∈ E, p c * z c :=
      (Finset.add_sum_erase _ _ (Finset.mem_univ c₀)).symm
    have hsplit_w : ∑ c, (1 - 2 * p c) * (z c) ^ 2 =
        (1 - 2 * p c₀) * (z c₀) ^ 2 + ∑ c ∈ E, (1 - 2 * p c) * (z c) ^ 2 :=
      (Finset.add_sum_erase _ _ (Finset.mem_univ c₀)).symm
    let S := ∑ c ∈ E, p c * z c
    let W := ∑ c ∈ E, (1 - 2 * p c) * (z c) ^ 2
    have hpc_ub : ∀ c ∈ E, p c ≤ 1 - p c₀ := fun c hc => by
      have hle : p c ≤ ∑ d ∈ E, p d := Finset.single_le_sum (fun d _ => hp_nn d) hc
      linarith
    have ha_pos : 0 < 2 * p c₀ - 1 := by linarith
    have hW_lb : (2 * p c₀ - 1) * ∑ c ∈ E, (z c) ^ 2 ≤ W := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun c hc => ?_
      have h1 : 2 * p c₀ - 1 ≤ 1 - 2 * p c := by linarith [hpc_ub c hc]
      exact mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    have hW_nn : 0 ≤ W := le_trans (mul_nonneg ha_pos.le
      (Finset.sum_nonneg fun _ _ => sq_nonneg _)) hW_lb
    have hcs : S ^ 2 ≤ (∑ c ∈ E, (p c) ^ 2) * (∑ c ∈ E, (z c) ^ 2) :=
      Finset.sum_mul_sq_le_sq_mul_sq E p z
    have hp2_ub : ∑ c ∈ E, (p c) ^ 2 ≤ (1 - p c₀) ^ 2 := by
      have h1 : ∑ c ∈ E, (p c) ^ 2 ≤ ∑ c ∈ E, (1 - p c₀) * p c :=
        Finset.sum_le_sum fun c hc => by
          rw [sq]
          exact mul_le_mul_of_nonneg_right (hpc_ub c hc) (hp_nn c)
      rw [← Finset.mul_sum] at h1
      have hsumE : ∑ c ∈ E, p c = 1 - p c₀ := by linarith
      rw [hsumE, ← sq] at h1
      exact h1
    have hS_W : 2 * (2 * p c₀ - 1) * S ^ 2 ≤ (2 * p c₀ ^ 2 - 2 * p c₀ + 1) * W := by
      have h1 : S ^ 2 ≤ (1 - p c₀) ^ 2 * ∑ c ∈ E, (z c) ^ 2 :=
        le_trans hcs (mul_le_mul_of_nonneg_right hp2_ub
          (Finset.sum_nonneg fun _ _ => sq_nonneg _))
      have h2 : 2 * (2 * p c₀ - 1) * S ^ 2 ≤
          2 * (1 - p c₀) ^ 2 * ((2 * p c₀ - 1) * ∑ c ∈ E, (z c) ^ 2) := by
        have hm := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * (2 * p c₀ - 1))
        linarith
      have h3 : 2 * (1 - p c₀) ^ 2 * ((2 * p c₀ - 1) * ∑ c ∈ E, (z c) ^ 2) ≤
          2 * (1 - p c₀) ^ 2 * W :=
        mul_le_mul_of_nonneg_left hW_lb (by positivity)
      have h4 : 2 * (1 - p c₀) ^ 2 * W ≤ (2 * p c₀ ^ 2 - 2 * p c₀ + 1) * W :=
        mul_le_mul_of_nonneg_right (by nlinarith) hW_nn
      linarith
    rw [hsplit_w, hsplit_pz]
    have hlead : 0 < 2 * p c₀ ^ 2 - 2 * p c₀ + 1 := by
      nlinarith [sq_nonneg (p c₀ - 1), sq_nonneg (p c₀)]
    have hquad_id :
        (2 * p c₀ ^ 2 - 2 * p c₀ + 1) *
          ((1 - 2 * p c₀) * (z c₀) ^ 2 + W + 2 * (p c₀ * z c₀ + S) ^ 2) =
        ((2 * p c₀ ^ 2 - 2 * p c₀ + 1) * z c₀ + 2 * p c₀ * S) ^ 2 +
          ((2 * p c₀ ^ 2 - 2 * p c₀ + 1) * W - 2 * (2 * p c₀ - 1) * S ^ 2) := by
      ring
    have hprod_nn :
        0 ≤ (2 * p c₀ ^ 2 - 2 * p c₀ + 1) *
          ((1 - 2 * p c₀) * (z c₀) ^ 2 + W + 2 * (p c₀ * z c₀ + S) ^ 2) := by
      rw [hquad_id]
      nlinarith [sq_nonneg ((2 * p c₀ ^ 2 - 2 * p c₀ + 1) * z c₀ + 2 * p c₀ * S), hS_W]
    nlinarith

/-- **First-Principles Multilayer Gauss–Newton Sharpness Envelope**:
Given `(L + 1)` per-layer parameter perturbations with norms `δw : Fin (L + 1) → ℝ` satisfying
`∑ ℓ, (δw ℓ)^2 ≤ 1`, per-layer logit perturbation `‖J_θ δθ‖ ≤ ∑ ℓ, δw ℓ * (R * r_t^L)`
(with `1`-Lipschitz activation `tanh` or `relu`, input bound `R ≥ 0`, operator-norm radius
`r_t ≥ 0`), and output-Fisher quadratic bound `q_GN ≤ c_CE * ‖J_θ δθ‖^2` (`c_CE = 1/4` for
binary CE by `binary_ce_fisher_le_quarter`, `c_CE = 1/2` for multiclass softmax CE by
`multiclass_ce_fisher_le_half`), Cauchy–Schwarz across the `L + 1` layers proves
`q_GN ≤ c_CE * (L + 1) * R^2 * r_t^(2 * L)`, discharging `hS_env`. -/
theorem multilayer_gauss_newton_sharpness_envelope
    {Θ W : Type*} [SeminormedAddCommGroup W]
    (L : ℕ) (J_θ : Θ → W) (δθ : Θ) (δw : Fin (L + 1) → ℝ)
    (q_GN c_CE R r_t : ℝ)
    (hcCE : 0 ≤ c_CE) (hR : 0 ≤ R) (hr : 0 ≤ r_t)
    (hδw_nn : ∀ ℓ : Fin (L + 1), 0 ≤ δw ℓ)
    (hδw_unit : ∑ ℓ : Fin (L + 1), (δw ℓ) ^ 2 ≤ 1)
    (hJ_ub : ‖J_θ δθ‖ ≤ ∑ ℓ : Fin (L + 1), δw ℓ * (R * r_t ^ L))
    (hq_ub : q_GN ≤ c_CE * ‖J_θ δθ‖ ^ 2) :
    q_GN ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * r_t ^ (2 * L) := by
  have hsum_nn : 0 ≤ ∑ ℓ : Fin (L + 1), δw ℓ :=
    Finset.sum_nonneg fun ℓ _ => hδw_nn ℓ
  have hRr_nn : 0 ≤ R * r_t ^ L := mul_nonneg hR (pow_nonneg hr L)
  have hJ_fac : ‖J_θ δθ‖ ≤ (∑ ℓ : Fin (L + 1), δw ℓ) * (R * r_t ^ L) := by
    rw [Finset.sum_mul]
    exact hJ_ub
  have hJ_sq : ‖J_θ δθ‖ ^ 2 ≤ (∑ ℓ : Fin (L + 1), δw ℓ) ^ 2 * (R * r_t ^ L) ^ 2 := by
    have hpow := pow_le_pow_left₀ (norm_nonneg _) hJ_fac 2
    rwa [mul_pow] at hpow
  have hcs_raw :
      (∑ ℓ : Fin (L + 1), δw ℓ * (1 : ℝ)) ^ 2 ≤
        (∑ ℓ : Fin (L + 1), (δw ℓ) ^ 2) * (∑ _ℓ : Fin (L + 1), (1 : ℝ) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ δw (fun _ => (1 : ℝ))
  have hcs : (∑ ℓ : Fin (L + 1), δw ℓ) ^ 2 ≤ (L : ℝ) + 1 := by
    have hones : (∑ _ℓ : Fin (L + 1), (1 : ℝ) ^ 2) = (L : ℝ) + 1 := by
      simp [Nat.cast_add, Nat.cast_one]
    have hsimp : (∑ ℓ : Fin (L + 1), δw ℓ * (1 : ℝ)) = ∑ ℓ : Fin (L + 1), δw ℓ := by
      simp
    rw [hsimp, hones] at hcs_raw
    calc
      (∑ ℓ : Fin (L + 1), δw ℓ) ^ 2
        ≤ (∑ ℓ : Fin (L + 1), (δw ℓ) ^ 2) * ((L : ℝ) + 1) := hcs_raw
      _ ≤ 1 * ((L : ℝ) + 1) :=
          mul_le_mul_of_nonneg_right hδw_unit (by positivity)
      _ = (L : ℝ) + 1 := one_mul _
  have hRr_sq : (R * r_t ^ L) ^ 2 = R ^ 2 * r_t ^ (2 * L) := by
    rw [mul_pow, ← pow_mul]
    ring
  have hJ_env : ‖J_θ δθ‖ ^ 2 ≤ ((L : ℝ) + 1) * R ^ 2 * r_t ^ (2 * L) := by
    have hprod_nn : 0 ≤ (R * r_t ^ L) ^ 2 := sq_nonneg (R * r_t ^ L)
    have _ : 0 ≤ (∑ ℓ : Fin (L + 1), δw ℓ) * (R * r_t ^ L) := mul_nonneg hsum_nn hRr_nn
    calc
      ‖J_θ δθ‖ ^ 2 ≤ (∑ ℓ : Fin (L + 1), δw ℓ) ^ 2 * (R * r_t ^ L) ^ 2 := hJ_sq
      _ ≤ ((L : ℝ) + 1) * (R * r_t ^ L) ^ 2 :=
          mul_le_mul_of_nonneg_right hcs hprod_nn
      _ = ((L : ℝ) + 1) * R ^ 2 * r_t ^ (2 * L) := by rw [hRr_sq]; ring
  calc
    q_GN ≤ c_CE * ‖J_θ δθ‖ ^ 2 := hq_ub
    _ ≤ c_CE * (((L : ℝ) + 1) * R ^ 2 * r_t ^ (2 * L)) :=
        mul_le_mul_of_nonneg_left hJ_env hcCE
    _ = c_CE * ((L : ℝ) + 1) * R ^ 2 * r_t ^ (2 * L) := by ring

/-- **First-Principles Hilbert `C^{1,1}` Line-Segment Taylor Remainder (Integration-Free)**:
In any real inner-product space `V`, if `g : V → V` has Fréchet derivative `H` along the exact
1-step SGD segment `[θ, θ - η • g θ]` and `H` is `L₃`-Lipschitz in operator norm, then
`‖g (θ - η • g θ) - (g θ - η • H θ (g θ))‖ ≤ (1 / 2) * η^2 * L₃ * ‖g θ‖^2`,
discharging `hmvt` without Bochner integration via 1D directional monotonicity along the dual
unit vector `u = ‖E_err‖⁻¹ • E_err`. -/
theorem lipschitz_hessian_sgd_step_remainder
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (g : V → V) (H : V → (V →L[ℝ] V)) (θ : V) {η L₃ : ℝ}
    (hη : 0 ≤ η) (hL₃ : 0 ≤ L₃)
    (hg : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      HasFDerivAt g (H (θ - (t * η) • g θ)) (θ - (t * η) • g θ))
    (hLip : ∀ x y : V, ‖H x - H y‖ ≤ L₃ * ‖x - y‖) :
    ‖g (θ - η • g θ) - (g θ - η • H θ (g θ))‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g θ‖ ^ 2 := by
  let E_err : V := g (θ - η • g θ) - (g θ - η • H θ (g θ))
  change ‖E_err‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g θ‖ ^ 2
  by_cases hE0 : ‖E_err‖ = 0
  · rw [hE0]
    positivity
  · have hE_pos : 0 < ‖E_err‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hE0)
    let u : V := (‖E_err‖⁻¹) • E_err
    have hu_norm : ‖u‖ = 1 := by
      dsimp [u]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hE_pos), inv_mul_cancel₀ hE0]
    have hu_inner : inner ℝ u E_err = ‖E_err‖ := by
      dsimp [u]
      rw [real_inner_smul_left, real_inner_self_eq_norm_sq, sq, ← mul_assoc,
        inv_mul_cancel₀ hE0, one_mul]
    let γ : ℝ → V := fun t => θ - (t * η) • g θ
    let ψ : ℝ → V := fun t => g (γ t) - (g θ - (t * η) • H θ (g θ))
    let φ : ℝ → ℝ := fun t =>
      (1 / 2) * t ^ 2 * η ^ 2 * L₃ * ‖g θ‖ ^ 2 - inner ℝ u (ψ t)
    let φ' : ℝ → ℝ := fun t =>
      t * η ^ 2 * L₃ * ‖g θ‖ ^ 2 + inner ℝ u (η • (H (γ t) - H θ) (g θ))
    have hφ_deriv : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt φ (φ' t) t := by
      intro t ht
      have htη : HasDerivAt (fun s : ℝ => s * η) η t := by
        simpa using (hasDerivAt_id t).mul_const η
      have hγ : HasDerivAt γ (-(η • g θ)) t := by
        dsimp [γ]
        exact (htη.smul_const (g θ)).const_sub θ
      have hgγ : HasDerivAt (fun s => g (γ s)) (H (γ t) (-(η • g θ))) t :=
        (hg t ht).comp_hasDerivAt t hγ
      have hlin : HasDerivAt (fun s => g θ - (s * η) • H θ (g θ)) (-(η • H θ (g θ))) t :=
        (htη.smul_const (H θ (g θ))).const_sub (g θ)
      have hψ : HasDerivAt ψ (-(η • (H (γ t) - H θ) (g θ))) t := by
        refine (hgγ.sub hlin).congr_deriv ?_
        rw [map_neg, map_smul, sub_apply, smul_sub]
        abel
      have hinn :
          HasDerivAt (fun s => inner ℝ u (ψ s))
            (-inner ℝ u (η • (H (γ t) - H θ) (g θ))) t := by
        simpa [inner_neg_right] using HasDerivAt.inner ℝ (hasDerivAt_const t u) hψ
      have hquad :
          HasDerivAt (fun s : ℝ => (1 / 2) * s ^ 2 * η ^ 2 * L₃ * ‖g θ‖ ^ 2)
            (t * η ^ 2 * L₃ * ‖g θ‖ ^ 2) t := by
        have hpow : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t ^ (2 - 1)) t :=
          hasDerivAt_pow 2 t
        exact ((((hpow.const_mul ((1 : ℝ) / 2)).mul_const (η ^ 2)).mul_const L₃).mul_const
          (‖g θ‖ ^ 2)).congr_deriv (by ring)
      exact (hquad.sub hinn).congr_deriv (by dsimp [φ']; ring)
    have hφ'_nn : ∀ t ∈ Set.Icc (0 : ℝ) 1, 0 ≤ φ' t := by
      intro t ht
      have hdist : ‖γ t - θ‖ = (t * η) * ‖g θ‖ := by
        have hsub : γ t - θ = -((t * η) • g θ) := by dsimp [γ]; abel
        rw [hsub, norm_neg, norm_smul, Real.norm_eq_abs,
          abs_of_nonneg (mul_nonneg ht.1 hη)]
      have hop : ‖(H (γ t) - H θ) (g θ)‖ ≤ L₃ * ((t * η) * ‖g θ‖) * ‖g θ‖ := by
        calc
          ‖(H (γ t) - H θ) (g θ)‖
            ≤ ‖H (γ t) - H θ‖ * ‖g θ‖ := ContinuousLinearMap.le_opNorm _ _
          _ ≤ (L₃ * ‖γ t - θ‖) * ‖g θ‖ :=
              mul_le_mul_of_nonneg_right (hLip (γ t) θ) (norm_nonneg _)
          _ = L₃ * ((t * η) * ‖g θ‖) * ‖g θ‖ := by rw [hdist]
      have hcs : |inner ℝ u (η • (H (γ t) - H θ) (g θ))| ≤ t * η ^ 2 * L₃ * ‖g θ‖ ^ 2 := by
        calc
          |inner ℝ u (η • (H (γ t) - H θ) (g θ))|
            ≤ ‖u‖ * ‖η • (H (γ t) - H θ) (g θ)‖ := abs_real_inner_le_norm _ _
          _ = η * ‖(H (γ t) - H θ) (g θ)‖ := by
              rw [hu_norm, one_mul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
          _ ≤ η * (L₃ * ((t * η) * ‖g θ‖) * ‖g θ‖) :=
              mul_le_mul_of_nonneg_left hop hη
          _ = t * η ^ 2 * L₃ * ‖g θ‖ ^ 2 := by ring
      have hneg := neg_abs_le (inner ℝ u (η • (H (γ t) - H θ) (g θ)))
      dsimp [φ']
      linarith
    have hdiff_all : DifferentiableOn ℝ φ (Set.Icc (0 : ℝ) 1) :=
      fun t ht => (hφ_deriv t ht).differentiableAt.differentiableWithinAt
    have hmono :=
      monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) 1) hdiff_all.continuousOn
        (hdiff_all.mono interior_subset)
        (fun t ht => by
          rw [(hφ_deriv t (interior_subset ht)).deriv]
          exact hφ'_nn t (interior_subset ht))
    have h01 : φ 0 ≤ φ 1 := hmono (by norm_num) (by norm_num) (by norm_num)
    have hφ0 : φ 0 = 0 := by
      simp [φ, ψ, γ]
    have hφ1 : φ 1 = (1 / 2) * η ^ 2 * L₃ * ‖g θ‖ ^ 2 - ‖E_err‖ := by
      have hψ1 : ψ 1 = E_err := by simp [ψ, γ, E_err]
      dsimp [φ]
      rw [hψ1, hu_inner]
      ring
    linarith

/-- **Theorem 5B.8 (Constructed Gap-Free Dynamic EoS & Holonomy Closure from `t = 0`)**:
Master Bridge-5B theorem assembling:
- Constructive EoS radius `constructedREoS L η c_CE R` and first-principles multilayer
  Gauss–Newton envelope `multilayer_gauss_newton_sharpness_envelope` (eradicating external
  `r_EoS`, `hEoS_def`, and `hS_env`);
- Constructive return steps `eosGrowSteps` (`K₁`) and `eosDescSteps` (`K₂`) with the explicit
  step-size-uniform `O(1)` overshoot bound `C_ov ≤ C_ov_explicit` (eradicating external
  `K₁`, `K₂`, `hK₁`, and `hK₂`);
- Microscopic `C^3`/`C^4` Taylor self-stabilization `microscopic_c3_taylor_implies_hH1`
  (discharging `hH1`); and
- Integration-free Hilbert `C^{1,1}` line-segment MVT `lipschitz_hessian_sgd_step_remainder`
  coupled with the `C^1` cubic-Hermite spectral filter `cubic_hermite_filter_gap_free_hH3`
  (eradicating external `hmvt` and fixed-rank spectral-gap `hH3` assumptions across arbitrary
  eigenvalue multiplicities and crossings). -/
theorem theorem_5B_8_constructed_gap_free_eos_closure
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {W_out : Type*} [SeminormedAddCommGroup W_out]
    {ι : Type*} [Fintype ι]
    (L : ℕ) (η c_CE c_g R r₀ δ γ_ps0 A_asym Δ_EoS L_S2 c₃_raw
      L₃ r_H G_max E_min E_sat lam_w E₀ D_max δ_tube : ℝ)
    (θ : ℕ → V) (g : V → V) (H : V → (V →L[ℝ] V))
    (W_flt : ℕ → (V →L[ℝ] V))
    (J_θ : ℕ → V → W_out) (δθ : ℕ → V) (δw : ℕ → Fin (L + 1) → ℝ)
    (lam g_coord : ℕ → ι → ℝ) (U : ℕ → ι → ι → ℝ)
    (r S E lam₁ D2S_uu gradS_sq err_lin err_cub : ℕ → ℝ)
    (hL : 1 ≤ L) (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < constructedREoS L η c_CE R)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hδw_nn : ∀ t ℓ, 0 ≤ δw t ℓ)
    (hδw_unit : ∀ t, ∑ ℓ : Fin (L + 1), (δw t ℓ) ^ 2 ≤ 1)
    (hJ_ub : ∀ t, ‖J_θ t (δθ t)‖ ≤ ∑ ℓ : Fin (L + 1), δw t ℓ * (R * (r t) ^ L))
    (hS_gn : ∀ t, S t ≤ c_CE * ‖J_θ t (δθ t)‖ ^ 2)
    (hθ_sgd : ∀ t, θ (t + 1) = θ t - η • g (θ t))
    (hL₃ : 0 ≤ L₃)
    (hg_fderiv : ∀ t, ∀ s ∈ Set.Icc (0 : ℝ) 1,
      HasFDerivAt g (H (θ t - (s * η) • g (θ t))) (θ t - (s * η) • g (θ t)))
    (hH_lip : ∀ x y : V, ‖H x - H y‖ ≤ L₃ * ‖x - y‖)
    (hδ : 0 < δ) (hγ₀ : 0 ≤ γ_ps0) (hΔ : 0 ≤ Δ_EoS) (hLS2 : 0 ≤ L_S2) (hc₃_raw : 0 < c₃_raw)
    (hc₃ : 0 < c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2)
    (hE_def : ∀ t, E t = ‖W_flt t (g (θ t))‖ ^ 2)
    (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hμ : 0 < (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E_sat -
      (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))
    (hStep : ∀ t, S (t + 1) - S t ≤
      η * γ_ps0
      + η * err_lin t
      - η * (gradS_sq t / 2) * E t
      + η * (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t * E t
      + η * err_cub t)
    (hEoS_band : ∀ t, 0 ≤ lam₁ t ∧ lam₁ t ≤ 2 / η + Δ_EoS ∧ |η * lam₁ t - 2| ≤ η * Δ_EoS)
    (hD2S : ∀ t, |D2S_uu t| ≤ L_S2)
    (hLin : ∀ t, |err_lin t| ≤ A_asym * Real.sqrt (E t))
    (hCub : ∀ t, err_cub t ≤ (gradS_sq t / 2 - c₃_raw) * E t)
    (hH2 : ∀ t, S t ≤ 2 / η + δ → 2 / η + δ < S (t + 1) → E_min ≤ E (t + 1))
    (hr_H : 0 < r_H)
    (hW_norm : ∀ t, ‖W_flt t‖ ≤ 1)
    (hW_comm : ∀ t, W_flt t (H (θ t) (g (θ t))) = H (θ t) (W_flt t (g (θ t))))
    (hop_le_frob : ∀ t,
      ‖W_flt (t + 1) - W_flt t‖ ≤
        Real.sqrt (∑ i : ι, ∑ j : ι,
          ((cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam (t + 1) j) -
            cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam t i)) * U t i j) ^ 2))
    (hH_diff_lr : ∀ t,
      ∑ i : ι, ∑ j : ι, ((lam (t + 1) j - lam t i) * U t i j) ^ 2 ≤
        r_H * (L₃ * η * ‖g (θ t)‖) ^ 2)
    (hWg_parseval : ∀ t,
      ‖W_flt t (g (θ t))‖ ^ 2 =
        ∑ i : ι, (cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam t i) * g_coord t i) ^ 2)
    (hstep_parseval : ∀ t,
      ‖W_flt t (g (θ t)) - η • H (θ t) (W_flt t (g (θ t)))‖ ^ 2 =
        ∑ i : ι,
          (cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam t i) * g_coord t i -
            η * (cubicHermiteFilter (2 / η + δ / 2) (2 / η + δ) (lam t i) *
              lam t i * g_coord t i)) ^ 2)
    (hg_ub : ∀ t, ‖g (θ t)‖ ≤ G_max)
    (hEmin_floor :
      let Δ_eff := δ / (3 * Real.sqrt r_H)
      (2 * ((1 / 2) * η * L₃ * G_max ^ 2 + G_max ^ 2 * L₃ / Δ_eff) / (δ / 2)) ^ 2 ≤ E_min)
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max) :
    let r_EoS := constructedREoS L η c_CE R
    let γ_ps := γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)
    let c₃ := c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2
    let K₁ := eosGrowSteps η (δ / 2) E_min E_sat
    let K₂ := eosDescSteps K₁ γ_ps c₃ E_sat
    let C_ov := δ + ((K₁ : ℝ) + 1) * η * γ_ps
    let C_ov_explicit :=
      δ + γ_ps * (((1 + η * (δ / 2)) / (δ / 2)) * Real.log (E_sat / E_min) + 2 * η)
    (0 < r_EoS ∧ c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η) ∧
    (C_ov ≤ C_ov_explicit) ∧
    (∀ t, ‖g (θ (t + 1)) - (g (θ t) - η • H (θ t) (g (θ t)))‖ ≤
      (1 / 2) * η ^ 2 * L₃ * ‖g (θ t)‖ ^ 2) ∧
    (∀ t, E_min ≤ E t → min ((1 + η * (δ / 2)) * E t) E_sat ≤ E (t + 1)) ∧
    (∀ t ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)),
      r t ≤ r_EoS ∧ S t ≤ 2 / η) ∧
    (∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
      ∃ k ≤ K₁ + K₂, 1 ≤ k ∧ S (t₀ + k) ≤ 2 / η + δ) ∧
    (∀ t, S t ≤ 2 / η + C_ov ∧ S t ≤ 2 / η + C_ov_explicit) ∧
    (∀ t τ_k, τ_k * lam_w ≤ S t → τ_k ≤ (2 / η + C_ov_explicit) / lam_w) ∧
    (∀ τ_k, 0 < τ_k →
      (η ^ 4 * τ_k ^ 3 * E₀ ≤ (2 * η ^ 2 * (2 / η + C_ov_explicit) * (D_max / η)) ^ 2 →
        τ_k ^ 3 ≤ 16 * D_max ^ 2 * (1 + C_ov_explicit * η / 2) ^ 2 / (η ^ 4 * E₀)) ∧
      (δ_tube ^ 2 * lam_w ^ 3 / (2 * E₀) < η →
        4 * δ_tube ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3)) := by
  intro r_EoS γ_ps c₃ K₁ K₂ C_ov C_ov_explicit
  obtain ⟨hrEoS_pos, hEoS_def⟩ := constructedREoS_spec L hL hη hcCE hR
  have hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L) := fun t =>
    multilayer_gauss_newton_sharpness_envelope L (J_θ t) (δθ t) (δw t) (S t) c_CE R (r t)
      hcCE.le hR.le (hr_step t).1 (hδw_nn t) (hδw_unit t) (hJ_ub t) (hS_gn t)
  have hRegI :=
    regimeI_subEoS_invariance_up_to_T_env L η c_CE c_g R r₀ r_EoS r S
      hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
  have hmvt_all :
      ∀ t, ‖g (θ (t + 1)) - (g (θ t) - η • H (θ t) (g (θ t)))‖ ≤
        (1 / 2) * η ^ 2 * L₃ * ‖g (θ t)‖ ^ 2 := fun t => by
    rw [hθ_sgd t]
    exact lipschitz_hessian_sgd_step_remainder g H (θ t) hη.le hL₃ (hg_fderiv t) hH_lip
  have hG : 0 ≤ G_max := le_trans (norm_nonneg _) (hg_ub 0)
  have hE_nn : ∀ t, 0 ≤ E t := fun t => by
    rw [hE_def t]
    exact sq_nonneg _
  have hH3_all : ∀ t, E_min ≤ E t → min ((1 + η * (δ / 2)) * E t) E_sat ≤ E (t + 1) := by
    intro t hEt
    let Δ_eff : ℝ := δ / (3 * Real.sqrt r_H)
    have hsqrt_pos : 0 < Real.sqrt r_H := Real.sqrt_pos.mpr hr_H
    have hΔ_pos : 0 < Δ_eff := by dsimp [Δ_eff]; positivity
    have hgt_sq : ‖g (θ t)‖ ^ 2 ≤ G_max ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) (hg_ub t) 2
    have hgt_lin : G_max * L₃ * ‖g (θ t)‖ / Δ_eff ≤ G_max ^ 2 * L₃ / Δ_eff := by
      have hnum : G_max * L₃ * ‖g (θ t)‖ ≤ G_max ^ 2 * L₃ := by
        have hm := mul_le_mul_of_nonneg_left (hg_ub t) (mul_nonneg hG hL₃)
        linarith [show G_max * L₃ * G_max = G_max ^ 2 * L₃ by ring]
      exact div_le_div_of_nonneg_right hnum hΔ_pos.le
    have hbase_le :
        2 * ((1 / 2) * η * L₃ * ‖g (θ t)‖ ^ 2 + G_max * L₃ * ‖g (θ t)‖ / Δ_eff) / (δ / 2) ≤
        2 * ((1 / 2) * η * L₃ * G_max ^ 2 + G_max ^ 2 * L₃ / Δ_eff) / (δ / 2) := by
      have hsum_le :
          (1 / 2) * η * L₃ * ‖g (θ t)‖ ^ 2 + G_max * L₃ * ‖g (θ t)‖ / Δ_eff ≤
          (1 / 2) * η * L₃ * G_max ^ 2 + G_max ^ 2 * L₃ / Δ_eff := by
        have h1 : (1 / 2) * η * L₃ * ‖g (θ t)‖ ^ 2 ≤ (1 / 2) * η * L₃ * G_max ^ 2 :=
          mul_le_mul_of_nonneg_left hgt_sq (by positivity)
        linarith
      exact div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left hsum_le (by norm_num)) (by positivity)
    have hfloor_t :
        (2 * ((1 / 2) * η * L₃ * ‖g (θ t)‖ ^ 2 + G_max * L₃ * ‖g (θ t)‖ / Δ_eff) /
          (δ / 2)) ^ 2 ≤ ‖W_flt t (g (θ t))‖ ^ 2 := by
      have hsq_le := pow_le_pow_left₀ (by positivity) hbase_le 2
      rw [← hE_def t]
      exact le_trans hsq_le (le_trans hEmin_floor hEt)
    have hch :=
      cubic_hermite_filter_gap_free_hH3 (E_sat := E_sat)
        (g (θ t)) (g (θ (t + 1))) (H (θ t) (g (θ t))) (H (θ t) (W_flt t (g (θ t))))
        (W_flt t) (W_flt (t + 1)) (lam t) (g_coord t) (lam (t + 1)) (U t)
        hη hδ hL₃ hr_H hG (hW_norm t) (hop_le_frob t) (hH_diff_lr t)
        (hmvt_all t) (hW_comm t) (hWg_parseval t) (hstep_parseval t)
        (hg_ub (t + 1)) hfloor_t
    rw [hE_def t, hE_def (t + 1)]
    exact hch.2.2.2.2
  have hγ : 0 ≤ γ_ps := by dsimp [γ_ps]; positivity
  have hδ2 : 0 < δ / 2 := by positivity
  obtain ⟨hK₁, hK₂, _, hCov_half⟩ :=
    eosGrowSteps_and_eosDescSteps_bounds hη hδ2 hEmin hE_le hγ hμ
  have hCov_ub : C_ov ≤ C_ov_explicit := by
    dsimp [C_ov, C_ov_explicit, K₁] at hCov_half ⊢
    linarith
  have hH1 : ∀ t, S (t + 1) ≤ S t + η * γ_ps - η * c₃ * E t :=
    microscopic_c3_taylor_implies_hH1 S E lam₁ D2S_uu gradS_sq err_lin err_cub
      η γ_ps0 A_asym Δ_EoS L_S2 c₃_raw hη hΔ hLS2 hc₃_raw hE_nn
      hStep hEoS_band hD2S hLin hCub
  let S_shift : ℕ → ℝ := fun t => S t - δ / 2
  have hS0_le : S 0 ≤ 2 / η := (hRegI 0 (Nat.zero_le _)).2
  have hH0_shift : S_shift 0 ≤ 2 / η + δ / 2 := by
    dsimp [S_shift]
    linarith
  have hH1_shift : ∀ t, S_shift (t + 1) ≤ S_shift t + η * γ_ps - η * c₃ * E t := fun t => by
    dsimp [S_shift]
    linarith [hH1 t]
  have hH2_shift :
      ∀ t, S_shift t ≤ 2 / η + δ / 2 → 2 / η + δ / 2 < S_shift (t + 1) → E_min ≤ E (t + 1) := by
    intro t hprev hcur
    dsimp [S_shift] at hprev hcur
    exact hH2 t (by linarith) (by linarith)
  have hH3_shift :
      ∀ t, 2 / η + δ / 2 < S_shift t → E_min ≤ E t →
        min ((1 + η * (δ / 2)) * E t) E_sat ≤ E (t + 1) :=
    fun t _ hEt => hH3_all t hEt
  obtain ⟨hRet_shift, hCeil_shift⟩ :=
    dynamic_eos_finite_return_and_uniform_ceiling
      S_shift E η (δ / 2) γ_ps c₃ E_min E_sat K₁ K₂
      hη hδ2 hγ hc₃ hEmin hE_le hμ hK₁ hK₂ hE_nn
      hH0_shift hH1_shift hH2_shift hH3_shift
  have hRet :
      ∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
        ∃ k ≤ K₁ + K₂, 1 ≤ k ∧ S (t₀ + k) ≤ 2 / η + δ := by
    intro t₀ h1 hprev hcur
    obtain ⟨k, hk_le, hk_ge, hk_ret⟩ :=
      hRet_shift t₀ h1 (by dsimp [S_shift]; linarith) (by dsimp [S_shift]; linarith)
    exact ⟨k, hk_le, hk_ge, by dsimp [S_shift] at hk_ret; linarith⟩
  have hCeil : ∀ t, S t ≤ 2 / η + C_ov ∧ S t ≤ 2 / η + C_ov_explicit := fun t => by
    have hst := hCeil_shift t
    dsimp [S_shift] at hst
    have h1 : S t ≤ 2 / η + C_ov := by dsimp [C_ov]; linarith
    exact ⟨h1, by linarith⟩
  have hCov_exp_nn : 0 ≤ C_ov_explicit :=
    le_trans (by dsimp [C_ov]; positivity) hCov_ub
  refine ⟨⟨hrEoS_pos, hEoS_def⟩, hCov_ub, hmvt_all, hH3_all, hRegI, hRet, hCeil, ?_, ?_⟩
  · intro t τ_k htub
    exact dynamic_cancellation_tension_ceiling hlam (hCeil t).2 htub
  · intro τ_k hτ
    have htax := dynamic_holonomy_eta_scaling_taxonomy
      (η := η) (S_max := 2 / η + C_ov_explicit)
      (C_ov := C_ov_explicit) (τ := τ_k) (E₀ := E₀) (lam_w := lam_w)
      (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := δ_tube)
      hη rfl hCov_exp_nn hτ hE₀ hlam one_pos one_pos hDmax
    exact ⟨htax.2.2.2.1, htax.2.2.2.2.2⟩

end
end
end Paper.Ch5Bridge5B
