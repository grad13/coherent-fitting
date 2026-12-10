module

public import Paper.Math.Bootstrap.ReLUKinkSlabBootstrap
import Mathlib.Tactic

/-!
# Chapter 5 — Stage-Local Intrinsic-Dimension Covering & Bernstein Fast-Rate Flip Bound
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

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

/-- Explicit ε-net log-cardinality bound and Bernstein finite-union failure ceiling
across `GridNet = explicitEuclideanGridNet p_s R ε_net` (independent of any witness net
evaluation function `z_witness`). -/
theorem stage_local_grid_log_and_union_bound
    {p_s n : ℕ} (hp : 1 ≤ p_s) (hn : 1 ≤ n)
    {R ε_net ζ p_slab : ℝ}
    (hR : 0 < R) (hε : 0 < ε_net)
    (hζ : 0 < ζ) (hζ_le : ζ ≤ 1)
    (hp_slab : 0 ≤ p_slab)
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
    (L_log ≤
      (p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) + Real.log (1 / ζ)) ∧
    (∑ g ∈ GridNet, failProb g ≤ ζ) := by
  dsimp only at hbern ⊢
  set GridNet : Finset (Fin p_s → ℝ) := explicitEuclideanGridNet p_s R ε_net with hGrid_def
  set L_log : ℝ := Real.log ((GridNet.card : ℝ) / ζ) with hL_def
  set t_grid : ℝ :=
    Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ) with ht_def
  obtain ⟨hcard_ge1, _, hcard_real, _⟩ :=
    euclidean_subspace_explicit_grid_eps_net hp hR hε
  have hcard_pos : (0 : ℝ) < (GridNet.card : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hcard_ge1)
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
  obtain ⟨_, h_union_inv, _⟩ :=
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
  exact ⟨hlog_bound, hunion_sum⟩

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
  set GridNet : Finset (Fin p_s → ℝ) := explicitEuclideanGridNet p_s R ε_net
  set L_log : ℝ := Real.log ((GridNet.card : ℝ) / ζ)
  obtain ⟨hlog_bound, hunion_sum⟩ :=
    stage_local_grid_log_and_union_bound hp hn hR hε hζ hζ_le hp_slab failProb hbern
  obtain ⟨hcard_ge1, _, _, hcover⟩ :=
    euclidean_subspace_explicit_grid_eps_net hp hR hε
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hζ_le_card : ζ ≤ (GridNet.card : ℝ) :=
    le_trans hζ_le (by exact_mod_cast hcard_ge1)
  obtain ⟨_, _, h_fast_grid⟩ :=
    bernstein_fast_rate_union_inversion hcard_ge1 hn hζ hζ_le_card hp_slab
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
end Paper.Math.Bootstrap
