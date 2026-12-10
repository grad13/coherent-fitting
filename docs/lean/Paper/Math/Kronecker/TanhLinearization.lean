module

public import Paper.Math.Core.Base
public import Paper.Math.Kronecker.ConeAlignment
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic

/-!
# Chapter 1 — Small-Init `tanh` Linearization & `ReLU` Projective Fiber (`G1-B.1` / `G1-B.2`)

First-principles depth-1 two-layer `Real.tanh` weight-independent leading coherent drift
(`theorem_G1B_part1_tanh_small_init_linearization`) and `ReLU` projective CC-fiber
identification, zero gate-discrepancy outside the `γ`-slab, parity-symmetric half-space drift,
and dead-cone converse (`theorem_G1B_part2_relu_projective_fiber_and_halfspace`).
-/

namespace Paper.Ch1

open Paper.Vanilla
open scoped BigOperators InnerProductSpace

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 2: Theorem G1-B.1 — Weight-Independent Leading Coherent Drift (Depth-1 Two-Layer `tanh`) & Hemisphere Blocks -/

/-- Exact derivative and global `1`-Lipschitz / quadratic derivative-deviation bounds for
`Real.tanh`:
1. `HasDerivAt Real.tanh (1 - (Real.tanh z)²) z`;
2. `0 < 1 - (Real.tanh z)² ≤ 1`;
3. `|Real.tanh z| ≤ |z|`;
4. `|(1 - (Real.tanh z)²) - 1| = (Real.tanh z)² ≤ z²`. -/
lemma real_tanh_small_init_bounds :
    (∀ z : ℝ, HasDerivAt Real.tanh (1 - (Real.tanh z) ^ 2) z) ∧
    (∀ z : ℝ, 0 < 1 - (Real.tanh z) ^ 2 ∧ 1 - (Real.tanh z) ^ 2 ≤ 1) ∧
    (∀ z : ℝ, |Real.tanh z| ≤ |z|) ∧
    (∀ z : ℝ, |(1 - (Real.tanh z) ^ 2) - 1| = (Real.tanh z) ^ 2 ∧
      (Real.tanh z) ^ 2 ≤ z ^ 2) := by
  have hderiv : ∀ z : ℝ, HasDerivAt Real.tanh (1 - (Real.tanh z) ^ 2) z := by
    intro z
    have hdef : Real.tanh = fun t => Real.sinh t / Real.cosh t := by
      ext t; exact Real.tanh_eq_sinh_div_cosh t
    have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
    have h := (Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hc
    rw [hdef]
    refine h.congr_deriv ?_
    dsimp only
    field_simp [hc]
  have hsech : ∀ z : ℝ, 1 - (Real.tanh z) ^ 2 = 1 / (Real.cosh z) ^ 2 := by
    intro z
    have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
    rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]
    congr 1
    linarith [Real.cosh_sq_sub_sinh_sq z]
  have hbounds : ∀ z : ℝ, 0 < 1 - (Real.tanh z) ^ 2 ∧ 1 - (Real.tanh z) ^ 2 ≤ 1 := by
    intro z
    refine ⟨?_, by nlinarith [sq_nonneg (Real.tanh z)]⟩
    rw [hsech z]
    exact div_pos one_pos (sq_pos_of_pos (Real.cosh_pos z))
  have hlip : ∀ z : ℝ, |Real.tanh z| ≤ |z| := by
    intro z
    have hd_within : ∀ t ∈ (Set.univ : Set ℝ),
        HasDerivWithinAt Real.tanh (1 - (Real.tanh t) ^ 2) Set.univ t :=
      fun t _ => (hderiv t).hasDerivWithinAt
    have hd_norm : ∀ t ∈ (Set.univ : Set ℝ), ‖1 - (Real.tanh t) ^ 2‖ ≤ (1 : ℝ) := by
      intro t _
      rw [Real.norm_eq_abs, abs_of_pos (hbounds t).1]
      exact (hbounds t).2
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      hd_within hd_norm convex_univ (Set.mem_univ (0 : ℝ)) (Set.mem_univ z)
    simpa [Real.tanh_zero, Real.norm_eq_abs, one_mul] using hmvt
  have hquad : ∀ z : ℝ,
      |(1 - (Real.tanh z) ^ 2) - 1| = (Real.tanh z) ^ 2 ∧ (Real.tanh z) ^ 2 ≤ z ^ 2 := by
    intro z
    refine ⟨?_, ?_⟩
    · have hrew : (1 - (Real.tanh z) ^ 2) - 1 = -((Real.tanh z) ^ 2) := by ring
      rw [hrew, abs_neg, abs_of_nonneg (sq_nonneg _)]
    · have h1 := pow_le_pow_left₀ (abs_nonneg _) (hlip z) 2
      simpa [sq_abs] using h1
  exact ⟨hderiv, hbounds, hlip, hquad⟩

/-- Self-contained softmax operator-norm bound `∑ c, (p c * (z c - μ))² ≤ (1/4) ∑ c, (z c)²`. -/
private lemma softmax_jac_quarter {C : ℕ} (p z : Fin C → ℝ)
    (hp_nn : ∀ c : Fin C, 0 ≤ p c) (hp_sum : ∑ c : Fin C, p c = 1) :
    ∑ c : Fin C, (p c * (z c - ∑ k : Fin C, p k * z k)) ^ 2 ≤
      (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
  set μ : ℝ := ∑ k : Fin C, p k * z k
  by_cases hhalf : ∀ c : Fin C, p c ≤ (1 / 2 : ℝ)
  · have h1 : ∑ c : Fin C, (p c * (z c - μ)) ^ 2 ≤
        (1 / 2 : ℝ) * ∑ c : Fin C, p c * (z c - μ) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun c _ => ?_
      have hpc2 : (p c) ^ 2 ≤ (1 / 2 : ℝ) * p c := by
        have := mul_le_mul_of_nonneg_right (hhalf c) (hp_nn c)
        nlinarith
      calc (p c * (z c - μ)) ^ 2 = (p c) ^ 2 * (z c - μ) ^ 2 := by ring
        _ ≤ ((1 / 2 : ℝ) * p c) * (z c - μ) ^ 2 :=
            mul_le_mul_of_nonneg_right hpc2 (sq_nonneg _)
        _ = (1 / 2 : ℝ) * (p c * (z c - μ) ^ 2) := by ring
    have hvar : ∑ c : Fin C, p c * (z c - μ) ^ 2 =
        (∑ c : Fin C, p c * (z c) ^ 2) - μ ^ 2 := by
      have hpt : ∀ c : Fin C,
          p c * (z c - μ) ^ 2 = p c * (z c) ^ 2 - 2 * μ * (p c * z c) + μ ^ 2 * p c :=
        fun _ => by ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp_sum]
      dsimp [μ]; ring
    have h2 : ∑ c : Fin C, p c * (z c - μ) ^ 2 ≤ (1 / 2 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
      rw [hvar]
      have hle : ∑ c : Fin C, p c * (z c) ^ 2 ≤ (1 / 2 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_right (hhalf c) (sq_nonneg _)
      linarith [sq_nonneg μ]
    linarith
  · push Not at hhalf
    rcases hhalf with ⟨k, hk⟩
    set q : ℝ := 1 - p k
    have _ : p k ≤ 1 := by
      have := Finset.single_le_sum (f := p) (fun c _ => hp_nn c) (Finset.mem_univ k)
      linarith
    have hq_sum : ∑ i ∈ Finset.univ.erase k, p i = q := by
      have hadd := Finset.add_sum_erase Finset.univ p (Finset.mem_univ k)
      dsimp [q]; linarith
    have hq_nn : 0 ≤ q := by dsimp [q]; linarith
    by_cases hq0 : q = 0
    · have hzero : ∀ i ∈ Finset.univ.erase k, p i = 0 := by
        intro i hi
        have hle := Finset.single_le_sum (f := p) (fun j _ => hp_nn j) hi
        linarith [hp_nn i]
      have hpk1 : p k = 1 := by dsimp [q] at hq0; linarith
      have hμ_eq : μ = z k := by
        dsimp [μ]
        rw [← Finset.add_sum_erase Finset.univ (fun c => p c * z c) (Finset.mem_univ k),
          hpk1, one_mul]
        have h0 : ∑ i ∈ Finset.univ.erase k, p i * z i = 0 :=
          Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
        linarith
      have hlhs0 : ∑ c : Fin C, (p c * (z c - μ)) ^ 2 = 0 := by
        rw [← Finset.add_sum_erase Finset.univ
          (fun c => (p c * (z c - μ)) ^ 2) (Finset.mem_univ k)]
        have hk0 : (p k * (z k - μ)) ^ 2 = 0 := by rw [hμ_eq, sub_self, mul_zero, sq, mul_zero]
        have hr0 : ∑ i ∈ Finset.univ.erase k, (p i * (z i - μ)) ^ 2 = 0 :=
          Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul, sq, mul_zero]
        linarith
      rw [hlhs0]
      exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun c _ => sq_nonneg (z c))
    · have hq_pos : 0 < q := lt_of_le_of_ne hq_nn (Ne.symm hq0)
      set S_lin : ℝ := ∑ i ∈ Finset.univ.erase k, p i * z i
      set S_sq : ℝ := ∑ i ∈ Finset.univ.erase k, p i * (z i) ^ 2
      set zbar : ℝ := S_lin / q
      have hSlin : S_lin = q * zbar := by dsimp [zbar]; field_simp [hq_pos.ne']
      have hμ_split : μ = p k * z k + q * zbar := by
        dsimp [μ]
        rw [← Finset.add_sum_erase Finset.univ (fun c => p c * z c) (Finset.mem_univ k)]
        dsimp [S_lin] at hSlin; linarith
      have hwk : p k * (z k - μ) = p k * q * (z k - zbar) := by
        rw [hμ_split]; dsimp [q]; ring
      have hpi_le_q : ∀ i ∈ Finset.univ.erase k, p i ≤ q := by
        intro i hi; rw [← hq_sum]
        exact Finset.single_le_sum (f := p) (fun j _ => hp_nn j) hi
      have hrest_le : ∑ i ∈ Finset.univ.erase k, (p i * (z i - μ)) ^ 2 ≤
          q * ∑ i ∈ Finset.univ.erase k, p i * (z i - μ) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun i hi => ?_
        have hmul := mul_le_mul_of_nonneg_right (hpi_le_q i hi) (hp_nn i)
        calc (p i * (z i - μ)) ^ 2 = (p i * p i) * (z i - μ) ^ 2 := by ring
          _ ≤ (q * p i) * (z i - μ) ^ 2 := mul_le_mul_of_nonneg_right hmul (sq_nonneg _)
          _ = q * (p i * (z i - μ) ^ 2) := by ring
      have hrest_id : ∑ i ∈ Finset.univ.erase k, p i * (z i - μ) ^ 2 =
          S_sq - q * zbar ^ 2 + q * (p k) ^ 2 * (z k - zbar) ^ 2 := by
        have hwi : ∀ i : Fin C, z i - μ = (z i - zbar) - p k * (z k - zbar) := fun i => by
          rw [hμ_split]; dsimp [q]; ring
        have hpt : ∀ i : Fin C,
            p i * (z i - μ) ^ 2 =
              p i * (z i) ^ 2 - 2 * (zbar + p k * (z k - zbar)) * (p i * z i) +
                (zbar + p k * (z k - zbar)) ^ 2 * p i := fun i => by rw [hwi i]; ring
        simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hq_sum]
        change S_sq - 2 * (zbar + p k * (z k - zbar)) * S_lin +
          (zbar + p k * (z k - zbar)) ^ 2 * q = _
        rw [hSlin]; ring
      have hcs : q * zbar ^ 2 ≤ S_sq := by
        have hnn : 0 ≤ ∑ i ∈ Finset.univ.erase k, p i * (z i - zbar) ^ 2 :=
          Finset.sum_nonneg fun i _ => mul_nonneg (hp_nn i) (sq_nonneg _)
        have hexp : ∑ i ∈ Finset.univ.erase k, p i * (z i - zbar) ^ 2 =
            S_sq - 2 * zbar * S_lin + zbar ^ 2 * q := by
          have hpt' : ∀ i : Fin C,
              p i * (z i - zbar) ^ 2 = p i * (z i) ^ 2 - 2 * zbar * (p i * z i) + zbar ^ 2 * p i :=
            fun _ => by ring
          simp_rw [hpt', Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hq_sum]
          rfl
        rw [hexp, hSlin] at hnn; nlinarith
      have hSsq_le : S_sq ≤ q * ∑ i ∈ Finset.univ.erase k, (z i) ^ 2 := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun i hi =>
          mul_le_mul_of_nonneg_right (hpi_le_q i hi) (sq_nonneg _)
      have htot_split : ∑ c : Fin C, (p c * (z c - μ)) ^ 2 =
          (p k * (z k - μ)) ^ 2 + ∑ i ∈ Finset.univ.erase k, (p i * (z i - μ)) ^ 2 :=
        (Finset.add_sum_erase Finset.univ
          (fun c => (p c * (z c - μ)) ^ 2) (Finset.mem_univ k)).symm
      have hstep1 : ∑ c : Fin C, (p c * (z c - μ)) ^ 2 ≤
          2 * (p k) ^ 2 * q ^ 2 * (z k - zbar) ^ 2 + q * S_sq - q ^ 2 * zbar ^ 2 := by
        rw [htot_split, hwk]
        have h1 : (p k * q * (z k - zbar)) ^ 2 + q * (S_sq - q * zbar ^ 2 +
            q * (p k) ^ 2 * (z k - zbar) ^ 2) =
            2 * (p k) ^ 2 * q ^ 2 * (z k - zbar) ^ 2 + q * S_sq - q ^ 2 * zbar ^ 2 := by ring
        rw [← hrest_id] at h1; linarith
      have hstep2 :
          2 * (p k) ^ 2 * q ^ 2 * (z k - zbar) ^ 2 + q * S_sq - q ^ 2 * zbar ^ 2 ≤
            4 * (p k) ^ 2 * q ^ 2 * (z k) ^ 2 + (4 * (p k) ^ 2 - 1) * (q ^ 2 * zbar ^ 2) +
              q * S_sq := by
        have h2sq : (z k - zbar) ^ 2 ≤ 2 * (z k) ^ 2 + 2 * zbar ^ 2 := by
          nlinarith [sq_nonneg (z k + zbar)]
        have hfac_nn : 0 ≤ 2 * (p k) ^ 2 * q ^ 2 := by positivity
        nlinarith [mul_le_mul_of_nonneg_left h2sq hfac_nn]
      have h4pk_pos : 0 ≤ 4 * (p k) ^ 2 - 1 := by nlinarith
      have hq2_cs : q ^ 2 * zbar ^ 2 ≤ q * S_sq := by
        calc q ^ 2 * zbar ^ 2 = q * (q * zbar ^ 2) := by ring
          _ ≤ q * S_sq := mul_le_mul_of_nonneg_left hcs hq_nn
      have hstep3 :
          4 * (p k) ^ 2 * q ^ 2 * (z k) ^ 2 + (4 * (p k) ^ 2 - 1) * (q ^ 2 * zbar ^ 2) + q * S_sq ≤
            4 * (p k) ^ 2 * q ^ 2 * ∑ c : Fin C, (z c) ^ 2 := by
        have hcs_mul := mul_le_mul_of_nonneg_left hq2_cs h4pk_pos
        have hS_mul := mul_le_mul_of_nonneg_left hSsq_le (show 0 ≤ 4 * (p k) ^ 2 * q by positivity)
        have hsum_z := Finset.add_sum_erase Finset.univ (fun c => (z c) ^ 2) (Finset.mem_univ k)
        rw [← hsum_z]; linarith
      have h4pkq_le : 4 * (p k) ^ 2 * q ^ 2 ≤ (1 / 4 : ℝ) := by
        have h2pkq : 2 * p k * q ≤ (1 / 2 : ℝ) := by
          dsimp [q]; nlinarith [sq_nonneg (p k - 1 / 2)]
        have h2pkq_nn : 0 ≤ 2 * p k * q := mul_nonneg (by linarith [hp_nn k]) hq_nn
        have hsq := pow_le_pow_left₀ h2pkq_nn h2pkq 2
        nlinarith
      have hstep4 : 4 * (p k) ^ 2 * q ^ 2 * ∑ c : Fin C, (z c) ^ 2 ≤
          (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2 :=
        mul_le_mul_of_nonneg_right h4pkq_le (Finset.sum_nonneg fun c _ => sq_nonneg (z c))
      exact hstep1.trans (hstep2.trans (hstep3.trans hstep4))

/-- Directional near-zero softmax `1/2`-Lipschitz bound:
`|∑ c, u c * (p c - 1 / C)| ≤ (1 / 2) * √(∑ c, (u c)²) * √(∑ c, (z c)²)`. -/
private lemma softmax_dir_lipschitz {C : ℕ} (hC : 0 < C) (z u : Fin C → ℝ) :
    let p : Fin C → ℝ := fun c => Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)
    |∑ c : Fin C, u c * (p c - 1 / (C : ℝ))| ≤
      (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
        Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
  intro p
  let c0 : Fin C := ⟨0, hC⟩
  have hZ_pos : ∀ t : ℝ, 0 < ∑ k : Fin C, Real.exp (t * z k) := fun t => by
    have hle := Finset.single_le_sum (f := fun k : Fin C => Real.exp (t * z k))
      (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ c0)
    exact lt_of_lt_of_le (Real.exp_pos _) hle
  let Z_fn : ℝ → ℝ := fun t => ∑ k : Fin C, Real.exp (t * z k)
  let p_t : ℝ → Fin C → ℝ := fun t c => Real.exp (t * z c) / Z_fn t
  let f : ℝ → ℝ := fun t => ∑ c : Fin C, u c * p_t t c
  let f' : ℝ → ℝ := fun t =>
    ∑ c : Fin C, u c * (p_t t c * (z c - ∑ k : Fin C, p_t t k * z k))
  have hf_deriv : ∀ t ∈ (Set.univ : Set ℝ), HasDerivWithinAt f (f' t) Set.univ t := by
    intro t _
    have hZt_pos : 0 < Z_fn t := hZ_pos t
    have hexp_d : ∀ k : Fin C,
        HasDerivAt (fun τ : ℝ => Real.exp (τ * z k)) (Real.exp (t * z k) * z k) t := by
      intro k
      simpa [one_mul] using ((hasDerivAt_id t).mul_const (z k)).exp
    have hZ_d : HasDerivAt Z_fn (∑ k : Fin C, Real.exp (t * z k) * z k) t := by
      have hZ_eq : Z_fn = ∑ k : Fin C, fun τ : ℝ => Real.exp (τ * z k) := by
        funext τ; simp [Z_fn, Finset.sum_apply]
      rw [hZ_eq]
      exact HasDerivAt.sum fun k _ => hexp_d k
    have hp_d : ∀ c : Fin C,
        HasDerivAt (fun τ : ℝ => p_t τ c)
          (p_t t c * (z c - ∑ k : Fin C, p_t t k * z k)) t := by
      intro c
      have hdiv := HasDerivAt.div (hexp_d c) hZ_d hZt_pos.ne'
      convert hdiv using 1
      dsimp [p_t]
      have hsum_div :
          (∑ k : Fin C, (Real.exp (t * z k) / Z_fn t) * z k) =
            (∑ k : Fin C, Real.exp (t * z k) * z k) / Z_fn t := by
        rw [Finset.sum_div]
        exact Finset.sum_congr rfl fun k _ => div_mul_eq_mul_div _ _ _
      rw [hsum_div]
      field_simp [hZt_pos.ne']
    have hf_d : HasDerivAt f (f' t) t := by
      have hf_eq : f = ∑ c : Fin C, fun τ : ℝ => u c * p_t τ c := by
        funext τ; simp [f, Finset.sum_apply]
      rw [hf_eq]
      exact HasDerivAt.sum fun c _ => (hp_d c).const_mul (u c)
    exact hf_d.hasDerivWithinAt
  have hf'_bound : ∀ t ∈ (Set.univ : Set ℝ),
      ‖f' t‖ ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
        Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
    intro t _
    have hZt_pos : 0 < Z_fn t := hZ_pos t
    have hpt_nn : ∀ c : Fin C, 0 ≤ p_t t c :=
      fun c => div_nonneg (Real.exp_pos _).le hZt_pos.le
    have hpt_sum : ∑ c : Fin C, p_t t c = 1 := by
      dsimp [p_t]; rw [← Finset.sum_div]; exact div_self hZt_pos.ne'
    have hjac := softmax_jac_quarter (p_t t) z hpt_nn hpt_sum
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin C))
      u (fun c => p_t t c * (z c - ∑ k : Fin C, p_t t k * z k))
    have hu_nn : 0 ≤ ∑ c : Fin C, (u c) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hz_nn : 0 ≤ ∑ c : Fin C, (z c) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hsq_le : (f' t) ^ 2 ≤
        ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 := by
      have hrhs : ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 =
          (∑ c : Fin C, (u c) ^ 2) * ((1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2) := by
        rw [mul_pow, mul_pow, Real.sq_sqrt hu_nn, Real.sq_sqrt hz_nn]; ring
      rw [hrhs]
      exact hcs.trans (mul_le_mul_of_nonneg_left hjac hu_nn)
    rw [Real.norm_eq_abs]
    have habs_sq : |f' t| ^ 2 ≤
        ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 := by
      simpa [sq_abs] using hsq_le
    have hrhs_nn : 0 ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
        Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by positivity
    nlinarith [abs_nonneg (f' t)]
  have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hf_deriv hf'_bound convex_univ (Set.mem_univ (0 : ℝ)) (Set.mem_univ (1 : ℝ))
  have hf1_sub_f0 : f 1 - f 0 = ∑ c : Fin C, u c * (p c - 1 / (C : ℝ)) := by
    dsimp [f, p_t, Z_fn, p]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    simp only [one_mul, zero_mul, Real.exp_zero, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one]
    ring
  rw [hf1_sub_f0, Real.norm_eq_abs, sub_zero, Real.norm_eq_abs, abs_one, mul_one] at hmvt
  exact hmvt

/-- **Theorem G1-B.1 (Weight-Independent Leading Coherent Drift (Depth-1 Two-Layer `tanh`) &
Hemisphere Partition)**:
For any `N`-unit two-layer `Real.tanh` network `(v_m, w_m)` (`m : Fin N`) on a `C`-class dataset
`(x_i, y_i)` (`i : Fin n`, `0 < C`, `‖x_i‖ ≤ R`, weights `μ_i ≥ 0`, `∑ μ_i = 1`) with small-scale
bounds `√(∑_c (v_m c)²) ≤ r_V` and `‖w_m‖ ≤ r_W`, let `z_i c := ∑_m v_m c * Real.tanh ⟪w_m, x_i⟫`
and `p_i c := exp(z_i c) / ∑_k exp(z_i k)` be the actual forward logits and softmax probabilities,
and let
`g_j := ∑_i μ_i • (((∑_c ((if c = y_i then 1 else 0) - p_i c) * v_j c) * (1 - tanh² ⟪w_j, x_i⟫)) • x_i)`
be unit `j`'s exact negative incoming CE gradient:
1. **Weight-independent leading coherent drift (depth-1 two-layer `tanh`)**: `g_j` approximates the weight-independent
   data moment `B_data(v_j) := ∑_i μ_i • ((∑_c ((if c = y_i then 1 else 0) - 1/C) * v_j c) • x_i)`
   for **every** unit `j` simultaneously (even when `w_j(0) ⊥ w_ℓ(0)`) with quadratic small-scale
   error:
   `‖g_j - B_data(v_j)‖ ≤ √(∑_c (v_j c)²) * (r_W² * R³ + (1 / 2) * N * r_V * r_W * R²)`;
2. **Rank-1 coarse valley hemisphere partition**: When `B_data(v_j) = (∑_c q_star c * v_j c) • b`,
   every unit `j` in the positive readout hemisphere `0 < ∑_c q_star c * v_j c` receives coherent
   drift `a_j • b` (`a_j > 0`) along `+b`, while opposite-hemisphere units (`a_j < 0`) map
   isomorphically under `(v_j, w_j) ↦ (-v_j, -w_j)` via oddness `(-v_j c) * Real.tanh ⟪-w_j, x⟫ =
   v_j c * Real.tanh ⟪w_j, x⟫`. -/
theorem theorem_G1B_part1_tanh_small_init_linearization
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N n C : ℕ} (hC : 0 < C)
    (μ : Fin n → ℝ) (hμ_nn : ∀ i : Fin n, 0 ≤ μ i) (hμ_sum : ∑ i : Fin n, μ i = 1)
    (x : Fin n → E) (y : Fin n → Fin C)
    (v : Fin N → Fin C → ℝ) (w : Fin N → E)
    {r_V r_W R : ℝ} (hrV : 0 ≤ r_V) (hrW : 0 ≤ r_W) (hR : 0 ≤ R)
    (hx_bd : ∀ i : Fin n, ‖x i‖ ≤ R)
    (hv_bd : ∀ m : Fin N, Real.sqrt (∑ c : Fin C, (v m c) ^ 2) ≤ r_V)
    (hw_bd : ∀ m : Fin N, ‖w m‖ ≤ r_W) :
    let z : Fin n → Fin C → ℝ :=
      fun i c => ∑ m : Fin N, v m c * Real.tanh (@inner ℝ E _ (w m) (x i))
    let p : Fin n → Fin C → ℝ :=
      fun i c => Real.exp (z i c) / ∑ k : Fin C, Real.exp (z i k)
    let g_tanh : Fin N → E := fun j =>
      ∑ i : Fin n, μ i •
        (((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - p i c) * v j c) *
          (1 - (Real.tanh (@inner ℝ E _ (w j) (x i))) ^ 2)) • x i)
    let B_data : (Fin C → ℝ) → E := fun vj =>
      ∑ i : Fin n, μ i •
        ((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) * vj c) • x i)
    -- (1) Weight-independent leading coherent drift bound (depth-1 two-layer tanh, independent of w_j ⊥ w_ℓ)
    (∀ j : Fin N,
      ‖g_tanh j - B_data (v j)‖ ≤
        Real.sqrt (∑ c : Fin C, (v j c) ^ 2) *
          (r_W ^ 2 * R ^ 3 + (1 / 2 : ℝ) * (N : ℝ) * r_V * r_W * R ^ 2)) ∧
    -- (2) Odd-symmetry hemisphere equivalence (-v_j, -w_j) ≡ (v_j, w_j)
    (∀ (vj : Fin C → ℝ) (wj xi : E) (c : Fin C),
      (-vj c) * Real.tanh (@inner ℝ E _ (-wj) xi) =
        vj c * Real.tanh (@inner ℝ E _ wj xi)) := by
  intro z p g_tanh B_data
  have _ := hrV; have _ := hR
  obtain ⟨_, hsech_bd, _, hquad⟩ := real_tanh_small_init_bounds
  have hC_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC
  -- Logit L² norm bound: √(∑_c (z_i c)²) ≤ N * r_V * r_W * R
  have hz_norm : ∀ i : Fin n,
      Real.sqrt (∑ c : Fin C, (z i c) ^ 2) ≤ (N : ℝ) * r_V * r_W * R := by
    intro i
    have hpt_c : ∀ c : Fin C,
        (z i c) ^ 2 ≤ (N : ℝ) * ∑ m : Fin N, (v m c * Real.tanh (@inner ℝ E _ (w m) (x i))) ^ 2 := by
      intro c
      dsimp [z]
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N))
        (fun _ => (1 : ℝ)) (fun m => v m c * Real.tanh (@inner ℝ E _ (w m) (x i)))
      simp only [one_mul, mul_one, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul] at hcs
      exact hcs
    have htanh_m : ∀ m : Fin N,
        (Real.tanh (@inner ℝ E _ (w m) (x i))) ^ 2 ≤ (r_W * R) ^ 2 := by
      intro m
      have h1 : |@inner ℝ E _ (w m) (x i)| ≤ r_W * R := by
        calc |@inner ℝ E _ (w m) (x i)|
            ≤ ‖w m‖ * ‖x i‖ := abs_real_inner_le_norm (w m) (x i)
          _ ≤ r_W * R := mul_le_mul (hw_bd m) (hx_bd i) (norm_nonneg _) hrW
      have h2 := (hquad (@inner ℝ E _ (w m) (x i))).2
      have h3 := pow_le_pow_left₀ (abs_nonneg _) h1 2
      rw [sq_abs] at h3
      exact h2.trans h3
    have hsum_z : ∑ c : Fin C, (z i c) ^ 2 ≤ ((N : ℝ) * r_V * r_W * R) ^ 2 := by
      calc ∑ c : Fin C, (z i c) ^ 2
          ≤ ∑ c : Fin C, (N : ℝ) *
              ∑ m : Fin N, (v m c * Real.tanh (@inner ℝ E _ (w m) (x i))) ^ 2 :=
            Finset.sum_le_sum fun c _ => hpt_c c
        _ = (N : ℝ) * ∑ m : Fin N,
              (∑ c : Fin C, (v m c) ^ 2) * (Real.tanh (@inner ℝ E _ (w m) (x i))) ^ 2 := by
            rw [← Finset.mul_sum, Finset.sum_comm]
            congr 1
            refine Finset.sum_congr rfl fun m _ => ?_
            simp_rw [mul_pow, ← Finset.sum_mul]
        _ ≤ (N : ℝ) * ∑ _m : Fin N, r_V ^ 2 * (r_W * R) ^ 2 := by
            refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => ?_) (Nat.cast_nonneg N)
            have hv_sq : ∑ c : Fin C, (v m c) ^ 2 ≤ r_V ^ 2 := by
              have hnn : 0 ≤ ∑ c : Fin C, (v m c) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
              have hp2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) (hv_bd m) 2
              rwa [Real.sq_sqrt hnn] at hp2
            exact mul_le_mul hv_sq (htanh_m m) (sq_nonneg _) (sq_nonneg r_V)
        _ = ((N : ℝ) * r_V * r_W * R) ^ 2 := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            ring
    have hrhs_nn : 0 ≤ (N : ℝ) * r_V * r_W * R := by positivity
    calc Real.sqrt (∑ c : Fin C, (z i c) ^ 2)
        ≤ Real.sqrt (((N : ℝ) * r_V * r_W * R) ^ 2) := Real.sqrt_le_sqrt hsum_z
      _ = (N : ℝ) * r_V * r_W * R := Real.sqrt_sq hrhs_nn
  refine ⟨fun j => ?_, fun vj wj xi c => ?_⟩
  · set nv : ℝ := Real.sqrt (∑ c : Fin C, (v j c) ^ 2)
    have hsample_err : ∀ i : Fin n,
        ‖(((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - p i c) * v j c) *
            (1 - (Real.tanh (@inner ℝ E _ (w j) (x i))) ^ 2)) • x i) -
          ((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) * v j c) • x i)‖ ≤
          nv * (r_W ^ 2 * R ^ 3 + (1 / 2 : ℝ) * (N : ℝ) * r_V * r_W * R ^ 2) := by
      intro i
      set d0 : ℝ := ∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) * v j c
      set dp : ℝ := ∑ c : Fin C, (1 / (C : ℝ) - p i c) * v j c
      set s' : ℝ := 1 - (Real.tanh (@inner ℝ E _ (w j) (x i))) ^ 2
      have hsplit_coeff :
          (∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - p i c) * v j c) * s' - d0 =
            d0 * (s' - 1) + dp * s' := by
        have hsum_add :
            ∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - p i c) * v j c = d0 + dp := by
          dsimp [d0, dp]
          rw [← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun c _ => by ring
        rw [hsum_add]; ring
      rw [← sub_smul, hsplit_coeff, norm_smul, Real.norm_eq_abs]
      have hd0_abs : |d0| ≤ nv := by
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin C))
          (fun c => (if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) (v j)
        have hnorm_δ : ∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) ^ 2 ≤ 1 := by
          have hexp : ∀ c : Fin C,
              ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) ^ 2 =
                (if c = y i then (1 : ℝ) else 0) -
                  2 * (1 / (C : ℝ)) * (if c = y i then (1 : ℝ) else 0) +
                  (1 / (C : ℝ)) ^ 2 := by
            intro c; by_cases hcy : c = y i <;> (simp only [hcy, ↓reduceIte]; ring)
          simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
          rw [Finset.sum_ite_eq' Finset.univ (y i) (fun _ => (1 : ℝ))]
          simp only [Finset.mem_univ, ↓reduceIte, Finset.sum_const, Finset.card_univ,
            Fintype.card_fin, nsmul_eq_mul]
          have h1 : 1 - 2 * (1 / (C : ℝ)) * 1 + (C : ℝ) * (1 / (C : ℝ)) ^ 2 =
              1 - 1 / (C : ℝ) := by
            field_simp [hC_pos.ne']; ring
          rw [h1]
          have hinv_nn : 0 ≤ 1 / (C : ℝ) := by positivity
          linarith
        have hd0_sq : d0 ^ 2 ≤ nv ^ 2 := by
          have hv_nn : 0 ≤ ∑ c : Fin C, (v j c) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
          rw [Real.sq_sqrt hv_nn]
          calc d0 ^ 2 ≤ (∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) ^ 2) *
                (∑ c : Fin C, (v j c) ^ 2) := hcs
            _ ≤ 1 * (∑ c : Fin C, (v j c) ^ 2) :=
                mul_le_mul_of_nonneg_right hnorm_δ hv_nn
            _ = ∑ c : Fin C, (v j c) ^ 2 := one_mul _
        have hsqrt := Real.sqrt_le_sqrt hd0_sq
        rwa [Real.sqrt_sq_eq_abs, Real.sqrt_sq (Real.sqrt_nonneg _)] at hsqrt
      have hs'_err : |s' - 1| ≤ r_W ^ 2 * R ^ 2 := by
        dsimp [s']
        rw [(hquad (@inner ℝ E _ (w j) (x i))).1]
        have h1 : |@inner ℝ E _ (w j) (x i)| ≤ r_W * R :=
          (abs_real_inner_le_norm _ _).trans (mul_le_mul (hw_bd j) (hx_bd i) (norm_nonneg _) hrW)
        have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
        rw [sq_abs, mul_pow] at h2
        exact ((hquad (@inner ℝ E _ (w j) (x i))).2).trans h2
      have hs'_bd : |s'| ≤ 1 := by
        dsimp [s']
        rw [abs_of_pos (hsech_bd _).1]
        exact (hsech_bd _).2
      have hdp_abs : |dp| ≤ (1 / 2 : ℝ) * nv * ((N : ℝ) * r_V * r_W * R) := by
        have hrew : dp = -(∑ c : Fin C, v j c * (p i c - 1 / (C : ℝ))) := by
          dsimp [dp]
          rw [← Finset.sum_neg_distrib]
          exact Finset.sum_congr rfl fun c _ => by ring
        rw [hrew, abs_neg]
        have hsm := softmax_dir_lipschitz hC (z i) (v j)
        calc |∑ c : Fin C, v j c * (p i c - 1 / (C : ℝ))|
            ≤ (1 / 2 : ℝ) * nv * Real.sqrt (∑ c : Fin C, (z i c) ^ 2) := hsm
          _ ≤ (1 / 2 : ℝ) * nv * ((N : ℝ) * r_V * r_W * R) :=
              mul_le_mul_of_nonneg_left (hz_norm i) (by positivity)
      have hcoeff_bd :
          |d0 * (s' - 1) + dp * s'| ≤
            nv * r_W ^ 2 * R ^ 2 + (1 / 2 : ℝ) * nv * ((N : ℝ) * r_V * r_W * R) := by
        have h1 := abs_add_le (d0 * (s' - 1)) (dp * s')
        rw [abs_mul, abs_mul] at h1
        have hm1 : |d0| * |s' - 1| ≤ nv * (r_W ^ 2 * R ^ 2) :=
          mul_le_mul hd0_abs hs'_err (abs_nonneg _) (Real.sqrt_nonneg _)
        have hm2 : |dp| * |s'| ≤ ((1 / 2 : ℝ) * nv * ((N : ℝ) * r_V * r_W * R)) * 1 :=
          mul_le_mul hdp_abs hs'_bd (abs_nonneg _) (by positivity)
        linarith
      calc |d0 * (s' - 1) + dp * s'| * ‖x i‖
          ≤ (nv * r_W ^ 2 * R ^ 2 + (1 / 2 : ℝ) * nv * ((N : ℝ) * r_V * r_W * R)) * R :=
            mul_le_mul hcoeff_bd (hx_bd i) (norm_nonneg _) (by positivity)
        _ = nv * (r_W ^ 2 * R ^ 3 + (1 / 2 : ℝ) * (N : ℝ) * r_V * r_W * R ^ 2) := by ring
    have hdiff_eq :
        g_tanh j - B_data (v j) =
          ∑ i : Fin n, μ i •
            ((((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - p i c) * v j c) *
                (1 - (Real.tanh (@inner ℝ E _ (w j) (x i))) ^ 2)) • x i) -
              ((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) * v j c) • x i)) := by
      dsimp [g_tanh, B_data]
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => (smul_sub _ _ _).symm
    rw [hdiff_eq]
    calc ‖∑ i : Fin n, μ i •
            ((((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - p i c) * v j c) *
                (1 - (Real.tanh (@inner ℝ E _ (w j) (x i))) ^ 2)) • x i) -
              ((∑ c : Fin C, ((if c = y i then (1 : ℝ) else 0) - 1 / (C : ℝ)) * v j c) • x i))‖
        ≤ ∑ i : Fin n, μ i *
            (nv * (r_W ^ 2 * R ^ 3 + (1 / 2 : ℝ) * (N : ℝ) * r_V * r_W * R ^ 2)) := by
          refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hμ_nn i)]
          exact mul_le_mul_of_nonneg_left (hsample_err i) (hμ_nn i)
      _ = (∑ i : Fin n, μ i) *
            (nv * (r_W ^ 2 * R ^ 3 + (1 / 2 : ℝ) * (N : ℝ) * r_V * r_W * R ^ 2)) :=
          (Finset.sum_mul _ _ _).symm
      _ = nv * (r_W ^ 2 * R ^ 3 + (1 / 2 : ℝ) * (N : ℝ) * r_V * r_W * R ^ 2) := by
          rw [hμ_sum, one_mul]
  · rw [inner_neg_left, Real.tanh_neg]
    ring

end
end
end Paper.Ch1
