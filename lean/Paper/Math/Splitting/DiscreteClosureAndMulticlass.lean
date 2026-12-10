module

public import Paper.Math.Splitting.DiscreteKStageSplitting
import Mathlib.Tactic

/-!
# Chapter 5 — Multiclass Softmax Margin Attenuation & Fine Drive
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Theorem 5C.16 (`softmax_hessian_margin_attenuation`)**:
Multiclass Softmax Fisher / Hessian attenuation under pairwise logit margin `γ₀`:
for `C : ℕ` (`1 ≤ C`), logits `z : Fin C → ℝ`, target class `y : Fin C`, and softmax probabilities
`p c = exp (z c) / ∑ k, exp (z k)`, whenever `∀ c ≠ y, γ₀ ≤ z y - z c`:
(a) `1 - p y ≤ ((C : ℝ) - 1) * exp (-γ₀)`, and
(b) for every `u : Fin C → ℝ`, the multiclass softmax Hessian quadratic form
    `∑ c, p c * (u c)² - (∑ c, p c * u c)²` satisfies
    `≤ 2 * (1 - p y) * ∑ c, (u c)² ≤ 2 * ((C : ℝ) - 1) * exp (-γ₀) * ∑ c, (u c)²`. -/
theorem softmax_hessian_margin_attenuation
    {C : ℕ} (hC : 1 ≤ C) (z : Fin C → ℝ) (y : Fin C) {γ₀ : ℝ}
    (hmargin : ∀ c : Fin C, c ≠ y → γ₀ ≤ z y - z c) :
    let p : Fin C → ℝ := fun c => Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)
    (1 - p y ≤ ((C : ℝ) - 1) * Real.exp (-γ₀)) ∧
    (∀ u : Fin C → ℝ,
      ∑ c : Fin C, p c * (u c) ^ 2 - (∑ c : Fin C, p c * u c) ^ 2 ≤
        2 * (1 - p y) * ∑ c : Fin C, (u c) ^ 2 ∧
      ∑ c : Fin C, p c * (u c) ^ 2 - (∑ c : Fin C, p c * u c) ^ 2 ≤
        2 * ((C : ℝ) - 1) * Real.exp (-γ₀) * ∑ c : Fin C, (u c) ^ 2) := by
  intro p
  set Z : ℝ := ∑ k : Fin C, Real.exp (z k)
  have hexp_le_Z : Real.exp (z y) ≤ Z :=
    Finset.single_le_sum (f := fun k : Fin C => Real.exp (z k))
      (fun k _ => (Real.exp_pos (z k)).le) (Finset.mem_univ y)
  have hZ_pos : 0 < Z := lt_of_lt_of_le (Real.exp_pos (z y)) hexp_le_Z
  have hp_nn : ∀ c : Fin C, 0 ≤ p c := fun c => div_nonneg (Real.exp_pos (z c)).le hZ_pos.le
  have hp_sum : ∑ c : Fin C, p c = 1 := by
    dsimp [p]
    rw [← Finset.sum_div]
    exact div_self hZ_pos.ne'
  have h1m_eq : 1 - p y = ∑ c ∈ Finset.univ.erase y, p c := by
    have hsplit := Finset.add_sum_erase Finset.univ p (Finset.mem_univ y)
    linarith
  have hpy_le1 : p y ≤ 1 := by
    have hnn_erase : 0 ≤ ∑ c ∈ Finset.univ.erase y, p c :=
      Finset.sum_nonneg fun c _ => hp_nn c
    linarith
  -- Part (a): 1 - p y ≤ (C - 1) * exp (-γ₀)
  have htail : 1 - p y ≤ ((C : ℝ) - 1) * Real.exp (-γ₀) := by
    have hpc_le : ∀ c ∈ Finset.univ.erase y, p c ≤ Real.exp (-γ₀) := by
      intro c hc
      have hcy : c ≠ y := (Finset.mem_erase.mp hc).1
      have hzc : z c ≤ z y + (-γ₀) := by linarith [hmargin c hcy]
      have hexp_c : Real.exp (z c) ≤ Real.exp (z y) * Real.exp (-γ₀) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr hzc
      calc p c
          = Real.exp (z c) / Z := rfl
        _ ≤ (Real.exp (z y) * Real.exp (-γ₀)) / Z :=
            div_le_div_of_nonneg_right hexp_c hZ_pos.le
        _ = (Real.exp (z y) / Z) * Real.exp (-γ₀) := by ring
        _ ≤ 1 * Real.exp (-γ₀) :=
            mul_le_mul_of_nonneg_right ((div_le_one hZ_pos).mpr hexp_le_Z) (Real.exp_pos _).le
        _ = Real.exp (-γ₀) := one_mul _
    rw [h1m_eq]
    calc ∑ c ∈ Finset.univ.erase y, p c
        ≤ ∑ _c ∈ Finset.univ.erase y, Real.exp (-γ₀) := Finset.sum_le_sum hpc_le
      _ = ((Finset.univ.erase y).card : ℝ) * Real.exp (-γ₀) := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ = ((C : ℝ) - 1) * Real.exp (-γ₀) := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ y), Finset.card_univ, Fintype.card_fin,
            Nat.cast_sub hC, Nat.cast_one]
  refine ⟨htail, ?_⟩
  -- Part (b): Elementary shift u c = (u c - u y) + u y variance bound
  intro u
  let w : Fin C → ℝ := fun c => u c - u y
  have hmean_shift : ∑ c : Fin C, p c * u c = (∑ c : Fin C, p c * w c) + u y := by
    have hpt : ∀ c : Fin C, p c * u c = p c * w c + p c * u y := fun c => by dsimp [w]; ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.sum_mul, hp_sum, one_mul]
  have hsq_shift :
      ∑ c : Fin C, p c * (u c) ^ 2 =
        (∑ c : Fin C, p c * (w c) ^ 2) + 2 * u y * (∑ c : Fin C, p c * w c) + (u y) ^ 2 := by
    have hpt : ∀ c : Fin C,
        p c * (u c) ^ 2 =
          p c * (w c) ^ 2 + 2 * u y * (p c * w c) + (u y) ^ 2 * p c := fun c => by
      dsimp [w]; ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, hp_sum, mul_one]
  have hvar_shift :
      ∑ c : Fin C, p c * (u c) ^ 2 - (∑ c : Fin C, p c * u c) ^ 2 =
        ∑ c : Fin C, p c * (w c) ^ 2 - (∑ c : Fin C, p c * w c) ^ 2 := by
    rw [hsq_shift, hmean_shift]; ring
  have herase_w :
      ∑ c : Fin C, p c * (w c) ^ 2 = ∑ c ∈ Finset.univ.erase y, p c * (u c - u y) ^ 2 := by
    rw [← Finset.add_sum_erase Finset.univ (fun c => p c * (w c) ^ 2) (Finset.mem_univ y)]
    simp [w]
  have hquad1 :
      ∑ c : Fin C, p c * (u c) ^ 2 - (∑ c : Fin C, p c * u c) ^ 2 ≤
        2 * (1 - p y) * ∑ c : Fin C, (u c) ^ 2 := by
    rw [hvar_shift]
    have hdrop_mean :
        ∑ c : Fin C, p c * (w c) ^ 2 - (∑ c : Fin C, p c * w c) ^ 2 ≤
          ∑ c ∈ Finset.univ.erase y, p c * (u c - u y) ^ 2 := by
      rw [← herase_w]
      linarith [sq_nonneg (∑ c : Fin C, p c * w c)]
    have h2sq :
        ∑ c ∈ Finset.univ.erase y, p c * (u c - u y) ^ 2 ≤
          2 * (∑ c ∈ Finset.univ.erase y, p c * (u c) ^ 2) + 2 * (1 - p y) * (u y) ^ 2 := by
      calc ∑ c ∈ Finset.univ.erase y, p c * (u c - u y) ^ 2
          ≤ ∑ c ∈ Finset.univ.erase y, (2 * (p c * (u c) ^ 2) + 2 * (u y) ^ 2 * p c) := by
            refine Finset.sum_le_sum fun c _ => ?_
            have hcs : (u c - u y) ^ 2 ≤ 2 * (u c) ^ 2 + 2 * (u y) ^ 2 := by
              nlinarith [sq_nonneg (u c + u y)]
            have hmul := mul_le_mul_of_nonneg_left hcs (hp_nn c)
            linarith
        _ = 2 * (∑ c ∈ Finset.univ.erase y, p c * (u c) ^ 2) +
              2 * (u y) ^ 2 * (∑ c ∈ Finset.univ.erase y, p c) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
        _ = 2 * (∑ c ∈ Finset.univ.erase y, p c * (u c) ^ 2) + 2 * (1 - p y) * (u y) ^ 2 := by
            rw [← h1m_eq]; ring
    have hpc_le_1m :
        ∑ c ∈ Finset.univ.erase y, p c * (u c) ^ 2 ≤
          (1 - p y) * ∑ c ∈ Finset.univ.erase y, (u c) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun c hc => ?_
      have hle_sum : p c ≤ 1 - p y := by
        rw [h1m_eq]
        exact Finset.single_le_sum (f := p) (fun k _ => hp_nn k) hc
      exact mul_le_mul_of_nonneg_right hle_sum (sq_nonneg (u c))
    have hsum_u_split :
        (u y) ^ 2 + ∑ c ∈ Finset.univ.erase y, (u c) ^ 2 = ∑ c : Fin C, (u c) ^ 2 :=
      Finset.add_sum_erase Finset.univ (fun c => (u c) ^ 2) (Finset.mem_univ y)
    have hcomb :
        2 * (∑ c ∈ Finset.univ.erase y, p c * (u c) ^ 2) + 2 * (1 - p y) * (u y) ^ 2 ≤
          2 * (1 - p y) * ∑ c : Fin C, (u c) ^ 2 := by
      rw [← hsum_u_split]
      linarith
    exact hdrop_mean.trans (h2sq.trans hcomb)
  have hquad2 :
      ∑ c : Fin C, p c * (u c) ^ 2 - (∑ c : Fin C, p c * u c) ^ 2 ≤
        2 * ((C : ℝ) - 1) * Real.exp (-γ₀) * ∑ c : Fin C, (u c) ^ 2 := by
    have hu_nn : 0 ≤ ∑ c : Fin C, (u c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg (u c)
    have h2 : 2 * (1 - p y) ≤ 2 * ((C : ℝ) - 1) * Real.exp (-γ₀) := by linarith
    exact hquad1.trans (mul_le_mul_of_nonneg_right h2 hu_nn)
  exact ⟨hquad1, hquad2⟩

/-- **Theorem 5C.17 (`coarse_superclass_softmax_hessian_attenuation_and_fine_drive`)**:
Coarse-superclass softmax Hessian attenuation and simultaneous unattenuated fine-sibling
splitting drive: for a coarse superclass block `S : Finset (Fin C)` containing target class `y`,
whenever every out-of-superclass logit `c ∉ S` satisfies `γ₀ ≤ z y - z c` (with NO margin
assumption between fine siblings inside `S`):
(1) the out-of-superclass probability mass satisfies
    `1 - ∑ s ∈ S, p s ≤ |Finset.univ \ S| * exp (-γ₀)`,
(2) for any coarse block-constant readout `v : Fin C → ℝ` (`∀ s ∈ S, v s = v y`) with
    out-of-superclass deviation `|v c - v y| ≤ Δ_v`, the softmax Hessian quadratic form
    along `v` is attenuated to `≤ (1 - ∑ s ∈ S, p s) * Δ_v ^ 2 ≤ |Finset.univ \ S| * exp (-γ₀) * Δ_v ^ 2`,
(3) for any degenerate fine sibling `y' ∈ S` (`y' ≠ y`, `z y' = z y`), the pairwise splitting
    contrast `u_fine = e_y - e_{y'}` retains unit cross-entropy drive `(1 - p y) - (0 - p y') = 1`
    and unattenuated softmax Hessian curvature `2 * p y` (which is bounded below by
    `2 * (1 - |Finset.univ \ S| * exp (-γ₀)) / S.card` when `z` is constant on `S`). -/
theorem coarse_superclass_softmax_hessian_attenuation_and_fine_drive
    {C : ℕ} (S : Finset (Fin C)) (z : Fin C → ℝ) (y : Fin C) (hy : y ∈ S) {γ₀ : ℝ}
    (hcoarse_margin : ∀ c : Fin C, c ∉ S → γ₀ ≤ z y - z c) :
    let p : Fin C → ℝ := fun c => Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)
    (1 - (∑ s ∈ S, p s) ≤ (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀)) ∧
    (∀ (v : Fin C → ℝ) (Δ_v : ℝ),
      0 ≤ Δ_v →
      (∀ s ∈ S, v s = v y) →
      (∀ c : Fin C, c ∉ S → |v c - v y| ≤ Δ_v) →
      ∑ c : Fin C, p c * (v c) ^ 2 - (∑ c : Fin C, p c * v c) ^ 2 ≤
          (1 - ∑ s ∈ S, p s) * Δ_v ^ 2 ∧
      ∑ c : Fin C, p c * (v c) ^ 2 - (∑ c : Fin C, p c * v c) ^ 2 ≤
          (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀) * Δ_v ^ 2) ∧
    (∀ (y' : Fin C), y' ∈ S → y' ≠ y → z y' = z y →
      let u_fine : Fin C → ℝ := fun c => if c = y then 1 else if c = y' then -1 else 0
      ((1 - p y) - (0 - p y') = 1) ∧
      (∑ c : Fin C, p c * (u_fine c) ^ 2 - (∑ c : Fin C, p c * u_fine c) ^ 2 = 2 * p y) ∧
      ((∀ s ∈ S, z s = z y) →
        2 * (1 - (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀)) / (S.card : ℝ) ≤
          ∑ c : Fin C, p c * (u_fine c) ^ 2 - (∑ c : Fin C, p c * u_fine c) ^ 2)) := by
  intro p
  set Z : ℝ := ∑ k : Fin C, Real.exp (z k)
  have hexp_le_Z : Real.exp (z y) ≤ Z :=
    Finset.single_le_sum (f := fun k : Fin C => Real.exp (z k))
      (fun k _ => (Real.exp_pos (z k)).le) (Finset.mem_univ y)
  have hZ_pos : 0 < Z := lt_of_lt_of_le (Real.exp_pos (z y)) hexp_le_Z
  have hp_nn : ∀ c : Fin C, 0 ≤ p c := fun c => div_nonneg (Real.exp_pos (z c)).le hZ_pos.le
  have hp_sum : ∑ c : Fin C, p c = 1 := by
    dsimp [p]
    rw [← Finset.sum_div]
    exact div_self hZ_pos.ne'
  have h1m_S_eq : 1 - ∑ s ∈ S, p s = ∑ c ∈ Finset.univ \ S, p c := by
    have hsplit := Finset.sum_sdiff (f := p) (Finset.subset_univ S)
    linarith [hp_sum]
  -- Part 1: Coarse superclass probability saturation
  have hcoarse_tail :
      1 - (∑ s ∈ S, p s) ≤ (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀) := by
    have hpc_le : ∀ c ∈ Finset.univ \ S, p c ≤ Real.exp (-γ₀) := by
      intro c hc
      have hcS : c ∉ S := (Finset.mem_sdiff.mp hc).2
      have hzc : z c ≤ z y + (-γ₀) := by linarith [hcoarse_margin c hcS]
      have hexp_c : Real.exp (z c) ≤ Real.exp (z y) * Real.exp (-γ₀) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr hzc
      calc p c
          = Real.exp (z c) / Z := rfl
        _ ≤ (Real.exp (z y) * Real.exp (-γ₀)) / Z :=
            div_le_div_of_nonneg_right hexp_c hZ_pos.le
        _ = (Real.exp (z y) / Z) * Real.exp (-γ₀) := by ring
        _ ≤ 1 * Real.exp (-γ₀) :=
            mul_le_mul_of_nonneg_right ((div_le_one hZ_pos).mpr hexp_le_Z) (Real.exp_pos _).le
        _ = Real.exp (-γ₀) := one_mul _
    rw [h1m_S_eq]
    calc ∑ c ∈ Finset.univ \ S, p c
        ≤ ∑ _c ∈ Finset.univ \ S, Real.exp (-γ₀) := Finset.sum_le_sum hpc_le
      _ = (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀) := by
          rw [Finset.sum_const, nsmul_eq_mul]
  -- Part 2: Exponential Softmax Hessian attenuation along every coarse block-constant readout
  have hcoarse_hess :
      ∀ (v : Fin C → ℝ) (Δ_v : ℝ),
        0 ≤ Δ_v →
        (∀ s ∈ S, v s = v y) →
        (∀ c : Fin C, c ∉ S → |v c - v y| ≤ Δ_v) →
        ∑ c : Fin C, p c * (v c) ^ 2 - (∑ c : Fin C, p c * v c) ^ 2 ≤
            (1 - ∑ s ∈ S, p s) * Δ_v ^ 2 ∧
        ∑ c : Fin C, p c * (v c) ^ 2 - (∑ c : Fin C, p c * v c) ^ 2 ≤
            (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀) * Δ_v ^ 2 := by
    intro v Δ_v _hΔ_nn hv_const hv_diff
    let w : Fin C → ℝ := fun c => v c - v y
    have hmean_shift : ∑ c : Fin C, p c * v c = (∑ c : Fin C, p c * w c) + v y := by
      have hpt : ∀ c : Fin C, p c * v c = p c * w c + p c * v y := fun c => by dsimp [w]; ring
      simp_rw [hpt, Finset.sum_add_distrib, ← Finset.sum_mul, hp_sum, one_mul]
    have hsq_shift :
        ∑ c : Fin C, p c * (v c) ^ 2 =
          (∑ c : Fin C, p c * (w c) ^ 2) + 2 * v y * (∑ c : Fin C, p c * w c) + (v y) ^ 2 := by
      have hpt : ∀ c : Fin C,
          p c * (v c) ^ 2 =
            p c * (w c) ^ 2 + 2 * v y * (p c * w c) + (v y) ^ 2 * p c := fun c => by
        dsimp [w]; ring
      simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, hp_sum, mul_one]
    have hvar_shift :
        ∑ c : Fin C, p c * (v c) ^ 2 - (∑ c : Fin C, p c * v c) ^ 2 =
          ∑ c : Fin C, p c * (w c) ^ 2 - (∑ c : Fin C, p c * w c) ^ 2 := by
      rw [hsq_shift, hmean_shift]; ring
    have hS_zero : ∑ s ∈ S, p s * (w s) ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun s hs => ?_
      simp [w, hv_const s hs]
    have hw_split :
        ∑ c : Fin C, p c * (w c) ^ 2 = ∑ c ∈ Finset.univ \ S, p c * (w c) ^ 2 := by
      rw [← Finset.sum_sdiff (f := fun c => p c * (w c) ^ 2) (Finset.subset_univ S),
        hS_zero, add_zero]
    have hquad1 :
        ∑ c : Fin C, p c * (v c) ^ 2 - (∑ c : Fin C, p c * v c) ^ 2 ≤
          (1 - ∑ s ∈ S, p s) * Δ_v ^ 2 := by
      rw [hvar_shift]
      have hdrop_mean :
          ∑ c : Fin C, p c * (w c) ^ 2 - (∑ c : Fin C, p c * w c) ^ 2 ≤
            ∑ c ∈ Finset.univ \ S, p c * (w c) ^ 2 := by
        rw [← hw_split]
        linarith [sq_nonneg (∑ c : Fin C, p c * w c)]
      have hbound_sdiff :
          ∑ c ∈ Finset.univ \ S, p c * (w c) ^ 2 ≤ (1 - ∑ s ∈ S, p s) * Δ_v ^ 2 := by
        calc ∑ c ∈ Finset.univ \ S, p c * (w c) ^ 2
            ≤ ∑ c ∈ Finset.univ \ S, p c * Δ_v ^ 2 := by
              refine Finset.sum_le_sum fun c hc => ?_
              have hcS : c ∉ S := (Finset.mem_sdiff.mp hc).2
              have hsq_le : (w c) ^ 2 ≤ Δ_v ^ 2 := by
                have habs : |v c - v y| ^ 2 ≤ Δ_v ^ 2 :=
                  pow_le_pow_left₀ (abs_nonneg (v c - v y)) (hv_diff c hcS) 2
                simpa [w, sq_abs] using habs
              exact mul_le_mul_of_nonneg_left hsq_le (hp_nn c)
          _ = (∑ c ∈ Finset.univ \ S, p c) * Δ_v ^ 2 := by rw [← Finset.sum_mul]
          _ = (1 - ∑ s ∈ S, p s) * Δ_v ^ 2 := by rw [← h1m_S_eq]
      exact hdrop_mean.trans hbound_sdiff
    have hquad2 :
        ∑ c : Fin C, p c * (v c) ^ 2 - (∑ c : Fin C, p c * v c) ^ 2 ≤
          (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀) * Δ_v ^ 2 :=
      hquad1.trans (mul_le_mul_of_nonneg_right hcoarse_tail (sq_nonneg Δ_v))
    exact ⟨hquad1, hquad2⟩
  -- Part 3: Simultaneous unattenuated fine-sibling splitting drive
  have hfine_drive :
      ∀ (y' : Fin C), y' ∈ S → y' ≠ y → z y' = z y →
        let u_fine : Fin C → ℝ := fun c => if c = y then 1 else if c = y' then -1 else 0
        ((1 - p y) - (0 - p y') = 1) ∧
        (∑ c : Fin C, p c * (u_fine c) ^ 2 - (∑ c : Fin C, p c * u_fine c) ^ 2 = 2 * p y) ∧
        ((∀ s ∈ S, z s = z y) →
          2 * (1 - (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀)) / (S.card : ℝ) ≤
            ∑ c : Fin C, p c * (u_fine c) ^ 2 - (∑ c : Fin C, p c * u_fine c) ^ 2) := by
    intro y' _hy'S hy'_ne hzy'_eq u_fine
    have hpy'_eq : p y' = p y := by
      dsimp [p]
      rw [hzy'_eq]
    have hdiff_eq : (1 - p y) - (0 - p y') = 1 := by linarith [hpy'_eq]
    have hy'_mem : y' ∈ Finset.univ.erase y :=
      Finset.mem_erase.mpr ⟨hy'_ne, Finset.mem_univ y'⟩
    have huy : u_fine y = 1 := by simp [u_fine]
    have huy' : u_fine y' = -1 := by simp [u_fine, hy'_ne]
    have hmean_u : ∑ c : Fin C, p c * u_fine c = 0 := by
      have hsplit1 :
          p y * u_fine y + ∑ c ∈ Finset.univ.erase y, p c * u_fine c =
            ∑ c : Fin C, p c * u_fine c :=
        Finset.add_sum_erase Finset.univ (fun c => p c * u_fine c) (Finset.mem_univ y)
      have hsplit2 :
          p y' * u_fine y' + ∑ c ∈ (Finset.univ.erase y).erase y', p c * u_fine c =
            ∑ c ∈ Finset.univ.erase y, p c * u_fine c :=
        Finset.add_sum_erase (Finset.univ.erase y) (fun c => p c * u_fine c) hy'_mem
      have hrest_zero : ∑ c ∈ (Finset.univ.erase y).erase y', p c * u_fine c = 0 := by
        refine Finset.sum_eq_zero fun c hc => ?_
        have hcy' : c ≠ y' := (Finset.mem_erase.mp hc).1
        have hcy : c ≠ y := (Finset.mem_erase.mp (Finset.mem_erase.mp hc).2).1
        simp [u_fine, hcy, hcy']
      rw [← hsplit1, ← hsplit2, hrest_zero, huy, huy', hpy'_eq]
      ring
    have hsq_u : ∑ c : Fin C, p c * (u_fine c) ^ 2 = 2 * p y := by
      have hsplit1 :
          p y * (u_fine y) ^ 2 + ∑ c ∈ Finset.univ.erase y, p c * (u_fine c) ^ 2 =
            ∑ c : Fin C, p c * (u_fine c) ^ 2 :=
        Finset.add_sum_erase Finset.univ (fun c => p c * (u_fine c) ^ 2) (Finset.mem_univ y)
      have hsplit2 :
          p y' * (u_fine y') ^ 2 +
              ∑ c ∈ (Finset.univ.erase y).erase y', p c * (u_fine c) ^ 2 =
            ∑ c ∈ Finset.univ.erase y, p c * (u_fine c) ^ 2 :=
        Finset.add_sum_erase (Finset.univ.erase y) (fun c => p c * (u_fine c) ^ 2) hy'_mem
      have hrest_zero : ∑ c ∈ (Finset.univ.erase y).erase y', p c * (u_fine c) ^ 2 = 0 := by
        refine Finset.sum_eq_zero fun c hc => ?_
        have hcy' : c ≠ y' := (Finset.mem_erase.mp hc).1
        have hcy : c ≠ y := (Finset.mem_erase.mp (Finset.mem_erase.mp hc).2).1
        simp [u_fine, hcy, hcy']
      rw [← hsplit1, ← hsplit2, hrest_zero, huy, huy', hpy'_eq]
      ring
    have hhess_u :
        ∑ c : Fin C, p c * (u_fine c) ^ 2 - (∑ c : Fin C, p c * u_fine c) ^ 2 = 2 * p y := by
      rw [hsq_u, hmean_u]
      ring
    have hfine_lb :
        (∀ s ∈ S, z s = z y) →
        2 * (1 - (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀)) / (S.card : ℝ) ≤
          ∑ c : Fin C, p c * (u_fine c) ^ 2 - (∑ c : Fin C, p c * u_fine c) ^ 2 := by
      intro hS_eq
      rw [hhess_u]
      have hps_eq : ∀ s ∈ S, p s = p y := fun s hs => by
        dsimp [p]
        rw [hS_eq s hs]
      have hsum_S : ∑ s ∈ S, p s = p y * (S.card : ℝ) := by
        calc ∑ s ∈ S, p s
            = ∑ _s ∈ S, p y := Finset.sum_congr rfl hps_eq
          _ = (S.card : ℝ) * p y := by rw [Finset.sum_const, nsmul_eq_mul]
          _ = p y * (S.card : ℝ) := mul_comm _ _
      have hcard_pos : (0 : ℝ) < (S.card : ℝ) :=
        Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨y, hy⟩)
      have hlb_prod :
          1 - (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀) ≤ p y * (S.card : ℝ) := by
        rw [← hsum_S]
        linarith [hcoarse_tail]
      have hlb_py :
          (1 - (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀)) / (S.card : ℝ) ≤ p y :=
        (div_le_iff₀ hcard_pos).mpr hlb_prod
      calc 2 * (1 - (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀)) / (S.card : ℝ)
          = 2 * ((1 - (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-γ₀)) / (S.card : ℝ)) := by
              ring
        _ ≤ 2 * p y := mul_le_mul_of_nonneg_left hlb_py (by norm_num)
    exact ⟨hdiff_eq, hhess_u, hfine_lb⟩
  exact ⟨hcoarse_tail, hcoarse_hess, hfine_drive⟩

end
end
end Paper.Math.Splitting.Multistage
