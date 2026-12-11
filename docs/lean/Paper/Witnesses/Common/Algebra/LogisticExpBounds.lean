module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Algebra.LogisticExpBounds — Shared Logistic & `Real.exp` Bounds

Shared elementary bounds on `(1 + Real.exp ·)⁻¹` and `Real.exp` used across constructive witnesses.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness_logistic_quarter_lip (a b : ℝ) :
    |(1 + Real.exp a)⁻¹ - (1 + Real.exp b)⁻¹| ≤ (1 / 4 : ℝ) * |a - b| := by
  let f : ℝ → ℝ := fun t => (1 + Real.exp t)⁻¹
  let f' : ℝ → ℝ := fun t => -(Real.exp t) / (1 + Real.exp t) ^ 2
  have hf_deriv : ∀ t ∈ Set.univ, HasDerivWithinAt f (f' t) Set.univ t := fun t _ => by
    have h1 : HasDerivAt (fun x => 1 + Real.exp x) (Real.exp t) t :=
      (Real.hasDerivAt_exp t).const_add 1
    have hpos : 1 + Real.exp t ≠ 0 := (by positivity : (0 : ℝ) < 1 + Real.exp t).ne'
    exact (h1.inv hpos).hasDerivWithinAt
  have hf_bd : ∀ t ∈ Set.univ, ‖f' t‖ ≤ (1 / 4 : ℝ) := fun t _ => by
    dsimp [f']
    have hden : 0 < (1 + Real.exp t) ^ 2 := by positivity
    change |-(Real.exp t) / (1 + Real.exp t) ^ 2| ≤ 1 / 4
    rw [abs_div, abs_neg, abs_of_pos (Real.exp_pos t), abs_of_pos hden, div_le_iff₀ hden]
    nlinarith [sq_nonneg (Real.exp t - 1)]
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hf_deriv hf_bd convex_univ (Set.mem_univ b) (Set.mem_univ a)
  simpa only [Real.norm_eq_abs] using hmv

lemma witness_exp_one_lt_three : Real.exp 1 < 3 := by
  have hexp_sixth : Real.exp (1 / 6 : ℝ) ≤ 6 / 5 := by
    have hneg : (5 / 6 : ℝ) ≤ (Real.exp (1 / 6 : ℝ))⁻¹ := by
      have h1 := Real.add_one_le_exp (-1 / 6 : ℝ)
      rw [show (-1 / 6 : ℝ) = -(1 / 6 : ℝ) by ring, Real.exp_neg] at h1
      linarith
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 5 / 6) hneg
    rw [inv_inv] at hinv
    linarith
  have h6 : Real.exp 1 = (Real.exp (1 / 6 : ℝ)) ^ 6 := by
    conv_lhs => rw [show (1 : ℝ) = (6 : ℕ) * (1 / 6 : ℝ) by norm_num, Real.exp_nat_mul]
  rw [h6]
  calc (Real.exp (1 / 6 : ℝ)) ^ 6
      ≤ (6 / 5 : ℝ) ^ 6 := pow_le_pow_left₀ (Real.exp_pos _).le hexp_sixth 6
    _ < 3 := by norm_num

lemma witness_exp_three_lt : Real.exp 3 < 27 := by
  have h3 : Real.exp 3 = (Real.exp 1) ^ 3 := by
    rw [show (3 : ℝ) = (3 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
  rw [h3]
  calc (Real.exp 1) ^ 3 < 3 ^ 3 :=
      pow_lt_pow_left₀ witness_exp_one_lt_three (Real.exp_pos 1).le (by norm_num)
    _ = 27 := by norm_num

lemma witness_exp_four_lt : Real.exp 4 < 81 := by
  have h4 : Real.exp 4 = (Real.exp 1) ^ 4 := by
    rw [show (4 : ℝ) = (4 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
  rw [h4]
  calc (Real.exp 1) ^ 4 < 3 ^ 4 :=
      pow_lt_pow_left₀ witness_exp_one_lt_three (Real.exp_pos 1).le (by norm_num)
    _ = 81 := by norm_num


lemma witness_exp1_tight :
    (2718 / 1000 : ℝ) ≤ Real.exp 1 ∧ Real.exp 1 ≤ (2719 / 1000 : ℝ) := by
  have hexp1_le : Real.exp 1 ≤ 2719 / 1000 := by
    have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 7) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp1_ge : (2718 / 1000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 7
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  exact ⟨hexp1_ge, hexp1_le⟩

lemma witness_exp_neg_le_quarter {x : ℝ} (hx : 3 ≤ x) :
    Real.exp (-x) ≤ 1 / 4 := by
  rw [Real.exp_neg]
  have hx1 : (4 : ℝ) ≤ 1 + x := by linarith
  have hexp : 1 + x ≤ Real.exp x := by linarith [Real.add_one_le_exp x]
  have h4_le : (4 : ℝ) ≤ Real.exp x := hx1.trans hexp
  exact (inv_anti₀ (by norm_num) h4_le).trans_eq (by norm_num)


lemma witness_exp1_tight_10 :
    (2718281 / 1000000 : ℝ) ≤ Real.exp 1 ∧ Real.exp 1 ≤ (2718282 / 1000000 : ℝ) := by
  have hexp1_le : Real.exp 1 ≤ 2718282 / 1000000 := by
    have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 10) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp1_ge : (2718281 / 1000000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 10
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  exact ⟨hexp1_ge, hexp1_le⟩

lemma witness_exp_3_5_bounds :
    (1822 / 1000 : ℝ) ≤ Real.exp (3 / 5) ∧ Real.exp (3 / 5) ≤ (1823 / 1000 : ℝ) := by
  have hexp_le : Real.exp (3 / 5 : ℝ) ≤ 1823 / 1000 := by
    have hb := Real.exp_bound (x := (3 / 5 : ℝ)) (by norm_num) (n := 8) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp_ge : (1822 / 1000 : ℝ) ≤ Real.exp (3 / 5 : ℝ) := by
    have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 5) 8
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  exact ⟨hexp_ge, hexp_le⟩

lemma witness_logistic_second_order {m m' : ℝ}
    (hm_lo : (2 : ℝ) ≤ Real.exp m)
    (hδ : |m' - m| ≤ 1 / 10) :
    let q : ℝ → ℝ := fun x => (1 + Real.exp x)⁻¹
    |q m' - q m + q m * (1 - q m) * (m' - m)| ≤ 5 * (m' - m) ^ 2 := by
  intro q
  set E := Real.exp m
  set δ := m' - m
  have hE_pos : 0 < E := Real.exp_pos m
  have h1E_pos : 0 < 1 + E := by positivity
  have hδ_le : |δ| ≤ 1 / 2 := hδ.trans (by norm_num)
  have herr := abs_le.mp (witness_exp_linear_error hδ_le)
  have hed_lo : 1 / 2 ≤ Real.exp δ := by
    linarith [Real.add_one_le_exp δ, (abs_le.mp hδ).1]
  have hed_abs : |Real.exp δ - 1| ≤ 2 * |δ| := by
    have hsq : δ ^ 2 ≤ (1 / 10 : ℝ) * |δ| := by
      rw [← sq_abs, sq]
      exact mul_le_mul_of_nonneg_right hδ (abs_nonneg δ)
    rw [abs_le]
    constructor <;> linarith [herr.1, herr.2, neg_abs_le δ, le_abs_self δ, hsq]
  have hden_ge : (1 + E) ^ 2 * 2 ≤ (1 + E) ^ 2 * (1 + E * Real.exp δ) := by
    have h1 : 2 ≤ 1 + E * Real.exp δ := by nlinarith
    exact mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
  have hden_pos : 0 < (1 + E) ^ 2 * (1 + E * Real.exp δ) := by positivity
  have hm'_eq : Real.exp m' = E * Real.exp δ := by
    rw [show m' = m + δ by ring, Real.exp_add]
  have hid :
      q m' - q m + q m * (1 - q m) * δ =
        (-E * ((1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1))) /
          ((1 + E) ^ 2 * (1 + E * Real.exp δ)) := by
    dsimp [q]; rw [hm'_eq]
    have hden1 : 1 + E * Real.exp δ ≠ 0 := by positivity
    field_simp [h1E_pos.ne', hden1]
    ring
  rw [hid, abs_div, abs_of_pos hden_pos]
  have hnum_bd :
      |-E * ((1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1))| ≤
        E * ((1 + E) * (2 * δ ^ 2) + E * (2 * δ ^ 2)) := by
    rw [abs_mul, abs_neg, abs_of_pos hE_pos]
    refine mul_le_mul_of_nonneg_left ?_ hE_pos.le
    calc |(1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1)|
        ≤ |(1 + E) * (Real.exp δ - (1 + δ))| + |E * δ * (Real.exp δ - 1)| := abs_sub _ _
      _ = (1 + E) * |Real.exp δ - (1 + δ)| + E * (|δ| * |Real.exp δ - 1|) := by
          rw [abs_mul, abs_mul, abs_mul, abs_of_pos h1E_pos, abs_of_pos hE_pos, mul_assoc E]
      _ ≤ (1 + E) * (2 * δ ^ 2) + E * (|δ| * (2 * |δ|)) := by
          gcongr; exact witness_exp_linear_error hδ_le
      _ = (1 + E) * (2 * δ ^ 2) + E * (2 * δ ^ 2) := by rw [← sq_abs δ]; ring
  calc |-E * ((1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1))| /
        ((1 + E) ^ 2 * (1 + E * Real.exp δ))
      ≤ (E * ((1 + E) * (2 * δ ^ 2) + E * (2 * δ ^ 2))) / ((1 + E) ^ 2 * 2) :=
        div_le_div₀ (by positivity) hnum_bd (by positivity) hden_ge
    _ ≤ 5 * δ ^ 2 := by
        rw [div_le_iff₀ (by positivity)]
        nlinarith [sq_nonneg δ]


lemma witness_logistic_one_lip (a b : ℝ) :
    |(1 + Real.exp a)⁻¹ - (1 + Real.exp b)⁻¹| ≤ |a - b| :=
  (witness_logistic_quarter_lip a b).trans (by linarith [abs_nonneg (a - b)])

lemma witness_exp_five_lt : Real.exp 5 < 249 := by
  have h5 : Real.exp 5 = (Real.exp 1) ^ 5 := by
    rw [show (5 : ℝ) = (5 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
  rw [h5]
  calc (Real.exp 1) ^ 5 < 3 ^ 5 :=
      pow_lt_pow_left₀ witness_exp_one_lt_three (Real.exp_pos 1).le (by norm_num)
    _ < 249 := by norm_num

lemma witness_exp_lipschitz_le (U : ℝ) {M : ℝ} (_hM : 0 ≤ M) {a b : ℝ} (ha : a ≤ U) (hb : b ≤ U)
    (hexpM : ∀ t : ℝ, t ≤ U → Real.exp t ≤ M) :
    |Real.exp a - Real.exp b| ≤ M * |a - b| := by
  have hderiv : ∀ t ∈ Set.Iic U, HasDerivWithinAt Real.exp (Real.exp t) (Set.Iic U) t :=
    fun t _ => (Real.hasDerivAt_exp t).hasDerivWithinAt
  have hbd : ∀ t ∈ Set.Iic U, ‖Real.exp t‖ ≤ M := fun t ht => by
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos t)]
    exact hexpM t ht
  simpa only [Real.norm_eq_abs] using
    Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hderiv hbd (convex_Iic U) hb ha


end
end
end Paper.CoherentFitting
