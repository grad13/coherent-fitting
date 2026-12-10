module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.MarginAndGrad
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.CommutatorSetup — `.tanh` Taylor, Logistic & CC-Allocation Helpers

Defines `tanhLayout` and proves the 2nd-order `Real.tanh` / `1 - Real.tanh^2` Taylor estimates,
`tanh_q_diff_approx`, `tanh_ccAlloc_bounds`, and `tanh_comm_perp_q_th`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma tanh_q_diff_approx {m m' : ℝ}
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
    all_goals ring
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

lemma tanh_deriv_lipschitz (z₁ z₀ : ℝ) :
    |(1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)| ≤ 2 * |z₁ - z₀| := by
  have hs : |Real.tanh z₁ + Real.tanh z₀| ≤ 2 := by
    have h1 := abs_lt.mp (tanh_abs_lt_one z₁)
    have h0 := abs_lt.mp (tanh_abs_lt_one z₀)
    rw [abs_le]; constructor <;> linarith
  have hd : |Real.tanh z₁ - Real.tanh z₀| ≤ |z₁ - z₀| :=
    vanillaActivation_eval_one_lipschitz .tanh z₁ z₀
  calc |(1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)|
      = |-(Real.tanh z₁ + Real.tanh z₀) * (Real.tanh z₁ - Real.tanh z₀)| := by ring_nf
    _ = |Real.tanh z₁ + Real.tanh z₀| * |Real.tanh z₁ - Real.tanh z₀| := by
        rw [abs_mul, abs_neg]
    _ ≤ 2 * |z₁ - z₀| := mul_le_mul hs hd (abs_nonneg _) (by norm_num)

lemma tanh_second_deriv_lipschitz (z₁ z₀ : ℝ) :
    |2 * Real.tanh z₁ * (1 - Real.tanh z₁ ^ 2) -
      2 * Real.tanh z₀ * (1 - Real.tanh z₀ ^ 2)| ≤ 6 * |z₁ - z₀| := by
  have h1 := abs_lt.mp (tanh_abs_lt_one z₁)
  have h0 := abs_lt.mp (tanh_abs_lt_one z₀)
  have hs0 := tanh_deriv_range z₀
  have hdiff := tanh_deriv_lipschitz z₁ z₀
  have hd_h : |Real.tanh z₁ - Real.tanh z₀| ≤ |z₁ - z₀| :=
    vanillaActivation_eval_one_lipschitz .tanh z₁ z₀
  have ht1 : |Real.tanh z₁ * ((1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2))| ≤
      2 * |z₁ - z₀| := by
    rw [abs_mul]
    exact (mul_le_mul (abs_le.mpr ⟨h1.1.le, h1.2.le⟩) hdiff (abs_nonneg _) (by norm_num)).trans_eq
      (one_mul _)
  have ht2 : |(1 - Real.tanh z₀ ^ 2) * (Real.tanh z₁ - Real.tanh z₀)| ≤ |z₁ - z₀| := by
    rw [abs_mul, abs_of_pos hs0.1]
    exact (mul_le_mul hs0.2 hd_h (abs_nonneg _) (by norm_num)).trans_eq (one_mul _)
  calc |2 * Real.tanh z₁ * (1 - Real.tanh z₁ ^ 2) -
        2 * Real.tanh z₀ * (1 - Real.tanh z₀ ^ 2)|
      = |2 * (Real.tanh z₁ * ((1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)) +
          (1 - Real.tanh z₀ ^ 2) * (Real.tanh z₁ - Real.tanh z₀))| := by ring_nf
    _ = 2 * |Real.tanh z₁ * ((1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)) +
          (1 - Real.tanh z₀ ^ 2) * (Real.tanh z₁ - Real.tanh z₀)| := by
        rw [abs_mul, abs_of_pos (by norm_num)]
    _ ≤ 2 * (2 * |z₁ - z₀| + |z₁ - z₀|) :=
        mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add ht1 ht2)) (by norm_num)
    _ = 6 * |z₁ - z₀| := by ring

lemma tanh_second_order (z z' : ℝ) :
    |(Real.tanh z' - Real.tanh z) - (1 - Real.tanh z ^ 2) * (z' - z)| ≤ 2 * (z' - z) ^ 2 := by
  let s : ℝ := 1 - Real.tanh z ^ 2
  let f : ℝ → ℝ := fun t => Real.tanh t - s * t
  let f' : ℝ → ℝ := fun t => (1 - Real.tanh t ^ 2) - s
  have hf_deriv : ∀ t ∈ Set.uIcc z z', HasDerivWithinAt f (f' t) (Set.uIcc z z') t := by
    intro t _
    have ht : HasDerivAt Real.tanh (1 - Real.tanh t ^ 2) t := vanillaActivation_deriv_spec.1 t
    have hl : HasDerivAt (fun x : ℝ => s * x) s t := by
      simpa using (hasDerivAt_id t).const_mul s
    exact (ht.sub hl).hasDerivWithinAt
  have hf_bd : ∀ t ∈ Set.uIcc z z', ‖f' t‖ ≤ 2 * |z' - z| := by
    intro t ht
    rw [Real.norm_eq_abs]
    have htz : |t - z| ≤ |z' - z| := by
      rcases Set.mem_uIcc.mp ht with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
        rw [abs_le] <;> constructor <;> linarith [neg_abs_le (z' - z), le_abs_self (z' - z)]
    exact (tanh_deriv_lipschitz t z).trans (mul_le_mul_of_nonneg_left htz (by norm_num))
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hf_deriv hf_bd (convex_uIcc z z') Set.left_mem_uIcc Set.right_mem_uIcc
  have heq : f z' - f z = (Real.tanh z' - Real.tanh z) - s * (z' - z) := by
    dsimp [f]; ring
  rw [Real.norm_eq_abs, heq] at hmv
  calc |(Real.tanh z' - Real.tanh z) - s * (z' - z)|
      ≤ (2 * |z' - z|) * ‖z' - z‖ := hmv
    _ = 2 * (z' - z) ^ 2 := by rw [Real.norm_eq_abs, mul_assoc, ← sq, sq_abs]

lemma tanh_deriv_second_order (z z' : ℝ) :
    |((1 - Real.tanh z' ^ 2) - (1 - Real.tanh z ^ 2)) +
      2 * Real.tanh z * (1 - Real.tanh z ^ 2) * (z' - z)| ≤ 6 * (z' - z) ^ 2 := by
  let c : ℝ := -2 * Real.tanh z * (1 - Real.tanh z ^ 2)
  let g : ℝ → ℝ := fun t => (1 - Real.tanh t ^ 2) - c * t
  let g' : ℝ → ℝ := fun t => (-2 * Real.tanh t * (1 - Real.tanh t ^ 2)) - c
  have hg_deriv : ∀ t ∈ Set.uIcc z z', HasDerivWithinAt g (g' t) (Set.uIcc z z') t := by
    intro t _
    have ht : HasDerivAt Real.tanh (1 - Real.tanh t ^ 2) t := vanillaActivation_deriv_spec.1 t
    have hsq : HasDerivAt (fun x : ℝ => Real.tanh x ^ 2)
        (2 * Real.tanh t * (1 - Real.tanh t ^ 2)) t := by
      have hm := ht.mul ht
      have hfn : Real.tanh * Real.tanh = (fun x : ℝ => Real.tanh x ^ 2) := by
        ext x; simp [Pi.mul_apply, sq]
      have hd : (1 - Real.tanh t ^ 2) * Real.tanh t + Real.tanh t * (1 - Real.tanh t ^ 2) =
          2 * Real.tanh t * (1 - Real.tanh t ^ 2) := by ring
      rw [hfn, hd] at hm
      exact hm
    have h1m : HasDerivAt (fun x : ℝ => 1 - Real.tanh x ^ 2)
        (-(2 * Real.tanh t * (1 - Real.tanh t ^ 2))) t := hsq.const_sub 1
    have hl : HasDerivAt (fun x : ℝ => c * x) c t := by
      simpa using (hasDerivAt_id t).const_mul c
    have hfull := h1m.sub hl
    have hfull' : HasDerivAt g (g' t) t := by
      have hfn_g : (fun x : ℝ => 1 - Real.tanh x ^ 2) - (fun x : ℝ => c * x) = g := by
        ext x; simp [Pi.sub_apply, g]
      have hd_g : -(2 * Real.tanh t * (1 - Real.tanh t ^ 2)) - c = g' t := by
        dsimp [g']; ring
      rw [hfn_g, hd_g] at hfull
      exact hfull
    exact hfull'.hasDerivWithinAt
  have hg_bd : ∀ t ∈ Set.uIcc z z', ‖g' t‖ ≤ 6 * |z' - z| := by
    intro t ht
    rw [Real.norm_eq_abs]
    have htz : |t - z| ≤ |z' - z| := by
      rcases Set.mem_uIcc.mp ht with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
        rw [abs_le] <;> constructor <;> linarith [neg_abs_le (z' - z), le_abs_self (z' - z)]
    have hrew : g' t = -(2 * Real.tanh t * (1 - Real.tanh t ^ 2) -
        2 * Real.tanh z * (1 - Real.tanh z ^ 2)) := by
      dsimp [g', c]; ring
    rw [hrew, abs_neg]
    exact (tanh_second_deriv_lipschitz t z).trans (mul_le_mul_of_nonneg_left htz (by norm_num))
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hg_deriv hg_bd (convex_uIcc z z') Set.left_mem_uIcc Set.right_mem_uIcc
  have heq : g z' - g z =
      ((1 - Real.tanh z' ^ 2) - (1 - Real.tanh z ^ 2)) +
        2 * Real.tanh z * (1 - Real.tanh z ^ 2) * (z' - z) := by
    dsimp [g, c]; ring
  rw [Real.norm_eq_abs, heq] at hmv
  calc |((1 - Real.tanh z' ^ 2) - (1 - Real.tanh z ^ 2)) +
        2 * Real.tanh z * (1 - Real.tanh z ^ 2) * (z' - z)|
      ≤ (6 * |z' - z|) * ‖z' - z‖ := hmv
    _ = 6 * (z' - z) ^ 2 := by rw [Real.norm_eq_abs, mul_assoc, ← sq, sq_abs]

abbrev tanhLayout : StageCopyLayout tanhSetting.model 1 1 2 :=
  twoLayer_k2_layout tanhSetting.model rfl

lemma tanhLayout_ℓ0 : ∀ s : Fin 1, (tanhLayout.ℓ s : ℕ) = 0 :=
  twoLayer_k2_layout_ℓ0 tanhSetting.model rfl

lemma tanh_ccAlloc_bounds
    (θ : VanillaParams tanhSetting.model)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22) :
    let a := vanillaCCAlloc tanhSetting tanhLayout 0 θ 0
    (206 / 10 ^ 21 : ℝ) ≤ a 0 - 1 / 2 ∧ a 0 - 1 / 2 ≤ (210 / 10 ^ 21 : ℝ) := by
  intro a
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) idx| ≤
      1 / 10 ^ 22 := tanhParam_coord_abs_le hsub
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hw1_00
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
    (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hw1_01
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧
    (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at hw1_10
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧
    (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at hw1_11
  set vsum := vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0
  have hvsum_sq :
      ‖vsum‖ ^ 2 = ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 + ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2 := by
    rw [witnessEuclid_norm_sq]
    change ∑ i : Fin 2, vsum.ofLp i ^ 2 = _
    rw [Fin.sum_univ_two]
    dsimp [vsum, vanillaStageBlockOutSum, vanillaLayerOutCol, tanhLayout, twoLayer_k2_layout]
    rw [Fin.sum_univ_two]
    simp only [PiLp.add_apply]
  have hvsum_sq_bd : (399 / 100 : ℝ) ≤ ‖vsum‖ ^ 2 ∧ ‖vsum‖ ^ 2 ≤ (401 / 100 : ℝ) := by
    have hs0 : ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 ∈
        Set.Icc ((2 - 1 / 10 ^ 16 : ℝ) ^ 2) ((2 + 1 / 10 ^ 16 : ℝ) ^ 2) := by
      have ha : (θ 1).W 0 0 + (θ 1).W 0 1 ∈
          Set.Icc (2 - 1 / 10 ^ 16 : ℝ) (2 + 1 / 10 ^ 16) := ⟨by linarith, by linarith⟩
      constructor <;> nlinarith [ha.1, ha.2]
    have hs1 : ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2 ∈ Set.Icc (0 : ℝ) ((2 / 10 ^ 22 : ℝ) ^ 2) := by
      have ha : (θ 1).W 1 0 + (θ 1).W 1 1 ∈
          Set.Icc (-(2 / 10 ^ 22) : ℝ) (2 / 10 ^ 22) := ⟨by linarith, by linarith⟩
      constructor <;> nlinarith [ha.1, ha.2]
    norm_num at hs0 hs1
    rw [hvsum_sq]; constructor <;> linarith [hs0.1, hs0.2, hs1.1, hs1.2]
  have hvsum_ne : ‖vsum‖ ≠ 0 := by
    intro h0; rw [h0, zero_pow (by norm_num)] at hvsum_sq_bd; linarith
  have ha0_eq :
      a 0 - 1 / 2 =
        (((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2)) /
          (2 * ‖vsum‖ ^ 2) := by
    have hgen := witness_k2_ccAlloc_diff_half tanhSetting tanhLayout θ hvsum_ne
    change a 0 - 1 / 2 =
        (∑ r : Fin 2, ((θ 1).W r 0 ^ 2 - (θ 1).W r 1 ^ 2)) / (2 * ‖vsum‖ ^ 2) at hgen
    rw [Fin.sum_univ_two] at hgen
    exact hgen
  have hdiff_sq_bd :
      (166 / 10 ^ 20 : ℝ) ≤
        ((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) ∧
      ((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) ≤
        (167 / 10 ^ 20 : ℝ) := by
    have h0 : (1665 / 10 ^ 21 : ℝ) ≤ (θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2 ∧
        (θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2 ≤ (1668 / 10 ^ 21 : ℝ) := by
      have ha : (θ 1).W 0 0 - (θ 1).W 0 1 ∈
          Set.Icc (1 / (12 * 10 ^ 17) - 2 / 10 ^ 22 : ℝ) (1 / (12 * 10 ^ 17) + 2 / 10 ^ 22) :=
        ⟨by linarith, by linarith⟩
      have hb : (θ 1).W 0 0 + (θ 1).W 0 1 ∈
          Set.Icc (2 - 1 / 10 ^ 16 : ℝ) (2 + 1 / 10 ^ 16) :=
        ⟨by linarith, by linarith⟩
      rw [show (θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2 =
        ((θ 1).W 0 0 - (θ 1).W 0 1) * ((θ 1).W 0 0 + (θ 1).W 0 1) by ring]
      constructor
      · have hlo := mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1])
        exact (by norm_num : (1665 / 10 ^ 21 : ℝ) ≤
          (1 / (12 * 10 ^ 17) - 2 / 10 ^ 22) * (2 - 1 / 10 ^ 16)).trans hlo
      · have hhi := mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by norm_num)
        exact hhi.trans (by norm_num)
    have h1 : |((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2)| ≤ 1 / 10 ^ 23 := by
      rw [show (θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2 =
        ((θ 1).W 1 0 + (θ 1).W 1 1) * ((θ 1).W 1 0 - (θ 1).W 1 1) by ring, abs_mul]
      have ha : |(θ 1).W 1 0 + (θ 1).W 1 1| ≤ 2 / 10 ^ 22 := by
        rw [abs_le]; constructor <;> linarith
      have hb : |(θ 1).W 1 0 - (θ 1).W 1 1| ≤ 3 / 100 := by
        rw [abs_le]; constructor <;> linarith
      exact (mul_le_mul ha hb (abs_nonneg _) (by positivity)).trans (by norm_num)
    have h1' := abs_le.mp h1
    constructor <;> linarith [h0.1, h0.2, h1'.1, h1'.2]
  constructor
  · rw [ha0_eq, le_div_iff₀ (by linarith [hvsum_sq_bd.1])]
    have hnum : (206 / 10 ^ 21 : ℝ) * (2 * (401 / 100)) ≤ (166 / 10 ^ 20 : ℝ) := by norm_num
    have hv : (206 / 10 ^ 21 : ℝ) * (2 * ‖vsum‖ ^ 2) ≤ (206 / 10 ^ 21 : ℝ) * (2 * (401 / 100)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hvsum_sq_bd.2 (by norm_num)) (by norm_num)
    exact (hv.trans hnum).trans hdiff_sq_bd.1
  · rw [ha0_eq, div_le_iff₀ (by linarith [hvsum_sq_bd.1])]
    have hnum : (167 / 10 ^ 20 : ℝ) ≤ (210 / 10 ^ 21 : ℝ) * (2 * (399 / 100)) := by norm_num
    have hv : (210 / 10 ^ 21 : ℝ) * (2 * (399 / 100)) ≤ (210 / 10 ^ 21 : ℝ) * (2 * ‖vsum‖ ^ 2) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hvsum_sq_bd.1 (by norm_num)) (by norm_num)
    exact hdiff_sq_bd.2.trans (hnum.trans hv)

lemma tanh_comm_perp_q_th
    (θ : VanillaParams tanhSetting.model)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22) :
    (∀ u : Fin 2, (247 / 100 : ℝ) ≤ Real.exp (tanhMargin θ u) ∧
      Real.exp (tanhMargin θ u) ≤ (256 / 100 : ℝ)) ∧
    (∀ u : Fin 2, (280 / 1000 : ℝ) ≤ tanhQ θ u ∧ tanhQ θ u ≤ (289 / 1000 : ℝ)) ∧
    |tanhQ θ 0 - tanhQ θ 1| ≤ 2 / 10 ^ 8 := by
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) idx| ≤
      1 / 10 ^ 22 := tanhParam_coord_abs_le hsub
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  have hw0_0 := abs_le.mp (hcoord ⟨0, Sum.inl (0, 0)⟩)
  have hw0_1 := abs_le.mp (hcoord ⟨0, Sum.inl (1, 0)⟩)
  have hb0_0 := abs_le.mp (hcoord ⟨0, Sum.inr 0⟩)
  have hb0_1 := abs_le.mp (hcoord ⟨0, Sum.inr 1⟩)
  have hb1_0 := abs_le.mp (hcoord ⟨1, Sum.inr 0⟩)
  have hb1_1 := abs_le.mp (hcoord ⟨1, Sum.inr 1⟩)
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hw1_00
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
    (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hw1_01
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧ (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at hw1_10
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧ (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at hw1_11
  change -(1 / 10 ^ 22) ≤ (θ 0).W 0 0 - 3 / 1000000 ∧ (θ 0).W 0 0 - 3 / 1000000 ≤ 1 / 10 ^ 22 at hw0_0
  change -(1 / 10 ^ 22) ≤ (θ 0).W 1 0 - 1 / 1000000 ∧ (θ 0).W 1 0 - 1 / 1000000 ≤ 1 / 10 ^ 22 at hw0_1
  change -(1 / 10 ^ 22) ≤ (θ 0).b 0 - 1 / 2 ∧ (θ 0).b 0 - 1 / 2 ≤ 1 / 10 ^ 22 at hb0_0
  change -(1 / 10 ^ 22) ≤ (θ 0).b 1 - 1 / 2 ∧ (θ 0).b 1 - 1 / 2 ≤ 1 / 10 ^ 22 at hb0_1
  change -(1 / 10 ^ 22) ≤ (θ 1).b 0 - 0 ∧ (θ 1).b 0 - 0 ≤ 1 / 10 ^ 22 at hb1_0
  change -(1 / 10 ^ 22) ≤ (θ 1).b 1 - 0 ∧ (θ 1).b 1 - 0 ≤ 1 / 10 ^ 22 at hb1_1
  have hp0 := tanh_ball_bounds θ (hsub.trans (by norm_num))
  have hz_th : ∀ j u : Fin 2, |tanhZ0 θ j u - 1 / 2| ≤ 4 / 10 ^ 6 := fun j u => by
    have hx : tanhX u 0 = 1 ∨ tanhX u 0 = 10001 / 10000 := by fin_cases u <;> simp [tanhX]
    dsimp [tanhZ0]
    rcases witness_fin2_cases j with rfl | rfl <;> rcases hx with hx | hx <;>
      (rw [hx]; rw [abs_le]; constructor <;> linarith)
  have hh_th : ∀ j u : Fin 2, |tanhH0 θ j u - tanhHref| ≤ 4 / 10 ^ 6 := fun j u =>
    (vanillaActivation_eval_one_lipschitz .tanh (tanhZ0 θ j u) (1 / 2)).trans (hz_th j u)
  have hm_bd : ∀ u : Fin 2, (924 / 1000 : ℝ) ≤ tanhMargin θ u ∧ tanhMargin θ u ≤ (925 / 1000 : ℝ) := by
    intro u
    have hh0 := abs_le.mp (hh_th 0 u)
    have hh1 := abs_le.mp (hh_th 1 u)
    have hhref := tanh_href_bounds
    have hzd0 : |tanhReadoutDiff θ 0 - 99 / 100| ≤ 2 / 10 ^ 22 := by
      dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith
    have hzd1 : |tanhReadoutDiff θ 1 - 101 / 100| ≤ 1 / 10 ^ 16 := by
      dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith
    have hh0_abs : |tanhH0 θ 0 u| ≤ 1 := abs_le.mpr ⟨by linarith [(hp0.hh0_bd 0 u).1], (hp0.hh0_bd 0 u).2⟩
    have hh1_abs : |tanhH0 θ 1 u| ≤ 1 := abs_le.mpr ⟨by linarith [(hp0.hh0_bd 1 u).1], (hp0.hh0_bd 1 u).2⟩
    have ht0 := abs_le.mp (witness_abs_mul_le hzd0 hh0_abs (by norm_num))
    have ht1 := abs_le.mp (witness_abs_mul_le hzd1 hh1_abs (by norm_num))
    have heq : tanhMargin θ u = 2 * tanhHref +
        ((tanhReadoutDiff θ 0 - 99 / 100) * tanhH0 θ 0 u +
        (99 / 100 : ℝ) * (tanhH0 θ 0 u - tanhHref) +
        (tanhReadoutDiff θ 1 - 101 / 100) * tanhH0 θ 1 u +
        (101 / 100 : ℝ) * (tanhH0 θ 1 u - tanhHref) +
        ((θ 1).b 0 - (θ 1).b 1)) := by
      dsimp [tanhMargin]; ring
    rw [heq]
    constructor <;> linarith [ht0.1, ht0.2, ht1.1, ht1.2, hh0.1, hh0.2, hh1.1, hh1.2,
      hhref.1, hhref.2.1, hb1_0.1, hb1_0.2, hb1_1.1, hb1_1.2]
  have hexp_m_bd : ∀ u : Fin 2,
      (247 / 100 : ℝ) ≤ Real.exp (tanhMargin θ u) ∧ Real.exp (tanhMargin θ u) ≤ (256 / 100 : ℝ) := by
    intro u
    have he := tanh_exp1_tight_10
    have hm := hm_bd u
    have hδ_le : |tanhMargin θ u - 1| ≤ 76 / 1000 := by
      rw [abs_le]; constructor <;> linarith [hm.1, hm.2]
    have herr := abs_le.mp (witness_exp_linear_error (hδ_le.trans (by norm_num)))
    have hsq : (tanhMargin θ u - 1) ^ 2 ≤ (76 / 1000 : ℝ) ^ 2 := by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hδ_le 2
    have hm_eq : Real.exp (tanhMargin θ u) = Real.exp 1 * Real.exp (tanhMargin θ u - 1) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [hm_eq]
    constructor
    · have hlo : 1 + (-(76 / 1000) : ℝ) - 2 * (76 / 1000) ^ 2 ≤ Real.exp (tanhMargin θ u - 1) := by
        linarith [herr.1, hm.1, hsq]
      have hmul := mul_le_mul he.1 hlo (by norm_num) (Real.exp_pos 1).le
      exact (by norm_num : (247 / 100 : ℝ) ≤ (2718281 / 1000000) * (1 - 76 / 1000 - 2 * (76 / 1000) ^ 2)).trans hmul
    · have hhi : Real.exp (tanhMargin θ u - 1) ≤ 1 + (-(75 / 1000) : ℝ) + 2 * (76 / 1000) ^ 2 := by
        linarith [herr.2, hm.2, hsq]
      have hmul := mul_le_mul he.2 hhi (Real.exp_pos _).le (by norm_num)
      exact hmul.trans (by norm_num)
  have hq_th_bd : ∀ u : Fin 2,
      (280 / 1000 : ℝ) ≤ tanhQ θ u ∧ tanhQ θ u ≤ (289 / 1000 : ℝ) := fun u => by
    dsimp [tanhQ]
    have he := hexp_m_bd u
    have hpos : 0 < 1 + Real.exp (tanhMargin θ u) := by linarith [he.1]
    constructor
    · exact (by norm_num : (280 / 1000 : ℝ) ≤ (1 + 256 / 100 : ℝ)⁻¹).trans
        (inv_anti₀ hpos (by linarith [he.2]))
    · exact (inv_anti₀ (by norm_num : (0 : ℝ) < 1 + 247 / 100) (by linarith [he.1])).trans (by norm_num)
  have hq0_q1_diff : |tanhQ θ 0 - tanhQ θ 1| ≤ 2 / 10 ^ 8 := by
    have hm01 : |tanhMargin θ 1 - tanhMargin θ 0| ≤ 1 / 10 ^ 8 := by
      have hd0 := hp0.hd_bd 0; have hd1 := hp0.hd_bd 1
      have hh0_diff : |tanhH0 θ 0 1 - tanhH0 θ 0 0| ≤ 4 / 10 ^ 10 := by
        refine (vanillaActivation_eval_one_lipschitz .tanh _ _).trans ?_
        have hdiff : tanhZ0 θ 0 1 - tanhZ0 θ 0 0 = (θ 0).W 0 0 * (1 / 10000) := by
          dsimp [tanhZ0, tanhX]; ring
        rw [hdiff, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 10000)]
        have hw : |(θ 0).W 0 0| ≤ 4 / 10 ^ 6 := by rw [abs_le]; constructor <;> linarith
        exact (mul_le_mul_of_nonneg_right hw (by norm_num : (0 : ℝ) ≤ 1 / 10000)).trans (by norm_num)
      have hh1_diff : |tanhH0 θ 1 1 - tanhH0 θ 1 0| ≤ 2 / 10 ^ 10 := by
        refine (vanillaActivation_eval_one_lipschitz .tanh _ _).trans ?_
        have hdiff : tanhZ0 θ 1 1 - tanhZ0 θ 1 0 = (θ 0).W 1 0 * (1 / 10000) := by
          dsimp [tanhZ0, tanhX]; ring
        rw [hdiff, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 10000)]
        have hw : |(θ 0).W 1 0| ≤ 2 / 10 ^ 6 := by rw [abs_le]; constructor <;> linarith
        exact (mul_le_mul_of_nonneg_right hw (by norm_num : (0 : ℝ) ≤ 1 / 10000)).trans (by norm_num)
      have hdiff : tanhMargin θ 1 - tanhMargin θ 0 =
          tanhReadoutDiff θ 0 * (tanhH0 θ 0 1 - tanhH0 θ 0 0) +
          tanhReadoutDiff θ 1 * (tanhH0 θ 1 1 - tanhH0 θ 1 0) := by
        dsimp [tanhMargin]; ring
      rw [hdiff]
      have hd0_abs : |tanhReadoutDiff θ 0| ≤ 2 := by rw [abs_le]; constructor <;> linarith [hd0.1, hd0.2]
      have hd1_abs : |tanhReadoutDiff θ 1| ≤ 2 := by rw [abs_le]; constructor <;> linarith [hd1.1, hd1.2]
      have hp0' := witness_abs_mul_le hd0_abs hh0_diff (by norm_num)
      have hp1' := witness_abs_mul_le hd1_abs hh1_diff (by norm_num)
      exact (abs_add_le _ _).trans ((add_le_add hp0' hp1').trans (by norm_num))
    exact (tanh_logistic_lipschitz (tanhMargin θ 0) (tanhMargin θ 1)).trans
      (by rw [abs_sub_comm]; exact hm01.trans (by norm_num))
  exact ⟨hexp_m_bd, hq_th_bd, hq0_q1_diff⟩

end
end
end Paper.CoherentFitting
