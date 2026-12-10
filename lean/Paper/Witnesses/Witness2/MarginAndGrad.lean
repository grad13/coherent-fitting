module

public import Paper.Witnesses.Witness2.StepMarginCases
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.MarginAndGrad — Witness 2 Step Margin Bounds & Gradient Difference Lipschitz
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false
private lemma witness2_step_margin_case_clean
    (θ : VanillaParams witness2Setting.model)
    (B : Fin 1 → Fin 4)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000)
    (hu3 : B 0 ≠ 3) :
    let θ' := vanillaCESGDStep witness2Setting B θ
    let η := witness2Setting.opt.η
    η * (58 / 100 : ℝ) ≤ witness2CleanMargin θ' - witness2CleanMargin θ ∧
    witness2CleanMargin θ' - witness2CleanMargin θ ≤ η * (80 / 100) ∧
    -(η * 1) ≤ witness2NoisyMargin θ' - witness2NoisyMargin θ ∧
    witness2NoisyMargin θ' - witness2NoisyMargin θ ≤ 0 := by
  set θ' := vanillaCESGDStep witness2Setting B θ
  set η := witness2Setting.opt.η
  set uB := B 0
  have hη_pos : 0 < η := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
  have hs := witness2_step_diff_setup θ B hball
  have hxx_bd := hs.hxx_bd
  have hzz_bd := hs.hzz_bd
  have hdiff_pt := hs.hdiff_pt
  have hη2_bd := hs.hη2_bd
  have hw01_bd := hs.hw01_bd
  have hw20_0 := hs.hw20_0
  have hw20_1 := hs.hw20_1
  set δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X uB)) (witness2Y uB)
  set δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
  set p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X uB))
  have hp_sum : p 0 + p 1 + p 2 = 1 := by
    have h1 := (vanillaCELoss_properties (vanillaLogits witness2Setting.model θ (witness2X uB)) (witness2Y uB)).2.1.2
    change ∑ c : Fin 3, p c = 1 at h1
    rwa [Fin.sum_univ_three] at h1
  obtain ⟨hp1a, hp1b⟩ := hp.hp1_bd uB
  obtain ⟨hp2a, hp2b⟩ := hp.hp2_bd uB
  obtain ⟨hp0a, hp0b⟩ := hp.hp0_bd uB
  · have hy : witness2Y uB = 0 := by dsimp [witness2Y]; simp [hu3]
    have hd_0 : δ_out 0 = p 0 - 1 := by dsimp [δ_out]; rw [hy]; simp [vanillaCELogitGrad, p]
    have hd_1 : δ_out 1 = p 1 := by dsimp [δ_out]; rw [hy]; simp [vanillaCELogitGrad, p]
    have hd_2 : δ_out 2 = p 2 := by dsimp [δ_out]; rw [hy]; simp [vanillaCELogitGrad, p]
    have hd_neg0 := hp.hd0_neg_bd uB 0
    have hd_neg1 := hp.hd0_neg_bd uB 1
    simp only [hu3, ↓reduceIte] at hd_neg0 hd_neg1
    have hpt_self : ∀ u : Fin 4,
        η * (58 / 100 : ℝ) ≤
          (vanillaLogits witness2Setting.model θ' (witness2X u) 0 -
            vanillaLogits witness2Setting.model θ' (witness2X u) 1) -
          (vanillaLogits witness2Setting.model θ (witness2X u) 0 -
            vanillaLogits witness2Setting.model θ (witness2X u) 1) ∧
        (vanillaLogits witness2Setting.model θ' (witness2X u) 0 -
            vanillaLogits witness2Setting.model θ' (witness2X u) 1) -
          (vanillaLogits witness2Setting.model θ (witness2X u) 0 -
            vanillaLogits witness2Setting.model θ (witness2X u) 1) ≤ η * (80 / 100) := by
      intro u
      rw [hdiff_pt 0 1 u, hd_0, hd_1]
      have herr := abs_le.mp (hη2_bd u 0 1)
      have herr_eq :
          η ^ 2 * (((p 0 - 1) - p 1) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1))) =
          η * (η * ((δ_out 0 - δ_out 1) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1)))) := by
        rw [hd_0, hd_1]; ring
      rw [herr_eq]
      have hw01_0 := hw01_bd 0
      have hw01_1 := hw01_bd 1
      simp only [↓reduceIte, Fin.reduceEq] at hw01_0 hw01_1
      have h_a_lo : (1864 / 100 : ℝ) * (13 / 1000 * (948 / 1000)) ≤
          -(δ0 0) * ((θ 1).W 0 0 - (θ 1).W 1 0) * (witness2X uB 0 * witness2X u 0 + 1) := by
        have hm1 := mul_le_mul (hd_neg0.1) hw01_0.1 (by norm_num) (by linarith only [hd_neg0.1])
        have hm2 := mul_le_mul hm1 (hxx_bd u).1 (by norm_num) (by linarith only [hm1])
        exact hm2.trans_eq' (by ring)
      have h_b_lo : (1864 / 100 : ℝ) * (15 / 1000 * (1048 / 1000)) ≤
          -(δ0 1) * ((θ 1).W 0 1 - (θ 1).W 1 1) * (witness2X uB 0 * witness2X u 0 + 1) := by
        have hm1 := mul_le_mul (hd_neg1.1) hw01_1.1 (by norm_num) (by linarith only [hd_neg1.1])
        have hm2 := mul_le_mul hm1 (hxx_bd u).1 (by norm_num) (by linarith only [hm1])
        exact hm2.trans_eq' (by ring)
      have h_c_lo : (74 / 1000 : ℝ) * (116 / 100) ≤
          (p 1 - (p 0 - 1)) * (witness2Z0 θ 0 uB * witness2Z0 θ 0 u + witness2Z0 θ 1 uB * witness2Z0 θ 1 u + 1) := by
        have hpos : (74 / 1000 : ℝ) ≤ p 1 - (p 0 - 1) := by linarith only [hp1a, hp0b]
        exact mul_le_mul hpos (hzz_bd u).1 (by norm_num) (by linarith only [hpos])
      have h_a_hi :
          -(δ0 0) * ((θ 1).W 0 0 - (θ 1).W 1 0) * (witness2X uB 0 * witness2X u 0 + 1) ≤
            (1865 / 100 : ℝ) * (17 / 1000 * (952 / 1000)) := by
        have hm1 := mul_le_mul (hd_neg0.2) hw01_0.2 (by linarith only [hw01_0.1]) (by norm_num)
        have hm2 := mul_le_mul hm1 (hxx_bd u).2 (by linarith only [(hxx_bd u).1]) (by norm_num)
        exact hm2.trans_eq (by ring)
      have h_b_hi :
          -(δ0 1) * ((θ 1).W 0 1 - (θ 1).W 1 1) * (witness2X uB 0 * witness2X u 0 + 1) ≤
            (1865 / 100 : ℝ) * (19 / 1000 * (1052 / 1000)) := by
        have hm1 := mul_le_mul (hd_neg1.2) hw01_1.2 (by linarith only [hw01_1.1]) (by norm_num)
        have hm2 := mul_le_mul hm1 (hxx_bd u).2 (by linarith only [(hxx_bd u).1]) (by norm_num)
        exact hm2.trans_eq (by ring)
      have h_c_hi :
          (p 1 - (p 0 - 1)) * (witness2Z0 θ 0 uB * witness2Z0 θ 0 u + witness2Z0 θ 1 uB * witness2Z0 θ 1 u + 1) ≤
            (88 / 1000 : ℝ) * (120 / 100) := by
        have hle : p 1 - (p 0 - 1) ≤ 88 / 1000 := by linarith only [hp1b, hp0a]
        exact mul_le_mul hle (hzz_bd u).2 (by linarith only [(hzz_bd u).1]) (by norm_num)
      have hlo : (58 / 100 : ℝ) ≤
          -(δ0 0) * ((θ 1).W 0 0 - (θ 1).W 1 0) * (witness2X uB 0 * witness2X u 0 + 1) +
          -(δ0 1) * ((θ 1).W 0 1 - (θ 1).W 1 1) * (witness2X uB 0 * witness2X u 0 + 1) +
          (p 1 - (p 0 - 1)) *
            (witness2Z0 θ 0 uB * witness2Z0 θ 0 u + witness2Z0 θ 1 uB * witness2Z0 θ 1 u + 1) +
          η * ((δ_out 0 - δ_out 1) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1))) := by
        linarith only [herr.1, h_a_lo, h_b_lo, h_c_lo]
      have hhi :
          -(δ0 0) * ((θ 1).W 0 0 - (θ 1).W 1 0) * (witness2X uB 0 * witness2X u 0 + 1) +
          -(δ0 1) * ((θ 1).W 0 1 - (θ 1).W 1 1) * (witness2X uB 0 * witness2X u 0 + 1) +
          (p 1 - (p 0 - 1)) *
            (witness2Z0 θ 0 uB * witness2Z0 θ 0 u + witness2Z0 θ 1 uB * witness2Z0 θ 1 u + 1) +
          η * ((δ_out 0 - δ_out 1) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1))) ≤ 80 / 100 := by
        linarith only [herr.2, h_a_hi, h_b_hi, h_c_hi]
      constructor
      · exact (mul_le_mul_of_nonneg_left hlo hη_pos.le).trans_eq (by ring)
      · exact (by ring : _ = η * _).trans_le (mul_le_mul_of_nonneg_left hhi hη_pos.le)
    have hnoisy_step : -(η * 1) ≤ witness2NoisyMargin θ' - witness2NoisyMargin θ ∧
        witness2NoisyMargin θ' - witness2NoisyMargin θ ≤ 0 := by
      dsimp [witness2NoisyMargin]
      rw [hdiff_pt 2 0 3, hd_0, hd_2]
      have herr : -(1 / 1000 : ℝ) ≤
          η * ((δ_out 2 - δ_out 0) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X 3 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X 3 0 + 1))) ∧
          η * ((δ_out 2 - δ_out 0) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X 3 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X 3 0 + 1))) ≤ 1 / 1000 :=
        abs_le.mp (hη2_bd 3 2 0)
      have herr_eq :
          η ^ 2 * ((p 2 - (p 0 - 1)) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X 3 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X 3 0 + 1))) =
          η * (η * ((δ_out 2 - δ_out 0) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X 3 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X 3 0 + 1)))) := by
        rw [hd_0, hd_2]; ring
      rw [herr_eq]
      have ha_lo : (0 : ℝ) ≤
          -(δ0 0) * ((θ 1).W 2 0 - (θ 1).W 0 0) * (witness2X uB 0 * witness2X 3 0 + 1) := by
        have := mul_nonneg (by linarith only [hd_neg0.1] : 0 ≤ -(δ0 0)) (by linarith only [hw20_0.1] : 0 ≤ (θ 1).W 2 0 - (θ 1).W 0 0)
        exact mul_nonneg this (by linarith only [(hxx_bd 3).1])
      have hb_lo : (0 : ℝ) ≤
          -(δ0 1) * ((θ 1).W 2 1 - (θ 1).W 0 1) * (witness2X uB 0 * witness2X 3 0 + 1) := by
        have := mul_nonneg (by linarith only [hd_neg1.1] : 0 ≤ -(δ0 1)) (by linarith only [hw20_1.1] : 0 ≤ (θ 1).W 2 1 - (θ 1).W 0 1)
        exact mul_nonneg this (by linarith only [(hxx_bd 3).1])
      have ha_hi :
          -(δ0 0) * ((θ 1).W 2 0 - (θ 1).W 0 0) * (witness2X uB 0 * witness2X 3 0 + 1) ≤
            (1865 / 100 : ℝ) * (17 / 1000 * (35 / 1000)) := by
        have hm1 := mul_le_mul (hd_neg0.2) hw20_0.2 (by linarith only [hw20_0.1]) (by norm_num)
        have hm2 := mul_le_mul hm1 (hxx_bd 3).2 (by linarith only [(hxx_bd 3).1]) (by norm_num)
        exact hm2.trans_eq (by ring)
      have hb_hi :
          -(δ0 1) * ((θ 1).W 2 1 - (θ 1).W 0 1) * (witness2X uB 0 * witness2X 3 0 + 1) ≤
            (1865 / 100 : ℝ) * (19 / 1000 * (34 / 1000)) := by
        have hm1 := mul_le_mul (hd_neg1.2) hw20_1.2 (by linarith only [hw20_1.1]) (by norm_num)
        have hm2 := mul_le_mul hm1 (hxx_bd 3).2 (by linarith only [(hxx_bd 3).1]) (by norm_num)
        exact hm2.trans_eq (by ring)
      have hc_lo : -(15 / 100 : ℝ) * (120 / 100) ≤
          ((p 0 - 1) - p 2) * (witness2Z0 θ 0 uB * witness2Z0 θ 0 3 + witness2Z0 θ 1 uB * witness2Z0 θ 1 3 + 1) := by
        have hlo' : -((p 0 - 1) - p 2) ≤ 15 / 100 := by linarith only [hp0a, hp2b]
        have hm := mul_le_mul hlo' (hzz_bd 3).2 (by linarith only [(hzz_bd 3).1]) (by norm_num)
        linarith only [hm]
      have hc_hi :
          ((p 0 - 1) - p 2) * (witness2Z0 θ 0 uB * witness2Z0 θ 0 3 + witness2Z0 θ 1 uB * witness2Z0 θ 1 3 + 1) ≤
            -(100 / 1000 : ℝ) * (116 / 100) := by
        have hhi' : (100 / 1000 : ℝ) ≤ -((p 0 - 1) - p 2) := by linarith only [hp0b, hp2a]
        have hm := mul_le_mul hhi' (hzz_bd 3).1 (by norm_num) (by linarith only [hhi'])
        linarith only [hm]
      have hlo : (-1 : ℝ) ≤
          -(δ0 0) * ((θ 1).W 2 0 - (θ 1).W 0 0) * (witness2X uB 0 * witness2X 3 0 + 1) +
          -(δ0 1) * ((θ 1).W 2 1 - (θ 1).W 0 1) * (witness2X uB 0 * witness2X 3 0 + 1) +
          ((p 0 - 1) - p 2) *
            (witness2Z0 θ 0 uB * witness2Z0 θ 0 3 + witness2Z0 θ 1 uB * witness2Z0 θ 1 3 + 1) +
          η * ((δ_out 2 - δ_out 0) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X 3 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X 3 0 + 1))) :=
        le_trans (by norm_num) (add_le_add (add_le_add (add_le_add ha_lo hb_lo) hc_lo) herr.1)
      have hhi :
          -(δ0 0) * ((θ 1).W 2 0 - (θ 1).W 0 0) * (witness2X uB 0 * witness2X 3 0 + 1) +
          -(δ0 1) * ((θ 1).W 2 1 - (θ 1).W 0 1) * (witness2X uB 0 * witness2X 3 0 + 1) +
          ((p 0 - 1) - p 2) *
            (witness2Z0 θ 0 uB * witness2Z0 θ 0 3 + witness2Z0 θ 1 uB * witness2Z0 θ 1 3 + 1) +
          η * ((δ_out 2 - δ_out 0) *
            (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X 3 0 + 1) +
              δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X 3 0 + 1))) ≤ 0 :=
        le_trans (add_le_add (add_le_add (add_le_add ha_hi hb_hi) hc_hi) herr.2) (by norm_num)
      constructor
      · have hm := mul_le_mul_of_nonneg_left hlo hη_pos.le
        exact (by ring : -(η * 1) = η * (-1)).trans_le (hm.trans_eq (by ring))
      · exact (by ring : _ = η * _).trans_le (mul_nonpos_of_nonneg_of_nonpos hη_pos.le hhi)
    dsimp [witness2CleanMargin]
    have h0 := hpt_self 0; have h1 := hpt_self 1; have h2 := hpt_self 2
    refine ⟨?_, ?_, hnoisy_step.1, hnoisy_step.2⟩ <;> linarith only [h0.1, h0.2, h1.1, h1.2, h2.1, h2.2]

lemma witness2_step_margin_bounds
    (θ : VanillaParams witness2Setting.model)
    (B : Fin 1 → Fin 4)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000) :
    let θ' := vanillaCESGDStep witness2Setting B θ
    let η := witness2Setting.opt.η
    (if B 0 = 3 then
      η * (45 / 100 : ℝ) ≤ witness2CleanMargin θ' - witness2CleanMargin θ ∧
      witness2CleanMargin θ' - witness2CleanMargin θ ≤ η * (90 / 100) ∧
      -(η * 5) ≤ witness2NoisyMargin θ' - witness2NoisyMargin θ ∧
      witness2NoisyMargin θ' - witness2NoisyMargin θ ≤ η * 5
    else
      η * (58 / 100 : ℝ) ≤ witness2CleanMargin θ' - witness2CleanMargin θ ∧
      witness2CleanMargin θ' - witness2CleanMargin θ ≤ η * (80 / 100) ∧
      -(η * 1) ≤ witness2NoisyMargin θ' - witness2NoisyMargin θ ∧
      witness2NoisyMargin θ' - witness2NoisyMargin θ ≤ 0) := by
  by_cases hu3 : B 0 = 3
  · simp only [hu3, ↓reduceIte]
    exact witness2_step_margin_case3 θ B hball hu3
  · simp only [hu3, ↓reduceIte]
    exact witness2_step_margin_case_clean θ B hball hu3

lemma witness2_grad_diff_lip
    (θ θ' : VanillaParams witness2Setting.model)
    (B₁ : Fin 1 → Fin 4)
    (h1 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000)
    (h2 : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000) :
    ‖vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ') -
      vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)‖ ≤
      10000 * ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ := by
  set u := B₁ 0
  set r := ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖
  have hr_nn : 0 ≤ r := norm_nonneg _
  have p1 := witness2_ball_bounds θ h1
  have p2 := witness2_ball_bounds θ' h2
  have hcoord : ∀ idx : VanillaParamIdx witness2Setting.model,
      |(vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ) idx| ≤ r :=
    witness2Param_coord_abs_le le_rfl
  have hw0_diff : ∀ j : Fin 2, |(θ' 0).W j 0 - (θ 0).W j 0| ≤ r := fun j =>
    hcoord ⟨0, Sum.inl (j, 0)⟩
  have hb0_diff : ∀ j : Fin 2, |(θ' 0).b j - (θ 0).b j| ≤ r := fun j =>
    hcoord ⟨0, Sum.inr j⟩
  have hw1_diff : ∀ (c : Fin 3) (j : Fin 2), |(θ' 1).W c j - (θ 1).W c j| ≤ r := fun c j =>
    hcoord ⟨1, Sum.inl (c, j)⟩
  have hb1_diff : ∀ c : Fin 3, |(θ' 1).b c - (θ 1).b c| ≤ r := fun c =>
    hcoord ⟨1, Sum.inr c⟩
  have hx_abs : |witness2X u 0| ≤ 5 := witness2X_abs_le_5 u
  have hz_diff : ∀ j : Fin 2, |witness2Z0 θ' j u - witness2Z0 θ j u| ≤ 6 * r := by
    intro j
    dsimp [witness2Z0]
    have hmul := witness_abs_mul_le (hw0_diff j) hx_abs hr_nn
    calc |(θ' 0).W j 0 * witness2X u 0 + (θ' 0).b j - ((θ 0).W j 0 * witness2X u 0 + (θ 0).b j)|
        = |((θ' 0).W j 0 - (θ 0).W j 0) * witness2X u 0 + ((θ' 0).b j - (θ 0).b j)| := by ring_nf
      _ ≤ |((θ' 0).W j 0 - (θ 0).W j 0) * witness2X u 0| + |(θ' 0).b j - (θ 0).b j| := abs_add_le _ _
      _ ≤ 5 * r + r := add_le_add (by linarith) (hb0_diff j)
      _ = 6 * r := by ring
  have hprod_lip : ∀ (a' a b' b Ma Mb Ca Cb : ℝ),
      0 ≤ Ca → |a| ≤ Ma → |b'| ≤ Mb → |a' - a| ≤ Ca * r → |b' - b| ≤ Cb * r →
      |a' * b' - a * b| ≤ (Ma * Cb + Mb * Ca) * r := by
    intro a' a b' b Ma Mb Ca Cb hCa ha hb' hda hdb
    calc |a' * b' - a * b|
        = |(a' - a) * b' + a * (b' - b)| := by ring_nf
      _ ≤ |(a' - a) * b'| + |a * (b' - b)| := abs_add_le _ _
      _ = |a' - a| * |b'| + |a| * |b' - b| := by rw [abs_mul, abs_mul]
      _ ≤ (Ca * r) * Mb + Ma * (Cb * r) :=
          add_le_add
            (mul_le_mul hda hb' (abs_nonneg b') (mul_nonneg hCa hr_nn))
            (mul_le_mul ha hdb (abs_nonneg (b' - b)) (ha.trans' (abs_nonneg a)))
      _ = (Ma * Cb + Mb * Ca) * r := by ring
  have hw1_abs1 : ∀ (ϑ : VanillaParams witness2Setting.model) (hϑ : Witness2BallBounds ϑ)
      (c : Fin 3) (j : Fin 2), |((ϑ 1).W c j)| ≤ 2 := by
    intro ϑ hϑ c j
    have h1 := hϑ.hw1_bd c j
    have h2 := witness2Theta0_1_W_abs_le c j
    calc |(ϑ 1).W c j|
        = |((ϑ 1).W c j - (witness2Theta0 1).W c j) + (witness2Theta0 1).W c j| := by ring_nf
      _ ≤ |(ϑ 1).W c j - (witness2Theta0 1).W c j| + |(witness2Theta0 1).W c j| := abs_add_le _ _
      _ ≤ 1 / 1000 + 53 / 50 := add_le_add h1 h2
      _ ≤ 2 := by norm_num
  have hz0_abs1 : ∀ (ϑ : VanillaParams witness2Setting.model) (hϑ : Witness2BallBounds ϑ)
      (j : Fin 2), |witness2Z0 ϑ j u| ≤ 1 / 2 := fun ϑ hϑ j => by
    have h := hϑ.hz0_bd j u; rw [abs_le]; constructor <;> linarith
  have hact_lg : ∀ (ϑ : VanillaParams witness2Setting.model) (hϑ : Witness2BallBounds ϑ)
      (c : Fin 3),
      vanillaLogits witness2Setting.model ϑ (witness2X u) c =
        (ϑ 1).W c 0 * witness2Z0 ϑ 0 u + (ϑ 1).W c 1 * witness2Z0 ϑ 1 u + (ϑ 1).b c := by
    intro ϑ hϑ c
    rw [witness2_activations_2]
    change ∑ i : Fin 2, (ϑ 1).W c i * vanillaActivations witness2Setting.model ϑ (witness2X u) 1 i +
      (ϑ 1).b c = _
    have hj : ∀ j : Fin 2,
        vanillaActivations witness2Setting.model ϑ (witness2X u) 1 j = witness2Z0 ϑ j u := fun j => by
      rw [witness2_activations_1]
      have hz_eq : ((ϑ 0).W j ⬝ᵥ witness2X u) + (ϑ 0).b j = witness2Z0 ϑ j u := by
        change ∑ i : Fin 1, (ϑ 0).W j i * witness2X u i + (ϑ 0).b j = _
        rw [Fin.sum_univ_one]; rfl
      rw [hz_eq]
      exact max_eq_left (lt_of_lt_of_le (by norm_num) (hϑ.hz0_bd j u).1).le
    rw [Fin.sum_univ_two, hj 0, hj 1]
  have hlg_diff : ∀ c : Fin 3,
      |vanillaLogits witness2Setting.model θ' (witness2X u) c -
        vanillaLogits witness2Setting.model θ (witness2X u) c| ≤ 26 * r := by
    intro c
    rw [hact_lg θ' p2 c, hact_lg θ p1 c]
    have ht0 := hprod_lip ((θ' 1).W c 0) ((θ 1).W c 0) (witness2Z0 θ' 0 u) (witness2Z0 θ 0 u)
      2 (1 / 2) 1 6 (by norm_num) (hw1_abs1 θ p1 c 0) (hz0_abs1 θ' p2 0)
      (by simpa using hw1_diff c 0) (hz_diff 0)
    have ht1 := hprod_lip ((θ' 1).W c 1) ((θ 1).W c 1) (witness2Z0 θ' 1 u) (witness2Z0 θ 1 u)
      2 (1 / 2) 1 6 (by norm_num) (hw1_abs1 θ p1 c 1) (hz0_abs1 θ' p2 1)
      (by simpa using hw1_diff c 1) (hz_diff 1)
    calc |((θ' 1).W c 0 * witness2Z0 θ' 0 u + (θ' 1).W c 1 * witness2Z0 θ' 1 u + (θ' 1).b c) -
          ((θ 1).W c 0 * witness2Z0 θ 0 u + (θ 1).W c 1 * witness2Z0 θ 1 u + (θ 1).b c)|
        = |((θ' 1).W c 0 * witness2Z0 θ' 0 u - (θ 1).W c 0 * witness2Z0 θ 0 u) +
            ((θ' 1).W c 1 * witness2Z0 θ' 1 u - (θ 1).W c 1 * witness2Z0 θ 1 u) +
            ((θ' 1).b c - (θ 1).b c)| := by ring_nf
      _ ≤ |(θ' 1).W c 0 * witness2Z0 θ' 0 u - (θ 1).W c 0 * witness2Z0 θ 0 u| +
            |(θ' 1).W c 1 * witness2Z0 θ' 1 u - (θ 1).W c 1 * witness2Z0 θ 1 u| +
            |(θ' 1).b c - (θ 1).b c| := (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
      _ ≤ (2 * 6 + 1 / 2 * 1) * r + (2 * 6 + 1 / 2 * 1) * r + r :=
          add_le_add (add_le_add ht0 ht1) (hb1_diff c)
      _ = 26 * r := by ring
  set lg := vanillaLogits witness2Setting.model θ (witness2X u)
  set lg' := vanillaLogits witness2Setting.model θ' (witness2X u)
  set a1 := Real.exp (lg 1 - lg 0); set a1' := Real.exp (lg' 1 - lg' 0)
  set a2 := Real.exp (lg 2 - lg 0); set a2' := Real.exp (lg' 2 - lg' 0)
  set D := 1 + a1 + a2; set D' := 1 + a1' + a2'
  have hD_ge1 : 1 ≤ D := by dsimp [D, a1, a2]; linarith [Real.exp_pos (lg 1 - lg 0), Real.exp_pos (lg 2 - lg 0)]
  have hD'_ge1 : 1 ≤ D' := by dsimp [D', a1', a2']; linarith [Real.exp_pos (lg' 1 - lg' 0), Real.exp_pos (lg' 2 - lg' 0)]
  have hexp_lip_bd : ∀ t : ℝ, t ≤ -2.95 → Real.exp t ≤ 1 / 18 := fun t ht =>
    ((Real.exp_le_exp.mpr ht).trans witness2_exp_bounds.2.2.2).trans (by norm_num)
  have ha1_diff : |a1' - a1| ≤ 3 * r := by
    have ha : lg' 1 - lg' 0 ≤ -2.95 := by linarith [(p2.hlog_0 u).1, (p2.hlog_1 u).2]
    have hb : lg 1 - lg 0 ≤ -2.95 := by linarith [(p1.hlog_0 u).1, (p1.hlog_1 u).2]
    have hdx : |(lg' 1 - lg' 0) - (lg 1 - lg 0)| ≤ 52 * r := by
      rw [show (lg' 1 - lg' 0) - (lg 1 - lg 0) = (lg' 1 - lg 1) - (lg' 0 - lg 0) by ring]
      exact (abs_sub _ _).trans (by linarith [hlg_diff 1, hlg_diff 0])
    calc |a1' - a1| ≤ (1 / 18 : ℝ) * |(lg' 1 - lg' 0) - (lg 1 - lg 0)| :=
          witness2_exp_lipschitz_le (-2.95) (by norm_num) ha hb hexp_lip_bd
      _ ≤ (1 / 18 : ℝ) * (52 * r) := mul_le_mul_of_nonneg_left hdx (by norm_num)
      _ ≤ 3 * r := by linarith
  have ha2_diff : |a2' - a2| ≤ 3 * r := by
    have ha : lg' 2 - lg' 0 ≤ -2.95 := by linarith [(p2.hlog_0 u).1, (p2.hlog_2 u).2]
    have hb : lg 2 - lg 0 ≤ -2.95 := by linarith [(p1.hlog_0 u).1, (p1.hlog_2 u).2]
    have hdx : |(lg' 2 - lg' 0) - (lg 2 - lg 0)| ≤ 52 * r := by
      rw [show (lg' 2 - lg' 0) - (lg 2 - lg 0) = (lg' 2 - lg 2) - (lg' 0 - lg 0) by ring]
      exact (abs_sub _ _).trans (by linarith [hlg_diff 2, hlg_diff 0])
    calc |a2' - a2| ≤ (1 / 18 : ℝ) * |(lg' 2 - lg' 0) - (lg 2 - lg 0)| :=
          witness2_exp_lipschitz_le (-2.95) (by norm_num) ha hb hexp_lip_bd
      _ ≤ (1 / 18 : ℝ) * (52 * r) := mul_le_mul_of_nonneg_left hdx (by norm_num)
      _ ≤ 3 * r := by linarith
  have hD_diff : |D' - D| ≤ 6 * r := by
    rw [show D' - D = (a1' - a1) + (a2' - a2) by dsimp [D', D]; ring]
    exact (abs_add_le _ _).trans (by linarith)
  have hsoft_eq : ∀ (l : Fin 3 → ℝ) (c : Fin 3),
      vanillaSoftmax l c =
        (if c = 0 then 1 else if c = 1 then Real.exp (l 1 - l 0) else Real.exp (l 2 - l 0)) /
          (1 + Real.exp (l 1 - l 0) + Real.exp (l 2 - l 0)) := by
    intro l c
    dsimp [vanillaSoftmax]
    rw [Fin.sum_univ_three]
    have he0 : Real.exp (l 0) ≠ 0 := (Real.exp_pos (l 0)).ne'
    have h1 : Real.exp (l 1) = Real.exp (l 0) * Real.exp (l 1 - l 0) := by rw [← Real.exp_add]; congr 1; ring
    have h2 : Real.exp (l 2) = Real.exp (l 0) * Real.exp (l 2 - l 0) := by rw [← Real.exp_add]; congr 1; ring
    have hden : Real.exp (l 0) + Real.exp (l 1) + Real.exp (l 2) =
        Real.exp (l 0) * (1 + Real.exp (l 1 - l 0) + Real.exp (l 2 - l 0)) := by
      rw [h1, h2]; ring
    have hnum : ∀ c : Fin 3, Real.exp (l c) =
        Real.exp (l 0) *
          (if c = 0 then 1 else if c = 1 then Real.exp (l 1 - l 0) else Real.exp (l 2 - l 0)) := by
      intro c; fin_cases c <;> simp [h1, h2]
    rw [hden, hnum c]
    exact mul_div_mul_left _ _ he0
  have hp_diff : ∀ c : Fin 3,
      |vanillaSoftmax lg' c - vanillaSoftmax lg c| ≤ 10 * r := by
    intro c
    have ha_div : ∀ (num' num : ℝ),
        |num' - num| ≤ 3 * r → 0 ≤ num → num ≤ D →
        |num' / D' - num / D| ≤ 10 * r := by
      intro num' num hnum hnum_nn hnum_le
      have hDD_pos : 0 < D' * D := mul_pos (by linarith) (by linarith)
      have hD'_sym : D' * D = D * D' := mul_comm D' D
      have hDD : 1 ≤ D * D' := by nlinarith [hD_ge1, hD'_ge1]
      rw [div_sub_div _ _ (by linarith) (by linarith), abs_div, abs_of_pos hDD_pos, hD'_sym]
      have hnum_div : |(num' - num) * D - num * (D' - D)| / (D * D') ≤
          ((3 * r) * D + num * (6 * r)) / (D * D') := by
        refine div_le_div_of_nonneg_right ?_ (by positivity)
        calc |(num' - num) * D - num * (D' - D)|
            ≤ |(num' - num) * D| + |num * (D' - D)| := abs_sub _ _
          _ = |num' - num| * |D| + |num| * |D' - D| := by rw [abs_mul, abs_mul]
          _ ≤ (3 * r) * D + num * (6 * r) := by
              rw [abs_of_pos (by linarith [hD_ge1] : 0 < D), abs_of_nonneg hnum_nn]
              exact add_le_add (mul_le_mul_of_nonneg_right hnum (by linarith [hD_ge1] : 0 ≤ D))
                (mul_le_mul_of_nonneg_left hD_diff hnum_nn)
      have hq : ((3 * r) * D + num * (6 * r)) / (D * D') ≤ 10 * r := by
        rw [div_le_iff₀ (by positivity)]
        have h1 : (3 * r) * D + num * (6 * r) ≤ (9 * D) * r := by
          have hm : num * (6 * r) ≤ D * (6 * r) :=
            mul_le_mul_of_nonneg_right hnum_le (mul_nonneg (by norm_num) hr_nn)
          calc (3 * r) * D + num * (6 * r) ≤ (3 * r) * D + D * (6 * r) := add_le_add le_rfl hm
            _ = (9 * D) * r := by ring
        have hcoef : 9 * D ≤ 10 * (D * D') := by nlinarith [hD_ge1, hD'_ge1]
        have h2 : (9 * D) * r ≤ (10 * (D * D')) * r := mul_le_mul_of_nonneg_right hcoef hr_nn
        calc (3 * r) * D + num * (6 * r) ≤ (10 * (D * D')) * r := h1.trans h2
          _ = 10 * r * (D * D') := by ring
      have hnum_eq : num' * D - D' * num = (num' - num) * D - num * (D' - D) := by ring
      rw [hnum_eq]
      exact hnum_div.trans hq
    rw [hsoft_eq lg' c, hsoft_eq lg c]
    fin_cases c
    · exact ha_div 1 1 (by simp; positivity) zero_le_one hD_ge1
    · exact ha_div a1' a1 ha1_diff (Real.exp_pos _).le (by dsimp [D, a2]; linarith [Real.exp_pos (lg 2 - lg 0)])
    · exact ha_div a2' a2 ha2_diff (Real.exp_pos _).le (by dsimp [D, a1]; linarith [Real.exp_pos (lg 1 - lg 0)])
  have hdout_diff : ∀ c : Fin 3,
      |vanillaCELogitGrad lg' (witness2Y u) c - vanillaCELogitGrad lg (witness2Y u) c| ≤ 10 * r := by
    intro c
    dsimp [vanillaCELogitGrad]
    rw [show (vanillaSoftmax lg' c - if c = witness2Y u then 1 else 0) -
        (vanillaSoftmax lg c - if c = witness2Y u then 1 else 0) =
        vanillaSoftmax lg' c - vanillaSoftmax lg c by ring]
    exact hp_diff c
  have hdout_abs1 : ∀ c : Fin 3, |vanillaCELogitGrad lg (witness2Y u) c| ≤ 1 := fun c =>
    vanillaCELogitGrad_abs_le_one _ _ c
  have hd0_diff : ∀ j : Fin 2,
      |(Matrix.mulVec (Matrix.transpose (θ' 1).W) (vanillaCELogitGrad lg' (witness2Y u))) j -
       (Matrix.mulVec (Matrix.transpose (θ 1).W) (vanillaCELogitGrad lg (witness2Y u))) j| ≤ 70 * r := by
    intro j
    rw [Matrix.mulVec_apply, Matrix.mulVec_apply]
    dsimp [dotProduct]
    rw [Fin.sum_univ_three, Fin.sum_univ_three]
    have ht : ∀ c : Fin 3,
        |(θ' 1).W c j * vanillaCELogitGrad lg' (witness2Y u) c -
         (θ 1).W c j * vanillaCELogitGrad lg (witness2Y u) c| ≤ 22 * r := fun c =>
      (hprod_lip ((θ' 1).W c j) ((θ 1).W c j)
        (vanillaCELogitGrad lg' (witness2Y u) c) (vanillaCELogitGrad lg (witness2Y u) c)
        2 1 1 10 (by norm_num) (hw1_abs1 θ p1 c j) (vanillaCELogitGrad_abs_le_one _ _ c)
        (by simpa using hw1_diff c j) (hdout_diff c)).trans (by linarith)
    calc |((θ' 1).W 0 j * vanillaCELogitGrad lg' (witness2Y u) 0 +
            (θ' 1).W 1 j * vanillaCELogitGrad lg' (witness2Y u) 1 +
            (θ' 1).W 2 j * vanillaCELogitGrad lg' (witness2Y u) 2) -
          ((θ 1).W 0 j * vanillaCELogitGrad lg (witness2Y u) 0 +
            (θ 1).W 1 j * vanillaCELogitGrad lg (witness2Y u) 1 +
            (θ 1).W 2 j * vanillaCELogitGrad lg (witness2Y u) 2)|
        = |((θ' 1).W 0 j * vanillaCELogitGrad lg' (witness2Y u) 0 -
              (θ 1).W 0 j * vanillaCELogitGrad lg (witness2Y u) 0) +
            ((θ' 1).W 1 j * vanillaCELogitGrad lg' (witness2Y u) 1 -
              (θ 1).W 1 j * vanillaCELogitGrad lg (witness2Y u) 1) +
            ((θ' 1).W 2 j * vanillaCELogitGrad lg' (witness2Y u) 2 -
              (θ 1).W 2 j * vanillaCELogitGrad lg (witness2Y u) 2)| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
      _ ≤ 22 * r + 22 * r + 22 * r := add_le_add (add_le_add (ht 0) (ht 1)) (ht 2)
      _ ≤ 70 * r := by linarith
  have hθ_rt : ∀ ϑ : VanillaParams witness2Setting.model, euclidToVanillaParams (vanillaParamsToEuclid ϑ) = ϑ :=
    fun ϑ => by ext i; rfl
  have hg1 := p1.hg_eq u
  have hg2 := p2.hg_eq u
  have hmb_0W : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ') -
       vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inl (j, 0)⟩ =
        (vanillaSampleCEGrad witness2Setting u θ' 0).W j 0 -
          (vanillaSampleCEGrad witness2Setting u θ 0).W j 0 := fun j => by
    rw [PiLp.sub_apply]
    change (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ')) 0).W j 0 -
      (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).W j 0 = _
    rw [hθ_rt, hθ_rt, witness2_mb_0W, witness2_mb_0W]
  have hmb_0b : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ') -
       vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inr j⟩ =
        (vanillaSampleCEGrad witness2Setting u θ' 0).b j -
          (vanillaSampleCEGrad witness2Setting u θ 0).b j := fun j => by
    rw [PiLp.sub_apply]
    change (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ')) 0).b j -
      (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).b j = _
    rw [hθ_rt, hθ_rt, witness2_mb_0b, witness2_mb_0b]
  have hmb_1W : ∀ (c : Fin 3) (j : Fin 2),
      (vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ') -
       vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inl (c, j)⟩ =
        (vanillaSampleCEGrad witness2Setting u θ' 1).W c j -
          (vanillaSampleCEGrad witness2Setting u θ 1).W c j := fun c j => by
    rw [PiLp.sub_apply]
    change (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ')) 1).W c j -
      (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ)) 1).W c j = _
    rw [hθ_rt, hθ_rt, witness2_mb_1W, witness2_mb_1W]
  have hmb_1b : ∀ c : Fin 3,
      (vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ') -
       vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inr c⟩ =
        (vanillaSampleCEGrad witness2Setting u θ' 1).b c -
          (vanillaSampleCEGrad witness2Setting u θ 1).b c := fun c => by
    rw [PiLp.sub_apply]
    change (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ')) 1).b c -
      (vanillaMiniBatchCEGrad witness2Setting B₁ (euclidToVanillaParams (vanillaParamsToEuclid θ)) 1).b c = _
    rw [hθ_rt, hθ_rt, witness2_mb_1b, witness2_mb_1b]
  have hw0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witness2Setting u θ' 0).W j 0 -
       (vanillaSampleCEGrad witness2Setting u θ 0).W j 0) ^ 2 ≤ (500 * r) ^ 2 := fun j => by
    rw [(hg2.1 j).1, (hg1.1 j).1, ← sub_mul]
    have habs :
        |(((θ' 1).Wᵀ *ᵥ vanillaCELogitGrad (vanillaLogits witness2Setting.model θ' (witness2X u)) (witness2Y u)) j -
          ((θ 1).Wᵀ *ᵥ vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)) j) *
            witness2X u 0| ≤ 500 * r :=
      (witness_abs_mul_le (hd0_diff j) hx_abs (by positivity)).trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witness2Setting u θ' 0).b j -
       (vanillaSampleCEGrad witness2Setting u θ 0).b j) ^ 2 ≤ (500 * r) ^ 2 := fun j => by
    rw [(hg2.1 j).2, (hg1.1 j).2]
    have habs : |_ - _| ≤ 500 * r := (hd0_diff j).trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hw1_sq : ∀ (c : Fin 3) (j : Fin 2),
      ((vanillaSampleCEGrad witness2Setting u θ' 1).W c j -
       (vanillaSampleCEGrad witness2Setting u θ 1).W c j) ^ 2 ≤ (500 * r) ^ 2 := fun c j => by
    rw [hg2.2.1 c j, hg1.2.1 c j]
    have hqz := hprod_lip
      (vanillaCELogitGrad lg' (witness2Y u) c) (vanillaCELogitGrad lg (witness2Y u) c)
      (witness2Z0 θ' j u) (witness2Z0 θ j u) 1 (1 / 2) 10 6 (by norm_num)
      (hdout_abs1 c) (hz0_abs1 θ' p2 j) (hdout_diff c) (hz_diff j)
    have habs : |_ - _| ≤ 500 * r := hqz.trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb1_sq : ∀ c : Fin 3,
      ((vanillaSampleCEGrad witness2Setting u θ' 1).b c -
       (vanillaSampleCEGrad witness2Setting u θ 1).b c) ^ 2 ≤ (500 * r) ^ 2 := fun c => by
    rw [hg2.2.2 c, hg1.2.2 c]
    have habs : |_ - _| ≤ 500 * r := (hdout_diff c).trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hnorm_sq :
      ‖vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ') -
       vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)‖ ^ 2 ≤
        (10000 * r) ^ 2 := by
    rw [witness2_euclid_norm_sq_eq, hmb_0W 0, hmb_0W 1, hmb_0b 0, hmb_0b 1,
      hmb_1W 0 0, hmb_1W 0 1, hmb_1W 1 0, hmb_1W 1 1, hmb_1W 2 0, hmb_1W 2 1,
      hmb_1b 0, hmb_1b 1, hmb_1b 2]
    have hsum13 : 13 * (500 * r) ^ 2 ≤ (10000 * r) ^ 2 := by nlinarith [sq_nonneg r]
    linarith [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
      hw1_sq 0 0, hw1_sq 0 1, hw1_sq 1 0, hw1_sq 1 1, hw1_sq 2 0, hw1_sq 2 1,
      hb1_sq 0, hb1_sq 1, hb1_sq 2]
  exact le_of_sq_le_sq hnorm_sq (by positivity)

end
end
end Paper.CoherentFitting
