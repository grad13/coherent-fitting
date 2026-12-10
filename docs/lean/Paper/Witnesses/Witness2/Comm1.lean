module

public import Paper.Witnesses.Witness2.LayoutAndCCAlloc
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.Comm1 — Witness 2 Logit S-Bounds & Step Softmax Bounds
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false
private lemma witness2_hlg_S_bounds
    (θ : VanillaParams witness2Setting.model)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18)
    (hzz_th : witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1 ∈
      Set.Icc (11799 / 10000 : ℝ) (11801 / 10000)) :
    let S0 := (((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W 0 0 +
      ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W 0 1) * ((21 / 5 : ℝ) ^ 2 + 1) -
      (witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1)
    let S1 := (((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W 1 0 +
      ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W 1 1) * ((21 / 5 : ℝ) ^ 2 + 1)
    let S2 := (((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W 2 0 +
      ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W 2 1) * ((21 / 5 : ℝ) ^ 2 + 1) +
      (witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1)
    ((1285 / 10 ^ 5 : ℝ) ≤ S0 ∧ S0 ≤ (1307 / 10 ^ 5 : ℝ)) ∧
    |S1| ≤ (1 / 10 ^ 6 : ℝ) ∧
    ((2410 / 10 ^ 3 : ℝ) ≤ S2 ∧ S2 ≤ (2412 / 10 ^ 3 : ℝ)) := by
  intro S0 S1 S2
  have hcoord := witness2Param_coord_abs_le hsub
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  have hw1_20 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 0)⟩)
  have hw1_21 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 1)⟩)
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 18 at hw1_00
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 1 - 1 ∧ (θ 1).W 0 1 - 1 ≤ 1 / 10 ^ 18 at hw1_01
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 0 - 1 / 20 ∧ (θ 1).W 1 0 - 1 / 20 ≤ 1 / 10 ^ 18 at hw1_10
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 1 - (-(1 / 20)) ∧ (θ 1).W 1 1 - (-(1 / 20)) ≤ 1 / 10 ^ 18 at hw1_11
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ∧
    (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ≤ 1 / 10 ^ 18 at hw1_20
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 1 - 129 / 125 ∧ (θ 1).W 2 1 - 129 / 125 ≤ 1 / 10 ^ 18 at hw1_21
  have hq00 : ((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W 0 0 ∈
      Set.Icc (32 / 10 ^ 3 - 1 / 10 ^ 8 : ℝ) (32 / 10 ^ 3 + 1 / 10 ^ 8) := by
    have ha : (θ 1).W 2 0 - (θ 1).W 0 0 ∈ Set.Icc (4 / 125 : ℝ) (4 / 125 + 1 / 10 ^ 12) :=
      ⟨by linarith [hw1_20.1, hw1_00.2], by linarith [hw1_20.2, hw1_00.1]⟩
    have hb : (θ 1).W 0 0 ∈ Set.Icc (1 - 1 / 10 ^ 18 : ℝ) (1 + 1 / 10 ^ 18) :=
      ⟨by linarith [hw1_00.1], by linarith [hw1_00.2]⟩
    exact ⟨(by norm_num : (32 / 10 ^ 3 - 1 / 10 ^ 8 : ℝ) ≤ (4 / 125) * (1 - 1 / 10 ^ 18)).trans
        (mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1])),
      (mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by linarith [ha.1, ha.2])).trans (by norm_num)⟩
  have hq01 : ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W 0 1 ∈
      Set.Icc (32 / 10 ^ 3 - 1 / 10 ^ 8 : ℝ) (32 / 10 ^ 3 + 1 / 10 ^ 8) := by
    have ha : (θ 1).W 2 1 - (θ 1).W 0 1 ∈ Set.Icc (4 / 125 - 2 / 10 ^ 18 : ℝ) (4 / 125 + 2 / 10 ^ 18) :=
      ⟨by linarith [hw1_21.1, hw1_01.2], by linarith [hw1_21.2, hw1_01.1]⟩
    have hb : (θ 1).W 0 1 ∈ Set.Icc (1 - 1 / 10 ^ 18 : ℝ) (1 + 1 / 10 ^ 18) :=
      ⟨by linarith [hw1_01.1], by linarith [hw1_01.2]⟩
    exact ⟨(by norm_num : (32 / 10 ^ 3 - 1 / 10 ^ 8 : ℝ) ≤ (4 / 125 - 2 / 10 ^ 18) * (1 - 1 / 10 ^ 18)).trans
        (mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1])),
      (mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by linarith [ha.1, ha.2])).trans (by norm_num)⟩
  have hq10 : ((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W 1 0 ∈
      Set.Icc (16 / 10 ^ 4 - 1 / 10 ^ 8 : ℝ) (16 / 10 ^ 4 + 1 / 10 ^ 8) := by
    have ha : (θ 1).W 2 0 - (θ 1).W 0 0 ∈ Set.Icc (4 / 125 : ℝ) (4 / 125 + 1 / 10 ^ 12) :=
      ⟨by linarith [hw1_20.1, hw1_00.2], by linarith [hw1_20.2, hw1_00.1]⟩
    have hb : (θ 1).W 1 0 ∈ Set.Icc (1 / 20 - 1 / 10 ^ 18 : ℝ) (1 / 20 + 1 / 10 ^ 18) :=
      ⟨by linarith [hw1_10.1], by linarith [hw1_10.2]⟩
    exact ⟨(by norm_num : (16 / 10 ^ 4 - 1 / 10 ^ 8 : ℝ) ≤ (4 / 125) * (1 / 20 - 1 / 10 ^ 18)).trans
        (mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1])),
      (mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by linarith [ha.1, ha.2])).trans (by norm_num)⟩
  have hq11 : ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W 1 1 ∈
      Set.Icc (-16 / 10 ^ 4 - 1 / 10 ^ 8 : ℝ) (-16 / 10 ^ 4 + 1 / 10 ^ 8) := by
    have ha : (θ 1).W 2 1 - (θ 1).W 0 1 ∈ Set.Icc (4 / 125 - 2 / 10 ^ 18 : ℝ) (4 / 125 + 2 / 10 ^ 18) :=
      ⟨by linarith [hw1_21.1, hw1_01.2], by linarith [hw1_21.2, hw1_01.1]⟩
    have hb : -(θ 1).W 1 1 ∈ Set.Icc (1 / 20 - 1 / 10 ^ 18 : ℝ) (1 / 20 + 1 / 10 ^ 18) :=
      ⟨by linarith [hw1_11.2], by linarith [hw1_11.1]⟩
    have hlo : (16 / 10 ^ 4 - 1 / 10 ^ 8 : ℝ) ≤ ((θ 1).W 2 1 - (θ 1).W 0 1) * (-(θ 1).W 1 1) :=
      (by norm_num : (16 / 10 ^ 4 - 1 / 10 ^ 8 : ℝ) ≤ (4 / 125 - 2 / 10 ^ 18) * (1 / 20 - 1 / 10 ^ 18)).trans
        (mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1]))
    have hhi : ((θ 1).W 2 1 - (θ 1).W 0 1) * (-(θ 1).W 1 1) ≤ (16 / 10 ^ 4 + 1 / 10 ^ 8 : ℝ) :=
      (mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by linarith [ha.1, ha.2])).trans (by norm_num)
    exact ⟨by linarith [hhi], by linarith [hlo]⟩
  have hq20 : ((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W 2 0 ∈
      Set.Icc (129 * 4 / 15625 - 1 / 10 ^ 8 : ℝ) (129 * 4 / 15625 + 1 / 10 ^ 8) := by
    have ha : (θ 1).W 2 0 - (θ 1).W 0 0 ∈ Set.Icc (4 / 125 : ℝ) (4 / 125 + 1 / 10 ^ 12) :=
      ⟨by linarith [hw1_20.1, hw1_00.2], by linarith [hw1_20.2, hw1_00.1]⟩
    have hb : (θ 1).W 2 0 ∈ Set.Icc (129 / 125 : ℝ) (129 / 125 + 1 / 10 ^ 12) :=
      ⟨by linarith [hw1_20.1], by linarith [hw1_20.2]⟩
    exact ⟨(by norm_num : (129 * 4 / 15625 - 1 / 10 ^ 8 : ℝ) ≤ (4 / 125) * (129 / 125)).trans
        (mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1])),
      (mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by linarith [ha.1, ha.2])).trans (by norm_num)⟩
  have hq21 : ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W 2 1 ∈
      Set.Icc (129 * 4 / 15625 - 1 / 10 ^ 8 : ℝ) (129 * 4 / 15625 + 1 / 10 ^ 8) := by
    have ha : (θ 1).W 2 1 - (θ 1).W 0 1 ∈ Set.Icc (4 / 125 - 2 / 10 ^ 18 : ℝ) (4 / 125 + 2 / 10 ^ 18) :=
      ⟨by linarith [hw1_21.1, hw1_01.2], by linarith [hw1_21.2, hw1_01.1]⟩
    have hb : (θ 1).W 2 1 ∈ Set.Icc (129 / 125 - 1 / 10 ^ 18 : ℝ) (129 / 125 + 1 / 10 ^ 18) :=
      ⟨by linarith [hw1_21.1], by linarith [hw1_21.2]⟩
    exact ⟨(by norm_num : (129 * 4 / 15625 - 1 / 10 ^ 8 : ℝ) ≤ (4 / 125 - 2 / 10 ^ 18) * (129 / 125 - 1 / 10 ^ 18)).trans
        (mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1])),
      (mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by linarith [ha.1, ha.2])).trans (by norm_num)⟩
  have hS0 : (1285 / 10 ^ 5 : ℝ) ≤ S0 ∧ S0 ≤ (1307 / 10 ^ 5 : ℝ) := by
    dsimp [S0]; constructor <;> linarith [hq00.1, hq00.2, hq01.1, hq01.2, hzz_th.1, hzz_th.2]
  have hS1 : |S1| ≤ (1 / 10 ^ 6 : ℝ) := by
    dsimp [S1]; rw [abs_le]; constructor <;> linarith [hq10.1, hq10.2, hq11.1, hq11.2]
  have hS2 : (2410 / 10 ^ 3 : ℝ) ≤ S2 ∧ S2 ≤ (2412 / 10 ^ 3 : ℝ) := by
    dsimp [S2]; constructor <;> linarith [hq20.1, hq20.2, hq21.1, hq21.2, hzz_th.1, hzz_th.2]
  exact ⟨hS0, hS1, hS2⟩

private lemma witness2_hlg_012_diff
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18)
    (hp0 : Witness2BallBounds θ)
    (hp1 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₁ θ))
    (hp2 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₂ θ))
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3)
    (hz_th : ∀ j : Fin 2, |witness2Z0 θ j 0 - 3 / 10| ≤ 1 / 10 ^ 7)
    (hzz_th : witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1 ∈
      Set.Icc (11799 / 10000 : ℝ) (11801 / 10000)) :
    let η := witness2Setting.opt.η
    let lg1 := vanillaLogits witness2Setting.model (vanillaCESGDStep witness2Setting B₁ θ) (witness2X 0)
    let lg2 := vanillaLogits witness2Setting.model (vanillaCESGDStep witness2Setting B₂ θ) (witness2X 0)
    (128 / 10 ^ 4 : ℝ) * η ≤ lg2 0 - lg1 0 ∧ lg2 0 - lg1 0 ≤ (131 / 10 ^ 4 : ℝ) * η ∧
    |lg2 1 - lg1 1| ≤ (1 / 10 ^ 5 : ℝ) * η ∧
    (2409 / 10 ^ 3 : ℝ) * η ≤ lg2 2 - lg1 2 ∧ lg2 2 - lg1 2 ≤ (2413 / 10 ^ 3 : ℝ) * η := by
  intro η lg1 lg2
  have hη_pos : 0 < η := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  have hlg_diff := witness2_step_lg_diff θ B₁ B₂ hp0 hp1 hp2 hact hz_th
  have hη2_le : 10 * η ^ 2 ≤ (1 / 10 ^ 7 : ℝ) * η := by
    dsimp [η, witness2Setting, witness2Opt]; norm_num
  have h0 := abs_le.mp ((hlg_diff 0).trans hη2_le)
  have h1 := abs_le.mp ((hlg_diff 1).trans hη2_le)
  have h2 := abs_le.mp ((hlg_diff 2).trans hη2_le)
  simp only [↓reduceIte, Fin.reduceEq, one_mul, neg_mul, zero_mul, add_zero] at h0 h1 h2
  obtain ⟨hS0, hS1, hS2⟩ := witness2_hlg_S_bounds θ hsub hzz_th
  have hS1' := abs_le.mp hS1
  have hmS0_lo := mul_le_mul_of_nonneg_left hS0.1 hη_pos.le
  have hmS0_hi := mul_le_mul_of_nonneg_left hS0.2 hη_pos.le
  have hmS1_lo := mul_le_mul_of_nonneg_left hS1'.1 hη_pos.le
  have hmS1_hi := mul_le_mul_of_nonneg_left hS1'.2 hη_pos.le
  have hmS2_lo := mul_le_mul_of_nonneg_left hS2.1 hη_pos.le
  have hmS2_hi := mul_le_mul_of_nonneg_left hS2.2 hη_pos.le
  refine ⟨?_, ?_, abs_le.mpr ⟨?_, ?_⟩, ?_, ?_⟩
  · linarith [h0.1, hmS0_lo]
  · linarith [h0.2, hmS0_hi]
  · linarith [h1.1, hmS1_lo]
  · linarith [h1.2, hmS1_hi]
  · linarith [h2.1, hmS2_lo]
  · linarith [h2.2, hmS2_hi]

private lemma witness2_step_lg1_nom
    (θ : VanillaParams witness2Setting.model)
    (B₁ : Fin 1 → Fin 4)
    (hp0 : Witness2BallBounds θ)
    (hp1 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₁ θ))
    (hz_th : ∀ j : Fin 2, |witness2Z0 θ j 0 - 3 / 10| ≤ 1 / 10 ^ 7)
    (hlg_th_nom :
      |vanillaLogits witness2Setting.model θ (witness2X 0) 0 - 1| ≤ 1 / 10 ^ 6 ∧
      |vanillaLogits witness2Setting.model θ (witness2X 0) 1 - (-3)| ≤ 1 / 10 ^ 6 ∧
      |vanillaLogits witness2Setting.model θ (witness2X 0) 2 - (-2)| ≤ 1 / 10 ^ 6) :
    let θ₁ := vanillaCESGDStep witness2Setting B₁ θ
    let lg1 := vanillaLogits witness2Setting.model θ₁ (witness2X 0)
    |lg1 0 - 1| ≤ 1 / 10 ^ 5 ∧ |lg1 1 - (-3)| ≤ 1 / 10 ^ 5 ∧ |lg1 2 - (-2)| ≤ 1 / 10 ^ 5 := by
  intro θ₁ lg1
  set η := witness2Setting.opt.η
  have hη_pos : 0 < η := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  have hx0_val : witness2X 0 0 = 21 / 5 := rfl
  have hstep_lg : ∀ c : Fin 3,
      |lg1 c - vanillaLogits witness2Setting.model θ (witness2X 0) c| ≤ 1 / 10 ^ 7 := by
    intro c
    have hsub1 : ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ‖ ≤ 3 * η := by
      have hθ1_eq : vanillaParamsToEuclid θ₁ =
          vanillaParamsToEuclid θ -
            η • vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ) := by
        ext ⟨i, idx⟩; cases idx <;> rfl
      have hθ1_eu : vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ =
          -(η • vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)) := by
        rw [hθ1_eq, sub_sub_cancel_left]
      rw [hθ1_eu, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_pos hη_pos]
      exact (mul_le_mul_of_nonneg_left (hp0.hgnorm B₁) hη_pos.le).trans_eq (mul_comm _ _)
    have hc1 := witness2Param_coord_abs_le hsub1
    have h00 := abs_le.mp (hc1 ⟨0, Sum.inl (0, 0)⟩)
    have h01 := abs_le.mp (hc1 ⟨0, Sum.inl (1, 0)⟩)
    have hb0 := abs_le.mp (hc1 ⟨0, Sum.inr 0⟩)
    have hb1 := abs_le.mp (hc1 ⟨0, Sum.inr 1⟩)
    have h10 := hc1 ⟨1, Sum.inl (c, 0)⟩
    have h11 := hc1 ⟨1, Sum.inl (c, 1)⟩
    have hb1c := hc1 ⟨1, Sum.inr c⟩
    change |(θ₁ 1).W c 0 - (θ 1).W c 0| ≤ 3 * η at h10
    change |(θ₁ 1).W c 1 - (θ 1).W c 1| ≤ 3 * η at h11
    change |(θ₁ 1).b c - (θ 1).b c| ≤ 3 * η at hb1c
    change -(3 * η) ≤ (θ₁ 0).W 0 0 - (θ 0).W 0 0 ∧ (θ₁ 0).W 0 0 - (θ 0).W 0 0 ≤ 3 * η at h00
    change -(3 * η) ≤ (θ₁ 0).W 1 0 - (θ 0).W 1 0 ∧ (θ₁ 0).W 1 0 - (θ 0).W 1 0 ≤ 3 * η at h01
    change -(3 * η) ≤ (θ₁ 0).b 0 - (θ 0).b 0 ∧ (θ₁ 0).b 0 - (θ 0).b 0 ≤ 3 * η at hb0
    change -(3 * η) ≤ (θ₁ 0).b 1 - (θ 0).b 1 ∧ (θ₁ 0).b 1 - (θ 0).b 1 ≤ 3 * η at hb1
    have hw1c_bd : |(θ 1).W c 0| ≤ 2 ∧ |(θ 1).W c 1| ≤ 2 := by
      constructor
      · have h := abs_le.mp (hp0.hw1_bd c 0)
        have hw := abs_le.mp (witness2Theta0_1_W_abs_le c 0)
        rw [abs_le]; constructor <;> linarith [h.1, h.2, hw.1, hw.2]
      · have h := abs_le.mp (hp0.hw1_bd c 1)
        have hw := abs_le.mp (witness2Theta0_1_W_abs_le c 1)
        rw [abs_le]; constructor <;> linarith [h.1, h.2, hw.1, hw.2]
    have hz0_abs : |witness2Z0 θ 0 0| ≤ 1 := by
      have hz := abs_le.mp (hz_th 0)
      rw [abs_le]; constructor <;> linarith [hz.1, hz.2]
    have hz1_abs : |witness2Z0 θ 1 0| ≤ 1 := by
      have hz := abs_le.mp (hz_th 1)
      rw [abs_le]; constructor <;> linarith [hz.1, hz.2]
    have hzd0 : |witness2Z0 θ₁ 0 0 - witness2Z0 θ 0 0| ≤ 16 * η := by
      rw [show witness2Z0 θ₁ 0 0 - witness2Z0 θ 0 0 =
        (21 / 5 : ℝ) * ((θ₁ 0).W 0 0 - (θ 0).W 0 0) + ((θ₁ 0).b 0 - (θ 0).b 0) by
        dsimp [witness2Z0]; rw [hx0_val]; ring]
      have hw_abs : |(21 / 5 : ℝ) * ((θ₁ 0).W 0 0 - (θ 0).W 0 0)| ≤ 63 / 5 * η := by
        rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 21 / 5)]
        exact (mul_le_mul_of_nonneg_left (abs_le.mpr h00) (by norm_num : (0 : ℝ) ≤ 21 / 5)).trans_eq (by ring)
      exact (abs_add_le _ _).trans ((add_le_add hw_abs (abs_le.mpr hb0)).trans (by
        have h : (63 / 5 : ℝ) * η + 3 * η = (78 / 5 : ℝ) * η := by ring
        rw [h]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le))
    have hzd1 : |witness2Z0 θ₁ 1 0 - witness2Z0 θ 1 0| ≤ 16 * η := by
      rw [show witness2Z0 θ₁ 1 0 - witness2Z0 θ 1 0 =
        (21 / 5 : ℝ) * ((θ₁ 0).W 1 0 - (θ 0).W 1 0) + ((θ₁ 0).b 1 - (θ 0).b 1) by
        dsimp [witness2Z0]; rw [hx0_val]; ring]
      have hw_abs : |(21 / 5 : ℝ) * ((θ₁ 0).W 1 0 - (θ 0).W 1 0)| ≤ 63 / 5 * η := by
        rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 21 / 5)]
        exact (mul_le_mul_of_nonneg_left (abs_le.mpr h01) (by norm_num : (0 : ℝ) ≤ 21 / 5)).trans_eq (by ring)
      exact (abs_add_le _ _).trans ((add_le_add hw_abs (abs_le.mpr hb1)).trans (by
        have h : (63 / 5 : ℝ) * η + 3 * η = (78 / 5 : ℝ) * η := by ring
        rw [h]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le))
    dsimp [lg1]
    rw [witness2_act_lg_at0 θ₁ hp1 c, witness2_act_lg_at0 θ hp0 c]
    have hη_le : η ≤ 1 / 1000000000 := by dsimp [η, witness2Setting, witness2Opt]; norm_num
    have hdecomp :
        ((θ₁ 1).W c 0 * witness2Z0 θ₁ 0 0 + (θ₁ 1).W c 1 * witness2Z0 θ₁ 1 0 + (θ₁ 1).b c) -
          ((θ 1).W c 0 * witness2Z0 θ 0 0 + (θ 1).W c 1 * witness2Z0 θ 1 0 + (θ 1).b c) =
        (((θ₁ 1).W c 0 - (θ 1).W c 0) * (witness2Z0 θ₁ 0 0 - witness2Z0 θ 0 0) +
          ((θ₁ 1).W c 0 - (θ 1).W c 0) * witness2Z0 θ 0 0 +
          (θ 1).W c 0 * (witness2Z0 θ₁ 0 0 - witness2Z0 θ 0 0)) +
        (((θ₁ 1).W c 1 - (θ 1).W c 1) * (witness2Z0 θ₁ 1 0 - witness2Z0 θ 1 0) +
          ((θ₁ 1).W c 1 - (θ 1).W c 1) * witness2Z0 θ 1 0 +
          (θ 1).W c 1 * (witness2Z0 θ₁ 1 0 - witness2Z0 θ 1 0)) +
        ((θ₁ 1).b c - (θ 1).b c) := by ring
    rw [hdecomp]
    have h16η : 16 * η ≤ 1 := by dsimp [η, witness2Setting, witness2Opt]; norm_num
    have ha0 := (witness_abs_mul_le h10 hzd0 (by positivity)).trans
      ((mul_le_mul_of_nonneg_left h16η (by positivity)).trans_eq (mul_one _))
    have hb0' := (witness_abs_mul_le h10 hz0_abs (by positivity)).trans_eq (mul_one _)
    have hc0' : |(θ 1).W c 0 * (witness2Z0 θ₁ 0 0 - witness2Z0 θ 0 0)| ≤ 32 * η :=
      (witness_abs_mul_le hw1c_bd.1 hzd0 (by norm_num)).trans_eq (by ring)
    have ha1 := (witness_abs_mul_le h11 hzd1 (by positivity)).trans
      ((mul_le_mul_of_nonneg_left h16η (by positivity)).trans_eq (mul_one _))
    have hb1' := (witness_abs_mul_le h11 hz1_abs (by positivity)).trans_eq (mul_one _)
    have hc1' : |(θ 1).W c 1 * (witness2Z0 θ₁ 1 0 - witness2Z0 θ 1 0)| ≤ 32 * η :=
      (witness_abs_mul_le hw1c_bd.2 hzd1 (by norm_num)).trans_eq (by ring)
    have hsum75 :
        |(((θ₁ 1).W c 0 - (θ 1).W c 0) * (witness2Z0 θ₁ 0 0 - witness2Z0 θ 0 0) +
            ((θ₁ 1).W c 0 - (θ 1).W c 0) * witness2Z0 θ 0 0 +
            (θ 1).W c 0 * (witness2Z0 θ₁ 0 0 - witness2Z0 θ 0 0)) +
          (((θ₁ 1).W c 1 - (θ 1).W c 1) * (witness2Z0 θ₁ 1 0 - witness2Z0 θ 1 0) +
            ((θ₁ 1).W c 1 - (θ 1).W c 1) * witness2Z0 θ 1 0 +
            (θ 1).W c 1 * (witness2Z0 θ₁ 1 0 - witness2Z0 θ 1 0)) +
          ((θ₁ 1).b c - (θ 1).b c)| ≤ 79 * η := by
      have ht1 := (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ha0 hb0')) hc0')
      have ht2 := (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ha1 hb1')) hc1')
      have ht12 := (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ht1 ht2)) hb1c)
      exact ht12.trans_eq (by ring)
    exact hsum75.trans (by linarith [hη_le])
  have htri : ∀ (c : Fin 3) (v : ℝ),
      |vanillaLogits witness2Setting.model θ (witness2X 0) c - v| ≤ 1 / 10 ^ 6 →
      |lg1 c - v| ≤ 1 / 10 ^ 5 := fun c v hv => by
    calc |lg1 c - v| = |(lg1 c - vanillaLogits witness2Setting.model θ (witness2X 0) c) +
          (vanillaLogits witness2Setting.model θ (witness2X 0) c - v)| := by ring_nf
      _ ≤ |lg1 c - vanillaLogits witness2Setting.model θ (witness2X 0) c| +
          |vanillaLogits witness2Setting.model θ (witness2X 0) c - v| := abs_add_le _ _
      _ ≤ 1 / 10 ^ 7 + 1 / 10 ^ 6 := add_le_add (hstep_lg c) hv
      _ ≤ 1 / 10 ^ 5 := by norm_num
  exact ⟨htri 0 1 hlg_th_nom.1, htri 1 (-3) hlg_th_nom.2.1, htri 2 (-2) hlg_th_nom.2.2⟩

set_option maxHeartbeats 1200000 in
lemma witness2_softmax_a_bounds
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3)
    (hp0 : Witness2BallBounds θ)
    (hp1 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₁ θ))
    (hp2 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₂ θ))
    (hz_th : ∀ j : Fin 2, |witness2Z0 θ j 0 - 3 / 10| ≤ 1 / 10 ^ 7)
    (hzz_th : witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1 ∈
      Set.Icc (11799 / 10000 : ℝ) (11801 / 10000)) :
    let lg1 := vanillaLogits witness2Setting.model (vanillaCESGDStep witness2Setting B₁ θ) (witness2X 0)
    let lg2 := vanillaLogits witness2Setting.model (vanillaCESGDStep witness2Setting B₂ θ) (witness2X 0)
    let a1 := Real.exp (lg1 1 - lg1 0)
    let a2 := Real.exp (lg1 2 - lg1 0)
    let η := witness2Setting.opt.η
    ((1828 / 10 ^ 5 : ℝ) ≤ a1 ∧ a1 ≤ (1834 / 10 ^ 5 : ℝ)) ∧
    ((4973 / 10 ^ 5 : ℝ) ≤ a2 ∧ a2 ≤ (4982 / 10 ^ 5 : ℝ)) ∧
    ((128 / 10 ^ 4 : ℝ) * η ≤ lg2 0 - lg1 0 ∧ lg2 0 - lg1 0 ≤ (131 / 10 ^ 4 : ℝ) * η ∧
      |lg2 1 - lg1 1| ≤ (1 / 10 ^ 5 : ℝ) * η ∧
      (2409 / 10 ^ 3 : ℝ) * η ≤ lg2 2 - lg1 2 ∧ lg2 2 - lg1 2 ≤ (2413 / 10 ^ 3 : ℝ) * η) := by
  intro lg1 lg2 a1 a2 η
  have hcoord := witness2Param_coord_abs_le hsub
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  have hw1_20 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 0)⟩)
  have hw1_21 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 1)⟩)
  have hb1_0 := abs_le.mp (hcoord ⟨1, Sum.inr 0⟩)
  have hb1_1 := abs_le.mp (hcoord ⟨1, Sum.inr 1⟩)
  have hb1_2 := abs_le.mp (hcoord ⟨1, Sum.inr 2⟩)
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 18 at hw1_00
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 1 - 1 ∧ (θ 1).W 0 1 - 1 ≤ 1 / 10 ^ 18 at hw1_01
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 0 - 1 / 20 ∧ (θ 1).W 1 0 - 1 / 20 ≤ 1 / 10 ^ 18 at hw1_10
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 1 - (-(1 / 20)) ∧ (θ 1).W 1 1 - (-(1 / 20)) ≤ 1 / 10 ^ 18 at hw1_11
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ∧
    (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ≤ 1 / 10 ^ 18 at hw1_20
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 1 - 129 / 125 ∧ (θ 1).W 2 1 - 129 / 125 ≤ 1 / 10 ^ 18 at hw1_21
  change -(1 / 10 ^ 18) ≤ (θ 1).b 0 - 2 / 5 ∧ (θ 1).b 0 - 2 / 5 ≤ 1 / 10 ^ 18 at hb1_0
  change -(1 / 10 ^ 18) ≤ (θ 1).b 1 - (-3) ∧ (θ 1).b 1 - (-3) ≤ 1 / 10 ^ 18 at hb1_1
  change -(1 / 10 ^ 18) ≤ (θ 1).b 2 - (-1637 / 625) ∧ (θ 1).b 2 - (-1637 / 625) ≤ 1 / 10 ^ 18 at hb1_2
  have hlg_012_diff := witness2_hlg_012_diff θ B₁ B₂ hsub hp0 hp1 hp2 hact hz_th hzz_th
  have hlg_th_nom :
      |vanillaLogits witness2Setting.model θ (witness2X 0) 0 - 1| ≤ 1 / 10 ^ 6 ∧
      |vanillaLogits witness2Setting.model θ (witness2X 0) 1 - (-3)| ≤ 1 / 10 ^ 6 ∧
      |vanillaLogits witness2Setting.model θ (witness2X 0) 2 - (-2)| ≤ 1 / 10 ^ 6 := by
    have hz0 : witness2Z0 θ 0 0 ∈ Set.Icc (3 / 10 - 1 / 10 ^ 7 : ℝ) (3 / 10 + 1 / 10 ^ 7) := by
      have h := abs_le.mp (hz_th 0); exact ⟨by linarith [h.1], by linarith [h.2]⟩
    have hz1 : witness2Z0 θ 1 0 ∈ Set.Icc (3 / 10 - 1 / 10 ^ 7 : ℝ) (3 / 10 + 1 / 10 ^ 7) := by
      have h := abs_le.mp (hz_th 1); exact ⟨by linarith [h.1], by linarith [h.2]⟩
    rw [witness2_act_lg_at0 θ hp0 0, witness2_act_lg_at0 θ hp0 1, witness2_act_lg_at0 θ hp0 2]
    have hp00 : (θ 1).W 0 0 * witness2Z0 θ 0 0 ∈ Set.Icc (3 / 10 - 2 / 10 ^ 7 : ℝ) (3 / 10 + 2 / 10 ^ 7) :=
      ⟨(by norm_num : (3 / 10 - 2 / 10 ^ 7 : ℝ) ≤ (1 - 1 / 10 ^ 18) * (3 / 10 - 1 / 10 ^ 7)).trans
         (mul_le_mul (by linarith [hw1_00.1]) hz0.1 (by norm_num) (by linarith [hw1_00.1])),
       (mul_le_mul (show (θ 1).W 0 0 ≤ 1 + 1 / 10 ^ 18 by linarith [hw1_00.2]) hz0.2
         (by linarith [hz0.1]) (by norm_num)).trans (by norm_num)⟩
    have hp01 : (θ 1).W 0 1 * witness2Z0 θ 1 0 ∈ Set.Icc (3 / 10 - 2 / 10 ^ 7 : ℝ) (3 / 10 + 2 / 10 ^ 7) :=
      ⟨(by norm_num : (3 / 10 - 2 / 10 ^ 7 : ℝ) ≤ (1 - 1 / 10 ^ 18) * (3 / 10 - 1 / 10 ^ 7)).trans
         (mul_le_mul (by linarith [hw1_01.1]) hz1.1 (by norm_num) (by linarith [hw1_01.1])),
       (mul_le_mul (show (θ 1).W 0 1 ≤ 1 + 1 / 10 ^ 18 by linarith [hw1_01.2]) hz1.2
         (by linarith [hz1.1]) (by norm_num)).trans (by norm_num)⟩
    have hp10 : (θ 1).W 1 0 * witness2Z0 θ 0 0 ∈ Set.Icc (3 / 200 - 1 / 10 ^ 7 : ℝ) (3 / 200 + 1 / 10 ^ 7) :=
      ⟨(by norm_num : (3 / 200 - 1 / 10 ^ 7 : ℝ) ≤ (1 / 20 - 1 / 10 ^ 18) * (3 / 10 - 1 / 10 ^ 7)).trans
         (mul_le_mul (by linarith [hw1_10.1]) hz0.1 (by norm_num) (by linarith [hw1_10.1])),
       (mul_le_mul (show (θ 1).W 1 0 ≤ 1 / 20 + 1 / 10 ^ 18 by linarith [hw1_10.2]) hz0.2
         (by linarith [hz0.1]) (by norm_num)).trans (by norm_num)⟩
    have hp11 : (θ 1).W 1 1 * witness2Z0 θ 1 0 ∈ Set.Icc (-3 / 200 - 1 / 10 ^ 7 : ℝ) (-3 / 200 + 1 / 10 ^ 7) := by
      have hlo : (3 / 200 - 1 / 10 ^ 7 : ℝ) ≤ (-(θ 1).W 1 1) * witness2Z0 θ 1 0 :=
        (by norm_num : (3 / 200 - 1 / 10 ^ 7 : ℝ) ≤ (1 / 20 - 1 / 10 ^ 18) * (3 / 10 - 1 / 10 ^ 7)).trans
          (mul_le_mul (by linarith [hw1_11.2]) hz1.1 (by norm_num) (by linarith [hw1_11.2]))
      have hhi : (-(θ 1).W 1 1) * witness2Z0 θ 1 0 ≤ (3 / 200 + 1 / 10 ^ 7 : ℝ) :=
        (mul_le_mul (show -(θ 1).W 1 1 ≤ 1 / 20 + 1 / 10 ^ 18 by linarith [hw1_11.1]) hz1.2
          (by linarith [hz1.1]) (by norm_num)).trans (by norm_num)
      exact ⟨by linarith [hhi], by linarith [hlo]⟩
    have hp20 : (θ 1).W 2 0 * witness2Z0 θ 0 0 ∈ Set.Icc (387 / 1250 - 2 / 10 ^ 7 : ℝ) (387 / 1250 + 2 / 10 ^ 7) :=
      ⟨(by norm_num : (387 / 1250 - 2 / 10 ^ 7 : ℝ) ≤ (129 / 125 + 1 / (6 * 10 ^ 13) - 1 / 10 ^ 18) * (3 / 10 - 1 / 10 ^ 7)).trans
         (mul_le_mul (by linarith [hw1_20.1]) hz0.1 (by norm_num) (by linarith [hw1_20.1])),
       (mul_le_mul (show (θ 1).W 2 0 ≤ 129 / 125 + 1 / (6 * 10 ^ 13) + 1 / 10 ^ 18 by linarith [hw1_20.2]) hz0.2
         (by linarith [hz0.1]) (by norm_num)).trans (by norm_num)⟩
    have hp21 : (θ 1).W 2 1 * witness2Z0 θ 1 0 ∈ Set.Icc (387 / 1250 - 2 / 10 ^ 7 : ℝ) (387 / 1250 + 2 / 10 ^ 7) :=
      ⟨(by norm_num : (387 / 1250 - 2 / 10 ^ 7 : ℝ) ≤ (129 / 125 - 1 / 10 ^ 18) * (3 / 10 - 1 / 10 ^ 7)).trans
         (mul_le_mul (by linarith [hw1_21.1]) hz1.1 (by norm_num) (by linarith [hw1_21.1])),
       (mul_le_mul (show (θ 1).W 2 1 ≤ 129 / 125 + 1 / 10 ^ 18 by linarith [hw1_21.2]) hz1.2
         (by linarith [hz1.1]) (by norm_num)).trans (by norm_num)⟩
    refine ⟨?_, ?_, ?_⟩ <;> rw [abs_le]
    · constructor <;> linarith [hp00.1, hp00.2, hp01.1, hp01.2, hb1_0.1, hb1_0.2]
    · constructor <;> linarith [hp10.1, hp10.2, hp11.1, hp11.2, hb1_1.1, hb1_1.2]
    · constructor <;> linarith [hp20.1, hp20.2, hp21.1, hp21.2, hb1_2.1, hb1_2.2]
  have hlg1_nom := witness2_step_lg1_nom θ B₁ hp0 hp1 hz_th hlg_th_nom
  have he1 := witness2_exp1_tight
  have hexp_m4_bd : (1829 / 10 ^ 5 : ℝ) ≤ Real.exp (-4) ∧ Real.exp (-4) ≤ (1833 / 10 ^ 5 : ℝ) := by
    rw [show (-4 : ℝ) = -(4 : ℕ) * 1 by norm_num, neg_mul, Real.exp_neg, Real.exp_nat_mul]
    have hlo : (2718 / 1000 : ℝ) ^ 4 ≤ Real.exp 1 ^ 4 := pow_le_pow_left₀ (by norm_num) he1.1 4
    have hhi : Real.exp 1 ^ 4 ≤ (2719 / 1000 : ℝ) ^ 4 := pow_le_pow_left₀ (Real.exp_pos 1).le he1.2 4
    exact ⟨(by norm_num : (1829 / 10 ^ 5 : ℝ) ≤ ((2719 / 1000 : ℝ) ^ 4)⁻¹).trans (inv_anti₀ (pow_pos (Real.exp_pos 1) 4) hhi),
      (inv_anti₀ (by norm_num) hlo).trans (by norm_num)⟩
  have hexp_m3_bd : (4974 / 10 ^ 5 : ℝ) ≤ Real.exp (-3) ∧ Real.exp (-3) ≤ (4981 / 10 ^ 5 : ℝ) := by
    rw [show (-3 : ℝ) = -(3 : ℕ) * 1 by norm_num, neg_mul, Real.exp_neg, Real.exp_nat_mul]
    have hlo : (2718 / 1000 : ℝ) ^ 3 ≤ Real.exp 1 ^ 3 := pow_le_pow_left₀ (by norm_num) he1.1 3
    have hhi : Real.exp 1 ^ 3 ≤ (2719 / 1000 : ℝ) ^ 3 := pow_le_pow_left₀ (Real.exp_pos 1).le he1.2 3
    exact ⟨(by norm_num : (4974 / 10 ^ 5 : ℝ) ≤ ((2719 / 1000 : ℝ) ^ 3)⁻¹).trans (inv_anti₀ (pow_pos (Real.exp_pos 1) 3) hhi),
      (inv_anti₀ (by norm_num) hlo).trans (by norm_num)⟩
  have ha1_bd : (1828 / 10 ^ 5 : ℝ) ≤ a1 ∧ a1 ≤ (1834 / 10 ^ 5 : ℝ) := by
    have hd : |(lg1 1 - lg1 0) - (-4)| ≤ 2 / 100000 := by
      have h1 := abs_le.mp hlg1_nom.2.1; have h0 := abs_le.mp hlg1_nom.1
      have hbd : (2 : ℝ) / 10 ^ 5 ≤ 2 / 100000 := by norm_num
      rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h0.1, h0.2, hbd]
    have herr := abs_le.mp (witness_exp_linear_error (hd.trans (by norm_num)))
    have ha1_eq : a1 = Real.exp (-4) * Real.exp ((lg1 1 - lg1 0) - (-4)) := by
      dsimp [a1]; rw [← Real.exp_add]; congr 1; ring
    rw [ha1_eq]
    have hd' := abs_le.mp hd
    have hsq : ((lg1 1 - lg1 0) - (-4)) ^ 2 ≤ (2 / 100000 : ℝ) ^ 2 := by
      simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hd 2
    have hlo : 1 - 3 / 100000 ≤ Real.exp ((lg1 1 - lg1 0) - (-4)) := by
      linarith [Real.add_one_le_exp ((lg1 1 - lg1 0) - (-4)), hd'.1]
    have hhi : Real.exp ((lg1 1 - lg1 0) - (-4)) ≤ 1 + 3 / 100000 := by linarith [herr.2, hd'.2, hsq]
    exact ⟨(by norm_num : (1828 / 10 ^ 5 : ℝ) ≤ (1829 / 10 ^ 5) * (1 - 3 / 100000)).trans
        (mul_le_mul hexp_m4_bd.1 hlo (by norm_num) (by linarith [hexp_m4_bd.1])),
      (mul_le_mul hexp_m4_bd.2 hhi (Real.exp_pos _).le (by linarith [hexp_m4_bd.1, hexp_m4_bd.2])).trans (by norm_num)⟩
  have ha2_bd : (4973 / 10 ^ 5 : ℝ) ≤ a2 ∧ a2 ≤ (4982 / 10 ^ 5 : ℝ) := by
    have hd : |(lg1 2 - lg1 0) - (-3)| ≤ 2 / 100000 := by
      have h2 := abs_le.mp hlg1_nom.2.2; have h0 := abs_le.mp hlg1_nom.1
      have hbd : (2 : ℝ) / 10 ^ 5 ≤ 2 / 100000 := by norm_num
      rw [abs_le]; constructor <;> linarith [h2.1, h2.2, h0.1, h0.2, hbd]
    have herr := abs_le.mp (witness_exp_linear_error (hd.trans (by norm_num)))
    have ha2_eq : a2 = Real.exp (-3) * Real.exp ((lg1 2 - lg1 0) - (-3)) := by
      dsimp [a2]; rw [← Real.exp_add]; congr 1; ring
    rw [ha2_eq]
    have hd' := abs_le.mp hd
    have hsq : ((lg1 2 - lg1 0) - (-3)) ^ 2 ≤ (2 / 100000 : ℝ) ^ 2 := by
      simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hd 2
    have hlo : 1 - 3 / 100000 ≤ Real.exp ((lg1 2 - lg1 0) - (-3)) := by
      linarith [Real.add_one_le_exp ((lg1 2 - lg1 0) - (-3)), hd'.1]
    have hhi : Real.exp ((lg1 2 - lg1 0) - (-3)) ≤ 1 + 3 / 100000 := by linarith [herr.2, hd'.2, hsq]
    exact ⟨(by norm_num : (4973 / 10 ^ 5 : ℝ) ≤ (4974 / 10 ^ 5) * (1 - 3 / 100000)).trans
        (mul_le_mul hexp_m3_bd.1 hlo (by norm_num) (by linarith [hexp_m3_bd.1])),
      (mul_le_mul hexp_m3_bd.2 hhi (Real.exp_pos _).le (by linarith [hexp_m3_bd.1, hexp_m3_bd.2])).trans (by norm_num)⟩
  exact ⟨ha1_bd, ha2_bd, hlg_012_diff⟩

end
end
end Paper.CoherentFitting
