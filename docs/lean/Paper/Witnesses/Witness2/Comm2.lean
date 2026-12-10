module

public import Paper.Witnesses.Witness2.SoftmaxDiffBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.Comm2 — Witness 2 Orthogonal Commutator Bounds
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false
private lemma witness2_comm_perp_p0_eq
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hp0 : Witness2BallBounds θ)
    (hp1 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₁ θ))
    (hp2 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₂ θ))
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3) :
    let θ₁ := vanillaCESGDStep witness2Setting B₁ θ
    let θ₂ := vanillaCESGDStep witness2Setting B₂ θ
    let ΔW : VanillaParams witness2Setting.model → Fin 3 → ℝ := fun ϑ c =>
      (ϑ 1).W c 0 - (ϑ 1).W c 1
    let pr : VanillaParams witness2Setting.model → Fin 3 → ℝ := fun ϑ c =>
      vanillaSoftmax (vanillaLogits witness2Setting.model ϑ (witness2X 0)) c
    let η := witness2Setting.opt.η
    let p0 := (vanillaCommPerp witness2Setting
      (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) 0 θ B₁ B₂ 0 0) 0
    p0 = (η * (21 / 5) / 2) *
      (((pr θ₂ 0 - pr θ₁ 0) * ΔW θ₂ 0 + (pr θ₂ 1 - pr θ₁ 1) * ΔW θ₂ 1 +
          (pr θ₂ 2 - pr θ₁ 2) * ΔW θ₂ 2) +
        ((pr θ₁ 0 - pr θ 0) * (ΔW θ₂ 0 - ΔW θ₁ 0) +
          (pr θ₁ 1 - pr θ 1) * (ΔW θ₂ 1 - ΔW θ₁ 1) +
          (pr θ₁ 2 - pr θ 2) * (ΔW θ₂ 2 - ΔW θ₁ 2)) +
        ((pr θ 0 - 1) * (ΔW θ₂ 0 - ΔW θ 0) - pr θ 0 * (ΔW θ₁ 0 - ΔW θ 0) +
          pr θ 1 * ((ΔW θ₂ 1 - ΔW θ 1) - (ΔW θ₁ 1 - ΔW θ 1)) +
          pr θ 2 * (ΔW θ₂ 2 - ΔW θ 2) - (pr θ 2 - 1) * (ΔW θ₁ 2 - ΔW θ 2))) := by
  intro θ₁ θ₂ ΔW pr η p0
  have hcomm_eq :
      sgdComm (vanillaEuclidMiniBatchCEGrad witness2Setting B₁)
        (vanillaEuclidMiniBatchCEGrad witness2Setting B₂) η (vanillaParamsToEuclid θ) =
      η • ((vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ₂) -
          vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)) -
        (vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ₁) -
          vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ))) := by
    have hθ1_eu :
        vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ) =
          vanillaParamsToEuclid θ₁ := by ext ⟨i, idx⟩; cases idx <;> rfl
    have hθ2_eu :
        vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ) =
          vanillaParamsToEuclid θ₂ := by ext ⟨i, idx⟩; cases idx <;> rfl
    rw [Paper.Math.DynamicEoS.sgdComm_eq_eta_sub_diff, hθ1_eu, hθ2_eu, ← smul_sub]
  have hrow0 : ∀ (ϑ : VanillaParams witness2Setting.model) (hϑ : Witness2BallBounds ϑ)
      (B : Fin 1 → Fin 4) (j : Fin 2),
      vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid ϑ) ⟨0, Sum.inl (j, 0)⟩ =
        (Matrix.mulVec (Matrix.transpose (ϑ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X (B 0)))
            (witness2Y (B 0))) j) * witness2X (B 0) 0 := by
    intro ϑ hϑ B j
    have hrt : euclidToVanillaParams (vanillaParamsToEuclid ϑ) = ϑ := by ext i; rfl
    change (vanillaMiniBatchCEGrad witness2Setting B (euclidToVanillaParams (vanillaParamsToEuclid ϑ)) 0).W j 0 = _
    rw [hrt, witness2_mb_0W B ϑ j]
    exact ((hϑ.hg_eq (B 0)).1 j).1
  have hx0_eq : witness2X 0 = witness2X 3 := rfl
  have hx0_val : witness2X 0 0 = 21 / 5 := rfl
  have hdiff_row : ∀ (ϑ : VanillaParams witness2Setting.model) (hϑ : Witness2BallBounds ϑ),
      (Matrix.mulVec (Matrix.transpose (ϑ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 0)) (witness2Y 0)) 0 -
        Matrix.mulVec (Matrix.transpose (ϑ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 0)) (witness2Y 0)) 1) =
      (pr ϑ 0 - 1) * ΔW ϑ 0 + pr ϑ 1 * ΔW ϑ 1 + pr ϑ 2 * ΔW ϑ 2 ∧
      (Matrix.mulVec (Matrix.transpose (ϑ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 3)) (witness2Y 3)) 0 -
        Matrix.mulVec (Matrix.transpose (ϑ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 3)) (witness2Y 3)) 1) =
      pr ϑ 0 * ΔW ϑ 0 + pr ϑ 1 * ΔW ϑ 1 + (pr ϑ 2 - 1) * ΔW ϑ 2 := by
    intro ϑ _
    have hy0 : witness2Y 0 = 0 := rfl
    have hy3 : witness2Y 3 = 2 := rfl
    have hd0_0 : vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 0)) (witness2Y 0) 0 =
        pr ϑ 0 - 1 := by simp [vanillaCELogitGrad, pr, hy0]
    have hd0_1 : vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 0)) (witness2Y 0) 1 =
        pr ϑ 1 := by simp [vanillaCELogitGrad, pr, hy0]
    have hd0_2 : vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 0)) (witness2Y 0) 2 =
        pr ϑ 2 := by simp [vanillaCELogitGrad, pr, hy0]
    have hd3_0 : vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 3)) (witness2Y 3) 0 =
        pr ϑ 0 := by simp [vanillaCELogitGrad, pr, hy3, hx0_eq]
    have hd3_1 : vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 3)) (witness2Y 3) 1 =
        pr ϑ 1 := by simp [vanillaCELogitGrad, pr, hy3, hx0_eq]
    have hd3_2 : vanillaCELogitGrad (vanillaLogits witness2Setting.model ϑ (witness2X 3)) (witness2Y 3) 2 =
        pr ϑ 2 - 1 := by simp [vanillaCELogitGrad, pr, hy3, hx0_eq]
    constructor
    · dsimp [Matrix.mulVec, dotProduct]
      erw [Fin.sum_univ_three, Fin.sum_univ_three]
      rw [hd0_0, hd0_1, hd0_2]
      dsimp [ΔW, Matrix.transpose_apply]
      ring
    · dsimp [Matrix.mulVec, dotProduct]
      erw [Fin.sum_univ_three, Fin.sum_univ_three]
      rw [hd3_0, hd3_1, hd3_2]
      dsimp [ΔW, Matrix.transpose_apply]
      ring
  have hraw : ∀ j : Fin 2,
      (euclidLayerRowSlice witness2Setting.model 0
        (witness2Layout.layer0CopyIdx (fun _ => rfl) 0 0 j)
        (sgdComm (vanillaEuclidMiniBatchCEGrad witness2Setting B₁)
          (vanillaEuclidMiniBatchCEGrad witness2Setting B₂) η (vanillaParamsToEuclid θ))) 0 =
      (sgdComm (vanillaEuclidMiniBatchCEGrad witness2Setting B₁)
        (vanillaEuclidMiniBatchCEGrad witness2Setting B₂) η (vanillaParamsToEuclid θ))
        ⟨0, Sum.inl (j, 0)⟩ := fun _ => rfl
  have hp0_raw :
      p0 = ((sgdComm (vanillaEuclidMiniBatchCEGrad witness2Setting B₁)
          (vanillaEuclidMiniBatchCEGrad witness2Setting B₂) η (vanillaParamsToEuclid θ))
          ⟨0, Sum.inl (0, 0)⟩ -
        (sgdComm (vanillaEuclidMiniBatchCEGrad witness2Setting B₁)
          (vanillaEuclidMiniBatchCEGrad witness2Setting B₂) η (vanillaParamsToEuclid θ))
          ⟨0, Sum.inl (1, 0)⟩) / 2 := by
    dsimp only [p0, vanillaCommPerp]
    erw [Fin.sum_univ_two, PiLp.sub_apply, PiLp.smul_apply, PiLp.add_apply]
    simp only [smul_eq_mul]
    erw [hraw 0, hraw 1]
    rw [show (1 / ((2 : ℕ) : ℝ)) = 1 / 2 by norm_num]
    ring
  rw [hp0_raw, hcomm_eq]
  simp only [PiLp.smul_apply, PiLp.sub_apply, smul_eq_mul]
  rw [hrow0 θ₂ hp2 B₁ 0, hrow0 θ hp0 B₁ 0, hrow0 θ₁ hp1 B₂ 0, hrow0 θ hp0 B₂ 0,
    hrow0 θ₂ hp2 B₁ 1, hrow0 θ hp0 B₁ 1, hrow0 θ₁ hp1 B₂ 1, hrow0 θ hp0 B₂ 1,
    hact.1, hact.2, show witness2X 3 0 = 21 / 5 from rfl, hx0_val]
  have h2_0 := (hdiff_row θ₂ hp2).1
  have h0_0 := (hdiff_row θ hp0).1
  have h1_3 := (hdiff_row θ₁ hp1).2
  have h0_3 := (hdiff_row θ hp0).2
  have hgoal :
      (η * ((Matrix.mulVec (Matrix.transpose (θ₂ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ₂ (witness2X 0)) (witness2Y 0)) 0 * (21 / 5) -
        Matrix.mulVec (Matrix.transpose (θ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 0)) (witness2Y 0)) 0 * (21 / 5)) -
        (Matrix.mulVec (Matrix.transpose (θ₁ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ₁ (witness2X 3)) (witness2Y 3)) 0 * (21 / 5) -
        Matrix.mulVec (Matrix.transpose (θ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 3)) (witness2Y 3)) 0 * (21 / 5))) -
      η * ((Matrix.mulVec (Matrix.transpose (θ₂ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ₂ (witness2X 0)) (witness2Y 0)) 1 * (21 / 5) -
        Matrix.mulVec (Matrix.transpose (θ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 0)) (witness2Y 0)) 1 * (21 / 5)) -
        (Matrix.mulVec (Matrix.transpose (θ₁ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ₁ (witness2X 3)) (witness2Y 3)) 1 * (21 / 5) -
        Matrix.mulVec (Matrix.transpose (θ 1).W)
          (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 3)) (witness2Y 3)) 1 * (21 / 5)))) / 2 =
      (η * (21 / 5) / 2) * (((pr θ₂ 0 - 1) * ΔW θ₂ 0 + pr θ₂ 1 * ΔW θ₂ 1 + pr θ₂ 2 * ΔW θ₂ 2) -
        ((pr θ 0 - 1) * ΔW θ 0 + pr θ 1 * ΔW θ 1 + pr θ 2 * ΔW θ 2) -
        ((pr θ₁ 0 * ΔW θ₁ 0 + pr θ₁ 1 * ΔW θ₁ 1 + (pr θ₁ 2 - 1) * ΔW θ₁ 2) -
        (pr θ 0 * ΔW θ 0 + pr θ 1 * ΔW θ 1 + (pr θ 2 - 1) * ΔW θ 2))) := by
    rw [← h2_0, ← h0_0, ← h1_3, ← h0_3]
    ring
  exact hgoal.trans (by ring)

set_option maxHeartbeats 1200000 in
private lemma witness2_comm_perp_p0_bounds
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3) :
    let p0 := (vanillaCommPerp witness2Setting
      (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) 0 θ B₁ B₂ 0 0) 0
    let η := witness2Setting.opt.η
    (-455 / 10 ^ 6 : ℝ) * η ^ 2 ≤ p0 ∧ p0 ≤ (-441 / 10 ^ 6 : ℝ) * η ^ 2 := by
  intro p0 η
  have hη_pos : 0 < η := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  have hcoord := witness2Param_coord_abs_le hsub
  have hw0_0 := abs_le.mp (hcoord ⟨0, Sum.inl (0, 0)⟩)
  have hw0_1 := abs_le.mp (hcoord ⟨0, Sum.inl (1, 0)⟩)
  have hb0_0 := abs_le.mp (hcoord ⟨0, Sum.inr 0⟩)
  have hb0_1 := abs_le.mp (hcoord ⟨0, Sum.inr 1⟩)
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  have hw1_20 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 0)⟩)
  have hw1_21 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 1)⟩)
  change -(1 / 10 ^ 18) ≤ (θ 0).W 0 0 - 3 / 10 ^ 9 ∧ (θ 0).W 0 0 - 3 / 10 ^ 9 ≤ 1 / 10 ^ 18 at hw0_0
  change -(1 / 10 ^ 18) ≤ (θ 0).W 1 0 - 1 / 10 ^ 9 ∧ (θ 0).W 1 0 - 1 / 10 ^ 9 ≤ 1 / 10 ^ 18 at hw0_1
  change -(1 / 10 ^ 18) ≤ (θ 0).b 0 - 3 / 10 ∧ (θ 0).b 0 - 3 / 10 ≤ 1 / 10 ^ 18 at hb0_0
  change -(1 / 10 ^ 18) ≤ (θ 0).b 1 - 3 / 10 ∧ (θ 0).b 1 - 3 / 10 ≤ 1 / 10 ^ 18 at hb0_1
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 18 at hw1_00
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 1 - 1 ∧ (θ 1).W 0 1 - 1 ≤ 1 / 10 ^ 18 at hw1_01
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 0 - 1 / 20 ∧ (θ 1).W 1 0 - 1 / 20 ≤ 1 / 10 ^ 18 at hw1_10
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 1 - (-(1 / 20)) ∧ (θ 1).W 1 1 - (-(1 / 20)) ≤ 1 / 10 ^ 18 at hw1_11
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ∧
    (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ≤ 1 / 10 ^ 18 at hw1_20
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 1 - 129 / 125 ∧ (θ 1).W 2 1 - 129 / 125 ≤ 1 / 10 ^ 18 at hw1_21
  set θ₁ := vanillaCESGDStep witness2Setting B₁ θ
  set θ₂ := vanillaCESGDStep witness2Setting B₂ θ
  have hball0 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 :=
    hsub.trans (by norm_num)
  have hball1 : ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000 :=
    witness2_step_stays_in_larger_ball θ B₁ hball0
  have hball2 : ‖vanillaParamsToEuclid θ₂ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000 :=
    witness2_step_stays_in_larger_ball θ B₂ hball0
  have hp0 := witness2_ball_bounds θ (hball0.trans (by norm_num))
  have hp1 := witness2_ball_bounds θ₁ hball1
  have hp2 := witness2_ball_bounds θ₂ hball2
  let ΔW : VanillaParams witness2Setting.model → Fin 3 → ℝ := fun ϑ c =>
    (ϑ 1).W c 0 - (ϑ 1).W c 1
  let pr : VanillaParams witness2Setting.model → Fin 3 → ℝ := fun ϑ c =>
    vanillaSoftmax (vanillaLogits witness2Setting.model ϑ (witness2X 0)) c
  have hx0_val : witness2X 0 0 = 21 / 5 := rfl
  have hp0_eq := witness2_comm_perp_p0_eq θ B₁ B₂ hp0 hp1 hp2 hact
  have hz_th : ∀ j : Fin 2, |witness2Z0 θ j 0 - 3 / 10| ≤ 1 / 10 ^ 7 := fun j => by
    dsimp [witness2Z0]; rw [hx0_val]
    rcases witness_fin2_cases j with rfl | rfl <;>
    · rw [abs_le]; constructor <;> linarith [hw0_0.1, hw0_0.2, hw0_1.1, hw0_1.2, hb0_0.1, hb0_0.2, hb0_1.1, hb0_1.2]
  have hz_diff : |witness2Z0 θ 0 0 - witness2Z0 θ 1 0| ≤ 1 / 10 ^ 8 := by
    dsimp [witness2Z0]; rw [hx0_val]
    rw [abs_le]; constructor <;> linarith [hw0_0.1, hw0_0.2, hw0_1.1, hw0_1.2, hb0_0.1, hb0_0.2, hb0_1.1, hb0_1.2]
  have hΔW_step : ∀ (B : Fin 1 → Fin 4) (hB : B 0 = 0 ∨ B 0 = 3) (c : Fin 3),
      |ΔW (vanillaCESGDStep witness2Setting B θ) c - ΔW θ c| ≤ (1 / 10 ^ 8 : ℝ) * η := by
    intro B hB c
    have hg := hp0.hg_eq (B 0)
    have hstep_c : ∀ j : Fin 2, (vanillaCESGDStep witness2Setting B θ 1).W c j =
        (θ 1).W c j - η * (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
          (witness2Y (B 0)) c * witness2Z0 θ j (B 0)) := fun j => by
      change (θ 1).W c j - η * (vanillaMiniBatchCEGrad witness2Setting B θ 1).W c j = _
      rw [witness2_mb_1W B θ c j, hg.2.1 c j]
    have hBx : witness2X (B 0) 0 = 21 / 5 := by
      rcases hB with h | h <;> rw [h] <;> rfl
    have hzB_diff : witness2Z0 θ 0 (B 0) - witness2Z0 θ 1 (B 0) =
        witness2Z0 θ 0 0 - witness2Z0 θ 1 0 := by
      dsimp [witness2Z0]; rw [hBx, hx0_val]
    dsimp [ΔW]
    rw [hstep_c 0, hstep_c 1]
    have hsub_eq :
        ((θ 1).W c 0 - η * (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0)) c * witness2Z0 θ 0 (B 0)) -
          ((θ 1).W c 1 - η * (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0)) c * witness2Z0 θ 1 (B 0)))) -
        ((θ 1).W c 0 - (θ 1).W c 1) =
        -(η * (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0)) c * (witness2Z0 θ 0 0 - witness2Z0 θ 1 0))) := by
      rw [← hzB_diff]; ring
    rw [hsub_eq, abs_neg, abs_mul, abs_of_pos hη_pos]
    have hd_abs := vanillaCELogitGrad_abs_le_one
      (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0)) c
    have hprod := witness_abs_mul_le hd_abs hz_diff (by norm_num)
    rw [mul_comm η _]
    exact mul_le_mul_of_nonneg_right (hprod.trans (by norm_num)) hη_pos.le
  have hΔW2_0 : |ΔW θ₂ 0| ≤ 1 / 10 ^ 9 := by
    have h0 : |ΔW θ 0| ≤ 2 / 10 ^ 18 := by
      dsimp [ΔW]; rw [abs_le]; constructor <;> linarith [hw1_00.1, hw1_00.2, hw1_01.1, hw1_01.2]
    have hs := hΔW_step B₂ (Or.inr hact.2) 0
    calc |ΔW θ₂ 0| = |(ΔW θ₂ 0 - ΔW θ 0) + ΔW θ 0| := by ring_nf
      _ ≤ |ΔW θ₂ 0 - ΔW θ 0| + |ΔW θ 0| := abs_add_le _ _
      _ ≤ (1 / 10 ^ 8 : ℝ) * η + 2 / 10 ^ 18 := add_le_add hs h0
      _ ≤ 1 / 10 ^ 9 := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  have hΔW2_2 : |ΔW θ₂ 2| ≤ 1 / 10 ^ 12 := by
    have h0 : |ΔW θ 2| ≤ 2 / 10 ^ 13 := by
      dsimp [ΔW]; rw [abs_le]; constructor <;> linarith [hw1_20.1, hw1_20.2, hw1_21.1, hw1_21.2]
    have hs := hΔW_step B₂ (Or.inr hact.2) 2
    calc |ΔW θ₂ 2| = |(ΔW θ₂ 2 - ΔW θ 2) + ΔW θ 2| := by ring_nf
      _ ≤ |ΔW θ₂ 2 - ΔW θ 2| + |ΔW θ 2| := abs_add_le _ _
      _ ≤ (1 / 10 ^ 8 : ℝ) * η + 2 / 10 ^ 13 := add_le_add hs h0
      _ ≤ 1 / 10 ^ 12 := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  have hΔW2_1 : |ΔW θ₂ 1 - 1 / 10| ≤ 1 / 10 ^ 9 := by
    have h0 : |ΔW θ 1 - 1 / 10| ≤ 2 / 10 ^ 18 := by
      dsimp [ΔW]; rw [abs_le]; constructor <;> linarith [hw1_10.1, hw1_10.2, hw1_11.1, hw1_11.2]
    have hs := hΔW_step B₂ (Or.inr hact.2) 1
    calc |ΔW θ₂ 1 - 1 / 10| = |(ΔW θ₂ 1 - ΔW θ 1) + (ΔW θ 1 - 1 / 10)| := by ring_nf
      _ ≤ |ΔW θ₂ 1 - ΔW θ 1| + |ΔW θ 1 - 1 / 10| := abs_add_le _ _
      _ ≤ (1 / 10 ^ 8 : ℝ) * η + 2 / 10 ^ 18 := add_le_add hs h0
      _ ≤ 1 / 10 ^ 9 := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  have hpr_bd : ∀ (ϑ : VanillaParams witness2Setting.model) (c : Fin 3), 0 ≤ pr ϑ c ∧ pr ϑ c ≤ 1 := fun ϑ c => by
    have h := (vanillaCELoss_properties (vanillaLogits witness2Setting.model ϑ (witness2X 0)) 0).2.1
    exact ⟨(h.1 c).le, h.2 ▸ Finset.single_le_sum (fun i _ => (h.1 i).le) (Finset.mem_univ c)⟩
  have hzz_th : witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1 ∈
      Set.Icc (11799 / 10000 : ℝ) (11801 / 10000) := by
    have hsq_bd : ∀ j : Fin 2,
        (3 / 10 - 1 / 10 ^ 7 : ℝ) ^ 2 ≤ witness2Z0 θ j 0 ^ 2 ∧
        witness2Z0 θ j 0 ^ 2 ≤ (3 / 10 + 1 / 10 ^ 7 : ℝ) ^ 2 := fun j => by
      have hz := abs_le.mp (hz_th j)
      have hlo : (3 / 10 - 1 / 10 ^ 7 : ℝ) ≤ witness2Z0 θ j 0 := by linarith [hz.1]
      have hhi : witness2Z0 θ j 0 ≤ (3 / 10 + 1 / 10 ^ 7 : ℝ) := by linarith [hz.2]
      exact ⟨pow_le_pow_left₀ (by norm_num) hlo 2,
        pow_le_pow_left₀ (by linarith [hlo]) hhi 2⟩
    have hnum_lo : (11799 / 10000 : ℝ) ≤ 2 * (3 / 10 - 1 / 10 ^ 7 : ℝ) ^ 2 + 1 := by norm_num
    have hnum_hi : 2 * (3 / 10 + 1 / 10 ^ 7 : ℝ) ^ 2 + 1 ≤ (11801 / 10000 : ℝ) := by norm_num
    exact ⟨by linarith [(hsq_bd 0).1, (hsq_bd 1).1, hnum_lo],
      by linarith [(hsq_bd 0).2, (hsq_bd 1).2, hnum_hi]⟩
  obtain ⟨hdp0_bd, hdp1_bd, hdp2_bd⟩ :=
    witness2_softmax_diff_bounds θ B₁ B₂ hsub hact hp0 hp1 hp2 hz_th hzz_th
  have hmain_term :
      (-2161 / 10 ^ 7 : ℝ) * η ≤ (pr θ₂ 1 - pr θ₁ 1) * ΔW θ₂ 1 ∧
      (pr θ₂ 1 - pr θ₁ 1) * ΔW θ₂ 1 ≤ (-2109 / 10 ^ 7 : ℝ) * η := by
    have hdw := abs_le.mp hΔW2_1
    constructor
    · have hpos : (-(pr θ₂ 1 - pr θ₁ 1)) * ΔW θ₂ 1 ≤ (216 / 10 ^ 5 * η) * (1 / 10 + 1 / 10 ^ 9) :=
        mul_le_mul (show -(pr θ₂ 1 - pr θ₁ 1) ≤ 216 / 10 ^ 5 * η by linarith [hdp1_bd.1])
          (show ΔW θ₂ 1 ≤ 1 / 10 + 1 / 10 ^ 9 by linarith [hdw.2])
          (show (0 : ℝ) ≤ ΔW θ₂ 1 by linarith [hdw.1]) (by positivity)
      linarith [hpos]
    · have hpos : (211 / 10 ^ 5 * η) * (1 / 10 - 1 / 10 ^ 9) ≤ (-(pr θ₂ 1 - pr θ₁ 1)) * ΔW θ₂ 1 :=
        mul_le_mul (show 211 / 10 ^ 5 * η ≤ -(pr θ₂ 1 - pr θ₁ 1) by linarith [hdp1_bd.2])
          (show 1 / 10 - 1 / 10 ^ 9 ≤ ΔW θ₂ 1 by linarith [hdw.1])
          (by norm_num) (by linarith [hdp1_bd.2, hη_pos])
      linarith [hpos]
  have herr_terms :
      |((pr θ₂ 0 - pr θ₁ 0) * ΔW θ₂ 0 + (pr θ₂ 2 - pr θ₁ 2) * ΔW θ₂ 2) +
        ((pr θ₁ 0 - pr θ 0) * (ΔW θ₂ 0 - ΔW θ₁ 0) +
          (pr θ₁ 1 - pr θ 1) * (ΔW θ₂ 1 - ΔW θ₁ 1) +
          (pr θ₁ 2 - pr θ 2) * (ΔW θ₂ 2 - ΔW θ₁ 2)) +
        ((pr θ 0 - 1) * (ΔW θ₂ 0 - ΔW θ 0) - pr θ 0 * (ΔW θ₁ 0 - ΔW θ 0) +
          pr θ 1 * ((ΔW θ₂ 1 - ΔW θ 1) - (ΔW θ₁ 1 - ΔW θ 1)) +
          pr θ 2 * (ΔW θ₂ 2 - ΔW θ 2) - (pr θ 2 - 1) * (ΔW θ₁ 2 - ΔW θ 2))| ≤
        (2 / 10 ^ 7 : ℝ) * η := by
    have hp_diff1 : ∀ ϑ ϑ' : VanillaParams witness2Setting.model, ∀ c : Fin 3, |pr ϑ c - pr ϑ' c| ≤ 1 := by
      intro ϑ ϑ' c
      have h1 := hpr_bd ϑ c; have h2 := hpr_bd ϑ' c
      rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
    have hp_m1 : ∀ ϑ : VanillaParams witness2Setting.model, ∀ c : Fin 3, |pr ϑ c - 1| ≤ 1 := by
      intro ϑ c; have h := hpr_bd ϑ c; rw [abs_le]; constructor <;> linarith [h.1, h.2]
    have hp_abs : ∀ ϑ : VanillaParams witness2Setting.model, ∀ c : Fin 3, |pr ϑ c| ≤ 1 := by
      intro ϑ c; have h := hpr_bd ϑ c; rw [abs_le]; constructor <;> linarith [h.1, h.2]
    have hdW_step1 : ∀ c : Fin 3, |ΔW θ₁ c - ΔW θ c| ≤ (1 / 10 ^ 8 : ℝ) * η :=
      fun c => hΔW_step B₁ (Or.inl hact.1) c
    have hdW_step2 : ∀ c : Fin 3, |ΔW θ₂ c - ΔW θ c| ≤ (1 / 10 ^ 8 : ℝ) * η :=
      fun c => hΔW_step B₂ (Or.inr hact.2) c
    have hdW_diff12 : ∀ c : Fin 3, |ΔW θ₂ c - ΔW θ₁ c| ≤ (2 / 10 ^ 8 : ℝ) * η := fun c => by
      rw [show ΔW θ₂ c - ΔW θ₁ c = (ΔW θ₂ c - ΔW θ c) - (ΔW θ₁ c - ΔW θ c) by ring]
      exact (abs_sub _ _).trans (by linarith [hdW_step2 c, hdW_step1 c])
    have ht0 : |(pr θ₂ 0 - pr θ₁ 0) * ΔW θ₂ 0| ≤ (1 / 10 ^ 8 : ℝ) * η :=
      (witness_abs_mul_le hdp0_bd hΔW2_0 (by positivity)).trans (by linarith [hη_pos])
    have ht2 : |(pr θ₂ 2 - pr θ₁ 2) * ΔW θ₂ 2| ≤ (1 / 10 ^ 8 : ℝ) * η :=
      (witness_abs_mul_le hdp2_bd hΔW2_2 (by positivity)).trans (by linarith [hη_pos])
    have hs0 := (witness_abs_mul_le (hp_diff1 θ₁ θ 0) (hdW_diff12 0) (by norm_num)).trans_eq (one_mul _)
    have hs1 := (witness_abs_mul_le (hp_diff1 θ₁ θ 1) (hdW_diff12 1) (by norm_num)).trans_eq (one_mul _)
    have hs2 := (witness_abs_mul_le (hp_diff1 θ₁ θ 2) (hdW_diff12 2) (by norm_num)).trans_eq (one_mul _)
    have hr0a := (witness_abs_mul_le (hp_m1 θ 0) (hdW_step2 0) (by norm_num)).trans_eq (one_mul _)
    have hr0b := (witness_abs_mul_le (hp_abs θ 0) (hdW_step1 0) (by norm_num)).trans_eq (one_mul _)
    have hr1 := (witness_abs_mul_le (hp_abs θ 1) (hdW_diff12 1) (by norm_num)).trans_eq (one_mul _)
    have hr2a := (witness_abs_mul_le (hp_abs θ 2) (hdW_step2 2) (by norm_num)).trans_eq (one_mul _)
    have hr2b := (witness_abs_mul_le (hp_m1 θ 2) (hdW_step1 2) (by norm_num)).trans_eq (one_mul _)
    have hdiff_rw : (ΔW θ₂ 1 - ΔW θ 1) - (ΔW θ₁ 1 - ΔW θ 1) = ΔW θ₂ 1 - ΔW θ₁ 1 := by ring
    rw [hdiff_rw]
    have hbA : |(pr θ₂ 0 - pr θ₁ 0) * ΔW θ₂ 0 + (pr θ₂ 2 - pr θ₁ 2) * ΔW θ₂ 2| ≤ (2 / 10 ^ 8 : ℝ) * η :=
      (abs_add_le _ _).trans ((add_le_add ht0 ht2).trans_eq (by ring))
    have hbB : |(pr θ₁ 0 - pr θ 0) * (ΔW θ₂ 0 - ΔW θ₁ 0) +
        (pr θ₁ 1 - pr θ 1) * (ΔW θ₂ 1 - ΔW θ₁ 1) +
        (pr θ₁ 2 - pr θ 2) * (ΔW θ₂ 2 - ΔW θ₁ 2)| ≤ (6 / 10 ^ 8 : ℝ) * η :=
      (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add hs0 hs1)) hs2) |>.trans_eq (by ring)
    have hbC : |(pr θ 0 - 1) * (ΔW θ₂ 0 - ΔW θ 0) - pr θ 0 * (ΔW θ₁ 0 - ΔW θ 0) +
        pr θ 1 * (ΔW θ₂ 1 - ΔW θ₁ 1) +
        pr θ 2 * (ΔW θ₂ 2 - ΔW θ 2) - (pr θ 2 - 1) * (ΔW θ₁ 2 - ΔW θ 2)| ≤ (6 / 10 ^ 8 : ℝ) * η := by
      have h1 := (abs_sub _ _).trans (add_le_add hr0a hr0b)
      have h2 := (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add h1 hr1)) hr2a)
      exact ((abs_sub _ _).trans (add_le_add h2 hr2b)).trans_eq (by ring)
    exact ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add hbA hbB)) hbC)).trans
      (by linarith [hη_pos])
  have herr' := abs_le.mp herr_terms
  have hbig_bd :
      (-2163 / 10 ^ 7 : ℝ) * η ≤
        (((pr θ₂ 0 - pr θ₁ 0) * ΔW θ₂ 0 + (pr θ₂ 1 - pr θ₁ 1) * ΔW θ₂ 1 +
            (pr θ₂ 2 - pr θ₁ 2) * ΔW θ₂ 2) +
          ((pr θ₁ 0 - pr θ 0) * (ΔW θ₂ 0 - ΔW θ₁ 0) +
            (pr θ₁ 1 - pr θ 1) * (ΔW θ₂ 1 - ΔW θ₁ 1) +
            (pr θ₁ 2 - pr θ 2) * (ΔW θ₂ 2 - ΔW θ₁ 2)) +
          ((pr θ 0 - 1) * (ΔW θ₂ 0 - ΔW θ 0) - pr θ 0 * (ΔW θ₁ 0 - ΔW θ 0) +
            pr θ 1 * ((ΔW θ₂ 1 - ΔW θ 1) - (ΔW θ₁ 1 - ΔW θ 1)) +
            pr θ 2 * (ΔW θ₂ 2 - ΔW θ 2) - (pr θ 2 - 1) * (ΔW θ₁ 2 - ΔW θ 2))) ∧
        (((pr θ₂ 0 - pr θ₁ 0) * ΔW θ₂ 0 + (pr θ₂ 1 - pr θ₁ 1) * ΔW θ₂ 1 +
            (pr θ₂ 2 - pr θ₁ 2) * ΔW θ₂ 2) +
          ((pr θ₁ 0 - pr θ 0) * (ΔW θ₂ 0 - ΔW θ₁ 0) +
            (pr θ₁ 1 - pr θ 1) * (ΔW θ₂ 1 - ΔW θ₁ 1) +
            (pr θ₁ 2 - pr θ 2) * (ΔW θ₂ 2 - ΔW θ₁ 2)) +
          ((pr θ 0 - 1) * (ΔW θ₂ 0 - ΔW θ 0) - pr θ 0 * (ΔW θ₁ 0 - ΔW θ 0) +
            pr θ 1 * ((ΔW θ₂ 1 - ΔW θ 1) - (ΔW θ₁ 1 - ΔW θ 1)) +
            pr θ 2 * (ΔW θ₂ 2 - ΔW θ 2) - (pr θ 2 - 1) * (ΔW θ₁ 2 - ΔW θ 2))) ≤
          (-2107 / 10 ^ 7 : ℝ) * η := by
    constructor <;> linarith [hmain_term.1, hmain_term.2, herr'.1, herr'.2]
  dsimp only [p0]
  rw [hp0_eq]
  have hcoef_eq : witness2Setting.opt.η * (21 / 5 : ℝ) / 2 = 21 / 10 * η := by dsimp [η]; ring
  rw [hcoef_eq]
  have hη2_nonneg : (0 : ℝ) ≤ η ^ 2 := sq_nonneg η
  constructor
  · have h1 := mul_le_mul_of_nonneg_left hbig_bd.1 (by linarith [hη_pos] : (0 : ℝ) ≤ 21 / 10 * η)
    have h2 : (-455 / 10 ^ 6 : ℝ) * η ^ 2 ≤ 21 / 10 * η * ((-2163 / 10 ^ 7 : ℝ) * η) := by
      have : 21 / 10 * η * ((-2163 / 10 ^ 7 : ℝ) * η) - (-455 / 10 ^ 6 : ℝ) * η ^ 2 =
          (77 / 10 ^ 8 : ℝ) * η ^ 2 := by ring
      linarith [mul_nonneg (by norm_num : (0 : ℝ) ≤ 77 / 10 ^ 8) hη2_nonneg]
    exact h2.trans h1
  · have h1 := mul_le_mul_of_nonneg_left hbig_bd.2 (by linarith [hη_pos] : (0 : ℝ) ≤ 21 / 10 * η)
    have h2 : 21 / 10 * η * ((-2107 / 10 ^ 7 : ℝ) * η) ≤ (-441 / 10 ^ 6 : ℝ) * η ^ 2 := by
      have : (-441 / 10 ^ 6 : ℝ) * η ^ 2 - 21 / 10 * η * ((-2107 / 10 ^ 7 : ℝ) * η) =
          (147 / 10 ^ 8 : ℝ) * η ^ 2 := by ring
      linarith [mul_nonneg (by norm_num : (0 : ℝ) ≤ 147 / 10 ^ 8) hη2_nonneg]
    exact h1.trans h2

lemma witness2_comm_perp_bounds
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3) :
    let a := vanillaCCAlloc witness2Setting witness2Layout 0 θ 0
    let p0 := (vanillaCommPerp witness2Setting
      (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) 0 θ B₁ B₂ 0 0) 0
    let η := witness2Setting.opt.η
    (207 / 10 ^ 17 : ℝ) ≤ a 0 - 1 / 2 ∧ a 0 - 1 / 2 ≤ (209 / 10 ^ 17 : ℝ) ∧
    (-455 / 10 ^ 6 : ℝ) * η ^ 2 ≤ p0 ∧ p0 ≤ (-441 / 10 ^ 6 : ℝ) * η ^ 2 :=
  ⟨(witness2_ccAlloc_bounds θ hsub).1, (witness2_ccAlloc_bounds θ hsub).2,
    (witness2_comm_perp_p0_bounds θ B₁ B₂ hsub hact).1,
    (witness2_comm_perp_p0_bounds θ B₁ B₂ hsub hact).2⟩

end
end
end Paper.CoherentFitting
