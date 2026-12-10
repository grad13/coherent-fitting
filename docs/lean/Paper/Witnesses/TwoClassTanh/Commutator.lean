module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.CommutatorTerms
public import Paper.Witnesses.TwoClassTanh.CommutatorDfTerm
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Commutator — `.tanh` Normal-Projected Commutator Bounds

Proves `tanh_comm_perp_bounds` (`a 0 - 1/2 ∈ [206/10^21, 210/10^21]` and
`p0 ∈ [330/10^9 * η^2, 520/10^9 * η^2]`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma tanh_comm_perp_p0_bounds
    (θ : VanillaParams tanhSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let p0 := (vanillaCommPerp tanhSetting
      (tanhLayout.layer0CopyIdx tanhLayout_ℓ0) 0 θ B₁ B₂ 0 0) 0
    let η := tanhSetting.opt.η
    (330 / 10 ^ 9 : ℝ) * η ^ 2 ≤ p0 ∧ p0 ≤ (520 / 10 ^ 9 : ℝ) * η ^ 2 := by
  intro p0 η
  have hη_pos : 0 < η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  set θ₁ := vanillaCESGDStep tanhSetting B₁ θ
  set θ₂ := vanillaCESGDStep tanhSetting B₂ θ
  have hball0 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 :=
    hsub.trans (by norm_num)
  have hp0 := tanh_ball_bounds θ (hball0.trans (by norm_num))
  have hp1 := tanh_ball_bounds θ₁ (tanh_step_stays_in_larger_ball θ B₁ hball0)
  have hp2 := tanh_ball_bounds θ₂ (tanh_step_stays_in_larger_ball θ B₂ hball0)
  have hcomm_eq :
      sgdComm (vanillaEuclidMiniBatchCEGrad tanhSetting B₁)
        (vanillaEuclidMiniBatchCEGrad tanhSetting B₂) η (vanillaParamsToEuclid θ) =
      η • ((vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ₂) -
          vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)) -
        (vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ₁) -
          vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ))) := by
    have hθ1_eu :
        vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ) =
          vanillaParamsToEuclid θ₁ := by ext ⟨i, idx⟩; cases idx <;> rfl
    have hθ2_eu :
        vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ) =
          vanillaParamsToEuclid θ₂ := by ext ⟨i, idx⟩; cases idx <;> rfl
    rw [Paper.Math.DynamicEoS.sgdComm_eq_eta_sub_diff, hθ1_eu, hθ2_eu, ← smul_sub]
  have hrow : ∀ (ϑ : VanillaParams tanhSetting.model) (hϑ : TanhBallBounds ϑ)
      (B : Fin 1 → Fin 2) (j : Fin 2),
      vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid ϑ) ⟨0, Sum.inl (j, 0)⟩ =
        -(tanhQ ϑ (B 0)) * tanhReadoutDiff ϑ j * tanhS0 ϑ j (B 0) * tanhX (B 0) 0 := by
    intro ϑ hϑ B j
    rw [tanh_euclid_mb_0W B ϑ j]
    exact hϑ.hg0_W (B 0) j
  have hp0_eq :
      p0 = (η / 2 : ℝ) *
        ((-tanhX 0 0 * (tanhQ θ₂ 0 - tanhQ θ 0) * tanhDf θ₂ 0 +
            tanhX 1 0 * (tanhQ θ₁ 1 - tanhQ θ 1) * tanhDf θ₁ 1) +
         (-tanhX 0 0 * tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0) +
            tanhX 1 0 * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1))) := by
    have hraw : ∀ j : Fin 2,
        (euclidLayerRowSlice tanhSetting.model 0
          (tanhLayout.layer0CopyIdx (fun _ => rfl) 0 0 j)
          (sgdComm (vanillaEuclidMiniBatchCEGrad tanhSetting B₁)
            (vanillaEuclidMiniBatchCEGrad tanhSetting B₂) η (vanillaParamsToEuclid θ))) 0 =
        (sgdComm (vanillaEuclidMiniBatchCEGrad tanhSetting B₁)
          (vanillaEuclidMiniBatchCEGrad tanhSetting B₂) η (vanillaParamsToEuclid θ))
          ⟨0, Sum.inl (j, 0)⟩ := fun _ => rfl
    have hp0_raw :
        p0 = ((sgdComm (vanillaEuclidMiniBatchCEGrad tanhSetting B₁)
            (vanillaEuclidMiniBatchCEGrad tanhSetting B₂) η (vanillaParamsToEuclid θ))
            ⟨0, Sum.inl (0, 0)⟩ -
          (sgdComm (vanillaEuclidMiniBatchCEGrad tanhSetting B₁)
            (vanillaEuclidMiniBatchCEGrad tanhSetting B₂) η (vanillaParamsToEuclid θ))
            ⟨0, Sum.inl (1, 0)⟩) / 2 := by
      dsimp only [p0, vanillaCommPerp]
      erw [Fin.sum_univ_two, PiLp.sub_apply, PiLp.smul_apply, PiLp.add_apply]
      simp only [smul_eq_mul]
      erw [hraw 0, hraw 1]
      rw [show (1 / ((2 : ℕ) : ℝ)) = 1 / 2 by norm_num]
      ring
    rw [hp0_raw, hcomm_eq]
    simp only [PiLp.smul_apply, PiLp.sub_apply, smul_eq_mul]
    rw [hrow θ₂ hp2 B₁ 0, hrow θ hp0 B₁ 0, hrow θ₁ hp1 B₂ 0, hrow θ hp0 B₂ 0,
      hrow θ₂ hp2 B₁ 1, hrow θ hp0 B₁ 1, hrow θ₁ hp1 B₂ 1, hrow θ hp0 B₂ 1, hact.1, hact.2]
    dsimp [tanhDf]
    ring
  have htq := tanh_term_q_bounds θ B₁ B₂ hsub hact
  have htDf := tanh_term_Df_bounds θ B₁ B₂ hsub hact
  dsimp only [θ₁, θ₂, η] at htq htDf
  rw [hp0_eq]
  have hsum_lo : (660 / 10 ^ 9 : ℝ) * η ≤
      (-tanhX 0 0 * (tanhQ θ₂ 0 - tanhQ θ 0) * tanhDf θ₂ 0 +
          tanhX 1 0 * (tanhQ θ₁ 1 - tanhQ θ 1) * tanhDf θ₁ 1) +
        (-tanhX 0 0 * tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0) +
          tanhX 1 0 * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1)) := by
    linarith [htq.1, htDf.1]
  have hsum_hi :
      (-tanhX 0 0 * (tanhQ θ₂ 0 - tanhQ θ 0) * tanhDf θ₂ 0 +
          tanhX 1 0 * (tanhQ θ₁ 1 - tanhQ θ 1) * tanhDf θ₁ 1) +
        (-tanhX 0 0 * tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0) +
          tanhX 1 0 * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1)) ≤
      (1040 / 10 ^ 9 : ℝ) * η := by
    linarith [htq.2, htDf.2]
  constructor
  · exact (mul_le_mul_of_nonneg_left hsum_lo (by linarith [hη_pos] : (0 : ℝ) ≤ η / 2)).trans_eq' (by ring)
  · exact (mul_le_mul_of_nonneg_left hsum_hi (by linarith [hη_pos] : (0 : ℝ) ≤ η / 2)).trans_eq (by ring)

lemma tanh_comm_perp_bounds
    (θ : VanillaParams tanhSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let a := vanillaCCAlloc tanhSetting tanhLayout 0 θ 0
    let p0 := (vanillaCommPerp tanhSetting
      (tanhLayout.layer0CopyIdx tanhLayout_ℓ0) 0 θ B₁ B₂ 0 0) 0
    let η := tanhSetting.opt.η
    (206 / 10 ^ 21 : ℝ) ≤ a 0 - 1 / 2 ∧ a 0 - 1 / 2 ≤ (210 / 10 ^ 21 : ℝ) ∧
    (330 / 10 ^ 9 : ℝ) * η ^ 2 ≤ p0 ∧ p0 ≤ (520 / 10 ^ 9 : ℝ) * η ^ 2 := by
  have ha := tanh_ccAlloc_bounds θ hsub
  have hp := tanh_comm_perp_p0_bounds θ B₁ B₂ hsub hact
  exact ⟨ha.1, ha.2, hp.1, hp.2⟩

end
end
end Paper.CoherentFitting
