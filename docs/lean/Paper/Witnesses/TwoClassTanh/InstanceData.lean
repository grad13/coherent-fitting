module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.LipAndTaylor
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.InstanceData — `.tanh` Static Geometry & Assumptions A2, A1, A3

Instantiates `VanillaStageArchitecture tanhSetting 1`, `StandingAssumption2_DistinctMiniBatch`,
`StandingAssumption1_StepSize`, and `StandingAssumption3_SmallFullRankInit`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma tanh_theta0_margin_ge :
    (924233 / 1000000 : ℝ) ≤ (tanhTrueMargin tanhTheta0 0 + tanhTrueMargin tanhTheta0 1) / 2 := by
  have hp := tanh_ball_bounds tanhTheta0 (by rw [sub_self, norm_zero]; norm_num)
  rw [hp.htrue_eq 0, hp.htrue_eq 1]
  have hhref := tanh_href_bounds.1
  have hz_ge : ∀ j u : Fin 2, 1 / 2 ≤ tanhZ0 tanhTheta0 j u := fun j u => by
    fin_cases j <;> fin_cases u <;> dsimp [tanhZ0, tanhTheta0, tanhX] <;> norm_num
  have hh_ge : ∀ j u : Fin 2, tanhHref ≤ tanhH0 tanhTheta0 j u := fun j u =>
    tanh_mono (hz_ge j u)
  have hd0 : tanhReadoutDiff tanhTheta0 0 = 99 / 100 := by
    dsimp [tanhReadoutDiff, tanhTheta0]; norm_num
  have hd1 : tanhReadoutDiff tanhTheta0 1 = 101 / 100 - 1 / (12 * 10 ^ 17) := by
    dsimp [tanhReadoutDiff, tanhTheta0]; norm_num
  have hMu : ∀ u : Fin 2, (924233 / 1000000 : ℝ) ≤ tanhMargin tanhTheta0 u := fun u => by
    dsimp [tanhMargin]
    have hb0 : (tanhTheta0 1).b 0 - (tanhTheta0 1).b 1 = 0 := by dsimp [tanhTheta0]; norm_num
    rw [hb0, add_zero, hd0, hd1]
    have h0 := hh_ge 0 u; have h1 := hh_ge 1 u
    nlinarith only [hhref, h0, h1]
  linarith only [hMu 0, hMu 1]

/-- Concrete pure static `VanillaStageArchitecture tanhSetting 1` (`K = 1`, `k_copy = 2`, `.tanh`). -/
def tanhWitnessArch : VanillaStageArchitecture tanhSetting 1 where
  U := fun s => if s = 0 then tanhU0 else ⊤
  h_nested s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte]
    split_ifs <;> [exact le_rfl; exact le_top]
  p_blk := 1
  hp_blk := by norm_num
  k_copy := 2
  hk_copy := by decide
  d_feat := 1
  θ_ref := tanhTheta0
  R_horizon := 1 / 10 ^ 22
  hR_horizon_pos := by norm_num
  δ_tube := fun _ => 1 / 10
  hδ_tube0_pos := by norm_num
  hδ_tube_nn _ := by norm_num
  hδ_tube_mono _ := le_rfl
  ε_split := fun _ => 1 / 1000000
  hε_split_pos _ := by norm_num
  γ₀ := (tanhTrueMargin tanhTheta0 0 + tanhTrueMargin tanhTheta0 1) / 2 + 1 / 10 ^ 26
  hγ₀_pos := by linarith only [tanh_theta0_margin_ge]
  γ_mem := 0
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := ⟨fun j => ⟨j.val, j.isLt⟩, fun _ _ h => Fin.ext (Fin.mk.inj h)⟩
  b_coh := EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hb_coh_pos := by rw [witness_single_norm, abs_one]; exact zero_lt_one
  layout := tanhLayout
  hlayout_ℓ0 := tanhLayout_ℓ0
  hlayout_U_sym s v hv r j₁ j₂ := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte] at hv
    exact twoLayer_k2_hlayout_U_sym tanhSetting.model rfl rfl 0 v hv r j₁ j₂
  R_x := 2
  hR_x_nn := by norm_num
  hX_bd u := by
    have hnorm : ‖vanillaDatasetInputEuclid tanhSetting u‖ = |tanhX u 0| := by
      have hsq : ‖vanillaDatasetInputEuclid tanhSetting u‖ ^ 2 = (tanhX u 0) ^ 2 := by
        rw [witnessEuclid_norm_sq]
        change ∑ i : Fin 1, (vanillaDatasetInputEuclid tanhSetting u).ofLp i ^ 2 = (tanhX u 0) ^ 2
        rw [Fin.sum_univ_one]; rfl
      have h2 := congrArg Real.sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
      exact h2
    rw [hnorm]
    fin_cases u <;> dsimp [tanhX] <;> norm_num
  w_bar := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  u_coarse := fun _ => (0 : VanillaOutputEuclid tanhSetting)
  v₀ := fun _ => (0 : VanillaOutputEuclid tanhSetting)
  Δv := fun _ => (0 : VanillaOutputEuclid tanhSetting)
  horth_split _ := inner_zero_left _
  r_split := fun _ => 1 / 10
  hr_split_nn _ := by norm_num
  splitPair := fun _ => (0, 1)
  hsplitPair_sym s v hv c := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte] at hv
    exact twoLayer_k2_hsplitPair_sym tanhSetting.model rfl rfl v hv c
  hδ_tube_split _ := by norm_num
  cleanPool := fun _ => Finset.univ
  posClass := fun _ => 0
  negClass := fun _ => 1
  noisyPool := Finset.univ
  noisyPosClass := 1
  noisyNegClass := 0

/-- Concrete Standing Assumption (A2): distinct mini-batches `b₁ 0 ≠ b₂ 0` and holonomy scale `E₀ = 16·10^24`. -/
def tanhWitnessA2 :
    StandingAssumption2_DistinctMiniBatch tanhSetting tanhWitnessArch where
  E₀ := fun _ _ => 16 * (10 : ℝ) ^ 24
  hE₀_pos _ _ := by positivity
  ActiveHolonomyPair := fun _ B₁ B₂ => B₁ 0 = 0 ∧ B₂ 0 = 1
  b₁ := fun _ _ => 0
  b₂ := fun _ _ => 1
  hb_distinct _ h := absurd (congrFun h 0) (by decide)
  hb_active _ := ⟨rfl, rfl⟩

/-- Concrete Standing Assumption (A1): `0 < η = 10⁻³² < η_cat = 1/500`, `InSubEoSRegion := InHorizonBall`,
and Sub-EoS regularity (`L_seg = 1000`). -/
def tanhWitnessA1 :
    StandingAssumption1_StepSize tanhSetting tanhWitnessArch tanhWitnessA2 where
  η_cat := 1 / 500
  hη_pos := by dsimp [tanhSetting, tanhOpt]; norm_num
  hη_lt_cat := by dsimp [tanhSetting, tanhOpt]; norm_num
  InSubEoSRegion := fun _ θ => tanhWitnessArch.InHorizonBall θ
  lam_w := fun _ => 1
  hlam_w_pos _ := by norm_num
  hcat_subEoS _ := by norm_num
  L_seg := fun _ => 1000
  hL_seg_nn _ := by norm_num
  hcat_L_seg _ := by norm_num
  D_max := fun _ => 10 * tanhSetting.opt.η
  hhol_dom s := by
    have hEmin : (16 * (10 : ℝ) ^ 24) ≤ tanhWitnessA2.E_min s := by
      dsimp [StandingAssumption2_DistinctMiniBatch.E_min]
      refine Finset.le_inf' _ _ fun _ _ => ?_
      dsimp [tanhWitnessA2]; exact le_rfl
    have hlt :
        16 * ((2 : ℕ) : ℝ) ^ 2 * (1000 * (10 * tanhSetting.opt.η)) ^ 2 <
          (1 - 1 / ((2 : ℕ) : ℝ)) * (tanhSetting.opt.η ^ 2 * (16 * (10 : ℝ) ^ 24)) := by
      dsimp [tanhSetting, tanhOpt]; norm_num
    have hη_nn : 0 ≤ tanhSetting.opt.η ^ 2 := by positivity
    rw [show tanhWitnessArch.k_copy = 2 from rfl]
    have hmono :
        (1 - 1 / ((2 : ℕ) : ℝ)) * (tanhSetting.opt.η ^ 2 * (16 * (10 : ℝ) ^ 24)) ≤
          (1 - 1 / ((2 : ℕ) : ℝ)) * (tanhSetting.opt.η ^ 2 * tanhWitnessA2.E_min s) := by
      gcongr
    exact hlt.trans_le hmono
  C_ov := 0
  hC_ov_nn := le_rfl
  hsubEoS_disp s θ B hsub := by
    dsimp only [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hsub
    have hg_bd := (tanh_ball_bounds θ (hsub.trans (by norm_num))).hgnorm B
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right hg_bd (by dsimp [tanhSetting, tanhOpt]; norm_num)
  hsubEoS_seg_lip s θ B₁ B₂ hsub := by
    dsimp only [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hsub
    let θ' := euclidToVanillaParams
      (vanillaParamsToEuclid θ -
        tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ))
    have hθ'_eq : vanillaParamsToEuclid θ' =
        vanillaParamsToEuclid θ -
          tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hθ'_step : θ' = vanillaCESGDStep tanhSetting B₂ θ := by ext i; rfl
    have hball' : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6 := by
      rw [hθ'_step]; exact tanh_step_stays_in_larger_ball θ B₂ (hsub.trans (by norm_num))
    have hlip := tanh_grad_diff_lip θ θ' B₁ (hsub.trans (by norm_num)) hball'
    rw [hθ'_eq] at hlip
    calc ‖vanillaEuclidMiniBatchCEGrad tanhSetting B₁
            (vanillaParamsToEuclid θ -
              tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ)) -
            vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)‖
        ≤ 1000 *
            ‖(vanillaParamsToEuclid θ -
                tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ)) -
              vanillaParamsToEuclid θ‖ := hlip
      _ = 1000 * ‖tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B₂ (vanillaParamsToEuclid θ)‖ := by
          congr 1; rw [sub_sub_cancel_left, norm_neg]
  hsubEoS_dyn_eos s θ r hsub := by
    dsimp only [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hsub
    change Fin 1 at r
    obtain rfl : s = 0 := Subsingleton.elim s 0
    obtain rfl : r = 0 := Subsingleton.elim r 0
    have hτ := vanillaCCAlloc_tension_le tanhSetting tanhLayout 0 θ 0 (by
      intro h0
      have h1 : (vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0) 0 = (θ 1).W 0 0 + (θ 1).W 0 1 := by
        dsimp [vanillaStageBlockOutSum, vanillaLayerOutCol, tanhLayout, twoLayer_k2_layout]
        rw [Fin.sum_univ_two]; rfl
      have hcoord := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
      have hcoord1 := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hcoord
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
        (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hcoord1
      have hpos : (1 : ℝ) ≤ (vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0) 0 := by rw [h1]; linarith only [hcoord.1, hcoord.2, hcoord1.1, hcoord1.2]
      rw [h0] at hpos; change (1 : ℝ) ≤ 0 at hpos; linarith only [hpos])
    have hnum_le :
        (∑ j : Fin 2, ‖vanillaLayerOutCol tanhSetting.model (tanhLayout.ℓ 0).succ
            (tanhLayout.copyIdx 0 0 j) θ‖ ^ 2) /
          ‖vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0‖ ^ 2 ≤ 1 := by
      have hden_pos : 0 < ‖vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0‖ ^ 2 := by
        refine sq_pos_iff.mpr (norm_ne_zero_iff.mpr fun h0 => ?_)
        have h1 : (vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0) 0 = (θ 1).W 0 0 + (θ 1).W 0 1 := by
          dsimp [vanillaStageBlockOutSum, vanillaLayerOutCol, tanhLayout, twoLayer_k2_layout]
          rw [Fin.sum_univ_two]; rfl
        have hcoord := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
        have hcoord1 := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
        change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hcoord
        change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
          (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hcoord1
        have h0_ge : 1 ≤ (vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0) 0 := by rw [h1]; linarith only [hcoord.1, hcoord.2, hcoord1.1, hcoord1.2]
        rw [h0] at h0_ge; change (1 : ℝ) ≤ 0 at h0_ge; linarith only [h0_ge]
      rw [div_le_one hden_pos, Fin.sum_univ_two, witnessEuclid_norm_sq, witnessEuclid_norm_sq,
        witnessEuclid_norm_sq]
      change (∑ i : Fin 2, (vanillaLayerOutCol tanhSetting.model (tanhLayout.ℓ 0).succ
            (tanhLayout.copyIdx 0 0 0) θ).ofLp i ^ 2) +
          (∑ i : Fin 2, (vanillaLayerOutCol tanhSetting.model (tanhLayout.ℓ 0).succ
            (tanhLayout.copyIdx 0 0 1) θ).ofLp i ^ 2) ≤
        ∑ i : Fin 2, (vanillaStageBlockOutSum tanhSetting tanhLayout 0 θ 0).ofLp i ^ 2
      rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      dsimp only [vanillaStageBlockOutSum]
      erw [Fin.sum_univ_two, PiLp.add_apply, PiLp.add_apply]
      have hcoord00 := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
      have hcoord01 := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
      have hcoord10 := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (1, 0)⟩)
      have hcoord11 := abs_le.mp (tanhParam_coord_abs_le hsub ⟨1, Sum.inl (1, 1)⟩)
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hcoord00
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
        (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hcoord01
      change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧ (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at hcoord10
      change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧ (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at hcoord11
      change ((θ 1).W 0 0 ^ 2 + (θ 1).W 1 0 ^ 2) + ((θ 1).W 0 1 ^ 2 + (θ 1).W 1 1 ^ 2) ≤
        ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 + ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2
      nlinarith only [hcoord00.1, hcoord00.2, hcoord01.1, hcoord01.2, hcoord10.1, hcoord10.2, hcoord11.1, hcoord11.2]
    have hτ1 := hτ.trans hnum_le
    change (∑ j, vanillaCCAlloc tanhSetting tanhLayout 0 θ 0 j ^ 2) * (1 : ℝ) ≤
      2 / (1 / 10 ^ 32 : ℝ) + 0
    linarith only [hτ1]
  hsubEoS_taylor s θ r hsub := by
    dsimp only [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hsub
    change Fin 1 at r
    obtain rfl : s = 0 := Subsingleton.elim s 0
    obtain rfl : r = 0 := Subsingleton.elim r 0
    refine ⟨EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12), ?_, ?_⟩
    · dsimp only [tanhWitnessA2]
      change ‖(EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) : EuclideanSpace ℝ (Fin 1))‖ =
        Real.sqrt (16 * (10 : ℝ) ^ 24)
      rw [witness_single_norm]
      have hsq : (4 * (10 : ℝ) ^ 12) ^ 2 = 16 * (10 : ℝ) ^ 24 := by ring
      rw [← hsq, Real.sqrt_sq (by positivity), abs_of_pos (by positivity)]
    · intro B₁ B₂ hact
      dsimp only [tanhWitnessA2, tanhWitnessArch, VanillaStageArchitecture.comm_perp_of]
      have hmain := tanh_subEoS_taylor_proof θ B₁ B₂ hsub hact
      have herr_eq : ∀ j : Fin 2,
          vanillaErrTaylor tanhSetting (vanillaCCAlloc tanhSetting tanhLayout)
            (fun _ _ _ => (EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) :
              VanillaInputEuclid tanhSetting))
            (vanillaCommPerp tanhSetting (tanhLayout.layer0CopyIdx tanhLayout_ℓ0)) 0 θ B₁ B₂ 0 j =
          vanillaCommPerp tanhSetting (tanhLayout.layer0CopyIdx tanhLayout_ℓ0) 0 θ B₁ B₂ 0 j -
            (tanhSetting.opt.η ^ 2 *
              Paper.Ch1.cancellationTension (vanillaCCAlloc tanhSetting tanhLayout 0 θ 0) *
              (vanillaCCAlloc tanhSetting tanhLayout 0 θ 0 j - 1 / ((2 : ℕ) : ℝ))) •
              (EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) :
                VanillaInputEuclid tanhSetting) := fun j =>
        witness_k2_errTaylor_eq tanhSetting tanhLayout tanhLayout_ℓ0 _ θ B₁ B₂ j
      have h1 :
          Real.sqrt (∑ j : Fin 2,
            ‖vanillaCommPerp tanhSetting (tanhLayout.layer0CopyIdx tanhLayout_ℓ0) 0 θ B₁ B₂ 0 j -
              (tanhSetting.opt.η ^ 2 *
                Paper.Ch1.cancellationTension (vanillaCCAlloc tanhSetting tanhLayout 0 θ 0) *
                (vanillaCCAlloc tanhSetting tanhLayout 0 θ 0 j - 1 / ((2 : ℕ) : ℝ))) •
                (EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) :
                  VanillaInputEuclid tanhSetting)‖ ^ 2) ≤
            tanhSetting.opt.η ^ 2 *
              Paper.Ch1.cancellationTension (vanillaCCAlloc tanhSetting tanhLayout 0 θ 0) *
              Real.sqrt
                (Paper.Ch1.cancellationTension (vanillaCCAlloc tanhSetting tanhLayout 0 θ 0) -
                  1 / ((2 : ℕ) : ℝ)) *
              ((1 / 2 : ℝ) * Real.sqrt (16 * (10 : ℝ) ^ 24)) := by
        simpa only [herr_eq] using hmain
      exact h1.trans_eq (by ring)

lemma tanh_theta0_r_loc_eq :
    vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0 =
      Real.sqrt ((3 / 10 ^ 27 : ℝ) ^ 2 + (1 / 10 ^ 27 : ℝ) ^ 2) := by
  unfold vanillaWeightSubFrobNorm
  rw [Finset.sum_singleton]
  dsimp [tanhSetting, tanhModel, tanhTheta0]
  rw [Fin.sum_univ_two, Fin.sum_univ_one, Fin.sum_univ_one]
  rfl

lemma tanh_theta0_r_loc_pos :
    0 < vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0 := by
  rw [tanh_theta0_r_loc_eq]; exact Real.sqrt_pos.mpr (by norm_num)

lemma tanh_theta0_r_loc_le :
    vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0 ≤ 32 / 10 ^ 28 := by
  rw [tanh_theta0_r_loc_eq, Real.sqrt_le_iff]; constructor <;> norm_num

lemma tanh_zero_coarse_perturb (dw x : VanillaInputEuclid tanhSetting) :
    symmetricSplitCoarsePerturb .tanh (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
      (0 : VanillaOutputEuclid tanhSetting) (0 : VanillaOutputEuclid tanhSetting)
      (0 : VanillaOutputEuclid tanhSetting) dw x = 0 := by
  dsimp [symmetricSplitCoarsePerturb]; exact inner_zero_left _

lemma tanh_stageMarginObs_theta0_eq :
    tanhWitnessArch.stageMarginObs 0 tanhTheta0 =
      (tanhTrueMargin tanhTheta0 0 + tanhTrueMargin tanhTheta0 1) / 2 := by
  dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, tanhWitnessArch]
  erw [tanh_subset_margin_clean tanhTheta0]
  dsimp [symmetricSplitCoarsePerturb]
  simp only [inner_zero_left, Finset.sum_const_zero, zero_div, add_zero]

lemma tanh_stageMarginObs_theta0_ge :
    (924233 / 1000000 : ℝ) ≤ tanhWitnessArch.stageMarginObs 0 tanhTheta0 := by
  rw [tanh_stageMarginObs_theta0_eq]
  exact tanh_theta0_margin_ge

lemma tanh_m_noisy_theta0_le :
    tanhWitnessArch.m_noisy_of tanhTheta0 ≤ -(9 / 10) := by
  dsimp [VanillaStageArchitecture.m_noisy_of, tanhWitnessArch]
  erw [tanh_subset_margin_noisy tanhTheta0]
  linarith only [tanh_theta0_margin_ge]

/-- Concrete Standing Assumption (A3): small asymmetric full-rank initialization `tanhTheta0`. -/
def tanhWitnessA3 :
    StandingAssumption3_SmallFullRankInit tanhSetting tanhWitnessArch
      tanhWitnessA1 tanhTheta0 where
  r_EoS := Real.sqrt (2 / tanhSetting.opt.η)
  hr0_lt_EoS := by
    change vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0 <
      Real.sqrt (2 / tanhSetting.opt.η)
    refine lt_of_le_of_lt tanh_theta0_r_loc_le (Real.lt_sqrt_of_sq_lt ?_)
    dsimp [tanhSetting, tanhOpt]; norm_num
  hθ0_subEoS _ := by
    dsimp only [tanhWitnessA1, VanillaStageArchitecture.InHorizonBall, tanhWitnessArch]
    rw [sub_self, norm_zero]; norm_num
  lam_w0 := (tanhWitnessArch.r_loc tanhTheta0) ^ 2
  E0_init := (tanhWitnessArch.r_loc tanhTheta0) ^ 6
  M_unpinched := 1
  r_act := 1 / 10 ^ 26
  γ_target := 1 / 2
  γ_warm := 10
  hM_unpinched_nn := by norm_num
  hr_act_pos := by norm_num
  hγ_target_pos := by norm_num
  hγ_target_lt1 := by norm_num
  hlam0_pos := by dsimp only [VanillaStageArchitecture.r_loc, tanhWitnessArch]; exact sq_pos_of_pos tanh_theta0_r_loc_pos
  hE0_init_pos := by dsimp only [VanillaStageArchitecture.r_loc, tanhWitnessArch]; exact pow_pos tanh_theta0_r_loc_pos 6
  hsmall_eos := by
    dsimp only [VanillaStageArchitecture.r_loc, tanhWitnessArch]
    have hsq : (vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0) ^ 2 ≤ (32 / 10 ^ 28 : ℝ) ^ 2 :=
      pow_le_pow_left₀ (vanillaWeightSubFrobNorm_nonneg _ _ _) tanh_theta0_r_loc_le 2
    have hη_nn : 0 ≤ tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
    calc tanhSetting.opt.η * (vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0) ^ 2 *
          (1 + 1 / ((2 : ℕ) : ℝ))
        ≤ tanhSetting.opt.η * (32 / 10 ^ 28 : ℝ) ^ 2 * (1 + 1 / ((2 : ℕ) : ℝ)) := by gcongr
      _ < 2 := by dsimp [tanhSetting, tanhOpt]; norm_num
  hsmall_hol := by
    dsimp only [VanillaStageArchitecture.r_loc, tanhWitnessArch]
    have hpow : (vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0) ^ 6 ≤ (32 / 10 ^ 28 : ℝ) ^ 6 :=
      pow_le_pow_left₀ (vanillaWeightSubFrobNorm_nonneg _ _ _) tanh_theta0_r_loc_le 6
    calc tanhSetting.opt.η ^ 4 * (vanillaWeightSubFrobNorm tanhSetting.model {0} tanhTheta0) ^ 6 *
          (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3
        ≤ tanhSetting.opt.η ^ 4 * (32 / 10 ^ 28 : ℝ) ^ 6 * (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3 := by gcongr
      _ < 4 * (1 / 10 : ℝ) ^ 2 := by dsimp [tanhSetting, tanhOpt]; norm_num
  hm_noisy0_lt := by
    calc tanhWitnessArch.m_noisy_of tanhTheta0
        ≤ -(9 / 10) := tanh_m_noisy_theta0_le
      _ < tanhWitnessArch.γ_mem := by dsimp [tanhWitnessArch]; norm_num
  δ_init := fun _ => 1
  hδ_init_pos _ := by norm_num
  s_pos_of := fun _ θ => (θ 1).W 0 0
  hseed0 _ := by dsimp [tanhTheta0]; norm_num

end
end
end Paper.CoherentFitting
