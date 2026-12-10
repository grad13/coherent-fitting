module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.Witness1.SetupAndBall
public import Paper.Witnesses.Witness1.MarginAndGrad
public import Paper.Witnesses.Witness1.Commutator
public import Paper.Witnesses.Witness1.LipAndTaylor
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness1.InstanceData — Witness 1 Static Geometry & Assumptions A2, A1, A3

Instantiates the pure static `VanillaStageArchitecture witnessSetting 1` (`45` fields) and
Standing Assumptions `A2 → A1 → A3` in acyclic DAG order (`nonvacuousWitnessArch`,
`nonvacuousWitnessA2`, `nonvacuousWitnessA1`, `nonvacuousWitnessA3`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete pure static `VanillaStageArchitecture witnessSetting 1` (`K = 1`, `k_copy = 2`, `.relu`). -/
def nonvacuousWitnessArch : VanillaStageArchitecture witnessSetting 1 where
  U := fun s => if s = 0 then witnessU0 else ⊤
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
  θ_ref := witnessTheta0
  R_horizon := 1 / 10
  hR_horizon_pos := by norm_num
  δ_tube := fun _ => 1 / 10
  hδ_tube0_pos := by norm_num
  hδ_tube_nn _ := by norm_num
  hδ_tube_mono _ := le_rfl
  ε_split := fun _ => 1 / 1000000
  hε_split_pos _ := by norm_num
  γ₀ := 2 + 5 / 1000000
  hγ₀_pos := by norm_num
  γ_mem := 0
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := ⟨fun j => ⟨j.val, j.isLt⟩, fun _ _ h => Fin.ext (Fin.mk.inj h)⟩
  b_coh := EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hb_coh_pos := by
    rw [witness_single_norm, abs_one]
    exact zero_lt_one
  layout := witnessLayout
  hlayout_ℓ0 _ := rfl
  hlayout_U_sym s v hv r j₁ j₂ := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte] at hv
    ext c
    fin_cases c
    fin_cases j₁ <;> fin_cases j₂
    · rfl
    · exact hv.1
    · exact hv.1.symm
    · rfl
  R_x := 2
  hR_x_nn := by norm_num
  hX_bd u := by
    have hnorm : ‖vanillaDatasetInputEuclid witnessSetting u‖ = |witnessX u 0| := by
      have hsq : ‖vanillaDatasetInputEuclid witnessSetting u‖ ^ 2 = (witnessX u 0) ^ 2 := by
        rw [witnessEuclid_norm_sq]
        change ∑ i : Fin 1, (vanillaDatasetInputEuclid witnessSetting u).ofLp i ^ 2 = (witnessX u 0) ^ 2
        rw [Fin.sum_univ_one]
        rfl
      have h2 := congrArg Real.sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
      exact h2
    rw [hnorm]
    fin_cases u <;> dsimp [witnessX] <;> norm_num
  w_bar := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  u_coarse := fun _ => (0 : VanillaOutputEuclid witnessSetting)
  v₀ := fun _ => (0 : VanillaOutputEuclid witnessSetting)
  Δv := fun _ => (0 : VanillaOutputEuclid witnessSetting)
  horth_split _ := inner_zero_left _
  r_split := fun _ => 1 / 10
  hr_split_nn _ := by norm_num
  splitPair := fun _ => (0, 1)
  hsplitPair_sym s v hv c := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte] at hv
    fin_cases c
    exact hv.1
  hδ_tube_split _ := by norm_num
  cleanPool := fun _ => Finset.univ
  posClass := fun _ => 0
  negClass := fun _ => 1
  noisyPool := Finset.univ
  noisyPosClass := 1
  noisyNegClass := 0

/-- Concrete Standing Assumption (A2): distinct mini-batches `b₁ 0 ≠ b₂ 0` and holonomy scale `E₀ = 16·10^24`. -/
def nonvacuousWitnessA2 :
    StandingAssumption2_DistinctMiniBatch witnessSetting nonvacuousWitnessArch where
  E₀ := fun _ _ => 16 * (10 : ℝ) ^ 24
  hE₀_pos _ _ := by positivity
  ActiveHolonomyPair := fun _ B₁ B₂ => B₁ 0 = 0 ∧ B₂ 0 = 1
  b₁ := fun _ _ => 0
  b₂ := fun _ _ => 1
  hb_distinct _ h := by
    have h0 := congrFun h 0
    exact absurd h0 (by decide)
  hb_active _ := ⟨rfl, rfl⟩

/-- Concrete Standing Assumption (A1): `0 < η = 10⁻¹⁰ < η_cat = 1` & Sub-EoS regularity. -/
def nonvacuousWitnessA1 :
    StandingAssumption1_StepSize witnessSetting nonvacuousWitnessArch nonvacuousWitnessA2 where
  η_cat := 1
  hη_pos := by dsimp [witnessSetting, witnessOpt]; norm_num
  hη_lt_cat := by dsimp [witnessSetting, witnessOpt]; norm_num
  InSubEoSRegion := fun _ θ =>
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22
  lam_w := fun _ => 1
  hlam_w_pos _ := by norm_num
  hcat_subEoS _ := by norm_num
  D_max := fun _ => 10 * witnessSetting.opt.η
  hhol_dom s := by
    have hEmin : (16 * (10 : ℝ) ^ 24) ≤ nonvacuousWitnessA2.E_min s := by
      dsimp [StandingAssumption2_DistinctMiniBatch.E_min]
      refine Finset.le_inf' _ _ fun _ _ => ?_
      dsimp [nonvacuousWitnessA2]
      exact le_rfl
    have hlt :
        64 * ((2 : ℕ) : ℝ) ^ 2 * (10 * witnessSetting.opt.η) ^ 2 <
          (1 - 1 / ((2 : ℕ) : ℝ)) * (witnessSetting.opt.η ^ 4 * (16 * (10 : ℝ) ^ 24)) := by
      dsimp [witnessSetting, witnessOpt]; norm_num
    have hη_nn : 0 ≤ witnessSetting.opt.η ^ 4 := by positivity
    have hk_eq : nonvacuousWitnessArch.k_copy = 2 := rfl
    rw [hk_eq]
    have hmono :
        (1 - 1 / ((2 : ℕ) : ℝ)) * (witnessSetting.opt.η ^ 4 * (16 * (10 : ℝ) ^ 24)) ≤
          (1 - 1 / ((2 : ℕ) : ℝ)) * (witnessSetting.opt.η ^ 4 * nonvacuousWitnessA2.E_min s) := by
      gcongr
    exact hlt.trans_le hmono
  C_ov := 0
  hC_ov_nn := le_rfl
  hsubEoS_disp s θ B hsub := by
    have hg_bd := (witness_ball_bounds θ (hsub.trans (by norm_num))).hgnorm B
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right hg_bd (by dsimp [witnessSetting, witnessOpt]; norm_num)
  hsubEoS_seg_lip s θ B₁ B₂ hsub := by
    let θ' := euclidToVanillaParams
      (vanillaParamsToEuclid θ -
        witnessSetting.opt.η •
          vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ))
    have hθ'_eq : vanillaParamsToEuclid θ' =
        vanillaParamsToEuclid θ -
          witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hθ'_step : θ' = vanillaCESGDStep witnessSetting B₂ θ := by ext i; rfl
    have hball' : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 6 := by
      rw [hθ'_step]
      exact witness_step_stays_in_larger_ball θ B₂ (hsub.trans (by norm_num))
    have hlip := witness_grad_diff_lip θ θ' B₁ (hsub.trans (by norm_num)) hball'
    rw [hθ'_eq] at hlip
    have hcoef : (1000 : ℝ) ≤ 2 / witnessSetting.opt.η := by
      dsimp [witnessSetting, witnessOpt]; norm_num
    calc ‖vanillaEuclidMiniBatchCEGrad witnessSetting B₁
            (vanillaParamsToEuclid θ -
              witnessSetting.opt.η •
                vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)) -
            vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)‖
        ≤ 1000 *
            ‖(vanillaParamsToEuclid θ -
                witnessSetting.opt.η •
                  vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)) -
              vanillaParamsToEuclid θ‖ := hlip
      _ = 1000 * ‖witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)‖ := by
          congr 1
          rw [sub_sub_cancel_left, norm_neg]
      _ ≤ (2 / witnessSetting.opt.η) *
            ‖witnessSetting.opt.η •
              vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)‖ :=
          mul_le_mul_of_nonneg_right hcoef (norm_nonneg _)
  hsubEoS_dyn_eos s θ r hsub := by
    change Fin 1 at r
    have hs : s = 0 := Subsingleton.elim s 0
    have hr : r = 0 := Subsingleton.elim r 0
    subst hs hr
    have hτ := vanillaCCAlloc_tension_le witnessSetting witnessLayout 0 θ 0 (by
      intro h0
      have h1 : (vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0) 0 =
          (θ 1).W 0 0 + (θ 1).W 0 1 := by
        dsimp [vanillaStageBlockOutSum, vanillaLayerOutCol, witnessLayout]
        rw [Fin.sum_univ_two]; rfl
      have hcoord := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
      have hcoord1 := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hcoord
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ∧
        (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hcoord1
      have hpos : (1 : ℝ) ≤ (vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0) 0 := by
        rw [h1]; linarith
      rw [h0] at hpos; have : (1 : ℝ) ≤ 0 := by simpa using hpos
      linarith)
    have hnum_le :
        (∑ j : Fin 2,
          ‖vanillaLayerOutCol witnessSetting.model (witnessLayout.ℓ 0).succ
              (witnessLayout.copyIdx 0 0 j) θ‖ ^ 2) /
          ‖vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0‖ ^ 2 ≤ 1 := by
      have hden_pos : 0 < ‖vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0‖ ^ 2 := by
        refine sq_pos_iff.mpr (norm_ne_zero_iff.mpr fun h0 => ?_)
        have h1 : (vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0) 0 =
            (θ 1).W 0 0 + (θ 1).W 0 1 := by
          dsimp [vanillaStageBlockOutSum, vanillaLayerOutCol, witnessLayout]
          rw [Fin.sum_univ_two]; rfl
        have hcoord := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
        have hcoord1 := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
        change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hcoord
        change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ∧
          (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hcoord1
        have h0_ge : 1 ≤ (vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0) 0 := by
          rw [h1]; linarith
        rw [h0] at h0_ge
        change (1 : ℝ) ≤ 0 at h0_ge
        linarith
      rw [div_le_one hden_pos]
      rw [Fin.sum_univ_two, witnessEuclid_norm_sq, witnessEuclid_norm_sq, witnessEuclid_norm_sq]
      change (∑ i : Fin 2, (vanillaLayerOutCol witnessSetting.model (witnessLayout.ℓ 0).succ
            (witnessLayout.copyIdx 0 0 0) θ).ofLp i ^ 2) +
          (∑ i : Fin 2, (vanillaLayerOutCol witnessSetting.model (witnessLayout.ℓ 0).succ
            (witnessLayout.copyIdx 0 0 1) θ).ofLp i ^ 2) ≤
        ∑ i : Fin 2, (vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0).ofLp i ^ 2
      rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      dsimp only [vanillaStageBlockOutSum]
      erw [Fin.sum_univ_two, PiLp.add_apply, PiLp.add_apply]
      have hcoord00 := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
      have hcoord01 := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
      have hcoord10 := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (1, 0)⟩)
      have hcoord11 := abs_le.mp (witnessParam_coord_abs_le hsub ⟨1, Sum.inl (1, 1)⟩)
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hcoord00
      change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ∧
        (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hcoord01
      change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧ (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at hcoord10
      change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧ (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at hcoord11
      change ((θ 1).W 0 0 ^ 2 + (θ 1).W 1 0 ^ 2) + ((θ 1).W 0 1 ^ 2 + (θ 1).W 1 1 ^ 2) ≤
        ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 + ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2
      nlinarith
    have hτ1 : Paper.Ch1.cancellationTension (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0) ≤ 1 :=
      hτ.trans hnum_le
    dsimp [witnessSetting, witnessOpt, nonvacuousWitnessArch]
    linarith
  hsubEoS_taylor s θ r hsub := by
    change Fin 1 at r
    have hs : s = 0 := Subsingleton.elim s 0
    have hr : r = 0 := Subsingleton.elim r 0
    subst hs hr
    refine ⟨EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12), ?_, ?_⟩
    · dsimp only [nonvacuousWitnessA2]
      change ‖(EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) :
          EuclideanSpace ℝ (Fin 1))‖ = Real.sqrt (16 * (10 : ℝ) ^ 24)
      rw [witness_single_norm]
      have hsq : (4 * (10 : ℝ) ^ 12) ^ 2 = 16 * (10 : ℝ) ^ 24 := by ring
      rw [← hsq, Real.sqrt_sq (by positivity), abs_of_pos (by positivity)]
    · intro B₁ B₂ hact
      dsimp only [nonvacuousWitnessA2, nonvacuousWitnessArch,
        VanillaStageArchitecture.comm_perp_of]
      have hproof := witness_subEoS_taylor_proof θ B₁ B₂ hsub hact
      have hsqrt_E0 : Real.sqrt (16 * (10 : ℝ) ^ 24) = 4 * (10 : ℝ) ^ 12 := by
        have hsq : (4 * (10 : ℝ) ^ 12) ^ 2 = 16 * (10 : ℝ) ^ 24 := by ring
        rw [← hsq, Real.sqrt_sq (by positivity)]
      have hrhs :
          (1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 12) +
              0 * witnessSetting.opt.η *
                Paper.Ch1.cancellationTension (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0) *
                (0 : ℝ) ^ 2 =
            (1 / 2 : ℝ) * Real.sqrt (16 * (10 : ℝ) ^ 24) := by
        rw [hsqrt_E0]; ring
      have hmain := hproof.1
      rw [hrhs] at hmain
      have hsum : ∑ i : Fin 2, vanillaCCAlloc witnessSetting witnessLayout 0 θ 0 i = 1 :=
        vanillaCCAlloc_sum_eq_one witnessSetting (by omega) witnessLayout 0 θ 0
      have herr_eq : ∀ j : Fin 2,
          vanillaErrTaylor witnessSetting
            (vanillaCCAlloc witnessSetting witnessLayout)
            (fun _ _ _ => (EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) :
              VanillaInputEuclid witnessSetting))
            (vanillaCommPerp witnessSetting (witnessLayout.layer0CopyIdx witnessLayout_ℓ0))
            0 θ B₁ B₂ 0 j =
          vanillaCommPerp witnessSetting (witnessLayout.layer0CopyIdx witnessLayout_ℓ0) 0 θ B₁ B₂ 0 j -
            (witnessSetting.opt.η ^ 2 *
              Paper.Ch1.cancellationTension (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0) *
              (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0 j - 1 / ((2 : ℕ) : ℝ))) •
              (EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) :
                VanillaInputEuclid witnessSetting) := by
        intro j
        unfold vanillaErrTaylor Paper.Ch1.cancellationTension Paper.Ch1.sqNorm
        dsimp only
        rw [← Finset.sum_smul, ← Finset.mul_sum, hsum, mul_one, smul_smul, ← sub_smul]
        congr 2
        ring
      have h1 :
          Real.sqrt (∑ j : Fin 2,
            ‖vanillaCommPerp witnessSetting (witnessLayout.layer0CopyIdx witnessLayout_ℓ0) 0 θ B₁ B₂ 0 j -
              (witnessSetting.opt.η ^ 2 *
                Paper.Ch1.cancellationTension (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0) *
                (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0 j - 1 / ((2 : ℕ) : ℝ))) •
                (EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12) :
                  VanillaInputEuclid witnessSetting)‖ ^ 2) ≤
            witnessSetting.opt.η ^ 2 *
              Paper.Ch1.cancellationTension (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0) *
              Real.sqrt
                (Paper.Ch1.cancellationTension (vanillaCCAlloc witnessSetting witnessLayout 0 θ 0) -
                  1 / ((2 : ℕ) : ℝ)) *
              ((1 / 2 : ℝ) * Real.sqrt (16 * (10 : ℝ) ^ 24)) := by
        simpa only [herr_eq] using hmain
      exact h1.trans_eq (by ring)

lemma witness_theta0_r_loc_eq :
    vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0 =
      Real.sqrt ((3 / 1000000 : ℝ) ^ 2 + (1 / 1000000 : ℝ) ^ 2) := by
  unfold vanillaWeightSubFrobNorm
  rw [Finset.sum_singleton]
  dsimp [witnessSetting, witnessModel, witnessTheta0]
  rw [Fin.sum_univ_two, Fin.sum_univ_one, Fin.sum_univ_one]
  rfl

lemma witness_theta0_r_loc_pos :
    0 < vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0 := by
  rw [witness_theta0_r_loc_eq]
  exact Real.sqrt_pos.mpr (by norm_num)

lemma witness_theta0_r_loc_le :
    vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0 ≤ 32 / 10 ^ 7 := by
  rw [witness_theta0_r_loc_eq, Real.sqrt_le_iff]
  constructor <;> norm_num


lemma witness_zero_coarse_perturb
    (dw x : VanillaInputEuclid witnessSetting) :
    symmetricSplitCoarsePerturb .relu
      (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
      (0 : VanillaOutputEuclid witnessSetting)
      (0 : VanillaOutputEuclid witnessSetting)
      (0 : VanillaOutputEuclid witnessSetting) dw x = 0 := by
  dsimp [symmetricSplitCoarsePerturb]
  exact inner_zero_left _

lemma witness_stageMarginObs_theta0_ge :
    2 ≤ nonvacuousWitnessArch.stageMarginObs 0 witnessTheta0 := by
  dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, nonvacuousWitnessArch]
  erw [witness_subset_margin_clean witnessTheta0]
  dsimp [symmetricSplitCoarsePerturb]
  simp only [inner_zero_left, Finset.sum_const_zero, zero_div, add_zero]
  have hp := witness_ball_bounds witnessTheta0 (by rw [sub_self, norm_zero]; norm_num)
  rw [hp.htrue_eq 0, hp.htrue_eq 1]
  dsimp [witnessMargin, witnessReadoutDiff, witnessZ0, witnessTheta0, witnessX]
  norm_num

lemma witness_m_noisy_theta0_le :
    nonvacuousWitnessArch.m_noisy_of witnessTheta0 ≤ -2 := by
  dsimp [VanillaStageArchitecture.m_noisy_of, nonvacuousWitnessArch]
  erw [witness_subset_margin_noisy witnessTheta0]
  have hp := witness_ball_bounds witnessTheta0 (by rw [sub_self, norm_zero]; norm_num)
  rw [hp.htrue_eq 0, hp.htrue_eq 1]
  dsimp [witnessMargin, witnessReadoutDiff, witnessZ0, witnessTheta0, witnessX]
  norm_num

/-- Concrete Standing Assumption (A3): small asymmetric full-rank initialization `witnessTheta0`. -/
def nonvacuousWitnessA3 :
    StandingAssumption3_SmallFullRankInit witnessSetting nonvacuousWitnessArch
      nonvacuousWitnessA1 witnessTheta0 where
  r_EoS := Real.sqrt (2 / witnessSetting.opt.η)
  hr0_lt_EoS := by
    change vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0 <
      Real.sqrt (2 / witnessSetting.opt.η)
    refine lt_of_le_of_lt witness_theta0_r_loc_le (Real.lt_sqrt_of_sq_lt ?_)
    dsimp [witnessSetting, witnessOpt]
    norm_num
  hθ0_subEoS _ := by
    dsimp only [nonvacuousWitnessA1]
    change ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22
    rw [sub_self, norm_zero]
    norm_num
  lam_w0 := (nonvacuousWitnessArch.r_loc witnessTheta0) ^ 2
  E0_init := (nonvacuousWitnessArch.r_loc witnessTheta0) ^ 6
  M_unpinched := 1
  r_act := 1 / 1000000
  γ_target := 1 / 2
  γ_warm := 10
  hM_unpinched_nn := by norm_num
  hr_act_pos := by norm_num
  hγ_target_pos := by norm_num
  hγ_target_lt1 := by norm_num
  hlam0_pos := by
    dsimp only [VanillaStageArchitecture.r_loc, nonvacuousWitnessArch]
    exact sq_pos_of_pos witness_theta0_r_loc_pos
  hE0_init_pos := by
    dsimp only [VanillaStageArchitecture.r_loc, nonvacuousWitnessArch]
    exact pow_pos witness_theta0_r_loc_pos 6
  hsmall_eos := by
    dsimp only [VanillaStageArchitecture.r_loc, nonvacuousWitnessArch]
    have hsq : (vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0) ^ 2 ≤
        (32 / 10 ^ 7 : ℝ) ^ 2 :=
      pow_le_pow_left₀ (vanillaWeightSubFrobNorm_nonneg _ _ _) witness_theta0_r_loc_le 2
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    calc witnessSetting.opt.η *
            (vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0) ^ 2 *
            (1 + 1 / ((2 : ℕ) : ℝ))
        ≤ witnessSetting.opt.η * (32 / 10 ^ 7 : ℝ) ^ 2 * (1 + 1 / ((2 : ℕ) : ℝ)) := by
          gcongr
      _ < 2 := by dsimp [witnessSetting, witnessOpt]; norm_num
  hsmall_hol := by
    dsimp only [VanillaStageArchitecture.r_loc, nonvacuousWitnessArch]
    have hpow : (vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0) ^ 6 ≤
        (32 / 10 ^ 7 : ℝ) ^ 6 :=
      pow_le_pow_left₀ (vanillaWeightSubFrobNorm_nonneg _ _ _) witness_theta0_r_loc_le 6
    calc witnessSetting.opt.η ^ 4 *
            (vanillaWeightSubFrobNorm witnessSetting.model {0} witnessTheta0) ^ 6 *
            (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3
        ≤ witnessSetting.opt.η ^ 4 * (32 / 10 ^ 7 : ℝ) ^ 6 * (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3 := by
          gcongr
      _ < 4 * (1 / 10 : ℝ) ^ 2 := by dsimp [witnessSetting, witnessOpt]; norm_num
  hm_noisy0_lt := by
    calc nonvacuousWitnessArch.m_noisy_of witnessTheta0
        ≤ -2 := witness_m_noisy_theta0_le
      _ < nonvacuousWitnessArch.γ_mem := by dsimp [nonvacuousWitnessArch]; norm_num
  δ_init := fun _ => 1
  hδ_init_pos _ := by norm_num
  s_pos_of := fun _ θ => (θ 1).W 0 0
  hseed0 _ := by
    dsimp [witnessTheta0]
    norm_num

end
end
end Paper.CoherentFitting
