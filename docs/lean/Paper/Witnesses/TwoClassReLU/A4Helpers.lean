module

public import Paper.Witnesses.TwoClassReLU.InstanceData
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.A4Helpers — A4 Analytical Obligation Proofs

Extracted cap bounds (`witness_derivedStepGradCap_le_13`, `witness_derivedNoisyStepLip_le`) and
heavy `nonvacuousWitnessA4` field proofs so `A4Helpers.lean` and `Instance.lean` each stay compact.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma witness_theta0_norm_le :
    ‖vanillaParamsToEuclid witnessTheta0‖ ≤ 21 / 10 := by
  have hθ0_sq : ‖vanillaParamsToEuclid witnessTheta0‖ ^ 2 ≤ (21 / 10 : ℝ) ^ 2 := by
    rw [witness_euclid_norm_sq_eq (vanillaParamsToEuclid witnessTheta0)]
    change ((witnessTheta0 0).W 0 0 ^ 2 + (witnessTheta0 0).W 1 0 ^ 2 +
        (witnessTheta0 0).b 0 ^ 2 + (witnessTheta0 0).b 1 ^ 2) +
      ((witnessTheta0 1).W 0 0 ^ 2 + (witnessTheta0 1).W 0 1 ^ 2 +
        (witnessTheta0 1).W 1 0 ^ 2 + (witnessTheta0 1).W 1 1 ^ 2 +
        (witnessTheta0 1).b 0 ^ 2 + (witnessTheta0 1).b 1 ^ 2) ≤ (21 / 10 : ℝ) ^ 2
    dsimp [witnessTheta0]; norm_num
  exact (abs_le_of_sq_le_sq' hθ0_sq (by norm_num)).2

lemma witness_derivedStepGradCap_le_13 : nonvacuousWitnessArch.derivedStepGradCap ≤ 13 := by
  dsimp [VanillaStageArchitecture.derivedStepGradCap, nonvacuousWitnessArch]
  have hθ0_le := witness_theta0_norm_le
  set R_par : ℝ := ‖vanillaParamsToEuclid witnessTheta0‖ + (1 / 10 : ℝ)
  have hR_par_nn : 0 ≤ R_par := add_nonneg (norm_nonneg _) (by norm_num)
  have hR_par_le : R_par ≤ 11 / 5 := by dsimp [R_par]; linarith
  have hR_par_sq : R_par ^ 2 ≤ 121 / 25 :=
    (pow_le_pow_left₀ hR_par_nn hR_par_le 2).trans_eq (by norm_num)
  have hfwd0 : vanillaFwdSqBound R_par 2 0 = 4 := by dsimp [vanillaFwdSqBound]; norm_num
  have hbwd0 : vanillaBwdSqBound R_par 0 = 2 := rfl
  unfold vanillaBallGradBound; dsimp [witnessSetting, witnessModel]
  rw [Fin.sum_univ_two]; simp only [Fin.val_zero, Fin.val_one, Nat.sub_zero, Nat.sub_self]
  rw [Real.sqrt_le_iff]; refine ⟨by norm_num, ?_⟩
  have hfwd1 : vanillaFwdSqBound R_par 2 1 ≤ 242 / 5 := by
    change 2 * R_par ^ 2 * vanillaFwdSqBound R_par 2 0 + 2 * R_par ^ 2 ≤ 242 / 5
    rw [hfwd0]; linarith
  have hbwd1 : vanillaBwdSqBound R_par 1 ≤ 242 / 25 := by
    change R_par ^ 2 * vanillaBwdSqBound R_par 0 ≤ 242 / 25; rw [hbwd0]; linarith
  have hterm0 : vanillaBwdSqBound R_par 1 * (vanillaFwdSqBound R_par 2 0 + 1) ≤ 242 / 5 := by
    rw [hfwd0]; linarith
  have hterm1 : vanillaBwdSqBound R_par 0 * (vanillaFwdSqBound R_par 2 1 + 1) ≤ 494 / 5 := by
    rw [hbwd0]; linarith
  linarith

lemma witness_derivedNoisyStepLip_le : nonvacuousWitnessArch.derivedNoisyStepLip ≤ 400 := by
  have hcap := witness_derivedStepGradCap_le_13
  have hcap_nn : 0 ≤ nonvacuousWitnessArch.derivedStepGradCap :=
    nonvacuousWitnessArch.derivedStepGradCap_nn
  have hθ0_le := witness_theta0_norm_le
  set R_par : ℝ := ‖vanillaParamsToEuclid witnessTheta0‖ + (1 / 10 : ℝ) +
    witnessSetting.opt.η * nonvacuousWitnessArch.derivedStepGradCap
  have hR_par_nn : 0 ≤ R_par := by
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    dsimp [R_par]; positivity
  have hR_par_le : R_par ≤ 23 / 10 := by dsimp [R_par, witnessSetting, witnessOpt]; linarith
  have hR_par_sq : R_par ^ 2 ≤ 529 / 100 :=
    (pow_le_pow_left₀ hR_par_nn hR_par_le 2).trans_eq (by norm_num)
  have hfwd0 : vanillaFwdSqBound R_par 2 0 = 4 := by dsimp [vanillaFwdSqBound]; norm_num
  have hfwd1 : vanillaFwdSqBound R_par 2 1 ≤ 529 / 10 := by
    change 2 * R_par ^ 2 * vanillaFwdSqBound R_par 2 0 + 2 * R_par ^ 2 ≤ 529 / 10
    rw [hfwd0]; linarith
  have hsqrt0 : Real.sqrt (vanillaFwdSqBound R_par 2 0 + 1) ≤ 3 := by
    rw [hfwd0, Real.sqrt_le_iff]; constructor <;> norm_num
  have hsqrt1 : Real.sqrt (vanillaFwdSqBound R_par 2 1 + 1) ≤ 8 := by
    rw [Real.sqrt_le_iff]; exact ⟨by norm_num, by linarith⟩
  have hlip0 : vanillaActLipCoeff R_par 2 0 = 0 := rfl
  have hlip1 : vanillaActLipCoeff R_par 2 1 ≤ 3 := by
    change R_par * vanillaActLipCoeff R_par 2 0 + Real.sqrt (vanillaFwdSqBound R_par 2 0 + 1) ≤ 3
    rw [hlip0, mul_zero, zero_add]; exact hsqrt0
  have hlip1_nn : 0 ≤ vanillaActLipCoeff R_par 2 1 := by
    change 0 ≤ R_par * vanillaActLipCoeff R_par 2 0 + Real.sqrt (vanillaFwdSqBound R_par 2 0 + 1)
    rw [hlip0, mul_zero, zero_add]; exact Real.sqrt_nonneg _
  have hlip2 : vanillaLogitLipBound witnessSetting.model R_par 2 ≤ 149 / 10 := by
    change R_par * vanillaActLipCoeff R_par 2 1 + Real.sqrt (vanillaFwdSqBound R_par 2 1 + 1) ≤ 149 / 10
    have hmul : R_par * vanillaActLipCoeff R_par 2 1 ≤ (23 / 10) * 3 :=
      mul_le_mul hR_par_le hlip1 hlip1_nn (by norm_num)
    linarith
  have hlip2_nn : 0 ≤ vanillaLogitLipBound witnessSetting.model R_par 2 :=
    vanillaLogitLipBound_nonneg witnessSetting.model hR_par_nn
  dsimp [VanillaStageArchitecture.derivedNoisyStepLip, nonvacuousWitnessArch]
  refine max_le (by norm_num) ?_
  have hprod : 2 * vanillaLogitLipBound witnessSetting.model R_par 2 *
      nonvacuousWitnessArch.derivedStepGradCap ≤ 2 * (149 / 10) * 13 := by gcongr
  exact hprod.trans (by norm_num)

lemma witness_a4_g_delta_w_bd
    (_s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (hact : nonvacuousWitnessArch.InStageActive _s θ) :
    ‖nonvacuousWitnessArch.g_Δw_of _s θ B‖ ≤ 10 := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    VanillaStageArchitecture.g_Δw_of, nonvacuousWitnessArch] at hact ⊢
  have hp := witness_ball_bounds θ (hact.1.trans (by norm_num))
  have hq_bd := hp.hq_bd (B 0); have hd_bd := hp.hd_bd
  have hcoord0 : ∀ j : Fin 2, vanillaFirstLayerUnitGrad witnessSetting j B θ 0 =
      -(witnessQ θ (B 0)) * witnessReadoutDiff θ j * witnessX (B 0) 0 := fun j => by
    change (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 = _
    rw [witness_mb_0W B θ j]; exact hp.hg0_W (B 0) j
  have hnorm :
      ‖(1 / 2 : ℝ) •
        (vanillaFirstLayerUnitGrad witnessSetting 0 B θ -
          vanillaFirstLayerUnitGrad witnessSetting 1 B θ)‖ =
        |(1 / 2 : ℝ) *
          (vanillaFirstLayerUnitGrad witnessSetting 0 B θ 0 -
            vanillaFirstLayerUnitGrad witnessSetting 1 B θ 0)| := by
    have hsq :
        ‖(1 / 2 : ℝ) •
          (vanillaFirstLayerUnitGrad witnessSetting 0 B θ -
            vanillaFirstLayerUnitGrad witnessSetting 1 B θ)‖ ^ 2 =
        ((1 / 2 : ℝ) *
          (vanillaFirstLayerUnitGrad witnessSetting 0 B θ 0 -
            vanillaFirstLayerUnitGrad witnessSetting 1 B θ 0)) ^ 2 := by
      rw [witnessEuclid_norm_sq]
      change ∑ i : Fin 1,
          ((1 / 2 : ℝ) •
            (vanillaFirstLayerUnitGrad witnessSetting 0 B θ -
              vanillaFirstLayerUnitGrad witnessSetting 1 B θ)).ofLp i ^ 2 = _
      rw [Fin.sum_univ_one]; rfl
    have h2 := congrArg Real.sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
  rw [hnorm, hcoord0 0, hcoord0 1]
  set uB := B 0
  have hx_le : |witnessX uB 0| ≤ 2 := by
    rcases witness_fin2_cases (B 0) with hB | hB <;> dsimp [uB] <;> rw [hB] <;>
      dsimp [witnessX] <;> rw [abs_le] <;> norm_num
  have hq_neg_le : |-(witnessQ θ uB)| ≤ 1 := by
    rw [abs_neg, abs_le]; exact ⟨by linarith [hq_bd.1], hq_bd.2⟩
  have hd0_le : |witnessReadoutDiff θ 0| ≤ 2 :=
    abs_le.mpr ⟨by linarith [(hd_bd 0).1], by linarith [(hd_bd 0).2]⟩
  have hd1_le : |witnessReadoutDiff θ 1| ≤ 2 :=
    abs_le.mpr ⟨by linarith [(hd_bd 1).1], by linarith [(hd_bd 1).2]⟩
  have hterm0 : |-(witnessQ θ uB) * witnessReadoutDiff θ 0 * witnessX uB 0| ≤ 4 :=
    (witness_abs_mul_le (witness_abs_mul_le hq_neg_le hd0_le (by norm_num)) hx_le (by norm_num)).trans_eq (by norm_num)
  have hterm1 : |-(witnessQ θ uB) * witnessReadoutDiff θ 1 * witnessX uB 0| ≤ 4 :=
    (witness_abs_mul_le (witness_abs_mul_le hq_neg_le hd1_le (by norm_num)) hx_le (by norm_num)).trans_eq (by norm_num)
  rw [abs_mul, abs_of_pos (by norm_num)]
  calc (1 / 2 : ℝ) *
        |-(witnessQ θ uB) * witnessReadoutDiff θ 0 * witnessX uB 0 -
          -(witnessQ θ uB) * witnessReadoutDiff θ 1 * witnessX uB 0|
      ≤ (1 / 2 : ℝ) * (4 + 4) :=
        mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add hterm0 hterm1)) (by norm_num)
    _ ≤ 10 := by norm_num

lemma witness_a4_m_self_step
    (s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (hact : nonvacuousWitnessArch.InStageActive s θ)
    (_ : nonvacuousWitnessArch.InStageTube s (vanillaCESGDStep witnessSetting B θ)) :
    nonvacuousWitnessArch.m_self_of s θ +
      witnessSetting.opt.η *
        ((1 / 125 : ℝ) *
          (1 - Paper.Math.Splitting.Multistage.ceProb (nonvacuousWitnessArch.stageMarginObs s θ))) ≤
      nonvacuousWitnessArch.m_self_of s (vanillaCESGDStep witnessSetting B θ) := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, nonvacuousWitnessArch] at hact ⊢
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 := hact.1
  erw [witness_subset_margin_clean θ, witness_subset_margin_clean (vanillaCESGDStep witnessSetting B θ)]
  have h0 := witness_step_margin_lower_bound θ B hball 0
  have h1 := witness_step_margin_lower_bound θ B hball 1
  have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
  have hpert :
      ∑ u : Fin witnessSetting.data.n_samples,
        symmetricSplitCoarsePerturb .relu (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid witnessSetting) 0 0
          (vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ)
          (vanillaDatasetInputEuclid witnessSetting u) = 0 :=
    Finset.sum_eq_zero fun u _ => witness_zero_coarse_perturb _ _
  erw [hpert]; simp only [zero_div, add_zero]
  have hce := Paper.Math.Splitting.Multistage.ceProb_pos
    ((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2)
  have hη_pos : 0 < witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
  have hstep_avg :
      (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2 + witnessSetting.opt.η * (1 / 125 : ℝ) ≤
      (witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
        witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1) / 2 := by
    have hm2 : witnessSetting.opt.η * (1 / 125 : ℝ) ≤ 2 * witnessSetting.opt.η * witnessQ θ (B 0) :=
      (mul_le_mul_of_nonneg_left (by linarith [hq.1] : (1 / 125 : ℝ) ≤ 2 * witnessQ θ (B 0))
        hη_pos.le).trans_eq (by ring)
    have hsum : (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) + 2 * (witnessSetting.opt.η * (1 / 125 : ℝ)) ≤
        witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
          witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1 := by
      calc (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) + 2 * (witnessSetting.opt.η * (1 / 125 : ℝ))
          ≤ (witnessTrueMargin θ 0 + 2 * witnessSetting.opt.η * witnessQ θ (B 0)) +
              (witnessTrueMargin θ 1 + 2 * witnessSetting.opt.η * witnessQ θ (B 0)) := by linarith [hm2]
        _ ≤ witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
              witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1 := add_le_add h0 h1
    linarith
  have hce_bound :
      witnessSetting.opt.η * ((1 / 125 : ℝ) *
        (1 - Paper.Math.Splitting.Multistage.ceProb ((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2))) ≤
        witnessSetting.opt.η * (1 / 125 : ℝ) := by
    have h1m : 1 - Paper.Math.Splitting.Multistage.ceProb
        ((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2) ≤ 1 := by linarith
    nlinarith
  linarith

lemma witness_a4_dirichlet_frob
    (_s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (hact : nonvacuousWitnessArch.InStageActive _s θ) :
    Paper.Ch4.weightedVecDirichlet (Matrix.of ![![0, 1], ![1, 0]])
      (fun u : Fin witnessSetting.data.n_samples =>
        (EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ u) :
          EuclideanSpace ℝ (Fin nonvacuousWitnessArch.d_feat))) ≤
      1 / 25000000 := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    nonvacuousWitnessArch] at hact
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 := hact.1
  have hd_abs : ∀ j : Fin 2, |witnessReadoutDiff θ j| ≤ 5 / 4 := fun j => by
    have hw0 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (0, j)⟩)
    have hw1 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (1, j)⟩)
    change -(1 / 10) ≤ (θ 1).W 0 j - (witnessTheta0 1).W 0 j ∧
      (θ 1).W 0 j - (witnessTheta0 1).W 0 j ≤ 1 / 10 at hw0
    change -(1 / 10) ≤ (θ 1).W 1 j - (witnessTheta0 1).W 1 j ∧
      (θ 1).W 1 j - (witnessTheta0 1).W 1 j ≤ 1 / 10 at hw1
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witnessTheta0] at hw0 hw1; norm_num at hw0 hw1
      dsimp [witnessReadoutDiff]; rw [abs_le]; constructor <;> linarith
  have hw0_abs10 : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 5 := fun j => by
    have hw := abs_le.mp (witnessParam_coord_abs_le hball ⟨0, Sum.inl (j, 0)⟩)
    change -(1 / 10) ≤ (θ 0).W j 0 - (witnessTheta0 0).W j 0 ∧
      (θ 0).W j 0 - (witnessTheta0 0).W j 0 ≤ 1 / 10 at hw
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witnessTheta0] at hw; norm_num at hw; rw [abs_le]; constructor <;> linarith
  have hM_diff : |witnessMargin θ 0 - witnessMargin θ 1| ≤ 1 / 20000 := by
    have heq : witnessMargin θ 0 - witnessMargin θ 1 =
        -(witnessReadoutDiff θ 0 * (θ 0).W 0 0 + witnessReadoutDiff θ 1 * (θ 0).W 1 0) / 10000 := by
      dsimp [witnessMargin, witnessZ0, witnessX]; norm_num; ring
    rw [heq, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 10000), div_le_iff₀ (by norm_num)]
    have hcomb : |-(witnessReadoutDiff θ 0 * (θ 0).W 0 0 + witnessReadoutDiff θ 1 * (θ 0).W 1 0)| ≤ 1 / 2 := by
      rw [abs_neg]
      have h0 := witness_abs_mul_le (hd_abs 0) (hw0_abs10 0) (by norm_num)
      have h1 := witness_abs_mul_le (hd_abs 1) (hw0_abs10 1) (by norm_num)
      exact (abs_add_le _ _).trans ((add_le_add h0 h1).trans (by norm_num))
    linarith
  have hq_diff : |witnessQ θ 0 - witnessQ θ 1| ≤ 1 / 20000 :=
    (witness_logistic_lipschitz (witnessMargin θ 0) (witnessMargin θ 1)).trans hM_diff
  dsimp [Paper.Ch4.weightedVecDirichlet, nonvacuousWitnessArch]
  rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, zero_mul, add_zero, zero_add, one_mul]
  change (1 / 2 : ℝ) *
      (‖EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0) -
          EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1)‖ ^ 2 +
        ‖EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1) -
          EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0)‖ ^ 2) ≤ 1 / 25000000
  have hnorm_sq :
      ‖EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0) -
        EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1)‖ ^ 2 =
        4 * (witnessQ θ 0 - witnessQ θ 1) ^ 2 := by
    rw [witnessEuclid_norm_sq, Fin.sum_univ_one]
    simp only [PiLp.sub_apply, witness_single_apply_ofLp]; ring
  rw [norm_sub_rev (EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1)), hnorm_sq]
  have hsq : (witnessQ θ 0 - witnessQ θ 1) ^ 2 ≤ (1 / 20000 : ℝ) ^ 2 := by
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hq_diff 2
  linarith

lemma witness_a4_m_dir_step
    (_s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (hact : nonvacuousWitnessArch.InStageActive _s θ)
    (_ : nonvacuousWitnessArch.stageMarginObs _s θ < nonvacuousWitnessArch.γ₀) :
    nonvacuousWitnessArch.stageMarginObs _s θ +
      witnessSetting.opt.η *
        inner ℝ
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ) :
            EuclideanSpace ℝ (Fin nonvacuousWitnessArch.d_feat))
          ((1 / (witnessSetting.opt.batchSize : ℝ)) •
            ∑ r : Fin witnessSetting.opt.batchSize,
              (EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ (B r)) :
                EuclideanSpace ℝ (Fin nonvacuousWitnessArch.d_feat))) ≤
      nonvacuousWitnessArch.stageMarginObs _s (vanillaCESGDStep witnessSetting B θ) := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, nonvacuousWitnessArch] at hact ⊢
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 := hact.1
  erw [witness_subset_margin_clean θ, witness_subset_margin_clean (vanillaCESGDStep witnessSetting B θ),
    Finset.sum_eq_zero (fun u _ => witness_zero_coarse_perturb (vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ) (vanillaDatasetInputEuclid witnessSetting u)),
    Finset.sum_eq_zero (fun u _ => witness_zero_coarse_perturb (vanillaFirstLayerPairHalfDiff witnessSetting 0 1 (vanillaCESGDStep witnessSetting B θ)) (vanillaDatasetInputEuclid witnessSetting u))]
  change (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2 + 0 / 2 +
      (1 / 10 ^ 10 : ℝ) *
        inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          ((1 / ((1 : ℕ) : ℝ)) •
            ∑ r : Fin 1, (EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ (B r)) : EuclideanSpace ℝ (Fin 1))) ≤
    (witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
        witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1) / 2 + 0 / 2
  simp only [zero_div, add_zero]
  rw [Fin.sum_univ_one]
  have hinner :
      inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
        ((1 / ((1 : ℕ) : ℝ)) • EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ (B 0))) =
        2 * witnessQ θ (B 0) := by
    rw [Nat.cast_one, div_one, one_smul, PiLp.inner_apply, Fin.sum_univ_one,
      witness_single_apply_ofLp, witness_single_apply_ofLp]
    change (2 * witnessQ θ (B 0)) * 1 = 2 * witnessQ θ (B 0); ring
  rw [hinner]
  have h0 := witness_step_margin_lower_bound θ B hball 0
  have h1 := witness_step_margin_lower_bound θ B hball 1
  calc (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2 +
        witnessSetting.opt.η * (2 * witnessQ θ (B 0))
      = ((witnessTrueMargin θ 0 + 2 * witnessSetting.opt.η * witnessQ θ (B 0)) +
          (witnessTrueMargin θ 1 + 2 * witnessSetting.opt.η * witnessQ θ (B 0))) / 2 := by ring
    _ ≤ (witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
          witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1) / 2 :=
        div_le_div_of_nonneg_right (add_le_add h0 h1) (by norm_num)

lemma witness_a4_Twarm_budget :
    let T_warm_max : ℕ :=
      Paper.Ch1.warmupHorizon (nonvacuousWitnessArch.r_loc witnessTheta0)
        nonvacuousWitnessA3.r_act witnessSetting.opt.η
        (1 / 400) ‖nonvacuousWitnessArch.b_coh‖ 0 nonvacuousWitnessA3.γ_target
    ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid nonvacuousWitnessArch.θ_ref‖ +
      (T_warm_max : ℝ) * (witnessSetting.opt.η * nonvacuousWitnessArch.derivedStepGradCap) ≤
      nonvacuousWitnessArch.R_horizon := by
  dsimp only
  have hcap := witness_derivedStepGradCap_le_13
  have hnorm : ‖nonvacuousWitnessArch.b_coh‖ = 1 := by
    dsimp [nonvacuousWitnessArch]; rw [witness_single_norm, abs_one]
  rw [hnorm]
  have hr0_le : nonvacuousWitnessArch.r_loc witnessTheta0 ≤ 32 / 10 ^ 7 := by
    dsimp [VanillaStageArchitecture.r_loc, nonvacuousWitnessArch]; exact witness_theta0_r_loc_le
  have hTw_le :
      Paper.Ch1.warmupHorizon (nonvacuousWitnessArch.r_loc witnessTheta0)
        (1 / 1000000) witnessSetting.opt.η (1 / 400) 1 0 (1 / 2) ≤ 25600001 := by
    dsimp [Paper.Ch1.warmupHorizon, witnessSetting, witnessOpt]
    refine max_le (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1)
      (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1) <;>
    · rw [div_le_iff₀ (by norm_num)]; linarith
  have hTw_real :
      (Paper.Ch1.warmupHorizon (nonvacuousWitnessArch.r_loc witnessTheta0)
        nonvacuousWitnessA3.r_act witnessSetting.opt.η
        (1 / 400) 1 0 nonvacuousWitnessA3.γ_target : ℝ) ≤ 25600001 := by
    dsimp only [nonvacuousWitnessA3]
    exact_mod_cast (by convert hTw_le using 2; dsimp [witnessSetting, witnessOpt]; norm_num)
  have hcap_nn : 0 ≤ nonvacuousWitnessArch.derivedStepGradCap :=
    nonvacuousWitnessArch.derivedStepGradCap_nn
  have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
  have hdiff0 : ‖vanillaParamsToEuclid witnessTheta0 -
      vanillaParamsToEuclid nonvacuousWitnessArch.θ_ref‖ = 0 := by
    dsimp [nonvacuousWitnessArch]; rw [sub_self, norm_zero]
  calc ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid nonvacuousWitnessArch.θ_ref‖ +
        (Paper.Ch1.warmupHorizon (nonvacuousWitnessArch.r_loc witnessTheta0)
          nonvacuousWitnessA3.r_act witnessSetting.opt.η
          (1 / 400) 1 0 nonvacuousWitnessA3.γ_target : ℝ) *
          (witnessSetting.opt.η * nonvacuousWitnessArch.derivedStepGradCap)
      ≤ 0 + 25600001 * (witnessSetting.opt.η * 13) := by rw [hdiff0]; gcongr
    _ ≤ nonvacuousWitnessArch.R_horizon := by
        dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]; norm_num

lemma witness_canonicalCumSteps_le :
    canonicalCumSteps nonvacuousWitnessArch witnessTheta0
      (fun _ => (2 : ℝ)) (fun _ => (1 / 125 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 ≤ 30000000 := by
  dsimp [canonicalCumSteps]; rw [zero_add]
  have hm0 : 2 ≤ nonvacuousWitnessArch.stageMarginObs 0 witnessTheta0 := witness_stageMarginObs_theta0_ge
  have hγ₀ : nonvacuousWitnessArch.γ₀ = 2 + 5 / 1000000 := rfl
  have hdrift :
      Paper.Math.Splitting.Multistage.discreteStageStepCount
        nonvacuousWitnessArch.γ₀ witnessSetting.opt.η
        (nonvacuousWitnessArch.stageMarginObs 0 witnessTheta0 -
          ((0 : ℕ) : ℝ) * (witnessSetting.opt.η * 0))
        ((1 / 125 : ℝ) / 4) ≤ 30000000 := by
    simp only [Nat.cast_zero, zero_mul, sub_zero]
    dsimp [Paper.Math.Splitting.Multistage.discreteStageStepCount, witnessSetting, witnessOpt]
    rw [hγ₀]; refine max_le (by norm_num) (Nat.ceil_le.mpr ?_)
    rw [div_le_iff₀ (by norm_num)]; linarith
  have hconf :
      Nat.ceil
        (2 * (witnessSetting.opt.η * 2) ^ 2 * Real.log (1 / (1 / 4 : ℝ)) /
          (witnessSetting.opt.η * ((1 / 125 : ℝ) / 4)) ^ 2) ≤ 30000000 := by
    have hlog4 : Real.log (1 / (1 / 4 : ℝ)) < 2 := by
      rw [one_div_one_div]
      have hexp1 : (2 : ℝ) < Real.exp 1 := lt_of_lt_of_le (by norm_num) witness_exp1_tight.1
      have hexp2 : (4 : ℝ) < Real.exp 2 := by
        rw [show (2 : ℝ) = (2 : ℕ) * 1 by norm_num, Real.exp_nat_mul]; nlinarith
      exact (Real.log_lt_log (by norm_num) hexp2).trans_eq (Real.log_exp 2)
    have hdenom_pos : 0 < (witnessSetting.opt.η * ((1 / 125 : ℝ) / 4)) ^ 2 := by
      dsimp [witnessSetting, witnessOpt]; positivity
    refine Nat.ceil_le.mpr ?_
    rw [div_le_iff₀ hdenom_pos]
    calc 2 * (witnessSetting.opt.η * 2) ^ 2 * Real.log (1 / (1 / 4 : ℝ))
        ≤ 2 * (witnessSetting.opt.η * 2) ^ 2 * 2 :=
          mul_le_mul_of_nonneg_left hlog4.le (by positivity)
      _ ≤ (30000000 : ℝ) * (witnessSetting.opt.η * ((1 / 125 : ℝ) / 4)) ^ 2 := by
          dsimp [witnessSetting, witnessOpt]; norm_num
  exact max_le hdrift hconf

lemma witness_a4_delta_noisy_bound
    (T : ℕ) (hT_pos : 0 < T) (hT_le : T ≤ 30000000) :
    let β_n : ℝ := nonvacuousWitnessArch.derivedNoisyStepLip / (witnessSetting.data.n_samples : ℝ)
    let Δ_noisy : ℝ :=
      (nonvacuousWitnessArch.γ_mem - nonvacuousWitnessArch.m_noisy_of witnessTheta0) -
        (T : ℝ) * (witnessSetting.opt.η * β_n)
    Real.exp
      (-(Δ_noisy ^ 2 /
        (2 * (T : ℝ) *
          (witnessSetting.opt.η * nonvacuousWitnessArch.derivedNoisyStepLip) ^ 2))) ≤
      1 / 4 := by
  have hLip_le := witness_derivedNoisyStepLip_le
  have hLip_nn : 0 ≤ nonvacuousWitnessArch.derivedNoisyStepLip := by
    dsimp only [VanillaStageArchitecture.derivedNoisyStepLip]; exact le_trans zero_le_one (le_max_left _ _)
  have hm0 := witness_m_noisy_theta0_le
  have hγm : nonvacuousWitnessArch.γ_mem = 0 := rfl
  have hn : (witnessSetting.data.n_samples : ℝ) = 2 := by dsimp [witnessSetting, witnessData]
  have hT_real_pos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT_pos
  have hT_real_le : (T : ℝ) ≤ 30000000 := by exact_mod_cast hT_le
  have hη_pos : 0 < witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
  dsimp only; rw [hn, hγm]
  have hdrift_le : (T : ℝ) * (witnessSetting.opt.η * (nonvacuousWitnessArch.derivedNoisyStepLip / 2)) ≤ 1 :=
    (mul_le_mul hT_real_le (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hLip_le (by norm_num)) hη_pos.le)
      (by positivity) (by norm_num)).trans (by dsimp [witnessSetting, witnessOpt]; norm_num)
  have hΔ_ge1 : (1 : ℝ) ≤ (0 - nonvacuousWitnessArch.m_noisy_of witnessTheta0) -
      (T : ℝ) * (witnessSetting.opt.η * (nonvacuousWitnessArch.derivedNoisyStepLip / 2)) := by linarith
  have hΔ_sq_ge1 : (1 : ℝ) ≤ ((0 - nonvacuousWitnessArch.m_noisy_of witnessTheta0) -
      (T : ℝ) * (witnessSetting.opt.η * (nonvacuousWitnessArch.derivedNoisyStepLip / 2))) ^ 2 := by nlinarith
  have hdenom_pos : 0 < 2 * (T : ℝ) * (witnessSetting.opt.η * nonvacuousWitnessArch.derivedNoisyStepLip) ^ 2 := by
    have hpos : 0 < nonvacuousWitnessArch.derivedNoisyStepLip := witness_derivedNoisyStepLip_pos nonvacuousWitnessArch
    positivity
  have hdenom_le : 2 * (T : ℝ) * (witnessSetting.opt.η * nonvacuousWitnessArch.derivedNoisyStepLip) ^ 2 ≤ 1 / 3 := by
    have hsq : (witnessSetting.opt.η * nonvacuousWitnessArch.derivedNoisyStepLip) ^ 2 ≤
        (witnessSetting.opt.η * 400) ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hη_pos.le hLip_nn) (mul_le_mul_of_nonneg_left hLip_le hη_pos.le) 2
    calc 2 * (T : ℝ) * (witnessSetting.opt.η * nonvacuousWitnessArch.derivedNoisyStepLip) ^ 2
        ≤ 2 * 30000000 * (witnessSetting.opt.η * 400) ^ 2 := by gcongr
      _ ≤ 1 / 3 := by dsimp [witnessSetting, witnessOpt]; norm_num
  refine witness_exp_neg_le_quarter ?_
  rw [le_div_iff₀ hdenom_pos]
  linarith

end
end
end Paper.CoherentFitting
