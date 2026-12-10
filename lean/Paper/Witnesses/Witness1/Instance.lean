module

public import Paper.Witnesses.Witness1.A4Helpers
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness1.Instance — Witness 1 A4 & Non-Vacuity Theorem

Instantiates `StandingAssumption4_DataLaplacian` (`nonvacuousWitnessA4`) and proves
`four_assumptions_nonvacuous_witness` via `vanilla_coherent_fitting_strict_four_assumptions`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete Standing Assumption (A4): 2-vertex complete graph `W = [[0,1],[1,0]]` with spectral
gap `lam_in = 4`, genuine backprop SNR `β_s = 1/125`, stage budget `N_stage 0 = 30000000`,
and stochastic `1/2` noisy dilution with `δ_noisy = 1/4`. -/
def nonvacuousWitnessA4 :
    StandingAssumption4_DataLaplacian witnessSetting nonvacuousWitnessArch
      nonvacuousWitnessA1 nonvacuousWitnessA3 where
  W_graph := Matrix.of ![![0, 1], ![1, 0]]
  hW_sym := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp
  lam_in := 4
  hlam_in_pos := by norm_num
  hpoincare_gap v hv := by
    have hv01 : v 0 + v 1 = 0 := by
      dsimp [Paper.Vanilla.expect, uniformPoolProb] at hv
      rw [Fin.sum_univ_two] at hv
      linarith
    have hv1 : v 1 = -v 0 := by linarith
    have hnorm : Paper.Ch4.l2NormSq (uniformPoolProb 2) v = (v 0) ^ 2 := by
      simp only [Paper.Ch4.l2NormSq, Paper.Ch4.l2Inner, uniformPoolProb, Fin.sum_univ_two]
      rw [hv1]
      ring
    have hinner :
        Paper.Ch4.l2Inner (uniformPoolProb 2) v
          (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb 2) (Matrix.of ![![0, 1], ![1, 0]]) v) =
          4 * (v 0) ^ 2 := by
      simp only [Paper.Ch4.l2Inner, Paper.Ch4.reversibleLaplacianLin, uniformPoolProb,
        LinearMap.coe_mk, AddHom.coe_mk, Fin.sum_univ_two, Matrix.of_apply,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [hv1]
      ring
    rw [hnorm, hinner]
  M_frob_sq := fun _ => 1 / 25000000
  a_min := 1 / 400
  ξ_bar := 0
  ha_min_pos := by norm_num
  hphase0_snr := by
    have hnorm : ‖nonvacuousWitnessArch.b_coh‖ = 1 := by
      dsimp [nonvacuousWitnessArch]
      rw [witness_single_norm, abs_one]
    rw [hnorm]
    dsimp [nonvacuousWitnessArch, nonvacuousWitnessA3]
    norm_num
  ha_gain_lb j θ B hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, nonvacuousWitnessArch] at hball
    have hp := witness_ball_bounds θ (hball.trans (by norm_num))
    have hd_lb : 79 / 100 ≤ witnessReadoutDiff θ j := by
      have hw0 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (0, j)⟩)
      have hw1 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (1, j)⟩)
      change -(1 / 10) ≤ (θ 1).W 0 j - (witnessTheta0 1).W 0 j ∧
        (θ 1).W 0 j - (witnessTheta0 1).W 0 j ≤ 1 / 10 at hw0
      change -(1 / 10) ≤ (θ 1).W 1 j - (witnessTheta0 1).W 1 j ∧
        (θ 1).W 1 j - (witnessTheta0 1).W 1 j ≤ 1 / 10 at hw1
      rcases witness_fin2_cases j with rfl | rfl <;>
      · dsimp [witnessTheta0] at hw0 hw1
        norm_num at hw0 hw1
        dsimp [witnessReadoutDiff]
        linarith
    have hq_lb : 1 / 250 ≤ witnessQ θ (B 0) := (hp.hq_bd (B 0)).1
    set uB := B 0
    have hx_lb : 1 ≤ witnessX uB 0 := by
      rcases witness_fin2_cases (B 0) with hB | hB <;> dsimp [uB] <;> rw [hB] <;>
        dsimp [witnessX] <;> norm_num
    have hg0 : vanillaFirstLayerUnitGrad witnessSetting j B θ 0 =
        -(witnessQ θ uB) * witnessReadoutDiff θ j * witnessX uB 0 := by
      change (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 = _
      rw [witness_mb_0W B θ j]
      exact hp.hg0_W uB j
    dsimp [VanillaStageArchitecture.a_gain_loc, vanillaAGainLoc, nonvacuousWitnessArch]
    have hb_norm : ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) :
        EuclideanSpace ℝ (Fin (witnessSetting.model.widths 0)))‖ = 1 := by
      change ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ = 1
      rw [witness_single_norm, abs_one]
    rw [witness_inner_single_right, hb_norm, one_pow, div_one]
    change (1 / 400 : ℝ) ≤ -(vanillaFirstLayerUnitGrad witnessSetting j B θ).ofLp 0
    rw [hg0]
    have hmul : (1 / 250 : ℝ) * (79 / 100) * 1 ≤
        witnessQ θ (B 0) * witnessReadoutDiff θ j * witnessX (B 0) 0 :=
      mul_le_mul (mul_le_mul hq_lb hd_lb (by norm_num) (by linarith)) hx_lb
        (by norm_num) (by positivity)
    linarith
  hξ_ub j θ B _ := by
    have h0 : nonvacuousWitnessArch.ξ_loc j θ B = 0 := by
      dsimp [VanillaStageArchitecture.ξ_loc, vanillaXiLoc, vanillaAGainLoc, nonvacuousWitnessArch]
      ext c
      have hc : c = (0 : Fin 1) := @Subsingleton.elim (Fin 1) _ c 0
      subst hc
      have hb_norm : ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) :
          EuclideanSpace ℝ (Fin (witnessSetting.model.widths 0)))‖ = 1 := by
        change ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ = 1
        rw [witness_single_norm, abs_one]
      simp only [PiLp.sub_apply, PiLp.neg_apply, PiLp.smul_apply, smul_eq_mul, PiLp.zero_apply]
      rw [witness_inner_single_right, hb_norm, one_pow, div_one, witness_single_apply_ofLp]
      change -(vanillaFirstLayerUnitGrad witnessSetting j B θ).ofLp 0 -
          -(vanillaFirstLayerUnitGrad witnessSetting j B θ).ofLp 0 * 1 = 0
      ring
    rw [h0, norm_zero]
  G_Δ := fun _ => 10
  g_self := fun _ => 1 / 125
  hg_self_pos _ := by norm_num
  M_buf := fun _ => 1
  hM_buf_pos _ := by norm_num
  hM_buf_le _ := by dsimp [nonvacuousWitnessArch]; norm_num
  hcat_buf s := by
    have hk :
        Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet witnessSetting.model.activation
          (nonvacuousWitnessArch.w_bar s) (vanillaDatasetInputEuclid witnessSetting)
          (inner ℝ (nonvacuousWitnessArch.u_coarse s) (nonvacuousWitnessArch.v₀ s))
          (nonvacuousWitnessArch.r_split s) 10 nonvacuousWitnessArch.R_x = 0 := by
      dsimp [nonvacuousWitnessArch, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
      rw [inner_zero_left, abs_zero]
      ring
    dsimp only [nonvacuousWitnessA1]
    change (1 : ℝ) *
        Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet witnessSetting.model.activation
          (nonvacuousWitnessArch.w_bar s) (vanillaDatasetInputEuclid witnessSetting)
          (inner ℝ (nonvacuousWitnessArch.u_coarse s) (nonvacuousWitnessArch.v₀ s))
          (nonvacuousWitnessArch.r_split s) 10 nonvacuousWitnessArch.R_x ≤ 1
    rw [hk, mul_zero]
    norm_num
  κ_pre := fun _ => 0
  hg_Δw_bd_loc s θ B hact := witness_a4_g_delta_w_bd s θ B hact
  hm_self_step_loc := witness_a4_m_self_step
  hm_pre_step_loc _ θ B hact := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
      VanillaStageArchitecture.Δw_of, nonvacuousWitnessArch] at hact ⊢
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 := hact.1
    erw [witness_subset_margin_clean θ, witness_subset_margin_clean (vanillaCESGDStep witnessSetting B θ),
      Finset.sum_eq_zero (fun u _ => witness_zero_coarse_perturb (vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ) (vanillaDatasetInputEuclid witnessSetting u)),
      Finset.sum_eq_zero (fun u _ => witness_zero_coarse_perturb (vanillaFirstLayerPairHalfDiff witnessSetting 0 1 (vanillaCESGDStep witnessSetting B θ)) (vanillaDatasetInputEuclid witnessSetting u))]
    simp only [zero_div, add_zero, mul_zero, sub_zero]
    have h0 := witness_step_margin_lower_bound θ B hball 0
    have h1 := witness_step_margin_lower_bound θ B hball 1
    have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    have hnn : 0 ≤ 2 * witnessSetting.opt.η * witnessQ θ (B 0) := by
      have := hq.1; positivity
    linarith
  hrepair s := by
    have hk :
        Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet witnessSetting.model.activation
          (nonvacuousWitnessArch.w_bar s) (vanillaDatasetInputEuclid witnessSetting)
          (inner ℝ (nonvacuousWitnessArch.u_coarse s) (nonvacuousWitnessArch.v₀ s))
          (nonvacuousWitnessArch.r_split s) 10 nonvacuousWitnessArch.R_x = 0 := by
      dsimp [nonvacuousWitnessArch, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
      rw [inner_zero_left, abs_zero]
      ring
    change Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet witnessSetting.model.activation
      (nonvacuousWitnessArch.w_bar s) (vanillaDatasetInputEuclid witnessSetting)
      (inner ℝ (nonvacuousWitnessArch.u_coarse s) (nonvacuousWitnessArch.v₀ s))
      (nonvacuousWitnessArch.r_split s) 10 nonvacuousWitnessArch.R_x ≤ _
    rw [hk]
    have hlt1 : Paper.Math.Splitting.Multistage.ceProb 1 < 1 := by
      unfold Paper.Math.Splitting.Multistage.ceProb
      rw [inv_lt_one_iff₀]
      right
      linarith [Real.exp_pos (-1 : ℝ)]
    exact mul_nonneg (by norm_num) (sub_nonneg.mpr hlt1.le)
  u_dir := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hu_dir_bd _ := by
    change ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ ≤ 1
    rw [witness_single_norm, abs_one]
  G_stage := fun _ => 2
  hG_stage_pos _ := by norm_num
  g_pool := fun _ θ u => EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ u)
  hg_pool_bd _ θ u hact := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      nonvacuousWitnessArch] at hact ⊢
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 := hact.1
    have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd u
    change ‖(EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ u) : EuclideanSpace ℝ (Fin 1))‖ ≤ 2
    rw [witness_single_norm, abs_of_nonneg (by linarith [hq.1])]
    linarith [hq.2]
  hdirichlet_frob s θ hact := witness_a4_dirichlet_frob s θ hact
  hm_dir_step_loc s θ B hact hlt := witness_a4_m_dir_step s θ B hact hlt
  β_s := fun _ => 1 / 125
  hβ_s_pos _ := by norm_num
  hcoh_sig s θ hact _ := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      nonvacuousWitnessArch] at hact
    have hp := witness_ball_bounds θ (hact.1.trans (by norm_num))
    have hq0 := (hp.hq_bd 0).1
    have hq1 := (hp.hq_bd 1).1
    dsimp [nonvacuousWitnessArch, Paper.Vanilla.vecMean, uniformPoolProb]
    rw [Fin.sum_univ_two]
    change (1 / 125 : ℝ) ≤
      inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
        ((2⁻¹ : ℝ) • EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0) +
          (2⁻¹ : ℝ) • EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1))
    rw [PiLp.inner_apply, Fin.sum_univ_one]
    simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    rw [witness_single_apply_ofLp, witness_single_apply_ofLp, witness_single_apply_ofLp]
    change 1 / 125 ≤ (2⁻¹ * (2 * witnessQ θ 0) + 2⁻¹ * (2 * witnessQ θ 1)) * 1
    linarith
  hdouble_supp_snr _ := by
    dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]
    have hsq : Real.sqrt ((1 / 25000000 : ℝ) / (4 * 1)) = 1 / 10000 := by
      rw [show (1 / 25000000 : ℝ) / (4 * 1) = (1 / 10000 : ℝ) ^ 2 by norm_num,
        Real.sqrt_sq (by norm_num)]
    rw [Nat.cast_one, hsq]
    norm_num
  L_trans := fun _ => 0
  hL_trans_nn _ := le_rfl
  hcat_trans _ := by dsimp [nonvacuousWitnessA1]; norm_num
  hs_surv_loc _ θ B hact := by
    dsimp only [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      nonvacuousWitnessArch, nonvacuousWitnessA3] at hact ⊢
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 := hact.1
    have hp := witness_ball_bounds θ (hball.trans (by norm_num))
    have hq := hp.hq_bd (B 0)
    have hz := hp.hz0_bd 0 (B 0)
    have hg10 : (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 0 =
        -(witnessQ θ (B 0)) * witnessZ0 θ 0 (B 0) := by
      rw [witness_mb_1W B θ 0 0]
      exact hp.hg1_W0 (B 0) 0
    have hstep : (vanillaCESGDStep witnessSetting B θ 1).W 0 0 =
        (θ 1).W 0 0 + witnessSetting.opt.η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      change (θ 1).W 0 0 - witnessSetting.opt.η *
        (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 0 = _
      rw [hg10]; ring
    rw [mul_zero, sub_zero, one_mul, hstep]
    have hnn : 0 ≤ witnessSetting.opt.η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
      have := hq.1; have := hz.1; positivity
    linarith
  L_M := 10
  hv_M_lip m θ j hball := by
    dsimp only [VanillaStageArchitecture.InHorizonBall, VanillaStageArchitecture.v_M_of,
      nonvacuousWitnessArch] at hball ⊢
    exact witness_hv_M_lip m θ j hball
  δ_stage := 1 / 4
  hδ_stage_pos := by norm_num
  hTwarm_ball_budget := witness_a4_Twarm_budget
  hball_horizon_budget := by
    have hcap := witness_derivedStepGradCap_le_13
    have hT := witness_canonicalCumSteps_le
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    have hdiff0 :
        ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid nonvacuousWitnessArch.θ_ref‖ = 0 := by
      dsimp [nonvacuousWitnessArch]
      rw [sub_self, norm_zero]
    calc ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid nonvacuousWitnessArch.θ_ref‖ +
          ((canonicalCumSteps nonvacuousWitnessArch witnessTheta0
              (fun _ => (2 : ℝ)) (fun _ => (1 / 125 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 +
            2 : ℕ) : ℝ) *
            (witnessSetting.opt.η * nonvacuousWitnessArch.derivedStepGradCap)
        ≤ 0 + (((30000000 : ℕ) + 2 : ℕ) : ℝ) * (witnessSetting.opt.η * 13) := by
          rw [hdiff0]
          have hηcap_nn : 0 ≤ witnessSetting.opt.η * nonvacuousWitnessArch.derivedStepGradCap :=
            mul_nonneg hη_nn (vanillaBallGradBound_nonneg _ _ _ _)
          gcongr
      _ ≤ nonvacuousWitnessArch.R_horizon := by
          dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]; norm_num
  htube_horizon_budget s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    have hcap := witness_derivedStepGradCap_le_13
    have hT := witness_canonicalCumSteps_le
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    have horth0 :
        ‖Paper.Math.DynamicEoS.orthComplProj
          (nonvacuousWitnessArch.U (0 : Fin 1).castSucc)
          (vanillaParamsToEuclid witnessTheta0)‖ ≤ 1 / 50 := by
      dsimp [nonvacuousWitnessArch]
      exact witness_theta0_orthCompl_le
    calc ‖Paper.Math.DynamicEoS.orthComplProj
            (nonvacuousWitnessArch.U (0 : Fin 1).castSucc)
            (vanillaParamsToEuclid witnessTheta0)‖ +
          ((canonicalCumSteps nonvacuousWitnessArch witnessTheta0
              (fun _ => (2 : ℝ)) (fun _ => (1 / 125 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 +
            2 : ℕ) : ℝ) *
            (witnessSetting.opt.η * nonvacuousWitnessArch.derivedStepGradCap)
        ≤ (1 / 50 : ℝ) + (((30000000 : ℕ) + 2 : ℕ) : ℝ) * (witnessSetting.opt.η * 13) := by
          have hηcap_nn : 0 ≤ witnessSetting.opt.η * nonvacuousWitnessArch.derivedStepGradCap :=
            mul_nonneg hη_nn (vanillaBallGradBound_nonneg _ _ _ _)
          gcongr
      _ ≤ nonvacuousWitnessArch.δ_tube (0 : Fin 1).castSucc := by
          dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]; norm_num
  hnoisy_exp_dilution θ hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, nonvacuousWitnessArch] at hball
    have hdiff_le : ∀ B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples,
        nonvacuousWitnessArch.noisyMarginStepDiff θ B ≤ 0 := by
      intro B
      dsimp [VanillaStageArchitecture.noisyMarginStepDiff, VanillaStageArchitecture.m_noisy_of,
        nonvacuousWitnessArch]
      erw [witness_subset_margin_noisy (vanillaCESGDStep witnessSetting B θ),
        witness_subset_margin_noisy θ]
      have h0 := witness_step_margin_lower_bound θ B hball 0
      have h1 := witness_step_margin_lower_bound θ B hball 1
      have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
      have hnn : 0 ≤ 2 * witnessSetting.opt.η * witnessQ θ (B 0) := by
        have := hq.1
        have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
        positivity
      linarith
    have hsum_le :
        (∑ B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples,
          Paper.Ch5.finitePoolBatchProb witnessSetting.data.n_samples
            witnessSetting.opt.batchSize B *
            nonvacuousWitnessArch.noisyMarginStepDiff θ B) ≤ 0 :=
      Finset.sum_nonpos fun B _ =>
        mul_nonpos_of_nonneg_of_nonpos
          (by dsimp [Paper.Ch5.finitePoolBatchProb]; positivity)
          (hdiff_le B)
    have hLip1 : (1 : ℝ) ≤ nonvacuousWitnessArch.derivedNoisyStepLip := by
      dsimp only [VanillaStageArchitecture.derivedNoisyStepLip]
      exact le_max_left _ _
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    have hrhs_nn :
        0 ≤ witnessSetting.opt.η *
          (nonvacuousWitnessArch.derivedNoisyStepLip / (witnessSetting.data.n_samples : ℝ)) := by
      have h0 : 0 ≤ nonvacuousWitnessArch.derivedNoisyStepLip := by linarith
      positivity
    exact hsum_le.trans hrhs_nn
  hpool_capacity := by
    have hLip := witness_derivedNoisyStepLip_le
    have hT := witness_canonicalCumSteps_le
    have hm0 := witness_m_noisy_theta0_le
    have hγm : nonvacuousWitnessArch.γ_mem = 0 := rfl
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    have hLip_nn : 0 ≤ nonvacuousWitnessArch.derivedNoisyStepLip := by
      dsimp only [VanillaStageArchitecture.derivedNoisyStepLip]
      exact (le_trans zero_le_one (le_max_left _ _))
    have hLHS :
        2 * ((canonicalCumSteps nonvacuousWitnessArch witnessTheta0
              (fun _ => (2 : ℝ)) (fun _ => (1 / 125 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 : ℕ) :
            ℝ) * (witnessSetting.opt.η * nonvacuousWitnessArch.derivedNoisyStepLip) ≤
          2 * ((30000000 : ℕ) : ℝ) * (witnessSetting.opt.η * 400) := by
      gcongr
    have hLHS_lt : 2 * ((30000000 : ℕ) : ℝ) * (witnessSetting.opt.η * 400) < 4 := by
      dsimp [witnessSetting, witnessOpt]; norm_num
    have hn : (witnessSetting.data.n_samples : ℝ) = 2 := by
      dsimp [witnessSetting, witnessData]
    rw [hn, hγm]
    linarith

open Classical

private lemma witness1_joint_good_prob_ge
    (setting : VanillaSetting)
    (arch : VanillaStageArchitecture setting 1)
    (θ₀ : VanillaParams setting.model)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples
        setting.opt.batchSize) A4.totalSteps
    let jointGood := Finset.univ.filter (fun ω =>
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.InStageActive 0 (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      (∃ (k : ℕ) (hk : k ≤ A4.totalSteps),
        arch.γ₀ ≤ arch.stageMarginObs 0
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
    1 - ((1 : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGood, P_tot ω := by
  intro P_tot jointGood
  let jointGoodFull : Finset (Fin A4.totalSteps →
      Fin setting.opt.batchSize → Fin setting.data.n_samples) :=
    Finset.univ.filter (fun ω =>
      (∀ s : Fin 1,
        (∃ (t_hit : ℕ) (ht : t_hit ≤ A4.totalSteps),
          A4.cumSteps s.val ≤ t_hit ∧
          t_hit ≤ A4.cumSteps (s.val + 1) ∧
          arch.γ₀ ≤ arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
        (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t →
          ∀ (ht_end : t ≤ A4.totalSteps),
            A4.M_buf s - setting.opt.η * A4.concreteKappaRet s ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps) (s : Fin 1),
        arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)))
  have hmaster_joint :
      1 - (((1 : ℕ) : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGoodFull, P_tot ω :=
    (vanilla_coherent_fitting_strict_four_assumptions
      setting θ₀ arch A2 A1 A3 A4).2.2.2.2.2.2.2.1.2.2.2.1
  have hP_nn : ∀ ω, 0 ≤ P_tot ω := fun ω =>
    prodProb_nonneg (fun B => by dsimp [Paper.Ch5.finitePoolBatchProb]; positivity)
      A4.totalSteps ω
  have hsub : jointGoodFull ⊆ jointGood := by
    intro ω hω
    dsimp only [jointGoodFull] at hω
    dsimp only [jointGood]
    rw [Finset.mem_filter] at hω ⊢
    refine ⟨Finset.mem_univ ω, ?_⟩
    obtain ⟨hstages, hnoisy, hactive⟩ := hω.2
    obtain ⟨⟨k_hit, hk_hit, _, _, hhit_ge⟩, _⟩ := hstages 0
    exact ⟨fun t ht => hactive t ht 0, ⟨k_hit, hk_hit, hhit_ge⟩, hnoisy⟩
  calc 1 - ((1 : ℝ) * A4.δ_stage + A4.δ_noisy)
      = 1 - (((1 : ℕ) : ℝ) * A4.δ_stage + A4.δ_noisy) := by norm_num
    _ ≤ ∑ ω ∈ jointGoodFull, P_tot ω := hmaster_joint
    _ ≤ ∑ ω ∈ jointGood, P_tot ω :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub fun ω _ _ => hP_nn ω

/-- Direct application of `vanilla_coherent_fitting_strict_four_assumptions` to the concrete
2-layer ReLU witness (`witnessSetting`, `witnessTheta0`, `nonvacuousWitnessArch`,
`nonvacuousWitnessA1..A4`). -/
theorem nonvacuous_witness_joint_success :
    1 ≤ witnessSetting.model.depth ∧
    witnessSetting.model.activation = .relu ∧
    2 ≤ nonvacuousWitnessArch.k_copy ∧
    (∀ u : Fin witnessSetting.data.n_samples, vanillaDatasetInputEuclid witnessSetting u ≠ 0) ∧
    witnessSetting.data.X ⟨0, Nat.lt_of_lt_of_le (by decide) witnessSetting.data.hn_samples⟩ ≠
      witnessSetting.data.X ⟨1, witnessSetting.data.hn_samples⟩ ∧
    vanillaEuclidMiniBatchCEGrad witnessSetting (nonvacuousWitnessA2.b₁ 0)
      (vanillaParamsToEuclid witnessTheta0) ≠ 0 ∧
    (∀ θ : VanillaParams witnessSetting.model,
      nonvacuousWitnessArch.stageMarginObs 0 θ =
        (∑ u : Fin witnessSetting.data.n_samples,
          (vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨0, witnessSetting.model.hd_out⟩ -
            vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨1 % witnessSetting.model.widths (Fin.last (witnessSetting.model.depth + 1)),
                Nat.mod_lt 1 witnessSetting.model.hd_out⟩)) /
          (witnessSetting.data.n_samples : ℝ)) ∧
    0 < nonvacuousWitnessA4.β_s 0 ∧
    (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * nonvacuousWitnessA4.δ_stage + nonvacuousWitnessA4.δ_noisy) ∧
    (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb witnessSetting.data.n_samples
        witnessSetting.opt.batchSize) nonvacuousWitnessA4.totalSteps
     let jointGood := Finset.univ.filter (fun ω =>
       (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
         nonvacuousWitnessArch.InStageActive 0
           (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht)) ∧
       (∃ (k : ℕ) (hk : k ≤ nonvacuousWitnessA4.totalSteps),
         nonvacuousWitnessArch.γ₀ ≤ nonvacuousWitnessArch.stageMarginObs 0
           (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω k hk)) ∧
       (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
         nonvacuousWitnessArch.m_noisy_of
           (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht) <
           nonvacuousWitnessArch.γ_mem))
     (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
  -- Joint probability lower bound comes directly from `nonvacuous_witness_master_joint`
  have hx_ne0 : ∀ u : Fin witnessSetting.data.n_samples,
      vanillaDatasetInputEuclid witnessSetting u ≠ 0 := by
    intro u h
    have h0 := congrArg (fun v : VanillaInputEuclid witnessSetting => v 0) h
    fin_cases u <;> dsimp [vanillaDatasetInputEuclid, witnessX] at h0 <;> norm_num at h0
  have hx_distinct : witnessSetting.data.X 0 ≠ witnessSetting.data.X 1 := by
    intro h
    have h0 := congrArg (fun f : Fin 1 → ℝ => f 0) h
    dsimp [witnessX] at h0
    norm_num at h0
  have hgrad_ne0 :
      vanillaEuclidMiniBatchCEGrad witnessSetting (nonvacuousWitnessA2.b₁ 0)
        (vanillaParamsToEuclid witnessTheta0) ≠ 0 := by
    intro h
    have h0 := congrArg (fun v : VanillaParamSpace witnessSetting.model => v ⟨1, Sum.inr 1⟩) h
    have hp := witness_ball_bounds witnessTheta0 (by rw [sub_self, norm_zero]; norm_num)
    have hg1 :
        vanillaEuclidMiniBatchCEGrad witnessSetting (nonvacuousWitnessA2.b₁ 0)
          (vanillaParamsToEuclid witnessTheta0) ⟨1, Sum.inr 1⟩ =
          witnessQ witnessTheta0 0 := by
      rw [witness_euclid_mb_1b (nonvacuousWitnessA2.b₁ 0) witnessTheta0 1]
      exact hp.hg1_b1 0
    have hq_pos : 0 < witnessQ witnessTheta0 0 :=
      lt_of_lt_of_le (by norm_num) (hp.hq_bd 0).1
    rw [hg1, PiLp.zero_apply] at h0
    linarith
  have hmargin_id : ∀ θ : VanillaParams witnessSetting.model,
      nonvacuousWitnessArch.stageMarginObs 0 θ =
        (∑ u : Fin witnessSetting.data.n_samples,
          (vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨0, witnessSetting.model.hd_out⟩ -
            vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨1 % witnessSetting.model.widths (Fin.last (witnessSetting.model.depth + 1)),
                Nat.mod_lt 1 witnessSetting.model.hd_out⟩)) /
          (witnessSetting.data.n_samples : ℝ) := by
    intro θ
    dsimp [VanillaStageArchitecture.stageMarginObs, nonvacuousWitnessArch, vanillaSubsetMargin]
    erw [Finset.sum_eq_zero (fun u _ => witness_zero_coarse_perturb (vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ) (vanillaDatasetInputEuclid witnessSetting u))]
    simp only [zero_div, add_zero]
    rfl
  have hδn_le : nonvacuousWitnessA4.δ_noisy ≤ 1 / 4 := by
    dsimp only [StandingAssumption4_DataLaplacian.δ_noisy,
      StandingAssumption4_DataLaplacian.β_noisy]
    by_cases h0 : nonvacuousWitnessA4.totalSteps = 0
    · rw [ite_eq_left h0]; norm_num
    · rw [ite_eq_right h0]
      have hT_le : nonvacuousWitnessA4.totalSteps ≤ 30000000 := by
        dsimp [StandingAssumption4_DataLaplacian.totalSteps,
          StandingAssumption4_DataLaplacian.cumSteps, nonvacuousWitnessA4]
        exact witness_canonicalCumSteps_le
      exact witness_a4_delta_noisy_bound nonvacuousWitnessA4.totalSteps
        (Nat.pos_of_ne_zero h0) hT_le
  have hjoint_prob :
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb witnessSetting.data.n_samples
          witnessSetting.opt.batchSize) nonvacuousWitnessA4.totalSteps
       let jointGood := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
           nonvacuousWitnessArch.InStageActive 0
             (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht)) ∧
         (∃ (k : ℕ) (hk : k ≤ nonvacuousWitnessA4.totalSteps),
           nonvacuousWitnessArch.γ₀ ≤ nonvacuousWitnessArch.stageMarginObs 0
             (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω k hk)) ∧
         (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
           nonvacuousWitnessArch.m_noisy_of
             (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht) <
             nonvacuousWitnessArch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
    have hlower :
        (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * nonvacuousWitnessA4.δ_stage + nonvacuousWitnessA4.δ_noisy) := by
      have hδs : nonvacuousWitnessA4.δ_stage = 1 / 4 := rfl
      linarith
    exact hlower.trans
      (witness1_joint_good_prob_ge witnessSetting nonvacuousWitnessArch witnessTheta0
        nonvacuousWitnessA2 nonvacuousWitnessA1 nonvacuousWitnessA3 nonvacuousWitnessA4)
  refine ⟨le_rfl, rfl, le_rfl, hx_ne0, hx_distinct, hgrad_ne0, hmargin_id, ?_, ?_, hjoint_prob⟩
  · dsimp [nonvacuousWitnessA4]; norm_num
  · have hδs : nonvacuousWitnessA4.δ_stage = 1 / 4 := rfl
    linarith

/-- Existential Non-Vacuity Witness Theorem for `vanilla_coherent_fitting_strict_four_assumptions`:
all hypotheses of the strictly 4-assumption theorem are jointly satisfied on a genuine
2-layer ReLU MLP (`depth ≥ 1`, `k_copy ≥ 2`, non-zero distinct data, non-zero CE gradient at
`θ₀`, true empirical logit margin observable `stageMarginObs`, positive SNR `β_s 0 > 0`, and
joint trajectory tube + hitting + non-memorization probability `≥ 1/2`). -/
theorem four_assumptions_nonvacuous_witness :
    ∃ (setting : VanillaSetting)
      (θ₀ : VanillaParams setting.model)
      (arch : VanillaStageArchitecture setting 1)
      (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
      (A1 : StandingAssumption1_StepSize setting arch A2)
      (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
      (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3),
      1 ≤ setting.model.depth ∧
      setting.model.activation = .relu ∧
      2 ≤ arch.k_copy ∧
      (∀ u : Fin setting.data.n_samples, vanillaDatasetInputEuclid setting u ≠ 0) ∧
      setting.data.X ⟨0, Nat.lt_of_lt_of_le (by decide) setting.data.hn_samples⟩ ≠
        setting.data.X ⟨1, setting.data.hn_samples⟩ ∧
      vanillaEuclidMiniBatchCEGrad setting (A2.b₁ 0) (vanillaParamsToEuclid θ₀) ≠ 0 ∧
      (∀ θ : VanillaParams setting.model,
        arch.stageMarginObs 0 θ =
          (∑ u : Fin setting.data.n_samples,
            (vanillaLogits setting.model θ (setting.data.X u) ⟨0, setting.model.hd_out⟩ -
              vanillaLogits setting.model θ (setting.data.X u)
                ⟨1 % setting.model.widths (Fin.last (setting.model.depth + 1)),
                  Nat.mod_lt 1 setting.model.hd_out⟩)) /
            (setting.data.n_samples : ℝ)) ∧
      0 < A4.β_s 0 ∧
      (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * A4.δ_stage + A4.δ_noisy) ∧
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples
          setting.opt.batchSize) A4.totalSteps
       let jointGood := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
           arch.InStageActive 0 (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
         (∃ (k : ℕ) (hk : k ≤ A4.totalSteps),
           arch.γ₀ ≤ arch.stageMarginObs 0
             (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)) ∧
         (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
           arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) :=
  ⟨witnessSetting, witnessTheta0, nonvacuousWitnessArch,
    nonvacuousWitnessA2, nonvacuousWitnessA1, nonvacuousWitnessA3, nonvacuousWitnessA4,
    nonvacuous_witness_joint_success⟩


end
end
end Paper.CoherentFitting
