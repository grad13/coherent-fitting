module

public import Paper.Witnesses.TwoClassTanh.A4Helpers
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Instance — `.tanh` Witness A4 & Non-Vacuity Theorem

Instantiates `StandingAssumption4_DataLaplacian` (`tanhWitnessA4`) and proves
`nonvacuous_tanh_witness_joint_success` and `four_assumptions_tanh_nonvacuous_witness` via
`vanilla_coherent_fitting_strict_four_assumptions`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete Standing Assumption (A4) for the `.tanh` witness: 2-vertex complete graph with
spectral gap `lam_in = 4`, SNR `β_s = 1/50`, horizon `N_stage 0 ≤ 10000000`, `G_ball = 10`,
`L_noisy_ball = 220`, and `δ_noisy ≤ 1/4`. -/
def tanhWitnessA4 :
    StandingAssumption4_DataLaplacian tanhSetting tanhWitnessArch
      tanhWitnessA1 tanhWitnessA3 where
  W_graph := Matrix.of ![![0, 1], ![1, 0]]
  hW_sym := by ext i j; fin_cases i <;> fin_cases j <;> simp
  lam_in := 4
  hlam_in_pos := by norm_num
  hpoincare_gap v hv := by
    have hv01 : v 0 + v 1 = 0 := by
      dsimp [Paper.Vanilla.expect, uniformPoolProb] at hv
      rw [Fin.sum_univ_two] at hv; linarith only [hv]
    have hv1 : v 1 = -v 0 := by linarith only [hv01]
    have hnorm : Paper.Ch4.l2NormSq (uniformPoolProb 2) v = (v 0) ^ 2 := by
      simp only [Paper.Ch4.l2NormSq, Paper.Ch4.l2Inner, uniformPoolProb, Fin.sum_univ_two]
      rw [hv1]; ring
    have hinner :
        Paper.Ch4.l2Inner (uniformPoolProb 2) v
          (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb 2) (Matrix.of ![![0, 1], ![1, 0]]) v) =
          4 * (v 0) ^ 2 := by
      simp only [Paper.Ch4.l2Inner, Paper.Ch4.reversibleLaplacianLin, uniformPoolProb,
        LinearMap.coe_mk, AddHom.coe_mk, Fin.sum_univ_two, Matrix.of_apply,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [hv1]; ring
    rw [hnorm, hinner]
  M_frob_sq := fun _ => 1 / 25000000
  a_min := 1 / 600
  ξ_bar := 0
  ha_min_pos := by norm_num
  hphase0_snr := by
    have hnorm : ‖tanhWitnessArch.b_coh‖ = 1 := by
      dsimp [tanhWitnessArch]; rw [witness_single_norm, abs_one]
    rw [hnorm]; dsimp [tanhWitnessArch, tanhWitnessA3]; norm_num
  ha_gain_lb j θ B hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hball
    have hp := tanh_ball_bounds θ (hball.trans (by norm_num))
    have hd_lb : 3 / 5 ≤ tanhReadoutDiff θ j := (hp.hd_bd j).1
    have hq_lb : 1 / 82 ≤ tanhQ θ (B 0) := (hp.hq_bd (B 0)).1
    have hs_lb : 1 / 4 ≤ tanhS0 θ j (B 0) := (hp.hs0_bd j (B 0)).1
    set uB := B 0
    have hx_lb : 1 ≤ tanhX uB 0 := by
      rcases witness_fin2_cases (B 0) with hB | hB <;> dsimp [uB] <;> rw [hB] <;>
        dsimp [tanhX] <;> norm_num
    have hg0 : vanillaFirstLayerUnitGrad tanhSetting j B θ 0 =
        -(tanhQ θ uB) * tanhReadoutDiff θ j * tanhS0 θ j uB * tanhX uB 0 := by
      change (vanillaMiniBatchCEGrad tanhSetting B θ 0).W j 0 = _
      rw [tanh_mb_0W B θ j]; exact hp.hg0_W uB j
    dsimp [VanillaStageArchitecture.a_gain_loc, vanillaAGainLoc, tanhWitnessArch]
    have hb_norm : ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) :
        EuclideanSpace ℝ (Fin (tanhSetting.model.widths 0)))‖ = 1 := by
      change ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ = 1
      rw [witness_single_norm, abs_one]
    rw [witness_inner_single_right, hb_norm, one_pow, div_one]
    change (1 / 600 : ℝ) ≤ -(vanillaFirstLayerUnitGrad tanhSetting j B θ).ofLp 0
    rw [hg0]
    have hmul : (1 / 82 : ℝ) * (3 / 5) * (1 / 4) * 1 ≤
        tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) * tanhX (B 0) 0 :=
      mul_le_mul (mul_le_mul (mul_le_mul hq_lb hd_lb (by norm_num) (by linarith only [hq_lb]))
        hs_lb (by norm_num) (by positivity)) hx_lb (by norm_num) (by positivity)
    linarith only [hmul]
  hξ_ub j θ B _ := by
    have h0 : tanhWitnessArch.ξ_loc j θ B = 0 := by
      dsimp [VanillaStageArchitecture.ξ_loc, vanillaXiLoc, vanillaAGainLoc, tanhWitnessArch]
      ext c
      obtain rfl : c = (0 : Fin 1) := @Subsingleton.elim (Fin 1) _ c 0
      have hb_norm : ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) :
          EuclideanSpace ℝ (Fin (tanhSetting.model.widths 0)))‖ = 1 := by
        change ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ = 1
        rw [witness_single_norm, abs_one]
      simp only [PiLp.sub_apply, PiLp.neg_apply, PiLp.smul_apply, smul_eq_mul, PiLp.zero_apply]
      rw [witness_inner_single_right, hb_norm, one_pow, div_one, witness_single_apply_ofLp]
      change -(vanillaFirstLayerUnitGrad tanhSetting j B θ).ofLp 0 -
          -(vanillaFirstLayerUnitGrad tanhSetting j B θ).ofLp 0 * 1 = 0
      ring
    rw [h0, norm_zero]
  G_Δ := fun _ => 10
  g_self := fun _ => 1 / 50
  hg_self_pos _ := by norm_num
  M_buf := fun _ => 1 / 2
  hM_buf_pos _ := by norm_num
  hM_buf_le _ := by dsimp [tanhWitnessArch]; linarith only [tanh_theta0_margin_ge]
  hcat_buf s := by
    have hk :
        Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet tanhSetting.model.activation
          (tanhWitnessArch.w_bar s) (vanillaDatasetInputEuclid tanhSetting)
          (inner ℝ (tanhWitnessArch.u_coarse s) (tanhWitnessArch.v₀ s))
          (tanhWitnessArch.r_split s) 10 tanhWitnessArch.R_x = 0 := by
      dsimp [tanhWitnessArch, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
      rw [inner_zero_left, abs_zero]; ring
    dsimp only [tanhWitnessA1]
    change (1 / 500 : ℝ) *
        Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet tanhSetting.model.activation
          (tanhWitnessArch.w_bar s) (vanillaDatasetInputEuclid tanhSetting)
          (inner ℝ (tanhWitnessArch.u_coarse s) (tanhWitnessArch.v₀ s))
          (tanhWitnessArch.r_split s) 10 tanhWitnessArch.R_x ≤ 1 / 2
    rw [hk, mul_zero]; norm_num
  κ_pre := fun _ => 0
  hg_Δw_bd_loc := tanh_a4_g_delta_w_bd
  hm_self_step_loc := tanh_a4_m_self_step
  hm_pre_step_loc _ θ B hact := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
      VanillaStageArchitecture.Δw_of, tanhWitnessArch] at hact ⊢
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 :=
      hact.1.trans (by norm_num)
    erw [tanh_subset_margin_clean θ, tanh_subset_margin_clean (vanillaCESGDStep tanhSetting B θ),
      Finset.sum_eq_zero (fun u _ => tanh_zero_coarse_perturb (vanillaFirstLayerPairHalfDiff tanhSetting 0 1 θ)
        (vanillaDatasetInputEuclid tanhSetting u)),
      Finset.sum_eq_zero (fun u _ => tanh_zero_coarse_perturb
        (vanillaFirstLayerPairHalfDiff tanhSetting 0 1 (vanillaCESGDStep tanhSetting B θ))
        (vanillaDatasetInputEuclid tanhSetting u))]
    simp only [zero_div, add_zero, mul_zero, sub_zero]
    have h0 := tanh_step_margin_lower_bound θ B hball 0
    have h1 := tanh_step_margin_lower_bound θ B hball 1
    have hq := (tanh_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
    have hη_nn : 0 ≤ tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
    have hnn : 0 ≤ 2 * tanhSetting.opt.η * tanhQ θ (B 0) := by have := hq.1; positivity
    linarith only [h0, h1, hnn]
  hrepair s := by
    have hk :
        Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet tanhSetting.model.activation
          (tanhWitnessArch.w_bar s) (vanillaDatasetInputEuclid tanhSetting)
          (inner ℝ (tanhWitnessArch.u_coarse s) (tanhWitnessArch.v₀ s))
          (tanhWitnessArch.r_split s) 10 tanhWitnessArch.R_x = 0 := by
      dsimp [tanhWitnessArch, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
      rw [inner_zero_left, abs_zero]; ring
    change Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet tanhSetting.model.activation
      (tanhWitnessArch.w_bar s) (vanillaDatasetInputEuclid tanhSetting)
      (inner ℝ (tanhWitnessArch.u_coarse s) (tanhWitnessArch.v₀ s))
      (tanhWitnessArch.r_split s) 10 tanhWitnessArch.R_x ≤ _
    rw [hk]
    have hlt1 : Paper.Math.Splitting.Multistage.ceProb (1 / 2) < 1 := by
      unfold Paper.Math.Splitting.Multistage.ceProb
      rw [inv_lt_one_iff₀]; right; linarith only [Real.exp_pos (-(1 / 2 : ℝ))]
    exact mul_nonneg (by norm_num) (sub_nonneg.mpr hlt1.le)
  u_dir := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hu_dir_bd _ := by
    change ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ ≤ 1
    rw [witness_single_norm, abs_one]
  G_stage := fun _ => 2
  hG_stage_pos _ := by norm_num
  g_pool := fun _ θ u => EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ u)
  hg_pool_bd _ θ u hact := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      tanhWitnessArch] at hact ⊢
    have hq := (tanh_ball_bounds θ (hact.1.trans (by norm_num))).hq_bd u
    change ‖(EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ u) : EuclideanSpace ℝ (Fin 1))‖ ≤ 2
    rw [witness_single_norm, abs_of_nonneg (by linarith only [hq.1])]; linarith only [hq.2]
  hdirichlet_frob := tanh_a4_dirichlet_frob
  hm_dir_step_loc := tanh_a4_m_dir_step
  β_s := fun _ => 1 / 50
  hβ_s_pos _ := by norm_num
  hcoh_sig s θ hact _ := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      tanhWitnessArch] at hact
    have hp := tanh_ball_bounds θ (hact.1.trans (by norm_num))
    have hq0 := (hp.hq_bd 0).1; have hq1 := (hp.hq_bd 1).1
    dsimp [tanhWitnessArch, Paper.Vanilla.vecMean, uniformPoolProb]
    rw [Fin.sum_univ_two]
    change (1 / 50 : ℝ) ≤
      inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
        ((2⁻¹ : ℝ) • EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 0) +
          (2⁻¹ : ℝ) • EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 1))
    rw [PiLp.inner_apply, Fin.sum_univ_one]
    simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    rw [witness_single_apply_ofLp, witness_single_apply_ofLp, witness_single_apply_ofLp]
    change 1 / 50 ≤ (2⁻¹ * (2 * tanhQ θ 0) + 2⁻¹ * (2 * tanhQ θ 1)) * 1
    linarith only [hq0, hq1]
  hdouble_supp_snr _ := by
    dsimp [tanhWitnessArch, tanhSetting, tanhOpt]
    have hsq : Real.sqrt ((1 / 25000000 : ℝ) / (4 * 1)) = 1 / 10000 := by
      rw [show (1 / 25000000 : ℝ) / (4 * 1) = (1 / 10000 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [Nat.cast_one, hsq]; norm_num
  L_trans := fun _ => 0
  hL_trans_nn _ := le_rfl
  hcat_trans _ := by dsimp [tanhWitnessA1]; norm_num
  hs_surv_loc _ θ B hact := by
    dsimp only [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      tanhWitnessArch, tanhWitnessA3] at hact ⊢
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 :=
      hact.1.trans (by norm_num)
    have hp := tanh_ball_bounds θ (hball.trans (by norm_num))
    have hq := hp.hq_bd (B 0); have hh := hp.hh0_bd 0 (B 0)
    have hg10 : (vanillaMiniBatchCEGrad tanhSetting B θ 1).W 0 0 =
        -(tanhQ θ (B 0)) * tanhH0 θ 0 (B 0) := by
      rw [tanh_mb_1W B θ 0 0]; exact hp.hg1_W0 (B 0) 0
    have hstep : (vanillaCESGDStep tanhSetting B θ 1).W 0 0 =
        (θ 1).W 0 0 + tanhSetting.opt.η * tanhQ θ (B 0) * tanhH0 θ 0 (B 0) := by
      change (θ 1).W 0 0 - tanhSetting.opt.η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).W 0 0 = _
      rw [hg10]; ring
    rw [mul_zero, sub_zero, one_mul, hstep]
    have hnn : 0 ≤ tanhSetting.opt.η * tanhQ θ (B 0) * tanhH0 θ 0 (B 0) := by
      have hη_nn : 0 ≤ tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
      have := hq.1; have := hh.1.le; positivity
    linarith only [hnn]
  L_M := 20
  hv_M_lip m θ j hball := by
    dsimp only [VanillaStageArchitecture.InHorizonBall, VanillaStageArchitecture.v_M_of,
      tanhWitnessArch] at hball ⊢
    exact tanh_hv_M_lip m θ j (hball.trans (by norm_num))
  δ_stage := 1 / 4
  hδ_stage_pos := by norm_num
  G_ball := 10
  hG_ball_bd θ B hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hball
    exact (tanh_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
  μ_trans := fun _ => 0
  G_trans := fun _ => 10
  hμ_trans_nn _ := le_rfl
  hη_μ_trans_le1 _ := by simp
  htube_step_loc s θ B hact := by
    have hball : tanhWitnessArch.InHorizonBall θ := hact.1
    dsimp [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hball
    have hg := (tanh_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
    have hstep_eq : vanillaParamsToEuclid (vanillaCESGDStep tanhSetting B θ) =
        vanillaParamsToEuclid θ -
          tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    rw [mul_zero, sub_zero, one_mul, hstep_eq,
      (Paper.Math.DynamicEoS.orthComplProj_properties (tanhWitnessArch.U s.castSucc)).1]
    have hsub_le := norm_sub_le
      (Paper.Math.DynamicEoS.orthComplProj (tanhWitnessArch.U s.castSucc) (vanillaParamsToEuclid θ))
      (Paper.Math.DynamicEoS.orthComplProj (tanhWitnessArch.U s.castSucc)
        (tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)))
    have hproj_le := (Paper.Math.DynamicEoS.orthComplProj_properties (tanhWitnessArch.U s.castSucc)).2.2
      (tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))
    have hη_nn : 0 ≤ tanhSetting.opt.η := tanhWitnessA1.hη_pos.le
    have hsmul : ‖tanhSetting.opt.η •
        vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)‖ ≤ tanhSetting.opt.η * 10 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη_nn]
      exact mul_le_mul_of_nonneg_left hg hη_nn
    linarith only [hsub_le, hproj_le, hsmul]
  L_noisy_ball := 220
  hL_noisy_ball_pos := by norm_num
  hL_noisy_ball_bd := tanh_a4_noisy_step_bd
  hTwarm_ball_budget := tanh_a4_Twarm_budget
  hball_horizon_budget := by
    have hT := tanh_canonicalCumSteps_le
    have hdiff0 : ‖vanillaParamsToEuclid tanhTheta0 -
        vanillaParamsToEuclid tanhWitnessArch.θ_ref‖ = 0 := by
      dsimp [tanhWitnessArch]; rw [sub_self, norm_zero]
    rw [hdiff0, zero_add]
    have hη_nn : 0 ≤ tanhSetting.opt.η := tanhWitnessA1.hη_pos.le
    calc ((canonicalCumSteps tanhWitnessArch tanhTheta0
            (fun _ => (2 : ℝ)) (fun _ => (1 / 50 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 + 2 : ℕ) : ℝ) *
          (tanhSetting.opt.η * 10)
        ≤ (((200000000 : ℕ) + 2 : ℕ) : ℝ) * (tanhSetting.opt.η * 10) := by gcongr
      _ ≤ tanhWitnessArch.R_horizon := by dsimp [tanhWitnessArch, tanhSetting, tanhOpt]; norm_num
  htube_horizon_budget s := by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    refine Or.inr ⟨by norm_num, ?_⟩
    have hT := tanh_canonicalCumSteps_le
    have horth0 : ‖Paper.Math.DynamicEoS.orthComplProj
        (tanhWitnessArch.U (0 : Fin 1).castSucc) (vanillaParamsToEuclid tanhTheta0)‖ ≤ 1 / 50 := by
      dsimp [tanhWitnessArch]; exact tanh_theta0_orthCompl_le
    have hη_nn : 0 ≤ tanhSetting.opt.η := tanhWitnessA1.hη_pos.le
    calc ‖Paper.Math.DynamicEoS.orthComplProj
            (tanhWitnessArch.U (0 : Fin 1).castSucc) (vanillaParamsToEuclid tanhTheta0)‖ +
          ((canonicalCumSteps tanhWitnessArch tanhTheta0
              (fun _ => (2 : ℝ)) (fun _ => (1 / 50 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 + 2 : ℕ) : ℝ) *
            (tanhSetting.opt.η * 10)
        ≤ (1 / 50 : ℝ) + (((200000000 : ℕ) + 2 : ℕ) : ℝ) * (tanhSetting.opt.η * 10) := by gcongr
      _ ≤ tanhWitnessArch.δ_tube (0 : Fin 1).castSucc := by
          dsimp [tanhWitnessArch, tanhSetting, tanhOpt]; norm_num
  hnoisy_exp_dilution θ hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hball
    have hdiff_le : ∀ B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples,
        tanhWitnessArch.noisyMarginStepDiff θ B ≤ 0 := fun B => by
      dsimp [VanillaStageArchitecture.noisyMarginStepDiff, VanillaStageArchitecture.m_noisy_of,
        tanhWitnessArch]
      erw [tanh_subset_margin_noisy (vanillaCESGDStep tanhSetting B θ), tanh_subset_margin_noisy θ]
      have h0 := tanh_step_margin_lower_bound θ B (hball.trans (by norm_num)) 0
      have h1 := tanh_step_margin_lower_bound θ B (hball.trans (by norm_num)) 1
      have hq := (tanh_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
      have hnn : 0 ≤ 2 * tanhSetting.opt.η * tanhQ θ (B 0) := by
        have := hq.1; have := tanhWitnessA1.hη_pos; positivity
      linarith only [h0, h1, hnn]
    have hsum_le :
        (∑ B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples,
          Paper.Ch5.finitePoolBatchProb tanhSetting.data.n_samples
            tanhSetting.opt.batchSize B * tanhWitnessArch.noisyMarginStepDiff θ B) ≤ 0 :=
      Finset.sum_nonpos fun B _ =>
        mul_nonpos_of_nonneg_of_nonpos (by dsimp [Paper.Ch5.finitePoolBatchProb]; positivity) (hdiff_le B)
    have hrhs_nn : 0 ≤ tanhSetting.opt.η * ((220 : ℝ) / (tanhSetting.data.n_samples : ℝ)) := by
      have := tanhWitnessA1.hη_pos.le; positivity
    exact hsum_le.trans hrhs_nn
  hpool_capacity := by
    have hT := tanh_canonicalCumSteps_le
    have hm0 := tanh_m_noisy_theta0_le
    have hγm : tanhWitnessArch.γ_mem = 0 := rfl
    have hη_nn : 0 ≤ tanhSetting.opt.η := tanhWitnessA1.hη_pos.le
    have hLHS :
        2 * ((canonicalCumSteps tanhWitnessArch tanhTheta0
              (fun _ => (2 : ℝ)) (fun _ => (1 / 50 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 : ℕ) : ℝ) *
            (tanhSetting.opt.η * 220) ≤
          2 * ((200000000 : ℕ) : ℝ) * (tanhSetting.opt.η * 220) := by gcongr
    have hLHS_lt : 2 * ((200000000 : ℕ) : ℝ) * (tanhSetting.opt.η * 220) < 2 * (9 / 10 : ℝ) := by
      dsimp [tanhSetting, tanhOpt]; norm_num
    have hn : (tanhSetting.data.n_samples : ℝ) = 2 := by dsimp [tanhSetting, tanhData]
    rw [hn, hγm]; linarith only [hm0, hLHS, hLHS_lt]

open Classical

/-- Direct application of `vanilla_coherent_fitting_strict_four_assumptions` to the concrete
2-layer `.tanh` witness (`tanhSetting`, `tanhTheta0`, `tanhWitnessArch`, `tanhWitnessA1..A4`). -/
theorem nonvacuous_tanh_witness_joint_success :
    CoherentFittingTheoremResult tanhSetting tanhTheta0 tanhWitnessArch
      tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4 ∧
    1 ≤ tanhSetting.model.depth ∧
    tanhSetting.model.activation = .tanh ∧
    2 ≤ tanhWitnessArch.k_copy ∧
    (∀ u : Fin tanhSetting.data.n_samples, vanillaDatasetInputEuclid tanhSetting u ≠ 0) ∧
    tanhSetting.data.X ⟨0, Nat.lt_of_lt_of_le (by decide) tanhSetting.data.hn_samples⟩ ≠
      tanhSetting.data.X ⟨1, tanhSetting.data.hn_samples⟩ ∧
    vanillaEuclidMiniBatchCEGrad tanhSetting (tanhWitnessA2.b₁ 0)
      (vanillaParamsToEuclid tanhTheta0) ≠ 0 ∧
    (∀ θ : VanillaParams tanhSetting.model,
      tanhWitnessArch.stageMarginObs 0 θ =
        (∑ u : Fin tanhSetting.data.n_samples,
          (vanillaLogits tanhSetting.model θ (tanhSetting.data.X u)
              ⟨0, tanhSetting.model.hd_out⟩ -
            vanillaLogits tanhSetting.model θ (tanhSetting.data.X u)
              ⟨1 % tanhSetting.model.widths (Fin.last (tanhSetting.model.depth + 1)),
                Nat.mod_lt 1 tanhSetting.model.hd_out⟩)) /
          (tanhSetting.data.n_samples : ℝ)) ∧
    0 < tanhWitnessA4.β_s 0 ∧
    (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * tanhWitnessA4.δ_stage + tanhWitnessA4.δ_noisy) ∧
    (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb tanhSetting.data.n_samples
        tanhSetting.opt.batchSize) tanhWitnessA4.totalSteps
     let jointGood := Finset.univ.filter (fun ω =>
       (∀ (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps),
         tanhWitnessArch.InStageActive 0
           (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht)) ∧
       (∃ (k : ℕ) (hk : k ≤ tanhWitnessA4.totalSteps),
         tanhWitnessArch.γ₀ ≤ tanhWitnessArch.stageMarginObs 0
           (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω k hk)) ∧
       (∀ (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps),
         tanhWitnessArch.m_noisy_of
           (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht) <
           tanhWitnessArch.γ_mem))
     (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
  have hres : CoherentFittingTheoremResult tanhSetting tanhTheta0 tanhWitnessArch
      tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4 :=
    vanilla_coherent_fitting_strict_four_assumptions
      tanhSetting tanhTheta0 tanhWitnessArch
      tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4
  have hx_ne0 : ∀ u : Fin tanhSetting.data.n_samples,
      vanillaDatasetInputEuclid tanhSetting u ≠ 0 := by
    intro u h
    have h0 := congrArg (fun v : VanillaInputEuclid tanhSetting => v 0) h
    fin_cases u <;> dsimp [vanillaDatasetInputEuclid, tanhX] at h0 <;> norm_num at h0
  have hx_distinct : tanhSetting.data.X 0 ≠ tanhSetting.data.X 1 := by
    intro h
    have h0 := congrArg (fun f : Fin 1 → ℝ => f 0) h
    dsimp [tanhX] at h0; norm_num at h0
  have hgrad_ne0 :
      vanillaEuclidMiniBatchCEGrad tanhSetting (tanhWitnessA2.b₁ 0)
        (vanillaParamsToEuclid tanhTheta0) ≠ 0 := by
    intro h
    have h0 := congrArg (fun v : VanillaParamSpace tanhSetting.model => v ⟨1, Sum.inr 1⟩) h
    have hp := tanh_ball_bounds tanhTheta0 (by rw [sub_self, norm_zero]; norm_num)
    have hg1 :
        vanillaEuclidMiniBatchCEGrad tanhSetting (tanhWitnessA2.b₁ 0)
          (vanillaParamsToEuclid tanhTheta0) ⟨1, Sum.inr 1⟩ = tanhQ tanhTheta0 0 := by
      rw [tanh_euclid_mb_1b (tanhWitnessA2.b₁ 0) tanhTheta0 1]; exact hp.hg1_b1 0
    have hq_pos : 0 < tanhQ tanhTheta0 0 := lt_of_lt_of_le (by norm_num) (hp.hq_bd 0).1
    rw [hg1, PiLp.zero_apply] at h0; linarith only [h0, hq_pos]
  have hmargin_id : ∀ θ : VanillaParams tanhSetting.model,
      tanhWitnessArch.stageMarginObs 0 θ =
        (∑ u : Fin tanhSetting.data.n_samples,
          (vanillaLogits tanhSetting.model θ (tanhSetting.data.X u)
              ⟨0, tanhSetting.model.hd_out⟩ -
            vanillaLogits tanhSetting.model θ (tanhSetting.data.X u)
              ⟨1 % tanhSetting.model.widths (Fin.last (tanhSetting.model.depth + 1)),
                Nat.mod_lt 1 tanhSetting.model.hd_out⟩)) /
          (tanhSetting.data.n_samples : ℝ) := by
    intro θ
    dsimp [VanillaStageArchitecture.stageMarginObs, tanhWitnessArch, vanillaSubsetMargin]
    erw [Finset.sum_eq_zero (fun u _ =>
      tanh_zero_coarse_perturb (vanillaFirstLayerPairHalfDiff tanhSetting 0 1 θ)
        (vanillaDatasetInputEuclid tanhSetting u))]
    simp only [zero_div, add_zero]; rfl
  have hδn_le : tanhWitnessA4.δ_noisy ≤ 1 / 4 := by
    dsimp only [StandingAssumption4_DataLaplacian.δ_noisy,
      StandingAssumption4_DataLaplacian.β_noisy]
    by_cases h0 : tanhWitnessA4.totalSteps = 0
    · rw [ite_eq_left h0]; norm_num
    · rw [ite_eq_right h0]
      have hT_le : tanhWitnessA4.totalSteps ≤ 200000000 := by
        dsimp [StandingAssumption4_DataLaplacian.totalSteps,
          StandingAssumption4_DataLaplacian.cumSteps, tanhWitnessA4]
        exact tanh_canonicalCumSteps_le
      exact tanh_a4_delta_noisy_bound tanhWitnessA4.totalSteps (Nat.pos_of_ne_zero h0) hT_le
  have hjoint_prob :
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb tanhSetting.data.n_samples
          tanhSetting.opt.batchSize) tanhWitnessA4.totalSteps
       let jointGood := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps),
           tanhWitnessArch.InStageActive 0
             (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht)) ∧
         (∃ (k : ℕ) (hk : k ≤ tanhWitnessA4.totalSteps),
           tanhWitnessArch.γ₀ ≤ tanhWitnessArch.stageMarginObs 0
             (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω k hk)) ∧
         (∀ (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps),
           tanhWitnessArch.m_noisy_of
             (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht) <
             tanhWitnessArch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
    have hlower :
        (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * tanhWitnessA4.δ_stage + tanhWitnessA4.δ_noisy) := by
      have hδs : tanhWitnessA4.δ_stage = 1 / 4 := rfl; linarith only [hδs, hδn_le]
    exact hlower.trans
      (single_stage_joint_good_prob_ge tanhSetting tanhTheta0 tanhWitnessArch
        tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4)
  refine ⟨hres, le_rfl, rfl, le_rfl, hx_ne0, hx_distinct, hgrad_ne0, hmargin_id, ?_, ?_, hjoint_prob⟩
  · dsimp [tanhWitnessA4]; norm_num
  · have hδs : tanhWitnessA4.δ_stage = 1 / 4 := rfl; linarith only [hδs, hδn_le]

/-- Existential Non-Vacuity Witness Theorem for `vanilla_coherent_fitting_strict_four_assumptions`
with `.tanh` activation: all hypotheses of the theorem are jointly satisfied on a genuine
2-layer `.tanh` MLP, yielding `CoherentFittingTheoremResult` and joint success probability `≥ 1/2`. -/
theorem four_assumptions_tanh_nonvacuous_witness :
    ∃ (setting : VanillaSetting)
      (θ₀ : VanillaParams setting.model)
      (arch : VanillaStageArchitecture setting 1)
      (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
      (A1 : StandingAssumption1_StepSize setting arch A2)
      (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
      (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3),
      CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 ∧
      1 ≤ setting.model.depth ∧
      setting.model.activation = .tanh ∧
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
  ⟨tanhSetting, tanhTheta0, tanhWitnessArch,
    tanhWitnessA2, tanhWitnessA1, tanhWitnessA3, tanhWitnessA4,
    nonvacuous_tanh_witness_joint_success⟩

/-- Direct constructive instantiation of `vanilla_coherent_fitting_with_active_subEoS` on the
`.tanh` witness, using `InSubEoSRegion := InHorizonBall` (`hactive_in_subEoS := fun _ _ h => h.1`). -/
theorem tanh_witness_active_subEoS_trajectory :
    CoherentFittingTheoremResult tanhSetting tanhTheta0 tanhWitnessArch
      tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4 ∧
    (let η : ℝ := tanhSetting.opt.η
     let Ω : Type := Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples
     ∀ (s : Fin 1) (ω : Fin (tanhWitnessA4.totalSteps + 2) → Ω)
       (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps + 2),
       let θ_t := prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht
       tanhWitnessA1.InSubEoSRegion s θ_t ∧
       (∀ r : Fin tanhWitnessArch.p_blk,
         (Paper.Ch1.cancellationTension (tanhWitnessArch.a_of s θ_t r) -
             1 / (tanhWitnessArch.k_copy : ℝ)) ^ 3 ≤
           16 * (tanhWitnessA1.L_seg s * tanhWitnessA1.D_max s) ^ 2 /
             (η ^ 2 * tanhWitnessA2.E₀ s r) ∧
         Paper.Ch1.cancellationTension (tanhWitnessArch.a_of s θ_t r) -
             1 / (tanhWitnessArch.k_copy : ℝ) ≤
           16 * (tanhWitnessArch.k_copy : ℝ) ^ 2 *
               (tanhWitnessA1.L_seg s * tanhWitnessA1.D_max s) ^ 2 /
             (η ^ 2 * tanhWitnessA2.E₀ s r) ∧
         1 / (tanhWitnessArch.k_copy : ℝ) ≤
           Paper.Ch1.cancellationTension (tanhWitnessArch.a_of s θ_t r) ∧
         Paper.Ch1.cancellationTension (tanhWitnessArch.a_of s θ_t r) < 1 ∧
         1 < 2 / (η * tanhWitnessA1.lam_w s)) ∧
       (∀ (B₁ B₂ : Ω),
         tanhWitnessA2.ActiveHolonomyPair s B₁ B₂ →
         let g₁ := vanillaEuclidMiniBatchCEGrad tanhSetting B₁
         let g₂ := vanillaEuclidMiniBatchCEGrad tanhSetting B₂
         let θ_E := vanillaParamsToEuclid θ_t
         let U_s := tanhWitnessArch.U s.castSucc
         ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
           (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
             VanillaParamSpace tanhSetting.model)‖ ≤ tanhWitnessArch.δ_tube s.castSucc →
         ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
           (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
             VanillaParamSpace tanhSetting.model)‖ ≤ tanhWitnessArch.δ_tube s.castSucc →
         ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
           4 * (tanhWitnessArch.δ_tube s.castSucc) ^ 2 ∧
         (∀ r : Fin tanhWitnessArch.p_blk,
           (Paper.Ch1.cancellationTension (tanhWitnessArch.a_of s θ_t r) -
               1 / (tanhWitnessArch.k_copy : ℝ)) ^ 3 ≤
             16 * (tanhWitnessArch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * tanhWitnessA2.E_min s) ∧
           Paper.Ch1.cancellationTension (tanhWitnessArch.a_of s θ_t r) -
               1 / (tanhWitnessArch.k_copy : ℝ) ≤
             16 * (tanhWitnessArch.k_copy : ℝ) ^ 2 * (tanhWitnessArch.δ_tube s.castSucc) ^ 2 /
               (η ^ 4 * tanhWitnessA2.E_min s)) ∧
         (tanhWitnessArch.δ_tube s.castSucc = 0 →
           ∀ r : Fin tanhWitnessArch.p_blk,
             Paper.Ch1.cancellationTension (tanhWitnessArch.a_of s θ_t r) =
               1 / (tanhWitnessArch.k_copy : ℝ)))) :=
  vanilla_coherent_fitting_with_active_subEoS
    tanhSetting tanhTheta0 tanhWitnessArch
    tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4 (fun _ _ h => h.1)

/-- Direct constructive instantiation of `vanilla_coherent_fitting_unified_stochastic_trajectory`
on the `.tanh` witness, proving Phase-0 cone alignment, Phase-1 coherent fitting, and active
Sub-EoS holonomy pinch simultaneously along every stochastic trajectory `prefixStochTraj`. -/
theorem tanh_witness_unified_stochastic_trajectory :
    let η : ℝ := tanhSetting.opt.η
    let Ω : Type := Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples
    let u_phase0 : VanillaInputEuclid tanhSetting :=
      ‖tanhWitnessArch.b_coh‖⁻¹ • tanhWitnessArch.b_coh
    let T_warm : ℕ :=
      Paper.Ch1.warmupHorizon (tanhWitnessArch.r_loc tanhTheta0) tanhWitnessA3.r_act η
        tanhWitnessA4.a_min ‖tanhWitnessArch.b_coh‖ tanhWitnessA4.ξ_bar tanhWitnessA3.γ_target
    CoherentFittingTheoremResult tanhSetting tanhTheta0 tanhWitnessArch
      tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4 ∧
    (∀ (ω : Fin (tanhWitnessA4.totalSteps + 2) → Ω)
      (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps + 2),
      let θ_t := prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht
      ((t : ℝ) * (η * tanhWitnessArch.G_env) ≤
          tanhWitnessA3.r_EoS - tanhWitnessArch.r_loc tanhTheta0 →
        tanhWitnessArch.r_loc θ_t ≤ tanhWitnessA3.r_EoS ∧
          tanhWitnessA3.S_loc θ_t ≤ 2 / η) ∧
      (T_warm ≤ t →
        (∀ j : Fin tanhWitnessArch.k_copy,
          tanhWitnessA3.r_act ≤ inner ℝ (tanhWitnessArch.w_unit j θ_t) u_phase0 ∧
          tanhWitnessA3.r_act ≤ ‖tanhWitnessArch.w_unit j θ_t‖ ∧
          1 - (inner ℝ (tanhWitnessArch.w_unit j θ_t) u_phase0 /
              ‖tanhWitnessArch.w_unit j θ_t‖) ^ 2 ≤ tanhWitnessA3.γ_target ^ 2) ∧
        (∀ j l : Fin tanhWitnessArch.k_copy,
          1 - 2 * tanhWitnessA3.γ_target ^ 2 ≤
            inner ℝ (tanhWitnessArch.w_unit j θ_t) (tanhWitnessArch.w_unit l θ_t) /
              (‖tanhWitnessArch.w_unit j θ_t‖ * ‖tanhWitnessArch.w_unit l θ_t‖))) ∧
      (∀ s : Fin 1, tanhWitnessA1.InSubEoSRegion s θ_t)) :=
  vanilla_coherent_fitting_unified_stochastic_trajectory
    tanhSetting tanhTheta0 tanhWitnessArch
    tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4 (fun _ _ h => h.1)

end
end
end Paper.CoherentFitting
