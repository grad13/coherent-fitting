module

public import Paper.Witnesses.Witness2.A4Helpers
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.Instance — Witness 2 A4 & Non-Vacuity Theorem

Instantiates the minimized `StandingAssumption4_DataLaplacian` (`witness2A4`, 49 fields) using
`Witness2.A4Helpers`, proves `witness2_concreteKappaRet_eq` (`3 / 800 > 0`), and proves
`four_assumptions_richer_nonvacuous_witness`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete Standing Assumption (A4) for Witness 2 (`49` fields): 4-vertex complete graph with
spectral gap `lam_in = 16`, genuine heterogeneous-label clean SNR `β_s = 1/2`, stage failure
budget `δ_stage = 1/4`, and `1/4` noisy-sample stochastic dilution. -/
def witness2A4 :
    StandingAssumption4_DataLaplacian witness2Setting witness2Arch witness2A1 witness2A3 where
  W_graph := Matrix.of (fun i j : Fin 4 => if i = j then (0 : ℝ) else 1)
  hW_sym := by
    ext i j
    simp [eq_comm]
  lam_in := 16
  hlam_in_pos := by norm_num
  hpoincare_gap v hv := by
    have hv_sum : v 0 + v 1 + v 2 + v 3 = 0 := by
      dsimp [Paper.Vanilla.expect, uniformPoolProb] at hv
      rw [Fin.sum_univ_four] at hv
      linarith only [hv]
    have hnorm : Paper.Ch4.l2NormSq (uniformPoolProb 4) v =
        (1 / 4 : ℝ) * (v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2) := by
      simp only [Paper.Ch4.l2NormSq, Paper.Ch4.l2Inner, uniformPoolProb, Fin.sum_univ_four]
      ring
    have hinner :
        Paper.Ch4.l2Inner (uniformPoolProb 4) v
          (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb 4)
            (Matrix.of (fun i j : Fin 4 => if i = j then (0 : ℝ) else 1)) v) =
          4 * (v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2) - (v 0 + v 1 + v 2 + v 3) ^ 2 := by
      simp only [Paper.Ch4.l2Inner, Paper.Ch4.reversibleLaplacianLin, uniformPoolProb,
        LinearMap.coe_mk, AddHom.coe_mk, Fin.sum_univ_four,
        Matrix.of_apply, Fin.reduceEq, ↓reduceIte]
      ring
    rw [hnorm, hinner, hv_sum]
    linarith only
  M_frob_sq := fun _ => 3 / 5
  a_min := 1 / 100
  ξ_bar := 0
  ha_min_pos := by norm_num
  hphase0_snr := by
    have hnorm : ‖witness2Arch.b_coh‖ = 1 := by
      dsimp [witness2Arch]; rw [witness_single_norm, abs_one]
    rw [hnorm]; dsimp [witness2Arch, witness2A3]; norm_num
  ha_gain_lb := witness2_a4_ha_gain_lb
  hξ_ub j θ B _ := by
    have h0 : witness2Arch.ξ_loc j θ B = 0 := by
      dsimp [VanillaStageArchitecture.ξ_loc, vanillaXiLoc, vanillaAGainLoc, witness2Arch]
      rw [witness_single_norm, abs_one, one_pow, div_one]
      erw [witness_inner_single_right]
      ext c
      have hc : c = (0 : Fin 1) := @Subsingleton.elim (Fin 1) _ c 0
      subst hc
      simp only [PiLp.sub_apply, PiLp.neg_apply, PiLp.smul_apply, smul_eq_mul, PiLp.zero_apply]
      rw [witness_single_apply_ofLp]
      ring
    rw [h0, norm_zero]
  G_Δ := fun _ => 3
  g_self := fun _ => 2 / 5
  hg_self_pos _ := by norm_num
  M_buf := fun _ => 4
  hM_buf_pos _ := by norm_num
  hM_buf_le _ := by dsimp [witness2Arch]; norm_num
  hcat_buf s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    dsimp only [witness2A1]
    rw [witness2_concreteCrossStageKappaRet_eq]
    norm_num
  κ_pre := fun _ => 0
  hg_Δw_bd_loc := witness2_a4_hg_Δw_bd_loc
  hm_self_step_loc s θ B hact _ := by
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := by
      dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
        witness2Arch] at hact
      exact hact.1
    dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
      VanillaStageArchitecture.Δw_of, witness2Arch]
    erw [witness2_subset_margin_clean θ, witness2_subset_margin_clean (vanillaCESGDStep witness2Setting B θ)]
    have hsimp_pert :=
      witness2_coarse_perturb_zero_on_ball θ (hball.trans (by norm_num))
    simp only [hsimp_pert, Finset.sum_const_zero, zero_div, add_zero]
    have hstep := witness2_step_margin_bounds θ B hball
    have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    have hstep_lb : witness2CleanMargin θ + witness2Setting.opt.η * (2 / 5 : ℝ) ≤
        witness2CleanMargin (vanillaCESGDStep witness2Setting B θ) := by
      dsimp only at hstep
      split_ifs at hstep <;> linarith [hstep.1]
    have hce := Paper.Math.Splitting.Multistage.ceProb_pos (witness2CleanMargin θ)
    nlinarith
  hm_pre_step_loc _ θ B hact := by
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := by
      dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
        witness2Arch] at hact
      exact hact.1
    dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
      VanillaStageArchitecture.Δw_of, witness2Arch]
    erw [witness2_subset_margin_clean θ, witness2_subset_margin_clean (vanillaCESGDStep witness2Setting B θ)]
    have hsimp_cur :=
      witness2_coarse_perturb_zero_on_ball θ (hball.trans (by norm_num))
    have hsimp_next :=
      witness2_coarse_perturb_zero_on_ball (vanillaCESGDStep witness2Setting B θ)
        (witness2_step_stays_in_larger_ball θ B hball)
    simp only [hsimp_cur, hsimp_next, Finset.sum_const_zero, zero_div, add_zero, mul_zero, sub_zero]
    have hstep := witness2_step_margin_bounds θ B hball
    have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    dsimp only at hstep
    split_ifs at hstep <;> linarith [hstep.1]
  hrepair s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    dsimp only
    rw [witness2_concreteCrossStageKappaRet_eq]
    have hexp_neg4 : (1 / 58 : ℝ) ≤ Real.exp (-4) :=
      witness2_exp_bounds.1.trans (Real.exp_le_exp.mpr (by norm_num))
    have hce_le : Paper.Math.Splitting.Multistage.ceProb 4 ≤ 58 / 59 := by
      dsimp [Paper.Math.Splitting.Multistage.ceProb]
      have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 1 + 1 / 58)
        (by linarith : 1 + (1 / 58 : ℝ) ≤ 1 + Real.exp (-4))
      linarith
    linarith
  u_dir := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hu_dir_bd _ := by
    change ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ ≤ 1
    rw [witness_single_norm, abs_one]
  G_stage := fun _ => 1
  hG_stage_pos _ := by norm_num
  g_pool := fun _ θ u =>
    EuclideanSpace.single (0 : Fin 1)
      ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => u) θ) -
          witness2CleanMargin θ) / witness2Setting.opt.η)
  hg_pool_bd _ θ u hact := by
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := by
      dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
        witness2Arch] at hact
      exact hact.1
    have hstep := witness2_step_margin_bounds θ (fun _ => u) hball
    have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    change ‖(EuclideanSpace.single (0 : Fin 1)
      ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => u) θ) -
          witness2CleanMargin θ) / witness2Setting.opt.η) : EuclideanSpace ℝ (Fin 1))‖ ≤ 1
    rw [witness_single_norm, abs_le]
    dsimp only at hstep ⊢
    dsimp only [witness2Setting, witness2Opt] at hη_pos hstep ⊢
    split_ifs at hstep
    · constructor
      · rw [le_div_iff₀ hη_pos]; linarith [hstep.1]
      · rw [div_le_iff₀ hη_pos]; linarith [hstep.2.1]
    · constructor
      · rw [le_div_iff₀ hη_pos]; linarith [hstep.1]
      · rw [div_le_iff₀ hη_pos]; linarith [hstep.2.1]
  hdirichlet_frob := witness2_a4_hdirichlet_frob
  hm_dir_step_loc := witness2_a4_hm_dir_step_loc
  β_s := fun _ => 1 / 2
  hβ_s_pos _ := by norm_num
  hcoh_sig := witness2_a4_hcoh_sig
  hdouble_supp_snr _ := by
    dsimp [witness2Arch, witness2Setting, witness2Opt]
    rw [Nat.cast_one, mul_one]
    have hsq : Real.sqrt ((3 / 5 : ℝ) / 16) ≤ 1 / 4 := by
      rw [Real.sqrt_le_left (by norm_num)]
      norm_num
    linarith
  L_trans := fun _ => 1
  hL_trans_nn _ := by norm_num
  hcat_trans _ := by dsimp [witness2A1]; norm_num
  hs_surv_loc := witness2_a4_hs_surv_loc
  L_M := 10
  hv_M_lip m θ j hball := witness2_hv_M_lip m θ j hball
  δ_stage := 1 / 4
  hδ_stage_pos := by norm_num
  hTwarm_ball_budget := witness2_a4_hTwarm_ball_budget
  hball_horizon_budget := by
    have hcap : witness2Arch.derivedStepGradCap ≤ 88 := witness2_derivedStepGradCap_le_88
    have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    have hθref : witness2Arch.θ_ref = witness2Theta0 := rfl
    have hRhor : witness2Arch.R_horizon = 1 / 2000 := rfl
    have hT_le :
        ((canonicalCumSteps witness2Arch witness2Theta0
          (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 + 2 : ℕ) : ℝ) ≤
          ((200 + 2 : ℕ) : ℝ) := by
      exact_mod_cast Nat.add_le_add_right witness2_canonicalCumSteps_le 2
    rw [hθref, sub_self, norm_zero, hRhor]
    calc (0 : ℝ) +
          ((canonicalCumSteps witness2Arch witness2Theta0
            (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 + 2 : ℕ) : ℝ) *
            (witness2Setting.opt.η * witness2Arch.derivedStepGradCap)
        ≤ 0 + ((200 + 2 : ℕ) : ℝ) * (witness2Setting.opt.η * 88) := by
          have hηcap_nn : 0 ≤ witness2Setting.opt.η * witness2Arch.derivedStepGradCap :=
            mul_nonneg hη_nn (vanillaBallGradBound_nonneg _ _ _ _)
          gcongr
      _ ≤ (1 / 2000 : ℝ) := by
          dsimp [witness2Setting, witness2Opt]; norm_num
  htube_horizon_budget s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    have hcap : witness2Arch.derivedStepGradCap ≤ 88 := witness2_derivedStepGradCap_le_88
    have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    have htube0 :
        ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U (0 : Fin 1).castSucc)
          (vanillaParamsToEuclid witness2Theta0)‖ ≤ 8 / 100 := by
      dsimp [witness2Arch]
      exact witness2_theta0_orthCompl_le
    have hT_le :
        ((canonicalCumSteps witness2Arch witness2Theta0
          (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 + 2 : ℕ) : ℝ) ≤
          ((200 + 2 : ℕ) : ℝ) := by
      exact_mod_cast Nat.add_le_add_right witness2_canonicalCumSteps_le 2
    have hδ0 : witness2Arch.δ_tube (0 : Fin 1).castSucc = 1 / 10 := rfl
    rw [hδ0]
    calc ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U (0 : Fin 1).castSucc)
            (vanillaParamsToEuclid witness2Theta0)‖ +
          ((canonicalCumSteps witness2Arch witness2Theta0
            (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 + 2 : ℕ) : ℝ) *
            (witness2Setting.opt.η * witness2Arch.leak_trans 0)
        ≤ 8 / 100 + ((200 + 2 : ℕ) : ℝ) * (witness2Setting.opt.η * 88) := by
          change _ + _ * (_ * witness2Arch.derivedStepGradCap) ≤ _
          have hηcap_nn : 0 ≤ witness2Setting.opt.η * witness2Arch.derivedStepGradCap :=
            mul_nonneg hη_nn (vanillaBallGradBound_nonneg _ _ _ _)
          gcongr
      _ ≤ (1 / 10 : ℝ) := by
          dsimp [witness2Setting, witness2Opt]; norm_num
  hnoisy_exp_dilution θ hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, witness2Arch] at hball
    have hdiff_le : ∀ u : Fin 4,
        witness2Arch.noisyMarginStepDiff θ (fun _ => u) ≤
          if u = 3 then witness2Setting.opt.η * 5 else 0 := by
      intro u
      dsimp [VanillaStageArchitecture.noisyMarginStepDiff,
        VanillaStageArchitecture.m_noisy_of, witness2Arch]
      erw [witness2_subset_margin_noisy (vanillaCESGDStep witness2Setting (fun _ => u) θ),
        witness2_subset_margin_noisy θ]
      have hstep := witness2_step_margin_bounds θ (fun _ => u) hball
      dsimp only at hstep
      split_ifs at hstep ⊢ <;> linarith [hstep.2.2.2]
    have hsum_fn : ∀ f : (Fin 1 → Fin 4) → ℝ,
        (∑ B : Fin 1 → Fin 4, f B) = ∑ u : Fin 4, f (fun _ => u) := by
      intro f
      let e : Fin 4 ≃ (Fin 1 → Fin 4) :=
        { toFun := fun u _ => u
          invFun := fun B => B 0
          left_inv := fun u => rfl
          right_inv := fun B => by ext r; fin_cases r; rfl }
      exact (Fintype.sum_equiv e _ _ (fun _ => rfl)).symm
    rw [hsum_fn, Fin.sum_univ_four]
    have h0 := hdiff_le 0
    have h1 := hdiff_le 1
    have h2 := hdiff_le 2
    have h3 := hdiff_le 3
    simp only [Fin.reduceEq, ↓reduceIte] at h0 h1 h2 h3
    dsimp [Paper.Ch5.finitePoolBatchProb, witness2Setting, witness2Data, witness2Opt]
    dsimp [witness2Setting, witness2Opt] at h0 h1 h2 h3
    have h5 : (5 : ℝ) ≤ witness2Arch.derivedNoisyStepLip :=
      witness2_derivedNoisyStepLip_bounds.1
    linarith [h0, h1, h2, h3, h5]
  hpool_capacity := by
    have hlip_le : witness2Arch.derivedNoisyStepLip ≤ 15000 :=
      witness2_derivedNoisyStepLip_bounds.2
    have hlip_nn : 0 ≤ witness2Arch.derivedNoisyStepLip := by
      linarith [witness2_derivedNoisyStepLip_bounds.1]
    have hm0 : witness2Arch.m_noisy_of witness2Theta0 ≤ -29 / 10 := witness2_m_noisy0_le
    have hγm : witness2Arch.γ_mem = 0 := rfl
    have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    have hT_le :
        (canonicalCumSteps witness2Arch witness2Theta0
          (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 : ℝ) ≤ 200 := by
      exact_mod_cast witness2_canonicalCumSteps_le
    rw [hγm]
    have hlhs :
        2 * (canonicalCumSteps witness2Arch witness2Theta0
          (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 : ℝ) *
          (witness2Setting.opt.η * witness2Arch.derivedNoisyStepLip) ≤ 1 := by
      have hηlip_nn : 0 ≤ witness2Setting.opt.η * witness2Arch.derivedNoisyStepLip :=
        mul_nonneg hη_nn hlip_nn
      calc 2 * (canonicalCumSteps witness2Arch witness2Theta0
              (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 : ℝ) *
              (witness2Setting.opt.η * witness2Arch.derivedNoisyStepLip)
          ≤ 2 * (200 : ℝ) * (witness2Setting.opt.η * 15000) := by gcongr
        _ ≤ 1 := by dsimp [witness2Setting, witness2Opt]; norm_num
    have hrhs : (11 : ℝ) ≤ (witness2Setting.data.n_samples : ℝ) *
        (0 - witness2Arch.m_noisy_of witness2Theta0) := by
      have hn : (witness2Setting.data.n_samples : ℝ) = 4 := by
        dsimp [witness2Setting, witness2Data]
      rw [hn]
      linarith
    linarith
/-- Exact non-zero concrete cross-stage interference rate `witness2A4.concreteKappaRet 0 = 3 / 800`
(all 4 samples satisfy `|⟨w_bar, X u⟩| < r_split * R_x = 5`). -/
lemma witness2_concreteKappaRet_eq : witness2A4.concreteKappaRet 0 = 3 / 800 := by
  dsimp [StandingAssumption4_DataLaplacian.concreteKappaRet, witness2A4]
  exact witness2_concreteCrossStageKappaRet_eq

private lemma witness2_a4_δ_noisy_le : witness2A4.δ_noisy ≤ 1 / 4 := by
  have htot_eq :
      witness2A4.totalSteps =
        canonicalCumSteps witness2Arch witness2Theta0
          (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 := rfl
  have htot_ge : 1 ≤ witness2A4.totalSteps := by
    rw [htot_eq]; exact witness2_canonicalCumSteps_ge_1
  have htot_le : (witness2A4.totalSteps : ℝ) ≤ 200 := by
    rw [htot_eq]; exact_mod_cast witness2_canonicalCumSteps_le
  have htot_ne : witness2A4.totalSteps ≠ 0 := by omega
  dsimp only [StandingAssumption4_DataLaplacian.δ_noisy]
  rw [ite_eq_right htot_ne]
  have hlip_le : witness2Arch.derivedNoisyStepLip ≤ 15000 :=
    witness2_derivedNoisyStepLip_bounds.2
  have hm0 : witness2Arch.m_noisy_of witness2Theta0 ≤ -29 / 10 := witness2_m_noisy0_le
  have hγm : witness2Arch.γ_mem = 0 := rfl
  have hβ : witness2A4.β_noisy = witness2Arch.derivedNoisyStepLip / 4 := by
    dsimp [StandingAssumption4_DataLaplacian.β_noisy, witness2Setting, witness2Data]
  have hη_eq : witness2Setting.opt.η = 1 / (4 * 10 ^ 9 : ℝ) := rfl
  have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  have h5 : (5 : ℝ) ≤ witness2Arch.derivedNoisyStepLip := witness2_derivedNoisyStepLip_bounds.1
  have hβ_nn : 0 ≤ witness2A4.β_noisy := by rw [hβ]; linarith
  have hdrift_le :
      (witness2A4.totalSteps : ℝ) * (witness2Setting.opt.η * witness2A4.β_noisy) ≤ 1 / 10 := by
    have hβ_le : witness2A4.β_noisy ≤ 15000 / 4 := by rw [hβ]; linarith
    calc (witness2A4.totalSteps : ℝ) * (witness2Setting.opt.η * witness2A4.β_noisy)
        ≤ (200 : ℝ) * (witness2Setting.opt.η * (15000 / 4)) := by gcongr
      _ ≤ 1 / 10 := by rw [hη_eq]; norm_num
  have hΔ_ge :
      (2 : ℝ) ≤ (witness2Arch.γ_mem - witness2Arch.m_noisy_of witness2Theta0) -
        (witness2A4.totalSteps : ℝ) * (witness2Setting.opt.η * witness2A4.β_noisy) := by
    rw [hγm]
    have h1 : (29 / 10 : ℝ) ≤ 0 - witness2Arch.m_noisy_of witness2Theta0 := by linarith [hm0]
    exact le_trans (by norm_num : (2 : ℝ) ≤ 29 / 10 - 1 / 10) (sub_le_sub h1 hdrift_le)
  have hΔ_sq :
      (4 : ℝ) ≤ ((witness2Arch.γ_mem - witness2Arch.m_noisy_of witness2Theta0) -
        (witness2A4.totalSteps : ℝ) * (witness2Setting.opt.η * witness2A4.β_noisy)) ^ 2 := by
    nlinarith
  have hden_pos :
      (0 : ℝ) < 2 * (witness2A4.totalSteps : ℝ) *
        (witness2Setting.opt.η * witness2Arch.derivedNoisyStepLip) ^ 2 := by
    have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    have htot_pos : (0 : ℝ) < (witness2A4.totalSteps : ℝ) := by exact_mod_cast htot_ge
    positivity
  have hden_le :
      2 * (witness2A4.totalSteps : ℝ) *
        (witness2Setting.opt.η * witness2Arch.derivedNoisyStepLip) ^ 2 ≤ 1 := by
    calc 2 * (witness2A4.totalSteps : ℝ) *
          (witness2Setting.opt.η * witness2Arch.derivedNoisyStepLip) ^ 2
        ≤ 2 * (200 : ℝ) * (witness2Setting.opt.η * 15000) ^ 2 := by gcongr
      _ ≤ 1 := by rw [hη_eq]; norm_num
  have harg_ge :
      (3 : ℝ) ≤ ((witness2Arch.γ_mem - witness2Arch.m_noisy_of witness2Theta0) -
          (witness2A4.totalSteps : ℝ) * (witness2Setting.opt.η * witness2A4.β_noisy)) ^ 2 /
        (2 * (witness2A4.totalSteps : ℝ) *
          (witness2Setting.opt.η * witness2Arch.derivedNoisyStepLip) ^ 2) := by
    rw [le_div_iff₀ hden_pos]
    nlinarith
  have hexp_bound : ∀ x : ℝ, 3 ≤ x → Real.exp (-x) ≤ 1 / 4 := by
    intro x hx
    rw [Real.exp_neg]
    have hx1 : (4 : ℝ) ≤ 1 + x := by linarith
    have hexp : 1 + x ≤ Real.exp x := by linarith [Real.add_one_le_exp x]
    have h4_le : (4 : ℝ) ≤ Real.exp x := hx1.trans hexp
    exact (inv_anti₀ (by norm_num) h4_le).trans_eq (by norm_num)
  exact hexp_bound _ harg_ge

/-- Direct application of `vanilla_coherent_fitting_strict_four_assumptions` to the richer 3-class
mixed/noisy-label witness (`witness2Setting`, `witness2Theta0`, `witness2Arch`,
`witness2A2`, `witness2A1`, `witness2A3`, `witness2A4`) with strictly non-uniform `a_of`
(`Δτ_2 = 2·10⁻²⁸ > 0`) and heterogeneous labels (`Y 0 = Y 1 = Y 2 = 0 ≠ 2 = Y 3`). -/
theorem nonvacuous_witness2_joint_success :
    1 ≤ witness2Setting.model.depth ∧
    witness2Setting.model.activation = .relu ∧
    2 ≤ witness2Arch.k_copy ∧
    (∀ u : Fin witness2Setting.data.n_samples, vanillaDatasetInputEuclid witness2Setting u ≠ 0) ∧
    witness2Setting.data.X ⟨0, by decide⟩ ≠ witness2Setting.data.X ⟨1, by decide⟩ ∧
    witness2Setting.data.Y ⟨0, by decide⟩ ≠ witness2Setting.data.Y ⟨3, by decide⟩ ∧
    (∃ (s : Fin 1) (θ : VanillaParams witness2Setting.model) (r : Fin witness2Arch.p_blk),
      witness2A1.InSubEoSRegion s θ ∧
      1 / (witness2Arch.k_copy : ℝ) < Paper.Ch1.cancellationTension (witness2Arch.a_of s θ r)) ∧
    0 < witness2A4.β_s 0 ∧
    0 < witness2A4.concreteKappaRet 0 ∧
    (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * witness2A4.δ_stage + witness2A4.δ_noisy) ∧
    (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb witness2Setting.data.n_samples
        witness2Setting.opt.batchSize) witness2A4.totalSteps
     let jointGood := Finset.univ.filter (fun ω =>
       (∀ (t : ℕ) (ht : t ≤ witness2A4.totalSteps),
         witness2Arch.InStageActive 0
           (prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω t ht)) ∧
       (∃ (k : ℕ) (hk : k ≤ witness2A4.totalSteps),
         witness2Arch.γ₀ ≤ witness2Arch.stageMarginObs 0
           (prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω k hk)) ∧
       (∀ (t : ℕ) (ht : t ≤ witness2A4.totalSteps),
         witness2Arch.m_noisy_of
           (prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω t ht) <
           witness2Arch.γ_mem))
     (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
  have hx_ne0 : ∀ u : Fin witness2Setting.data.n_samples,
      vanillaDatasetInputEuclid witness2Setting u ≠ 0 := by
    intro u h
    have h0 := congrArg (fun v : VanillaInputEuclid witness2Setting => v 0) h
    fin_cases u <;> dsimp [vanillaDatasetInputEuclid, witness2X] at h0 <;> norm_num at h0
  have hx_distinct : witness2Setting.data.X 0 ≠ witness2Setting.data.X 1 := by
    intro h
    have h0 := congrArg (fun f : Fin 1 → ℝ => f 0) h
    dsimp [witness2X] at h0
    norm_num at h0
  have hy_mixed : witness2Setting.data.Y 0 ≠ witness2Setting.data.Y 3 := by decide
  have htau_gt :
      ∃ (s : Fin 1) (θ : VanillaParams witness2Setting.model) (r : Fin witness2Arch.p_blk),
        witness2A1.InSubEoSRegion s θ ∧
        1 / (witness2Arch.k_copy : ℝ) < Paper.Ch1.cancellationTension (witness2Arch.a_of s θ r) := by
    refine ⟨0, witness2Theta0, ⟨0, by decide⟩, ?_, ?_⟩
    · dsimp [witness2A1]
      rw [sub_self, norm_zero]
      norm_num
    · have hsub0 : ‖vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18 := by
        rw [sub_self, norm_zero]; norm_num
      have hbd := witness2_comm_perp_bounds witness2Theta0 (fun _ => 0) (fun _ => 3) hsub0 ⟨rfl, rfl⟩
      dsimp only at hbd
      set a := vanillaCCAlloc witness2Setting witness2Layout 0 witness2Theta0 0
      have ha_sum := vanillaCCAlloc_sum_eq_one witness2Setting (by decide) witness2Layout 0 witness2Theta0 0
      have hτ_eq : Paper.Ch1.cancellationTension a = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 := by
        dsimp [Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
        rw [Fin.sum_univ_two]
        linarith [show a 0 ^ 2 + a 1 ^ 2 = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 by
          rw [show a 1 = 1 - a 0 by rw [Fin.sum_univ_two] at ha_sum; linarith]; ring]
      dsimp [VanillaStageArchitecture.a_of, witness2Arch]
      change 1 / ((2 : ℕ) : ℝ) < Paper.Ch1.cancellationTension a
      rw [hτ_eq]
      have ha_pos : 0 < (a 0 - 1 / 2) ^ 2 := sq_pos_of_pos (by linarith [hbd.1])
      norm_num
      linarith
  have hprob_ge :
      (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * witness2A4.δ_stage + witness2A4.δ_noisy) := by
    have hδ_stage : witness2A4.δ_stage = 1 / 4 := rfl
    have hδ_noisy : witness2A4.δ_noisy ≤ 1 / 4 := witness2_a4_δ_noisy_le
    linarith
  have hjoint_prob :
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb witness2Setting.data.n_samples
          witness2Setting.opt.batchSize) witness2A4.totalSteps
       let jointGood := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ witness2A4.totalSteps),
           witness2Arch.InStageActive 0
             (prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω t ht)) ∧
         (∃ (k : ℕ) (hk : k ≤ witness2A4.totalSteps),
           witness2Arch.γ₀ ≤ witness2Arch.stageMarginObs 0
             (prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω k hk)) ∧
         (∀ (t : ℕ) (ht : t ≤ witness2A4.totalSteps),
           witness2Arch.m_noisy_of
             (prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω t ht) <
             witness2Arch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
    intro P_tot jointGood
    exact hprob_ge.trans
      (single_stage_joint_good_prob_ge
        witness2Setting witness2Theta0 witness2Arch
        witness2A2 witness2A1 witness2A3 witness2A4)
  refine ⟨le_rfl, rfl, le_rfl, hx_ne0, hx_distinct, hy_mixed, htau_gt, ?_, ?_, hprob_ge, hjoint_prob⟩
  · dsimp [witness2A4]; norm_num
  · rw [witness2_concreteKappaRet_eq]; norm_num

/-- Richer Existential Non-Vacuity Witness Theorem for `vanilla_coherent_fitting_strict_four_assumptions`:
demonstrates joint satisfaction on a 3-class mixed/noisy-label ReLU network (`Y u₀ ≠ Y u₁`)
with strictly non-uniform CC allocation (`1/k_copy < τ_2`, i.e., genuine `Δτ_2 > 0`),
positive clean backprop SNR `β_s 0 > 0`, strictly positive cross-stage interference rate
`concreteKappaRet 0 > 0`, and joint tube + hitting + non-memorization probability `≥ 1/2`. -/
theorem four_assumptions_richer_nonvacuous_witness :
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
      (∃ u₀ u₁ : Fin setting.data.n_samples, setting.data.X u₀ ≠ setting.data.X u₁) ∧
      (∃ u₀ u₁ : Fin setting.data.n_samples, setting.data.Y u₀ ≠ setting.data.Y u₁) ∧
      (∃ (s : Fin 1) (θ : VanillaParams setting.model) (r : Fin arch.p_blk),
        A1.InSubEoSRegion s θ ∧
        1 / (arch.k_copy : ℝ) < Paper.Ch1.cancellationTension (arch.a_of s θ r)) ∧
      0 < A4.β_s 0 ∧
      0 < A4.concreteKappaRet 0 ∧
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
  ⟨witness2Setting, witness2Theta0, witness2Arch,
    witness2A2, witness2A1, witness2A3, witness2A4,
    nonvacuous_witness2_joint_success.1,
    nonvacuous_witness2_joint_success.2.1,
    nonvacuous_witness2_joint_success.2.2.1,
    nonvacuous_witness2_joint_success.2.2.2.1,
    ⟨⟨0, by decide⟩, ⟨1, by decide⟩, nonvacuous_witness2_joint_success.2.2.2.2.1⟩,
    ⟨⟨0, by decide⟩, ⟨3, by decide⟩, nonvacuous_witness2_joint_success.2.2.2.2.2.1⟩,
    nonvacuous_witness2_joint_success.2.2.2.2.2.2.1,
    nonvacuous_witness2_joint_success.2.2.2.2.2.2.2.1,
    nonvacuous_witness2_joint_success.2.2.2.2.2.2.2.2.1,
    nonvacuous_witness2_joint_success.2.2.2.2.2.2.2.2.2.1,
    nonvacuous_witness2_joint_success.2.2.2.2.2.2.2.2.2.2⟩

end
end
end Paper.CoherentFitting
