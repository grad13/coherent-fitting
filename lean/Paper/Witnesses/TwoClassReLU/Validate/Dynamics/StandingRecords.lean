module

public import Paper.Witnesses.TwoClassReLU.Validate.Dynamics.MarginAndNoisyDrift
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
public import Paper.Witnesses.Common.TwoLayer.WitnessAssumptionBuilders
public import Paper.Witnesses.Common.Algebra.AzumaHorizonBounds
public import Paper.Witnesses.Common.Smoothness.TransverseBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Validate.Dynamics.StandingRecords — Standing Assumptions `A1`–`A4`

Assembles the concrete non-vacuous witness standing-assumption records `nonvacuousWitnessA2`,
`nonvacuousWitnessA1`, `nonvacuousWitnessA3`, and `nonvacuousWitnessA4` (using `CompleteGraphPoincare`,
`WitnessAssumptionBuilders`, `AzumaHorizonBounds` with `N_ub = 100`, and `TransverseBounds`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Standing Assumptions `(A2)`, `(A1)`, `(A3)` -/

/-- Concrete `(A2)`: distinct mini-batches (`b₁ ≠ b₂`) with holonomy scale `E₀ = 1`. -/
def nonvacuousWitnessA2 :
    StandingAssumption2_DistinctMiniBatch witnessSetting nonvacuousWitnessArch :=
  witness_mkA2_constE0 witnessSetting nonvacuousWitnessArch 1 zero_lt_one
    (fun _ B₁ B₂ => B₁ ≠ B₂) (fun _ _ => ⟨0, by decide⟩) (fun _ _ => ⟨1, by decide⟩)
    (fun _ h => by have h0 := congrArg Fin.val (congrFun h ⟨0, by decide⟩); simp at h0)
    (fun _ h => by have h0 := congrArg Fin.val (congrFun h ⟨0, by decide⟩); simp at h0)

/-- Concrete `(A1)`: `InSubEoSRegion = StageCorridor`, `η = 1/200 < η_cat = 1/3`,
`lam_w = 6`, `R_taylor = 1/100`, `C_ov = 0`. -/
def nonvacuousWitnessA1 :
    StandingAssumption1_StepSize witnessSetting nonvacuousWitnessArch nonvacuousWitnessA2 :=
  witness_mkA1_of_bounds witnessSetting nonvacuousWitnessArch nonvacuousWitnessA2
    (fun s θ => nonvacuousWitnessArch.StageCorridor s θ)
    (1 / 3) (fun _ => 6) (fun _ => 1 / 100) 1 zero_lt_one
    (standingAssumption2_E_min_eq_const nonvacuousWitnessA2 1 fun _ _ => rfl)
    (by dsimp [witnessSetting, witnessOpt]; norm_num)
    (by dsimp [witnessSetting, witnessOpt]; norm_num)
    (fun _ => by norm_num)
    (fun _ => by norm_num)
    (fun _ => by norm_num)
    (fun _ => by dsimp [nonvacuousWitnessArch]; norm_num)

/-- Concrete `(A3)`: unpinched small initialization at `witnessTheta0`, `r_act = 1/100`,
`γ_target = 9/10`, and positive symmetry-breaking seed `δ_init = witnessSeedEps = 2⁻⁴⁰`. -/
def nonvacuousWitnessA3 :
    StandingAssumption3_SmallFullRankInit witnessSetting nonvacuousWitnessArch
      nonvacuousWitnessA1 witnessTheta0 :=
  witness_mkA3_of_bounds witnessSetting nonvacuousWitnessArch nonvacuousWitnessA1 witnessTheta0
    (1 / 100) (9 / 10) (fun _ => witnessSeedEps)
    witness_hθ0_corridor
    (by norm_num) (by norm_num) (by norm_num)
    (by dsimp [witnessSetting, witnessOpt]; norm_num)
    (by dsimp [witnessSetting, witnessOpt, nonvacuousWitnessArch]; norm_num)
    (by
      have hb := witness_boxBounds_of_inBoxCone (witness_hθ0_corridor 0).2.2
      rw [witness_m_noisy_eq witnessTheta0 (fun j => witness_box_protoZ0_pos hb j 2)]
      have hm := witness_box_protoMargin hb
      dsimp [nonvacuousWitnessArch]; linarith [hm.1.1])
    (fun _ => by dsimp [witnessSeedEps]; positivity)
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      change witnessSeedEps ≤
        ‖Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U 0)
          (vanillaParamsToEuclid witnessTheta0)‖
      rw [witness_arch_U0_eq]
      have hge := witness_orthCompl_norm_ge_of_pair_diff witnessU0
        (vanillaParamsToEuclid witnessTheta0) ⟨0, Sum.inl (0, 0)⟩ ⟨0, Sum.inl (1, 0)⟩
        (fun p hp => hp.1 0)
      have hdiff : |(vanillaParamsToEuclid witnessTheta0 ⟨0, Sum.inl (0, 0)⟩) -
          (vanillaParamsToEuclid witnessTheta0 ⟨0, Sum.inl (1, 0)⟩)| / 2 = witnessSeedEps := by
        have h00 : vanillaParamsToEuclid witnessTheta0 ⟨0, Sum.inl (0, 0)⟩ =
            1 / 4 + witnessSeedEps := by
          dsimp [vanillaParamsToEuclid, witnessTheta0]; norm_num
        have h10 : vanillaParamsToEuclid witnessTheta0 ⟨0, Sum.inl (1, 0)⟩ =
            1 / 4 - witnessSeedEps := by
          dsimp [vanillaParamsToEuclid, witnessTheta0]; norm_num
        rw [h00, h10, show ((1 / 4 : ℝ) + witnessSeedEps) - (1 / 4 - witnessSeedEps) =
            2 * witnessSeedEps by ring, abs_of_pos (by dsimp [witnessSeedEps]; positivity)]
        ring
      linarith)
    witness_hθ0_corridor

/-! ## Section 2: Horizon, Ball & Tube Budget Helpers for `(A4)` -/

lemma witness_theta0_euclid_norm_le_one : ‖vanillaParamsToEuclid witnessTheta0‖ ≤ 1 := by
  have heps : (0 : ℝ) ≤ witnessSeedEps ∧ witnessSeedEps ≤ 1 / 1000 := by
    dsimp [witnessSeedEps]; constructor <;> norm_num
  rw [← sq_le_sq₀ (norm_nonneg _) zero_le_one, witness_euclid_norm_sq_eq]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
    Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
    Fin.sum_univ_succ, Fin.sum_univ_one]
  dsimp [vanillaParamsToEuclid, witnessConeIdx, witnessTheta0]
  norm_num; nlinarith [heps.1, heps.2]

lemma witness_theta0_r_loc_le : nonvacuousWitnessArch.r_loc witnessTheta0 ≤ 36 / 100 := by
  have heps : (0 : ℝ) ≤ witnessSeedEps ∧ witnessSeedEps ≤ 1 / 1000 := by
    dsimp [witnessSeedEps]; constructor <;> norm_num
  dsimp [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm, nonvacuousWitnessArch]
  rw [Finset.sum_singleton, Fin.sum_univ_two]
  erw [Fin.sum_univ_one, Fin.sum_univ_one]
  dsimp [witnessTheta0]
  refine Real.sqrt_le_iff.mpr ⟨by norm_num, ?_⟩
  norm_num; nlinarith [heps.1, heps.2]

lemma witness_totalSteps_le_100 :
    canonicalCumSteps nonvacuousWitnessArch (fun _ => 253 / 500) (fun _ => 41 / 50)
      (fun s => max 1 (nonvacuousWitnessArch.κ_hit_sup s)) (1 / 4) 1 ≤ 100 := by
  refine witness_canonicalCumSteps_K_le_of_bounds nonvacuousWitnessArch
    (fun _ => 253 / 500) (fun _ => 41 / 50) (fun s => max 1 (nonvacuousWitnessArch.κ_hit_sup s))
    (1 / 4) (κ_hi := fun _ => 5) (log_ub := 3 / 2) (N_ub := fun _ => 100) (T_ub := 100)
    (fun _ => by decide)
    (by dsimp [witnessSetting, witnessOpt]; norm_num)
    (fun _ => by norm_num)
    (fun _ => le_trans zero_le_one (le_max_left _ _))
    (fun s => by obtain rfl : s = 0 := Subsingleton.elim s 0; exact max_le (by norm_num) witness_kappa_hit_sup_le)
    witness_log_four_le_three_halves
    (fun _ => by dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]; norm_num)
    (fun _ => by dsimp [witnessSetting, witnessOpt]; norm_num)
    (by simp)

private lemma witness_theta0_orthCompl_le :
    ‖Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U 0)
        (vanillaParamsToEuclid witnessTheta0)‖ ≤ 4 * witnessSeedEps := by
  have heps : (0 : ℝ) ≤ witnessSeedEps := by dsimp [witnessSeedEps]; positivity
  rw [witness_arch_U0_eq]
  have hnear := starProjection_nearest_mem witnessU0 (vanillaParamsToEuclid witnessTheta0)
    (vanillaParamsToEuclid witnessThetaSym) ⟨fun _ => rfl, rfl, fun _ => rfl⟩
  refine hnear.trans ?_
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), witness_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 10,
      ((vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym)
          (witnessConeIdx k)) ^ 2 ≤ witnessSeedEps ^ 2 := fun k => by
    fin_cases k <;> simp only [PiLp.sub_apply] <;>
      dsimp [vanillaParamsToEuclid, witnessConeIdx, witnessTheta0, witnessThetaSym] <;>
      norm_num <;> nlinarith
  calc ∑ k : Fin 10,
        ((vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym)
          (witnessConeIdx k)) ^ 2
      ≤ ∑ _k : Fin 10, witnessSeedEps ^ 2 := Finset.sum_le_sum fun k _ => hcoord k
    _ = 10 * witnessSeedEps ^ 2 := by simp
    _ ≤ (4 * witnessSeedEps) ^ 2 := by nlinarith [sq_nonneg witnessSeedEps]

private lemma witness_Twarm_le :
    Paper.Ch1.warmupHorizon (nonvacuousWitnessArch.r_loc witnessTheta0) (1 / 100)
      witnessSetting.opt.η (3 / 25) ‖nonvacuousWitnessArch.b_coh‖ 0 (9 / 10) ≤ 668 := by
  have hr := witness_theta0_r_loc_le
  have hr_nn : 0 ≤ nonvacuousWitnessArch.r_loc witnessTheta0 := by
    dsimp [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm]; positivity
  have hb : ‖nonvacuousWitnessArch.b_coh‖ = 1 := by
    dsimp [nonvacuousWitnessArch]; rw [witness_single_norm, abs_one]
  have hη : witnessSetting.opt.η = 1 / 200 := rfl
  rw [hb, hη]
  dsimp only [Paper.Ch1.warmupHorizon]
  refine max_le (Nat.succ_le_succ (Nat.ceil_le.mpr ?_)) (Nat.succ_le_succ (Nat.ceil_le.mpr ?_))
  · rw [div_le_iff₀ (by norm_num)]; norm_num at *; linarith
  · rw [div_le_iff₀ (by norm_num)]; norm_num at *; linarith

/-! ## Section 3: Concrete Standing Assumption `(A4)` -/

def witnessDataGraphPoincare : DataGraphPoincare witnessSetting nonvacuousWitnessArch :=
  witness_mkDataGraphPoincare_completeGraph
    { u_dir := witnessUDir
      hu_dir_bd := fun s θ _ => witness_u_dir_norm_le s θ
      β_s := fun _ => 41 / 50
      hβ_s_pos := fun _ => by norm_num
      hcoh_sig := witness_hcoh_sig
      M_cap := fun _ => witness_double_supp_cap.choose
      hM_frob_le := fun s => by
        obtain rfl : s = 0 := Subsingleton.elim s 0
        exact witness_double_supp_cap.choose_spec.1
      hdouble_supp_cap := fun _ => witness_double_supp_cap.choose_spec.2 }

/-- Concrete `(A4)`: complete-graph Poincaré (`lam_in = 256²`), double-suppression SNR
(`β_s = 41/50`), retention buffer (`M_buf = 71/100`, `μ_ret = 1`), 20-inequality box cone
(`G_cone = 1`, `Δ_cone_eff = 1/50`), noisy dilution (`noisy_support = {255}`), and `totalSteps ≤ 100`. -/
def nonvacuousWitnessA4 :
    StandingAssumption4_DataLaplacian witnessSetting nonvacuousWitnessArch
      nonvacuousWitnessA1 nonvacuousWitnessA3 where
  a_min := 3 / 25
  ξ_bar := 0
  ha_min_pos := by norm_num
  hphase0_snr := by
    have hb : ‖nonvacuousWitnessArch.b_coh‖ = 1 := by
      dsimp [nonvacuousWitnessArch]; rw [witness_single_norm, abs_one]
    dsimp [nonvacuousWitnessA3, witness_mkA3_of_bounds]; rw [hb]; norm_num
  ha_gain_lb := witness_phase0_a_gain_lb
  hξ_ub := witness_phase0_xi_zero
  W_graph := witnessDataGraphPoincare.W_graph
  hW_sym := witnessDataGraphPoincare.hW_sym
  lam_in := witnessDataGraphPoincare.lam_in
  hlam_in_pos := witnessDataGraphPoincare.hlam_in_pos
  hpoincare_gap := witnessDataGraphPoincare.hpoincare_gap
  u_dir := witnessDataGraphPoincare.u_dir
  hu_dir_bd := witnessDataGraphPoincare.hu_dir_bd
  β_s := witnessDataGraphPoincare.β_s
  hβ_s_pos := witnessDataGraphPoincare.hβ_s_pos
  hcoh_sig := witnessDataGraphPoincare.hcoh_sig
  hdouble_supp_snr := witnessDataGraphPoincare.hdouble_supp_snr
  M_buf := fun _ => 71 / 100
  hM_buf_pos := fun _ => by norm_num
  hM_buf_le := fun _ => by dsimp [nonvacuousWitnessArch]; norm_num
  μ_ret := fun _ => 1
  hμ_ret_pos := fun _ => by norm_num
  hstep_quarter := fun s => by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hpre : max (1 : ℝ) (nonvacuousWitnessArch.κ_pre_sup 0) ≤ 13 / 2 :=
      max_le (by norm_num) witness_kappa_pre_sup_le
    have hη : witnessSetting.opt.η = 1 / 200 := rfl
    rw [hη]; linarith
  hcat_trans := fun s => by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hlt := witness_L_trans_sup_le
    have hcat : nonvacuousWitnessA1.η_cat = 1 / 3 := rfl
    rw [hcat]; nlinarith
  hcat_buf := fun _ => by
    dsimp [Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet, nonvacuousWitnessArch]
    rw [inner_zero_left, abs_zero]; simp only [mul_zero, zero_mul]; norm_num
  hseg_smooth := witness_hseg_smooth
  hL_trans_bdd := witness_hL_trans_bdd
  M_cone := 20
  coneCoord := witnessConeCoord
  coneThresh := witnessConeThresh
  c_drift := witnessConeDrift
  hc_drift_nn := fun r => by fin_cases r <;> dsimp [witnessConeDrift] <;> norm_num
  Δ_cone := witnessConeDelta
  Δ_cone_eff := 1 / 50
  hΔ_cone_eff_pos := by norm_num
  G_cone := 1
  hG_cone_pos := by norm_num
  hcone_eq := fun _ _ => Iff.rfl
  hcone_init := witness_hcone_init
  hcone_step_bd := witness_hcone_step_bd
  hcone_affine_lb := witness_hcone_affine_lb
  m_entry := fun _ => 253 / 500
  hm_entry := witness_hm_entry
  hm_dir_affine_lb := witness_hm_dir_affine_lb
  hm_self_affine_lb := witness_hm_self_affine_lb
  δ_stage := 1 / 4
  hδ_stage_pos := by norm_num
  hTwarm_ball_budget := by
    have hr_act : nonvacuousWitnessA3.r_act = 1 / 100 := rfl
    have hT : (Paper.Ch1.warmupHorizon (nonvacuousWitnessArch.r_loc witnessTheta0)
        (1 / 100) witnessSetting.opt.η (3 / 25) ‖nonvacuousWitnessArch.b_coh‖ 0 (9 / 10) : ℝ) ≤
        668 := Nat.cast_le.mpr witness_Twarm_le
    have hθ := witness_theta0_euclid_norm_le_one
    have hG := witness_G_corridor_sup_le
    have hG_nn : 0 ≤ nonvacuousWitnessArch.G_corridor_sup :=
      (norm_nonneg _).trans (nonvacuousWitnessArch.le_G_corridor_sup Nat.zero_lt_one witnessTheta0
        (fun _ => ⟨0, by decide⟩) witness_hθ0_corridor)
    have hη : witnessSetting.opt.η = 1 / 200 := rfl
    have hR : nonvacuousWitnessArch.R_par = 10 := rfl
    dsimp only
    rw [hr_act, hR]
    have hη_eq : witnessSetting.opt.η = 1 / 200 := rfl
    calc ‖vanillaParamsToEuclid witnessTheta0‖ +
          (Paper.Ch1.warmupHorizon (nonvacuousWitnessArch.r_loc witnessTheta0)
            (1 / 100) witnessSetting.opt.η (3 / 25) ‖nonvacuousWitnessArch.b_coh‖ 0 (9 / 10) : ℝ) *
            (witnessSetting.opt.η * nonvacuousWitnessArch.G_corridor_sup)
        ≤ 1 + 668 * ((1 / 200 : ℝ) * (23 / 10)) := by
          rw [hη_eq] at hT ⊢
          gcongr
      _ ≤ 10 := by norm_num
  hball_horizon_budget := by
    have hT_real : ((canonicalCumSteps nonvacuousWitnessArch (fun _ => 253 / 500)
        (witnessDataGraphPoincare.β_s) (fun s => max 1 (nonvacuousWitnessArch.κ_hit_sup s))
        (1 / 4) 1 + 2 : ℕ) : ℝ) ≤ 102 := by exact_mod_cast Nat.add_le_add_right witness_totalSteps_le_100 2
    have hθ := witness_theta0_euclid_norm_le_one
    have hG := witness_G_corridor_sup_le
    have hG_nn : 0 ≤ nonvacuousWitnessArch.G_corridor_sup :=
      (norm_nonneg _).trans (nonvacuousWitnessArch.le_G_corridor_sup Nat.zero_lt_one witnessTheta0
        (fun _ => ⟨0, by decide⟩) witness_hθ0_corridor)
    have hη : witnessSetting.opt.η = 1 / 200 := rfl
    have hR : nonvacuousWitnessArch.R_par = 10 := rfl
    rw [hη, hR]
    calc ‖vanillaParamsToEuclid witnessTheta0‖ + _ * ((1 / 200 : ℝ) * nonvacuousWitnessArch.G_corridor_sup)
        ≤ 1 + 102 * ((1 / 200 : ℝ) * (23 / 10)) := by gcongr
      _ ≤ 10 := by norm_num
  htube_horizon_budget := fun s => by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hL_nn : 0 ≤ nonvacuousWitnessArch.L_trans_sup 0 :=
      le_csSup (witness_hL_trans_bdd 0) (Or.inl rfl)
    have hL_le := witness_L_trans_sup_le
    have hη : witnessSetting.opt.η = 1 / 200 := rfl
    refine witness_homogeneous_tube_budget_of_exp
      (mul_nonneg (by rw [hη]; norm_num) hL_nn) (norm_nonneg _)
      witness_theta0_orthCompl_le (Nat.add_le_add_right witness_totalSteps_le_100 2) ?_
      witness_exp_three_lt.le ?_
    · rw [hη]; calc ((102 : ℕ) : ℝ) * ((1 / 200 : ℝ) * nonvacuousWitnessArch.L_trans_sup 0)
          ≤ ((102 : ℕ) : ℝ) * ((1 / 200 : ℝ) * 3) := by gcongr
        _ ≤ 3 := by norm_num
    · dsimp [witnessSeedEps, nonvacuousWitnessArch]; norm_num
  hcone_drift_budget := fun r => by
    have hT_real : ((canonicalCumSteps nonvacuousWitnessArch (fun _ => 253 / 500)
        (witnessDataGraphPoincare.β_s) (fun s => max 1 (nonvacuousWitnessArch.κ_hit_sup s))
        (1 / 4) 1 : ℕ) : ℝ) ≤ 100 := by exact_mod_cast witness_totalSteps_le_100
    have hcd_nn : 0 ≤ witnessConeDrift r := by fin_cases r <;> dsimp [witnessConeDrift] <;> norm_num
    have hη : witnessSetting.opt.η = 1 / 200 := rfl
    rw [hη]
    calc (1 / 50 : ℝ) + _ * ((1 / 200 : ℝ) * witnessConeDrift r)
        ≤ 1 / 50 + 100 * ((1 / 200 : ℝ) * witnessConeDrift r) := by gcongr
      _ = witnessConeDelta r := by dsimp [witnessConeDelta]; ring
  noisy_support := ({⟨255, by decide⟩} : Finset (Fin 256))
  c_curv_noisy := (1 / 200 : ℝ) * (23 / 10) ^ 2
  hc_curv_noisy_nn := by norm_num
  hnoisy_affine_ub := witness_hnoisy_affine_ub
  hpool_capacity := by
    have hb := witness_boxBounds_of_inBoxCone (witness_hθ0_corridor 0).2.2
    have hm0 : (1161 / 2500 : ℝ) ≤ nonvacuousWitnessArch.γ_mem - nonvacuousWitnessArch.m_noisy_of witnessTheta0 := by
      rw [witness_m_noisy_eq witnessTheta0 (fun j => witness_box_protoZ0_pos hb j 2)]
      have hpm := (witness_box_protoMargin hb).1.1
      dsimp [nonvacuousWitnessArch]; linarith
    have hT_real : ((canonicalCumSteps nonvacuousWitnessArch (fun _ => 253 / 500)
        (witnessDataGraphPoincare.β_s) (fun s => max 1 (nonvacuousWitnessArch.κ_hit_sup s))
        (1 / 4) 1 : ℕ) : ℝ) ≤ 100 := by exact_mod_cast witness_totalSteps_le_100
    have hL : max (1 : ℝ) nonvacuousWitnessArch.L_noisy_sup ≤ 61 / 10 :=
      max_le (by norm_num) witness_L_noisy_sup_le
    rw [Finset.card_singleton, Nat.cast_one, max_eq_left le_rfl, one_mul]
    have hη : witnessSetting.opt.η = 1 / 200 := rfl
    have hn : (witnessSetting.data.n_samples : ℝ) = 256 := by norm_num
    rw [hη, hn]
    calc 2 * _ * ((1 / 200 : ℝ) * (max (1 : ℝ) nonvacuousWitnessArch.L_noisy_sup / 256 + (1 / 200 : ℝ) * (23 / 10) ^ 2))
        ≤ 2 * 100 * ((1 / 200 : ℝ) * ((61 / 10 : ℝ) / 256 + (1 / 200 : ℝ) * (23 / 10) ^ 2)) := by gcongr
      _ < 1161 / 2500 := by norm_num
      _ ≤ nonvacuousWitnessArch.γ_mem - nonvacuousWitnessArch.m_noisy_of witnessTheta0 := hm0

end
end
end Paper.CoherentFitting
