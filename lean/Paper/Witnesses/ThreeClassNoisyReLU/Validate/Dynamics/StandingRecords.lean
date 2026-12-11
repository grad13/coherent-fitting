module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.SupremumBounds
public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.ConeAndPhase0Drift
public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.MarginAndNoisyDrift
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
public import Paper.Witnesses.Common.TwoLayer.WitnessAssumptionBuilders
public import Paper.Witnesses.Common.Algebra.AzumaHorizonBounds
public import Paper.Witnesses.Common.Smoothness.TransverseBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.StandingRecords — Standing Assumptions `A1`–`A4`

Assembles the concrete 3-class noisy-label witness standing-assumption records `witness2A2`,
`witness2A1`, `witness2A3`, and `witness2A4` (using `CompleteGraphPoincare`,
`WitnessAssumptionBuilders`, `AzumaHorizonBounds` with `N_ub = 58`, `δ_stage = 1 / 16`, and
`TransverseBounds`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Standing Assumptions `(A2)`, `(A1)`, `(A3)` -/

/-- Concrete `(A2)`: distinct mini-batches (`b₁ ≠ b₂`) with holonomy scale `E₀ = 1`. -/
def witness2A2 :
    StandingAssumption2_DistinctMiniBatch witness2Setting witness2Arch :=
  witness_mkA2_constE0 witness2Setting witness2Arch 1 zero_lt_one
    (fun _ B₁ B₂ => B₁ ≠ B₂) (fun _ _ => ⟨0, by decide⟩) (fun _ _ => ⟨1, by decide⟩)
    (fun _ h => by have h0 := congrArg Fin.val (congrFun h ⟨0, by decide⟩); simp at h0)
    (fun _ h => by have h0 := congrArg Fin.val (congrFun h ⟨0, by decide⟩); simp at h0)

/-- Concrete `(A1)`: `InSubEoSRegion = StageCorridor`, `η = 1/200 < η_cat = 1/6`,
`lam_w = 12`, `R_taylor = 1/100`, `C_ov = 0`. -/
def witness2A1 :
    StandingAssumption1_StepSize witness2Setting witness2Arch witness2A2 :=
  witness_mkA1_of_bounds witness2Setting witness2Arch witness2A2
    (fun s θ => witness2Arch.StageCorridor s θ)
    (1 / 6) (fun _ => 12) (fun _ => 1 / 100) 1 zero_lt_one
    (standingAssumption2_E_min_eq_const witness2A2 1 fun _ _ => rfl)
    (by dsimp [witness2Setting, witness2Opt]; norm_num)
    (by dsimp [witness2Setting, witness2Opt]; norm_num)
    (fun _ => by norm_num)
    (fun _ => by norm_num)
    (fun _ => by norm_num)
    (fun _ => by dsimp [witness2Arch]; norm_num)

private lemma witness2_theta0_protoZ0_pos (j : Fin 2) (p : Fin 3) :
    0 < witness2ProtoZ0 witness2Theta0 j p := by
  have heps : 0 < witness2SeedEps ∧ witness2SeedEps ≤ 1 / 1000 := by
    dsimp [witness2SeedEps]; constructor <;> norm_num
  fin_cases j <;> fin_cases p <;>
    dsimp [witness2ProtoZ0, witness2ProtoX, witness2Theta0] <;>
    norm_num <;> linarith [heps.1, heps.2]

/-- Exact noisy margin at `witness2Theta0`: `m_noisy_of witness2Theta0 = -11 / 8`. -/
lemma witness2_m_noisy_theta0_eq :
    witness2Arch.m_noisy_of witness2Theta0 = -(11 / 8 : ℝ) := by
  rw [witness2_m_noisy_eq witness2Theta0 (fun j => witness2_theta0_protoZ0_pos j 2)]
  dsimp [witness2ProtoMargin, witness2ProtoZ0, witness2ReadoutDiff, witness2ProtoX, witness2Theta0]
  ring

/-- Concrete `(A3)`: unpinched small initialization at `witness2Theta0`, `r_act = 1/10`,
`γ_target = 1/2`, and positive symmetry-breaking seed `δ_init = witness2SeedEps = 2⁻⁴⁵`. -/
def witness2A3 :
    StandingAssumption3_SmallFullRankInit witness2Setting witness2Arch
      witness2A1 witness2Theta0 :=
  witness_mkA3_of_bounds witness2Setting witness2Arch witness2A1 witness2Theta0
    (1 / 10) (1 / 2) (fun _ => witness2SeedEps)
    witness2_hθ0_corridor
    (by norm_num) (by norm_num) (by norm_num)
    (by dsimp [witness2Setting, witness2Opt]; norm_num)
    (by dsimp [witness2Setting, witness2Opt, witness2Arch]; norm_num)
    (by rw [witness2_m_noisy_theta0_eq]; dsimp [witness2Arch]; norm_num)
    (fun _ => by dsimp [witness2SeedEps]; positivity)
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      change witness2SeedEps ≤
        ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U 0)
          (vanillaParamsToEuclid witness2Theta0)‖
      simp_rw [witness2_arch_U0_eq]
      have hge := witness_orthCompl_norm_ge_of_pair_diff witness2U0
        (vanillaParamsToEuclid witness2Theta0) ⟨0, Sum.inl (0, 0)⟩ ⟨0, Sum.inl (1, 0)⟩
        (fun p hp => hp.1 0)
      have hdiff : |(vanillaParamsToEuclid witness2Theta0 ⟨0, Sum.inl (0, 0)⟩) -
          (vanillaParamsToEuclid witness2Theta0 ⟨0, Sum.inl (1, 0)⟩)| / 2 = witness2SeedEps := by
        have h00 : vanillaParamsToEuclid witness2Theta0 ⟨0, Sum.inl (0, 0)⟩ =
            1 / 4 + witness2SeedEps := by
          dsimp [vanillaParamsToEuclid, witness2Theta0]; norm_num
        have h10 : vanillaParamsToEuclid witness2Theta0 ⟨0, Sum.inl (1, 0)⟩ =
            1 / 4 - witness2SeedEps := by
          dsimp [vanillaParamsToEuclid, witness2Theta0]; norm_num
        rw [h00, h10, show ((1 / 4 : ℝ) + witness2SeedEps) - (1 / 4 - witness2SeedEps) =
            2 * witness2SeedEps by ring, abs_of_pos (by dsimp [witness2SeedEps]; positivity)]
        ring
      linarith)
    witness2_hθ0_corridor

/-! ## Section 2: Horizon, Ball & Tube Budget Helpers for `(A4)` -/

lemma witness2_theta0_euclid_norm_le : ‖vanillaParamsToEuclid witness2Theta0‖ ≤ 137 / 100 := by
  have heps : (0 : ℝ) ≤ witness2SeedEps ∧ witness2SeedEps ≤ 1 / 1000 := by
    dsimp [witness2SeedEps]; constructor <;> norm_num
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), witness2_euclid_norm_sq_eq]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
    Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
    Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_one]
  dsimp [vanillaParamsToEuclid, witness2ConeIdx, witness2Theta0]
  norm_num; nlinarith [heps.1, heps.2]

lemma witness2_theta0_r_loc_le : witness2Arch.r_loc witness2Theta0 ≤ 3536 / 10000 := by
  have heps : (0 : ℝ) ≤ witness2SeedEps ∧ witness2SeedEps ≤ 1 / 1000 := by
    dsimp [witness2SeedEps]; constructor <;> norm_num
  dsimp only [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm]
  rw [show witness2Arch.rLocLayers = {0} from rfl, Finset.sum_singleton]
  change Real.sqrt (∑ r : Fin 2, ∑ c : Fin 1, (witness2Theta0 0).W r c ^ 2) ≤ 3536 / 10000
  rw [Fin.sum_univ_two, Fin.sum_univ_one, Fin.sum_univ_one]
  dsimp [witness2Theta0]
  refine Real.sqrt_le_iff.mpr ⟨by norm_num, ?_⟩
  norm_num; nlinarith [heps.1, heps.2]

private lemma witness2_log_16_le_three : Real.log (1 / (1 / 16 : ℝ)) ≤ 3 := by
  rw [one_div, one_div, inv_inv, show (16 : ℝ) = (4 : ℝ) ^ (2 : ℕ) by norm_num, Real.log_pow, Nat.cast_ofNat]
  linarith [witness_log_four_le_three_halves]

/-- Total stage-1 horizon bound `canonicalCumSteps ... 1 ≤ 58`. -/
lemma witness2_totalSteps_le :
    canonicalCumSteps witness2Arch (fun _ => 5663 / 10000) (fun _ => 1269 / 1000)
      (fun s => max 1 (witness2Arch.κ_hit_sup s)) (1 / 16) 1 ≤ 58 := by
  refine witness_canonicalCumSteps_K_le_of_bounds witness2Arch
    (fun _ => 5663 / 10000) (fun _ => 1269 / 1000)
    (fun s => max 1 (witness2Arch.κ_hit_sup s))
    (1 / 16) (κ_hi := fun _ => 2339 / 1000) (log_ub := 3) (N_ub := fun _ => 58) (T_ub := 58)
    (fun _ => by decide)
    (by dsimp [witness2Setting, witness2Opt]; norm_num)
    (fun _ => by norm_num)
    (fun _ => le_trans zero_le_one (le_max_left _ _))
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      exact max_le (by norm_num) witness2_kappa_hit_sup_le)
    witness2_log_16_le_three
    (fun _ => by dsimp [witness2Arch, witness2Setting, witness2Opt]; norm_num)
    (fun _ => by dsimp [witness2Setting, witness2Opt]; norm_num)
    (by simp)

private lemma witness2_theta0_orthCompl_le :
    ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U 0)
        (vanillaParamsToEuclid witness2Theta0)‖ ≤ 4 * witness2SeedEps := by
  have heps : (0 : ℝ) ≤ witness2SeedEps := by dsimp [witness2SeedEps]; positivity
  rw [witness2_arch_U0_eq]
  have hnear := starProjection_nearest_mem witness2U0 (vanillaParamsToEuclid witness2Theta0)
    (vanillaParamsToEuclid witness2ThetaSym) ⟨fun _ => rfl, rfl, fun _ => rfl⟩
  refine hnear.trans ?_
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), witness2_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 13,
      ((vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid witness2ThetaSym)
          (witness2ConeIdx k)) ^ 2 ≤ witness2SeedEps ^ 2 := fun k => by
    fin_cases k <;> simp only [PiLp.sub_apply] <;>
      dsimp [vanillaParamsToEuclid, witness2ConeIdx, witness2Theta0, witness2ThetaSym] <;>
      norm_num <;> nlinarith
  calc ∑ k : Fin 13,
        ((vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid witness2ThetaSym)
          (witness2ConeIdx k)) ^ 2
      ≤ ∑ _k : Fin 13, witness2SeedEps ^ 2 := Finset.sum_le_sum fun k _ => hcoord k
    _ = 13 * witness2SeedEps ^ 2 := by simp
    _ ≤ (4 * witness2SeedEps) ^ 2 := by nlinarith [sq_nonneg witness2SeedEps]

private lemma witness2_Twarm_le :
    Paper.Ch1.warmupHorizon (witness2Arch.r_loc witness2Theta0) (1 / 10)
      witness2Setting.opt.η (1543 / 10000) ‖witness2Arch.b_coh‖ 0 (1 / 2) ≤ 918 := by
  have hr := witness2_theta0_r_loc_le
  have hr_nn : 0 ≤ witness2Arch.r_loc witness2Theta0 := by
    dsimp [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm]; positivity
  have hb : ‖witness2Arch.b_coh‖ = 1 := by
    dsimp [witness2Arch]; rw [witness_single_norm, abs_one]
  have hη : witness2Setting.opt.η = 1 / 200 := rfl
  rw [hb, hη]
  dsimp only [Paper.Ch1.warmupHorizon]
  refine max_le (Nat.succ_le_succ (Nat.ceil_le.mpr ?_)) (Nat.succ_le_succ (Nat.ceil_le.mpr ?_))
  · rw [div_le_iff₀ (by norm_num)]; norm_num at *; linarith
  · rw [div_le_iff₀ (by norm_num)]; norm_num at *; linarith

/-! ## Section 3: Concrete Standing Assumption `(A4)` -/

def witness2DataGraphPoincare : DataGraphPoincare witness2Setting witness2Arch :=
  witness_mkDataGraphPoincare_completeGraph
    { u_dir := witness2UDir
      hu_dir_bd := fun s θ _ => witness2_uDir_norm_le s θ
      β_s := fun _ => 1269 / 1000
      hβ_s_pos := fun _ => by norm_num
      hcoh_sig := witness2_hcoh_sig
      M_cap := fun _ => witness2_double_supp_cap.choose
      hM_frob_le := fun s => by
        obtain rfl : s = 0 := Subsingleton.elim s 0
        exact witness2_double_supp_cap.choose_spec.1
      hdouble_supp_cap := fun _ => witness2_double_supp_cap.choose_spec.2 }

/-- Concrete `(A4)`: complete-graph Poincaré (`lam_in = 256²`), double-suppression SNR
(`β_s = 1269/1000`), retention buffer (`M_buf = 3/4`, `μ_ret = 1269/1000`), 26-inequality box cone
(`G_cone = 1`, `Δ_cone_eff = 827/50000`), noisy dilution (`noisy_support = {255}`), `δ_stage = 1/16`,
and `totalSteps ≤ 58`. -/
def witness2A4 :
    StandingAssumption4_DataLaplacian witness2Setting witness2Arch
      witness2A1 witness2A3 where
  a_min := 1543 / 10000
  ξ_bar := 0
  ha_min_pos := by norm_num
  hphase0_snr := by
    have hb : ‖witness2Arch.b_coh‖ = 1 := by
      dsimp [witness2Arch]; rw [witness_single_norm, abs_one]
    dsimp [witness2A3, witness_mkA3_of_bounds]; rw [hb]; norm_num
  ha_gain_lb := witness2_ha_gain_lb
  hξ_ub := witness2_hξ_ub
  W_graph := witness2DataGraphPoincare.W_graph
  hW_sym := witness2DataGraphPoincare.hW_sym
  lam_in := witness2DataGraphPoincare.lam_in
  hlam_in_pos := witness2DataGraphPoincare.hlam_in_pos
  hpoincare_gap := witness2DataGraphPoincare.hpoincare_gap
  u_dir := witness2DataGraphPoincare.u_dir
  hu_dir_bd := witness2DataGraphPoincare.hu_dir_bd
  β_s := witness2DataGraphPoincare.β_s
  hβ_s_pos := witness2DataGraphPoincare.hβ_s_pos
  hcoh_sig := witness2DataGraphPoincare.hcoh_sig
  hdouble_supp_snr := witness2DataGraphPoincare.hdouble_supp_snr
  M_buf := fun _ => 3 / 4
  hM_buf_pos := fun _ => by norm_num
  hM_buf_le := fun _ => by dsimp [witness2Arch]; norm_num
  μ_ret := fun _ => 1269 / 1000
  hμ_ret_pos := fun _ => by norm_num
  hstep_quarter := fun s => by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hpre : max (1 : ℝ) (witness2Arch.κ_pre_sup 0) ≤ 2633 / 1000 :=
      max_le (by norm_num) witness2_kappa_pre_sup_le
    have hη : witness2Setting.opt.η = 1 / 200 := rfl
    rw [hη]; linarith
  hcat_trans := fun s => by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hlt := witness2_L_trans_sup_le
    have hcat : witness2A1.η_cat = 1 / 6 := rfl
    rw [hcat]; nlinarith
  hcat_buf := fun _ => by
    dsimp [Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet, witness2Arch]
    rw [inner_zero_left, abs_zero]; simp only [mul_zero, zero_mul]; norm_num
  hseg_smooth := witness2_hseg_smooth
  hL_trans_bdd := witness2_hL_trans_bdd
  M_cone := 26
  coneCoord := witness2ConeCoord
  coneThresh := witness2ConeThresh
  c_drift := witness2ConeDrift
  hc_drift_nn := fun r => by fin_cases r <;> dsimp [witness2ConeDrift] <;> norm_num
  Δ_cone := witness2ConeDelta
  Δ_cone_eff := 827 / 50000
  hΔ_cone_eff_pos := by norm_num
  G_cone := 1
  hG_cone_pos := by norm_num
  hcone_eq := fun _ _ => Iff.rfl
  hcone_init := witness2_hcone_init
  hcone_step_bd := witness2_hcone_step_bd
  hcone_affine_lb := witness2_hcone_affine_lb
  m_entry := fun _ => 5663 / 10000
  hm_entry := witness2_hm_entry
  hm_dir_affine_lb := witness2_hm_dir_affine_lb
  hm_self_affine_lb := witness2_hm_self_affine_lb
  δ_stage := 1 / 16
  hδ_stage_pos := by norm_num
  hTwarm_ball_budget := by
    have hT : (Paper.Ch1.warmupHorizon (witness2Arch.r_loc witness2Theta0)
        (1 / 10) witness2Setting.opt.η (1543 / 10000) ‖witness2Arch.b_coh‖ 0 (1 / 2) : ℝ) ≤
        918 := Nat.cast_le.mpr witness2_Twarm_le
    have hθ := witness2_theta0_euclid_norm_le
    have hG := witness2_G_corridor_sup_le
    have hG_nn : 0 ≤ witness2Arch.G_corridor_sup :=
      (norm_nonneg _).trans (witness2Arch.le_G_corridor_sup Nat.zero_lt_one witness2Theta0
        (fun _ => ⟨0, by decide⟩) witness2_hθ0_corridor)
    have hη : witness2Setting.opt.η = 1 / 200 := rfl
    have hR : witness2Arch.R_par = 12 := rfl
    dsimp only
    rw [hη] at hT
    rw [hR]
    calc ‖vanillaParamsToEuclid witness2Theta0‖ +
          (Paper.Ch1.warmupHorizon (witness2Arch.r_loc witness2Theta0)
            (1 / 10) (1 / 200) (1543 / 10000) ‖witness2Arch.b_coh‖ 0 (1 / 2) : ℝ) *
            ((1 / 200 : ℝ) * witness2Arch.G_corridor_sup)
        ≤ 137 / 100 + 918 * ((1 / 200 : ℝ) * (871 / 500)) := by gcongr
      _ ≤ 12 := by norm_num
  hball_horizon_budget := by
    have hT_real : ((canonicalCumSteps witness2Arch (fun _ => 5663 / 10000)
        witness2DataGraphPoincare.β_s (fun s => max 1 (witness2Arch.κ_hit_sup s))
        (1 / 16) 1 + 2 : ℕ) : ℝ) ≤ 60 := by exact_mod_cast Nat.add_le_add_right witness2_totalSteps_le 2
    have hθ := witness2_theta0_euclid_norm_le
    have hG := witness2_G_corridor_sup_le
    have hG_nn : 0 ≤ witness2Arch.G_corridor_sup :=
      (norm_nonneg _).trans (witness2Arch.le_G_corridor_sup Nat.zero_lt_one witness2Theta0
        (fun _ => ⟨0, by decide⟩) witness2_hθ0_corridor)
    have hη : witness2Setting.opt.η = 1 / 200 := rfl
    have hR : witness2Arch.R_par = 12 := rfl
    rw [hη, hR]
    calc ‖vanillaParamsToEuclid witness2Theta0‖ + _ * ((1 / 200 : ℝ) * witness2Arch.G_corridor_sup)
        ≤ 137 / 100 + 60 * ((1 / 200 : ℝ) * (871 / 500)) := by gcongr
      _ ≤ 12 := by norm_num
  htube_horizon_budget := fun s => by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hL_nn : 0 ≤ witness2Arch.L_trans_sup 0 :=
      le_csSup (witness2_hL_trans_bdd 0) (Or.inl rfl)
    have hL_le := witness2_L_trans_sup_le
    have hη : witness2Setting.opt.η = 1 / 200 := rfl
    refine witness_homogeneous_tube_budget_of_exp
      (mul_nonneg (by rw [hη]; norm_num) hL_nn) (norm_nonneg _)
      witness2_theta0_orthCompl_le (Nat.add_le_add_right witness2_totalSteps_le 2) ?_
      witness_exp_three_lt.le ?_
    · rw [hη]; calc ((60 : ℕ) : ℝ) * ((1 / 200 : ℝ) * witness2Arch.L_trans_sup 0)
          ≤ 60 * ((1 / 200 : ℝ) * (1463 / 250)) := by gcongr; norm_num
        _ ≤ 3 := by norm_num
    · dsimp [witness2SeedEps, witness2Arch]; norm_num
  hcone_drift_budget := fun r =>
    witness2_hcone_drift_budget_of_T_le witness2_totalSteps_le r
  noisy_support := ({⟨255, by decide⟩} : Finset (Fin 256))
  c_curv_noisy := 51 / 10000
  hc_curv_noisy_nn := by norm_num
  hnoisy_affine_ub := witness2_hnoisy_affine_ub
  hpool_capacity := by
    have hm0 : (11 / 8 : ℝ) = witness2Arch.γ_mem - witness2Arch.m_noisy_of witness2Theta0 := by
      rw [witness2_m_noisy_theta0_eq]; dsimp [witness2Arch]; norm_num
    have hT_real : ((canonicalCumSteps witness2Arch (fun _ => 5663 / 10000)
        witness2DataGraphPoincare.β_s (fun s => max 1 (witness2Arch.κ_hit_sup s))
        (1 / 16) 1 : ℕ) : ℝ) ≤ 58 := by exact_mod_cast witness2_totalSteps_le
    have hL : max (1 : ℝ) witness2Arch.L_noisy_sup ≤ 3559 / 1000 :=
      max_le (by norm_num) witness2_L_noisy_sup_le
    rw [Finset.card_singleton, Nat.cast_one, max_eq_left le_rfl, one_mul]
    have hη : witness2Setting.opt.η = 1 / 200 := rfl
    have hn : (witness2Setting.data.n_samples : ℝ) = 256 := by
      dsimp [witness2Setting, witness2Data]
    rw [hη, hn, ← hm0]
    calc 2 * _ * ((1 / 200 : ℝ) * (max (1 : ℝ) witness2Arch.L_noisy_sup / 256 + 51 / 10000))
        ≤ 2 * 58 * ((1 / 200 : ℝ) * ((3559 / 1000 : ℝ) / 256 + 51 / 10000)) := by gcongr
      _ < 11 / 8 := by norm_num

end
end
end Paper.CoherentFitting
