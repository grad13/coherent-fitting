module

public import Paper.Witnesses.TwoStageTanh.Validate.Dynamics.MarginAndNoisyDrift
public import Paper.Witnesses.TwoStageTanh.Validate.Dynamics.ConeAndPhase0Drift
public import Paper.Witnesses.TwoStageTanh.Validate.Corridor.SupremumBounds
public import Paper.Witnesses.TwoStageTanh.Validate.Corridor.TransversePoincareBounds
public import Paper.Witnesses.Common.TwoLayer.WitnessAssumptionBuilders
public import Paper.Witnesses.Common.Algebra.AzumaHorizonBounds
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Dynamics.StandingRecords — `A1`–`A4` Witness Records

Instantiates `tsA2` (`StandingAssumption2_DistinctMiniBatch`), `tsA1`
(`StandingAssumption1_StepSize`, `InSubEoSRegion := tsArch.StageCorridor`), `tsA3`
(`StandingAssumption3_SmallFullRankInit`), complete-graph Poincaré `ts_poincareSpec` & `tsDG`,
horizon bounds `ts_canonicalStageStepCount_le` (`N_stage s ≤ 68`), `ts_canonicalCumSteps_le`
(`T_total ≤ 136`), and `ts_Twarm_le` (`≤ 144`), and
`tsA4 : StandingAssumption4_DataLaplacian tsSetting tsArch tsA1 tsA3`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Standing Assumptions `(A2)`, `(A1)`, `(A3)` & Complete-Graph Poincaré -/

lemma ts_ab_distinct (_s : Fin 2) :
    (fun _ : Fin 512 => (⟨0, by decide⟩ : Fin 1024)) ≠ (fun _ : Fin 512 => ⟨1021, by decide⟩) := by
  intro h
  have h0 := congrArg (fun f : Fin 512 → Fin 1024 => (f 0).val) h
  norm_num at h0

/-- Concrete `(A2)` record with holonomy scale `E₀ = 1` and distinct batches `0` vs `1021`. -/
def tsA2 : StandingAssumption2_DistinctMiniBatch tsSetting tsArch :=
  witness_mkA2_constE0 tsSetting tsArch 1 zero_lt_one (fun _ B₁ B₂ => B₁ ≠ B₂)
    (fun _ _ => ⟨0, by decide⟩) (fun _ _ => ⟨1021, by decide⟩) ts_ab_distinct ts_ab_distinct

lemma tsA2_E_min (s : Fin 2) : tsA2.E_min s = 1 :=
  witness_mkA2_constE0_E_min tsSetting tsArch 1 zero_lt_one (fun _ B₁ B₂ => B₁ ≠ B₂)
    (fun _ _ => ⟨0, by decide⟩) (fun _ _ => ⟨1021, by decide⟩) ts_ab_distinct ts_ab_distinct s

/-- Concrete `(A1)` record (`InSubEoSRegion := tsArch.StageCorridor`, `η_cat = 1/16`,
`lam_w = 1`, `R_taylor = 1/10`). -/
def tsA1 : StandingAssumption1_StepSize tsSetting tsArch tsA2 :=
  witness_mkA1_of_bounds tsSetting tsArch tsA2
    (fun s θ => tsArch.StageCorridor s θ) (1 / 16) (fun _ => 1) (fun _ => 1 / 10)
    1 zero_lt_one tsA2_E_min
    (by dsimp [tsSetting, tsOpt]; norm_num) (by dsimp [tsSetting, tsOpt]; norm_num)
    (fun _ => zero_lt_one) (fun _ => by norm_num) (fun _ => by norm_num)
    (fun _ => by dsimp [tsArch]; norm_num)

/-- Concrete `(A3)` record (`r_act = 1/100`, `γ_target = 9/10`,
`δ_init = if s = 0 then 125607/50000000000000000000 else 2 * tsSeedEps`). -/
def tsA3 : StandingAssumption3_SmallFullRankInit tsSetting tsArch tsA1 tsTheta0 :=
  witness_mkA3_of_bounds tsSetting tsArch tsA1 tsTheta0 (1 / 100) (9 / 10)
    (fun s => if s.val = 0 then 125607 / 50000000000000000000 else 2 * tsSeedEps)
    (fun s => ts_hθ0_corridor s) (by norm_num) (by norm_num) (by norm_num)
    (by dsimp [tsSetting, tsOpt]; norm_num) (by dsimp [tsSetting, tsOpt, tsArch]; norm_num)
    (by have hm := ts_theta0_margins.2.2; have hγm : tsArch.γ_mem = 0 := rfl; rw [hγm]; linarith)
    (fun s => by fin_cases s <;> [norm_num; (dsimp [tsSeedEps]; positivity)])
    (fun s => by
      fin_cases s
      · exact ts_theta0_norms.2.2.1.1
      · change 2 * tsSeedEps ≤
          ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U 1) (vanillaParamsToEuclid tsTheta0)‖
        exact ts_theta0_norms.2.2.2.ge)
    ts_hθ0_corridor

/-- Wrapper of `tsUDir` targeting `EuclideanSpace ℝ (Fin tsArch.d_feat)` directly. -/
def tsUDirFeat (s : Fin 2) (θ : VanillaParams tsSetting.model) :
    EuclideanSpace ℝ (Fin tsArch.d_feat) :=
  WithLp.toLp 2 fun k : Fin tsArch.d_feat => tsUDir s θ ⟨k.val, k.isLt⟩

lemma ts_uDirFeat_norm_le (s : Fin 2) (θ : VanillaParams tsSetting.model) :
    ‖tsUDirFeat s θ‖ ≤ 1 := by
  rw [← sq_le_sq₀ (norm_nonneg _) zero_le_one, witnessEuclid_norm_sq]
  have hsum : ∑ i : Fin tsArch.d_feat, (tsUDirFeat s θ i) ^ 2 = ∑ i : Fin 27, (tsUDir s θ i) ^ 2 :=
    Fintype.sum_equiv (Fin.castOrderIso (rfl : tsArch.d_feat = 27)).toEquiv _ _ fun _ => rfl
  rw [hsum, ← witnessEuclid_norm_sq, sq_le_sq₀ (norm_nonneg _) zero_le_one]
  exact ts_uDir_norm_le s θ

lemma ts_inner_uDirFeat_vecMean (s : Fin 2) (θ : VanillaParams tsSetting.model) :
    inner ℝ (tsUDirFeat s θ) (vecMean (uniformPoolProb 1024) (tsArch.g_pool_of s θ)) =
      inner ℝ (tsUDir s θ) (vecMean (uniformPoolProb 1024) (tsArch.g_pool_of s θ)) := by
  rw [PiLp.inner_apply, PiLp.inner_apply]
  refine Finset.sum_bij (fun (i : Fin tsArch.d_feat) _ => (⟨i.val, i.isLt⟩ : Fin 27))
    (fun _ _ => Finset.mem_univ _)
    (fun _ _ _ _ h => Fin.ext (by simpa [Fin.ext_iff] using h))
    (fun j _ => ⟨⟨j.val, j.isLt⟩, Finset.mem_univ _, Fin.ext rfl⟩)
    (fun ⟨k, hk⟩ _ => ?_)
  dsimp [tsUDirFeat, vecMean, uniformPoolProb, VanillaStageArchitecture.g_pool_of, tsArch]

/-- Complete-graph Poincaré specification on `Fin 1024` (`lam_in = 1024 ^ 2`,
`β_s 0 = 5639 / 2500`, `β_s 1 = 22603 / 10000`). -/
def ts_poincareSpec : CompleteGraphPoincareSpec tsSetting tsArch where
  u_dir := tsUDirFeat
  hu_dir_bd := fun s θ _ => ts_uDirFeat_norm_le s θ
  β_s := fun s : Fin 2 => if s.val = 0 then 5639 / 2500 else 22603 / 10000
  hβ_s_pos := fun s => by fin_cases s <;> norm_num
  hcoh_sig := fun s θ hcorr hs hm => by
    rw [ts_inner_uDirFeat_vecMean]
    exact ts_hcoh_sig s θ hcorr hs hm
  M_cap := fun s => (ts_double_supp_cap s).choose
  hM_frob_le s := (ts_double_supp_cap s).choose_spec.1
  hdouble_supp_cap s := (ts_double_supp_cap s).choose_spec.2

def tsDG : DataGraphPoincare tsSetting tsArch :=
  witness_mkDataGraphPoincare_completeGraph ts_poincareSpec

/-! ## Section 2: Horizon & Warm-Up Bounds (`N_stage ≤ 68`, `T_total ≤ 136`, `T_warm_max ≤ 144`) -/

lemma ts_log16_le : Real.log 16 ≤ 28 / 10 := by
  rw [Real.log_le_iff_le_exp (by norm_num)]
  have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 7 / 10) 5
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_one] at hs
  norm_num [Nat.factorial] at hs
  have hpow : (2 : ℝ) ^ 4 ≤ (Real.exp (7 / 10)) ^ 4 :=
    pow_le_pow_left₀ (by norm_num) (by linarith) 4
  rw [← Real.exp_nat_mul, show (4 : ℕ) * (7 / 10 : ℝ) = 28 / 10 by norm_num,
    show (2 : ℝ) ^ 4 = 16 by norm_num] at hpow
  exact hpow

lemma ts_canonicalStageStepCount_le (s : Fin 2) :
    canonicalStageStepCount tsArch
      (fun s : Fin 2 => if s.val = 0 then (148140067 / 250000000 : ℝ) else 148061749 / 250000000)
      (fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000)
      (fun s => max 1 (tsArch.κ_hit_sup s)) (1 / 16) s ≤ 68 :=
  witness_canonicalStageStepCount_le_of_bounds tsArch _ _ _ (1 / 16) s
    (κ_hi := if s.val = 0 then (383699 / 10000 : ℝ) else 384237 / 10000)
    (log_ub := 28 / 10) (N_ub := 68)
    (by decide) (by dsimp [tsSetting, tsOpt]; norm_num) (by fin_cases s <;> norm_num)
    (le_trans zero_le_one (le_max_left _ _))
    (by fin_cases s; exact max_le (by norm_num) ts_kappa_hit_sup_le.1;
        exact max_le (by norm_num) ts_kappa_hit_sup_le.2)
    (by rw [show (1 / (1 / 16 : ℝ)) = 16 by norm_num]; exact ts_log16_le)
    (by fin_cases s <;> dsimp [tsArch, tsSetting, tsOpt] <;> norm_num)
    (by fin_cases s <;> dsimp [tsSetting, tsOpt] <;> norm_num)

lemma ts_canonicalCumSteps_le :
    canonicalCumSteps tsArch
      (fun s : Fin 2 => if s.val = 0 then (148140067 / 250000000 : ℝ) else 148061749 / 250000000)
      (fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000)
      (fun s => max 1 (tsArch.κ_hit_sup s)) (1 / 16) 2 ≤ 136 :=
  witness_canonicalCumSteps_K_le_of_bounds tsArch _ _ _ (1 / 16)
    (κ_hi := fun s : Fin 2 => if s.val = 0 then (383699 / 10000 : ℝ) else 384237 / 10000)
    (log_ub := 28 / 10) (N_ub := fun _ => 68) (T_ub := 136)
    (fun _ => by decide) (by dsimp [tsSetting, tsOpt]; norm_num) (fun s => by fin_cases s <;> norm_num)
    (fun _ => le_trans zero_le_one (le_max_left _ _))
    (fun s => by
      fin_cases s
      · exact max_le (by norm_num) ts_kappa_hit_sup_le.1
      · exact max_le (by norm_num) ts_kappa_hit_sup_le.2)
    (by rw [show (1 / (1 / 16 : ℝ)) = 16 by norm_num]; exact ts_log16_le)
    (fun s => by fin_cases s <;> dsimp [tsArch, tsSetting, tsOpt] <;> norm_num)
    (fun s => by fin_cases s <;> dsimp [tsSetting, tsOpt] <;> norm_num)
    (by simp)

lemma ts_Twarm_le :
    Paper.Ch1.warmupHorizon (tsArch.r_loc tsTheta0) tsA3.r_act
      tsSetting.opt.η (106 / 125) ‖tsArch.b_coh‖ (207 / 10000) tsA3.γ_target ≤ 144 := by
  have hr_act : tsA3.r_act = 1 / 100 := rfl
  have hγ : tsA3.γ_target = 9 / 10 := rfl
  have hη : tsSetting.opt.η = 1 / 200 := rfl
  rw [hr_act, hγ, hη, ts_b_coh_norm_eq_one]
  dsimp only [Paper.Ch1.warmupHorizon]
  have hr0 := ts_theta0_norms.2.1
  have hr0_nn : 0 ≤ tsArch.r_loc tsTheta0 := by
    dsimp [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm]; positivity
  refine max_le ?_ ?_
  · have hceil : Nat.ceil ((1 / 100 + tsArch.r_loc tsTheta0) /
        (1 / 200 * (106 / 125 * 1 - 207 / 10000))) ≤ 131 := by
      refine Nat.ceil_le.mpr ?_; rw [div_le_iff₀ (by norm_num)]; norm_num; linarith
    omega
  · have hceil : Nat.ceil (tsArch.r_loc tsTheta0 /
        (1 / 200 * (9 / 10 * (106 / 125) * 1 - 207 / 10000))) ≤ 143 := by
      refine Nat.ceil_le.mpr ?_; rw [div_le_iff₀ (by norm_num)]; norm_num; linarith
    omega

/-! ## Section 3: Standing Assumption `(A4)` (`tsA4`) -/

lemma ts_gDelta_sup_0_le : tsArch.G_Δ_sup 0 ≤ 6251573 / 1000000 :=
  ts_G_Delta_sup_0_le.trans (by norm_num)

/-- Concrete Standing Assumption `(A4)` for the 2-stage 3-class `.tanh` witness (`n = 1024`,
`m_b = 512`, `η = 1/200`, `M_cone = 54`, `noisy_support = {1021, 1022, 1023}`, `δ_stage = 1/16`,
`T_total ≤ 136`). -/
def tsA4 : StandingAssumption4_DataLaplacian tsSetting tsArch tsA1 tsA3 where
  a_min := 106 / 125
  ξ_bar := 207 / 10000
  ha_min_pos := by norm_num
  hphase0_snr := by rw [ts_b_coh_norm_eq_one]; dsimp [tsA3, witness_mkA3_of_bounds]; norm_num
  ha_gain_lb := ts_ha_gain_lb
  hξ_ub := ts_hξ_ub
  W_graph := tsDG.W_graph
  hW_sym := tsDG.hW_sym
  lam_in := tsDG.lam_in
  hlam_in_pos := tsDG.hlam_in_pos
  hpoincare_gap := tsDG.hpoincare_gap
  u_dir := tsDG.u_dir
  hu_dir_bd := tsDG.hu_dir_bd
  β_s := tsDG.β_s
  hβ_s_pos := tsDG.hβ_s_pos
  hcoh_sig := tsDG.hcoh_sig
  hdouble_supp_snr := tsDG.hdouble_supp_snr
  M_buf := fun _ => 39 / 40
  hM_buf_pos := fun _ => by norm_num
  hM_buf_le := fun _ => by dsimp [tsArch]; norm_num
  μ_ret := fun s => if s.val = 0 then 399 / 100 else 4
  hμ_ret_pos := fun s => by fin_cases s <;> norm_num
  hstep_quarter s := by
    have hpre : max 1 (tsArch.κ_pre_sup s) ≤
        if s.val = 0 then (383699 / 10000 : ℝ) else 384237 / 10000 := by
      fin_cases s
      · exact max_le (by norm_num) ts_kappa_pre_sup_le.1
      · exact max_le (by norm_num) ts_kappa_pre_sup_le.2
    fin_cases s <;> dsimp [tsSetting, tsOpt] at hpre ⊢ <;> linarith
  hcat_trans s := by
    fin_cases s <;> dsimp [tsA1, witness_mkA1_of_bounds]
    · linarith [ts_L_trans_sup_le.1]
    · linarith [ts_L_trans_sup_le.2]
  hcat_buf s := by
    fin_cases s
    · have hcuv : inner ℝ (tsArch.u_coarse 0) (tsArch.v₀ 0) = (3 / 16 : ℝ) := by
        rw [PiLp.inner_apply]
        change ∑ i : Fin 3, inner ℝ ((tsArch.u_coarse 0).ofLp i) ((tsArch.v₀ 0).ofLp i) = 3 / 16
        rw [Fin.sum_univ_three]; dsimp [tsArch]
        simp only [conj_trivial]; norm_num
      have hsqrt2 : (1 : ℝ) ≤ Real.sqrt 2 := by
        rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt (by norm_num)
      have hr_split : tsArch.r_split 0 ≤ 1 / 100 := by
        dsimp [VanillaStageArchitecture.r_split, tsArch]; exact div_le_self (by norm_num) hsqrt2
      have hRx : tsArch.R_x ≤ 12501 / 10000 := ts_R_x_le
      have hRx_nn := tsArch.hR_x_nn
      have hGΔ := ts_gDelta_sup_0_le
      have hGΔ_nn := tsArch.G_Δ_sup_nonneg 0
      have hr_nn := tsArch.hr_split_nn 0
      dsimp [Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet, tsA1,
        witness_mkA1_of_bounds, tsSetting, tsModel]
      rw [hcuv, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 16)]
      have hmul : (1 / 16 : ℝ) * ((3 / 16 : ℝ) * tsArch.r_split 0 * tsArch.G_Δ_sup 0 * tsArch.R_x ^ 2) ≤
          (1 / 16 : ℝ) * ((3 / 16 : ℝ) * (1 / 100) * (6251573 / 1000000) * (12501 / 10000) ^ 2) := by
        gcongr
      exact hmul.trans (by norm_num)
    · dsimp [tsArch, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet,
        tsA1, witness_mkA1_of_bounds, tsSetting, tsModel]
      rw [inner_zero_left, abs_zero]; simp only [zero_mul, mul_zero]; norm_num
  hseg_smooth := ts_hseg_smooth
  hL_trans_bdd := ts_hL_trans_bdd
  M_cone := 54
  coneCoord := tsConeCoord
  coneThresh := tsConeThresh
  c_drift := tsConeDrift
  hc_drift_nn := ts_coneDrift_nn
  Δ_cone := tsConeDelta
  Δ_cone_eff := 1 / 112
  hΔ_cone_eff_pos := by norm_num
  G_cone := 1
  hG_cone_pos := by norm_num
  hcone_eq := fun _ _ => Iff.rfl
  hcone_init := ts_hcone_init
  hcone_step_bd := ts_hcone_step_bd
  hcone_affine_lb := ts_hcone_affine_lb
  m_entry := fun s => if s.val = 0 then 148140067 / 250000000 else 148061749 / 250000000
  hm_entry := ts_hm_entry
  hm_dir_affine_lb := fun s θ hcorr hs hm => by
    have h_eq : tsDG.u_dir s θ = tsUDirFeat s θ := rfl
    rw [h_eq, ts_inner_uDirFeat_vecMean]
    exact ts_hm_dir_affine_lb s θ hcorr hs hm
  hm_self_affine_lb := ts_hm_self_affine_lb
  δ_stage := 1 / 16
  hδ_stage_pos := by norm_num
  hTwarm_ball_budget := by
    dsimp only
    have hnorm0 := ts_theta0_norms.1; have hG := ts_G_corridor_sup_le
    have hG_nn := tsArch.G_corridor_sup_nonneg
    have hTw : (Paper.Ch1.warmupHorizon (tsArch.r_loc tsTheta0) tsA3.r_act
        tsSetting.opt.η (106 / 125) ‖tsArch.b_coh‖ (207 / 10000) tsA3.γ_target : ℝ) ≤
        (144 : ℝ) := (Nat.cast_le (α := ℝ)).mpr ts_Twarm_le
    have hmul : (Paper.Ch1.warmupHorizon (tsArch.r_loc tsTheta0) tsA3.r_act
          tsSetting.opt.η (106 / 125) ‖tsArch.b_coh‖ (207 / 10000) tsA3.γ_target : ℝ) *
          (tsSetting.opt.η * tsArch.G_corridor_sup) ≤
        (144 : ℝ) * ((1 / 200 : ℝ) * (6251573 / 1000000)) :=
      mul_le_mul hTw (mul_le_mul_of_nonneg_left hG (by dsimp [tsSetting, tsOpt]; norm_num))
        (mul_nonneg (by dsimp [tsSetting, tsOpt]; norm_num) hG_nn) (by norm_num)
    have hR : tsArch.R_par = 24 := rfl; rw [hR]; linarith
  hball_horizon_budget := by
    have hβ : tsDG.β_s = fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000 := rfl
    have hη : tsSetting.opt.η = 1 / 200 := rfl
    have hR : tsArch.R_par = 24 := rfl
    rw [hβ, hη, hR]
    have hnorm0 := ts_theta0_norms.1; have hG := ts_G_corridor_sup_le
    have hG_nn := tsArch.G_corridor_sup_nonneg
    have hT : ((canonicalCumSteps tsArch
          (fun s : Fin 2 => if s.val = 0 then (148140067 / 250000000 : ℝ) else 148061749 / 250000000)
          (fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000)
          (fun s => max 1 (tsArch.κ_hit_sup s)) (1 / 16) 2 + 2 : ℕ) : ℝ) ≤ 138 :=
      by exact_mod_cast Nat.add_le_add_right ts_canonicalCumSteps_le 2
    calc ‖vanillaParamsToEuclid tsTheta0‖ + _ * ((1 / 200 : ℝ) * tsArch.G_corridor_sup)
        ≤ 1271687 / 500000 + 138 * ((1 / 200 : ℝ) * (6251573 / 1000000)) := by gcongr
      _ ≤ 24 := by norm_num
  htube_horizon_budget s := by
    have hβ : tsDG.β_s = fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000 := rfl
    rw [hβ]
    have hT_le := Nat.add_le_add_right ts_canonicalCumSteps_le 2
    have hη : tsSetting.opt.η = 1 / 200 := rfl
    fin_cases s
    · have hL_nn := tsArch.L_trans_sup_nonneg 0
      have hL_le := ts_L_trans_sup_0_le
      refine witness_homogeneous_tube_budget_of_exp
        (mul_nonneg (by rw [hη]; norm_num) hL_nn) (norm_nonneg _)
        ts_theta0_norms.2.2.1.2 hT_le ?_ witness_exp_five_lt.le (by dsimp [tsArch]; norm_num)
      rw [hη]; push_cast; linarith
    · have hL_nn := tsArch.L_trans_sup_nonneg 1
      have hL_le := ts_L_trans_sup_1_le
      have hs1 : ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U (1 : Fin 2).castSucc)
          (vanillaParamsToEuclid tsTheta0)‖ ≤ 2 * tsSeedEps := ts_theta0_norms.2.2.2.le
      refine witness_homogeneous_tube_budget_of_exp
        (mul_nonneg (by rw [hη]; norm_num) hL_nn) (norm_nonneg _)
        hs1 hT_le ?_ witness_exp_five_lt.le (by dsimp [tsArch, tsSeedEps]; norm_num)
      rw [hη]; push_cast; linarith
  hcone_drift_budget r := by
    have hβ : tsDG.β_s = fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000 := rfl
    have hη : tsSetting.opt.η = 1 / 200 := rfl
    rw [hβ, hη]
    have hT : ((canonicalCumSteps tsArch
          (fun s : Fin 2 => if s.val = 0 then (148140067 / 250000000 : ℝ) else 148061749 / 250000000)
          (fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000)
          (fun s => max 1 (tsArch.κ_hit_sup s)) (1 / 16) 2 : ℕ) : ℝ) ≤ 136 :=
      by exact_mod_cast ts_canonicalCumSteps_le
    have hmul : ((canonicalCumSteps tsArch
          (fun s : Fin 2 => if s.val = 0 then (148140067 / 250000000 : ℝ) else 148061749 / 250000000)
          (fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000)
          (fun s => max 1 (tsArch.κ_hit_sup s)) (1 / 16) 2 : ℕ) : ℝ) * ((1 / 200 : ℝ) * tsConeDrift r) ≤
        136 * ((1 / 200 : ℝ) * tsConeDrift r) :=
      mul_le_mul_of_nonneg_right hT (mul_nonneg (by norm_num) (ts_coneDrift_nn r))
    linarith [ts_cone_budget_136 r]
  noisy_support := tsNoisySupport
  c_curv_noisy := 510863419 / 1000000000
  hc_curv_noisy_nn := by norm_num
  hnoisy_affine_ub := ts_hnoisy_affine_ub
  hpool_capacity := by
    have hβ : tsDG.β_s = fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000 := rfl
    have hη : tsSetting.opt.η = 1 / 200 := rfl
    have hn : (tsSetting.data.n_samples : ℝ) = 1024 := by dsimp [tsSetting, tsData]
    have hγm : tsArch.γ_mem = 0 := rfl
    rw [hβ, hη, hn, hγm, show max (1 : ℝ) ((tsNoisySupport : Finset (Fin 1024)).card : ℝ) = 3 by
      rw [ts_noisySupport_card]; norm_num]
    have hL : max 1 tsArch.L_noisy_sup ≤ 76727 / 2000 := max_le (by norm_num) ts_L_noisy_sup_le
    have hL_nn : 0 ≤ max (1 : ℝ) tsArch.L_noisy_sup := le_trans zero_le_one (le_max_left _ _)
    have hT : ((canonicalCumSteps tsArch
          (fun s : Fin 2 => if s.val = 0 then (148140067 / 250000000 : ℝ) else 148061749 / 250000000)
          (fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000)
          (fun s => max 1 (tsArch.κ_hit_sup s)) (1 / 16) 2 : ℕ) : ℝ) ≤ 136 :=
      by exact_mod_cast ts_canonicalCumSteps_le
    have hm0 := ts_theta0_margins.2.2
    have hstep : 2 * ((canonicalCumSteps tsArch
          (fun s : Fin 2 => if s.val = 0 then (148140067 / 250000000 : ℝ) else 148061749 / 250000000)
          (fun s : Fin 2 => if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000)
          (fun s => max 1 (tsArch.κ_hit_sup s)) (1 / 16) 2 : ℕ) : ℝ) *
        ((1 / 200 : ℝ) * (3 * max 1 tsArch.L_noisy_sup / 1024 + 510863419 / 1000000000)) ≤
        2 * 136 * ((1 / 200 : ℝ) * (3 * (76727 / 2000 : ℝ) / 1024 + 510863419 / 1000000000)) := by
      gcongr
    linarith

lemma tsA4_N_stage_le (s : Fin 2) : tsA4.N_stage s ≤ 68 :=
  ts_canonicalStageStepCount_le s

end
end
end Paper.CoherentFitting
