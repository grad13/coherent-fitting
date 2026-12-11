module

public import Paper.Witnesses.TwoClassTanh.Validate.Dynamics.MarginAndNoisyDrift
public import Paper.Witnesses.Common.TwoLayer.WitnessAssumptionBuilders
public import Paper.Witnesses.Common.Algebra.AzumaHorizonBounds
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Dynamics.StandingRecords — `A1`–`A4` Witness Records

Instantiates `tanhWitnessA2` (`StandingAssumption2_DistinctMiniBatch`), `tanhWitnessA1`
(`StandingAssumption1_StepSize`, `InSubEoSRegion := tanhArch.StageCorridor`), `tanhWitnessA3`
(`StandingAssumption3_SmallFullRankInit`), complete-graph Poincaré `tanh_poincareSpec`, horizon
bounds `tanh_canonicalCumSteps_le` (`≤ 118`) and `tanh_Twarm_le` (`≤ 82`), and
`tanhWitnessA4 : StandingAssumption4_DataLaplacian tanhSetting tanhArch tanhWitnessA1 tanhWitnessA3`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Standing Assumptions `(A2)`, `(A1)`, `(A3)` & Complete-Graph Poincaré -/

lemma tanh_ab_distinct (_s : Fin 1) :
    (fun _ : Fin 64 => (⟨0, by decide⟩ : Fin 256)) ≠ (fun _ : Fin 64 => ⟨128, by decide⟩) := by
  intro h
  have h0 := congrArg (fun f : Fin 64 → Fin 256 => (f 0).val) h
  norm_num at h0

/-- Concrete `(A2)` record with holonomy scale `E₀ = 1` and distinct batches `0` vs `128`. -/
def tanhWitnessA2 : StandingAssumption2_DistinctMiniBatch tanhSetting tanhArch :=
  witness_mkA2_constE0 tanhSetting tanhArch 1 zero_lt_one (fun _ B₁ B₂ => B₁ ≠ B₂)
    (fun _ _ => ⟨0, by decide⟩) (fun _ _ => ⟨128, by decide⟩) tanh_ab_distinct tanh_ab_distinct

lemma tanhWitnessA2_E_min (s : Fin 1) : tanhWitnessA2.E_min s = 1 :=
  witness_mkA2_constE0_E_min tanhSetting tanhArch 1 zero_lt_one (fun _ B₁ B₂ => B₁ ≠ B₂)
    (fun _ _ => ⟨0, by decide⟩) (fun _ _ => ⟨128, by decide⟩) tanh_ab_distinct tanh_ab_distinct s

/-- Concrete `(A1)` record (`InSubEoSRegion := tanhArch.StageCorridor`, `η_cat = 1/16`,
`lam_w = 1`, `R_taylor = 1/10`). -/
def tanhWitnessA1 : StandingAssumption1_StepSize tanhSetting tanhArch tanhWitnessA2 :=
  witness_mkA1_of_bounds tanhSetting tanhArch tanhWitnessA2
    (fun s θ => tanhArch.StageCorridor s θ) (1 / 16) (fun _ => 1) (fun _ => 1 / 10)
    1 zero_lt_one tanhWitnessA2_E_min
    (by dsimp [tanhSetting, tanhOpt]; norm_num)
    (by dsimp [tanhSetting, tanhOpt]; norm_num)
    (fun _ => zero_lt_one)
    (fun _ => by norm_num)
    (fun _ => by norm_num)
    (fun _ => by dsimp [tanhArch]; norm_num)

/-- Concrete `(A3)` record (`r_act = 1/100`, `γ_target = 4/5`, `δ_init = tanhSeedEps`). -/
def tanhWitnessA3 :
    StandingAssumption3_SmallFullRankInit tanhSetting tanhArch tanhWitnessA1 tanhTheta0 :=
  witness_mkA3_of_bounds tanhSetting tanhArch tanhWitnessA1 tanhTheta0 (1 / 100) (4 / 5)
    (fun _ => tanhSeedEps)
    (fun s => tanh_hθ0_corridor s) (by norm_num) (by norm_num) (by norm_num)
    (by dsimp [tanhSetting, tanhOpt]; norm_num)
    (by dsimp [tanhSetting, tanhOpt, tanhArch]; norm_num)
    (by
      have hm := tanh_theta0_margins_and_norms.2.1
      have hγm : tanhArch.γ_mem = 0 := rfl
      rw [hγm]; linarith)
    (fun _ => by dsimp [tanhSeedEps]; positivity)
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      exact tanh_theta0_margins_and_norms.2.2.2.2.1)
    tanh_hθ0_corridor

/-- Wrapper of `tanhUDir` targeting `EuclideanSpace ℝ (Fin tanhArch.d_feat)` directly. -/
def tanhUDirFeat (s : Fin 1) (θ : VanillaParams tanhSetting.model) :
    EuclideanSpace ℝ (Fin tanhArch.d_feat) :=
  WithLp.toLp 2 fun k : Fin tanhArch.d_feat => tanhUDir s θ ⟨k.val, k.isLt⟩

lemma tanh_uDirFeat_norm_le (s : Fin 1) (θ : VanillaParams tanhSetting.model) :
    ‖tanhUDirFeat s θ‖ ≤ 1 := by
  rw [← sq_le_sq₀ (norm_nonneg _) zero_le_one, witnessEuclid_norm_sq]
  have hsum : ∑ i : Fin tanhArch.d_feat, (tanhUDirFeat s θ i) ^ 2 =
      ∑ i : Fin 12, (tanhUDir s θ i) ^ 2 :=
    Fintype.sum_equiv (Fin.castOrderIso (rfl : tanhArch.d_feat = 12)).toEquiv _ _ fun _ => rfl
  rw [hsum, ← witnessEuclid_norm_sq, sq_le_sq₀ (norm_nonneg _) zero_le_one]
  exact tanh_uDir_norm_le s θ

private lemma tanh_inner_uDirFeat_vecMean (s : Fin 1) (θ : VanillaParams tanhSetting.model) :
    inner ℝ (tanhUDirFeat s θ) (vecMean (uniformPoolProb 256) (tanhArch.g_pool_of s θ)) =
      inner ℝ (tanhUDir s θ) (vecMean (uniformPoolProb 256) (tanhArch.g_pool_of s θ)) := by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  rw [PiLp.inner_apply, PiLp.inner_apply]
  refine Finset.sum_bij (fun (i : Fin tanhArch.d_feat) _ => (⟨i.val, i.isLt⟩ : Fin 12))
    (fun _ _ => Finset.mem_univ _)
    (fun _ _ _ _ h => Fin.ext (by simpa [Fin.ext_iff] using h))
    (fun j _ => ⟨⟨j.val, j.isLt⟩, Finset.mem_univ _, Fin.ext rfl⟩)
    (fun ⟨k, hk⟩ _ => ?_)
  dsimp [tanhUDirFeat, vecMean, uniformPoolProb, VanillaStageArchitecture.g_pool_of, tanhArch]

/-- Complete-graph Poincaré specification on `Fin 256` (`lam_in = 256 ^ 2`, `β_s = 1559 / 1250`). -/
def tanh_poincareSpec : CompleteGraphPoincareSpec tanhSetting tanhArch where
  u_dir := tanhUDirFeat
  hu_dir_bd := fun s θ _ => tanh_uDirFeat_norm_le s θ
  β_s := fun _ => 1559 / 1250
  hβ_s_pos := fun _ => by norm_num
  hcoh_sig := fun s θ hcorr hs hm => by
    rw [tanh_inner_uDirFeat_vecMean]
    exact tanh_hcoh_sig s θ hcorr hs hm
  M_cap := fun _ => tanh_double_supp_cap.choose
  hM_frob_le s := by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    exact tanh_double_supp_cap.choose_spec.1
  hdouble_supp_cap s := by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    exact tanh_double_supp_cap.choose_spec.2

def tanhDG : DataGraphPoincare tanhSetting tanhArch :=
  witness_mkDataGraphPoincare_completeGraph tanh_poincareSpec

/-! ## Section 2: Horizon & Warm-Up Bounds (`T_total ≤ 118`, `T_warm_max ≤ 82`) -/

private lemma tanh_log16_le : Real.log 16 ≤ 28 / 10 := by
  rw [Real.log_le_iff_le_exp (by norm_num)]
  have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 7 / 10) 5
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_one] at hs
  norm_num [Nat.factorial] at hs
  have hexp2 : (2 : ℝ) ≤ Real.exp (7 / 10) := by linarith
  have hpow : (2 : ℝ) ^ 4 ≤ (Real.exp (7 / 10)) ^ 4 := pow_le_pow_left₀ (by norm_num) hexp2 4
  rw [← Real.exp_nat_mul] at hpow
  have hexp_eq : Real.exp ((4 : ℕ) * (7 / 10 : ℝ)) = Real.exp (28 / 10) := by
    congr 1; norm_num
  rw [hexp_eq, show (2 : ℝ) ^ 4 = 16 by norm_num] at hpow
  exact hpow

lemma tanh_canonicalCumSteps_le :
    canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
      (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 ≤ 118 := by
  refine witness_canonicalCumSteps_K_le_of_bounds tanhArch
    (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
    (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16)
    (κ_hi := fun _ => 27291 / 2000) (log_ub := 28 / 10) (N_ub := fun _ => 118) (T_ub := 118)
    (fun _ => by decide) (by dsimp [tanhSetting, tanhOpt]; norm_num) (fun _ => by norm_num)
    (fun _ => le_trans zero_le_one (le_max_left _ _))
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      exact max_le (by norm_num) tanh_kappa_hit_sup_le)
    (by rw [one_div, one_div, inv_inv]; exact tanh_log16_le)
    (fun _ => by dsimp [tanhArch, tanhSetting, tanhOpt]; norm_num)
    (fun _ => by dsimp [tanhSetting, tanhOpt]; norm_num)
    (by rw [Fin.sum_univ_one])

lemma tanh_Twarm_le :
    Paper.Ch1.warmupHorizon (tanhArch.r_loc tanhTheta0) tanhWitnessA3.r_act
      tanhSetting.opt.η (36 / 125) ‖tanhArch.b_coh‖ (229 / 40000) tanhWitnessA3.γ_target ≤ 82 := by
  have hr_act : tanhWitnessA3.r_act = 1 / 100 := rfl
  have hγ : tanhWitnessA3.γ_target = 4 / 5 := rfl
  have hη : tanhSetting.opt.η = 1 / 200 := rfl
  rw [hr_act, hγ, hη, tanh_b_coh_norm_eq_one]
  dsimp only [Paper.Ch1.warmupHorizon]
  have hr0 := tanh_theta0_margins_and_norms.2.2.1
  have hr0_nn : 0 ≤ tanhArch.r_loc tanhTheta0 := by
    dsimp [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm]; positivity
  refine max_le ?_ ?_
  · have hceil : Nat.ceil ((1 / 100 + tanhArch.r_loc tanhTheta0) /
        (1 / 200 * (36 / 125 * 1 - 229 / 40000))) ≤ 71 := by
      refine Nat.ceil_le.mpr ?_
      rw [div_le_iff₀ (by norm_num)]
      norm_num; linarith
    omega
  · have hceil : Nat.ceil (tanhArch.r_loc tanhTheta0 /
        (1 / 200 * (4 / 5 * (36 / 125) * 1 - 229 / 40000))) ≤ 81 := by
      refine Nat.ceil_le.mpr ?_
      rw [div_le_iff₀ (by norm_num)]
      norm_num; linarith
    omega

/-! ## Section 3: Standing Assumption `(A4)` (`tanhWitnessA4`) -/

/-- Concrete Standing Assumption `(A4)` for the 2-layer 2-class `.tanh` witness (`n = 256`,
`m_b = 64`, `η = 1/200`, `β_s = 1559/1250`, `M_cone = 25`, `noisy_support = {255}`, `δ_stage = 1/16`,
`T_total ≤ 118`). -/
def tanhWitnessA4 :
    StandingAssumption4_DataLaplacian tanhSetting tanhArch tanhWitnessA1 tanhWitnessA3 where
  a_min := 36 / 125
  ξ_bar := 229 / 40000
  ha_min_pos := by norm_num
  hphase0_snr := by
    rw [tanh_b_coh_norm_eq_one]; dsimp [tanhWitnessA3, witness_mkA3_of_bounds]; norm_num
  ha_gain_lb := tanh_ha_gain_lb
  hξ_ub := tanh_hξ_ub
  W_graph := tanhDG.W_graph
  hW_sym := tanhDG.hW_sym
  lam_in := tanhDG.lam_in
  hlam_in_pos := tanhDG.hlam_in_pos
  hpoincare_gap := tanhDG.hpoincare_gap
  u_dir := tanhDG.u_dir
  hu_dir_bd := tanhDG.hu_dir_bd
  β_s := tanhDG.β_s
  hβ_s_pos := tanhDG.hβ_s_pos
  hcoh_sig := tanhDG.hcoh_sig
  hdouble_supp_snr := tanhDG.hdouble_supp_snr
  M_buf := fun _ => 1 / 2
  hM_buf_pos := fun _ => by norm_num
  hM_buf_le := fun _ => by dsimp [tanhArch]; norm_num
  μ_ret := fun _ => 36 / 25
  hμ_ret_pos := fun _ => by norm_num
  hstep_quarter s := by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hpre : max 1 (tanhArch.κ_pre_sup 0) ≤ 153229 / 10000 :=
      max_le (by norm_num) tanh_kappa_pre_sup_le
    dsimp [tanhSetting, tanhOpt]
    linarith
  hcat_trans s := by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hlt := tanh_L_trans_sup_le
    dsimp [tanhWitnessA1, witness_mkA1_of_bounds]; linarith
  hcat_buf s := by
    have hk : Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet tanhSetting.model.activation
        (tanhArch.w_bar s) (vanillaDatasetInputEuclid tanhSetting)
        (inner ℝ (tanhArch.u_coarse s) (tanhArch.v₀ s))
        (tanhArch.r_split s) (tanhArch.G_Δ_sup s) tanhArch.R_x = 0 := by
      dsimp [tanhArch, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
      rw [inner_zero_left, abs_zero]; ring
    rw [hk, mul_zero]; norm_num
  hseg_smooth := tanh_hseg_smooth
  hL_trans_bdd := tanh_hL_trans_bdd
  M_cone := 25
  coneCoord := tanhConeCoord
  coneThresh := tanhConeThresh
  c_drift := tanhConeDrift
  hc_drift_nn := tanh_coneDrift_nn
  Δ_cone := tanhConeDelta
  Δ_cone_eff := 1 / 42
  hΔ_cone_eff_pos := by norm_num
  G_cone := 1
  hG_cone_pos := by norm_num
  hcone_eq := fun _ _ => Iff.rfl
  hcone_init := tanh_hcone_init
  hcone_step_bd := tanh_hcone_step_bd
  hcone_affine_lb := tanh_hcone_affine_lb
  m_entry := fun _ => 1322187 / 10000000
  hm_entry := tanh_hm_entry
  hm_dir_affine_lb := fun s θ hcorr hs hm => by
    have h_eq : tanhDG.u_dir s θ = tanhUDirFeat s θ := rfl
    rw [h_eq, tanh_inner_uDirFeat_vecMean]
    exact tanh_hm_dir_affine_lb s θ hcorr hs hm
  hm_self_affine_lb := tanh_hm_self_affine_lb
  δ_stage := 1 / 16
  hδ_stage_pos := by norm_num
  hTwarm_ball_budget := by
    dsimp only
    have hnorm0 := tanh_theta0_margins_and_norms.2.2.2.1
    have hG := tanh_G_corridor_sup_le
    have hG_nn := tanhArch.G_corridor_sup_nonneg
    have hTw : (Paper.Ch1.warmupHorizon (tanhArch.r_loc tanhTheta0) tanhWitnessA3.r_act
        tanhSetting.opt.η (36 / 125) ‖tanhArch.b_coh‖ (229 / 40000) tanhWitnessA3.γ_target : ℝ) ≤
        (82 : ℝ) := (Nat.cast_le (α := ℝ)).mpr tanh_Twarm_le
    have hmul : (Paper.Ch1.warmupHorizon (tanhArch.r_loc tanhTheta0) tanhWitnessA3.r_act
          tanhSetting.opt.η (36 / 125) ‖tanhArch.b_coh‖ (229 / 40000) tanhWitnessA3.γ_target : ℝ) *
          (tanhSetting.opt.η * tanhArch.G_corridor_sup) ≤
        (82 : ℝ) * ((1 / 200 : ℝ) * (3772317 / 1000000)) :=
      mul_le_mul hTw (mul_le_mul_of_nonneg_left hG (by dsimp [tanhSetting, tanhOpt]; norm_num))
        (mul_nonneg (by dsimp [tanhSetting, tanhOpt]; norm_num) hG_nn) (by norm_num)
    have hR : tanhArch.R_par = 4 := rfl
    rw [hR]; linarith
  hball_horizon_budget := by
    have hβ : tanhDG.β_s = fun _ => 1559 / 1250 := rfl
    rw [hβ]
    have hnorm0 := tanh_theta0_margins_and_norms.2.2.2.1
    have hG := tanh_G_corridor_sup_le
    have hG_nn := tanhArch.G_corridor_sup_nonneg
    have hT : ((canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
          (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 + 2 : ℕ) : ℝ) ≤ (120 : ℝ) := by
      exact_mod_cast Nat.add_le_add_right tanh_canonicalCumSteps_le 2
    have hmul : ((canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
          (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 + 2 : ℕ) : ℝ) *
          (tanhSetting.opt.η * tanhArch.G_corridor_sup) ≤
        (120 : ℝ) * ((1 / 200 : ℝ) * (3772317 / 1000000)) :=
      mul_le_mul hT (mul_le_mul_of_nonneg_left hG (by dsimp [tanhSetting, tanhOpt]; norm_num))
        (mul_nonneg (by dsimp [tanhSetting, tanhOpt]; norm_num) hG_nn) (by norm_num)
    have hR : tanhArch.R_par = 4 := rfl
    rw [hR]; linarith
  htube_horizon_budget s := by
    obtain rfl : s = 0 := Subsingleton.elim s 0
    have hβ : tanhDG.β_s = fun _ => 1559 / 1250 := rfl
    rw [hβ, Fin.castSucc_zero]
    have hL := tanh_L_trans_sup_le
    have hL_nn := tanhArch.L_trans_sup_nonneg 0
    have hT_le : canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
        (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 + 2 ≤ 120 :=
      Nat.add_le_add_right tanh_canonicalCumSteps_le 2
    have hbase_ge1 : 1 ≤ 1 + tanhSetting.opt.η * tanhArch.L_trans_sup 0 := by
      have : 0 ≤ tanhSetting.opt.η * tanhArch.L_trans_sup 0 :=
        mul_nonneg (by dsimp [tanhSetting, tanhOpt]; norm_num) hL_nn
      linarith
    have hpow1 : (1 + tanhSetting.opt.η * tanhArch.L_trans_sup 0) ^
        (canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
          (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 + 2) ≤
        (1 + tanhSetting.opt.η * tanhArch.L_trans_sup 0) ^ 120 :=
      pow_le_pow_right₀ hbase_ge1 hT_le
    have hpow2 : (1 + tanhSetting.opt.η * tanhArch.L_trans_sup 0) ^ 120 ≤
        (Real.exp (1523 / 50000)) ^ 120 := by
      refine pow_le_pow_left₀ (by linarith) ?_ 120
      calc 1 + tanhSetting.opt.η * tanhArch.L_trans_sup 0
          ≤ 1 + (1523 / 50000 : ℝ) := by dsimp [tanhSetting, tanhOpt]; linarith
        _ ≤ Real.exp (1523 / 50000) := by linarith [Real.add_one_le_exp (1523 / 50000 : ℝ)]
    have hexp_lt : (Real.exp (1523 / 50000 : ℝ)) ^ 120 < 81 := by
      rw [← Real.exp_nat_mul]
      exact (Real.exp_le_exp.mpr (by norm_num)).trans_lt witness_exp_four_lt
    have hs0 := tanh_theta0_margins_and_norms.2.2.2.2.2
    change _ * tanhArch.s_pos_of 0 tanhTheta0 ≤ tanhArch.δ_tube 0
    have hmul : (1 + tanhSetting.opt.η * tanhArch.L_trans_sup 0) ^
          (canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
            (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 + 2) *
          tanhArch.s_pos_of 0 tanhTheta0 ≤
        81 * (1 / 10 ^ 11 : ℝ) :=
      mul_le_mul (hpow1.trans (hpow2.trans hexp_lt.le)) hs0
        (norm_nonneg _) (by positivity)
    have hδ : tanhArch.δ_tube 0 = 1 / 100 := rfl
    rw [hδ]; exact hmul.trans (by norm_num)
  hcone_drift_budget r := by
    have hβ : tanhDG.β_s = fun _ => 1559 / 1250 := rfl
    rw [hβ]
    have hT : (canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
        (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 : ℝ) ≤ (118 : ℝ) := by
      exact_mod_cast tanh_canonicalCumSteps_le
    have hmul : (canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
          (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 : ℝ) *
          (tanhSetting.opt.η * tanhConeDrift r) ≤
        (118 : ℝ) * (tanhSetting.opt.η * tanhConeDrift r) :=
      mul_le_mul_of_nonneg_right hT
        (mul_nonneg (by dsimp [tanhSetting, tanhOpt]; norm_num) (tanh_coneDrift_nn r))
    linarith [tanh_hcone_drift_budget r]
  noisy_support := tanhNoisyPool
  c_curv_noisy := 127 / 1000
  hc_curv_noisy_nn := by norm_num
  hnoisy_affine_ub := tanh_hnoisy_affine_ub
  hpool_capacity := by
    have hβ : tanhDG.β_s = fun _ => 1559 / 1250 := rfl
    rw [hβ]
    have hcard : max 1 ((tanhNoisyPool : Finset (Fin 256)).card : ℝ) = 1 := by
      dsimp [tanhNoisyPool]
      rw [Finset.card_singleton, Nat.cast_one, max_eq_left le_rfl]
    rw [hcard, one_mul]
    have hL : max 1 tanhArch.L_noisy_sup ≤ 5871 / 400 :=
      max_le (by norm_num) tanh_L_noisy_sup_le
    have hT : ((canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
        (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 : ℕ) : ℝ) ≤ (118 : ℝ) := by
      exact_mod_cast tanh_canonicalCumSteps_le
    have hm0 := tanh_theta0_margins_and_norms.2.1
    have hn256 : (tanhSetting.data.n_samples : ℝ) = 256 := rfl
    have hdiv : max 1 tanhArch.L_noisy_sup / (tanhSetting.data.n_samples : ℝ) + 127 / 1000 ≤
        (5871 / 400 : ℝ) / 256 + 127 / 1000 := by
      rw [hn256]; linarith
    have hmul : 2 * ((canonicalCumSteps tanhArch (fun _ => 1322187 / 10000000) (fun _ => 1559 / 1250)
          (fun s => max 1 (tanhArch.κ_hit_sup s)) (1 / 16) 1 : ℕ) : ℝ) *
          (tanhSetting.opt.η *
            (max 1 tanhArch.L_noisy_sup / (tanhSetting.data.n_samples : ℝ) + 127 / 1000)) ≤
        2 * (118 : ℝ) * ((1 / 200 : ℝ) * ((5871 / 400 : ℝ) / 256 + 127 / 1000)) :=
      mul_le_mul (by linarith)
        (mul_le_mul_of_nonneg_left hdiv (by dsimp [tanhSetting, tanhOpt]; norm_num))
        (by positivity) (by norm_num)
    have hγm : tanhArch.γ_mem = 0 := rfl
    linarith

end
end
end Paper.CoherentFitting
