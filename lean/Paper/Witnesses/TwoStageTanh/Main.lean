module

public import Paper.Witnesses.TwoStageTanh.Validate.Dynamics.StandingRecords
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Main — Macro 2-Stage 3-Class `.tanh` Non-Vacuity & Trajectory Theorems

Proves `tsWitness_tails_le_half` (`δ_corridor + 2 * δ_stage + ∑ δ_ret + δ_noisy ≤ 1 / 2`),
`tsWitness_nonDegenerateGate : NonDegenerateWitnessGate ...`, `ts_master_result`,
`two_stage_dim2_tanh_nonvacuous_witness` (certifying `K = 2`, strict chain `U 0 < U 1 < U 2 = ⊤`,
`.tanh`, `2 → 4 → 3`, `NonDegenerateWitnessGate`, `0 < ξ_bar`, orthogonal coarse/fine split,
`tails ≤ 1 / 2`, and `1 / 2 ≤ P(jointGoodEvent)`), and `ts_unified_stochastic_trajectory`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Azuma–Hoeffding Failure Tail & Non-Degeneracy Gate -/

private lemma ts_exp_lb_pow (k : ℕ) : (2718 / 1000 : ℝ) ^ k ≤ Real.exp (k : ℝ) := by
  rw [show (k : ℝ) = (k : ℕ) * (1 : ℝ) by ring, Real.exp_nat_mul]
  exact pow_le_pow_left₀ (by norm_num) witness_exp1_tight.1 k

/-- Total 5-term stochastic failure probability `δ_corridor + 2 * δ_stage + ∑ δ_ret + δ_noisy ≤ 1 / 2`
via `AzumaHorizonBounds` (`T_hi = 136`, `E_c = 6`, `E_r = 13`, `E_n = 9`) and `δ_stage = 1 / 16`. -/
lemma tsWitness_tails_le_half :
    tsA4.δ_corridor + (2 : ℝ) * tsA4.δ_stage +
      (∑ s : Fin 2, tsA4.δ_ret s) + tsA4.δ_noisy ≤ 1 / 2 := by
  have hT : tsA4.totalSteps ≤ 136 := by
    dsimp [StandingAssumption4_DataLaplacian.totalSteps,
      StandingAssumption4_DataLaplacian.cumSteps, tsA4]
    exact ts_canonicalCumSteps_le
  have hδ_corr : tsA4.δ_corridor ≤ 14 / 100 := by
    have h1 := witness_delta_corridor_le tsA4 (T_hi := 136) (E_c := 6) hT
      (by dsimp [tsA4, tsSetting, tsOpt, tsData]; norm_num)
    have hexp6 : (2718 / 1000 : ℝ) ^ 6 ≤ Real.exp 6 := by exact_mod_cast ts_exp_lb_pow 6
    have h2 : ((tsA4.M_cone : ℝ)) * Real.exp (-6) ≤ 14 / 100 := by
      dsimp [tsA4]
      rw [Real.exp_neg]
      calc (54 : ℝ) * (Real.exp 6)⁻¹ ≤ 54 * ((2718 / 1000 : ℝ) ^ 6)⁻¹ :=
            mul_le_mul_of_nonneg_left (inv_anti₀ (by norm_num) hexp6) (by norm_num)
        _ ≤ 14 / 100 := by norm_num
    exact h1.trans h2
  have hδ_ret : ∀ s : Fin 2, tsA4.δ_ret s ≤ 3 / 100 := fun s => by
    have hκ_sup : tsArch.κ_hit_sup s ≤ 384237 / 10000 := by
      rcases witness_fin2_cases s with rfl | rfl
      · linarith [ts_kappa_hit_sup_le.1]
      · linarith [ts_kappa_hit_sup_le.2]
    have hκ : tsA4.κ_hit s ≤ 384237 / 10000 := max_le (by norm_num) hκ_sup
    have h1 := witness_delta_ret_le tsA4 s (T_hi := 136) (κ_hi := 384237 / 10000)
      (E_r := 13) hT hκ (by fin_cases s <;> dsimp [tsA4, tsSetting, tsOpt, tsData] <;> norm_num)
    have hexp13 : (2718 / 1000 : ℝ) ^ 13 ≤ Real.exp 13 := by exact_mod_cast ts_exp_lb_pow 13
    have h2 : ((136 : ℝ) ^ 2 / 2) * Real.exp (-13) ≤ 3 / 100 := by
      rw [Real.exp_neg]
      calc ((136 : ℝ) ^ 2 / 2) * (Real.exp 13)⁻¹
          ≤ ((136 : ℝ) ^ 2 / 2) * ((2718 / 1000 : ℝ) ^ 13)⁻¹ :=
            mul_le_mul_of_nonneg_left (inv_anti₀ (by norm_num) hexp13) (by norm_num)
        _ ≤ 3 / 100 := by norm_num
    exact h1.trans h2
  have hδ_noisy : tsA4.δ_noisy ≤ 1 / 100 := by
    have hL : tsA4.L_noisy_ball ≤ 76727 / 2000 :=
      max_le (by norm_num) ts_L_noisy_sup_le
    have hβ_le : tsA4.β_noisy ≤ (3 : ℝ) * (76727 / 2000) / 1024 + 510863419 / 1000000000 := by
      dsimp only [StandingAssumption4_DataLaplacian.β_noisy]
      have hcard : max 1 ((tsA4.noisy_support.card : ℝ)) = 3 := by
        rw [show tsA4.noisy_support = tsNoisySupport from rfl, ts_noisySupport_card]
        norm_num
      have hn : (tsSetting.data.n_samples : ℝ) = 1024 := by
        dsimp [tsSetting, tsData]
      have hc : tsA4.c_curv_noisy = 510863419 / 1000000000 := rfl
      rw [hcard, hn, hc]
      linarith
    have hT_real : (tsA4.totalSteps : ℝ) ≤ 136 := by exact_mod_cast hT
    have hβ_nn : 0 ≤ tsA4.β_noisy := by
      dsimp only [StandingAssumption4_DataLaplacian.β_noisy]
      have : 0 ≤ tsA4.L_noisy_ball := le_trans zero_le_one (le_max_left _ _)
      have : 0 ≤ tsA4.c_curv_noisy := tsA4.hc_curv_noisy_nn
      positivity
    have hmul : (tsA4.totalSteps : ℝ) * (tsSetting.opt.η * tsA4.β_noisy) ≤
        (136 : ℝ) * ((1 / 200 : ℝ) * ((3 : ℝ) * (76727 / 2000) / 1024 + 510863419 / 1000000000)) :=
      mul_le_mul hT_real
        (mul_le_mul_of_nonneg_left hβ_le (by dsimp [tsSetting, tsOpt]; norm_num))
        (mul_nonneg (by dsimp [tsSetting, tsOpt]; norm_num) hβ_nn) (by norm_num)
    have hΔ_lo : (44 / 100 : ℝ) ≤ (tsArch.γ_mem - tsArch.m_noisy_of tsTheta0) -
        (tsA4.totalSteps : ℝ) * (tsSetting.opt.η * tsA4.β_noisy) := by
      have hm0 := ts_theta0_margins.2.2
      have hγm : tsArch.γ_mem = 0 := rfl
      linarith
    have h1 := witness_delta_noisy_le tsA4 (T_hi := 136) (L_hi := 76727 / 2000)
      (Δ_lo := 44 / 100) (E_n := 9) hT hL (by norm_num) hΔ_lo
      (by dsimp [tsSetting, tsOpt, tsData]; norm_num)
    have hexp9 : (2718 / 1000 : ℝ) ^ 9 ≤ Real.exp 9 := by exact_mod_cast ts_exp_lb_pow 9
    have h2 : Real.exp (-9) ≤ 1 / 100 := by
      rw [Real.exp_neg]
      exact (inv_anti₀ (by norm_num) hexp9).trans (by norm_num)
    exact h1.trans h2
  have hret_sum : (∑ s : Fin 2, tsA4.δ_ret s) = tsA4.δ_ret 0 + tsA4.δ_ret 1 :=
    Fin.sum_univ_two _
  have hδ_stage : tsA4.δ_stage = 1 / 16 := rfl
  linarith [hδ_ret 0, hδ_ret 1]

private lemma ts_theta0_stageMargin_le_tight :
    tsArch.stageMarginObs 0 tsTheta0 ≤ 875 / 1000 ∧
    tsArch.stageMarginObs 1 tsTheta0 ≤ 875 / 1000 := by
  have heps : 0 < tsSeedEps ∧ tsSeedEps ≤ 1 / 10 ^ 14 := by dsimp [tsSeedEps]; constructor <;> norm_num
  have hz0 : ∀ j : Fin 4, j.val < 2 →
      243 / 1024 - 1 / 10 ^ 13 ≤ tsProtoZ0 tsTheta0 j 0 ∧
      tsProtoZ0 tsTheta0 j 0 ≤ 243 / 1024 + 1 / 10 ^ 13 := fun j hj => by
    have hw : (tsTheta0 0).W j 0 = (3 / 16 : ℝ) + (if j.val % 2 = 0 then tsSeedEps else -tsSeedEps) ∧
        (tsTheta0 0).W j 1 = (3 / 16 : ℝ) + (if j.val % 2 = 0 then tsSeedEps else -tsSeedEps) ∧
        (tsTheta0 0).b j = 0 := by
      fin_cases j
      · exact ⟨rfl, rfl, rfl⟩
      · exact ⟨rfl, rfl, rfl⟩
      · exfalso; revert hj; decide
      · exfalso; revert hj; decide
    dsimp [tsProtoZ0, tsProtoX]; rw [hw.1, hw.2.1, hw.2.2]
    split_ifs <;> constructor <;> linarith [heps.1, heps.2]
  have he0_hi : Real.exp (2 * (243 / 1024 + 1 / 10 ^ 13 : ℝ)) ≤ (160739 / 100000 : ℝ) :=
    (ts_dyn_exp_ub6 (by norm_num) (by norm_num)).trans (by norm_num)
  have hh0 : ∀ j : Fin 4, j.val < 2 → tsProtoH0 tsTheta0 j 0 ≤ (233 / 1000 : ℝ) := fun j hj =>
    (ts_dyn_tanh_bounds_of_z_iv (lo := 0)
      (Real.one_le_exp (by linarith [(hz0 j hj).1] : 0 ≤ 2 * tsProtoZ0 tsTheta0 j 0))
      ((Real.exp_le_exp.mpr (by linarith [(hz0 j hj).2])).trans he0_hi)
      zero_lt_one (by norm_num) (by norm_num)).2
  have hd02 : ∀ j : Fin 4, tsReadoutDiff tsTheta0 0 2 j = if j.val < 2 then (15 / 8 : ℝ) else 0 := fun j => by
    fin_cases j <;> simp [tsReadoutDiff, tsTheta0] <;> norm_num
  have hd01 : ∀ j : Fin 4, tsReadoutDiff tsTheta0 0 1 j = if j.val < 2 then (15 / 8 : ℝ) else 0 := fun j => by
    fin_cases j <;> simp [tsReadoutDiff, tsTheta0] <;> norm_num
  have hm02 : tsProtoMargin tsTheta0 0 2 0 ≤ 874 / 1000 := by
    dsimp [tsProtoMargin]; simp only [Fin.sum_univ_four, hd02]
    have hb0 : (tsTheta0 1).b 0 = 0 := rfl; have hb2 : (tsTheta0 1).b 2 = 0 := rfl
    rw [hb0, hb2]; norm_num; linarith [hh0 0 (by decide), hh0 1 (by decide)]
  have hm01 : tsProtoMargin tsTheta0 0 1 0 ≤ 874 / 1000 := by
    dsimp [tsProtoMargin]; simp only [Fin.sum_univ_four, hd01]
    have hb0 : (tsTheta0 1).b 0 = 0 := rfl; have hb1 : (tsTheta0 1).b 1 = 0 := rfl
    rw [hb0, hb1]; norm_num; linarith [hh0 0 (by decide), hh0 1 (by decide)]
  have hobs0 := abs_le.mp (ts_stageMarginObs_0_sub_abs_le (ts_hθ0_corridor 0).2.1)
  exact ⟨by linarith [hobs0.2, hm02], by rw [ts_stageMarginObs_1_eq]; linarith [hm01]⟩

/-- Certifies `NonDegenerateWitnessGate` (`η = 1/200 ≥ 10⁻³`, `γ₀ - m₀ ≥ 1/10`,
`0 < δ_tube ≤ R_par/10`, `batchSize = 512 ≥ 2`, nonempty `noisyPool`, `n = 1024 ≥ 16`). -/
lemma tsWitness_nonDegenerateGate :
    NonDegenerateWitnessGate tsSetting.opt.η tsArch.R_par tsArch.γ₀
      tsSetting.opt.batchSize tsSetting.data.n_samples tsArch.δ_tube
      (fun s => tsArch.stageMarginObs s tsTheta0) tsArch.noisyPool :=
  witness_mkNonDegenerateGate tsSetting tsArch tsTheta0
    (by dsimp [tsSetting, tsOpt]; norm_num)
    (fun s => by
      have hm := ts_theta0_stageMargin_le_tight
      have hγ0 : tsArch.γ₀ = 39 / 40 := rfl
      rw [hγ0]; rcases witness_fin2_cases s with rfl | rfl <;> linarith [hm.1, hm.2])
    (fun s => by fin_cases s <;> dsimp [tsArch] <;> constructor <;> norm_num)
    (by dsimp [tsSetting, tsOpt]; decide)
    ⟨⟨1023, by decide⟩, Finset.mem_singleton_self _⟩
    (by dsimp [tsSetting, tsData]; decide)

/-! ## Section 2: Master Theorem, Non-Vacuity & Unified Stochastic Trajectory -/

/-- Direct application of `vanilla_coherent_fitting_four_assumptions` to the 2-stage 3-class
`.tanh` witness (`tsSetting`, `tsTheta0`, `tsArch`, `tsA2`, `tsA1`, `tsA3`, `tsA4`). -/
theorem ts_master_result :
    CoherentFittingTheoremResult tsSetting tsTheta0 tsArch tsA2 tsA1 tsA3 tsA4 :=
  vanilla_coherent_fitting_four_assumptions
    tsSetting tsTheta0 tsArch tsA2 tsA1 tsA3 tsA4

/-- **Main 2-Stage Non-Vacuity Witness Theorem (`two_stage_dim2_tanh_nonvacuous_witness`)**:
Certifies `K = 2`, strict subspace chain `U 0 < U 1 ∧ U 1 < U 2 ∧ U 2 = ⊤`, `.tanh`, `2 → 4 → 3`,
`NonDegenerateWitnessGate`, `0 < ξ_bar`, orthogonal coarse/fine split, `tails ≤ 1 / 2`, and
`1 / 2 ≤ P(jointGoodEvent)`. -/
theorem two_stage_dim2_tanh_nonvacuous_witness :
    ∃ (setting : VanillaSetting)
      (θ₀ : VanillaParams setting.model)
      (arch : VanillaStageArchitecture setting 2)
      (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
      (A1 : StandingAssumption1_StepSize setting arch A2)
      (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
      (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3),
      CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 ∧
      (arch.U 0 < arch.U 1 ∧ arch.U 1 < arch.U 2 ∧ arch.U 2 = ⊤) ∧
      1 ≤ setting.model.depth ∧
      setting.model.activation = .tanh ∧
      setting.model.widths 0 = 2 ∧
      setting.model.widths (Fin.last (setting.model.depth + 1)) = 3 ∧
      2 ≤ arch.k_copy ∧
      NonDegenerateWitnessGate setting.opt.η arch.R_par arch.γ₀
        setting.opt.batchSize setting.data.n_samples arch.δ_tube
        (fun s => arch.stageMarginObs s θ₀) arch.noisyPool ∧
      0 < A4.ξ_bar ∧
      (arch.u_coarse 0 ≠ 0 ∧ arch.Δv 0 ≠ 0 ∧ inner ℝ (arch.u_coarse 0) (arch.Δv 0) = 0) ∧
      (∀ u : Fin setting.data.n_samples, vanillaDatasetInputEuclid setting u ≠ 0) ∧
      (∃ u v : Fin setting.data.n_samples, setting.data.X u ≠ setting.data.X v) ∧
      (∀ s : Fin 2, 0 < A4.β_s s) ∧
      A4.δ_corridor + (2 : ℝ) * A4.δ_stage + (∑ s : Fin 2, A4.δ_ret s) + A4.δ_noisy ≤ 1 / 2 ∧
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples
          setting.opt.batchSize) A4.totalSteps
       let jointGoodEvent := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
           arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
         (∀ s : Fin 2,
           (∃ (t_hit : ℕ) (ht : t_hit ≤ A4.totalSteps),
             A4.cumSteps s.val ≤ t_hit ∧ t_hit ≤ A4.cumSteps (s.val + 1) ∧
             arch.γ₀ ≤ arch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
           (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ A4.totalSteps),
             A4.M_buf s / 2 < arch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
         (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
           arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω) := by
  have hx_ne0 : ∀ u : Fin tsSetting.data.n_samples,
      vanillaDatasetInputEuclid tsSetting u ≠ 0 := fun u h => by
    have h0 := congrArg (fun v : VanillaInputEuclid tsSetting => v 0) h
    change tsX u 0 = 0 at h0
    dsimp [tsX, tsProtoX] at h0
    split_ifs at h0 <;> norm_num at h0
  have hx_distinct : ∃ u v : Fin tsSetting.data.n_samples,
      tsSetting.data.X u ≠ tsSetting.data.X v := by
    refine ⟨⟨0, by decide⟩, ⟨1022, by decide⟩, fun h => ?_⟩
    have h0 := congrArg (fun f : Fin 2 → ℝ => f 0) h
    dsimp [tsSetting, tsData, tsX, tsProto, tsProtoX] at h0
    norm_num at h0
  have hu_ne : tsArch.u_coarse 0 ≠ 0 := fun h => by
    have h0 := congrArg (fun v : VanillaOutputEuclid tsSetting => v 0) h
    change (1 : ℝ) = 0 at h0
    norm_num at h0
  have hdv_ne : tsArch.Δv 0 ≠ 0 := fun h => by
    have h0 := congrArg (fun v : VanillaOutputEuclid tsSetting => v 0) h
    change (1 : ℝ) = 0 at h0
    norm_num at h0
  have hjoint :
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb tsSetting.data.n_samples
          tsSetting.opt.batchSize) tsA4.totalSteps
       let jointGoodEvent := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ tsA4.totalSteps),
           tsArch.InAllCorridors
             (prefixStochTraj (vanillaStochStep tsSetting) tsTheta0 ω t ht)) ∧
         (∀ s : Fin 2,
           (∃ (t_hit : ℕ) (ht : t_hit ≤ tsA4.totalSteps),
             tsA4.cumSteps s.val ≤ t_hit ∧ t_hit ≤ tsA4.cumSteps (s.val + 1) ∧
             tsArch.γ₀ ≤ tsArch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep tsSetting) tsTheta0 ω t_hit ht)) ∧
           (∀ (t : ℕ), tsA4.cumSteps (s.val + 1) ≤ t →
               ∀ (ht_end : t ≤ tsA4.totalSteps),
             tsA4.M_buf s / 2 < tsArch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep tsSetting) tsTheta0 ω t ht_end))) ∧
         (∀ (t : ℕ) (ht : t ≤ tsA4.totalSteps),
           tsArch.m_noisy_of
             (prefixStochTraj (vanillaStochStep tsSetting) tsTheta0 ω t ht) < tsArch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω) :=
    (by linarith [tsWitness_tails_le_half] : (1 / 2 : ℝ) ≤
      1 - (tsA4.δ_corridor + (2 : ℝ) * tsA4.δ_stage +
        (∑ s : Fin 2, tsA4.δ_ret s) + tsA4.δ_noisy)).trans
      ts_master_result.jointSuccessEventGuarantee.2.2.2.1
  refine ⟨tsSetting, tsTheta0, tsArch, tsA2, tsA1, tsA3, tsA4,
    ts_master_result, ts_U_strict_chain, le_rfl, rfl, rfl, rfl, le_rfl,
    tsWitness_nonDegenerateGate, by dsimp [tsA4]; norm_num,
    ⟨hu_ne, hdv_ne, tsArch.horth_split 0⟩, hx_ne0, hx_distinct,
    tsA4.hβ_s_pos, tsWitness_tails_le_half, hjoint⟩

/-- Direct instantiation of `vanilla_coherent_fitting_unified_stochastic_trajectory` on the
concrete 2-stage `2 → 4 → 3` `.tanh` witness (`Phase 0` + `Phase 1–2` + trajectory-wide
`InActiveCorridor`). -/
theorem ts_unified_stochastic_trajectory :
    let η : ℝ := tsSetting.opt.η
    let Ω : Type := Fin tsSetting.opt.batchSize → Fin tsSetting.data.n_samples
    let p : Ω → ℝ :=
      Paper.Ch5.finitePoolBatchProb tsSetting.data.n_samples tsSetting.opt.batchSize
    let u_phase0 : VanillaInputEuclid tsSetting := ‖tsArch.b_coh‖⁻¹ • tsArch.b_coh
    CoherentFittingTheoremResult tsSetting tsTheta0 tsArch tsA2 tsA1 tsA3 tsA4 ∧
    (∀ (ω : Fin (tsA4.totalSteps + 2) → Ω),
      (∀ (j : ℕ) (hj : j ≤ tsA4.totalSteps + 2),
        tsArch.InAllCorridors
          (prefixStochTraj (vanillaStochStep tsSetting) tsTheta0 ω j hj)) →
      ∀ (t : ℕ) (ht : t ≤ tsA4.totalSteps + 2),
        let θ_t := prefixStochTraj (vanillaStochStep tsSetting) tsTheta0 ω t ht
        ((t : ℝ) * (η * tsArch.G_env) ≤ tsA3.r_EoS - tsArch.r_loc tsTheta0 →
          tsArch.r_loc θ_t ≤ tsA3.r_EoS ∧ tsA3.S_loc θ_t ≤ 2 / η) ∧
        ((∀ s : Fin 2, tsArch.stageMarginObs s θ_t < tsArch.γ₀) →
          ∀ j : Fin tsArch.k_copy,
            (∑ B : Ω, p B * tsArch.a_gain_loc j θ_t B) =
              poolAGainLoc tsSetting tsArch.unitIdx tsArch.b_coh j θ_t ∧
            (∑ B : Ω, p B • tsArch.ξ_loc j θ_t B) =
              poolXiLoc tsSetting tsArch.unitIdx tsArch.b_coh j θ_t ∧
            tsA4.a_min ≤ ∑ B : Ω, p B * tsArch.a_gain_loc j θ_t B ∧
            ‖∑ B : Ω, p B • tsArch.ξ_loc j θ_t B‖ ≤ tsA4.ξ_bar ∧
            (∑ B : Ω, p B •
                (tsArch.w_unit j (vanillaCESGDStep tsSetting B θ_t) -
                  tsArch.w_unit j θ_t)) =
              η • (-vanillaFirstLayerUnitPoolGrad tsSetting (tsArch.unitIdx j) θ_t) ∧
            η * tsA4.a_min * ‖tsArch.b_coh‖ ≤
              ∑ B : Ω, p B *
                inner ℝ (tsArch.w_unit j (vanillaCESGDStep tsSetting B θ_t) -
                  tsArch.w_unit j θ_t) u_phase0 ∧
            tsA4.ξ_bar <
              tsA3.γ_target * tsA4.a_min * ‖tsArch.b_coh‖) ∧
        (∀ s : Fin 2, InActiveCorridor tsSetting tsArch tsA1 s θ_t)) :=
  vanilla_coherent_fitting_unified_stochastic_trajectory
    tsSetting tsTheta0 tsArch tsA2 tsA1 tsA3 tsA4
    (by decide) (fun _ _ h => h)

end
end
end Paper.CoherentFitting
