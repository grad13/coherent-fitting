module

public import Paper.Witnesses.TwoClassReLU.Validate.Dynamics.StandingRecords
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Main — Constructive Non-Vacuity & Unified Trajectory Theorems

Proves the tail-sum budget `nonvacuousWitness_tails_le_half`, the quantitative `NonDegenerateWitnessGate`
(`nonvacuousWitness_nonDegenerateGate`), and the main Coherent Fitting non-vacuity and unified
stochastic trajectory theorems (`four_assumptions_nonvacuous_witness`,
`twoClassReLU_unified_stochastic_trajectory`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Joint Tail Budget (`≤ 1 / 2`) & Non-Degenerate Witness Gate -/

private lemma witness_totalSteps_eq_le : nonvacuousWitnessA4.totalSteps ≤ 100 :=
  witness_totalSteps_le_100

private lemma witness_exp_neg_five_le : Real.exp (-5 : ℝ) ≤ 1 / 128 := by
  have hexp5 : (128 : ℝ) ≤ Real.exp 5 := by
    have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 5) 8
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  rw [Real.exp_neg]
  exact (inv_anti₀ (by norm_num) hexp5).trans_eq (by norm_num)

private lemma witness_exp_neg_nat_le (n : ℕ) : Real.exp (-(n : ℝ)) ≤ (1 / 2 : ℝ) ^ n := by
  have hexp1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have hexpn : (2 : ℝ) ^ n ≤ Real.exp (n : ℝ) := by
    rw [← mul_one (n : ℝ), Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by norm_num) hexp1 n
  rw [Real.exp_neg, one_div, inv_pow]
  exact inv_anti₀ (by positivity) hexpn

/-- Union tail bound: `δ_corridor + 1 * δ_stage + ∑ δ_ret + δ_noisy ≤ 1 / 2`. -/
theorem nonvacuousWitness_tails_le_half :
    nonvacuousWitnessA4.δ_corridor + (1 : ℝ) * nonvacuousWitnessA4.δ_stage +
      (∑ s : Fin 1, nonvacuousWitnessA4.δ_ret s) + nonvacuousWitnessA4.δ_noisy ≤ 1 / 2 := by
  have hT := witness_totalSteps_eq_le
  have hη : witnessSetting.opt.η = 1 / 200 := rfl
  have hcor : nonvacuousWitnessA4.δ_corridor ≤ 5 / 32 := by
    have hc := witness_delta_corridor_le nonvacuousWitnessA4 (T_hi := 100) (E_c := 5) hT
      (by dsimp [nonvacuousWitnessA4, witnessSetting, witnessOpt, witnessData]; norm_num)
    have hM : (nonvacuousWitnessA4.M_cone : ℝ) = 20 := by
      change ((20 : ℕ) : ℝ) = 20; norm_num
    rw [hM] at hc
    exact hc.trans (by linarith [witness_exp_neg_five_le])
  have hret : (∑ s : Fin 1, nonvacuousWitnessA4.δ_ret s) ≤ 1 / 1000 := by
    rw [Fin.sum_univ_one]
    have hκ : nonvacuousWitnessA4.κ_hit 0 ≤ 5 :=
      max_le (by norm_num) witness_kappa_hit_sup_le
    have hr := witness_delta_ret_le nonvacuousWitnessA4 0 (T_hi := 100) (κ_hi := 5) (E_r := 25)
      hT hκ (by dsimp [nonvacuousWitnessA4, witnessSetting, witnessOpt, witnessData]; norm_num)
    have he := witness_exp_neg_nat_le 25
    norm_num at he
    exact hr.trans (by linarith)
  have hnoisy : nonvacuousWitnessA4.δ_noisy ≤ 1 / 1000 := by
    have hb := witness_boxBounds_of_inBoxCone (witness_hθ0_corridor 0).2.2
    have hm0 : (1161 / 2500 : ℝ) ≤ nonvacuousWitnessArch.γ_mem - nonvacuousWitnessArch.m_noisy_of witnessTheta0 := by
      rw [witness_m_noisy_eq witnessTheta0 (fun j => witness_box_protoZ0_pos hb j 2)]
      have hpm := (witness_box_protoMargin hb).1.1
      dsimp [nonvacuousWitnessArch]; linarith
    have hL : nonvacuousWitnessA4.L_noisy_ball ≤ 61 / 10 :=
      max_le (by norm_num) witness_L_noisy_sup_le
    have hβ : nonvacuousWitnessA4.β_noisy ≤ (61 / 10 : ℝ) / 256 + (1 / 200 : ℝ) * (23 / 10) ^ 2 := by
      dsimp only [StandingAssumption4_DataLaplacian.β_noisy]
      rw [show nonvacuousWitnessA4.noisy_support = {⟨255, by decide⟩} from rfl,
        show nonvacuousWitnessA4.c_curv_noisy = (1 / 200 : ℝ) * (23 / 10) ^ 2 from rfl,
        Finset.card_singleton, Nat.cast_one, max_eq_left le_rfl, one_mul,
        show (witnessSetting.data.n_samples : ℝ) = 256 by norm_num]
      gcongr
    have hT_real : (nonvacuousWitnessA4.totalSteps : ℝ) ≤ 100 := by exact_mod_cast hT
    have hβ_nn : 0 ≤ nonvacuousWitnessA4.β_noisy := by
      dsimp [StandingAssumption4_DataLaplacian.β_noisy]
      have hL_nn : 0 ≤ nonvacuousWitnessA4.L_noisy_ball := le_trans zero_le_one (le_max_left _ _)
      have hc_nn := nonvacuousWitnessA4.hc_curv_noisy_nn
      positivity
    have hΔ : (2 / 5 : ℝ) ≤ (nonvacuousWitnessArch.γ_mem - nonvacuousWitnessArch.m_noisy_of witnessTheta0) -
        (nonvacuousWitnessA4.totalSteps : ℝ) * (witnessSetting.opt.η * nonvacuousWitnessA4.β_noisy) := by
      rw [hη]
      have hmul : (nonvacuousWitnessA4.totalSteps : ℝ) * ((1 / 200 : ℝ) * nonvacuousWitnessA4.β_noisy) ≤
          100 * ((1 / 200 : ℝ) * ((61 / 10 : ℝ) / 256 + (1 / 200 : ℝ) * (23 / 10) ^ 2)) := by
        gcongr
      linarith
    have hn := witness_delta_noisy_le nonvacuousWitnessA4 (T_hi := 100) (L_hi := 61 / 10)
      (Δ_lo := 2 / 5) (E_n := 10) hT hL (by norm_num) hΔ
      (by dsimp [witnessSetting, witnessOpt]; norm_num)
    have he := witness_exp_neg_nat_le 10
    norm_num at he
    exact hn.trans (he.trans (by norm_num))
  have hδs : nonvacuousWitnessA4.δ_stage = 1 / 4 := rfl
  linarith

/-- Quantitative non-degeneracy gate (`η ≥ 1/1000`, `γ₀ - m₀ ≥ 1/10`, `10 * δ_tube ≤ R_par`,
`batchSize ≥ 2`, non-empty noisy pool, `n_samples ≥ 16`). -/
theorem nonvacuousWitness_nonDegenerateGate :
    NonDegenerateWitnessGate witnessSetting.opt.η nonvacuousWitnessArch.R_par
      nonvacuousWitnessArch.γ₀ witnessSetting.opt.batchSize witnessSetting.data.n_samples
      nonvacuousWitnessArch.δ_tube (fun s => nonvacuousWitnessArch.stageMarginObs s witnessTheta0)
      nonvacuousWitnessArch.noisyPool := by
  refine witness_mkNonDegenerateGate witnessSetting nonvacuousWitnessArch witnessTheta0
    (by dsimp [witnessSetting, witnessOpt]; norm_num)
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      have hb := witness_boxBounds_of_inBoxCone (witness_hθ0_corridor 0).2.2
      rw [witness_stageMarginObs_eq witnessTheta0 (fun j p => witness_box_protoZ0_pos hb j p)]
      have hm0 : witnessProtoMargin witnessTheta0 0 = 9 / 16 := by
        dsimp [witnessProtoMargin, witnessProtoZ0, witnessReadoutDiff, witnessProtoX, witnessTheta0]
        ring
      have hm1 : witnessProtoMargin witnessTheta0 1 = 21 / 32 := by
        dsimp [witnessProtoMargin, witnessProtoZ0, witnessReadoutDiff, witnessProtoX, witnessTheta0]
        ring
      rw [hm0, hm1]
      dsimp [nonvacuousWitnessArch]; norm_num)
    (fun _ => by dsimp [nonvacuousWitnessArch]; constructor <;> norm_num)
    (by decide)
    ⟨⟨255, by decide⟩, Finset.mem_singleton_self _⟩
    (by decide)

/-! ## Section 2: Main Coherent Fitting & Unified Trajectory Witness Theorems -/

/-- Direct Layer-3 master-theorem instantiation on the concrete 2-layer ReLU witness. -/
theorem four_assumptions_nonvacuous_witness :
    ∃ (setting : VanillaSetting)
      (θ₀ : VanillaParams setting.model)
      (arch : VanillaStageArchitecture setting 1)
      (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
      (A1 : StandingAssumption1_StepSize setting arch A2)
      (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
      (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3),
      CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 ∧
      NonDegenerateWitnessGate setting.opt.η arch.R_par arch.γ₀
        setting.opt.batchSize setting.data.n_samples arch.δ_tube
        (fun s => arch.stageMarginObs s θ₀) arch.noisyPool ∧
      A4.δ_corridor + (1 : ℝ) * A4.δ_stage + (∑ s : Fin 1, A4.δ_ret s) + A4.δ_noisy ≤ 1 / 2 ∧
      1 ≤ setting.model.depth ∧
      setting.model.activation = .relu ∧
      2 ≤ arch.k_copy :=
  ⟨witnessSetting, witnessTheta0, nonvacuousWitnessArch,
    nonvacuousWitnessA2, nonvacuousWitnessA1, nonvacuousWitnessA3, nonvacuousWitnessA4,
    vanilla_coherent_fitting_four_assumptions witnessSetting witnessTheta0 nonvacuousWitnessArch
      nonvacuousWitnessA2 nonvacuousWitnessA1 nonvacuousWitnessA3 nonvacuousWitnessA4,
    nonvacuousWitness_nonDegenerateGate, nonvacuousWitness_tails_le_half,
    le_rfl, rfl, le_rfl⟩

/-- Unified Phase-0 + Phase-1 single stochastic trajectory theorem on `TwoClassReLU`. -/
theorem twoClassReLU_unified_stochastic_trajectory :
    let η : ℝ := witnessSetting.opt.η
    let Ω : Type := Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples
    let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb witnessSetting.data.n_samples witnessSetting.opt.batchSize
    let u_phase0 : VanillaInputEuclid witnessSetting :=
      ‖nonvacuousWitnessArch.b_coh‖⁻¹ • nonvacuousWitnessArch.b_coh
    CoherentFittingTheoremResult witnessSetting witnessTheta0 nonvacuousWitnessArch
      nonvacuousWitnessA2 nonvacuousWitnessA1 nonvacuousWitnessA3 nonvacuousWitnessA4 ∧
    (∀ (ω : Fin (nonvacuousWitnessA4.totalSteps + 2) → Ω),
      (∀ (j : ℕ) (hj : j ≤ nonvacuousWitnessA4.totalSteps + 2),
        nonvacuousWitnessArch.InAllCorridors
          (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω j hj)) →
      ∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps + 2),
        let θ_t := prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht
        ((t : ℝ) * (η * nonvacuousWitnessArch.G_env) ≤
            nonvacuousWitnessA3.r_EoS - nonvacuousWitnessArch.r_loc witnessTheta0 →
          nonvacuousWitnessArch.r_loc θ_t ≤ nonvacuousWitnessA3.r_EoS ∧
          nonvacuousWitnessA3.S_loc θ_t ≤ 2 / η) ∧
        ((∀ s : Fin 1, nonvacuousWitnessArch.stageMarginObs s θ_t < nonvacuousWitnessArch.γ₀) →
          ∀ j : Fin nonvacuousWitnessArch.k_copy,
            (∑ B : Ω, p B * nonvacuousWitnessArch.a_gain_loc j θ_t B) =
              poolAGainLoc witnessSetting nonvacuousWitnessArch.unitIdx nonvacuousWitnessArch.b_coh j θ_t ∧
            (∑ B : Ω, p B • nonvacuousWitnessArch.ξ_loc j θ_t B) =
              poolXiLoc witnessSetting nonvacuousWitnessArch.unitIdx nonvacuousWitnessArch.b_coh j θ_t ∧
            nonvacuousWitnessA4.a_min ≤
              ∑ B : Ω, p B * nonvacuousWitnessArch.a_gain_loc j θ_t B ∧
            ‖∑ B : Ω, p B • nonvacuousWitnessArch.ξ_loc j θ_t B‖ ≤ nonvacuousWitnessA4.ξ_bar ∧
            (∑ B : Ω, p B •
                (nonvacuousWitnessArch.w_unit j (vanillaCESGDStep witnessSetting B θ_t) -
                  nonvacuousWitnessArch.w_unit j θ_t)) =
              η • (-vanillaFirstLayerUnitPoolGrad witnessSetting (nonvacuousWitnessArch.unitIdx j) θ_t) ∧
            η * nonvacuousWitnessA4.a_min * ‖nonvacuousWitnessArch.b_coh‖ ≤
              ∑ B : Ω, p B *
                inner ℝ (nonvacuousWitnessArch.w_unit j (vanillaCESGDStep witnessSetting B θ_t) -
                  nonvacuousWitnessArch.w_unit j θ_t) u_phase0 ∧
            nonvacuousWitnessA4.ξ_bar <
              nonvacuousWitnessA3.γ_target * nonvacuousWitnessA4.a_min *
                ‖nonvacuousWitnessArch.b_coh‖) ∧
        (∀ s : Fin 1, InActiveCorridor witnessSetting nonvacuousWitnessArch nonvacuousWitnessA1 s θ_t)) :=
  vanilla_coherent_fitting_unified_stochastic_trajectory witnessSetting witnessTheta0
    nonvacuousWitnessArch nonvacuousWitnessA2 nonvacuousWitnessA1 nonvacuousWitnessA3
    nonvacuousWitnessA4 Nat.zero_lt_one (fun _ _ hact => hact)

end
end
end Paper.CoherentFitting
