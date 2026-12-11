module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.StandingRecords
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Main — Constructive Non-Vacuity & Unified Trajectory Theorems

Proves the tail-sum budget `witness2_tails_le_half` (`≤ 1 / 4 ≤ 1 / 2`), the quantitative
`NonDegenerateWitnessGate` (`witness2_nonDegenerateGate`), and the main 3-class mixed/noisy-label
Coherent Fitting non-vacuity and unified stochastic trajectory theorems
(`threeClassNoisyReLU_nonvacuous_witness`, `four_assumptions_richer_nonvacuous_witness`,
`threeClassNoisyReLU_unified_stochastic_trajectory`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Joint Tail Budget (`≤ 1 / 2`) & Non-Degenerate Witness Gate -/

private lemma witness2_totalSteps_eq_le : witness2A4.totalSteps ≤ 58 :=
  witness2_totalSteps_le

private lemma witness2_exp_neg_corridor_le :
    Real.exp (-(6 + 37 / 1000 : ℝ)) ≤ 1 / 416 := by
  have hexp6 : (416 : ℝ) ≤ Real.exp (6 + 37 / 1000 : ℝ) := by
    rw [Real.exp_add, show (6 : ℝ) = ((6 : ℕ) : ℝ) * 1 by norm_num, Real.exp_nat_mul]
    have h1 : (2718 / 1000 : ℝ) ^ 6 ≤ (Real.exp 1) ^ 6 :=
      pow_le_pow_left₀ (by norm_num) witness_exp1_tight.1 6
    have h2 : (1 + 37 / 1000 : ℝ) ≤ Real.exp (37 / 1000 : ℝ) := by
      linarith [Real.add_one_le_exp (37 / 1000 : ℝ)]
    have hmul := mul_le_mul h1 h2 (by norm_num) (by positivity)
    linarith [hmul]
  rw [Real.exp_neg]
  exact (inv_anti₀ (by norm_num) hexp6).trans_eq (by norm_num)

private lemma witness2_exp_neg_nat_le (n : ℕ) : Real.exp (-(n : ℝ)) ≤ (1 / 2 : ℝ) ^ n := by
  have hexp1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have hexpn : (2 : ℝ) ^ n ≤ Real.exp (n : ℝ) := by
    rw [← mul_one (n : ℝ), Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by norm_num) hexp1 n
  rw [Real.exp_neg, one_div, inv_pow]
  exact inv_anti₀ (by positivity) hexpn

/-- Union tail bound: each of `δ_corridor`, `δ_stage`, `δ_ret`, `δ_noisy` is `≤ 1 / 16`, so
`δ_corridor + 1 * δ_stage + ∑ δ_ret + δ_noisy ≤ 1 / 4 ≤ 1 / 2`. -/
theorem witness2_tails_le_half :
    witness2A4.δ_corridor + (1 : ℝ) * witness2A4.δ_stage +
      (∑ s : Fin 1, witness2A4.δ_ret s) + witness2A4.δ_noisy ≤ 1 / 2 := by
  have hT := witness2_totalSteps_eq_le
  have hη : witness2Setting.opt.η = 1 / 200 := rfl
  have hcor : witness2A4.δ_corridor ≤ 1 / 16 := by
    have hc := witness_delta_corridor_le witness2A4 (T_hi := 58) (E_c := 6 + 37 / 1000) hT
      (by dsimp [witness2A4, witness2Setting, witness2Opt, witness2Data]; norm_num)
    have hM : (witness2A4.M_cone : ℝ) = 26 := by
      change ((26 : ℕ) : ℝ) = 26; norm_num
    rw [hM] at hc
    exact hc.trans (by linarith [witness2_exp_neg_corridor_le])
  have hret : (∑ s : Fin 1, witness2A4.δ_ret s) ≤ 1 / 16 := by
    rw [Fin.sum_univ_one]
    have hκ : witness2A4.κ_hit 0 ≤ 2339 / 1000 :=
      max_le (by norm_num) witness2_kappa_hit_sup_le
    have hr := witness_delta_ret_le witness2A4 0 (T_hi := 58) (κ_hi := 2339 / 1000) (E_r := 16)
      hT hκ (by dsimp [witness2A4, witness2Setting, witness2Opt, witness2Data]; norm_num)
    have he := witness2_exp_neg_nat_le 16
    norm_num at he
    exact hr.trans (by linarith)
  have hnoisy : witness2A4.δ_noisy ≤ 1 / 16 := by
    have hm0 : (11 / 8 : ℝ) = witness2Arch.γ_mem - witness2Arch.m_noisy_of witness2Theta0 := by
      rw [witness2_m_noisy_theta0_eq]; dsimp [witness2Arch]; norm_num
    have hL : witness2A4.L_noisy_ball ≤ 3559 / 1000 :=
      max_le (by norm_num) witness2_L_noisy_sup_le
    have hβ : witness2A4.β_noisy ≤ (3559 / 1000 : ℝ) / 256 + 51 / 10000 := by
      dsimp only [StandingAssumption4_DataLaplacian.β_noisy]
      rw [show witness2A4.noisy_support = {⟨255, by decide⟩} from rfl,
        show witness2A4.c_curv_noisy = (51 / 10000 : ℝ) from rfl,
        Finset.card_singleton, Nat.cast_one, max_eq_left le_rfl, one_mul,
        show (witness2Setting.data.n_samples : ℝ) = 256 by norm_num]
      gcongr
    have hT_real : (witness2A4.totalSteps : ℝ) ≤ 58 := by exact_mod_cast hT
    have hβ_nn : 0 ≤ witness2A4.β_noisy := by
      dsimp [StandingAssumption4_DataLaplacian.β_noisy]
      have hL_nn : 0 ≤ witness2A4.L_noisy_ball := le_trans zero_le_one (le_max_left _ _)
      have hc_nn := witness2A4.hc_curv_noisy_nn
      positivity
    have hΔ : (1 : ℝ) ≤ (witness2Arch.γ_mem - witness2Arch.m_noisy_of witness2Theta0) -
        (witness2A4.totalSteps : ℝ) * (witness2Setting.opt.η * witness2A4.β_noisy) := by
      rw [← hm0, hη]
      have hmul : (witness2A4.totalSteps : ℝ) * ((1 / 200 : ℝ) * witness2A4.β_noisy) ≤
          58 * ((1 / 200 : ℝ) * ((3559 / 1000 : ℝ) / 256 + 51 / 10000)) := by
        gcongr
      linarith
    have hn := witness_delta_noisy_le witness2A4 (T_hi := 58) (L_hi := 3559 / 1000)
      (Δ_lo := 1) (E_n := 4) hT hL (by norm_num) hΔ
      (by dsimp [witness2Setting, witness2Opt]; norm_num)
    have he := witness2_exp_neg_nat_le 4
    norm_num at he
    exact hn.trans he
  have hδs : witness2A4.δ_stage = 1 / 16 := rfl
  linarith

private lemma witness2_theta0_protoZ0_pos' (j : Fin 2) (p : Fin 3) :
    0 < witness2ProtoZ0 witness2Theta0 j p := by
  have heps : 0 < witness2SeedEps ∧ witness2SeedEps ≤ 1 / 1000 := by
    dsimp [witness2SeedEps]; constructor <;> norm_num
  fin_cases j <;> fin_cases p <;>
    dsimp [witness2ProtoZ0, witness2ProtoX, witness2Theta0] <;>
    norm_num <;> linarith [heps.1, heps.2]

/-- Quantitative non-degeneracy gate (`η ≥ 1/1000`, `γ₀ - m₀ ≥ 1/10`, `10 * δ_tube ≤ R_par`,
`batchSize ≥ 2`, non-empty noisy pool, `n_samples ≥ 16`). -/
theorem witness2_nonDegenerateGate :
    NonDegenerateWitnessGate witness2Setting.opt.η witness2Arch.R_par
      witness2Arch.γ₀ witness2Setting.opt.batchSize witness2Setting.data.n_samples
      witness2Arch.δ_tube (fun s => witness2Arch.stageMarginObs s witness2Theta0)
      witness2Arch.noisyPool := by
  refine witness_mkNonDegenerateGate witness2Setting witness2Arch witness2Theta0
    (by dsimp [witness2Setting, witness2Opt]; norm_num)
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      rw [witness2_stageMarginObs_eq witness2Theta0 witness2_theta0_protoZ0_pos']
      have hm0 : witness2ProtoMargin witness2Theta0 0 1 0 = 9 / 16 := by
        dsimp [witness2ProtoMargin, witness2ProtoZ0, witness2ReadoutDiff, witness2ProtoX, witness2Theta0]
        ring
      have hm1 : witness2ProtoMargin witness2Theta0 0 1 1 = 21 / 32 := by
        dsimp [witness2ProtoMargin, witness2ProtoZ0, witness2ReadoutDiff, witness2ProtoX, witness2Theta0]
        ring
      rw [hm0, hm1]
      dsimp [witness2Arch]; norm_num)
    (fun _ => by dsimp [witness2Arch]; constructor <;> norm_num)
    (by dsimp [witness2Setting, witness2Opt]; decide)
    ⟨⟨255, by decide⟩, Finset.mem_singleton_self _⟩
    (by dsimp [witness2Setting, witness2Data]; decide)

/-! ## Section 2: Main Coherent Fitting & Unified Trajectory Witness Theorems -/

/-- Direct Layer-3 master-theorem instantiation on the concrete 3-class mixed/noisy-label
2-layer `.relu` witness (`1 → 2 → 3`, `n_samples = 256`, `batchSize = 64`, `η = 1 / 200`). -/
theorem threeClassNoisyReLU_nonvacuous_witness :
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
      2 ≤ arch.k_copy ∧
      (∃ u₀ u₁ : Fin setting.data.n_samples, setting.data.Y u₀ ≠ setting.data.Y u₁) ∧
      0 < A4.β_s 0 :=
  ⟨witness2Setting, witness2Theta0, witness2Arch,
    witness2A2, witness2A1, witness2A3, witness2A4,
    vanilla_coherent_fitting_four_assumptions witness2Setting witness2Theta0 witness2Arch
      witness2A2 witness2A1 witness2A3 witness2A4,
    witness2_nonDegenerateGate, witness2_tails_le_half,
    le_rfl, rfl, le_rfl,
    ⟨⟨0, by decide⟩, ⟨255, by decide⟩, by decide⟩,
    witness2A4.hβ_s_pos 0⟩

/-- Alias of `threeClassNoisyReLU_nonvacuous_witness` referenced by `manifest.json`. -/
theorem four_assumptions_richer_nonvacuous_witness :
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
      2 ≤ arch.k_copy ∧
      (∃ u₀ u₁ : Fin setting.data.n_samples, setting.data.Y u₀ ≠ setting.data.Y u₁) ∧
      0 < A4.β_s 0 :=
  threeClassNoisyReLU_nonvacuous_witness

/-- Unified Phase-0 + Phase-1 single stochastic trajectory theorem on `ThreeClassNoisyReLU`. -/
theorem threeClassNoisyReLU_unified_stochastic_trajectory :
    let η : ℝ := witness2Setting.opt.η
    let Ω : Type := Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples
    let p : Ω → ℝ :=
      Paper.Ch5.finitePoolBatchProb witness2Setting.data.n_samples witness2Setting.opt.batchSize
    let u_phase0 : VanillaInputEuclid witness2Setting :=
      ‖witness2Arch.b_coh‖⁻¹ • witness2Arch.b_coh
    CoherentFittingTheoremResult witness2Setting witness2Theta0 witness2Arch
      witness2A2 witness2A1 witness2A3 witness2A4 ∧
    (∀ (ω : Fin (witness2A4.totalSteps + 2) → Ω),
      (∀ (j : ℕ) (hj : j ≤ witness2A4.totalSteps + 2),
        witness2Arch.InAllCorridors
          (prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω j hj)) →
      ∀ (t : ℕ) (ht : t ≤ witness2A4.totalSteps + 2),
        let θ_t := prefixStochTraj (vanillaStochStep witness2Setting) witness2Theta0 ω t ht
        ((t : ℝ) * (η * witness2Arch.G_env) ≤
            witness2A3.r_EoS - witness2Arch.r_loc witness2Theta0 →
          witness2Arch.r_loc θ_t ≤ witness2A3.r_EoS ∧
          witness2A3.S_loc θ_t ≤ 2 / η) ∧
        ((∀ s : Fin 1, witness2Arch.stageMarginObs s θ_t < witness2Arch.γ₀) →
          ∀ j : Fin witness2Arch.k_copy,
            (∑ B : Ω, p B * witness2Arch.a_gain_loc j θ_t B) =
              poolAGainLoc witness2Setting witness2Arch.unitIdx witness2Arch.b_coh j θ_t ∧
            (∑ B : Ω, p B • witness2Arch.ξ_loc j θ_t B) =
              poolXiLoc witness2Setting witness2Arch.unitIdx witness2Arch.b_coh j θ_t ∧
            witness2A4.a_min ≤
              ∑ B : Ω, p B * witness2Arch.a_gain_loc j θ_t B ∧
            ‖∑ B : Ω, p B • witness2Arch.ξ_loc j θ_t B‖ ≤ witness2A4.ξ_bar ∧
            (∑ B : Ω, p B •
                (witness2Arch.w_unit j (vanillaCESGDStep witness2Setting B θ_t) -
                  witness2Arch.w_unit j θ_t)) =
              η • (-vanillaFirstLayerUnitPoolGrad witness2Setting (witness2Arch.unitIdx j) θ_t) ∧
            η * witness2A4.a_min * ‖witness2Arch.b_coh‖ ≤
              ∑ B : Ω, p B *
                inner ℝ (witness2Arch.w_unit j (vanillaCESGDStep witness2Setting B θ_t) -
                  witness2Arch.w_unit j θ_t) u_phase0 ∧
            witness2A4.ξ_bar <
              witness2A3.γ_target * witness2A4.a_min *
                ‖witness2Arch.b_coh‖) ∧
        (∀ s : Fin 1, InActiveCorridor witness2Setting witness2Arch witness2A1 s θ_t)) :=
  vanilla_coherent_fitting_unified_stochastic_trajectory witness2Setting witness2Theta0
    witness2Arch witness2A2 witness2A1 witness2A3 witness2A4
    Nat.zero_lt_one (fun _ _ hact => hact)

end
end
end Paper.CoherentFitting
