module

public import Paper.Witnesses.TwoClassTanh.Validate.Dynamics.StandingRecords
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Main — Macro `.tanh` Non-Vacuity & Unified Trajectory Theorems

Proves `tanhWitness_tails_le_half` (`δ_corridor + 1 * δ_stage + δ_ret 0 + δ_noisy ≤ 1 / 2`),
`tanhWitness_nonDegenerateGate : NonDegenerateWitnessGate ...`, `twoClassTanh_nonvacuous_witness`
(applying `vanilla_coherent_fitting_four_assumptions`), and `twoClassTanh_unified_stochastic_trajectory`
(applying `vanilla_coherent_fitting_unified_stochastic_trajectory`) on the genuine `2 → 2 → 2` `.tanh`
3-cluster 256-sample finite-LR witness (`η = 1/200`, `batchSize = 64`, `ξ_bar = 229/40000 > 0`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Azuma–Hoeffding Failure Tail & Non-Degeneracy Gate -/

private lemma tanh_exp_lb_pow (k : ℕ) : (2718 / 1000 : ℝ) ^ k ≤ Real.exp (k : ℝ) := by
  rw [show (k : ℝ) = (k : ℕ) * (1 : ℝ) by ring, Real.exp_nat_mul]
  exact pow_le_pow_left₀ (by norm_num) witness_exp1_tight.1 k

/-- Total 4-term stochastic failure probability `δ_corridor + δ_stage + δ_ret 0 + δ_noisy ≤ 1 / 2`
via `AzumaHorizonBounds` (`E_c = 6`, `E_r = 12`, `E_n = 3`) and `δ_stage = 1 / 16`. -/
lemma tanhWitness_tails_le_half :
    tanhWitnessA4.δ_corridor + (1 : ℝ) * tanhWitnessA4.δ_stage +
      (∑ s : Fin 1, tanhWitnessA4.δ_ret s) + tanhWitnessA4.δ_noisy ≤ 1 / 2 := by
  have hT : tanhWitnessA4.totalSteps ≤ 118 := by
    dsimp [StandingAssumption4_DataLaplacian.totalSteps,
      StandingAssumption4_DataLaplacian.cumSteps, tanhWitnessA4]
    have hβ : tanhDG.β_s = fun _ => 1559 / 1250 := rfl
    rw [hβ]
    exact tanh_canonicalCumSteps_le
  have hδ_corr : tanhWitnessA4.δ_corridor ≤ 7 / 100 := by
    have h1 := witness_delta_corridor_le tanhWitnessA4 (T_hi := 118) (E_c := 6) hT
      (by dsimp [tanhWitnessA4, tanhSetting, tanhOpt, tanhData]; norm_num)
    have hexp6 : (2718 / 1000 : ℝ) ^ 6 ≤ Real.exp 6 := by exact_mod_cast tanh_exp_lb_pow 6
    have hM : (tanhWitnessA4.M_cone : ℝ) = 25 := by
      change ((25 : ℕ) : ℝ) = 25; norm_num
    have h2 : ((tanhWitnessA4.M_cone : ℝ)) * Real.exp (-6) ≤ 7 / 100 := by
      rw [hM, Real.exp_neg]
      calc (25 : ℝ) * (Real.exp 6)⁻¹ ≤ 25 * ((2718 / 1000 : ℝ) ^ 6)⁻¹ :=
            mul_le_mul_of_nonneg_left (inv_anti₀ (by norm_num) hexp6) (by norm_num)
        _ ≤ 7 / 100 := by norm_num
    exact h1.trans h2
  have hδ_ret : tanhWitnessA4.δ_ret 0 ≤ 5 / 100 := by
    have hκ : tanhWitnessA4.κ_hit 0 ≤ 27291 / 2000 :=
      max_le (by norm_num) tanh_kappa_hit_sup_le
    have h1 := witness_delta_ret_le tanhWitnessA4 0 (T_hi := 118) (κ_hi := 27291 / 2000)
      (E_r := 12) hT hκ (by dsimp [tanhWitnessA4, tanhSetting, tanhOpt, tanhData]; norm_num)
    have hexp12 : (2718 / 1000 : ℝ) ^ 12 ≤ Real.exp 12 := by exact_mod_cast tanh_exp_lb_pow 12
    have h2 : ((118 : ℝ) ^ 2 / 2) * Real.exp (-12) ≤ 5 / 100 := by
      rw [Real.exp_neg]
      calc ((118 : ℝ) ^ 2 / 2) * (Real.exp 12)⁻¹
          ≤ ((118 : ℝ) ^ 2 / 2) * ((2718 / 1000 : ℝ) ^ 12)⁻¹ :=
            mul_le_mul_of_nonneg_left (inv_anti₀ (by norm_num) hexp12) (by norm_num)
        _ ≤ 5 / 100 := by norm_num
    exact h1.trans h2
  have hδ_noisy : tanhWitnessA4.δ_noisy ≤ 5 / 100 := by
    have hL : tanhWitnessA4.L_noisy_ball ≤ 5871 / 400 :=
      max_le (by norm_num) tanh_L_noisy_sup_le
    have hβ_le : tanhWitnessA4.β_noisy ≤ (5871 / 400 : ℝ) / 256 + 127 / 1000 := by
      dsimp only [StandingAssumption4_DataLaplacian.β_noisy]
      have hcard : max 1 ((tanhWitnessA4.noisy_support.card : ℝ)) = 1 := by
        dsimp [tanhWitnessA4, tanhNoisyPool]
        rw [Finset.card_singleton, Nat.cast_one, max_eq_left le_rfl]
      have hn : (tanhSetting.data.n_samples : ℝ) = 256 := rfl
      have hc : tanhWitnessA4.c_curv_noisy = 127 / 1000 := rfl
      rw [hcard, one_mul, hn, hc]
      linarith
    have hT_real : (tanhWitnessA4.totalSteps : ℝ) ≤ 118 := by exact_mod_cast hT
    have hβ_nn : 0 ≤ tanhWitnessA4.β_noisy := by
      dsimp only [StandingAssumption4_DataLaplacian.β_noisy]
      have : 0 ≤ tanhWitnessA4.L_noisy_ball := le_trans zero_le_one (le_max_left _ _)
      have : 0 ≤ tanhWitnessA4.c_curv_noisy := tanhWitnessA4.hc_curv_noisy_nn
      positivity
    have hmul : (tanhWitnessA4.totalSteps : ℝ) * (tanhSetting.opt.η * tanhWitnessA4.β_noisy) ≤
        (118 : ℝ) * ((1 / 200 : ℝ) * ((5871 / 400 : ℝ) / 256 + 127 / 1000)) :=
      mul_le_mul hT_real
        (mul_le_mul_of_nonneg_left hβ_le (by dsimp [tanhSetting, tanhOpt]; norm_num))
        (mul_nonneg (by dsimp [tanhSetting, tanhOpt]; norm_num) hβ_nn) (by norm_num)
    have hΔ_lo : (26 / 100 : ℝ) ≤ (tanhArch.γ_mem - tanhArch.m_noisy_of tanhTheta0) -
        (tanhWitnessA4.totalSteps : ℝ) * (tanhSetting.opt.η * tanhWitnessA4.β_noisy) := by
      have hm0 := tanh_theta0_margins_and_norms.2.1
      have hγm : tanhArch.γ_mem = 0 := rfl
      linarith
    have h1 := witness_delta_noisy_le tanhWitnessA4 (T_hi := 118) (L_hi := 5871 / 400)
      (Δ_lo := 26 / 100) (E_n := 3) hT hL (by norm_num) hΔ_lo
      (by dsimp [tanhSetting, tanhOpt, tanhData]; norm_num)
    have hexp3 : (2718 / 1000 : ℝ) ^ 3 ≤ Real.exp 3 := by exact_mod_cast tanh_exp_lb_pow 3
    have h2 : Real.exp (-3) ≤ 5 / 100 := by
      rw [Real.exp_neg]
      exact (inv_anti₀ (by norm_num) hexp3).trans (by norm_num)
    exact h1.trans h2
  have hret_sum : (∑ s : Fin 1, tanhWitnessA4.δ_ret s) = tanhWitnessA4.δ_ret 0 :=
    Fin.sum_univ_one _
  have hδ_stage : tanhWitnessA4.δ_stage = 1 / 16 := rfl
  linarith

/-- Certifies `NonDegenerateWitnessGate` (`η = 1/200 ≥ 10⁻³`, `Δγ ≥ 1/10`,
`0 < δ_tube = 1/100 ≤ R_par/10`, `batchSize = 64 ≥ 2`, nonempty `noisyPool`, `n = 256 ≥ 16`). -/
lemma tanhWitness_nonDegenerateGate :
    NonDegenerateWitnessGate tanhSetting.opt.η tanhArch.R_par tanhArch.γ₀
      tanhSetting.opt.batchSize tanhSetting.data.n_samples tanhArch.δ_tube
      (fun s => tanhArch.stageMarginObs s tanhTheta0) tanhArch.noisyPool :=
  witness_mkNonDegenerateGate tanhSetting tanhArch tanhTheta0
    (by dsimp [tanhSetting, tanhOpt]; norm_num)
    (fun s => by
      obtain rfl : s = 0 := Subsingleton.elim s 0
      have hm0 := tanh_theta0_margins_and_norms.1
      have hγ0 : tanhArch.γ₀ = 1 / 2 := rfl
      rw [hγ0]; linarith)
    (fun _ => by
      have hR : tanhArch.R_par = 4 := rfl
      have hδ : ∀ i, tanhArch.δ_tube i = 1 / 100 := fun _ => rfl
      rw [hR, hδ]; constructor <;> norm_num)
    (by dsimp [tanhSetting, tanhOpt]; decide)
    ⟨⟨255, by decide⟩, Finset.mem_singleton_self _⟩
    (by dsimp [tanhSetting, tanhData]; decide)

/-! ## Section 2: Master Non-Vacuity & Unified Stochastic Trajectory Theorems -/

/-- **Main Non-Vacuity Witness Theorem (`twoClassTanh_nonvacuous_witness`)**:
Applies `vanilla_coherent_fitting_four_assumptions` directly to the concrete 2-layer `2 → 2 → 2`
`.tanh` 3-cluster 256-sample witness (`η = 1/200`, `batchSize = 64`, `ξ_bar = 229/40000 > 0`),
certifying `NonDegenerateWitnessGate`, `tanhWitness_tails_le_half`, and `1 / 2 ≤ P(jointGoodEvent)`. -/
theorem twoClassTanh_nonvacuous_witness :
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
      NonDegenerateWitnessGate setting.opt.η arch.R_par arch.γ₀
        setting.opt.batchSize setting.data.n_samples arch.δ_tube
        (fun s => arch.stageMarginObs s θ₀) arch.noisyPool ∧
      0 < A4.ξ_bar ∧
      (∀ u : Fin setting.data.n_samples, vanillaDatasetInputEuclid setting u ≠ 0) ∧
      (∃ u v : Fin setting.data.n_samples, setting.data.X u ≠ setting.data.X v) ∧
      vanillaEuclidMiniBatchCEGrad setting (A2.b₁ 0) (vanillaParamsToEuclid θ₀) ≠ 0 ∧
      0 < A4.β_s 0 ∧
      A4.δ_corridor + (1 : ℝ) * A4.δ_stage + (∑ s : Fin 1, A4.δ_ret s) + A4.δ_noisy ≤ 1 / 2 ∧
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples
          setting.opt.batchSize) A4.totalSteps
       let jointGoodEvent := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
           arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
         (∀ s : Fin 1,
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
  have hres := vanilla_coherent_fitting_four_assumptions
    tanhSetting tanhTheta0 tanhArch tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4
  have hx_ne0 : ∀ u : Fin tanhSetting.data.n_samples,
      vanillaDatasetInputEuclid tanhSetting u ≠ 0 := fun u h => by
    have h0 := congrArg (fun v : VanillaInputEuclid tanhSetting => v 0) h
    change tanhX u 0 = 0 at h0
    dsimp [tanhX, tanhProtoX] at h0
    split_ifs at h0 <;> simp only [Matrix.cons_val_zero] at h0 <;> norm_num at h0
  have hx_distinct : ∃ u v : Fin tanhSetting.data.n_samples,
      tanhSetting.data.X u ≠ tanhSetting.data.X v := by
    refine ⟨0, 128, fun h => ?_⟩
    have h0 := congrArg (fun f : Fin 2 → ℝ => f 0) h
    have hp0 : tanhProto (0 : Fin 256) = 0 := by rw [tanh_proto_0_iff]; decide
    have hp128 : tanhProto (128 : Fin 256) = 1 := by rw [tanh_proto_1_iff]; decide
    dsimp [tanhSetting, tanhData, tanhX] at h0
    rw [hp0, hp128] at h0
    dsimp [tanhProtoX] at h0
    norm_num at h0
  have hgrad_ne0 : vanillaEuclidMiniBatchCEGrad tanhSetting (tanhWitnessA2.b₁ 0)
      (vanillaParamsToEuclid tanhTheta0) ≠ 0 := fun h => by
    have hmb : vanillaEuclidMiniBatchCEGrad tanhSetting (tanhWitnessA2.b₁ 0)
        (vanillaParamsToEuclid tanhTheta0) =
        vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting ⟨0, by decide⟩ tanhTheta0) := by
      rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample]
      have hconst : ∀ m : Fin tanhSetting.opt.batchSize,
          vanillaEuclidSampleCEGrad tanhSetting (tanhWitnessA2.b₁ 0 m)
            (vanillaParamsToEuclid tanhTheta0) =
          vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting ⟨0, by decide⟩ tanhTheta0) := fun _ => by
        dsimp [vanillaEuclidSampleCEGrad, tanhWitnessA2, witness_mkA2_constE0]
        rw [show euclidToVanillaParams (vanillaParamsToEuclid tanhTheta0) = tanhTheta0 from by ext i; rfl]
      have hb64 : (tanhSetting.opt.batchSize : ℝ) ≠ 0 := by dsimp [tanhSetting, tanhOpt]; norm_num
      simp_rw [hconst, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, inv_mul_cancel₀ hb64, one_smul]
    rw [hmb, tanh_sampleCEGrad_eq_smul_protoGrad] at h
    have hp0 : tanhProto ⟨0, by decide⟩ = 0 := by rw [tanh_proto_0_iff]; decide
    rw [hp0] at h
    have hcoord := congrArg (fun v : VanillaParamSpace tanhSetting.model => v ⟨1, Sum.inr 0⟩) h
    simp only [PiLp.smul_apply, smul_eq_mul, PiLp.zero_apply] at hcoord
    change -tanhProtoQ tanhTheta0 0 * 1 = 0 at hcoord
    linarith [(tanh_q_pos_lt_one tanhTheta0 0).1]
  have hjoint :
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb tanhSetting.data.n_samples
          tanhSetting.opt.batchSize) tanhWitnessA4.totalSteps
       let jointGoodEvent := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps),
           tanhArch.InAllCorridors
             (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht)) ∧
         (∀ s : Fin 1,
           (∃ (t_hit : ℕ) (ht : t_hit ≤ tanhWitnessA4.totalSteps),
             tanhWitnessA4.cumSteps s.val ≤ t_hit ∧ t_hit ≤ tanhWitnessA4.cumSteps (s.val + 1) ∧
             tanhArch.γ₀ ≤ tanhArch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t_hit ht)) ∧
           (∀ (t : ℕ), tanhWitnessA4.cumSteps (s.val + 1) ≤ t →
               ∀ (ht_end : t ≤ tanhWitnessA4.totalSteps),
             tanhWitnessA4.M_buf s / 2 < tanhArch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht_end))) ∧
         (∀ (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps),
           tanhArch.m_noisy_of
             (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht) < tanhArch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω) := by
    have hprob := hres.jointSuccessEventGuarantee.2.2.2.1
    rw [Nat.cast_one] at hprob
    exact (by linarith [tanhWitness_tails_le_half] : (1 / 2 : ℝ) ≤
      1 - (tanhWitnessA4.δ_corridor + (1 : ℝ) * tanhWitnessA4.δ_stage +
        (∑ s : Fin 1, tanhWitnessA4.δ_ret s) + tanhWitnessA4.δ_noisy)).trans hprob
  refine ⟨tanhSetting, tanhTheta0, tanhArch, tanhWitnessA2, tanhWitnessA1, tanhWitnessA3,
    tanhWitnessA4, hres, le_rfl, rfl, le_rfl, tanhWitness_nonDegenerateGate,
    by dsimp [tanhWitnessA4]; norm_num, hx_ne0, hx_distinct, hgrad_ne0,
    by dsimp [tanhWitnessA4, tanhDG, witness_mkDataGraphPoincare_completeGraph, tanh_poincareSpec]; norm_num,
    tanhWitness_tails_le_half, hjoint⟩

/-- Direct instantiation of `vanilla_coherent_fitting_unified_stochastic_trajectory` on the
concrete `2 → 2 → 2` `.tanh` witness (`Phase 0` + `Phase 1` + trajectory-wide `InActiveCorridor`). -/
theorem twoClassTanh_unified_stochastic_trajectory :
    let η : ℝ := tanhSetting.opt.η
    let Ω : Type := Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples
    let p : Ω → ℝ :=
      Paper.Ch5.finitePoolBatchProb tanhSetting.data.n_samples tanhSetting.opt.batchSize
    let u_phase0 : VanillaInputEuclid tanhSetting := ‖tanhArch.b_coh‖⁻¹ • tanhArch.b_coh
    CoherentFittingTheoremResult tanhSetting tanhTheta0 tanhArch
      tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4 ∧
    (∀ (ω : Fin (tanhWitnessA4.totalSteps + 2) → Ω),
      (∀ (j : ℕ) (hj : j ≤ tanhWitnessA4.totalSteps + 2),
        tanhArch.InAllCorridors
          (prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω j hj)) →
      ∀ (t : ℕ) (ht : t ≤ tanhWitnessA4.totalSteps + 2),
        let θ_t := prefixStochTraj (vanillaStochStep tanhSetting) tanhTheta0 ω t ht
        ((t : ℝ) * (η * tanhArch.G_env) ≤ tanhWitnessA3.r_EoS - tanhArch.r_loc tanhTheta0 →
          tanhArch.r_loc θ_t ≤ tanhWitnessA3.r_EoS ∧ tanhWitnessA3.S_loc θ_t ≤ 2 / η) ∧
        ((∀ s : Fin 1, tanhArch.stageMarginObs s θ_t < tanhArch.γ₀) →
          ∀ j : Fin tanhArch.k_copy,
            (∑ B : Ω, p B * tanhArch.a_gain_loc j θ_t B) =
              poolAGainLoc tanhSetting tanhArch.unitIdx tanhArch.b_coh j θ_t ∧
            (∑ B : Ω, p B • tanhArch.ξ_loc j θ_t B) =
              poolXiLoc tanhSetting tanhArch.unitIdx tanhArch.b_coh j θ_t ∧
            tanhWitnessA4.a_min ≤ ∑ B : Ω, p B * tanhArch.a_gain_loc j θ_t B ∧
            ‖∑ B : Ω, p B • tanhArch.ξ_loc j θ_t B‖ ≤ tanhWitnessA4.ξ_bar ∧
            (∑ B : Ω, p B •
                (tanhArch.w_unit j (vanillaCESGDStep tanhSetting B θ_t) -
                  tanhArch.w_unit j θ_t)) =
              η • (-vanillaFirstLayerUnitPoolGrad tanhSetting (tanhArch.unitIdx j) θ_t) ∧
            η * tanhWitnessA4.a_min * ‖tanhArch.b_coh‖ ≤
              ∑ B : Ω, p B *
                inner ℝ (tanhArch.w_unit j (vanillaCESGDStep tanhSetting B θ_t) -
                  tanhArch.w_unit j θ_t) u_phase0 ∧
            tanhWitnessA4.ξ_bar <
              tanhWitnessA3.γ_target * tanhWitnessA4.a_min * ‖tanhArch.b_coh‖) ∧
        (∀ s : Fin 1, InActiveCorridor tanhSetting tanhArch tanhWitnessA1 s θ_t)) :=
  vanilla_coherent_fitting_unified_stochastic_trajectory
    tanhSetting tanhTheta0 tanhArch
    tanhWitnessA2 tanhWitnessA1 tanhWitnessA3 tanhWitnessA4
    Nat.zero_lt_one (fun _ _ h => h)

end
end
end Paper.CoherentFitting
