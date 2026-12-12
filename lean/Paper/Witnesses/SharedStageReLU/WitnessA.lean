module

public import Paper.Witnesses.SharedStageReLU.Validate.StandingInstantiation
public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageRatchet
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.WitnessA — Equal-Amplitude 8-Class Shared-Hidden-Layer Witness A

Layer-4 formalization of **Witness A** (`witnessAParams`):
`k_half = 2` (`C = 8`, `k_sib = 4`), equal coarse/fine prototype amplitude `α = 1`,
`D = 2^16`, `s_rep = 2^13`, `q_rep = s_rep^2 = 2^26`, `q_clean = 2^25`, `m_b = 2^26`,
`A0_t = 4 * D * s_rep`, `B0_t = 3 * D * s_rep`, `η = 2^(-2) / D^2`,
`σ_w = 2^(-13) / (D * s_rep)`, `ε_span = σ_w / 2^36`, `ε_cl = 2^(-24) / s_rep`, `r_id = 1 / 16`.

Establishes `SharedStageValid witnessAParams`, `LinearIndependent ℝ`, `FullRankFirstLayer`,
`(A1)–(A4)`, `NonDegenerateWitnessGate_v2`, AND the concrete single-trajectory 6-step
stochastic Stage Ratchet & Non-Memorization theorem `witnessA_two_stage_ratchet_prob`
with probability `≥ 1 - sharedRatchetFailureTail ≥ 89 / 100`.
-/

namespace Paper.Witnesses.SharedStageReLU

open Paper.Vanilla Paper.Ch5 Paper.CoherentFitting Paper.Witnesses.Common
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete **Witness A** parameter bundle (`C = 8`, equal amplitude `α = 1`). -/
def witnessAParams : SharedTwoStageParams where
  k_half := 2
  q_clean := 2 ^ 25
  q_rep := (2 ^ 13) ^ 2
  m_b := 2 ^ 26
  hk_half := by omega
  hq_clean := by norm_num
  hq_rep := by norm_num
  hm_b := by norm_num
  hwidth_cover := by norm_num
  α := 1
  A0_t := 4 * (2 ^ 16 : ℝ) * (2 ^ 13 : ℝ)
  B0_t := 3 * (2 ^ 16 : ℝ) * (2 ^ 13 : ℝ)
  σ_w := (2 : ℝ) ^ (-13 : ℤ) / ((2 ^ 16 : ℝ) * (2 ^ 13 : ℝ))
  ε_span := ((2 : ℝ) ^ (-13 : ℤ) / ((2 ^ 16 : ℝ) * (2 ^ 13 : ℝ))) / (2 ^ 36 : ℝ)
  ε_cl := (2 : ℝ) ^ (-24 : ℤ) / (2 ^ 13 : ℝ)
  r_id := 1 / 16
  η := (2 : ℝ) ^ (-2 : ℤ) / ((2 ^ 16 : ℝ) ^ 2)

/-- `SharedStageValid witnessAParams` holds by exact rational/integer arithmetic. -/
theorem witnessA_valid : SharedStageValid witnessAParams where
  hα0 := by dsimp [witnessAParams]; norm_num
  hα1 := by dsimp [witnessAParams]; norm_num
  hα_sib := by dsimp [witnessAParams, SharedTwoStageParams.k_sib]; norm_num
  hε0 := by dsimp [witnessAParams]; norm_num
  hε1 := by dsimp [witnessAParams]; norm_num
  hr0 := by dsimp [witnessAParams]; norm_num
  hr1 := by dsimp [witnessAParams]; norm_num
  hσ_pos := by dsimp [witnessAParams]; norm_num
  hspan_pos := by dsimp [witnessAParams]; norm_num
  hspan_le := by dsimp [witnessAParams]; norm_num
  hm_σ := by dsimp [witnessAParams, SharedTwoStageParams.m, SharedTwoStageParams.C]; norm_num
  hA0_pos := by dsimp [witnessAParams]; norm_num
  hB0_nn := by dsimp [witnessAParams]; norm_num
  hB0_le := by dsimp [witnessAParams]; norm_num
  hspan_A0 := by dsimp [witnessAParams]; norm_num
  hκ_small := by dsimp [witnessAParams, SharedTwoStageParams.k_sib]; norm_num
  hη_pos := by dsimp [witnessAParams]; norm_num
  hη_lt := by dsimp [witnessAParams]; norm_num
  hq_clean_large := by dsimp [witnessAParams]; norm_num
  hm_b_large := by dsimp [witnessAParams]; norm_num
  hm_b_le := by dsimp [witnessAParams, SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; norm_num

def witnessA_arch : VanillaStageArchitecture witnessAParams.setting 2 :=
  sharedStageArch witnessAParams witnessA_valid

def witnessA_A2 : StandingAssumption2_DistinctMiniBatch witnessAParams.setting witnessA_arch :=
  sharedStandingA2 witnessAParams witnessA_valid

def witnessA_A1 : StandingAssumption1_StepSize witnessAParams.setting witnessA_arch witnessA_A2 :=
  sharedStandingA1 witnessAParams witnessA_valid

def witnessA_A3 :
    StandingAssumption3_SmallFullRankInit witnessAParams.setting witnessA_arch witnessA_A1
      witnessAParams.initParams :=
  sharedStandingA3 witnessAParams witnessA_valid

def witnessA_A4 :
    StandingAssumption4_DataLaplacian witnessAParams.setting witnessA_arch witnessA_A1 witnessA_A3 :=
  sharedStandingA4 witnessAParams witnessA_valid

/-- Fixed-point (`S = 2^48`) integer trajectory configuration for **Witness A** (`T0 = 1, N_tot = 6`). -/
def witnessARatchetCfg : RatchetIntConfig :=
  { k_half := 2, alpha_num := 1, alpha_den := 1, A0_b := 4, B0_b := 3,
    eps_B_I := 2 ^ 36, N_tot := 6, T0 := 1,
    eta_sh := 2, c0_sh := 13, pool_gap_I := 262145,
    noisy_pad_I := 1879048193, err_no_I := 88080385 }

lemma witnessA_config_match :
    SharedRatchetConfigMatch witnessAParams ((2 ^ 16 : ℝ) * (2 ^ 13 : ℝ))
      ((2 : ℝ) ^ (-12 : ℤ)) ((2 : ℝ) ^ (-18 : ℤ)) witnessARatchetCfg where
  hk_half := rfl
  hc0_sh := by decide
  hscale_pos := by norm_num
  hα := by dsimp [witnessAParams, witnessARatchetCfg]; norm_num
  hA0 := by dsimp [witnessAParams, witnessARatchetCfg]; norm_num
  hB0 := by dsimp [witnessAParams, witnessARatchetCfg]; norm_num
  hσ := rfl
  hη_scale := by dsimp [witnessAParams, witnessARatchetCfg]; norm_num
  hη_pos := by dsimp [witnessAParams]; norm_num
  hη_bd := by dsimp [witnessAParams, witnessARatchetCfg]; norm_num
  hsp_nn := by dsimp [witnessAParams]; norm_num
  hsp_bd := by dsimp [witnessAParams, ratchetScaleR]; norm_num
  hε0 := by dsimp [witnessAParams]; norm_num
  hε1 := by dsimp [witnessAParams]; norm_num
  hr0 := by dsimp [witnessAParams]; norm_num
  hr1 := by dsimp [witnessAParams]; norm_num
  hεB := by norm_num
  hεB_var := by dsimp [witnessAParams, sharedClassVarCap, SharedTwoStageParams.C]; norm_num
  hδ_no := by norm_num
  hcross_gap := by
    dsimp [witnessAParams]
    rw [max_eq_right (by norm_num)]
    norm_num
  hcl_lo := by
    rw [show witnessARatchetCfg.cleanLoI = 35115652349951 by decide]
    dsimp [witnessAParams, ratchetScaleR, ratchetCleanFracLo, SharedTwoStageParams.n,
      SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    norm_num
  hcl_hi := by
    rw [show witnessARatchetCfg.cleanHiI = 35253091565568 by decide]
    dsimp [witnessAParams, ratchetScaleR, ratchetCleanFracHi, SharedTwoStageParams.n,
      SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    norm_num
  herr_pre := by
    dsimp [witnessAParams, witnessARatchetCfg, ratchetScaleR, ratchetErrPreClean, ratchetStepIdClean,
      ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0, ratchetCleanFracHi,
      SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    rw [max_eq_left (by norm_num)]
    norm_num
  herr_no := by
    dsimp [witnessAParams, witnessARatchetCfg, ratchetScaleR, ratchetStepIdNoisy,
      ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0, ratchetNoisyFracHi]
    norm_num
  herr_W1 := by
    dsimp [witnessAParams, witnessARatchetCfg, ratchetScaleR, ratchetATight, ratchetWTight,
      ratchetW0, ratchetA0, SharedTwoStageParams.m, SharedTwoStageParams.C]
    norm_num
  herr_da := by
    dsimp [witnessAParams, witnessARatchetCfg, ratchetScaleR, ratchetATight, ratchetWTight,
      ratchetW0, ratchetA0]
    norm_num
  hnoisy_wc := by
    dsimp [witnessAParams, witnessARatchetCfg, ratchetScaleR, ratchetNoisyFracHi, ratchetAEff,
      ratchetATight, ratchetWTight, ratchetW0, ratchetA0]
    norm_num

lemma witnessA_verify_true : ratchetVerifyAll witnessARatchetCfg = true := by decide

/-- Closed-form concentration lower bound `89 / 100 ≤ 1 - sharedRatchetFailureTail`
for `N_tot = 6`, `C = 8`, `m_b = 2^26`, `ε_B = 2^(-12)`, `δ_no = 2^(-18)`. -/
theorem witnessA_prob_ge_89_div_100 :
    (89 / 100 : ℝ) ≤
      1 - sharedRatchetFailureTail witnessAParams 6 ((2 : ℝ) ^ (-12 : ℤ)) ((2 : ℝ) ^ (-18 : ℤ)) := by
  have htail := sharedRatchetFailureTail_le witnessAParams 6
    (ε_B := (2 : ℝ) ^ (-12 : ℤ)) (δ_no := (2 : ℝ) ^ (-18 : ℤ))
    (by dsimp [witnessAParams, SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; norm_num)
  have hno_base : (16 : ℝ) ≤
      1 + ((witnessAParams.m_b : ℝ) * ((2 : ℝ) ^ (-18 : ℤ) - 4 * (witnessAParams.n : ℝ)⁻¹)) / 16 := by
    dsimp [witnessAParams, SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    norm_num
  have hno_inv : (((1 + ((witnessAParams.m_b : ℝ) * ((2 : ℝ) ^ (-18 : ℤ) - 4 * (witnessAParams.n : ℝ)⁻¹)) / 16) ^ 16)⁻¹) ≤
      ((16 : ℝ) ^ 16)⁻¹ :=
    inv_anti₀ (by positivity) (pow_le_pow_left₀ (by norm_num) hno_base 16)
  have hcl_val : 2 * (6 : ℝ) * (witnessAParams.C : ℝ) *
        ((1 + ((witnessAParams.m_b : ℝ) * ((2 : ℝ) ^ (-12 : ℤ)) ^ 2 / (3 * sharedClassVarCap witnessAParams)) / 16) ^ 16)⁻¹ +
      (6 : ℝ) * ((16 : ℝ) ^ 16)⁻¹ ≤ (11 / 100 : ℝ) := by
    dsimp [witnessAParams, sharedClassVarCap, SharedTwoStageParams.C]
    norm_num
  linarith

/-- **Single-Trajectory 6-Step Stage Ratchet & Non-Memorization for Witness A**:
With probability at least `1 - sharedRatchetFailureTail ≥ 89 / 100` over `6` i.i.d. mini-batches,
the single finite-step CE-SGD trajectory from `witnessAParams.initParams` hits coarse margin `≥ 1`
with fine margin `< 1` at `T₀ = 1`, retains coarse margin `≥ 1` across `1 ≤ t ≤ 6`, reaches
fine margin `≥ 1` at `t = 6`, and keeps `noisyMaxMargin < 0` for all `0 ≤ t ≤ 6`. -/
theorem witnessA_two_stage_ratchet_prob :
    let ε_B : ℝ := (2 : ℝ) ^ (-12 : ℤ)
    let δ_no : ℝ := (2 : ℝ) ^ (-18 : ℤ)
    (89 / 100 : ℝ) ≤ 1 - sharedRatchetFailureTail witnessAParams 6 ε_B δ_no ∧
    1 - sharedRatchetFailureTail witnessAParams 6 ε_B δ_no ≤
      ∑ ω ∈ sharedGoodBatches witnessAParams 6 ε_B δ_no,
        prodProb (finitePoolBatchProb witnessAParams.n witnessAParams.m_b) 6 ω ∧
    (∀ ω ∈ sharedGoodBatches witnessAParams 6 ε_B δ_no,
      let traj := fun (t : ℕ) (ht : t ≤ 6) =>
        prefixStochTraj (vanillaStochStep witnessAParams.setting) witnessAParams.initParams ω t ht
      (1 ≤ witnessAParams.cleanCoarseMargin (traj 1 (by decide)) ∧
       witnessAParams.cleanFineMargin (traj 1 (by decide)) < 1) ∧
      (∀ (t : ℕ) (ht : t ≤ 6), 1 ≤ t → 1 ≤ witnessAParams.cleanCoarseMargin (traj t ht)) ∧
      1 ≤ witnessAParams.cleanFineMargin (traj 6 le_rfl) ∧
      (∀ (t : ℕ) (ht : t ≤ 6), witnessAParams.noisyMaxMargin (traj t ht) < 0)) := by
  have hmain := shared_two_stage_ratchet_trajectory_prob witnessAParams
    ((2 ^ 16 : ℝ) * (2 ^ 13 : ℝ)) ((2 : ℝ) ^ (-12 : ℤ)) ((2 : ℝ) ^ (-18 : ℤ)) witnessARatchetCfg
    witnessA_config_match witnessA_verify_true
  dsimp only [witnessARatchetCfg] at hmain
  exact ⟨witnessA_prob_ge_89_div_100, hmain.1, hmain.2⟩

/-- **Unified Witness A Summary Theorem**:
Establishes `LinearIndependent ℝ` of all `n` input vectors, `FullRankFirstLayer`, `(A1)–(A4)`,
`NonDegenerateWitnessGate_v2`, positive-measure corridor box, and `≥ 89 / 100` concentration. -/
theorem witnessA_all_conditions :
    LinearIndependent ℝ (fun i : Fin witnessAParams.n => WithLp.toLp 2 (witnessAParams.datasetX i)) ∧
    FullRankFirstLayer witnessAParams.setting witnessAParams.initParams ∧
    NonDegenerateWitnessGate_v2 2 witnessAParams.C witnessAParams.n witnessAParams.m_b
      (fun s => witnessA_arch.stageMarginObs s witnessAParams.initParams)
      ((witnessAParams.q_clean : ℝ) / (witnessAParams.n : ℝ))
      ((2 : ℝ) / (witnessAParams.n : ℝ))
      witnessA_arch.γ₀
      (witnessAParams.ε_span / 4) ∧
    (∀ θ : VanillaParams witnessAParams.setting.model,
      ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessAParams.initParams‖ ≤
        witnessAParams.ε_span / 4 →
      witnessA_arch.InAllCorridors θ ∧
      (∀ s : Fin 2, 0 < witnessA_arch.s_pos_of s θ) ∧
      (∀ s : Fin 2, witnessA_arch.stageMarginObs s θ < witnessA_arch.γ₀)) ∧
    (89 / 100 : ℝ) ≤ 1 - sharedRatchetFailureTail witnessAParams 6 ((2 : ℝ) ^ (-12 : ℤ)) ((2 : ℝ) ^ (-18 : ℤ)) :=
  ⟨sharedDatasetX_linearIndependent witnessAParams witnessA_valid.hε0 witnessA_valid.hr0,
   shared_fullRankFirstLayer witnessAParams witnessA_valid,
   sharedNonDegenerateGateV2 witnessAParams witnessA_valid,
   fun _ hθ => sharedOpenBox_in_corridor witnessAParams witnessA_valid hθ,
   witnessA_prob_ge_89_div_100⟩

end
end
end Paper.Witnesses.SharedStageReLU
