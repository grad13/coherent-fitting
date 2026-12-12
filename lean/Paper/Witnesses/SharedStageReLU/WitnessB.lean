module

public import Paper.Witnesses.SharedStageReLU.Validate.StandingInstantiation
public import Paper.Derived.DinhLayerwiseConjugacy
public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageRatchet
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.WitnessB — Non-Small-Norm + Dinh-Conjugate 4-Class Witness B

Layer-4 formalization of **Witness B** (`witnessBParams`):
`k_half = 1` (`C = 4`, `k_sib = 2`), `α = 1 / 2`, `D = 2^16`, `s_rep = 2^12`,
`q_rep = s_rep^2 = 2^24`, `q_clean = 2^22`, `m_b = 2^22`, `A0_t = 6 * D * s_rep`,
`B0_t = 6 * D * s_rep`, `η = 2^(-3) / D^2`, `σ_w = 2^(-13) / (D * s_rep)`,
`ε_span = σ_w / 2^36`, `ε_cl = 2^(-24) / s_rep`, `r_id = 1 / 16`.

Establishes `1 < 2048 ≤ ‖vanillaParamsToEuclid witnessBParams.initParams‖` (non-small-norm
readout regime with `κ₀ ≤ 1 / 10 < 1`), `LinearIndependent ℝ`, `FullRankFirstLayer`,
`(A1)–(A4)`, `NonDegenerateWitnessGate_v2`, the concrete single-trajectory 3-step
stochastic Stage Ratchet & Non-Memorization theorem `witnessB_two_stage_ratchet_prob`,
AND arbitrary positive Dinh layerwise rescaling conjugacy (`dinhRescale_vanillaCESGDTraj_conj`).
-/

namespace Paper.Witnesses.SharedStageReLU

open Paper.Vanilla Paper.Ch5 Paper.CoherentFitting Paper.Witnesses.Common
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete **Witness B** parameter bundle (`C = 4`, `α = 1/2`, non-small norm `‖θ₀‖ ≥ 2048`). -/
def witnessBParams : SharedTwoStageParams where
  k_half := 1
  q_clean := 2 ^ 22
  q_rep := (2 ^ 12) ^ 2
  m_b := 2 ^ 22
  hk_half := by omega
  hq_clean := by norm_num
  hq_rep := by norm_num
  hm_b := by norm_num
  hwidth_cover := by norm_num
  α := 1 / 2
  A0_t := 6 * (2 ^ 16 : ℝ) * (2 ^ 12 : ℝ)
  B0_t := 6 * (2 ^ 16 : ℝ) * (2 ^ 12 : ℝ)
  σ_w := (2 : ℝ) ^ (-13 : ℤ) / ((2 ^ 16 : ℝ) * (2 ^ 12 : ℝ))
  ε_span := ((2 : ℝ) ^ (-13 : ℤ) / ((2 ^ 16 : ℝ) * (2 ^ 12 : ℝ))) / (2 ^ 36 : ℝ)
  ε_cl := (2 : ℝ) ^ (-24 : ℤ) / (2 ^ 12 : ℝ)
  r_id := 1 / 16
  η := (2 : ℝ) ^ (-3 : ℤ) / ((2 ^ 16 : ℝ) ^ 2)

/-- `SharedStageValid witnessBParams` holds by exact rational/integer arithmetic. -/
theorem witnessB_valid : SharedStageValid witnessBParams where
  hα0 := by dsimp [witnessBParams]; norm_num
  hα1 := by dsimp [witnessBParams]; norm_num
  hα_sib := by dsimp [witnessBParams, SharedTwoStageParams.k_sib]; norm_num
  hε0 := by dsimp [witnessBParams]; norm_num
  hε1 := by dsimp [witnessBParams]; norm_num
  hr0 := by dsimp [witnessBParams]; norm_num
  hr1 := by dsimp [witnessBParams]; norm_num
  hσ_pos := by dsimp [witnessBParams]; norm_num
  hspan_pos := by dsimp [witnessBParams]; norm_num
  hspan_le := by dsimp [witnessBParams]; norm_num
  hm_σ := by dsimp [witnessBParams, SharedTwoStageParams.m, SharedTwoStageParams.C]; norm_num
  hA0_pos := by dsimp [witnessBParams]; norm_num
  hB0_nn := by dsimp [witnessBParams]; norm_num
  hB0_le := by dsimp [witnessBParams]; norm_num
  hspan_A0 := by dsimp [witnessBParams]; norm_num
  hκ_small := by dsimp [witnessBParams, SharedTwoStageParams.k_sib]; norm_num
  hη_pos := by dsimp [witnessBParams]; norm_num
  hη_lt := by dsimp [witnessBParams]; norm_num
  hq_clean_large := by dsimp [witnessBParams]; norm_num
  hm_b_large := by dsimp [witnessBParams]; norm_num
  hm_b_le := by dsimp [witnessBParams, SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; norm_num

def witnessB_arch : VanillaStageArchitecture witnessBParams.setting 2 :=
  sharedStageArch witnessBParams witnessB_valid

def witnessB_A2 : StandingAssumption2_DistinctMiniBatch witnessBParams.setting witnessB_arch :=
  sharedStandingA2 witnessBParams witnessB_valid

def witnessB_A1 : StandingAssumption1_StepSize witnessBParams.setting witnessB_arch witnessB_A2 :=
  sharedStandingA1 witnessBParams witnessB_valid

def witnessB_A3 :
    StandingAssumption3_SmallFullRankInit witnessBParams.setting witnessB_arch witnessB_A1
      witnessBParams.initParams :=
  sharedStandingA3 witnessBParams witnessB_valid

def witnessB_A4 :
    StandingAssumption4_DataLaplacian witnessBParams.setting witnessB_arch witnessB_A1 witnessB_A3 :=
  sharedStandingA4 witnessBParams witnessB_valid

/-- **Non-small-norm separation**: `1 < 2048 ≤ ‖vanillaParamsToEuclid witnessBParams.initParams‖`
while `κ₀ ≤ 1 / 10 < 1 = γ₀` (`witnessB_A3.κ₀`). -/
theorem witnessB_non_small_norm :
    (1 : ℝ) < ‖vanillaParamsToEuclid witnessBParams.initParams‖ ∧
    (2048 : ℝ) ≤ ‖vanillaParamsToEuclid witnessBParams.initParams‖ := by
  let c0 : Fin witnessBParams.C := ⟨0, witnessBParams.hC_pos⟩
  let S_rep : Finset (Fin witnessBParams.m) := Finset.univ.filter fun j : Fin witnessBParams.m => j.val < witnessBParams.q_rep
  have hS_card : S_rep.card = witnessBParams.q_rep := (Finset.card_bij
    (t := (Finset.univ : Finset (Fin witnessBParams.q_rep)))
    (fun j hj => ⟨j.val, (Finset.mem_filter.mp hj).2⟩)
    (fun _ _ => Finset.mem_univ _)
    (fun _ _ _ _ h => Fin.ext (Fin.mk.inj h))
    fun r _ => ⟨⟨r.val, Nat.lt_of_lt_of_le r.isLt
      (by dsimp [witnessBParams, SharedTwoStageParams.m, SharedTwoStageParams.C]; norm_num)⟩,
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩, rfl⟩).trans (by simp)
  have hval : ∀ j ∈ S_rep, (witnessBParams.initParams 1).W c0 j =
      (witnessBParams.A0_t + witnessBParams.B0_t) / (witnessBParams.q_rep : ℝ) := fun j hj => by
    have hlt := (Finset.mem_filter.mp hj).2
    have huc : witnessBParams.unitClass j = c0 :=
      Fin.ext (by simp [SharedTwoStageParams.unitClass, c0, Nat.div_eq_of_lt hlt])
    rw [initParams_W1_at]; unfold SharedTwoStageParams.initW1Entry
    rw [huc, ite_eq_left Iff.rfl, ite_eq_left rfl]; ring
  have hsq : (2048 : ℝ) ^ 2 ≤ ‖vanillaParamsToEuclid witnessBParams.initParams‖ ^ 2 := by
    rw [euclidSpace_norm_sq_eq_sum]
    let emb : Fin witnessBParams.m ↪ VanillaParamIdx witnessBParams.setting.model :=
      ⟨fun j => ⟨1, Sum.inl (c0, j)⟩,
       fun _ _ h => (Prod.ext_iff.mp (Sum.inl.inj (eq_of_heq (Sigma.mk.inj h).2))).2⟩
    have heq_sub : ∑ j ∈ S_rep, ((witnessBParams.initParams 1).W c0 j) ^ 2 =
        ∑ idx ∈ S_rep.image emb, (vanillaParamsToEuclid witnessBParams.initParams idx) ^ 2 := by
      rw [Finset.sum_image fun _ _ _ _ h => emb.injective h]
      exact Finset.sum_congr rfl fun _ _ => rfl
    have hsub : ∑ j ∈ S_rep, ((witnessBParams.initParams 1).W c0 j) ^ 2 ≤
        ∑ idx : VanillaParamIdx witnessBParams.setting.model,
          (vanillaParamsToEuclid witnessBParams.initParams idx) ^ 2 :=
      heq_sub.trans_le (Finset.sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _)
    have heq : ∑ j ∈ S_rep, ((witnessBParams.initParams 1).W c0 j) ^ 2 = ((12 * 2 ^ 16 : ℝ)) ^ 2 := by
      rw [Finset.sum_congr rfl fun j hj => by rw [hval j hj], Finset.sum_const, hS_card, nsmul_eq_mul]
      dsimp [witnessBParams]; norm_num
    have hge : (2048 : ℝ) ^ 2 ≤ ((12 * 2 ^ 16 : ℝ)) ^ 2 := by norm_num
    linarith
  have h2048 : (2048 : ℝ) ≤ ‖vanillaParamsToEuclid witnessBParams.initParams‖ :=
    le_of_sq_le_sq hsq (norm_nonneg _)
  exact ⟨by linarith, h2048⟩

/-- Fixed-point (`S = 2^48`) integer trajectory configuration for **Witness B** (`T0 = 1, N_tot = 3`). -/
def witnessBRatchetCfg : RatchetIntConfig :=
  { k_half := 1, alpha_num := 1, alpha_den := 2, A0_b := 6, B0_b := 6,
    eps_B_I := 2 ^ 38, N_tot := 3, T0 := 1,
    eta_sh := 3, c0_sh := 13, pool_gap_I := 8388609,
    noisy_pad_I := 6442450945, err_no_I := 150994945 }

lemma witnessB_config_match :
    SharedRatchetConfigMatch witnessBParams ((2 ^ 16 : ℝ) * (2 ^ 12 : ℝ))
      ((2 : ℝ) ^ (-10 : ℤ)) ((2 : ℝ) ^ (-16 : ℤ)) witnessBRatchetCfg where
  hk_half := rfl
  hc0_sh := by decide
  hscale_pos := by norm_num
  hα := by dsimp [witnessBParams, witnessBRatchetCfg]; norm_num
  hA0 := by dsimp [witnessBParams, witnessBRatchetCfg]; norm_num
  hB0 := by dsimp [witnessBParams, witnessBRatchetCfg]; norm_num
  hσ := rfl
  hη_scale := by dsimp [witnessBParams, witnessBRatchetCfg]; norm_num
  hη_pos := by dsimp [witnessBParams]; norm_num
  hη_bd := by dsimp [witnessBParams, witnessBRatchetCfg]; norm_num
  hsp_nn := by dsimp [witnessBParams]; norm_num
  hsp_bd := by dsimp [witnessBParams, ratchetScaleR]; norm_num
  hε0 := by dsimp [witnessBParams]; norm_num
  hε1 := by dsimp [witnessBParams]; norm_num
  hr0 := by dsimp [witnessBParams]; norm_num
  hr1 := by dsimp [witnessBParams]; norm_num
  hεB := by norm_num
  hεB_var := by dsimp [witnessBParams, sharedClassVarCap, SharedTwoStageParams.C]; norm_num
  hδ_no := by norm_num
  hcross_gap := by
    dsimp [witnessBParams]
    rw [max_eq_right (by norm_num)]
    norm_num
  hcl_lo := by
    rw [show witnessBRatchetCfg.cleanLoI = 70093857882111 by decide]
    dsimp [witnessBParams, ratchetScaleR, ratchetCleanFracLo, SharedTwoStageParams.n,
      SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    norm_num
  hcl_hi := by
    rw [show witnessBRatchetCfg.cleanHiI = 70643622084608 by decide]
    dsimp [witnessBParams, ratchetScaleR, ratchetCleanFracHi, SharedTwoStageParams.n,
      SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    norm_num
  herr_pre := by
    dsimp [witnessBParams, witnessBRatchetCfg, ratchetScaleR, ratchetErrPreClean, ratchetStepIdClean,
      ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0, ratchetCleanFracHi,
      SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    rw [max_eq_left (by norm_num)]
    norm_num
  herr_no := by
    dsimp [witnessBParams, witnessBRatchetCfg, ratchetScaleR, ratchetStepIdNoisy,
      ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0, ratchetNoisyFracHi]
    norm_num
  herr_W1 := by
    dsimp [witnessBParams, witnessBRatchetCfg, ratchetScaleR, ratchetATight, ratchetWTight,
      ratchetW0, ratchetA0, SharedTwoStageParams.m, SharedTwoStageParams.C]
    norm_num
  herr_da := by
    dsimp [witnessBParams, witnessBRatchetCfg, ratchetScaleR, ratchetATight, ratchetWTight,
      ratchetW0, ratchetA0]
    norm_num
  hnoisy_wc := by
    dsimp [witnessBParams, witnessBRatchetCfg, ratchetScaleR, ratchetNoisyFracHi, ratchetAEff,
      ratchetATight, ratchetWTight, ratchetW0, ratchetA0]
    norm_num

lemma witnessB_verify_true : ratchetVerifyAll witnessBRatchetCfg = true := by decide

/-- Closed-form concentration lower bound `89 / 100 ≤ 1 - sharedRatchetFailureTail`
(`N_tot = 3`, `C = 4`, `m_b = 2^22`, `ε_B = 2^(-10)`, `δ_no = 2^(-16)`). -/
theorem witnessB_prob_ge_89_div_100 :
    (89 / 100 : ℝ) ≤
      1 - sharedRatchetFailureTail witnessBParams 3 ((2 : ℝ) ^ (-10 : ℤ)) ((2 : ℝ) ^ (-16 : ℤ)) := by
  have htail := sharedRatchetFailureTail_le witnessBParams 3
    (ε_B := (2 : ℝ) ^ (-10 : ℤ)) (δ_no := (2 : ℝ) ^ (-16 : ℤ))
    (by dsimp [witnessBParams, SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; norm_num)
  have hno_base : (4 : ℝ) ≤
      1 + ((witnessBParams.m_b : ℝ) * ((2 : ℝ) ^ (-16 : ℤ) - 4 * (witnessBParams.n : ℝ)⁻¹)) / 16 := by
    dsimp [witnessBParams, SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]
    norm_num
  have hno_inv : (((1 + ((witnessBParams.m_b : ℝ) * ((2 : ℝ) ^ (-16 : ℤ) - 4 * (witnessBParams.n : ℝ)⁻¹)) / 16) ^ 16)⁻¹) ≤
      ((4 : ℝ) ^ 16)⁻¹ :=
    inv_anti₀ (by positivity) (pow_le_pow_left₀ (by norm_num) hno_base 16)
  have hcl_val : 2 * (3 : ℝ) * (witnessBParams.C : ℝ) *
        ((1 + ((witnessBParams.m_b : ℝ) * ((2 : ℝ) ^ (-10 : ℤ)) ^ 2 / (3 * sharedClassVarCap witnessBParams)) / 16) ^ 16)⁻¹ +
      (3 : ℝ) * ((4 : ℝ) ^ 16)⁻¹ ≤ (11 / 100 : ℝ) := by
    dsimp [witnessBParams, sharedClassVarCap, SharedTwoStageParams.C]
    norm_num
  linarith

/-- **Single-Trajectory 3-Step Stage Ratchet & Non-Memorization for Witness B (`‖θ₀‖ ≥ 2048 > 1`)**:
With probability at least `1 - sharedRatchetFailureTail ≥ 89 / 100`, the single finite-step
CE-SGD trajectory from `witnessBParams.initParams` (`‖θ₀‖₂ ≥ 2048 > 1`) hits coarse margin `≥ 1`
with fine margin `< 1` at `T₀ = 1`, retains coarse margin `≥ 1` across `1 ≤ t ≤ 3`, reaches
fine margin `≥ 1` at `t = 3`, and keeps `noisyMaxMargin < 0` for all `0 ≤ t ≤ 3`. -/
theorem witnessB_two_stage_ratchet_prob :
    let ε_B : ℝ := (2 : ℝ) ^ (-10 : ℤ)
    let δ_no : ℝ := (2 : ℝ) ^ (-16 : ℤ)
    (1 : ℝ) < ‖vanillaParamsToEuclid witnessBParams.initParams‖ ∧
    (89 / 100 : ℝ) ≤ 1 - sharedRatchetFailureTail witnessBParams 3 ε_B δ_no ∧
    1 - sharedRatchetFailureTail witnessBParams 3 ε_B δ_no ≤
      ∑ ω ∈ sharedGoodBatches witnessBParams 3 ε_B δ_no,
        prodProb (finitePoolBatchProb witnessBParams.n witnessBParams.m_b) 3 ω ∧
    (∀ ω ∈ sharedGoodBatches witnessBParams 3 ε_B δ_no,
      let traj := fun (t : ℕ) (ht : t ≤ 3) =>
        prefixStochTraj (vanillaStochStep witnessBParams.setting) witnessBParams.initParams ω t ht
      (1 ≤ witnessBParams.cleanCoarseMargin (traj 1 (by decide)) ∧
       witnessBParams.cleanFineMargin (traj 1 (by decide)) < 1) ∧
      (∀ (t : ℕ) (ht : t ≤ 3), 1 ≤ t → 1 ≤ witnessBParams.cleanCoarseMargin (traj t ht)) ∧
      1 ≤ witnessBParams.cleanFineMargin (traj 3 le_rfl) ∧
      (∀ (t : ℕ) (ht : t ≤ 3), witnessBParams.noisyMaxMargin (traj t ht) < 0)) := by
  have hmain := shared_two_stage_ratchet_trajectory_prob witnessBParams
    ((2 ^ 16 : ℝ) * (2 ^ 12 : ℝ)) ((2 : ℝ) ^ (-10 : ℤ)) ((2 : ℝ) ^ (-16 : ℤ)) witnessBRatchetCfg
    witnessB_config_match witnessB_verify_true
  dsimp only [witnessBRatchetCfg] at hmain
  exact ⟨witnessB_non_small_norm.1, witnessB_prob_ge_89_div_100, hmain.1, hmain.2⟩

/-- **Dinh Layerwise Conjugacy for Witness B**:
For every `c > 0` and every batch schedule `batches`, the `dinhRescale` trajectory from
`dinhRescale witnessBParams.modelConfig c witnessBParams.initParams` at common `η` matches
the layerwise `(η * c^2, η / c^2)` trajectory from `witnessBParams.initParams`, with identical
coarse, fine, and noisy margins at every step `t : ℕ`, while reaching arbitrarily large `‖θ₀^{(c)}‖₂`. -/
theorem witnessB_dinh_conjugacy
    (batches : ℕ → Fin witnessBParams.m_b → Fin witnessBParams.n) :
    let P_b : SharedTwoStageParams := { witnessBParams with batches := batches }
    (∀ {c : ℝ}, 0 < c → ∀ t : ℕ,
      let θ_hom := vanillaCESGDTraj P_b.setting (dinhRescale P_b.modelConfig c P_b.initParams) t
      let θ_lay := vanillaLayerwiseCESGDTraj P_b.setting (P_b.η * c ^ 2) (P_b.η / c ^ 2) P_b.initParams t
      θ_hom = dinhRescale P_b.modelConfig c θ_lay ∧
      P_b.cleanCoarseMargin θ_hom = P_b.cleanCoarseMargin θ_lay ∧
      P_b.cleanFineMargin θ_hom = P_b.cleanFineMargin θ_lay ∧
      P_b.noisyMaxMargin θ_hom = P_b.noisyMaxMargin θ_lay ∧
      (P_b.η * c ^ 2) * (P_b.η / c ^ 2) = P_b.η ^ 2) ∧
    (∀ M_norm : ℝ, ∃ c : ℝ, 0 < c ∧
      M_norm < ‖vanillaParamsToEuclid (dinhRescale P_b.modelConfig c P_b.initParams)‖) := by
  intro P_b
  refine ⟨fun {c} hc t => ?_, fun M_norm => ?_⟩
  · have hconj := dinhRescale_vanillaCESGDTraj_conj P_b.setting (by rfl : P_b.setting.model.depth = 1)
      (by rfl : P_b.setting.model.activation = .relu) (by rfl : P_b.setting.model.useBias = false)
      hc P_b.initParams t
    have hlog : ∀ x : Fin P_b.d → ℝ,
        vanillaLogits P_b.modelConfig
          (vanillaCESGDTraj P_b.setting (dinhRescale P_b.modelConfig c P_b.initParams) t) x =
        vanillaLogits P_b.modelConfig
          (vanillaLayerwiseCESGDTraj P_b.setting (P_b.η * c ^ 2) (P_b.η / c ^ 2) P_b.initParams t) x :=
      hconj.2.1
    refine ⟨hconj.1, ?_, ?_, ?_, hconj.2.2⟩
    · unfold SharedTwoStageParams.cleanCoarseMargin SharedTwoStageParams.sampleCoarseMargin; simp_rw [hlog]
    · unfold SharedTwoStageParams.cleanFineMargin SharedTwoStageParams.sampleFineMargin; simp_rw [hlog]
    · unfold SharedTwoStageParams.noisyMaxMargin SharedTwoStageParams.sampleTrueVsOtherMargin; simp_rw [hlog]
  · let c0 : Fin P_b.C := ⟨0, P_b.hC_pos⟩
    let j0 : Fin P_b.m := ⟨0, P_b.hm_pos⟩
    have huc : P_b.unitClass j0 = c0 := Fin.ext (by simp [SharedTwoStageParams.unitClass, c0, j0])
    have hw1 : (P_b.initParams 1).W c0 j0 ≠ 0 := by
      rw [initParams_W1_at]; unfold SharedTwoStageParams.initW1Entry
      rw [huc, ite_eq_left Iff.rfl, ite_eq_left rfl]
      dsimp [P_b, witnessBParams]; norm_num
    have hi : ((1 : Fin 2) : ℕ) ≠ 0 := by decide
    exact dinhRescale_euclid_norm_arbitrarily_large P_b.modelConfig P_b.initParams
      ⟨(1 : Fin 2), c0, j0, hi, hw1⟩ M_norm

/-- **Unified Witness B Summary Theorem**:
Combines `‖θ₀‖ ≥ 2048 > 1`, `LinearIndependent ℝ`, `FullRankFirstLayer`, `NonDegenerateWitnessGate_v2`,
positive-measure corridor box, and the `≥ 89 / 100` finite-sample concentration bound. -/
theorem witnessB_all_conditions :
    (1 : ℝ) < ‖vanillaParamsToEuclid witnessBParams.initParams‖ ∧
    LinearIndependent ℝ (fun i : Fin witnessBParams.n => WithLp.toLp 2 (witnessBParams.datasetX i)) ∧
    FullRankFirstLayer witnessBParams.setting witnessBParams.initParams ∧
    NonDegenerateWitnessGate_v2 2 witnessBParams.C witnessBParams.n witnessBParams.m_b
      (fun s => witnessB_arch.stageMarginObs s witnessBParams.initParams)
      ((witnessBParams.q_clean : ℝ) / (witnessBParams.n : ℝ))
      ((2 : ℝ) / (witnessBParams.n : ℝ))
      witnessB_arch.γ₀
      (witnessBParams.ε_span / 4) ∧
    (∀ θ : VanillaParams witnessBParams.setting.model,
      ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessBParams.initParams‖ ≤
        witnessBParams.ε_span / 4 →
      witnessB_arch.InAllCorridors θ ∧
      (∀ s : Fin 2, 0 < witnessB_arch.s_pos_of s θ) ∧
      (∀ s : Fin 2, witnessB_arch.stageMarginObs s θ < witnessB_arch.γ₀)) ∧
    (89 / 100 : ℝ) ≤ 1 - sharedRatchetFailureTail witnessBParams 3 ((2 : ℝ) ^ (-10 : ℤ)) ((2 : ℝ) ^ (-16 : ℤ)) :=
  ⟨witnessB_non_small_norm.1,
   sharedDatasetX_linearIndependent witnessBParams witnessB_valid.hε0 witnessB_valid.hr0,
   shared_fullRankFirstLayer witnessBParams witnessB_valid,
   sharedNonDegenerateGateV2 witnessBParams witnessB_valid,
   fun _ hθ => sharedOpenBox_in_corridor witnessBParams witnessB_valid hθ,
   witnessB_prob_ge_89_div_100⟩

end
end
end Paper.Witnesses.SharedStageReLU
