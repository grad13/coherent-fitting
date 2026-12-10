module

public import Paper.Assumptions
public import Paper.Derived.Trajectory
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5.TrajectoryUnion — Stage Hitting, Noisy Dilution & Joint Union Bound

Extracts `ch5_trajectory_hitting_dilution_and_handoff` from `Paper.Chapters.Ch5_CoherentFitting`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- Internal helper proving adapted Azuma–Hoeffding stage hitting, stochastic `1 / n_pool`
noisy-dilution tail, joint multi-stage union bound, and Pythagorean stage handoff contraction. -/
lemma ch5_trajectory_hitting_dilution_and_handoff
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hret_all : ∀ s : Fin K,
      0 ≤ A4.concreteKappaRet s ∧
      0 < A4.M_buf s - setting.opt.η * A4.concreteKappaRet s ∧
      (∀ (θ : VanillaParams setting.model)
        (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
        arch.InStageActive s θ →
        arch.InStageTube s (vanillaCESGDStep setting B θ) →
        arch.stageMarginObs s θ +
          setting.opt.η *
            (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s θ)) -
              A4.concreteKappaRet s) ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ)) ∧
      (∀ (θ_seq : ℕ → VanillaParams setting.model)
        (B_seq : ℕ → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
        (t_hit R_post : ℕ),
        (∀ t : ℕ, t_hit ≤ t → t < t_hit + R_post →
          θ_seq (t + 1) = vanillaCESGDStep setting (B_seq t) (θ_seq t)) →
        (∀ t : ℕ, t_hit ≤ t → t ≤ t_hit + R_post → arch.InStageActive s (θ_seq t)) →
        arch.γ₀ ≤ arch.stageMarginObs s (θ_seq t_hit) →
        ∀ r : ℕ, r ≤ R_post →
          A4.M_buf s - setting.opt.η * A4.concreteKappaRet s ≤
            arch.stageMarginObs s (θ_seq (t_hit + r)) ∧
          1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
            Real.exp (-(A4.M_buf s - setting.opt.η * A4.concreteKappaRet s)) ∧
          Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
            Real.exp (-(A4.M_buf s - setting.opt.η * A4.concreteKappaRet s)) ∧
          (2 / A1.η_cat) * Real.exp (A4.M_buf s - setting.opt.η * A4.concreteKappaRet s) <
            2 / (setting.opt.η *
              Paper.Math.Splitting.Multistage.ceFisherWeight
                (arch.stageMarginObs s (θ_seq (t_hit + r))))))
    (hbatch_prob_sum : ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B = 1)
    (hsnr_dir : ∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ →
      arch.stageMarginObs s θ < arch.γ₀ →
      setting.opt.η * (A4.β_s s / 2) ≤
        ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
          Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
            A4.localMarginIncrement s θ B) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    let T_mem : ℕ :=
      Nat.ceil ((arch.γ_mem - arch.m_noisy_of θ₀) / (η * A4.β_noisy))
    (∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
      let θ_start :=
        prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
      let N_s := A4.N_stage s
      let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
      let totalCard : ℝ := (((n_pool ^ m_b) ^ N_s : ℕ) : ℝ)
      let noHitEvent : Finset (Fin N_s → Ω) :=
        Finset.univ.filter (fun ω : Fin N_s → Ω =>
          ∀ (k : ℕ) (hk : k ≤ N_s),
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
      let goodEvent : Finset (Fin N_s → Ω) := Finset.univ \ noHitEvent
      ∑ ω : Fin N_s → Ω, P_N ω = 1 ∧
      A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start ∧
      0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
        A3.s_pos_of s θ_start ∧
      (noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
      (noHitEvent.card : ℝ) / totalCard ≤
        Real.exp (-((N_s : ℝ) * (η * (A4.β_s s / 4)) ^ 2 /
          (2 * (A4.stepSubGaussianRadius s) ^ 2))) ∧
      (noHitEvent.card : ℝ) / totalCard ≤ A4.δ_stage ∧
      1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
      (∀ ω ∈ goodEvent,
        (∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
          arch.γ₀ ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk)) ∧
        A4.M_buf s - η * A4.concreteKappaRet s ≤
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl) ∧
        1 - Paper.Math.Splitting.Multistage.ceProb
            (arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl)) ≤
          Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)))) ∧
    ((A4.cumSteps 0 = 0 ∧
      (∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1)) ∧
      0 < T_mem ∧
      A4.totalSteps < T_mem ∧
      (∀ (ω_ext : Fin (A4.totalSteps + 2) → Ω) (t : ℕ) (ht : t ≤ A4.totalSteps + 2) (s : Fin K),
        arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht)) ∧
      (∀ (ω : Fin A4.totalSteps → Ω) (s : Fin K) (t : ℕ) (ht : t ≤ A4.totalSteps),
        0 < (1 - η * A4.L_trans s) ^ t * A3.δ_init s ∧
        (1 - η * A4.L_trans s) ^ t * A3.δ_init s ≤
          A3.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))) ∧
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) A4.totalSteps
       let noisyFailEvent : Finset (Fin A4.totalSteps → Ω) :=
         Finset.univ.filter (fun ω : Fin A4.totalSteps → Ω =>
           ∃ (t : ℕ) (ht : t ≤ A4.totalSteps),
             arch.γ_mem ≤
               arch.m_noisy_of
                 (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
       let jointGoodEvent : Finset (Fin A4.totalSteps → Ω) :=
         Finset.univ.filter (fun ω : Fin A4.totalSteps → Ω =>
           (∀ s : Fin K,
             (∃ (t_hit : ℕ) (ht : t_hit ≤ A4.totalSteps),
               A4.cumSteps s.val ≤ t_hit ∧
               t_hit ≤ A4.cumSteps (s.val + 1) ∧
               arch.γ₀ ≤
                 arch.stageMarginObs s
                   (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
             (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ A4.totalSteps),
               A4.M_buf s - η * A4.concreteKappaRet s ≤
                 arch.stageMarginObs s
                   (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
           (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
             arch.m_noisy_of
               (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem) ∧
           (∀ (t : ℕ) (ht : t ≤ A4.totalSteps) (s : Fin K),
             arch.InStageActive s
               (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)))
       ∑ ω : Fin A4.totalSteps → Ω, P_tot ω = 1 ∧
       ∑ ω ∈ noisyFailEvent, P_tot ω ≤ A4.δ_noisy ∧
       (1 - ((K : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω) ∧
       (∀ ω ∈ jointGoodEvent, ∀ (s : Fin K) (t : ℕ),
         A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ A4.totalSteps),
         1 - Paper.Math.Splitting.Multistage.ceProb
             (arch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
           Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
         Paper.Math.Splitting.Multistage.ceFisherWeight
             (arch.stageMarginObs s
               (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
           Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
         (2 / A1.η_cat) * Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) <
           2 / (η *
             Paper.Math.Splitting.Multistage.ceFisherWeight
               (arch.stageMarginObs s
                 (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)))))) ∧
    (∀ (s : Fin K) (θ : VanillaParams setting.model),
      let θ_E := vanillaParamsToEuclid θ
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) θ_E‖ ≤ arch.δ_tube s.castSucc →
      arch.ε_split s ≤
        ‖((arch.U s.succ).starProjection θ_E : VanillaParamSpace setting.model) -
          ((arch.U s.castSucc).starProjection θ_E : VanillaParamSpace setting.model)‖ →
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.succ) θ_E‖ ^ 2 ≤
        (arch.δ_tube s.castSucc) ^ 2 - (arch.ε_split s) ^ 2 ∧
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.succ) θ_E‖ < arch.δ_tube s.succ) := by
  intro η n_pool m_b Ω T_mem
  have hη : 0 < η := A1.hη_pos
  have htrans_η : ∀ s : Fin K, η * A4.L_trans s < 1 := by
    intro s
    rcases eq_or_lt_of_le (A4.hL_trans_nn s) with hL0 | hL_pos
    · rw [← hL0, mul_zero]; norm_num
    · calc η * A4.L_trans s
          < A1.η_cat * A4.L_trans s := mul_lt_mul_of_pos_right A1.hη_lt_cat hL_pos
        _ ≤ 1 := A4.hcat_trans s
  have hret_loc : ∀ s : Fin K,
      0 ≤ A4.concreteKappaRet s ∧
      ∀ (θ : VanillaParams setting.model) (B : Ω),
        arch.InStageActive s θ →
        arch.InStageTube s (vanillaCESGDStep setting B θ) →
        arch.stageMarginObs s θ +
          η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s θ)) -
            A4.concreteKappaRet s) ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ) :=
    fun s => ⟨(hret_all s).1, (hret_all s).2.2.1⟩
  have hbuf_η : ∀ s : Fin K, η * A4.concreteKappaRet s < A4.M_buf s :=
    fun s => sub_pos.mp (hret_all s).2.1
  have hbatch_prob_nn : ∀ B : Ω, 0 ≤ Paper.Ch5.finitePoolBatchProb n_pool m_b B := by
    intro _
    dsimp [Paper.Ch5.finitePoolBatchProb]
    positivity
  obtain ⟨hcum0, hcumK, _, hcum_succ, hcum_lt, hcum_mono⟩ := cumSteps_properties A4
  have hper_stage : ∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
      let θ_start :=
        prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
      let N_s := A4.N_stage s
      let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
      let totalCard : ℝ := (((n_pool ^ m_b) ^ N_s : ℕ) : ℝ)
      let noHitEvent : Finset (Fin N_s → Ω) :=
        Finset.univ.filter (fun ω : Fin N_s → Ω =>
          ∀ (k : ℕ) (hk : k ≤ N_s),
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
      let goodEvent : Finset (Fin N_s → Ω) := Finset.univ \ noHitEvent
      ∑ ω : Fin N_s → Ω, P_N ω = 1 ∧
      A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start ∧
      0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
        A3.s_pos_of s θ_start ∧
      (noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
      (noHitEvent.card : ℝ) / totalCard ≤
        Real.exp (-((N_s : ℝ) * (η * (A4.β_s s / 4)) ^ 2 /
          (2 * (A4.stepSubGaussianRadius s) ^ 2))) ∧
      (noHitEvent.card : ℝ) / totalCard ≤ A4.δ_stage ∧
      1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
      (∀ ω ∈ goodEvent,
        (∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
          arch.γ₀ ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk)) ∧
        A4.M_buf s - η * A4.concreteKappaRet s ≤
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl) ∧
        1 - Paper.Math.Splitting.Multistage.ceProb
            (arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl)) ≤
          Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s))) :=
    stage_hitting_and_retention_of_prefix arch A1 A3 A4 htrans_η hret_loc hbuf_η
      hbatch_prob_sum hsnr_dir hcumK hcum_succ hcum_lt hcum_mono
  have hm_noisy_θ0_lt : arch.m_noisy_of θ₀ < arch.γ_mem := A3.hm_noisy0_lt
  have hG_priv_pos : 0 < arch.derivedNoisyStepLip := by
    unfold VanillaStageArchitecture.derivedNoisyStepLip
    exact lt_of_lt_of_le zero_lt_one (le_max_left _ _)
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hβ_noisy_pos : 0 < A4.β_noisy := by
    unfold StandingAssumption4_DataLaplacian.β_noisy VanillaStageArchitecture.derivedNoisyStepLip
    exact div_pos (lt_of_lt_of_le zero_lt_one (le_max_left _ _)) (Nat.cast_pos.mpr hn_pos_nat)
  have hT_mem_pos : 0 < T_mem :=
    Nat.ceil_pos.mpr
      (div_pos (sub_pos.mpr hm_noisy_θ0_lt) (mul_pos hη hβ_noisy_pos))
  have hpool_θ0 :
      (A4.totalSteps : ℝ) * (η * arch.derivedNoisyStepLip) <
        (n_pool : ℝ) * (arch.γ_mem - arch.m_noisy_of θ₀) := by
    have htot_nn : 0 ≤ (A4.totalSteps : ℝ) * (η * arch.derivedNoisyStepLip) := by
      positivity
    have h1 : (A4.totalSteps : ℝ) * (η * arch.derivedNoisyStepLip) ≤
        2 * (A4.totalSteps : ℝ) * (η * arch.derivedNoisyStepLip) := by linarith
    exact h1.trans_lt A4.hpool_capacity
  have hT_lt_Tmem : A4.totalSteps < T_mem :=
    sample_dilution_derives_T_lt_T_mem
      hη hβ_noisy_pos hG_priv_pos hm_noisy_θ0_lt
      le_rfl hpool_θ0
  let T_tot := A4.totalSteps
  let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
  have hP_tot_nn : ∀ ω : Fin T_tot → Ω, 0 ≤ P_tot ω :=
    prodProb_nonneg hbatch_prob_nn T_tot
  have hP_tot_sum : ∑ ω : Fin T_tot → Ω, P_tot ω = 1 :=
    prodProb_sum_eq_one hbatch_prob_sum T_tot
  let noisyFailEvent : Finset (Fin T_tot → Ω) :=
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      ∃ (t : ℕ) (ht : t ≤ T_tot),
        arch.γ_mem ≤ arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
  have hnoisy_tail : ∑ ω ∈ noisyFailEvent, P_tot ω ≤ A4.δ_noisy :=
    noisy_azuma_hoeffding_fail_prob_le arch A1 A3 A4
  let fail_stage : Fin K → Finset (Fin T_tot → Ω) := fun s =>
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      ∀ (k : ℕ) (hk : k ≤ A4.N_stage s),
        arch.stageMarginObs s
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω
            (A4.cumSteps s.val + k)
            (by
              have h1 : A4.cumSteps (s.val + 1) ≤ T_tot := by
                dsimp [T_tot]
                rw [← hcumK]
                exact hcum_mono (Nat.succ_le_of_lt s.isLt)
              have h2 := hcum_succ s
              omega)) < arch.γ₀)
  have hfail_stage_le : ∀ s : Fin K, ∑ ω ∈ fail_stage s, P_tot ω ≤ A4.δ_stage := by
    intro s
    exact stage_noHit_lift_prob_le arch A4 hcumK hcum_succ hcum_mono
      hbatch_prob_nn hbatch_prob_sum
      (fun s' ω_pre => by
        have hps := hper_stage s' ω_pre
        linarith [hps.2.2.2.2.1, hps.2.2.2.2.2.2.1]) s
  let jointGoodEvent : Finset (Fin T_tot → Ω) :=
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      (∀ s : Fin K,
        (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
          A4.cumSteps s.val ≤ t_hit ∧
          t_hit ≤ A4.cumSteps (s.val + 1) ∧
          arch.γ₀ ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
        (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
          A4.M_buf s - η * A4.concreteKappaRet s ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
      (∀ (t : ℕ) (ht : t ≤ T_tot),
        arch.m_noisy_of
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem) ∧
      (∀ (t : ℕ) (ht : t ≤ T_tot) (s : Fin K),
        arch.InStageActive s
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)))
  have hgood_subset :
      Finset.univ \ (noisyFailEvent ∪ Finset.univ.biUnion fail_stage) ⊆ jointGoodEvent := by
    intro ω hω
    have hnot_bad := (Finset.mem_sdiff.mp hω).2
    have hnot_noisy : ω ∉ noisyFailEvent := fun h =>
      hnot_bad (Finset.mem_union_left _ h)
    have hnot_stage : ∀ s : Fin K, ω ∉ fail_stage s := fun s hs =>
      hnot_bad (Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨s, Finset.mem_univ s, hs⟩))
    have hactive_all : ∀ (t : ℕ) (ht : t ≤ T_tot) (s : Fin K),
        arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
      intro t ht s
      exact ((prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := T_tot)
        (by omega) θ₀ (by simp) (fun _ => by simp) ω t ht).2.2 s).2
    have hnoisy_all : ∀ (t : ℕ) (ht : t ≤ T_tot),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem := by
      intro t ht
      by_contra hge
      exact hnot_noisy (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, t, ht, not_lt.mp hge⟩)
    have hstages_all : ∀ s : Fin K,
        (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
          A4.cumSteps s.val ≤ t_hit ∧
          t_hit ≤ A4.cumSteps (s.val + 1) ∧
          arch.γ₀ ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
        (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
          A4.M_buf s - η * A4.concreteKappaRet s ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) := by
      intro s
      have hTnext_le : A4.cumSteps (s.val + 1) ≤ T_tot := by
        dsimp [T_tot]
        rw [← hcumK]
        exact hcum_mono (Nat.succ_le_of_lt s.isLt)
      have hex_k : ∃ (k_hit : ℕ) (hk : k_hit ≤ A4.N_stage s),
          arch.γ₀ ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω
                (A4.cumSteps s.val + k_hit)
                (by rw [hcum_succ s] at hTnext_le; omega)) := by
        by_contra hno
        apply hnot_stage s
        refine Finset.mem_filter.mpr ⟨Finset.mem_univ ω, fun k hk => ?_⟩
        by_contra hge
        exact hno ⟨k, hk, not_lt.mp hge⟩
      rcases hex_k with ⟨k_hit, hk_hit, hhit_ge⟩
      set t_hit := A4.cumSteps s.val + k_hit
      have ht_lo : A4.cumSteps s.val ≤ t_hit := Nat.le_add_right _ _
      have ht_hi : t_hit ≤ A4.cumSteps (s.val + 1) := by rw [hcum_succ s]; omega
      have ht_tot : t_hit ≤ T_tot := le_trans ht_hi hTnext_le
      refine ⟨⟨t_hit, ht_tot, ht_lo, ht_hi, hhit_ge⟩, ?_⟩
      intro t ht_ge_end ht_tot_end
      let θ_seq : ℕ → VanillaParams setting.model := fun u =>
        if hu : u ≤ T_tot then
          prefixStochTraj (vanillaStochStep setting) θ₀ ω u hu
        else θ₀
      let B_seq : ℕ → Ω := fun u =>
        if hu : u < T_tot then ω ⟨u, hu⟩ else setting.opt.batches 0
      have hstep_seq : ∀ u : ℕ, t_hit ≤ u → u < t_hit + (T_tot - t_hit) →
          θ_seq (u + 1) = vanillaCESGDStep setting (B_seq u) (θ_seq u) := by
        intro u _ hu_lt
        have hu1_le : u + 1 ≤ T_tot := by omega
        have hu_le : u ≤ T_tot := Nat.le_of_succ_le hu1_le
        have hu_lt_T : u < T_tot := Nat.lt_of_succ_le hu1_le
        simp only [θ_seq, B_seq, hu1_le, hu_le, hu_lt_T, ↓reduceDIte]
        rfl
      have hact_seq : ∀ u : ℕ, t_hit ≤ u → u ≤ t_hit + (T_tot - t_hit) →
          arch.InStageActive s (θ_seq u) := by
        intro u _ hu_le
        have hu_T : u ≤ T_tot := by omega
        simp only [θ_seq, hu_T, ↓reduceDIte]
        exact hactive_all u hu_T s
      have hhit_seq : arch.γ₀ ≤ arch.stageMarginObs s (θ_seq t_hit) := by
        simp only [θ_seq, ht_tot, ↓reduceDIte]
        exact hhit_ge
      have hr_le : t - t_hit ≤ T_tot - t_hit := by omega
      have hret := (hret_all s).2.2.2 θ_seq B_seq t_hit (T_tot - t_hit)
        hstep_seq hact_seq hhit_seq (t - t_hit) hr_le
      have hsum_t : t_hit + (t - t_hit) = t := Nat.add_sub_of_le (le_trans ht_hi ht_ge_end)
      have hret_1 := hret.1
      rw [hsum_t] at hret_1
      simpa only [θ_seq, ht_tot_end, ↓reduceDIte] using hret_1
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hstages_all, hnoisy_all, hactive_all⟩
  have hstay_ext :
      ∀ (ω_ext : Fin (A4.totalSteps + 2) → Ω) (t : ℕ) (ht : t ≤ A4.totalSteps + 2) (s : Fin K),
        arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht) := by
    intro ω_ext t ht s
    exact ((prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := A4.totalSteps + 2)
      (by omega) θ₀ (by simp) (fun _ => by simp) ω_ext t ht).2.2 s).2
  have hseed_full :
      ∀ (ω : Fin T_tot → Ω) (s : Fin K) (t : ℕ) (ht : t ≤ T_tot),
        0 < (1 - η * A4.L_trans s) ^ t * A3.δ_init s ∧
        (1 - η * A4.L_trans s) ^ t * A3.δ_init s ≤
          A3.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
    intro ω s t ht
    have hstay_ω :=
      prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := T_tot)
        (by omega) θ₀ (by simp) (fun _ => by simp) ω
    let s_seq : ℕ → ℝ := fun u =>
      if hu : u ≤ T_tot then
        A3.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω u hu)
      else 0
    have hs0 : A3.δ_init s ≤ s_seq 0 := by
      simpa [s_seq, prefixStochTraj] using A3.hseed0 s
    have hs_step : ∀ u < t, (1 - η * A4.L_trans s) * s_seq u ≤ s_seq (u + 1) := by
      intro u hu
      have hu_T : u < T_tot := lt_of_lt_of_le hu ht
      have hu_le : u ≤ T_tot := Nat.le_of_lt hu_T
      have hu1_le : u + 1 ≤ T_tot := Nat.succ_le_of_lt hu_T
      have hact_u := ((hstay_ω u hu_le).2.2 s).2
      simp only [s_seq, hu_le, hu1_le, ↓reduceDIte]
      exact A4.hs_surv_loc s
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω u hu_le)
        (ω ⟨u, hu_T⟩) hact_u
    have hsurv :=
      Paper.Math.Splitting.Multistage.transverse_seed_survival_from_t0
        (A3.hδ_init_pos s) hs0 hη (A4.hL_trans_nn s) (htrans_η s) hs_step
    refine ⟨hsurv.1, ?_⟩
    have hle := hsurv.2
    simpa only [s_seq, ht, ↓reduceDIte] using hle
  have hunion_bound :
      1 - ((K : ℝ) * A4.δ_stage + A4.δ_noisy) ≤
        ∑ ω ∈ Finset.univ \ (noisyFailEvent ∪ Finset.univ.biUnion fail_stage), P_tot ω :=
    finite_prob_joint_union_bound P_tot hP_tot_nn hP_tot_sum
      fail_stage noisyFailEvent hfail_stage_le hnoisy_tail
  have hjoint_ge :
      1 - ((K : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω :=
    hunion_bound.trans
      (Finset.sum_le_sum_of_subset_of_nonneg hgood_subset fun ω _ _ => hP_tot_nn ω)
  have hjoint_attenuation :
      ∀ ω ∈ jointGoodEvent, ∀ (s : Fin K) (t : ℕ),
        A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
        1 - Paper.Math.Splitting.Multistage.ceProb
            (arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
          Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
        Paper.Math.Splitting.Multistage.ceFisherWeight
            (arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
          Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
        (2 / A1.η_cat) * Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) <
          2 / (η *
            Paper.Math.Splitting.Multistage.ceFisherWeight
              (arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) := by
    intro ω hω s t ht_ge_end ht_tot_end
    have hω_mem := (Finset.mem_filter.mp hω).2
    obtain ⟨⟨t_hit, ht_tot, _, ht_hi, hhit_ge⟩, _⟩ := hω_mem.1 s
    have hactive_all := hω_mem.2.2
    let θ_seq : ℕ → VanillaParams setting.model := fun u =>
      if hu : u ≤ T_tot then
        prefixStochTraj (vanillaStochStep setting) θ₀ ω u hu
      else θ₀
    let B_seq : ℕ → Ω := fun u =>
      if hu : u < T_tot then ω ⟨u, hu⟩ else setting.opt.batches 0
    have hstep_seq : ∀ u : ℕ, t_hit ≤ u → u < t_hit + (T_tot - t_hit) →
        θ_seq (u + 1) = vanillaCESGDStep setting (B_seq u) (θ_seq u) := by
      intro u _ hu_lt
      have hu1_le : u + 1 ≤ T_tot := by omega
      have hu_le : u ≤ T_tot := Nat.le_of_succ_le hu1_le
      have hu_lt_T : u < T_tot := Nat.lt_of_succ_le hu1_le
      simp only [θ_seq, B_seq, hu1_le, hu_le, hu_lt_T, ↓reduceDIte]
      rfl
    have hact_seq : ∀ u : ℕ, t_hit ≤ u → u ≤ t_hit + (T_tot - t_hit) →
        arch.InStageActive s (θ_seq u) := by
      intro u _ hu_le
      have hu_T : u ≤ T_tot := by omega
      simp only [θ_seq, hu_T, ↓reduceDIte]
      exact hactive_all u hu_T s
    have hhit_seq : arch.γ₀ ≤ arch.stageMarginObs s (θ_seq t_hit) := by
      simp only [θ_seq, ht_tot, ↓reduceDIte]
      exact hhit_ge
    have hr_le : t - t_hit ≤ T_tot - t_hit := by omega
    have hret := (hret_all s).2.2.2 θ_seq B_seq t_hit (T_tot - t_hit)
      hstep_seq hact_seq hhit_seq (t - t_hit) hr_le
    have hsum_t : t_hit + (t - t_hit) = t := Nat.add_sub_of_le (le_trans ht_hi ht_ge_end)
    simpa only [θ_seq, hsum_t, ht_tot_end, ↓reduceDIte] using hret.2
  refine ⟨hper_stage, ⟨⟨hcum0, hcum_lt, hT_mem_pos, hT_lt_Tmem, hstay_ext, hseed_full⟩,
      hP_tot_sum, hnoisy_tail, hjoint_ge, hjoint_attenuation⟩, ?_⟩
  intro s θ θ_E htube hsplit
  have hpyth :=
    pythagorean_stage_handoff_strict_contraction
      (arch.h_nested s) θ_E htube (arch.hε_split_pos s) hsplit (arch.hδ_tube_mono s)
  exact ⟨hpyth.1, hpyth.2.2⟩

end

end
end
end Paper.CoherentFitting
