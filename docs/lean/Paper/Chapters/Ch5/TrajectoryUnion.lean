module

public import Paper.Assumptions
public import Paper.Derived.Trajectory
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5.TrajectoryUnion — Stage Hitting, Noisy Dilution & 4-Term Joint Union Bound

Provides `ch5_trajectory_hitting_dilution_and_handoff` combining:
- corridor-conditioned stage hitting (`stage_noHit_inCorridor_of_prefix`, `stage_noHit_inCorridor_prob_le`);
- stochastic first-exit forward-cone bound (`corridor_exit_prob_le_delta_corridor`);
- stochastic barrier retention bound (`stage_retention_fail_prob_le`);
- stopped Azuma–Hoeffding `1 / n_pool` noisy-dilution tail (`noisy_azuma_hoeffding_fail_prob_le`);
- 4-term joint union bound `1 - (δ_corridor + K * δ_stage + ∑ s, δ_ret s + δ_noisy) ≤ P(jointGoodEvent)`;
- corridor-conditioned TubeStayInv & transverse seed survival (`globalHorizonAndSeedSurvival`);
- Pythagorean stage handoff strict contraction (`pythagoreanTubeHandoff`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

private lemma finite_prob_four_term_union_bound
    {Ω_tot : Type*} [Fintype Ω_tot] [DecidableEq Ω_tot]
    {K : ℕ} (P : Ω_tot → ℝ) (hP_nn : ∀ ω : Ω_tot, 0 ≤ P ω) (hP_sum : ∑ ω : Ω_tot, P ω = 1)
    (fail_corr : Finset Ω_tot) (fail_stage : Fin K → Finset Ω_tot)
    (fail_ret : Fin K → Finset Ω_tot) (fail_noisy : Finset Ω_tot)
    {δ_corr δ_stage δ_noisy : ℝ} {δ_ret : Fin K → ℝ}
    (h_corr : ∑ ω ∈ fail_corr, P ω ≤ δ_corr)
    (h_stage : ∀ s : Fin K, ∑ ω ∈ fail_stage s, P ω ≤ δ_stage)
    (h_ret : ∀ s : Fin K, ∑ ω ∈ fail_ret s, P ω ≤ δ_ret s)
    (h_noisy : ∑ ω ∈ fail_noisy, P ω ≤ δ_noisy) :
    1 - (δ_corr + (K : ℝ) * δ_stage + (∑ s : Fin K, δ_ret s) + δ_noisy) ≤
      ∑ ω ∈ Finset.univ \
        (fail_corr ∪ Finset.univ.biUnion fail_stage ∪ Finset.univ.biUnion fail_ret ∪ fail_noisy),
        P ω := by
  let bad := fail_corr ∪ Finset.univ.biUnion fail_stage ∪ Finset.univ.biUnion fail_ret ∪ fail_noisy
  let good := Finset.univ \ bad
  let ind : Finset Ω_tot → Ω_tot → ℝ := fun S ω => if ω ∈ S then P ω else 0
  have hind_nn : ∀ S ω, 0 ≤ ind S ω := fun S ω => by dsimp [ind]; split_ifs <;> [exact hP_nn ω; norm_num]
  have hpt : ∀ ω ∈ bad, P ω ≤ ind fail_corr ω + (∑ s : Fin K, ind (fail_stage s) ω) +
      (∑ s : Fin K, ind (fail_ret s) ω) + ind fail_noisy ω := by
    intro ω hω
    have h0c := hind_nn fail_corr ω; have h0n := hind_nn fail_noisy ω
    have h0s : 0 ≤ ∑ s : Fin K, ind (fail_stage s) ω := Finset.sum_nonneg fun s _ => hind_nn _ ω
    have h0r : 0 ≤ ∑ s : Fin K, ind (fail_ret s) ω := Finset.sum_nonneg fun s _ => hind_nn _ ω
    simp only [bad, Finset.mem_union] at hω
    rcases hω with (((h_c | h_st) | h_rt) | h_n)
    · have hc_eq : ind fail_corr ω = P ω := ite_eq_left h_c
      linarith
    · obtain ⟨s, _, hωs⟩ := Finset.mem_biUnion.mp h_st
      have hs : P ω ≤ ∑ s' : Fin K, ind (fail_stage s') ω :=
        (ite_eq_left hωs : ind (fail_stage s) ω = P ω).symm.trans_le
          (Finset.single_le_sum (fun s' _ => hind_nn (fail_stage s') ω) (Finset.mem_univ s))
      linarith
    · obtain ⟨s, _, hωr⟩ := Finset.mem_biUnion.mp h_rt
      have hr : P ω ≤ ∑ s' : Fin K, ind (fail_ret s') ω :=
        (ite_eq_left hωr : ind (fail_ret s) ω = P ω).symm.trans_le
          (Finset.single_le_sum (fun s' _ => hind_nn (fail_ret s') ω) (Finset.mem_univ s))
      linarith
    · have hn_eq : ind fail_noisy ω = P ω := ite_eq_left h_n
      linarith
  have hbad_le : ∑ ω ∈ bad, P ω ≤
      δ_corr + (K : ℝ) * δ_stage + (∑ s : Fin K, δ_ret s) + δ_noisy := by
    have h1 : ∑ ω ∈ bad, P ω ≤ ∑ ω : Ω_tot, (ind fail_corr ω + (∑ s : Fin K, ind (fail_stage s) ω) +
        (∑ s : Fin K, ind (fail_ret s) ω) + ind fail_noisy ω) :=
      (Finset.sum_le_sum hpt).trans (Finset.sum_le_univ_sum_of_nonneg fun ω => add_nonneg
        (add_nonneg (add_nonneg (hind_nn _ ω) (Finset.sum_nonneg fun s _ => hind_nn _ ω))
          (Finset.sum_nonneg fun s _ => hind_nn _ ω)) (hind_nn _ ω))
    simp_rw [Finset.sum_add_distrib] at h1
    have hind_sum : ∀ S : Finset Ω_tot, (∑ ω : Ω_tot, ind S ω) = ∑ ω ∈ S, P ω := fun S => by
      dsimp [ind]; rw [← Finset.sum_filter]; congr 1; ext ω; simp
    rw [hind_sum fail_corr, hind_sum fail_noisy,
      Finset.sum_comm (f := fun ω s => ind (fail_stage s) ω),
      Finset.sum_comm (f := fun ω s => ind (fail_ret s) ω)] at h1
    simp_rw [hind_sum] at h1
    have h_stages_le : (∑ s : Fin K, ∑ ω ∈ fail_stage s, P ω) ≤ (K : ℝ) * δ_stage :=
      (Finset.sum_le_sum fun s _ => h_stage s).trans_eq
        (by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul])
    have h_ret_le : (∑ s : Fin K, ∑ ω ∈ fail_ret s, P ω) ≤ ∑ s : Fin K, δ_ret s :=
      Finset.sum_le_sum fun s _ => h_ret s
    linarith
  have hsplit_sum : ∑ ω ∈ good, P ω + ∑ ω ∈ bad, P ω = 1 := by
    dsimp [good]; rw [Finset.sum_sdiff (Finset.subset_univ bad), hP_sum]
  linarith

/-- Internal helper proving corridor-conditioned Azuma–Hoeffding stage hitting, stochastic
`1 / n_pool` noisy-dilution tail, clean 4-term joint union bound (`δ_corridor + K * δ_stage +
∑ s, δ_ret s + δ_noisy`), corridor-conditioned seed survival, and Pythagorean handoff contraction. -/
lemma ch5_trajectory_hitting_dilution_and_handoff
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hret_att : ∀ (s : Fin K) (m : ℝ), A4.M_buf s / 2 ≤ m →
      1 - Paper.Math.Splitting.Multistage.ceProb m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
      Paper.Math.Splitting.Multistage.ceFisherWeight m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
      (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
        2 / (setting.opt.η * Paper.Math.Splitting.Multistage.ceFisherWeight m))
    (hbatch_prob_sum : ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B = 1) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    let T_mem : ℕ := Nat.ceil ((arch.γ_mem - arch.m_noisy_of θ₀) / (η * A4.β_noisy))
    (∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
      (∀ (t : ℕ) (ht : t ≤ A4.cumSteps s.val),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)) →
      let θ_start := prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
      let N_s := A4.N_stage s
      let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
      let totalCard : ℝ := (((n_pool ^ m_b) ^ N_s : ℕ) : ℝ)
      let noHitInCorridor : Finset (Fin N_s → Ω) :=
        Finset.univ.filter (fun ω : Fin N_s → Ω =>
          (∀ (k : ℕ) (hk : k ≤ N_s),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) ∧
          ∀ (k : ℕ) (hk : k ≤ N_s),
            arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
      let goodEvent : Finset (Fin N_s → Ω) := Finset.univ \ noHitInCorridor
      ∑ ω : Fin N_s → Ω, P_N ω = 1 ∧
      A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start ∧
      0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤ arch.s_pos_of s θ_start ∧
      (noHitInCorridor.card : ℝ) / totalCard = ∑ ω ∈ noHitInCorridor, P_N ω ∧
      (noHitInCorridor.card : ℝ) / totalCard ≤
        Real.exp (-((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * (A4.stepSubGaussianRadius s) ^ 2))) ∧
      (noHitInCorridor.card : ℝ) / totalCard ≤ A4.δ_stage ∧
      1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
      (∀ ω ∈ goodEvent,
        (∀ (k : ℕ) (hk : k ≤ N_s),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) →
        ∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
          arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk))) ∧
    ((A4.cumSteps 0 = 0 ∧
      (∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1)) ∧
      0 < T_mem ∧ A4.totalSteps < T_mem ∧
      (∀ (ω_ext : Fin (A4.totalSteps + 2) → Ω),
        (∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht)) →
        ∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2) (s : Fin K),
          arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht) ∧
          A4.TubeStayInv s t (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht)) ∧
      (∀ (ω : Fin A4.totalSteps → Ω),
        (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) →
        ∀ (s : Fin K) (t : ℕ) (ht : t ≤ A4.totalSteps),
          0 < (1 - η * A4.L_trans s) ^ t * A3.δ_init s ∧
          (1 - η * A4.L_trans s) ^ t * A3.δ_init s ≤
            arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))) ∧
      (let T_tot := A4.totalSteps
       let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
       let corridorExitEvent : Finset (Fin T_tot → Ω) :=
         Finset.univ.filter (fun ω : Fin T_tot → Ω =>
           ∃ (t : ℕ) (ht : t ≤ T_tot),
             ¬ arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
       let noisyFailInCorridorEvent : Finset (Fin T_tot → Ω) :=
         Finset.univ.filter (fun ω : Fin T_tot → Ω =>
           (∀ (t : ℕ) (ht : t ≤ T_tot),
             arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
           ∃ (t : ℕ) (ht : t ≤ T_tot),
             arch.γ_mem ≤ arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
       let jointGoodEvent : Finset (Fin T_tot → Ω) :=
         Finset.univ.filter (fun ω : Fin T_tot → Ω =>
           (∀ (t : ℕ) (ht : t ≤ T_tot),
             arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
           (∀ s : Fin K,
             (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
               A4.cumSteps s.val ≤ t_hit ∧ t_hit ≤ A4.cumSteps (s.val + 1) ∧
               arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
             (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
               A4.M_buf s / 2 <
                 arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
           (∀ (t : ℕ) (ht : t ≤ T_tot),
             arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
       ∑ ω : Fin T_tot → Ω, P_tot ω = 1 ∧
       ∑ ω ∈ corridorExitEvent, P_tot ω ≤ A4.δ_corridor ∧
       ∑ ω ∈ noisyFailInCorridorEvent, P_tot ω ≤ A4.δ_noisy ∧
       (1 - (A4.δ_corridor + (K : ℝ) * A4.δ_stage + (∑ s : Fin K, A4.δ_ret s) + A4.δ_noisy) ≤
         ∑ ω ∈ jointGoodEvent, P_tot ω) ∧
       (∀ ω ∈ jointGoodEvent, ∀ (s : Fin K) (t : ℕ),
         A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
         1 - Paper.Math.Splitting.Multistage.ceProb
             (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
           Real.exp (-(A4.M_buf s / 2)) ∧
         Paper.Math.Splitting.Multistage.ceFisherWeight
             (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
           Real.exp (-(A4.M_buf s / 2)) ∧
         (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
           2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight
             (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)))))) ∧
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
    rcases eq_or_lt_of_le (A4_L_trans_nn A4 s) with hL0 | hL_pos
    · rw [← hL0, mul_zero]; norm_num
    · calc η * A4.L_trans s < A1.η_cat * A4.L_trans s := mul_lt_mul_of_pos_right A1.hη_lt_cat hL_pos
        _ ≤ 1 := A4.hcat_trans s
  have hbatch_prob_nn : ∀ B : Ω, 0 ≤ Paper.Ch5.finitePoolBatchProb n_pool m_b B := fun _ => by
    dsimp [Paper.Ch5.finitePoolBatchProb]; positivity
  obtain ⟨hcum0, hcumK, _, hcum_succ, hcum_lt, hcum_mono⟩ := cumSteps_properties A4
  have hper_stage :
      ∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
        (∀ (t : ℕ) (ht : t ≤ A4.cumSteps s.val),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)) →
        let θ_start := prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
        let N_s := A4.N_stage s
        let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
        let totalCard : ℝ := (((n_pool ^ m_b) ^ N_s : ℕ) : ℝ)
        let noHitInCorridor : Finset (Fin N_s → Ω) :=
          Finset.univ.filter (fun ω : Fin N_s → Ω =>
            (∀ (k : ℕ) (hk : k ≤ N_s),
              arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) ∧
            ∀ (k : ℕ) (hk : k ≤ N_s),
              arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
        let goodEvent : Finset (Fin N_s → Ω) := Finset.univ \ noHitInCorridor
        ∑ ω : Fin N_s → Ω, P_N ω = 1 ∧
        A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start ∧
        0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
        (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤ arch.s_pos_of s θ_start ∧
        (noHitInCorridor.card : ℝ) / totalCard = ∑ ω ∈ noHitInCorridor, P_N ω ∧
        (noHitInCorridor.card : ℝ) / totalCard ≤
          Real.exp (-((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * (A4.stepSubGaussianRadius s) ^ 2))) ∧
        (noHitInCorridor.card : ℝ) / totalCard ≤ A4.δ_stage ∧
        1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
        (∀ ω ∈ goodEvent,
          (∀ (k : ℕ) (hk : k ≤ N_s),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) →
          ∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
            arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk)) := by
    intro s ω_pre hpre_corr θ_start N_s P_N totalCard noHitInCorridor goodEvent
    obtain ⟨hP, hfloor, hspos, hle_spos, hcard, hexp, hδ⟩ :=
      stage_noHit_inCorridor_of_prefix arch A1 A3 A4 s ω_pre hpre_corr
    have hn_pos : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
    have htotal_pos : 0 < totalCard := by dsimp [totalCard]; positivity
    have hcard_univ : (Finset.univ : Finset (Fin N_s → Ω)).card = (n_pool ^ m_b) ^ N_s := by
      simp only [Ω, Finset.card_univ, Fintype.card_fun, Fintype.card_fin]
    have hgood_card : (goodEvent.card : ℝ) / totalCard = 1 - (noHitInCorridor.card : ℝ) / totalCard := by
      have hsub := Finset.card_sdiff_add_card_eq_card (Finset.subset_univ noHitInCorridor)
      rw [hcard_univ] at hsub
      have hsubR : (goodEvent.card : ℝ) + (noHitInCorridor.card : ℝ) = totalCard := by
        dsimp only [goodEvent, totalCard]; exact_mod_cast hsub
      rw [eq_sub_iff_add_eq, ← add_div, hsubR, div_self htotal_pos.ne']
    have hgood_hit : ∀ ω ∈ goodEvent,
        (∀ (k : ℕ) (hk : k ≤ N_s),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) →
        ∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
          arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk) := by
      intro ω hω hω_corr
      have hnot := (Finset.mem_sdiff.mp hω).2
      by_contra hno; apply hnot
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hω_corr, fun k hk => ?_⟩
      by_contra hge; exact hno ⟨k, hk, not_lt.mp hge⟩
    exact ⟨hP, hfloor, hspos, hle_spos, hcard, hexp, hδ, by linarith, hgood_hit⟩
  have hm_noisy_θ0_lt : arch.m_noisy_of θ₀ < arch.γ_mem := A3.hm_noisy0_lt
  have hβ_noisy_pos : 0 < A4.β_noisy := A4_hβ_noisy_pos A4
  have hT_mem_pos : 0 < T_mem :=
    Nat.ceil_pos.mpr (div_pos (sub_pos.mpr hm_noisy_θ0_lt) (mul_pos hη hβ_noisy_pos))
  have htot_lt : (A4.totalSteps : ℝ) * (η * A4.β_noisy) < arch.γ_mem - arch.m_noisy_of θ₀ := by
    have htot_nn : 0 ≤ (A4.totalSteps : ℝ) * (η * A4.β_noisy) :=
      mul_nonneg (Nat.cast_nonneg _) (mul_pos hη hβ_noisy_pos).le
    have hcap : 2 * (A4.totalSteps : ℝ) * (η * A4.β_noisy) <
        arch.γ_mem - arch.m_noisy_of θ₀ := A4.hpool_capacity
    linarith
  have hT_lt_Tmem : A4.totalSteps < T_mem :=
    Nat.lt_ceil.mpr ((lt_div_iff₀ (mul_pos hη hβ_noisy_pos)).mpr htot_lt)
  have hstay_ext :
      ∀ (ω_ext : Fin (A4.totalSteps + 2) → Ω),
        (∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht)) →
        ∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2) (s : Fin K),
          arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht) ∧
          A4.TubeStayInv s t (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht) := by
    intro ω_ext hcorr t ht s
    have hK_pos : 0 < K := lt_of_le_of_lt (Nat.zero_le s.val) s.isLt
    have hgeo := prefixStochTraj_geo_of_prev_corridor arch A1 A4 hK_pos ω_ext t ht
      (fun j hj => hcorr j (le_trans hj.le ht))
    exact ⟨hcorr t ht s, (hgeo.2 s).1⟩
  have hseed_full :
      ∀ (ω : Fin A4.totalSteps → Ω),
        (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) →
        ∀ (s : Fin K) (t : ℕ) (ht : t ≤ A4.totalSteps),
          0 < (1 - η * A4.L_trans s) ^ t * A3.δ_init s ∧
          (1 - η * A4.L_trans s) ^ t * A3.δ_init s ≤
            arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
    intro ω hcorr s t ht
    let s_seq : ℕ → ℝ := fun u =>
      if hu : u ≤ A4.totalSteps then arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω u hu) else 0
    have hs0 : A3.δ_init s ≤ s_seq 0 := by simpa [s_seq, prefixStochTraj] using A3.hseed0 s
    have hs_step : ∀ u < t, (1 - η * A4.L_trans s) * s_seq u ≤ s_seq (u + 1) := by
      intro u hu
      have hu_T : u < A4.totalSteps := lt_of_lt_of_le hu ht
      have hu_le : u ≤ A4.totalSteps := Nat.le_of_lt hu_T
      have hu1_le : u + 1 ≤ A4.totalSteps := Nat.succ_le_of_lt hu_T
      simp only [s_seq, hu_le, hu1_le, ↓reduceDIte]
      exact A4_derived_hs_surv_loc A4 s (prefixStochTraj (vanillaStochStep setting) θ₀ ω u hu_le)
        (ω ⟨u, hu_T⟩) (hcorr u hu_le s)
    have hsurv := Paper.Math.Splitting.Multistage.transverse_seed_survival_from_t0
      (A3.hδ_init_pos s) hs0 hη (A4_L_trans_nn A4 s) (htrans_η s) hs_step
    exact ⟨hsurv.1, by simpa only [s_seq, ht, ↓reduceDIte] using hsurv.2⟩
  let T_tot := A4.totalSteps
  let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
  have hP_tot_nn : ∀ ω : Fin T_tot → Ω, 0 ≤ P_tot ω := prodProb_nonneg hbatch_prob_nn T_tot
  have hP_tot_sum : ∑ ω : Fin T_tot → Ω, P_tot ω = 1 := prodProb_sum_eq_one hbatch_prob_sum T_tot
  let corridorExitEvent : Finset (Fin T_tot → Ω) :=
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      ∃ (t : ℕ) (ht : t ≤ T_tot), ¬ arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
  let stageNoHitEvent : Fin K → Finset (Fin T_tot → Ω) := fun s =>
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      (∀ (t : ℕ) (ht : t ≤ T_tot), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      ∀ (k : ℕ) (hk : k ≤ A4.N_stage s),
        arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω (A4.cumSteps s.val + k)
          (by have h1 : A4.cumSteps (s.val + 1) ≤ T_tot := by
                dsimp [T_tot]; rw [← hcumK]; exact hcum_mono (Nat.succ_le_of_lt s.isLt)
              have h2 := hcum_succ s; omega)) < arch.γ₀)
  let stageRetFailEvent : Fin K → Finset (Fin T_tot → Ω) := fun s =>
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      (∀ (t : ℕ) (ht : t ≤ T_tot), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      ∃ (k : ℕ) (hk : k ≤ T_tot),
        arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) ∧
        ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T_tot), k ≤ t₂ ∧
          arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t₂ ht₂) ≤ A4.M_buf s / 2)
  let noisyFailInCorridorEvent : Finset (Fin T_tot → Ω) :=
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      (∀ (t : ℕ) (ht : t ≤ T_tot), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      ∃ (t : ℕ) (ht : t ≤ T_tot), arch.γ_mem ≤ arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
  have hcorr_tail : ∑ ω ∈ corridorExitEvent, P_tot ω ≤ A4.δ_corridor :=
    corridor_exit_prob_le_delta_corridor arch A1 A3 A4
  have hstage_tail : ∀ s : Fin K, ∑ ω ∈ stageNoHitEvent s, P_tot ω ≤ A4.δ_stage :=
    fun s => stage_noHit_inCorridor_prob_le arch A1 A3 A4 s
  have hret_tail : ∀ s : Fin K, ∑ ω ∈ stageRetFailEvent s, P_tot ω ≤ A4.δ_ret s :=
    fun s => stage_retention_fail_prob_le arch A1 A3 A4 s
  have hnoisy_tail : ∑ ω ∈ noisyFailInCorridorEvent, P_tot ω ≤ A4.δ_noisy :=
    noisy_azuma_hoeffding_fail_prob_le arch A1 A3 A4
  let jointGoodEvent : Finset (Fin T_tot → Ω) :=
    Finset.univ.filter (fun ω : Fin T_tot → Ω =>
      (∀ (t : ℕ) (ht : t ≤ T_tot), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      (∀ s : Fin K,
        (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
          A4.cumSteps s.val ≤ t_hit ∧ t_hit ≤ A4.cumSteps (s.val + 1) ∧
          arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
        (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
          A4.M_buf s / 2 < arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
      (∀ (t : ℕ) (ht : t ≤ T_tot), arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
  have hgood_subset :
      Finset.univ \ (corridorExitEvent ∪ Finset.univ.biUnion stageNoHitEvent ∪
        Finset.univ.biUnion stageRetFailEvent ∪ noisyFailInCorridorEvent) ⊆ jointGoodEvent := by
    intro ω hω
    have hnot_bad := (Finset.mem_sdiff.mp hω).2
    have hnot_corr : ω ∉ corridorExitEvent := fun h =>
      hnot_bad (Finset.mem_union_left _ (Finset.mem_union_left _ (Finset.mem_union_left _ h)))
    have hnot_stage : ∀ s : Fin K, ω ∉ stageNoHitEvent s := fun s hs =>
      hnot_bad (Finset.mem_union_left _ (Finset.mem_union_left _
        (Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨s, Finset.mem_univ s, hs⟩))))
    have hnot_ret : ∀ s : Fin K, ω ∉ stageRetFailEvent s := fun s hs =>
      hnot_bad (Finset.mem_union_left _ (Finset.mem_union_right _
        (Finset.mem_biUnion.mpr ⟨s, Finset.mem_univ s, hs⟩)))
    have hnot_noisy : ω ∉ noisyFailInCorridorEvent := fun h => hnot_bad (Finset.mem_union_right _ h)
    have hcorr_all : ∀ (t : ℕ) (ht : t ≤ T_tot),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
      intro t ht; by_contra hno
      exact hnot_corr (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, t, ht, hno⟩)
    have hnoisy_all : ∀ (t : ℕ) (ht : t ≤ T_tot),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem := by
      intro t ht; by_contra hge
      exact hnot_noisy (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hcorr_all, t, ht, not_lt.mp hge⟩)
    have hstages_all : ∀ s : Fin K,
        (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
          A4.cumSteps s.val ≤ t_hit ∧ t_hit ≤ A4.cumSteps (s.val + 1) ∧
          arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
        (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
          A4.M_buf s / 2 < arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) := by
      intro s
      have hTnext_le : A4.cumSteps (s.val + 1) ≤ T_tot := by
        dsimp [T_tot]; rw [← hcumK]; exact hcum_mono (Nat.succ_le_of_lt s.isLt)
      have hex_k : ∃ (k_hit : ℕ) (hk : k_hit ≤ A4.N_stage s),
          arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω
            (A4.cumSteps s.val + k_hit) (by rw [hcum_succ s] at hTnext_le; omega)) := by
        by_contra hno; apply hnot_stage s
        refine Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hcorr_all, fun k hk => ?_⟩
        by_contra hge; exact hno ⟨k, hk, not_lt.mp hge⟩
      rcases hex_k with ⟨k_hit, hk_hit, hhit_ge⟩
      set t_hit := A4.cumSteps s.val + k_hit
      have ht_hi : t_hit ≤ A4.cumSteps (s.val + 1) := by rw [hcum_succ s]; omega
      have ht_tot : t_hit ≤ T_tot := le_trans ht_hi hTnext_le
      refine ⟨⟨t_hit, ht_tot, Nat.le_add_right _ _, ht_hi, hhit_ge⟩, fun t ht_ge_end ht_tot_end => ?_⟩
      by_contra hle_buf
      exact hnot_ret s (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hcorr_all, t_hit, ht_tot, hhit_ge,
        t, ht_tot_end, le_trans ht_hi ht_ge_end, not_lt.mp hle_buf⟩)
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hcorr_all, hstages_all, hnoisy_all⟩
  have hunion_bound := finite_prob_four_term_union_bound P_tot hP_tot_nn hP_tot_sum
    corridorExitEvent stageNoHitEvent stageRetFailEvent noisyFailInCorridorEvent
    hcorr_tail hstage_tail hret_tail hnoisy_tail
  have hjoint_ge :
      1 - (A4.δ_corridor + (K : ℝ) * A4.δ_stage + (∑ s : Fin K, A4.δ_ret s) + A4.δ_noisy) ≤
        ∑ ω ∈ jointGoodEvent, P_tot ω :=
    hunion_bound.trans (Finset.sum_le_sum_of_subset_of_nonneg hgood_subset fun ω _ _ => hP_tot_nn ω)
  have hjoint_attenuation :
      ∀ ω ∈ jointGoodEvent, ∀ (s : Fin K) (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
        1 - Paper.Math.Splitting.Multistage.ceProb
            (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
          Real.exp (-(A4.M_buf s / 2)) ∧
        Paper.Math.Splitting.Multistage.ceFisherWeight
            (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
          Real.exp (-(A4.M_buf s / 2)) ∧
        (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
          2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight
            (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) := by
    intro ω hω s t ht_ge_end ht_tot_end
    exact hret_att s _ ((Finset.mem_filter.mp hω).2.2.1 s |>.2 t ht_ge_end ht_tot_end).le
  refine ⟨hper_stage, ⟨⟨hcum0, hcum_lt, hT_mem_pos, hT_lt_Tmem, hstay_ext, hseed_full⟩,
      hP_tot_sum, hcorr_tail, hnoisy_tail, hjoint_ge, hjoint_attenuation⟩, ?_⟩
  intro s θ θ_E htube hsplit
  have hpyth := pythagorean_stage_handoff_strict_contraction
    (arch.h_nested s) θ_E htube (arch.hε_split_pos s) hsplit (arch.hδ_tube_mono s)
  exact ⟨hpyth.1, hpyth.2.2⟩

end
end
end
end Paper.CoherentFitting
