module

public import Paper.Derived.StageUnionLift
import Mathlib.Tactic

/-!
# Paper.Derived.StageHittingUnion — Layer 2b.3b: Per-Stage Azuma–Hoeffding Hitting & Retention

Per-stage Azuma–Hoeffding hitting and post-hit retention conditioned on a realized prefix,
built on top of `Paper.Derived.StageUnionLift`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- Per-stage Azuma–Hoeffding hitting & post-hit retention conditioned on a realized prefix
`ω_pre : Fin (A4.cumSteps s.val) → Ω`, proved via the `Sum ℕ { θ // arch.InStageActive s θ }`
absorbing-state wrapper cleanly scoped to `InStageActive s`. -/
lemma stage_hitting_and_retention_of_prefix
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (htrans_η : ∀ s : Fin K, setting.opt.η * A4.L_trans s < 1)
    (hret_loc : ∀ s : Fin K,
      0 ≤ A4.concreteKappaRet s ∧
      ∀ (θ : VanillaParams setting.model)
        (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
        arch.InStageActive s θ →
        arch.InStageTube s (vanillaCESGDStep setting B θ) →
        arch.stageMarginObs s θ +
          setting.opt.η *
            (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s θ)) -
              A4.concreteKappaRet s) ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ))
    (hbuf_η : ∀ s : Fin K, setting.opt.η * A4.concreteKappaRet s < A4.M_buf s)
    (hbatch_prob_sum : ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B = 1)
    (hsnr_dir : ∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ →
      arch.stageMarginObs s θ < arch.γ₀ →
      setting.opt.η * (A4.β_s s / 2) ≤
        ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
          Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
            A4.localMarginIncrement s θ B)
    (hcumK : A4.cumSteps K = A4.totalSteps)
    (hcum_succ : ∀ s : Fin K, A4.cumSteps (s.val + 1) = A4.cumSteps s.val + A4.N_stage s)
    (hcum_lt : ∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1))
    (hcum_mono : ∀ {a b : ℕ}, a ≤ b → A4.cumSteps a ≤ A4.cumSteps b)
    (s : Fin K)
    (ω_pre : Fin (A4.cumSteps s.val) →
      Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    let Ω := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let η := setting.opt.η
    let n_pool := setting.data.n_samples
    let m_b := setting.opt.batchSize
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
        Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s))) := by
  intro Ω η n_pool m_b θ_start N_s P_N totalCard noHitEvent goodEvent
  have hη : 0 < η := A1.hη_pos
  have hn_ge1 : 1 ≤ n_pool := le_trans (by decide : 1 ≤ 2) setting.data.hn_samples
  have hm_ge1 : 1 ≤ m_b := setting.opt.hbatchSize
  have hm_pos_nat : 0 < m_b := lt_of_lt_of_le Nat.zero_lt_one hm_ge1
  have hP_sum : ∑ ω : Fin N_s → Ω, P_N ω = 1 :=
    prodProb_sum_eq_one hbatch_prob_sum N_s
  have hTnext_le_tot : A4.cumSteps (s.val + 1) ≤ A4.totalSteps := by
    rw [← hcumK]
    exact hcum_mono (Nat.succ_le_of_lt s.isLt)
  have hTs_le_tot : A4.cumSteps s.val ≤ A4.totalSteps :=
    le_trans (le_of_lt (hcum_lt s)) hTnext_le_tot
  have hpre_stay :=
    prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := A4.cumSteps s.val)
      (by omega) θ₀ (by simp) (fun _ => by simp) ω_pre
  have hθ_start_bounds := hpre_stay (A4.cumSteps s.val) le_rfl
  have hθ_start_ball_lin :
      ‖vanillaParamsToEuclid θ_start - vanillaParamsToEuclid arch.θ_ref‖ ≤
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          (A4.cumSteps s.val : ℝ) * (η * arch.derivedStepGradCap) := by
    simpa using hθ_start_bounds.1
  have hθ_start_tube_lin : ∀ j : Fin K,
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U j.castSucc)
        (vanillaParamsToEuclid θ_start)‖ ≤
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U j.castSucc) (vanillaParamsToEuclid θ₀)‖ +
          (A4.cumSteps s.val : ℝ) * (η * arch.leak_trans j) := fun j => by
    simpa using (hθ_start_bounds.2.2 j).1
  have hθ_start_act : arch.InStageActive s θ_start := (hθ_start_bounds.2.2 s).2
  have hmid_stay : ∀ (ω : Fin N_s → Ω) (k : ℕ) (hk : k ≤ N_s),
      arch.InStageActive s
        (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) := by
    intro ω k hk
    have hNs_budget : A4.cumSteps s.val + N_s ≤ A4.totalSteps + 2 := by
      have : A4.cumSteps s.val + N_s = A4.cumSteps (s.val + 1) := (hcum_succ s).symm
      omega
    exact ((prefixStochTraj_inStageActive arch A1 A4 hNs_budget θ_start
      hθ_start_ball_lin hθ_start_tube_lin ω k hk).2.2 s).2
  have hentry_floor : A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start := by
    dsimp [StandingAssumption4_DataLaplacian.stageEntryFloor, θ_start]
    suffices h : ∀ (k : ℕ) (hk : k ≤ A4.cumSteps s.val),
        arch.stageMarginObs s θ₀ - (k : ℝ) * (η * A4.κ_pre s) ≤
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre k hk) by
      exact h (A4.cumSteps s.val) le_rfl
    intro k
    induction k with
    | zero =>
      intro _
      simp [prefixStochTraj]
    | succ k ih =>
      intro hk1
      have hk_le : k ≤ A4.cumSteps s.val := Nat.le_of_succ_le hk1
      have hprev := ih hk_le
      have hact_k := (hpre_stay k hk_le).2.2 s
      have hstep :=
        A4.hm_pre_step_loc s
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre k hk_le)
          (ω_pre ⟨k, Nat.lt_of_succ_le hk1⟩) hact_k.2
      dsimp [prefixStochTraj, vanillaStochStep,
        VanillaStageArchitecture.stageMarginObs] at hprev hstep ⊢
      push_cast
      linarith
  have hseed_surv :
      0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
        A3.s_pos_of s θ_start := by
    let s_seq : ℕ → ℝ := fun t =>
      if ht : t ≤ A4.cumSteps s.val then
        A3.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)
      else 0
    have hs0 : A3.δ_init s ≤ s_seq 0 := by
      simpa [s_seq, prefixStochTraj] using A3.hseed0 s
    have hs_step : ∀ t < A4.cumSteps s.val,
        (1 - η * A4.L_trans s) * s_seq t ≤ s_seq (t + 1) := by
      intro t ht
      have ht_le : t ≤ A4.cumSteps s.val := Nat.le_of_lt ht
      have ht1_le : t + 1 ≤ A4.cumSteps s.val := Nat.succ_le_of_lt ht
      have hact_t := ((hpre_stay t ht_le).2.2 s).2
      simp only [s_seq, ht_le, ht1_le, ↓reduceDIte]
      exact A4.hs_surv_loc s
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht_le)
        (ω_pre ⟨t, ht⟩) hact_t
    have hsurv :=
      Paper.Math.Splitting.Multistage.transverse_seed_survival_from_t0
        (A3.hδ_init_pos s) hs0 hη (A4.hL_trans_nn s) (htrans_η s) hs_step
    refine ⟨hsurv.1, ?_⟩
    have hle := hsurv.2
    simpa only [s_seq, le_rfl, ↓reduceDIte] using hle
  have hR_pos : 0 < A4.stepSubGaussianRadius s :=
    mul_pos hη (A4.hG_stage_pos s)
  -- Sum ℕ { θ // InStageActive s θ } wrapper for stochastic_multistep_margin_hitting_high_prob
  let S_wrap : Type := Sum ℕ { θ : VanillaParams setting.model // arch.InStageActive s θ }
  let m_wrap : S_wrap → ℝ
    | Sum.inl n =>
        arch.M_obs_max s + A4.stepSubGaussianRadius s +
          ((n + 1 : ℕ) : ℝ) * (η * A4.g_self s)
    | Sum.inr p => arch.stageMarginObs s p.1
  let step_wrap : ℕ → S_wrap → Ω → S_wrap := fun _ st B =>
    match st with
    | Sum.inl n => Sum.inl (n + 1)
    | Sum.inr p =>
        let θ' := vanillaCESGDStep setting B p.1
        if hnext : arch.InStageActive s θ' then Sum.inr ⟨θ', hnext⟩ else Sum.inl 0
  let Δm_wrap : ℕ → S_wrap → Ω → ℝ := fun _ st B =>
    match st with
    | Sum.inl _ => 0
    | Sum.inr p => A4.localMarginIncrement s p.1 B
  have hm_start_wrap : A4.stageEntryFloor s ≤ m_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) :=
    hentry_floor
  have hinc_abs_act : ∀ (θ : VanillaParams setting.model) (B : Ω),
      arch.InStageActive s θ →
      |A4.localMarginIncrement s θ B| ≤ A4.stepSubGaussianRadius s := by
    intro θ B hact
    have hm_pos_r : (0 : ℝ) < (m_b : ℝ) := Nat.cast_pos.mpr hm_pos_nat
    have havg_bd :
        ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, A4.g_pool s θ (B r)‖ ≤ A4.G_stage s := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (one_div_pos.mpr hm_pos_r),
        one_div, inv_mul_le_iff₀ hm_pos_r]
      calc ‖∑ r : Fin m_b, A4.g_pool s θ (B r)‖
          ≤ ∑ r : Fin m_b, ‖A4.g_pool s θ (B r)‖ := norm_sum_le _ _
        _ ≤ ∑ _r : Fin m_b, A4.G_stage s :=
            Finset.sum_le_sum fun r _ => A4.hg_pool_bd s θ (B r) hact
        _ = (m_b : ℝ) * A4.G_stage s := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp [StandingAssumption4_DataLaplacian.localMarginIncrement,
      StandingAssumption4_DataLaplacian.stepSubGaussianRadius]
    rw [abs_mul, abs_of_pos hη]
    apply mul_le_mul_of_nonneg_left _ hη.le
    calc |inner ℝ (A4.u_dir s)
          ((1 / (m_b : ℝ)) • ∑ r : Fin m_b, A4.g_pool s θ (B r))|
        ≤ ‖A4.u_dir s‖ *
            ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, A4.g_pool s θ (B r)‖ :=
          abs_real_inner_le_norm _ _
      _ ≤ 1 * A4.G_stage s :=
          mul_le_mul (A4.hu_dir_bd s) havg_bd (norm_nonneg _) zero_le_one
      _ = A4.G_stage s := one_mul _
  have hstep_grow_wrap : ∀ (k : ℕ) (st : S_wrap) (B : Ω),
      k < N_s → m_wrap st < arch.γ₀ → m_wrap st + Δm_wrap k st B ≤ m_wrap (step_wrap k st B) := by
    intro k st B _ hlt
    cases st with
    | inl n =>
      have hηg_pos : 0 < ((n + 1 : ℕ) : ℝ) * (η * A4.g_self s) :=
        mul_pos (by positivity) (mul_pos hη (A4.hg_self_pos s))
      dsimp [m_wrap] at hlt
      exfalso
      linarith [arch.hM_obs_max_ge s]
    | inr p =>
      dsimp [step_wrap]
      split_ifs with hnext
      · exact A4.hm_dir_step_loc s p.1 B p.2 hlt
      · have hobs_ub : arch.stageMarginObs s p.1 ≤ arch.M_obs_max s :=
          arch.hm_obs_ub s p.1 p.2.1 p.2.2
        have hinc_ub : A4.localMarginIncrement s p.1 B ≤ A4.stepSubGaussianRadius s :=
          (abs_le.mp (hinc_abs_act p.1 B p.2)).2
        have hηg_nn : 0 ≤ ((0 + 1 : ℕ) : ℝ) * (η * A4.g_self s) := by
          have := A4.hg_self_pos s; positivity
        dsimp [m_wrap, Δm_wrap]
        linarith
  have hcond_snr_wrap : ∀ (k : ℕ) (st : S_wrap),
      k < N_s → m_wrap st < arch.γ₀ →
      (∃ a b : ℝ, b - a ≤ 2 * A4.stepSubGaussianRadius s ∧
        (∀ B : Ω, a ≤ Δm_wrap k st B ∧ Δm_wrap k st B ≤ b)) ∧
      η * (A4.β_s s / 2) ≤
        ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B * Δm_wrap k st B := by
    intro _ st _ hlt
    cases st with
    | inl n =>
      have hηg_pos : 0 < ((n + 1 : ℕ) : ℝ) * (η * A4.g_self s) :=
        mul_pos (by positivity) (mul_pos hη (A4.hg_self_pos s))
      dsimp [m_wrap] at hlt
      exfalso
      linarith [arch.hM_obs_max_ge s]
    | inr p =>
      refine ⟨⟨-(A4.stepSubGaussianRadius s), A4.stepSubGaussianRadius s,
        by linarith, fun B => abs_le.mp (hinc_abs_act p.1 B p.2)⟩,
        hsnr_dir s p.1 p.2 hlt⟩
  have hstep_ret_wrap : ∀ (k : ℕ) (st : S_wrap) (B : Ω),
      k < N_s →
      m_wrap st +
        η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (m_wrap st)) -
          A4.concreteKappaRet s) ≤
        m_wrap (step_wrap k st B) := by
    intro k st B _
    cases st with
    | inl n =>
      dsimp [m_wrap, step_wrap]
      have hp_pos := Paper.Math.Splitting.Multistage.ceProb_pos
        (arch.M_obs_max s + A4.stepSubGaussianRadius s +
          ((n + 1 : ℕ) : ℝ) * (η * A4.g_self s))
      have h1m_le1 : 1 - Paper.Math.Splitting.Multistage.ceProb
          (arch.M_obs_max s + A4.stepSubGaussianRadius s +
            ((n + 1 : ℕ) : ℝ) * (η * A4.g_self s)) ≤ 1 := by linarith
      have hκ_nn := (hret_loc s).1
      have hmul_g :
          η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb
            (arch.M_obs_max s + A4.stepSubGaussianRadius s +
              ((n + 1 : ℕ) : ℝ) * (η * A4.g_self s))) - A4.concreteKappaRet s) ≤
            η * A4.g_self s := by
        have h1 : A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb
            (arch.M_obs_max s + A4.stepSubGaussianRadius s +
              ((n + 1 : ℕ) : ℝ) * (η * A4.g_self s))) - A4.concreteKappaRet s ≤
            A4.g_self s := by
          nlinarith [A4.hg_self_pos s]
        exact mul_le_mul_of_nonneg_left h1 hη.le
      have hcast : ((n + 1 + 1 : ℕ) : ℝ) = ((n + 1 : ℕ) : ℝ) + 1 := by push_cast; ring
      rw [hcast]
      linarith
    | inr p =>
      dsimp [step_wrap]
      split_ifs with hnext
      · exact (hret_loc s).2 p.1 B p.2 hnext.2
      · dsimp [m_wrap]
        have hobs_ub : arch.stageMarginObs s p.1 ≤ arch.M_obs_max s :=
          arch.hm_obs_ub s p.1 p.2.1 p.2.2
        have hp_pos := Paper.Math.Splitting.Multistage.ceProb_pos (arch.stageMarginObs s p.1)
        have hκ_nn := (hret_loc s).1
        have hmul_g :
            η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s p.1)) -
              A4.concreteKappaRet s) ≤ η * A4.g_self s := by
          have h1 :
              A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s p.1)) -
                A4.concreteKappaRet s ≤ A4.g_self s := by
            nlinarith [A4.hg_self_pos s]
          exact mul_le_mul_of_nonneg_left h1 hη.le
        have hR_nn : 0 ≤ A4.stepSubGaussianRadius s := hR_pos.le
        have hcast1 : ((0 + 1 : ℕ) : ℝ) = 1 := by norm_num
        rw [hcast1, one_mul]
        linarith
  have htraj_wrap : ∀ (ω : Fin N_s → Ω) (k : ℕ) (hk : k ≤ N_s),
      prefixStochTraj step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) ω k hk =
        Sum.inr
          ⟨prefixStochTraj (vanillaStochStep setting) θ_start ω k hk, hmid_stay ω k hk⟩ := by
    intro ω k
    induction k with
    | zero =>
      intro _
      rfl
    | succ k ih =>
      intro hk1
      have hk_le : k ≤ N_s := Nat.le_of_succ_le hk1
      dsimp [prefixStochTraj]
      rw [ih hk_le]
      dsimp [step_wrap]
      have hnext : arch.InStageActive s
          (vanillaCESGDStep setting (ω ⟨k, Nat.lt_of_succ_le hk1⟩)
            (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk_le)) :=
        hmid_stay ω (k + 1) hk1
      simp only [hnext, ↓reduceDIte]
      rfl
  set δ' : ℝ := min A4.δ_stage 1
  have hδ'_pos : 0 < δ' := lt_min A4.hδ_stage_pos zero_lt_one
  have hδ'_le1 : δ' ≤ 1 := min_le_right _ _
  have hN_conf' :
      2 * (A4.stepSubGaussianRadius s) ^ 2 * Real.log (1 / δ') /
        (η * (A4.β_s s / 4)) ^ 2 ≤ (N_s : ℝ) := by
    by_cases hδ1 : A4.δ_stage ≤ 1
    · dsimp only [δ']; rw [min_eq_left hδ1]
      exact A4_hN_conf A4 s
    · dsimp only [δ']; rw [min_eq_right (le_of_not_ge hδ1), div_one, Real.log_one, mul_zero, zero_div]
      exact Nat.cast_nonneg _
  have hhit_prob :=
    stochastic_multistep_margin_hitting_high_prob
      hn_ge1 hm_ge1 step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩)
      m_wrap Δm_wrap
      hη (A4.hβ_s_pos s) hR_pos hδ'_pos hδ'_le1
      hm_start_wrap (A4_hN_drift A4 s) hN_conf'
      hstep_grow_wrap hcond_snr_wrap
      (A4.hg_self_pos s) (hret_loc s).1 (A4.hM_buf_le s)
      (A4.hrepair s) (hbuf_η s) hstep_ret_wrap
  have hnoHit_eq :
      Finset.univ.filter (fun ω : Fin N_s → Ω =>
        ∀ (k : ℕ) (hk : k ≤ N_s),
          m_wrap (prefixStochTraj step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) ω k hk) <
            arch.γ₀) = noHitEvent := by
    ext ω
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, noHitEvent]
    constructor <;> intro h k hk
    · have h1 := h k hk
      rwa [htraj_wrap ω k hk] at h1
    · rw [htraj_wrap ω k hk]
      exact h k hk
  have hgood_eq :
      Finset.univ \
        Finset.univ.filter (fun ω : Fin N_s → Ω =>
          ∀ (k : ℕ) (hk : k ≤ N_s),
            m_wrap (prefixStochTraj step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) ω k hk) <
              arch.γ₀) = goodEvent := by
    dsimp [goodEvent]
    rw [hnoHit_eq]
  rcases hhit_prob with ⟨⟨h1a, h1b, h1c⟩, ⟨h2a, h2b⟩⟩
  rw [hnoHit_eq] at h1a h1b h1c
  rw [hgood_eq] at h2a h2b
  have h1c' : (noHitEvent.card : ℝ) / totalCard ≤ A4.δ_stage :=
    h1c.trans (min_le_left _ _)
  have h2a' : 1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard := by
    linarith [min_le_left A4.δ_stage 1]
  refine ⟨hP_sum, hentry_floor, hseed_surv.1, hseed_surv.2, h1a, h1b, h1c', h2a', ?_⟩
  intro ω hω
  obtain ⟨⟨k_hit, hk_hit, hhit_ge⟩, hret_ge, htail_le⟩ := h2b ω hω
  rw [htraj_wrap ω k_hit hk_hit] at hhit_ge
  rw [htraj_wrap ω N_s le_rfl] at hret_ge htail_le
  exact ⟨⟨k_hit, hk_hit, hhit_ge⟩, hret_ge, htail_le⟩

end

end
end
end Paper.CoherentFitting
