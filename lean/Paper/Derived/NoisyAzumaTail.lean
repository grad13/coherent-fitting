module

public import Paper.Derived.TubeStay
import Mathlib.Tactic

/-!
# Paper.Derived.NoisyAzumaTail — Layer 2b.2: Stopped Azuma–Hoeffding Noisy Upper Tail

Stopped Azuma–Hoeffding concentration upper tail for stochastic noisy-channel memorization
under `1 / setting.data.n_samples` batch-expectation dilution.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Stopped Azuma–Hoeffding upper tail for stochastic noisy-channel memorization over the full
`T_tot = A4.totalSteps` product measure under `1 / setting.data.n_samples` batch-expectation dilution. -/
lemma noisy_azuma_hoeffding_fail_prob_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let n_pool := setting.data.n_samples
    let m_b := setting.opt.batchSize
    let Ω := Fin m_b → Fin n_pool
    let T_tot := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    let noisyFailEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        ∃ (t : ℕ) (ht : t ≤ T_tot),
          arch.γ_mem ≤
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    ∑ ω ∈ noisyFailEvent, P_tot ω ≤ A4.δ_noisy := by
  classical
  intro n_pool m_b Ω T_tot P_tot noisyFailEvent
  have hη : 0 < setting.opt.η := A1.hη_pos
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := Nat.cast_pos.mpr hn_pos_nat
  have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_b := pow_pos hn_pos m_b
  let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n_pool m_b
  have hp_nn : ∀ u : Ω, 0 ≤ p u := fun _ => inv_nonneg.mpr hnm_pos.le
  have hp_sum : ∑ u : Ω, p u = 1 := by
    dsimp [p, Paper.Ch5.finitePoolBatchProb, Ω]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  have hm_noisy_θ0_lt : arch.m_noisy_of θ₀ < arch.γ_mem := A3.hm_noisy0_lt
  by_cases hT0 : T_tot = 0
  · have hempty : noisyFailEvent = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem]
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨t, ht, hge⟩
      have ht0 : t = 0 := by omega
      subst ht0
      simp only [prefixStochTraj] at hge
      linarith
    rw [hempty, Finset.sum_empty]
    exact A4_hδ_noisy_nn A4
  · have hT_pos : 1 ≤ T_tot := Nat.pos_of_ne_zero hT0
    set Δ_noisy : ℝ :=
      (arch.γ_mem - arch.m_noisy_of θ₀) - (T_tot : ℝ) * (setting.opt.η * A4.β_noisy)
    have hΔ_nn : 0 ≤ Δ_noisy := by
      have hβ_mul : (n_pool : ℝ) * A4.β_noisy ≤ arch.derivedNoisyStepLip := by
        have h1 : A4.β_noisy * (n_pool : ℝ) ≤ arch.derivedNoisyStepLip :=
          (le_div_iff₀ hn_pos).mp (A4_hnoisy_dilution A4)
        linarith
      have hT_dil :
          (n_pool : ℝ) * (2 * (T_tot : ℝ) * (setting.opt.η * A4.β_noisy)) ≤
            2 * (T_tot : ℝ) * (setting.opt.η * arch.derivedNoisyStepLip) := by
        have hfac : 0 ≤ 2 * (T_tot : ℝ) * setting.opt.η := by positivity
        have hmul := mul_le_mul_of_nonneg_left hβ_mul hfac
        linarith
      have hcap : 2 * (T_tot : ℝ) * (setting.opt.η * arch.derivedNoisyStepLip) <
          (n_pool : ℝ) * (arch.γ_mem - arch.m_noisy_of θ₀) := A4.hpool_capacity
      have hstep_lt : 2 * (T_tot : ℝ) * (setting.opt.η * A4.β_noisy) <
          arch.γ_mem - arch.m_noisy_of θ₀ :=
        lt_of_mul_lt_mul_left (lt_of_le_of_lt hT_dil hcap) hn_pos.le
      have hhalf_nn : 0 ≤ (T_tot : ℝ) * (setting.opt.η * A4.β_noisy) := by
        have := A4_hβ_noisy_pos A4; positivity
      dsimp [Δ_noisy]
      linarith
    have hG_priv_pos : 0 < arch.derivedNoisyStepLip :=
      lt_of_lt_of_le zero_lt_one (le_max_left _ _)
    set R_noisy : ℝ := setting.opt.η * arch.derivedNoisyStepLip
    have hR_pos : 0 < R_noisy := mul_pos hη hG_priv_pos
    let Y_neg : Fin T_tot → (Fin T_tot → Ω) → ℝ := fun k ω =>
      if ∀ (j : ℕ) (hj : j ≤ k.val),
          arch.m_noisy_of
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem
      then
        -arch.noisyMarginStepDiff
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω k.val (Nat.le_of_lt k.isLt))
          (ω k)
      else -(setting.opt.η * A4.β_noisy)
    have hadapt : ∀ (k : Fin T_tot) (ω₁ ω₂ : Fin T_tot → Ω),
        (∀ j : Fin T_tot, j.val ≤ k.val → ω₁ j = ω₂ j) → Y_neg k ω₁ = Y_neg k ω₂ := by
      intro k ω₁ ω₂ hEq
      dsimp [Y_neg]
      have hpref : ∀ (j : ℕ) (hj : j ≤ k.val),
          prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
            prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) := by
        intro j hj
        apply prefixStochTraj_congr
        intro r hr
        exact hEq r (le_trans (Nat.le_of_lt hr) hj)
      have hcur : ω₁ k = ω₂ k := hEq k le_rfl
      have hiff :
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem) ↔
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem) := by
        constructor <;> intro h j hj
        · rw [← hpref j hj]; exact h j hj
        · rw [hpref j hj]; exact h j hj
      by_cases h1 : ∀ (j : ℕ) (hj : j ≤ k.val),
          arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
            (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem
      · have h2 := hiff.mp h1
        split_ifs
        rw [hpref k.val le_rfl, hcur]
      · have h2 : ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem :=
          fun h => h1 (hiff.mpr h)
        split_ifs
        rfl
    have hcond : ∀ (k : Fin T_tot) (ω_pre : Fin T_tot → Ω),
        ∃ a b : ℝ, b - a ≤ 2 * R_noisy ∧
          (∀ u : Ω, a ≤ Y_neg k (Function.update ω_pre k u) ∧
            Y_neg k (Function.update ω_pre k u) ≤ b) ∧
          -(setting.opt.η * A4.β_noisy) ≤
            ∑ u : Ω, p u * Y_neg k (Function.update ω_pre k u) := by
      intro k ω_pre
      have hupd_eq : ∀ (u : Ω) (j : ℕ) (hj : j ≤ k.val),
          prefixStochTraj (vanillaStochStep setting) θ₀ (Function.update ω_pre k u) j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
            prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) := by
        intro u j hj
        apply prefixStochTraj_congr
        intro r hr
        have hrk : r ≠ k := fun h => by
          have : r.val = k.val := congrArg Fin.val h
          omega
        exact Function.update_of_ne hrk u ω_pre
      set θ_k := prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre k.val (Nat.le_of_lt k.isLt)
      have hθ_k_ball : arch.InHorizonBall θ_k :=
        (prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := T_tot) (by omega) θ₀
          (by simp) (fun _ => by simp)
          ω_pre k.val (Nat.le_of_lt k.isLt)).2.1
      by_cases hok :
          ∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem
      · have heval :
            ∀ u : Ω, Y_neg k (Function.update ω_pre k u) = -arch.noisyMarginStepDiff θ_k u := by
          intro u
          have hok_u :
              ∀ (j : ℕ) (hj : j ≤ k.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀
                  (Function.update ω_pre k u) j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem := by
            intro j hj
            rw [hupd_eq u j hj]
            exact hok j hj
          dsimp [Y_neg]
          split_ifs
          · rw [hupd_eq u k.val le_rfl, Function.update_self]
          · contradiction
        refine ⟨-R_noisy, R_noisy, by linarith, fun u => ?_, ?_⟩
        · rw [heval u, ← abs_le, abs_neg]
          have hlip_raw :=
            vanillaSubsetMargin_step_abs_diff_le_on_ball setting arch.noisyPool
              arch.noisyPosClass arch.noisyNegClass arch.θ_ref arch.hX_bd θ_k u hη.le hθ_k_ball
          dsimp only [VanillaStageArchitecture.noisyMarginStepDiff,
            VanillaStageArchitecture.m_noisy_of, R_noisy,
            VanillaStageArchitecture.derivedNoisyStepLip,
            VanillaStageArchitecture.derivedStepGradCap]
          exact hlip_raw.trans (mul_le_mul_of_nonneg_left (le_max_right _ _) hη.le)
        · simp_rw [heval, mul_neg, Finset.sum_neg_distrib]
          exact neg_le_neg (A4.hnoisy_exp_dilution θ_k hθ_k_ball)
      · have heval : ∀ u : Ω,
            Y_neg k (Function.update ω_pre k u) = -(setting.opt.η * A4.β_noisy) := by
          intro u
          have hnot_u :
              ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀
                  (Function.update ω_pre k u) j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem := by
            intro h
            apply hok
            intro j hj
            rw [← hupd_eq u j hj]
            exact h j hj
          dsimp [Y_neg]
          split_ifs
          · contradiction
          · rfl
        refine ⟨-(setting.opt.η * A4.β_noisy), -(setting.opt.η * A4.β_noisy),
          by linarith [hR_pos], fun u => by rw [heval u]; exact ⟨le_rfl, le_rfl⟩, ?_⟩
        simp_rw [heval, ← Finset.sum_mul, hp_sum, one_mul]
        exact le_rfl
    have hfail_dev : ∀ ω ∈ noisyFailEvent,
        ∑ k : Fin T_tot, Y_neg k ω ≤ (T_tot : ℝ) * (-(setting.opt.η * A4.β_noisy)) - Δ_noisy := by
      intro ω hω
      have hex : ∃ t : ℕ, ∃ ht : t ≤ T_tot,
          arch.γ_mem ≤ arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) :=
        (Finset.mem_filter.mp hω).2
      let t_first : ℕ := Nat.find hex
      have hspec := Nat.find_spec hex
      rcases hspec with ⟨ht_le, ht_ge⟩
      have hbefore : ∀ (j : ℕ) (hj : j < t_first),
          arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
            (le_trans hj.le ht_le)) < arch.γ_mem := by
        intro j hj
        by_contra hnot
        exact Nat.find_min hex hj ⟨le_trans hj.le ht_le, not_lt.mp hnot⟩
      have htele : ∀ (m : ℕ) (hm : m ≤ t_first),
          ∑ k : Fin T_tot, (if k.val < m then Y_neg k ω else 0) ≤
            arch.m_noisy_of θ₀ -
              arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω m
                (le_trans hm ht_le)) := by
        intro m
        induction m with
        | zero =>
          intro _
          simp [prefixStochTraj]
        | succ m ihm =>
          intro hm1
          have hm_le : m ≤ t_first := Nat.le_of_succ_le hm1
          have hprev := ihm hm_le
          have hm_lt_T : m < T_tot := lt_of_lt_of_le hm1 ht_le
          let k_m : Fin T_tot := ⟨m, hm_lt_T⟩
          have hsum_split :
              (∑ k : Fin T_tot, if k.val < m + 1 then Y_neg k ω else 0) =
                (∑ k : Fin T_tot, if k.val < m then Y_neg k ω else 0) + Y_neg k_m ω := by
            have hpt : ∀ k : Fin T_tot,
                (if k.val < m + 1 then Y_neg k ω else 0) =
                  (if k.val < m then Y_neg k ω else 0) +
                    (if k = k_m then Y_neg k ω else 0) := by
              intro k
              by_cases hlt_m : k.val < m
              · have hlt_m1 : k.val < m + 1 := Nat.lt_succ_of_lt hlt_m
                have hne : k ≠ k_m := fun h => Nat.ne_of_lt hlt_m (congrArg Fin.val h)
                simp only [hlt_m, hlt_m1, hne, ↓reduceIte, add_zero]
              · by_cases heq_m : k.val = m
                · have hlt_m1 : k.val < m + 1 := by omega
                  have heq_fin : k = k_m := Fin.ext heq_m
                  simp only [hlt_m, hlt_m1, ↓reduceIte, zero_add]
                  simp only [heq_fin, ↓reduceIte]
                · have hnot1 : ¬ k.val < m + 1 := by omega
                  have hne : k ≠ k_m := fun h => heq_m (congrArg Fin.val h)
                  simp only [hlt_m, hnot1, hne, ↓reduceIte, add_zero]
            simp_rw [hpt]
            rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
            simp only [Finset.mem_univ, ↓reduceIte]
          have hok_m :
              ∀ (j : ℕ) (hj : j ≤ k_m.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                  (Nat.le_trans hj (Nat.le_of_lt k_m.isLt))) < arch.γ_mem := fun j hj =>
            hbefore j (lt_of_le_of_lt hj hm1)
          have hY_km :
              Y_neg k_m ω =
                -arch.noisyMarginStepDiff
                  (prefixStochTraj (vanillaStochStep setting) θ₀ ω m (le_trans hm_le ht_le))
                  (ω k_m) := by
            dsimp [Y_neg]
            split_ifs
            rfl
          rw [hsum_split, hY_km]
          dsimp only [VanillaStageArchitecture.noisyMarginStepDiff]
          change _ ≤ arch.m_noisy_of θ₀ -
            arch.m_noisy_of
              (vanillaCESGDStep setting (ω k_m)
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω m (le_trans hm_le ht_le)))
          linarith
      have hpre_sum := htele t_first le_rfl
      have hpost_nonpos :
          ∑ k : Fin T_tot, (if t_first ≤ k.val then Y_neg k ω else 0) ≤ 0 := by
        refine Finset.sum_nonpos fun k _ => ?_
        split_ifs with hk_ge
        · have hnot_ok :
              ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem := by
            intro h
            have := h t_first hk_ge
            linarith
          dsimp [Y_neg]
          split_ifs
          have := A4_hβ_noisy_pos A4
          nlinarith [hη]
        · exact le_rfl
      have hsum_split_all :
          ∑ k : Fin T_tot, Y_neg k ω =
            (∑ k : Fin T_tot, if k.val < t_first then Y_neg k ω else 0) +
              (∑ k : Fin T_tot, if t_first ≤ k.val then Y_neg k ω else 0) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun k _ => ?_
        by_cases hlt : k.val < t_first
        · have hnot : ¬ t_first ≤ k.val := by omega
          simp [hlt, hnot]
        · have hge : t_first ≤ k.val := by omega
          simp [hlt, hge]
      dsimp [Δ_noisy]
      linarith
    have htail :=
      adapted_azuma_hoeffding_lower_tail p hp_nn hp_sum hT_pos Y_neg hR_pos hΔ_nn
        hadapt hcond noisyFailEvent hfail_dev
    exact htail.trans_eq (by
      dsimp [StandingAssumption4_DataLaplacian.δ_noisy, Δ_noisy, R_noisy, T_tot]
      rw [ite_eq_right hT0])

end
end
end Paper.CoherentFitting
