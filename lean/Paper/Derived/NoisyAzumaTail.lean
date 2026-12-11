module

public import Paper.Derived.TubeStay
public import Paper.Derived.OneStepDynamics
public import Paper.Math.Ratchet.MinibatchMGF
import Mathlib.Tactic

/-!
# Paper.Derived.NoisyAzumaTail — Layer 2b.2: Stopped Minibatch Azuma–Hoeffding Noisy Upper Tail

Stopped minibatch Azuma–Hoeffding concentration upper tail for stochastic noisy-channel
memorization under `1 / setting.data.n_samples` affine sample-average dilution.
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

/-- Stopped Azuma–Hoeffding upper tail for stochastic noisy-channel memorization conditioned on
staying in `arch.InAllCorridors` over the full `T_tot = A4.totalSteps` product measure under
`1 / setting.data.n_samples` batch-expectation dilution. -/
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
    let noisyFailInCorridorEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T_tot),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
        ∃ (t : ℕ) (ht : t ≤ T_tot),
          arch.γ_mem ≤
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    ∑ ω ∈ noisyFailInCorridorEvent, P_tot ω ≤ A4.δ_noisy := by
  intro n_pool m_b Ω T_tot P_tot noisyFailInCorridorEvent
  have hη : 0 < setting.opt.η := A1.hη_pos
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := Nat.cast_pos.mpr hn_pos_nat
  have hm_noisy_θ0_lt : arch.m_noisy_of θ₀ < arch.γ_mem := A3.hm_noisy0_lt
  by_cases hT0 : T_tot = 0
  · have hempty : noisyFailInCorridorEvent = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem]
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨_, t, ht, hge⟩
      have ht0 : t = 0 := by omega
      subst ht0
      simp only [prefixStochTraj] at hge
      linarith
    rw [hempty, Finset.sum_empty]
    exact A4_hδ_noisy_nn A4
  · have hT_pos : 1 ≤ T_tot := Nat.pos_of_ne_zero hT0
    have hL_pos : 0 < A4.L_noisy_ball := lt_of_lt_of_le zero_lt_one (le_max_left 1 _)
    have hβ_noisy_pos : 0 < A4.β_noisy := by
      dsimp [StandingAssumption4_DataLaplacian.β_noisy]
      have hcard_pos : (0 : ℝ) < max 1 (A4.noisy_support.card : ℝ) :=
        lt_of_lt_of_le zero_lt_one (le_max_left 1 _)
      exact add_pos_of_pos_of_nonneg (div_pos (mul_pos hcard_pos hL_pos) hn_pos) A4.hc_curv_noisy_nn
    set Δ_noisy : ℝ :=
      (arch.γ_mem - arch.m_noisy_of θ₀) - (T_tot : ℝ) * (setting.opt.η * A4.β_noisy)
    have hΔ_nn : 0 ≤ Δ_noisy := by
      have hcap : 2 * (T_tot : ℝ) * (setting.opt.η * A4.β_noisy) <
          arch.γ_mem - arch.m_noisy_of θ₀ := A4.hpool_capacity
      have hhalf_nn : 0 ≤ (T_tot : ℝ) * (setting.opt.η * A4.β_noisy) :=
        mul_nonneg (Nat.cast_nonneg _) (mul_nonneg hη.le hβ_noisy_pos.le)
      dsimp [Δ_noisy]
      linarith
    set R_noisy : ℝ := setting.opt.η * A4.L_noisy_ball
    have hR_pos : 0 < R_noisy := mul_pos hη hL_pos
    let Y_neg : Fin T_tot → (Fin T_tot → Ω) → ℝ := fun k ω =>
      if (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.InAllCorridors
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)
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
          ((∀ (j : ℕ) (hj : j ≤ k.val),
              arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
            (∀ (j : ℕ) (hj : j ≤ k.val),
              arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)) ↔
          ((∀ (j : ℕ) (hj : j ≤ k.val),
              arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
            (∀ (j : ℕ) (hj : j ≤ k.val),
              arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)) := by
        constructor <;> rintro ⟨hc, hm⟩
        · exact ⟨fun j hj => by rw [← hpref j hj]; exact hc j hj,
            fun j hj => by rw [← hpref j hj]; exact hm j hj⟩
        · exact ⟨fun j hj => by rw [hpref j hj]; exact hc j hj,
            fun j hj => by rw [hpref j hj]; exact hm j hj⟩
      by_cases h1 :
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)
      · have h2 := hiff.mp h1
        split_ifs
        rw [hpref k.val le_rfl, hcur]
      · have h2 : ¬ ((∀ (j : ℕ) (hj : j ≤ k.val),
              arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
            (∀ (j : ℕ) (hj : j ≤ k.val),
              arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
                (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)) :=
          fun h => h1 (hiff.mpr h)
        split_ifs
        rfl
    have hcond : ∀ (k : Fin T_tot) (ω_pre : Fin T_tot → Ω),
        ∃ (X_neg : Fin n_pool → ℝ) (c_curv_neg : ℝ),
          (∀ u : Fin n_pool, |X_neg u| ≤ R_noisy) ∧
          -(setting.opt.η * A4.β_noisy) ≤
            (n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, X_neg u - c_curv_neg ∧
          (∀ B : Ω,
            (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X_neg (B r) - c_curv_neg ≤
              Y_neg k (Function.update ω_pre k B)) := by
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
      by_cases hok :
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)
      · have heval :
            ∀ u : Ω, Y_neg k (Function.update ω_pre k u) = -arch.noisyMarginStepDiff θ_k u := by
          intro u
          have hok_u :
              (∀ (j : ℕ) (hj : j ≤ k.val),
                arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀
                  (Function.update ω_pre k u) j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
              (∀ (j : ℕ) (hj : j ≤ k.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀
                  (Function.update ω_pre k u) j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem) := by
            refine ⟨fun j hj => ?_, fun j hj => ?_⟩
            · rw [hupd_eq u j hj]; exact hok.1 j hj
            · rw [hupd_eq u j hj]; exact hok.2 j hj
          dsimp [Y_neg]
          split_ifs
          · rw [hupd_eq u k.val le_rfl, Function.update_self]
          · contradiction
        obtain ⟨X, hX_bd, hX_clean, hX_ub⟩ := A4.hnoisy_affine_ub θ_k (hok.1 k.val le_rfl)
        refine ⟨fun u => -X u, setting.opt.η * A4.c_curv_noisy, ?_, ?_, ?_⟩
        · intro u
          rw [abs_neg]
          exact hX_bd u
        · have hpt_X : ∀ u : Fin n_pool, X u ≤ if u ∈ A4.noisy_support then R_noisy else 0 := by
            intro u
            split_ifs with hu
            · exact (le_abs_self _).trans (hX_bd u)
            · exact hX_clean u hu
          have hsum_X : ∑ u : Fin n_pool, X u ≤ (A4.noisy_support.card : ℝ) * R_noisy := by
            calc ∑ u : Fin n_pool, X u
                ≤ ∑ u : Fin n_pool, (if u ∈ A4.noisy_support then R_noisy else 0) :=
                  Finset.sum_le_sum fun u _ => hpt_X u
              _ = ∑ _u ∈ A4.noisy_support, R_noisy := by
                  rw [Finset.sum_ite_mem, Finset.univ_inter]
              _ = (A4.noisy_support.card : ℝ) * R_noisy := by
                  rw [Finset.sum_const, nsmul_eq_mul]
          have havg_X : (n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, X u ≤
              (n_pool : ℝ)⁻¹ * (max 1 (A4.noisy_support.card : ℝ) * R_noisy) :=
            mul_le_mul_of_nonneg_left
              (hsum_X.trans (mul_le_mul_of_nonneg_right (le_max_right 1 _) hR_pos.le))
              (inv_nonneg.mpr hn_pos.le)
          have hβ_eq : setting.opt.η * A4.β_noisy =
              (n_pool : ℝ)⁻¹ * (max 1 (A4.noisy_support.card : ℝ) * R_noisy) +
                setting.opt.η * A4.c_curv_noisy := by
            dsimp [StandingAssumption4_DataLaplacian.β_noisy, R_noisy]
            ring
          rw [Finset.sum_neg_distrib, mul_neg]
          linarith
        · intro B
          rw [heval B, Finset.sum_neg_distrib, mul_neg]
          have hB := hX_ub B
          dsimp only [VanillaStageArchitecture.noisyMarginStepDiff]
          linarith
      · have heval : ∀ u : Ω,
            Y_neg k (Function.update ω_pre k u) = -(setting.opt.η * A4.β_noisy) := by
          intro u
          have hnot_u :
              ¬ ((∀ (j : ℕ) (hj : j ≤ k.val),
                  arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀
                    (Function.update ω_pre k u) j
                    (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
                (∀ (j : ℕ) (hj : j ≤ k.val),
                  arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀
                    (Function.update ω_pre k u) j
                    (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)) := by
            rintro ⟨hc, hm⟩
            apply hok
            refine ⟨fun j hj => ?_, fun j hj => ?_⟩
            · rw [← hupd_eq u j hj]; exact hc j hj
            · rw [← hupd_eq u j hj]; exact hm j hj
          dsimp [Y_neg]
          split_ifs
          · contradiction
          · rfl
        refine ⟨fun _ => 0, setting.opt.η * A4.β_noisy,
          fun _ => by rw [abs_zero]; exact hR_pos.le, by simp, fun B => ?_⟩
        rw [heval B]
        simp
    have hfail_dev : ∀ ω ∈ noisyFailInCorridorEvent,
        ∑ k : Fin T_tot, Y_neg k ω ≤ (T_tot : ℝ) * (-(setting.opt.η * A4.β_noisy)) - Δ_noisy := by
      intro ω hω
      obtain ⟨hcorr, hex⟩ := (Finset.mem_filter.mp hω).2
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
              (∀ (j : ℕ) (hj : j ≤ k_m.val),
                arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                  (Nat.le_trans hj (Nat.le_of_lt k_m.isLt)))) ∧
              (∀ (j : ℕ) (hj : j ≤ k_m.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                  (Nat.le_trans hj (Nat.le_of_lt k_m.isLt))) < arch.γ_mem) :=
            ⟨fun j hj => hcorr j (Nat.le_trans hj (Nat.le_of_lt k_m.isLt)),
              fun j hj => hbefore j (lt_of_le_of_lt hj hm1)⟩
          have hY_km :
              Y_neg k_m ω =
                -arch.noisyMarginStepDiff
                  (prefixStochTraj (vanillaStochStep setting) θ₀ ω m (le_trans hm_le ht_le))
                  (ω k_m) := by
            dsimp [Y_neg]
            rw [ite_eq_left hok_m]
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
              ¬ ((∀ (j : ℕ) (hj : j ≤ k.val),
                  arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                    (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
                (∀ (j : ℕ) (hj : j ≤ k.val),
                  arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                    (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem)) := by
            rintro ⟨_, h⟩
            have := h t_first hk_ge
            linarith
          dsimp [Y_neg]
          rw [ite_eq_right hnot_ok]
          have := hβ_noisy_pos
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
      adapted_minibatch_azuma_hoeffding_lower_tail hn_pos_nat setting.opt.hbatchSize
        hT_pos Y_neg hR_pos hΔ_nn hadapt hcond noisyFailInCorridorEvent hfail_dev
    exact htail.trans_eq (by
      dsimp [StandingAssumption4_DataLaplacian.δ_noisy, Δ_noisy, R_noisy, T_tot, m_b]
      rw [ite_eq_right hT0])

end

end
end
end Paper.CoherentFitting
