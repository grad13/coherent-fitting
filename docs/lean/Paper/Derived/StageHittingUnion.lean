module

public import Paper.Derived.StageUnionLift
public import Paper.Derived.RetentionAzuma
public import Paper.Derived.PoolMeanExpectation
public import Paper.Math.Ratchet.MinibatchMGF
public import Paper.Math.Ratchet.MinibatchBarrierRetention
import Mathlib.Tactic

/-!
# Paper.Derived.StageHittingUnion — Layer 2b.3b: Corridor-Stopped Stage Hitting & Barrier Retention

Provides:
- `stage_noHit_inCorridor_of_prefix`: corridor-stopped minibatch Azuma–Hoeffding stage hitting
  tail conditioned on a corridor-staying prefix `ω_pre`, using `A4.hm_dir_affine_lb` and
  `A4_derived_hm_pre_step_loc`;
- `stage_noHit_inCorridor_prob_le`: full-trajectory lifted stage hitting failure bound `≤ A4.δ_stage`;
- `stage_retention_fail_prob_le`: minibatch barrier retention excursion bound `≤ A4.δ_ret s` via
  `MinibatchBarrierRetention.minibatch_barrier_retention_lemma`.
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

private lemma finitePoolBatchProb_nonneg (n m : ℕ)
    (B : Fin m → Fin n) : 0 ≤ Paper.Ch5.finitePoolBatchProb n m B := by
  dsimp [Paper.Ch5.finitePoolBatchProb]
  positivity

private lemma finitePoolBatchProb_sum_eq_one {n m : ℕ} (hn : 0 < n) :
    ∑ B : Fin m → Fin n, Paper.Ch5.finitePoolBatchProb n m B = 1 := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hnm_pos : (0 : ℝ) < (n : ℝ) ^ m := pow_pos hn_pos m
  dsimp [Paper.Ch5.finitePoolBatchProb]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']

private lemma htrans_η_lt_one
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    setting.opt.η * A4.L_trans s < 1 := by
  rcases eq_or_lt_of_le (A4_L_trans_nn A4 s) with hL0 | hL_pos
  · rw [← hL0, mul_zero]; norm_num
  · calc setting.opt.η * A4.L_trans s
        < A1.η_cat * A4.L_trans s := mul_lt_mul_of_pos_right A1.hη_lt_cat hL_pos
      _ ≤ 1 := A4.hcat_trans s

/-- **Corridor-Stopped Stage Hitting Tail Conditioned on Prefix (`stage_noHit_inCorridor_of_prefix`)**:
Given a prefix `ω_pre : Fin (A4.cumSteps s.val) → Ω` staying inside `arch.InAllCorridors` for all
`t ≤ A4.cumSteps s.val`, bounds the stage-`s` no-hit-in-corridor event on `Fin (A4.N_stage s) → Ω`
by `A4.δ_stage` using `A4.hm_dir_affine_lb` and `adapted_minibatch_azuma_hoeffding_lower_tail`. -/
lemma stage_noHit_inCorridor_of_prefix
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K)
    (ω_pre : Fin (A4.cumSteps s.val) →
      Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hpre_corr : ∀ (t : ℕ) (ht : t ≤ A4.cumSteps s.val),
      arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)) :
    let Ω := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let η := setting.opt.η
    let n_pool := setting.data.n_samples
    let m_b := setting.opt.batchSize
    let θ_start :=
      prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
    let N_s := A4.N_stage s
    let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
    let totalCard : ℝ := (((n_pool ^ m_b) ^ N_s : ℕ) : ℝ)
    let noHitInCorridor : Finset (Fin N_s → Ω) :=
      Finset.univ.filter (fun ω : Fin N_s → Ω =>
        (∀ (k : ℕ) (hk : k ≤ N_s),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) ∧
        ∀ (k : ℕ) (hk : k ≤ N_s),
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
    ∑ ω : Fin N_s → Ω, P_N ω = 1 ∧
    A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start ∧
    0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
    (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
      arch.s_pos_of s θ_start ∧
    (noHitInCorridor.card : ℝ) / totalCard = ∑ ω ∈ noHitInCorridor, P_N ω ∧
    (noHitInCorridor.card : ℝ) / totalCard ≤
      Real.exp (-((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 /
        (2 * (A4.stepSubGaussianRadius s) ^ 2))) ∧
    (noHitInCorridor.card : ℝ) / totalCard ≤ A4.δ_stage := by
  intro Ω η n_pool m_b θ_start N_s P_N totalCard noHitInCorridor
  have hη : 0 < η := A1.hη_pos
  have hn_pos : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n_pool m_b
  have hp_nn : ∀ B : Ω, 0 ≤ p B := finitePoolBatchProb_nonneg n_pool m_b
  have hp_sum : ∑ B : Ω, p B = 1 := finitePoolBatchProb_sum_eq_one hn_pos
  have hP_sum : ∑ ω : Fin N_s → Ω, P_N ω = 1 := prodProb_sum_eq_one hp_sum N_s
  have htrans_η : η * A4.L_trans s < 1 := htrans_η_lt_one A1 A4 s
  have hentry_floor : A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start :=
    A4.hm_entry s θ_start (hpre_corr (A4.cumSteps s.val) le_rfl s)
  have hseed_surv :
      0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤ arch.s_pos_of s θ_start := by
    let s_seq : ℕ → ℝ := fun t => if ht : t ≤ A4.cumSteps s.val then
      arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht) else 0
    have hs0 : A3.δ_init s ≤ s_seq 0 := by simpa [s_seq, prefixStochTraj] using A3.hseed0 s
    have hs_step : ∀ t < A4.cumSteps s.val, (1 - η * A4.L_trans s) * s_seq t ≤ s_seq (t + 1) := fun t ht => by
      have ht_le : t ≤ A4.cumSteps s.val := Nat.le_of_lt ht
      simp only [s_seq, ht_le, Nat.succ_le_of_lt ht, ↓reduceDIte]
      exact A4_derived_hs_surv_loc A4 s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht_le) (ω_pre ⟨t, ht⟩) (hpre_corr t ht_le s)
    have hsurv := Paper.Math.Splitting.Multistage.transverse_seed_survival_from_t0
      (A3.hδ_init_pos s) hs0 hη (A4_L_trans_nn A4 s) htrans_η hs_step
    exact ⟨hsurv.1, by simpa only [s_seq, le_rfl, ↓reduceDIte] using hsurv.2⟩
  have hθ_start_spos : 0 < arch.s_pos_of s θ_start := lt_of_lt_of_le hseed_surv.1 hseed_surv.2
  have hspos_of_corr : ∀ (ω : Fin N_s → Ω) (k : ℕ) (hk : k ≤ N_s),
      (∀ (j : ℕ) (hj : j ≤ k),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω j (le_trans hj hk))) →
      0 < arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) := by
    intro ω k; induction k with
    | zero => intro _ _; simpa [prefixStochTraj] using hθ_start_spos
    | succ k ih =>
      intro hk1 hcorr_k1; have hk_le : k ≤ N_s := Nat.le_of_succ_le hk1
      have hstep := A4_derived_hs_surv_loc A4 s (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk_le)
        (ω ⟨k, Nat.lt_of_succ_le hk1⟩) (hcorr_k1 k (Nat.le_succ k) s)
      dsimp [prefixStochTraj, vanillaStochStep]
      exact lt_of_lt_of_le (mul_pos (sub_pos.mpr htrans_η) (ih hk_le fun j hj => hcorr_k1 j (Nat.le_succ_of_le hj))) hstep
  have hκ_pos : 0 < A4.κ_hit s := lt_of_lt_of_le zero_lt_one (le_max_left 1 _)
  set R_step : ℝ := A4.stepSubGaussianRadius s
  have hR_pos : 0 < R_step := mul_pos hη hκ_pos
  have hN_ge1 : 1 ≤ N_s := (cumSteps_properties A4).2.2.1 s
  set μ_step : ℝ := η * A4.β_s s
  let Y : Fin N_s → (Fin N_s → Ω) → ℝ := fun k ω =>
    let θ_k := prefixStochTraj (vanillaStochStep setting) θ_start ω k.val (Nat.le_of_lt k.isLt)
    if (∀ (j : ℕ) (hj : j ≤ k.val),
          arch.InAllCorridors
            (prefixStochTraj (vanillaStochStep setting) θ_start ω j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
        arch.stageMarginObs s θ_k < arch.γ₀
    then
      arch.stageMarginObs s (vanillaCESGDStep setting (ω k) θ_k) - arch.stageMarginObs s θ_k
    else μ_step
  have hadapt : ∀ (k : Fin N_s) (ω₁ ω₂ : Fin N_s → Ω),
      (∀ j : Fin N_s, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂ := by
    intro k ω₁ ω₂ hEq
    have hpref : ∀ (j : ℕ) (hj : j ≤ k.val),
        prefixStochTraj (vanillaStochStep setting) θ_start ω₁ j (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
          prefixStochTraj (vanillaStochStep setting) θ_start ω₂ j (Nat.le_trans hj (Nat.le_of_lt k.isLt)) :=
      fun j hj => prefixStochTraj_congr (vanillaStochStep setting) θ_start j
        (Nat.le_trans hj (Nat.le_of_lt k.isLt)) fun r hr => hEq r (le_trans (Nat.le_of_lt hr) hj)
    have hiff :
        ((∀ (j : ℕ) (hj : j ≤ k.val),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω₁ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
          arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω₁ k.val
            (Nat.le_of_lt k.isLt)) < arch.γ₀) ↔
        ((∀ (j : ℕ) (hj : j ≤ k.val),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω₂ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
          arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω₂ k.val
            (Nat.le_of_lt k.isLt)) < arch.γ₀) := by
      constructor <;> rintro ⟨hc, hm⟩
      · exact ⟨fun j hj => by rw [← hpref j hj]; exact hc j hj, by rw [← hpref k.val le_rfl]; exact hm⟩
      · exact ⟨fun j hj => by rw [hpref j hj]; exact hc j hj, by rw [hpref k.val le_rfl]; exact hm⟩
    dsimp [Y]
    by_cases h1 :
        (∀ (j : ℕ) (hj : j ≤ k.val),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω₁ j
            (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
        arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω₁ k.val
          (Nat.le_of_lt k.isLt)) < arch.γ₀
    · rw [ite_eq_left h1, ite_eq_left (hiff.mp h1), hpref k.val le_rfl, hEq k le_rfl]
    · rw [ite_eq_right h1, ite_eq_right (fun h2 => h1 (hiff.mpr h2))]
  have hcond : ∀ (k : Fin N_s) (ω_loc : Fin N_s → Ω),
      ∃ (X : Fin n_pool → ℝ) (c_curv : ℝ),
        (∀ u : Fin n_pool, |X u| ≤ R_step) ∧
        μ_step ≤ (n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, X u - c_curv ∧
        (∀ B : Ω, (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤
          Y k (Function.update ω_loc k B)) := by
    intro k ω_loc
    have hupd : ∀ (u : Ω) (j : ℕ) (hj : j ≤ k.val),
        prefixStochTraj (vanillaStochStep setting) θ_start (Function.update ω_loc k u) j
            (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
          prefixStochTraj (vanillaStochStep setting) θ_start ω_loc j
            (Nat.le_trans hj (Nat.le_of_lt k.isLt)) := fun u j hj =>
      prefixStochTraj_congr (vanillaStochStep setting) θ_start j
        (Nat.le_trans hj (Nat.le_of_lt k.isLt)) fun r hr =>
          Function.update_of_ne (fun h => by have : r.val = k.val := congrArg Fin.val h; omega) u ω_loc
    set θ_k := prefixStochTraj (vanillaStochStep setting) θ_start ω_loc k.val (Nat.le_of_lt k.isLt)
    by_cases hok :
        (∀ (j : ℕ) (hj : j ≤ k.val),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω_loc j
            (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
        arch.stageMarginObs s θ_k < arch.γ₀
    · have hθ_k_act : arch.InStageActive s θ_k := hok.1 k.val le_rfl s
      have hspos_k : 0 < arch.s_pos_of s θ_k :=
        hspos_of_corr ω_loc k.val (Nat.le_of_lt k.isLt) hok.1
      have heval : ∀ u : Ω,
          Y k (Function.update ω_loc k u) =
            arch.stageMarginObs s (vanillaCESGDStep setting u θ_k) - arch.stageMarginObs s θ_k := by
        intro u
        have hok_u :
            (∀ (j : ℕ) (hj : j ≤ k.val),
              arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start
                (Function.update ω_loc k u) j (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
            arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start
              (Function.update ω_loc k u) k.val (Nat.le_of_lt k.isLt)) < arch.γ₀ :=
          ⟨fun j hj => by rw [hupd u j hj]; exact hok.1 j hj,
           by rw [hupd u k.val le_rfl]; exact hok.2⟩
        dsimp [Y]; rw [ite_eq_left hok_u, hupd u k.val le_rfl, Function.update_self]
      obtain ⟨X, c_curv, hX, hmean_le, hstep_lb⟩ :=
        A4.hm_dir_affine_lb s θ_k hθ_k_act hspos_k hok.2
      have hcoh_le : μ_step ≤
          η * inner ℝ (A4.u_dir s θ_k)
            (vecMean (uniformPoolProb n_pool) (arch.g_pool_of s θ_k)) :=
        mul_le_mul_of_nonneg_left (A4.hcoh_sig s θ_k hθ_k_act hspos_k hok.2) hη.le
      exact ⟨X, c_curv, hX, hcoh_le.trans hmean_le,
        fun B => by rw [heval B]; exact hstep_lb B⟩
    · have heval : ∀ u : Ω, Y k (Function.update ω_loc k u) = μ_step := by
        intro u
        have hnot_u : ¬ ((∀ (j : ℕ) (hj : j ≤ k.val),
              arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start
                (Function.update ω_loc k u) j (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ∧
            arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start
              (Function.update ω_loc k u) k.val (Nat.le_of_lt k.isLt)) < arch.γ₀) := by
          rintro ⟨hc, hm⟩; apply hok
          exact ⟨fun j hj => by rw [← hupd u j hj]; exact hc j hj,
            by rw [hupd u k.val le_rfl] at hm; exact hm⟩
        dsimp [Y]; rw [ite_eq_right hnot_u]
      exact ⟨fun _ => 0, -μ_step, fun _ => by simp [hR_pos.le], by simp,
        fun B => by rw [heval B]; simp⟩
  set Δ_tot : ℝ := (N_s : ℝ) * (η * (A4.β_s s / 2))
  have hβ_pos : 0 < A4.β_s s := A4.hβ_s_pos s
  have hrate2_pos : 0 < η * (A4.β_s s / 2) := by positivity
  have hΔ_nn : 0 ≤ Δ_tot := by positivity
  have hgap_le_Δ : arch.γ₀ - A4.stageEntryFloor s ≤ Δ_tot := by
    have hceil_le : Nat.ceil ((arch.γ₀ - A4.stageEntryFloor s) / (η * (A4.β_s s / 2))) ≤ N_s :=
      le_trans (le_max_right 1 _) (A4_hN_drift A4 s)
    exact (div_le_iff₀ hrate2_pos).mp (le_trans (Nat.le_ceil _) (by exact_mod_cast hceil_le))
  have hfail_dev : ∀ ω ∈ noHitInCorridor, ∑ k : Fin N_s, Y k ω ≤ (N_s : ℝ) * μ_step - Δ_tot := by
    intro ω hω; rcases (Finset.mem_filter.mp hω).2 with ⟨hcorr_ω, hnohit_ω⟩
    have htele : ∀ (m : ℕ) (hm : m ≤ N_s), ∑ k : Fin m, Y ⟨k.val, lt_of_lt_of_le k.isLt hm⟩ ω =
        arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω m hm) - arch.stageMarginObs s θ_start := by
      intro m; induction m with
      | zero => intro _; simp [prefixStochTraj]
      | succ m ihm =>
        intro hm1; have hm_le : m ≤ N_s := Nat.le_of_succ_le hm1
        rw [Fin.sum_univ_castSucc]
        change (∑ k : Fin m, Y ⟨k.val, lt_of_lt_of_le k.isLt hm_le⟩ ω) + Y ⟨m, hm1⟩ ω = _
        rw [ihm hm_le]
        have hok_m : (∀ (j : ℕ) (hj : j ≤ m), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω j (Nat.le_trans hj hm_le))) ∧
            arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω m hm_le) < arch.γ₀ :=
          ⟨fun j hj => hcorr_ω j (Nat.le_trans hj hm_le), hnohit_ω m hm_le⟩
        have hYm : Y ⟨m, hm1⟩ ω = arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω (m + 1) hm1) -
            arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω m hm_le) := by
          dsimp [Y]; rw [ite_eq_left hok_m]; rfl
        rw [hYm]; ring
    have hsum_eq := htele N_s le_rfl; have hlt_end := hnohit_ω N_s le_rfl
    have hμ_sub : (N_s : ℝ) * μ_step - Δ_tot = Δ_tot := by dsimp [μ_step, Δ_tot]; ring
    linarith
  have htail := adapted_minibatch_azuma_hoeffding_lower_tail hn_pos setting.opt.hbatchSize hN_ge1
    Y hR_pos hΔ_nn hadapt hcond noHitInCorridor hfail_dev
  have hcard_eq : (noHitInCorridor.card : ℝ) / totalCard = ∑ ω ∈ noHitInCorridor, P_N ω := by
    dsimp [P_N, totalCard]; simp_rw [prodProb_finitePoolBatchProb_eq n_pool m_b N_s]; rw [Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]
  have hN_pos : (0 : ℝ) < (N_s : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN_ge1)
  have hexp_simp : -((m_b : ℝ) * Δ_tot ^ 2 / (2 * (N_s : ℝ) * R_step ^ 2)) =
      -((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * R_step ^ 2)) := by
    dsimp [Δ_tot]; field_simp [hN_pos.ne', hR_pos.ne']
  rw [hexp_simp] at htail
  have hnoHit_prob : (noHitInCorridor.card : ℝ) / totalCard ≤
      Real.exp (-((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * R_step ^ 2))) := by
    rw [hcard_eq]; exact htail
  have htail_le_δ :
      Real.exp (-((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * R_step ^ 2))) ≤ A4.δ_stage := by
    set δ' : ℝ := min A4.δ_stage 1; have hδ'_pos : 0 < δ' := lt_min A4.hδ_stage_pos zero_lt_one
    have hN_conf' : 2 * R_step ^ 2 * Real.log (1 / δ') / ((m_b : ℝ) * (η * (A4.β_s s / 2)) ^ 2) ≤ (N_s : ℝ) := by
      by_cases hδ1 : A4.δ_stage ≤ 1
      · dsimp only [δ']; rw [min_eq_left hδ1]
        change 2 * (setting.opt.η * A4.κ_hit s) ^ 2 * Real.log (1 / A4.δ_stage) /
          ((setting.opt.batchSize : ℝ) * (setting.opt.η * (A4.β_s s / 2)) ^ 2) ≤ (A4.N_stage s : ℝ)
        exact (Nat.le_ceil _).trans (by exact_mod_cast (le_max_right _ _ : _ ≤ A4.N_stage s))
      · dsimp only [δ']; rw [min_eq_right (le_of_not_ge hδ1), div_one, Real.log_one, mul_zero, zero_div]; exact Nat.cast_nonneg _
    have hm_pos : (0 : ℝ) < (m_b : ℝ) := by
      exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one setting.opt.hbatchSize)
    have hmul1 : 2 * R_step ^ 2 * Real.log (1 / δ') ≤ (N_s : ℝ) * ((m_b : ℝ) * (η * (A4.β_s s / 2)) ^ 2) :=
      (div_le_iff₀ (by positivity : 0 < (m_b : ℝ) * (η * (A4.β_s s / 2)) ^ 2)).mp hN_conf'
    have hlog_le : Real.log (1 / δ') ≤ (m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * R_step ^ 2) := by
      rw [le_div_iff₀ (by positivity : 0 < 2 * R_step ^ 2)]; linarith
    have hneg_le : -((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * R_step ^ 2)) ≤ Real.log δ' := by
      have hlog_inv : Real.log (1 / δ') = -Real.log δ' := by rw [one_div, Real.log_inv]
      linarith
    exact ((Real.exp_le_exp.mpr hneg_le).trans_eq (Real.exp_log hδ'_pos)).trans (min_le_left _ _)
  exact ⟨hP_sum, hentry_floor, hseed_surv.1, hseed_surv.2, hcard_eq, hnoHit_prob, hnoHit_prob.trans htail_le_δ⟩

/-- **Lifted Corridor-Conditioned Stage-Hitting Failure Bound (`stage_noHit_inCorridor_prob_le`)**:
Lifts `stage_noHit_inCorridor_of_prefix` from `Fin (A4.N_stage s) → Ω` to the full
`T_tot = A4.totalSteps` product measure on `stageNoHitInCorridorEvent s`. -/
theorem stage_noHit_inCorridor_prob_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    let n_pool := setting.data.n_samples
    let m_b := setting.opt.batchSize
    let Ω := Fin m_b → Fin n_pool
    let T_tot := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    let stageNoHitInCorridorEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T_tot),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
        ∀ (k : ℕ) (hk : k ≤ A4.N_stage s),
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω
              (A4.cumSteps s.val + k)
              (by
                have hcum := cumSteps_properties A4
                have h1 : A4.cumSteps (s.val + 1) ≤ T_tot := by
                  dsimp [T_tot]; rw [← hcum.2.1]; exact hcum.2.2.2.2.2 (Nat.succ_le_of_lt s.isLt)
                have h2 := hcum.2.2.2.1 s
                omega)) < arch.γ₀)
    ∑ ω ∈ stageNoHitInCorridorEvent, P_tot ω ≤ A4.δ_stage := by
  intro n_pool m_b Ω T_tot P_tot stageNoHitInCorridorEvent
  have hn_pos : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hp_nn : ∀ B : Ω, 0 ≤ Paper.Ch5.finitePoolBatchProb n_pool m_b B :=
    finitePoolBatchProb_nonneg n_pool m_b
  have hp_sum : ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B = 1 :=
    finitePoolBatchProb_sum_eq_one hn_pos
  have hcum := cumSteps_properties A4
  set T_s := A4.cumSteps s.val
  set N_s := A4.N_stage s
  have hTnext_le : T_s + N_s ≤ T_tot := by
    have h1 : A4.cumSteps (s.val + 1) ≤ T_tot := by
      dsimp [T_tot]; rw [← hcum.2.1]; exact hcum.2.2.2.2.2 (Nat.succ_le_of_lt s.isLt)
    rw [← hcum.2.2.2.1 s]
    exact h1
  let e := splitStageEquiv Ω hTnext_le
  let P_pre := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_s
  let P_mid := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
  let P_post := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) (T_tot - (T_s + N_s))
  have hP_pre_sum : ∑ ω_pre : Fin T_s → Ω, P_pre ω_pre = 1 := prodProb_sum_eq_one hp_sum T_s
  have hP_post_sum : ∑ ω_post : Fin (T_tot - (T_s + N_s)) → Ω, P_post ω_post = 1 :=
    prodProb_sum_eq_one hp_sum (T_tot - (T_s + N_s))
  have hP_factor : ∀ (ω_pre : Fin T_s → Ω) (ω_mid : Fin N_s → Ω)
      (ω_post : Fin (T_tot - (T_s + N_s)) → Ω),
      P_tot (e (ω_pre, ω_mid, ω_post)) = P_pre ω_pre * P_mid ω_mid * P_post ω_post := by
    intro ω_pre ω_mid ω_post
    dsimp [P_tot, P_pre, P_mid, P_post]
    simp_rw [prodProb_finitePoolBatchProb_eq]
    have hnm_c : ∀ M : ℕ, ((((n_pool ^ m_b) ^ M : ℕ) : ℝ))⁻¹ =
        (((n_pool ^ m_b : ℕ) : ℝ)⁻¹) ^ M := fun M => by rw [Nat.cast_pow, inv_pow]
    rw [hnm_c T_tot, hnm_c T_s, hnm_c N_s, hnm_c (T_tot - (T_s + N_s)),
      ← pow_add, ← pow_add, Nat.add_sub_of_le hTnext_le]
  let noHit_of : (Fin T_s → Ω) → Finset (Fin N_s → Ω) := fun ω_pre =>
    let θ_start := prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre T_s le_rfl
    Finset.univ.filter (fun ω_mid : Fin N_s → Ω =>
      (∀ (k : ℕ) (hk : k ≤ N_s),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω_mid k hk)) ∧
      ∀ (k : ℕ) (hk : k ≤ N_s),
        arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω_mid k hk) <
          arch.γ₀)
  have hmem_imp : ∀ (ω_pre : Fin T_s → Ω) (ω_mid : Fin N_s → Ω)
      (ω_post : Fin (T_tot - (T_s + N_s)) → Ω),
      e (ω_pre, ω_mid, ω_post) ∈ stageNoHitInCorridorEvent →
      (∀ (t : ℕ) (ht : t ≤ T_s),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)) ∧
      ω_mid ∈ noHit_of ω_pre := by
    intro ω_pre ω_mid ω_post hmem
    rcases (Finset.mem_filter.mp hmem).2 with ⟨hcorr, hnohit⟩
    refine ⟨fun t ht => ?_, Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun k hk => ?_, fun k hk => ?_⟩⟩
    · rw [← prefixStochTraj_splitStageEquiv_pre hTnext_le θ₀ ω_pre ω_mid ω_post t ht]
      exact hcorr t (le_trans ht (by omega))
    · rw [← prefixStochTraj_splitStageEquiv_mid hTnext_le θ₀ ω_pre ω_mid ω_post k hk]
      exact hcorr (T_s + k) (by omega)
    · rw [← prefixStochTraj_splitStageEquiv_mid hTnext_le θ₀ ω_pre ω_mid ω_post k hk]
      exact hnohit k hk
  have hflt_univ : stageNoHitInCorridorEvent =
      Finset.univ.filter (fun ω => ω ∈ stageNoHitInCorridorEvent) := by
    ext ω; exact (Finset.mem_filter.trans (and_iff_right (Finset.mem_univ ω))).symm
  rw [hflt_univ, Finset.sum_filter]
  rw [(Equiv.sum_comp e (fun ω => if ω ∈ stageNoHitInCorridorEvent then P_tot ω else 0)).symm,
    Fintype.sum_prod_type]
  calc ∑ ω_pre : Fin T_s → Ω, ∑ x : (Fin N_s → Ω) × (Fin (T_tot - (T_s + N_s)) → Ω),
        (if e (ω_pre, x) ∈ stageNoHitInCorridorEvent then P_tot (e (ω_pre, x)) else 0)
      ≤ ∑ ω_pre : Fin T_s → Ω, P_pre ω_pre *
          (if (∀ (t : ℕ) (ht : t ≤ T_s),
              arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht))
            then ∑ ω_mid ∈ noHit_of ω_pre, P_mid ω_mid else 0) := by
        refine Finset.sum_le_sum fun ω_pre _ => ?_
        rw [Fintype.sum_prod_type]
        by_cases hpre : ∀ (t : ℕ) (ht : t ≤ T_s),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)
        · rw [ite_eq_left hpre]
          have hmid_le : ∀ ω_mid : Fin N_s → Ω,
              (∑ ω_post : Fin (T_tot - (T_s + N_s)) → Ω,
                if e (ω_pre, ω_mid, ω_post) ∈ stageNoHitInCorridorEvent then
                  P_tot (e (ω_pre, ω_mid, ω_post))
                else 0) ≤
              (if ω_mid ∈ noHit_of ω_pre then P_pre ω_pre * P_mid ω_mid else 0) *
                ∑ ω_post : Fin (T_tot - (T_s + N_s)) → Ω, P_post ω_post := by
            intro ω_mid
            by_cases hmid : ω_mid ∈ noHit_of ω_pre
            · simp only [hmid, ↓reduceIte, Finset.mul_sum]
              refine Finset.sum_le_sum fun ω_post _ => ?_
              split_ifs
              · rw [hP_factor]
              · exact mul_nonneg (mul_nonneg (prodProb_nonneg hp_nn T_s ω_pre)
                  (prodProb_nonneg hp_nn N_s ω_mid))
                  (prodProb_nonneg hp_nn (T_tot - (T_s + N_s)) ω_post)
            · refine (Finset.sum_nonpos fun ω_post _ => ?_).trans (by simp [hmid])
              split_ifs with he_mem
              · exact absurd (hmem_imp ω_pre ω_mid ω_post he_mem).2 hmid
              · exact le_rfl
          refine (Finset.sum_le_sum fun ω_mid _ => hmid_le ω_mid).trans ?_
          rw [← Finset.sum_mul, hP_post_sum, mul_one]
          have hflt : Finset.univ.filter (fun ω_mid => ω_mid ∈ noHit_of ω_pre) = noHit_of ω_pre := by
            ext x; exact Finset.mem_filter.trans (and_iff_right (Finset.mem_univ x))
          rw [← Finset.sum_filter, hflt, ← Finset.mul_sum]
        · rw [ite_eq_right hpre, mul_zero]
          refine Finset.sum_nonpos fun ω_mid _ => Finset.sum_nonpos fun ω_post _ => ?_
          split_ifs with he_mem
          · exact absurd (hmem_imp ω_pre ω_mid ω_post he_mem).1 hpre
          · exact le_rfl
    _ ≤ ∑ ω_pre : Fin T_s → Ω, P_pre ω_pre * A4.δ_stage := by
        refine Finset.sum_le_sum fun ω_pre _ => ?_
        refine mul_le_mul_of_nonneg_left ?_ (prodProb_nonneg hp_nn T_s ω_pre)
        split_ifs with hpre
        · have hps := stage_noHit_inCorridor_of_prefix arch A1 A3 A4 s ω_pre hpre
          linarith [hps.2.2.2.2.1, hps.2.2.2.2.2.2]
        · exact A4.hδ_stage_pos.le
    _ = (∑ ω_pre : Fin T_s → Ω, P_pre ω_pre) * A4.δ_stage := (Finset.sum_mul _ _ _).symm
    _ = A4.δ_stage := by rw [hP_pre_sum, one_mul]

/-- **Barrier Retention Failure Bound (`stage_retention_fail_prob_le`)**:
Applies `MinibatchBarrierRetention.minibatch_barrier_retention_lemma` to bound the probability
that a corridor-staying trajectory hits `arch.γ₀` in stage `s` and subsequently drops to
`≤ A4.M_buf s / 2` at some `t₂ ∈ [k, T_tot]` by `A4.δ_ret s`. -/
theorem stage_retention_fail_prob_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (_A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 _A3)
    (s : Fin K) :
    let n_pool := setting.data.n_samples
    let m_b := setting.opt.batchSize
    let Ω := Fin m_b → Fin n_pool
    let T_tot := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    let stageRetentionFailEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T_tot),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
        ∃ (k : ℕ) (hk : k ≤ T_tot),
          arch.γ₀ ≤
            arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) ∧
          ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T_tot),
            k ≤ t₂ ∧
            arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t₂ ht₂) ≤
              A4.M_buf s / 2)
    ∑ ω ∈ stageRetentionFailEvent, P_tot ω ≤ A4.δ_ret s := by
  intro n_pool m_b Ω T_tot P_tot stageRetentionFailEvent
  have hn_pos : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hκ_pos : 0 < A4.κ_hit s := lt_of_lt_of_le zero_lt_one (le_max_left 1 _)
  have hret := minibatch_barrier_retention_lemma hn_pos setting.opt.hbatchSize
    (vanillaStochStep setting) θ₀ (arch.stageMarginObs s) arch.InAllCorridors
    (T := T_tot) (γ₀ := arch.γ₀) (M_buf := A4.M_buf s) (μ_ret := A4.μ_ret s)
    (η := setting.opt.η) (G_ret := A4.κ_hit s) (G_step := A4.κ_pre s)
    (A4.hM_buf_pos s) (A4.hM_buf_le s) (A4.hμ_ret_pos s) A1.hη_pos hκ_pos
    (A4.hstep_quarter s)
    (fun _ θ B _ hcorr hm_ge _ => by
      have hstep := (abs_le.mp (A4_derived_hm_pre_step_loc A4 s θ B (hcorr s))).1
      dsimp [vanillaStochStep]; linarith)
    (fun _ θ _ hcorr hlt => by
      obtain ⟨X, c_curv, hX, hdrift, hlb⟩ := A4.hm_self_affine_lb s θ (hcorr s) hlt
      exact ⟨X, c_curv, hX, hlb, hdrift⟩)
  refine hret.trans_eq ?_
  dsimp [StandingAssumption4_DataLaplacian.δ_ret, T_tot, m_b]
  by_cases hT0 : A4.totalSteps = 0
  · rw [ite_eq_left hT0, hT0]; norm_num
  · rw [ite_eq_right hT0]

end

end
end
end Paper.CoherentFitting
