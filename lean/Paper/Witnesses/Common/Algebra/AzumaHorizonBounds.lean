module

public import Paper.Assumptions.A4.DataLaplacian
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Algebra.AzumaHorizonBounds — Shared A4 Tail & Horizon Step Bounds

Reusable numeric discharge lemmas shared across all constructive witnesses (`TwoClassReLU`,
`ThreeClassNoisyReLU`, `TwoClassTanh`, `TwoStageTanh`):
- `witness_delta_corridor_le`: `A4.δ_corridor ≤ (A4.M_cone : ℝ) * Real.exp (-E_c)`
- `witness_delta_ret_le`: `A4.δ_ret s ≤ ((T_hi : ℝ) ^ 2 / 2) * Real.exp (-E_r)`
- `witness_delta_noisy_le`: `A4.δ_noisy ≤ Real.exp (-E_n)`
- `witness_canonicalStageStepCount_le_of_bounds`: per-stage `canonicalStageStepCount` upper bound
- `witness_canonicalCumSteps_le_of_bounds` / `witness_canonicalCumSteps_K_le_of_bounds`:
  horizon-wide `canonicalCumSteps` bounds from `κ_hit` and `Real.log (1 / δ_stage)` caps
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Azuma–Hoeffding Tail Bounds (`δ_corridor`, `δ_ret`, `δ_noisy`) -/

/-- Discharges `A4.δ_corridor ≤ (A4.M_cone : ℝ) * Real.exp (-E_c)` from `A4.totalSteps ≤ T_hi`
and an explicit lower bound `E_c` on the Azuma first-exit exponent. -/
lemma witness_delta_corridor_le
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    {T_hi : ℕ} {E_c : ℝ} (hT : A4.totalSteps ≤ T_hi)
    (hE : E_c ≤ (setting.opt.batchSize : ℝ) * A4.Δ_cone_eff ^ 2 /
      (2 * (T_hi : ℝ) * (setting.opt.η * A4.G_cone) ^ 2)) :
    A4.δ_corridor ≤ (A4.M_cone : ℝ) * Real.exp (-E_c) := by
  dsimp only [StandingAssumption4_DataLaplacian.δ_corridor]
  split_ifs with hT0
  · exact mul_nonneg (Nat.cast_nonneg _) (Real.exp_pos _).le
  · have hT_real_pos : (0 : ℝ) < (A4.totalSteps : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hT0)
    have hT_real_le : (A4.totalSteps : ℝ) ≤ (T_hi : ℝ) := by exact_mod_cast hT
    have hη_pos : 0 < setting.opt.η := A1.hη_pos
    have hG_pos : 0 < A4.G_cone := A4.hG_cone_pos
    have hnum_nn : 0 ≤ (setting.opt.batchSize : ℝ) * A4.Δ_cone_eff ^ 2 := by positivity
    have hden_pos : 0 < 2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.G_cone) ^ 2 := by positivity
    have hden_le : 2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.G_cone) ^ 2 ≤
        2 * (T_hi : ℝ) * (setting.opt.η * A4.G_cone) ^ 2 := by gcongr
    have hexp_le : E_c ≤ (setting.opt.batchSize : ℝ) * A4.Δ_cone_eff ^ 2 /
        (2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.G_cone) ^ 2) :=
      hE.trans (div_le_div_of_nonneg_left hnum_nn hden_pos hden_le)
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg hexp_le)) (Nat.cast_nonneg _)

/-- Discharges `A4.δ_ret s ≤ ((T_hi : ℝ) ^ 2 / 2) * Real.exp (-E_r)` from `A4.totalSteps ≤ T_hi`,
`A4.κ_hit s ≤ κ_hi`, and an explicit lower bound `E_r` on the retention exponent. -/
lemma witness_delta_ret_le
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) {T_hi : ℕ} {κ_hi E_r : ℝ}
    (hT : A4.totalSteps ≤ T_hi) (hκ : A4.κ_hit s ≤ κ_hi)
    (hE : E_r ≤ (setting.opt.batchSize : ℝ) * A4.μ_ret s * A4.M_buf s /
      (2 * setting.opt.η * κ_hi ^ 2)) :
    A4.δ_ret s ≤ ((T_hi : ℝ) ^ 2 / 2) * Real.exp (-E_r) := by
  dsimp only [StandingAssumption4_DataLaplacian.δ_ret]
  split_ifs with hT0
  · exact mul_nonneg (by positivity) (Real.exp_pos _).le
  · have hT_real_le : (A4.totalSteps : ℝ) ≤ (T_hi : ℝ) := by exact_mod_cast hT
    have hη_pos : 0 < setting.opt.η := A1.hη_pos
    have hμ_pos : 0 < A4.μ_ret s := A4.hμ_ret_pos s
    have hM_pos : 0 < A4.M_buf s := A4.hM_buf_pos s
    have hκ_pos : 0 < A4.κ_hit s := lt_of_lt_of_le zero_lt_one (le_max_left 1 (arch.κ_hit_sup s))
    have hnum_nn : 0 ≤ (setting.opt.batchSize : ℝ) * A4.μ_ret s * A4.M_buf s := by positivity
    have hden_pos : 0 < 2 * setting.opt.η * (A4.κ_hit s) ^ 2 := by positivity
    have hκ_sq : (A4.κ_hit s) ^ 2 ≤ κ_hi ^ 2 := pow_le_pow_left₀ hκ_pos.le hκ 2
    have hden_le : 2 * setting.opt.η * (A4.κ_hit s) ^ 2 ≤ 2 * setting.opt.η * κ_hi ^ 2 := by gcongr
    have hexp_le : E_r ≤ (setting.opt.batchSize : ℝ) * A4.μ_ret s * A4.M_buf s /
        (2 * setting.opt.η * (A4.κ_hit s) ^ 2) :=
      hE.trans (div_le_div_of_nonneg_left hnum_nn hden_pos hden_le)
    exact mul_le_mul (by gcongr : ((A4.totalSteps : ℝ) ^ 2 / 2) ≤ ((T_hi : ℝ) ^ 2 / 2))
      (Real.exp_le_exp.mpr (neg_le_neg hexp_le)) (Real.exp_pos _).le (by positivity)

/-- Discharges `A4.δ_noisy ≤ Real.exp (-E_n)` from `A4.totalSteps ≤ T_hi`, `A4.L_noisy_ball ≤ L_hi`,
a positive noisy gap floor `0 < Δ_lo ≤ Δ_noisy`, and an explicit exponent lower bound `E_n`. -/
lemma witness_delta_noisy_le
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    {T_hi : ℕ} {L_hi Δ_lo E_n : ℝ}
    (hT : A4.totalSteps ≤ T_hi) (hL : A4.L_noisy_ball ≤ L_hi) (hΔ_pos : 0 < Δ_lo)
    (hΔ : Δ_lo ≤ (arch.γ_mem - arch.m_noisy_of θ₀) -
      (A4.totalSteps : ℝ) * (setting.opt.η * A4.β_noisy))
    (hE : E_n ≤ (setting.opt.batchSize : ℝ) * Δ_lo ^ 2 /
      (2 * (T_hi : ℝ) * (setting.opt.η * L_hi) ^ 2)) :
    A4.δ_noisy ≤ Real.exp (-E_n) := by
  dsimp only [StandingAssumption4_DataLaplacian.δ_noisy]
  split_ifs with hT0
  · exact (Real.exp_pos _).le
  · have hT_real_pos : (0 : ℝ) < (A4.totalSteps : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hT0)
    have hT_real_le : (A4.totalSteps : ℝ) ≤ (T_hi : ℝ) := by exact_mod_cast hT
    have hη_pos : 0 < setting.opt.η := A1.hη_pos
    have hL_pos : 0 < A4.L_noisy_ball := lt_of_lt_of_le zero_lt_one (le_max_left 1 arch.L_noisy_sup)
    have hL_sq : (setting.opt.η * A4.L_noisy_ball) ^ 2 ≤ (setting.opt.η * L_hi) ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hη_pos.le hL_pos.le) (mul_le_mul_of_nonneg_left hL hη_pos.le) 2
    have hΔ_sq : Δ_lo ^ 2 ≤ ((arch.γ_mem - arch.m_noisy_of θ₀) -
        (A4.totalSteps : ℝ) * (setting.opt.η * A4.β_noisy)) ^ 2 :=
      pow_le_pow_left₀ hΔ_pos.le hΔ 2
    have hnum_le : (setting.opt.batchSize : ℝ) * Δ_lo ^ 2 ≤ (setting.opt.batchSize : ℝ) *
        ((arch.γ_mem - arch.m_noisy_of θ₀) - (A4.totalSteps : ℝ) * (setting.opt.η * A4.β_noisy)) ^ 2 :=
      mul_le_mul_of_nonneg_left hΔ_sq (Nat.cast_nonneg _)
    have hden_pos : 0 < 2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.L_noisy_ball) ^ 2 := by positivity
    have hden_le : 2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.L_noisy_ball) ^ 2 ≤
        2 * (T_hi : ℝ) * (setting.opt.η * L_hi) ^ 2 := by gcongr
    have hexp_le : E_n ≤ (setting.opt.batchSize : ℝ) * ((arch.γ_mem - arch.m_noisy_of θ₀) -
          (A4.totalSteps : ℝ) * (setting.opt.η * A4.β_noisy)) ^ 2 /
        (2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.L_noisy_ball) ^ 2) :=
      hE.trans (div_le_div₀ (by positivity) hnum_le hden_pos hden_le)
    exact Real.exp_le_exp.mpr (neg_le_neg hexp_le)

/-! ## Section 2: `canonicalStageStepCount` & `canonicalCumSteps` Bounds -/

private lemma canonicalCumSteps_succ_eq_of_lt {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (m_entry β_s κ_hit : Fin K → ℝ)
    (δ_stage : ℝ) (k : ℕ) (hk : k < K) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage (k + 1) =
      canonicalCumSteps arch m_entry β_s κ_hit δ_stage k +
        canonicalStageStepCount arch m_entry β_s κ_hit δ_stage ⟨k, hk⟩ := by
  dsimp only [canonicalCumSteps, canonicalStageStepCount]; rw [dite_eq_left hk]

private lemma canonicalCumSteps_succ_eq_of_not_lt {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (m_entry β_s κ_hit : Fin K → ℝ)
    (δ_stage : ℝ) (k : ℕ) (hnk : ¬ k < K) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage (k + 1) =
      canonicalCumSteps arch m_entry β_s κ_hit δ_stage k := by
  dsimp only [canonicalCumSteps]; rw [dite_eq_right hnk]

/-- Per-stage bound `canonicalStageStepCount arch m_entry β_s κ_hit δ_stage s ≤ N_ub` from
upper bounds `κ_hit s ≤ κ_hi`, `Real.log (1 / δ_stage) ≤ log_ub`, and drift/confidence bounds
(without manually unfolding `Nat.ceil`). -/
lemma witness_canonicalStageStepCount_le_of_bounds
    {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ) (s : Fin K)
    {κ_hi log_ub : ℝ} {N_ub : ℕ}
    (hN_pos : 1 ≤ N_ub) (hη_pos : 0 < setting.opt.η) (hβ_pos : 0 < β_s s)
    (hκ_nn : 0 ≤ κ_hit s) (hκ_le : κ_hit s ≤ κ_hi) (hlog : Real.log (1 / δ_stage) ≤ log_ub)
    (hdrift : arch.γ₀ - m_entry s ≤ (N_ub : ℝ) * (setting.opt.η * (β_s s / 2)))
    (hconf : 2 * (setting.opt.η * κ_hi) ^ 2 * log_ub ≤
      (N_ub : ℝ) * ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2)) :
    canonicalStageStepCount arch m_entry β_s κ_hit δ_stage s ≤ N_ub := by
  dsimp only [canonicalStageStepCount, Paper.Math.Splitting.Multistage.discreteStageStepCount]
  have hηβ_pos : 0 < setting.opt.η * (β_s s / 2) := by positivity
  have hm_pos : (0 : ℝ) < (setting.opt.batchSize : ℝ) :=
    Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one setting.opt.hbatchSize)
  have hdenom_pos : 0 < (setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2 := by positivity
  refine max_le (max_le hN_pos (Nat.ceil_le.mpr ((div_le_iff₀ hηβ_pos).mpr hdrift))) (Nat.ceil_le.mpr ?_)
  rw [div_le_iff₀ hdenom_pos]
  have hκ_sq : (setting.opt.η * κ_hit s) ^ 2 ≤ (setting.opt.η * κ_hi) ^ 2 :=
    pow_le_pow_left₀ (mul_nonneg hη_pos.le hκ_nn) (mul_le_mul_of_nonneg_left hκ_le hη_pos.le) 2
  by_cases hlog_nn : 0 ≤ Real.log (1 / δ_stage)
  · calc 2 * (setting.opt.η * κ_hit s) ^ 2 * Real.log (1 / δ_stage)
        ≤ 2 * (setting.opt.η * κ_hi) ^ 2 * Real.log (1 / δ_stage) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hκ_sq (by norm_num)) hlog_nn
      _ ≤ 2 * (setting.opt.η * κ_hi) ^ 2 * log_ub := mul_le_mul_of_nonneg_left hlog (by positivity)
      _ ≤ (N_ub : ℝ) * ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2) := hconf
  · exact (mul_nonpos_of_nonneg_of_nonpos (by positivity) (not_le.mp hlog_nn).le).trans (by positivity)

/-- Bounds `canonicalCumSteps arch m_entry β_s κ_hit δ_stage k ≤ T_ub` from per-stage bounds
on `κ_hit s`, `Real.log (1 / δ_stage)`, and `(∑ s : Fin K, if s.val < k then N_ub s else 0) ≤ T_ub`. -/
lemma witness_canonicalCumSteps_le_of_bounds
    {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ)
    {κ_hi : Fin K → ℝ} {log_ub : ℝ} {N_ub : Fin K → ℕ} {T_ub : ℕ}
    (hN_pos : ∀ s : Fin K, 1 ≤ N_ub s) (hη_pos : 0 < setting.opt.η) (hβ_pos : ∀ s : Fin K, 0 < β_s s)
    (hκ_nn : ∀ s : Fin K, 0 ≤ κ_hit s) (hκ_le : ∀ s : Fin K, κ_hit s ≤ κ_hi s)
    (hlog : Real.log (1 / δ_stage) ≤ log_ub)
    (hdrift : ∀ s : Fin K, arch.γ₀ - m_entry s ≤ (N_ub s : ℝ) * (setting.opt.η * (β_s s / 2)))
    (hconf : ∀ s : Fin K, 2 * (setting.opt.η * κ_hi s) ^ 2 * log_ub ≤
      (N_ub s : ℝ) * ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2))
    (k : ℕ) (hT_sum : (∑ s : Fin K, if s.val < k then N_ub s else 0) ≤ T_ub) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage k ≤ T_ub := by
  have hsum : ∀ m : ℕ, canonicalCumSteps arch m_entry β_s κ_hit δ_stage m ≤
      ∑ s : Fin K, if s.val < m then N_ub s else 0 := by
    intro m
    induction m with
    | zero => dsimp only [canonicalCumSteps]; exact Nat.zero_le _
    | succ m ih =>
      by_cases hm : m < K
      · rw [canonicalCumSteps_succ_eq_of_lt arch m_entry β_s κ_hit δ_stage m hm]
        have hstage := witness_canonicalStageStepCount_le_of_bounds arch m_entry β_s κ_hit δ_stage
          ⟨m, hm⟩ (hN_pos ⟨m, hm⟩) hη_pos (hβ_pos ⟨m, hm⟩) (hκ_nn ⟨m, hm⟩) (hκ_le ⟨m, hm⟩)
          hlog (hdrift ⟨m, hm⟩) (hconf ⟨m, hm⟩)
        have hsum_eq : (∑ s : Fin K, if s.val < m + 1 then N_ub s else 0) =
            (∑ s : Fin K, if s.val < m then N_ub s else 0) + N_ub ⟨m, hm⟩ := by
          have hsplit : ∀ s : Fin K, (if s.val < m + 1 then N_ub s else 0) =
              (if s.val < m then N_ub s else 0) + (if s = ⟨m, hm⟩ then N_ub s else 0) := by
            intro s
            by_cases h1 : s.val < m
            · have h3 : s ≠ ⟨m, hm⟩ := fun h => by
                have hv := congrArg Fin.val h; dsimp at hv; omega
              simp [h1, show s.val < m + 1 by omega, h3]
            · by_cases h2 : s = ⟨m, hm⟩
              · subst h2; simp
              · have h3 : ¬ (s.val < m + 1) := fun hlt => h2 (Fin.ext (by change s.val = m; omega))
                simp [h1, h2, h3]
          rw [Finset.sum_congr rfl fun s _ => hsplit s, Finset.sum_add_distrib, Finset.sum_ite_eq']
          simp [Finset.mem_univ]
        rw [hsum_eq]; exact Nat.add_le_add ih hstage
      · rw [canonicalCumSteps_succ_eq_of_not_lt arch m_entry β_s κ_hit δ_stage m hm]
        have hsum_eq : (∑ s : Fin K, if s.val < m + 1 then N_ub s else 0) =
            ∑ s : Fin K, if s.val < m then N_ub s else 0 := by
          refine Finset.sum_congr rfl fun s _ => ?_
          have hiff : s.val < m + 1 ↔ s.val < m := by
            have hs := s.isLt; constructor <;> intro h <;> omega
          simp [hiff]
        rw [hsum_eq]; exact ih
  exact (hsum k).trans hT_sum

/-- Specialization of `witness_canonicalCumSteps_le_of_bounds` at `k = K`, using
`(∑ s : Fin K, N_ub s) ≤ T_ub` directly without an `if`. -/
lemma witness_canonicalCumSteps_K_le_of_bounds
    {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ)
    {κ_hi : Fin K → ℝ} {log_ub : ℝ} {N_ub : Fin K → ℕ} {T_ub : ℕ}
    (hN_pos : ∀ s : Fin K, 1 ≤ N_ub s) (hη_pos : 0 < setting.opt.η) (hβ_pos : ∀ s : Fin K, 0 < β_s s)
    (hκ_nn : ∀ s : Fin K, 0 ≤ κ_hit s) (hκ_le : ∀ s : Fin K, κ_hit s ≤ κ_hi s)
    (hlog : Real.log (1 / δ_stage) ≤ log_ub)
    (hdrift : ∀ s : Fin K, arch.γ₀ - m_entry s ≤ (N_ub s : ℝ) * (setting.opt.η * (β_s s / 2)))
    (hconf : ∀ s : Fin K, 2 * (setting.opt.η * κ_hi s) ^ 2 * log_ub ≤
      (N_ub s : ℝ) * ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2))
    (hT_sum : (∑ s : Fin K, N_ub s) ≤ T_ub) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage K ≤ T_ub := by
  refine witness_canonicalCumSteps_le_of_bounds arch m_entry β_s κ_hit δ_stage
    hN_pos hη_pos hβ_pos hκ_nn hκ_le hlog hdrift hconf K ?_
  rw [Finset.sum_congr rfl fun s _ => ite_eq_left s.isLt]
  exact hT_sum

end
end
end Paper.CoherentFitting
