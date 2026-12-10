module

public import Paper.Derived.PointLocal
import Mathlib.Tactic

/-!
# Paper.Derived.TubeStay — Layer 2b.1: Cumulative Step & Tube-Residence Bounds

Cumulative step monotonicity, stochastic first-exit horizon tube propagation, and
deterministic trajectory ball stay derived from `Paper.Assumptions` and `Paper.Derived.PointLocal`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma A4_hN_drift
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    Paper.Math.Splitting.Multistage.discreteStageStepCount
      arch.γ₀ setting.opt.η (A4.stageEntryFloor s) (A4.β_s s / 4) ≤ A4.N_stage s :=
  le_max_left _ _

lemma A4_hN_conf
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    2 * (A4.stepSubGaussianRadius s) ^ 2 * Real.log (1 / A4.δ_stage) /
        (setting.opt.η * (A4.β_s s / 4)) ^ 2 ≤
      (A4.N_stage s : ℝ) :=
  (Nat.le_ceil _).trans (by exact_mod_cast (le_max_right _ _ : _ ≤ A4.N_stage s))

lemma cumSteps_properties
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    A4.cumSteps 0 = 0 ∧
    A4.cumSteps K = A4.totalSteps ∧
    (∀ s : Fin K, 1 ≤ A4.N_stage s) ∧
    (∀ s : Fin K, A4.cumSteps (s.val + 1) = A4.cumSteps s.val + A4.N_stage s) ∧
    (∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1)) ∧
    (∀ {a b : ℕ}, a ≤ b → A4.cumSteps a ≤ A4.cumSteps b) := by
  have h0 : A4.cumSteps 0 = 0 := rfl
  have hK : A4.cumSteps K = A4.totalSteps := rfl
  have hN1 : ∀ s : Fin K, 1 ≤ A4.N_stage s := fun s =>
    le_trans (le_max_left 1 _) (A4_hN_drift A4 s)
  have hsucc : ∀ s : Fin K, A4.cumSteps (s.val + 1) = A4.cumSteps s.val + A4.N_stage s := by
    intro s
    dsimp [StandingAssumption4_DataLaplacian.cumSteps, canonicalCumSteps,
      StandingAssumption4_DataLaplacian.N_stage, canonicalStageStepCount]
    simp only [s.isLt, ↓reduceIte]
  have hlt : ∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1) := fun s => by
    rw [hsucc s]
    have := hN1 s
    omega
  have hstep_le : ∀ k : ℕ, A4.cumSteps k ≤ A4.cumSteps (k + 1) := by
    intro k
    dsimp [StandingAssumption4_DataLaplacian.cumSteps, canonicalCumSteps]
    split_ifs <;> omega
  have hmono : ∀ {a b : ℕ}, a ≤ b → A4.cumSteps a ≤ A4.cumSteps b := by
    intro a b hab
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
    induction d with
    | zero => simp
    | succ d ih =>
      rw [← Nat.add_assoc]
      exact (ih (Nat.le_add_right a d)).trans (hstep_le (a + d))
  exact ⟨h0, hK, hN1, hsucc, hlt, hmono⟩

lemma A4_TubeStayInv_zero
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    A4.TubeStayInv s 0 θ₀ := by
  dsimp [StandingAssumption4_DataLaplacian.TubeStayInv]
  split_ifs with hstab
  · exact hstab.2
  · simp

/-- First-exit horizon tube propagation (`totalSteps + 2 ≤ τ_exit`) along any stochastic prefix
trajectory starting at `start_step` inside the step-`start_step` ball/tube budgets. -/
lemma prefixStochTraj_inStageActive
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    {start_step N : ℕ} (hN_budget : start_step + N ≤ A4.totalSteps + 2)
    (θ_start : VanillaParams setting.model)
    (hball0 :
      ‖vanillaParamsToEuclid θ_start - vanillaParamsToEuclid arch.θ_ref‖ ≤
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          (start_step : ℝ) * (setting.opt.η * A4.G_ball))
    (htube0 : ∀ s : Fin K, A4.TubeStayInv s start_step θ_start)
    (ω : Fin N → (Fin setting.opt.batchSize → Fin setting.data.n_samples)) :
    ∀ (k : ℕ) (hk : k ≤ N),
      let θ_k := prefixStochTraj (vanillaStochStep setting) θ_start ω k hk
      ‖vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref‖ ≤
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          ((start_step + k : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) ∧
      arch.InHorizonBall θ_k ∧
      (∀ s : Fin K,
        A4.TubeStayInv s (start_step + k) θ_k ∧
        arch.InStageActive s θ_k) := by
  have hη_pos : 0 < setting.opt.η := A1.hη_pos
  have hη_nn : 0 ≤ setting.opt.η := hη_pos.le
  have hG_step_nn : 0 ≤ setting.opt.η * A4.G_ball :=
    mul_nonneg hη_nn (A4_G_ball_nn A4)
  have hball_cap : ∀ (m : ℕ), m ≤ N →
      ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          ((start_step + m : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) ≤
        arch.R_horizon := by
    intro m hm
    have hm_le : ((start_step + m : ℕ) : ℝ) ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) := by
      exact_mod_cast (le_trans (Nat.add_le_add_left hm start_step) hN_budget)
    have hmul :
        ((start_step + m : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) ≤
          ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) :=
      mul_le_mul_of_nonneg_right hm_le hG_step_nn
    have hbud :
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) ≤
          arch.R_horizon := A4.hball_horizon_budget
    linarith
  have htube_in_of_inv : ∀ (s : Fin K) (m : ℕ), m ≤ N →
      ∀ (θ : VanillaParams setting.model),
        A4.TubeStayInv s (start_step + m) θ → arch.InStageTube s θ := by
    intro s m hm θ hinv
    by_cases hstab :
        (A4.G_trans s ≤ A4.μ_trans s * arch.δ_tube s.castSucc ∧
          ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ ≤
            arch.δ_tube s.castSucc)
    · dsimp [StandingAssumption4_DataLaplacian.TubeStayInv] at hinv
      rw [ite_eq_left hstab] at hinv
      exact hinv
    · have hfin_branch := (A4.htube_horizon_budget s).resolve_left hstab
      dsimp [StandingAssumption4_DataLaplacian.TubeStayInv] at hinv
      rw [ite_eq_right hstab] at hinv
      have hm_le : ((start_step + m : ℕ) : ℝ) ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) := by
        exact_mod_cast (le_trans (Nat.add_le_add_left hm start_step) hN_budget)
      have hG_trans_nn : 0 ≤ setting.opt.η * A4.G_trans s :=
        mul_nonneg hη_nn hfin_branch.1
      have hmul :
          ((start_step + m : ℕ) : ℝ) * (setting.opt.η * A4.G_trans s) ≤
            ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_trans s) :=
        mul_le_mul_of_nonneg_right hm_le hG_trans_nn
      have hfin_eq :
          ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ +
            ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_trans s) ≤
            arch.δ_tube s.castSucc := hfin_branch.2
      unfold VanillaStageArchitecture.InStageTube
      linarith
  intro k
  induction k with
  | zero =>
    intro hk
    have hball_lin :
        ‖vanillaParamsToEuclid θ_start - vanillaParamsToEuclid arch.θ_ref‖ ≤
          ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
            ((start_step + 0 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) := by
      simpa using hball0
    have hball_in : arch.InHorizonBall θ_start :=
      hball_lin.trans (hball_cap 0 hk)
    refine ⟨hball_lin, hball_in, fun s => ?_⟩
    have hinv0 : A4.TubeStayInv s (start_step + 0) θ_start := by
      simpa using htube0 s
    exact ⟨hinv0, hball_in, htube_in_of_inv s 0 hk θ_start hinv0⟩
  | succ k ih =>
    intro hk1
    have hk_le : k ≤ N := Nat.le_of_succ_le hk1
    obtain ⟨hball_prev_lin, hball_prev, htube_prev⟩ := ih hk_le
    let θ_k := prefixStochTraj (vanillaStochStep setting) θ_start ω k hk_le
    let B_k := ω ⟨k, Nat.lt_of_succ_le hk1⟩
    have hstep_euclid := (vanilla_prefixStochTraj_bridge setting θ_start).2 θ_start ω k hk1
    have hg_bd := A4.hG_ball_bd θ_k B_k hball_prev
    have hball_next_lin :
        ‖vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk1) -
          vanillaParamsToEuclid arch.θ_ref‖ ≤
          ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
            ((start_step + (k + 1) : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) := by
      rw [hstep_euclid]
      dsimp [sgdStep]
      have hrearr :
          (vanillaParamsToEuclid θ_k -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)) -
            vanillaParamsToEuclid arch.θ_ref =
          (vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k) := by
        abel
      have htri :
          ‖(vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ ≤
          ‖vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref‖ +
            setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ := by
        have hns :
            ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ =
              setting.opt.η *
                ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη_pos]
        linarith [norm_sub_le (vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref)
          (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k))]
      rw [hrearr]
      have hmul_η :
          setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ ≤
            setting.opt.η * A4.G_ball :=
        mul_le_mul_of_nonneg_left hg_bd hη_nn
      have hcast :
          ((start_step + (k + 1) : ℕ) : ℝ) = ((start_step + k : ℕ) : ℝ) + 1 := by
        push_cast; ring
      rw [hcast]
      linarith
    have hball_next :
        arch.InHorizonBall (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk1) :=
      hball_next_lin.trans (hball_cap (k + 1) hk1)
    refine ⟨hball_next_lin, hball_next, fun s => ?_⟩
    have hstep_loc := A4.htube_step_loc s θ_k B_k (htube_prev s).2
    have hinv_next : A4.TubeStayInv s (start_step + (k + 1))
        (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk1) := by
      by_cases hstab :
          (A4.G_trans s ≤ A4.μ_trans s * arch.δ_tube s.castSucc ∧
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ ≤
              arch.δ_tube s.castSucc)
      · have hprev_tube : arch.InStageTube s θ_k := (htube_prev s).2.2
        have hc_nn : 0 ≤ 1 - setting.opt.η * A4.μ_trans s :=
          sub_nonneg.mpr (A4.hη_μ_trans_le1 s)
        have h1 : (1 - setting.opt.η * A4.μ_trans s) *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ_k)‖ ≤
            (1 - setting.opt.η * A4.μ_trans s) * arch.δ_tube s.castSucc :=
          mul_le_mul_of_nonneg_left hprev_tube hc_nn
        have h2 : setting.opt.η * A4.G_trans s ≤
            setting.opt.η * (A4.μ_trans s * arch.δ_tube s.castSucc) :=
          mul_le_mul_of_nonneg_left hstab.1 hη_nn
        have hid :
            (1 - setting.opt.η * A4.μ_trans s) * arch.δ_tube s.castSucc +
              setting.opt.η * (A4.μ_trans s * arch.δ_tube s.castSucc) =
              arch.δ_tube s.castSucc := by ring
        dsimp [StandingAssumption4_DataLaplacian.TubeStayInv]
        rw [ite_eq_left hstab]
        unfold VanillaStageArchitecture.InStageTube
        change ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (vanillaParamsToEuclid (vanillaCESGDStep setting B_k θ_k))‖ ≤ arch.δ_tube s.castSucc
        linarith
      · have hprev_inv := (htube_prev s).1
        dsimp [StandingAssumption4_DataLaplacian.TubeStayInv] at hprev_inv ⊢
        rw [ite_eq_right hstab] at hprev_inv ⊢
        have hc_le1 : 1 - setting.opt.η * A4.μ_trans s ≤ 1 := by
          have := mul_nonneg hη_nn (A4.hμ_trans_nn s)
          linarith
        have hnorm_nn : 0 ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (vanillaParamsToEuclid θ_k)‖ := norm_nonneg _
        have h1 : (1 - setting.opt.η * A4.μ_trans s) *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ_k)‖ ≤
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ_k)‖ :=
          mul_le_of_le_one_left hnorm_nn hc_le1
        have hcast : ((start_step + (k + 1) : ℕ) : ℝ) = ((start_step + k : ℕ) : ℝ) + 1 := by
          push_cast; ring
        have hadd :
            (((start_step + k : ℕ) : ℝ) + 1) * (setting.opt.η * A4.G_trans s) =
              ((start_step + k : ℕ) : ℝ) * (setting.opt.η * A4.G_trans s) +
                setting.opt.η * A4.G_trans s := by ring
        rw [hcast, hadd]
        change ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (vanillaParamsToEuclid (vanillaCESGDStep setting B_k θ_k))‖ ≤ _
        linarith
    exact ⟨hinv_next, hball_next, htube_in_of_inv s (k + 1) hk1 _ hinv_next⟩

/-- Deterministic trajectory stay inside `InHorizonBall` along `vanillaCESGDTraj setting θ₀`
up to any horizon `t` within the Euclidean operational ball budget. -/
lemma detTraj_inHorizonBall_of_budget
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    {t : ℕ}
    (ht_budget :
      ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
        (t : ℝ) * (setting.opt.η * A4.G_ball) ≤ arch.R_horizon) :
    ∀ k : ℕ, k ≤ t → arch.InHorizonBall (vanillaCESGDTraj setting θ₀ k) := by
  have hη_pos : 0 < setting.opt.η := A1.hη_pos
  have hη_nn : 0 ≤ setting.opt.η := hη_pos.le
  have hG_step_nn : 0 ≤ setting.opt.η * A4.G_ball :=
    mul_nonneg hη_nn (A4_G_ball_nn A4)
  have hlin : ∀ k : ℕ, k ≤ t →
      ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) - vanillaParamsToEuclid arch.θ_ref‖ ≤
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          (k : ℝ) * (setting.opt.η * A4.G_ball) := by
    intro k
    induction k with
    | zero =>
      intro _
      simp [vanillaCESGDTraj]
    | succ k ih =>
      intro hk1
      have hk_le : k ≤ t := Nat.le_of_succ_le hk1
      have hk_r : (k : ℝ) ≤ (t : ℝ) := Nat.cast_le.mpr hk_le
      have hprev_lin := ih hk_le
      have hprev_ball : arch.InHorizonBall (vanillaCESGDTraj setting θ₀ k) := by
        have hmul : (k : ℝ) * (setting.opt.η * A4.G_ball) ≤
            (t : ℝ) * (setting.opt.η * A4.G_ball) :=
          mul_le_mul_of_nonneg_right hk_r hG_step_nn
        exact hprev_lin.trans (by linarith)
      have hstep_e := (vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀).2 k
      have hg_bd := A4.hG_ball_bd (vanillaCESGDTraj setting θ₀ k) (setting.opt.batches k) hprev_ball
      rw [hstep_e]
      dsimp [sgdStep]
      have hrearr :
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))) -
            vanillaParamsToEuclid arch.θ_ref =
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
            vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k)) := by
        abel
      have hns :
          ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ =
            setting.opt.η *
              ‖vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
                (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη_pos]
      have htri :
          ‖(vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
              vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ ≤
          ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
              vanillaParamsToEuclid arch.θ_ref‖ +
            setting.opt.η *
              ‖vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
                (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ := by
        linarith [norm_sub_le
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) - vanillaParamsToEuclid arch.θ_ref)
          (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
            (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k)))]
      rw [hrearr]
      have hmul_η := mul_le_mul_of_nonneg_left hg_bd hη_nn
      push_cast
      linarith
  intro k hk
  have hkr : (k : ℝ) ≤ (t : ℝ) := Nat.cast_le.mpr hk
  have hmul : (k : ℝ) * (setting.opt.η * A4.G_ball) ≤
      (t : ℝ) * (setting.opt.η * A4.G_ball) :=
    mul_le_mul_of_nonneg_right hkr hG_step_nn
  exact (hlin k hk).trans (by linarith)

end
end
end Paper.CoherentFitting
