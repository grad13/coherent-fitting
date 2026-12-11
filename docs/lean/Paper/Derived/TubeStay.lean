module

public import Paper.Derived.PointLocal
public import Paper.Derived.MinibatchCorridorAzuma
import Mathlib.Tactic

/-!
# Paper.Derived.TubeStay — Layer 2b.1: Cumulative Step & First-Exit Corridor Stay

Cumulative step monotonicity, deterministic geometric stay (`InParamBall`, `TubeStayInv`,
`InStageTube`) up to first cone exit (`prefixStochTraj_geo_of_prev_corridor`), and high-probability
corridor stay via `MinibatchCorridorAzuma.first_exit_cone_minibatch_azuma_tail`
(`corridor_exit_prob_le_delta_corridor`).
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
      arch.γ₀ setting.opt.η (A4.stageEntryFloor s) (A4.β_s s / 2) ≤ A4.N_stage s :=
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
        ((setting.opt.batchSize : ℝ) * (setting.opt.η * (A4.β_s s / 2)) ^ 2) ≤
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
  simp

lemma A4_hδ_corridor_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 ≤ A4.δ_corridor := by
  dsimp [StandingAssumption4_DataLaplacian.δ_corridor]
  split_ifs
  · exact le_rfl
  · exact mul_nonneg (Nat.cast_nonneg _) (Real.exp_pos _).le

/-- Deterministic geometric stay (`InParamBall`, `TubeStayInv`, `InStageTube`) up to any step
`t ≤ N ≤ A4.totalSteps + 2` along `prefixStochTraj (vanillaStochStep setting) θ₀ ω`, provided
every prior step `j < t` stayed in `arch.InAllCorridors`. -/
lemma prefixStochTraj_geo_of_prev_corridor_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hK : 0 < K)
    {N : ℕ} (hN_budget : N ≤ A4.totalSteps + 2)
    (ω : Fin N → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (t : ℕ) (ht : t ≤ N)
    (hprev_corr : ∀ (j : ℕ) (hj : j < t),
      arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le ht))) :
    ‖vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)‖ ≤
        ‖vanillaParamsToEuclid θ₀‖ + (t : ℝ) * (setting.opt.η * A4.G_corridor) ∧
    arch.InParamBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ∧
    (∀ s : Fin K,
      A4.TubeStayInv s t (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ∧
      arch.InStageTube s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) := by
  have hη_pos : 0 < setting.opt.η := A1.hη_pos
  have hη_nn : 0 ≤ setting.opt.η := hη_pos.le
  have hG_step_nn : 0 ≤ setting.opt.η * A4.G_corridor :=
    mul_nonneg hη_nn (A4_G_corridor_nn A4)
  have hball_cap : ∀ (m : ℕ), m ≤ N →
      ‖vanillaParamsToEuclid θ₀‖ + (m : ℝ) * (setting.opt.η * A4.G_corridor) ≤ arch.R_par := by
    intro m hm
    have hm_le : (m : ℝ) ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) := by
      exact_mod_cast (le_trans hm hN_budget)
    have hmul : (m : ℝ) * (setting.opt.η * A4.G_corridor) ≤
        ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_corridor) :=
      mul_le_mul_of_nonneg_right hm_le hG_step_nn
    have hbud : ‖vanillaParamsToEuclid θ₀‖ +
        ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_corridor) ≤ arch.R_par :=
      A4.hball_horizon_budget
    linarith
  have htube_in_of_inv : ∀ (s : Fin K) (m : ℕ), m ≤ N →
      ∀ (θ : VanillaParams setting.model),
        A4.TubeStayInv s m θ → arch.InStageTube s θ := by
    intro s m hm θ hinv
    dsimp [StandingAssumption4_DataLaplacian.TubeStayInv] at hinv
    have hfac_ge_one : 1 ≤ 1 + setting.opt.η * A4.L_trans s := by
      linarith [mul_nonneg hη_nn (A4_L_trans_nn A4 s)]
    have hm_le : m ≤ A4.totalSteps + 2 := le_trans hm hN_budget
    have hpow : (1 + setting.opt.η * A4.L_trans s) ^ m ≤
        (1 + setting.opt.η * A4.L_trans s) ^ (A4.totalSteps + 2) :=
      pow_le_pow_right₀ hfac_ge_one hm_le
    have hmul :
        (1 + setting.opt.η * A4.L_trans s) ^ m *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ ≤
          (1 + setting.opt.η * A4.L_trans s) ^ (A4.totalSteps + 2) *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ :=
      mul_le_mul_of_nonneg_right hpow (norm_nonneg _)
    exact hinv.trans (hmul.trans (A4.htube_horizon_budget s))
  induction t with
  | zero =>
    have hball_lin :
        ‖vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ₀ ω 0 ht)‖ ≤
          ‖vanillaParamsToEuclid θ₀‖ + ((0 : ℕ) : ℝ) * (setting.opt.η * A4.G_corridor) := by
      simp [prefixStochTraj]
    have hball_in : arch.InParamBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω 0 ht) :=
      hball_lin.trans (hball_cap 0 ht)
    refine ⟨hball_lin, hball_in, fun s => ?_⟩
    have hinv0 : A4.TubeStayInv s 0 (prefixStochTraj (vanillaStochStep setting) θ₀ ω 0 ht) := by
      simpa [prefixStochTraj] using A4_TubeStayInv_zero A4 s
    exact ⟨hinv0, htube_in_of_inv s 0 ht _ hinv0⟩
  | succ k ih =>
    have hk_le : k ≤ N := Nat.le_of_succ_le ht
    have hprev_k : ∀ (j : ℕ) (hj : j < k),
        arch.InAllCorridors
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le hk_le)) :=
      fun j hj => hprev_corr j (lt_trans hj (Nat.lt_succ_self k))
    obtain ⟨hball_prev_lin, _, htube_prev⟩ := ih hk_le hprev_k
    have hcorr_k :
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk_le) :=
      hprev_corr k (Nat.lt_succ_self k)
    let θ_k := prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk_le
    let B_k := ω ⟨k, Nat.lt_of_succ_le ht⟩
    have hstep_euclid := (vanilla_prefixStochTraj_bridge setting θ₀).2 θ₀ ω k ht
    have hg_bd : ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ ≤
        A4.G_corridor :=
      arch.le_G_corridor_sup hK θ_k B_k hcorr_k
    have hball_next_lin :
        ‖vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ₀ ω (k + 1) ht)‖ ≤
          ‖vanillaParamsToEuclid θ₀‖ + ((k + 1 : ℕ) : ℝ) * (setting.opt.η * A4.G_corridor) := by
      rw [hstep_euclid]
      dsimp [sgdStep]
      have htri :
          ‖vanillaParamsToEuclid θ_k -
              setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ ≤
            ‖vanillaParamsToEuclid θ_k‖ +
              setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ := by
        have hns :
            ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ =
              setting.opt.η *
                ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη_pos]
        linarith [norm_sub_le (vanillaParamsToEuclid θ_k)
          (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k))]
      have hmul_η : setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ ≤
          setting.opt.η * A4.G_corridor :=
        mul_le_mul_of_nonneg_left hg_bd hη_nn
      push_cast
      linarith
    have hball_next :
        arch.InParamBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω (k + 1) ht) :=
      hball_next_lin.trans (hball_cap (k + 1) ht)
    refine ⟨hball_next_lin, hball_next, fun s => ?_⟩
    have hinv_next : A4.TubeStayInv s (k + 1)
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω (k + 1) ht) := by
      have hstep_loc := A4_derived_htube_one_step A4 s θ_k B_k (hcorr_k s)
      have hprev_inv :
          arch.s_pos_of s θ_k ≤
            (1 + setting.opt.η * A4.L_trans s) ^ k *
              ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ :=
        (htube_prev s).1
      have hfac_nn : 0 ≤ 1 + setting.opt.η * A4.L_trans s := by
        linarith [mul_nonneg hη_nn (A4_L_trans_nn A4 s)]
      have hpow_mul :
          (1 + setting.opt.η * A4.L_trans s) *
              ((1 + setting.opt.η * A4.L_trans s) ^ k *
                ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖) =
            (1 + setting.opt.η * A4.L_trans s) ^ (k + 1) *
              ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ := by
        rw [pow_succ']
        ring
      dsimp [StandingAssumption4_DataLaplacian.TubeStayInv]
      change arch.s_pos_of s (vanillaCESGDStep setting B_k θ_k) ≤ _
      exact hstep_loc.trans ((mul_le_mul_of_nonneg_left hprev_inv hfac_nn).trans_eq hpow_mul)
    exact ⟨hinv_next, htube_in_of_inv s (k + 1) ht _ hinv_next⟩

/-- **Deterministic Geometric Stay up to First Cone Exit (`prefixStochTraj_geo_of_prev_corridor`)**:
For any `ω : Fin (A4.totalSteps + 2) → Ω` and any `t ≤ A4.totalSteps + 2`, if all strictly prior
steps `j < t` stayed in `arch.InAllCorridors`, then `θ_t` satisfies `InParamBall` and
`∀ s, TubeStayInv s t θ_t ∧ InStageTube s θ_t`. -/
lemma prefixStochTraj_geo_of_prev_corridor
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hK : 0 < K)
    (ω : Fin (A4.totalSteps + 2) → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (t : ℕ) (ht : t ≤ A4.totalSteps + 2)
    (hprev_corr : ∀ (j : ℕ) (hj : j < t),
      arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le ht))) :
    arch.InParamBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ∧
    (∀ s : Fin K,
      A4.TubeStayInv s t (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ∧
      arch.InStageTube s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) :=
  (prefixStochTraj_geo_of_prev_corridor_le arch A1 A4 hK le_rfl ω t ht hprev_corr).2

section
open Classical

/-- **High-Probability Corridor Stay (`corridor_exit_prob_le_delta_corridor`)**:
Applies `MinibatchCorridorAzuma.first_exit_cone_minibatch_azuma_tail` to bound the probability that
`prefixStochTraj (vanillaStochStep setting) θ₀ ω` exits `arch.InAllCorridors` at any step
`t ≤ A4.totalSteps` by `A4.δ_corridor`. -/
theorem corridor_exit_prob_le_delta_corridor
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
    let corridorExitEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        ∃ (t : ℕ) (ht : t ≤ T_tot),
          ¬ arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    ∑ ω ∈ corridorExitEvent, P_tot ω ≤ A4.δ_corridor := by
  intro n_pool m_b Ω T_tot P_tot corridorExitEvent
  by_cases hT0 : T_tot = 0
  · have hempty : corridorExitEvent = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem]
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨t, ht, hnot⟩
      have ht0 : t = 0 := by omega
      subst ht0
      apply hnot
      intro s
      exact A3.hθ0_corridor s
    rw [hempty, Finset.sum_empty]
    exact A4_hδ_corridor_nn A4
  · have hK_pos : 0 < K := by
      by_contra hK0
      have hK_eq : K = 0 := by omega
      have hcum := cumSteps_properties A4
      have hT_eq : T_tot = 0 := by
        calc T_tot = A4.cumSteps K := hcum.2.1.symm
          _ = A4.cumSteps 0 := congrArg A4.cumSteps hK_eq
          _ = 0 := hcum.1
      exact hT0 hT_eq
    have hn_pos_nat : 0 < n_pool :=
      lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
    let InGeo : VanillaParams setting.model → Prop := fun θ =>
      arch.InParamBall θ ∧ ∀ s : Fin K, arch.InStageTube s θ
    have hcorr_iff : ∀ θ : VanillaParams setting.model,
        (InGeo θ ∧ ∀ r : Fin A4.M_cone, A4.coneThresh r ≤ A4.coneCoord r θ) ↔
          arch.InAllCorridors θ := by
      intro θ
      constructor
      · rintro ⟨⟨hball, htube⟩, hcone⟩ s
        exact ⟨hball, htube s, (A4.hcone_eq s θ).mpr hcone⟩
      · intro hcorr
        let s₀ : Fin K := ⟨0, hK_pos⟩
        refine ⟨⟨(hcorr s₀).1, fun s => (hcorr s).2.1⟩, (A4.hcone_eq s₀ θ).mp (hcorr s₀).2.2⟩
    have hgeo : ∀ (ω : Fin T_tot → Ω) (t : ℕ) (ht : t ≤ T_tot),
        (∀ (j : ℕ) (hj : j < t),
          InGeo (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le ht)) ∧
          ∀ r : Fin A4.M_cone, A4.coneThresh r ≤
            A4.coneCoord r (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le ht))) →
        InGeo (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
      intro ω t ht hprev
      have hprev_corr : ∀ (j : ℕ) (hj : j < t),
          arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le ht)) :=
        fun j hj => (hcorr_iff _).mp (hprev j hj)
      have hstay := prefixStochTraj_geo_of_prev_corridor_le arch A1 A4 hK_pos
        (by omega : T_tot ≤ A4.totalSteps + 2) ω t ht hprev_corr
      exact ⟨hstay.2.1, fun s => (hstay.2.2 s).2⟩
    have htail := first_exit_cone_minibatch_azuma_tail hn_pos_nat setting.opt.hbatchSize
      (vanillaStochStep setting) θ₀
      A4.coneCoord A4.coneThresh InGeo (fun r => setting.opt.η * A4.c_drift r)
      A4.hΔ_cone_eff_pos (fun r => mul_nonneg A1.hη_pos.le (A4.hc_drift_nn r))
      (mul_pos A1.hη_pos A4.hG_cone_pos)
      (fun r => by
        have h1 := A4.hcone_init r
        have h2 := A4.hcone_drift_budget r
        change A4.Δ_cone_eff + (T_tot : ℝ) * (setting.opt.η * A4.c_drift r) ≤ A4.Δ_cone r at h2
        linarith)
      hgeo
      (fun r _ θ _ h => A4.hcone_affine_lb r θ ((hcorr_iff θ).mp h))
    have hev_eq : corridorExitEvent =
        Finset.univ.filter (fun ω : Fin T_tot → Ω =>
          ∃ (t : ℕ) (ht : t ≤ T_tot),
            ¬ (InGeo (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ∧
              ∀ r : Fin A4.M_cone, A4.coneThresh r ≤
                A4.coneCoord r (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))) := by
      ext ω
      simp only [corridorExitEvent, Finset.mem_filter, Finset.mem_univ, true_and]
      constructor <;> rintro ⟨t, ht, hnot⟩ <;> refine ⟨t, ht, fun h => hnot ?_⟩
      · exact (hcorr_iff _).mp h
      · exact (hcorr_iff _).mpr h
    rw [hev_eq]
    refine le_trans (le_of_eq (Finset.sum_congr (by ext ω; simp) fun _ _ => rfl))
      (htail.trans_eq ?_)
    dsimp [StandingAssumption4_DataLaplacian.δ_corridor, T_tot, m_b]

end

end
end
end Paper.CoherentFitting
