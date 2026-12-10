module

public import Paper.Math.Kronecker.AlignmentAndWarmup
public import Paper.Assumptions
public import Paper.Derived.Trajectory
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5.Phase0StochBridge — Phase-0 Warmup on Stochastic `prefixStochTraj`

Unifies Phase 0 (Sub-EoS envelope invariance and bounded-horizon cone alignment) directly onto the
exact same stochastic trajectory `prefixStochTraj (vanillaStochStep setting) θ₀ ω` used in
Phase 1–K (`stageHittingAndRetention`, `jointSuccessEventGuarantee`, and active Sub-EoS pinch),
holding pointwise for **every** batch realization `ω : Fin (A4.totalSteps + 2) → Ω` (probability 1).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- Every prefix iterate of `prefixStochTraj (vanillaStochStep setting) θ₀ ω` up to
`A4.totalSteps + 2` remains inside `arch.InHorizonBall`. -/
lemma prefixStochTraj_inHorizonBall
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (ω : Fin (A4.totalSteps + 2) → Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (t : ℕ) (ht : t ≤ A4.totalSteps + 2) :
    arch.InHorizonBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
  have hη : 0 < setting.opt.η := A1.hη_pos
  have hn_pos_nat : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hG_nn : 0 ≤ A4.G_ball := by
    have href_ball : arch.InHorizonBall arch.θ_ref := by
      unfold VanillaStageArchitecture.InHorizonBall
      rw [sub_self, norm_zero]
      exact arch.hR_horizon_pos.le
    exact (norm_nonneg _).trans (A4.hG_ball_bd arch.θ_ref (fun _ => ⟨0, hn_pos_nat⟩) href_ball)
  have hlin : ∀ k (hk : k ≤ A4.totalSteps + 2),
      ‖vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) -
        vanillaParamsToEuclid arch.θ_ref‖ ≤
      ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
        (k : ℝ) * (setting.opt.η * A4.G_ball) := by
    intro k
    induction k with
    | zero =>
      intro _
      simp [prefixStochTraj]
    | succ k ih =>
      intro hk1
      have hk : k ≤ A4.totalSteps + 2 := Nat.le_of_succ_le hk1
      have hpb : arch.InHorizonBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) := by
        have hstep_le : (k : ℝ) ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) := by exact_mod_cast hk
        have := mul_le_mul_of_nonneg_right hstep_le (mul_nonneg hη.le hG_nn)
        have hbud : ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
            ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) ≤ arch.R_horizon :=
          A4.hball_horizon_budget
        unfold VanillaStageArchitecture.InHorizonBall
        linarith [ih hk]
      have hstep := (vanilla_prefixStochTraj_bridge setting θ₀).2 θ₀ ω k hk1
      rw [hstep]; dsimp [sgdStep]
      have htri := norm_sub_le
        (vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) -
          vanillaParamsToEuclid arch.θ_ref)
        (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (ω ⟨k, Nat.lt_of_succ_le hk1⟩)
          (vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)))
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη] at htri
      have hg := mul_le_mul_of_nonneg_left
        (A4.hG_ball_bd (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)
          (ω ⟨k, Nat.lt_of_succ_le hk1⟩) hpb) hη.le
      rw [sub_right_comm]
      rw [show ((k + 1 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) =
          (k : ℝ) * (setting.opt.η * A4.G_ball) + setting.opt.η * A4.G_ball by push_cast; ring]
      linarith [ih hk]
  have ht_le : (t : ℝ) ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) := by exact_mod_cast ht
  have := mul_le_mul_of_nonneg_right ht_le (mul_nonneg hη.le hG_nn)
  have hbud : ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
      ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) ≤ arch.R_horizon :=
    A4.hball_horizon_budget
  unfold VanillaStageArchitecture.InHorizonBall
  linarith [hlin t ht, hbud]

/-- **Phase 0 on Stochastic `prefixStochTraj` (`ch5_phase0_on_prefixStochTraj`)**:
For **every** stochastic batch draw `ω : Fin (A4.totalSteps + 2) → Ω`, both Phase-0 Sub-EoS
envelope invariance and Phase-0 cone alignment hold directly along
`prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht` (the exact same trajectory on which
Phase 1–K stage hitting, retention, and noisy non-memorization are proved). -/
theorem ch5_phase0_on_prefixStochTraj
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    let T_warm : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act η
        A4.a_min ‖arch.b_coh‖ A4.ξ_bar A3.γ_target
    ∀ (ω : Fin (A4.totalSteps + 2) → Ω) (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
      let θ_t := prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht
      ((t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
        arch.r_loc θ_t ≤ A3.r_EoS ∧ A3.S_loc θ_t ≤ 2 / η) ∧
      (T_warm ≤ t →
        (∀ j : Fin arch.k_copy,
          A3.r_act ≤ inner ℝ (arch.w_unit j θ_t) u_phase0 ∧
          A3.r_act ≤ ‖arch.w_unit j θ_t‖ ∧
          1 - (inner ℝ (arch.w_unit j θ_t) u_phase0 / ‖arch.w_unit j θ_t‖) ^ 2 ≤
            A3.γ_target ^ 2) ∧
        (∀ j l : Fin arch.k_copy,
          1 - 2 * A3.γ_target ^ 2 ≤
            inner ℝ (arch.w_unit j θ_t) (arch.w_unit l θ_t) /
              (‖arch.w_unit j θ_t‖ * ‖arch.w_unit l θ_t‖))) := by
  intro η Ω u_phase0 T_warm ω t ht θ_t
  have hη : 0 < η := A1.hη_pos
  have hk_pos_nat : 0 < arch.k_copy := lt_of_lt_of_le (by omega) arch.hk_copy
  have hk_pos_real : (0 : ℝ) < (arch.k_copy : ℝ) := by exact_mod_cast hk_pos_nat
  have hk1_nat : 1 ≤ arch.k_copy := Nat.succ_le_of_lt hk_pos_nat
  have hball_all : ∀ τ (hτ : τ ≤ A4.totalSteps + 2),
      arch.InHorizonBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω τ hτ) :=
    prefixStochTraj_inHorizonBall setting θ₀ arch A1 A4 ω
  have hθ0_ball : arch.InHorizonBall θ₀ := by
    simpa [prefixStochTraj] using hball_all 0 (Nat.zero_le _)
  have hn_pos_nat : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hξ_bar_nn : 0 ≤ A4.ξ_bar :=
    (norm_nonneg _).trans
      (A4.hξ_ub ⟨0, hk_pos_nat⟩ θ₀ (fun _ => ⟨0, hn_pos_nat⟩) hθ0_ball)
  have hr_EoS_pos : 0 < A3.r_EoS := lt_of_le_of_lt (arch.hr_loc_nn θ₀ hθ0_ball) A3.hr0_lt_EoS
  have hC_S_pos : 0 < A3.C_S := by unfold SmallInitEnvelope.C_S; positivity
  have hEoS_wall : A3.C_S * A3.r_EoS ^ (2 * setting.model.depth) = 2 / η := by
    unfold SmallInitEnvelope.C_S
    exact div_mul_cancel₀ _ (pow_pos hr_EoS_pos _).ne'
  refine ⟨?_, ?_⟩
  · -- Part 1: Sub-EoS envelope invariance along `prefixStochTraj`
    intro ht_eos
    have hr_lin : ∀ k (hk : k ≤ A4.totalSteps + 2),
        arch.r_loc (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) ≤
          arch.r_loc θ₀ + (k : ℝ) * (η * arch.G_env) := by
      intro k
      induction k with
      | zero => intro _; simp [prefixStochTraj]
      | succ k ih =>
        intro hk1
        have hk : k ≤ A4.totalSteps + 2 := Nat.le_of_succ_le hk1
        have hstep_r := arch.hr_loc_step
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)
          (ω ⟨k, Nat.lt_of_succ_le hk1⟩) hη.le (hball_all k hk)
        have hcast : ((k + 1 : ℕ) : ℝ) = (k : ℝ) + 1 := by push_cast; ring
        have htraj_eq : prefixStochTraj (vanillaStochStep setting) θ₀ ω (k + 1) hk1 =
            vanillaCESGDStep setting (ω ⟨k, Nat.lt_of_succ_le hk1⟩)
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) := rfl
        rw [htraj_eq, hcast]
        linarith [ih hk]
    have hr_le : arch.r_loc θ_t ≤ A3.r_EoS := by linarith [hr_lin t ht]
    have hr_nn : 0 ≤ arch.r_loc θ_t := arch.hr_loc_nn θ_t (hball_all t ht)
    have hpow : (arch.r_loc θ_t) ^ (2 * setting.model.depth) ≤
        A3.r_EoS ^ (2 * setting.model.depth) :=
      pow_le_pow_left₀ hr_nn hr_le (2 * setting.model.depth)
    refine ⟨hr_le, ?_⟩
    calc A3.S_loc θ_t = A3.C_S * (arch.r_loc θ_t) ^ (2 * setting.model.depth) := rfl
      _ ≤ A3.C_S * A3.r_EoS ^ (2 * setting.model.depth) :=
          mul_le_mul_of_nonneg_left hpow hC_S_pos.le
      _ = 2 / η := hEoS_wall
  · -- Part 2: Phase-0 cone alignment along `prefixStochTraj`
    intro ht_warm
    let a_gain : Fin arch.k_copy → ℕ → ℝ := fun j τ =>
      if hτ : τ < A4.totalSteps + 2 then
        arch.a_gain_loc j
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω τ (Nat.le_of_lt hτ))
          (ω ⟨τ, hτ⟩)
      else A4.a_min
    let ξ_seq : Fin arch.k_copy → ℕ → VanillaInputEuclid setting := fun j τ =>
      if hτ : τ < A4.totalSteps + 2 then
        arch.ξ_loc j
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω τ (Nat.le_of_lt hτ))
          (ω ⟨τ, hτ⟩)
      else 0
    have hw_eq : ∀ (j : Fin arch.k_copy) (k : ℕ) (hk : k ≤ A4.totalSteps + 2),
        arch.w_unit j (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) =
          Paper.Ch1.sgdUnitTraj (arch.w_unit j θ₀) arch.b_coh η (a_gain j) (ξ_seq j) k := by
      intro j k
      induction k with
      | zero => intro _; rfl
      | succ k ih =>
        intro hk1
        have hk_lt : k < A4.totalSteps + 2 := Nat.lt_of_succ_le hk1
        have hk : k ≤ A4.totalSteps + 2 := Nat.le_of_lt hk_lt
        have htraj_eq : prefixStochTraj (vanillaStochStep setting) θ₀ ω (k + 1) hk1 =
            vanillaCESGDStep setting (ω ⟨k, hk_lt⟩)
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) := rfl
        rw [htraj_eq, arch.hw_unit_step j _ (ω ⟨k, hk_lt⟩) (hball_all k hk)]
        dsimp [Paper.Ch1.sgdUnitTraj, a_gain, ξ_seq]
        simp only [hk_lt, ↓reduceDIte, ih hk]; rfl
    have ha_bd : ∀ (j : Fin arch.k_copy) (τ : ℕ), A4.a_min ≤ a_gain j τ := by
      intro j τ
      dsimp [a_gain]
      split_ifs with hτ
      · exact A4.ha_gain_lb j _ (ω ⟨τ, hτ⟩) (hball_all τ (Nat.le_of_lt hτ))
      · exact le_rfl
    have hξ_bd : ∀ (j : Fin arch.k_copy) (k : ℕ),
        ‖∑ τ ∈ Finset.range k, ξ_seq j τ‖ ≤ (k : ℝ) * A4.ξ_bar := by
      intro j k
      calc ‖∑ τ ∈ Finset.range k, ξ_seq j τ‖
          ≤ ∑ τ ∈ Finset.range k, ‖ξ_seq j τ‖ := norm_sum_le _ _
        _ ≤ ∑ _τ ∈ Finset.range k, A4.ξ_bar := by
            refine Finset.sum_le_sum fun τ _ => ?_
            dsimp [ξ_seq]
            split_ifs with hτ
            · exact A4.hξ_ub j _ (ω ⟨τ, hτ⟩) (hball_all τ (Nat.le_of_lt hτ))
            · rw [norm_zero]; exact hξ_bar_nn
        _ = (k : ℝ) * A4.ξ_bar := by
            rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    let a_bal : Fin arch.k_copy → ℝ := fun _ => 1 / (arch.k_copy : ℝ)
    have ha_bal_cc : Paper.Ch1.IsCCAlloc a_bal := by
      unfold Paper.Ch1.IsCCAlloc; dsimp [a_bal]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_one_div_cancel hk_pos_real.ne']
    have hτ_bal : Paper.Ch1.cancellationTension a_bal = 1 / (arch.k_copy : ℝ) := by
      unfold Paper.Ch1.cancellationTension Paper.Ch1.sqNorm; dsimp [a_bal]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hk_pos_real.ne']
    have hCmax0_pos : 0 < 4 * (arch.δ_tube 0) ^ 2 := by have := arch.hδ_tube0_pos; positivity
    have hk_inv_le1 : 1 / (arch.k_copy : ℝ) ≤ 1 := by
      rw [div_le_one hk_pos_real]; exact_mod_cast hk1_nat
    have hE_bal_pos : 0 < (4 * (arch.δ_tube 0) ^ 2) / η ^ 4 := div_pos hCmax0_pos (pow_pos hη 4)
    have htub_hol_bal :
        η ^ 4 * (Paper.Ch1.cancellationTension a_bal) ^ 3 *
          ((4 * (arch.δ_tube 0) ^ 2) / η ^ 4) ≤ 4 * (arch.δ_tube 0) ^ 2 := by
      rw [hτ_bal]
      have hcube_le1 : (1 / (arch.k_copy : ℝ)) ^ 3 ≤ 1 := by
        calc (1 / (arch.k_copy : ℝ)) ^ 3 ≤ 1 ^ 3 := pow_le_pow_left₀ (by positivity) hk_inv_le1 3
          _ = 1 := one_pow 3
      have hrew : η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * ((4 * (arch.δ_tube 0) ^ 2) / η ^ 4) =
          (1 / (arch.k_copy : ℝ)) ^ 3 * (4 * (arch.δ_tube 0) ^ 2) := by field_simp [hη.ne']
      rw [hrew]; nlinarith
    have hdum_eos : (1 : ℝ) ≤ 2 / η + (A1.C_ov + 1) := by
      have := div_pos (by norm_num : (0 : ℝ) < 2) hη; have := A1.hC_ov_nn; linarith
    have hG1 :=
      Paper.Ch1.theorem_G1B_part3_two_phase_warmup_to_pinch
        (L := 0) hk_pos_nat
        (C_lam := A3.lam_w0) (C_E := A3.E0_init)
        hη hCmax0_pos A3.hlam0_pos (by simp : A3.lam_w0 ≤ A3.lam_w0 * (arch.r_loc θ₀) ^ (2 * 0))
        A3.hE0_init_pos (by simp : A3.E0_init ≤ A3.E0_init * (arch.r_loc θ₀) ^ (6 * 0))
        A3.hM_unpinched_nn
        (by simpa using A3.hsmall_eos) (by simpa using A3.hsmall_hol)
        (fun _ => arch.r_loc θ₀) (fun _ => (0 : ℝ))
        (r_EoS := arch.r_loc θ₀ + 1) (G_env := 1) (C_S := 2 / η)
        (arch.hr_loc_nn θ₀ hθ0_ball) (lt_add_one _) zero_lt_one (div_pos two_pos hη)
        (by simp) rfl
        (fun _ => ⟨arch.hr_loc_nn θ₀ hθ0_ball, le_add_of_nonneg_right (mul_nonneg hη.le zero_le_one)⟩)
        (fun _ => by simp; exact (div_pos two_pos hη).le)
        (fun j => arch.w_unit j θ₀) arch.b_coh arch.hb_coh_pos
        a_gain ξ_seq A4.ha_min_pos hξ_bar_nn A3.hr_act_pos
        A3.hγ_target_pos A3.hγ_target_lt1 A4.hphase0_snr
        (fun j => arch.hw_unit_norm_le_r_loc j θ₀) ha_bd hξ_bd
        a_bal ha_bal_cc
        (C_ov := A1.C_ov + 1) (lam_act := 1)
        (E_act := (4 * (arch.δ_tube 0) ^ 2) / η ^ 4) (S_post := 1)
        (γ_margin := 0) (γ_warm := 0)
        (by linarith [A1.hC_ov_nn]) (by norm_num) hE_bal_pos
        (by norm_num) le_rfl
        (by rw [hτ_bal, mul_one]; exact hk_inv_le1) hdum_eos htub_hol_bal
    obtain ⟨hrad, hcone, hcos⟩ := hG1.2.2.1.2 t ht_warm
    refine ⟨fun j => ?_, fun j l => ?_⟩
    · have hj1 := hrad j
      have hj2 := hcone j
      dsimp only at hj1 hj2
      rw [← hw_eq j t ht] at hj1 hj2
      exact ⟨hj1.1, hj1.2, hj2⟩
    · have hjl := hcos j l
      dsimp only at hjl
      rw [← hw_eq j t ht, ← hw_eq l t ht] at hjl
      exact hjl

end

end
end
end Paper.CoherentFitting
