module

public import Paper.Math.Kronecker.AsyncTransport
public import Paper.Math.Kronecker.Parseval
public import Paper.Math.Kronecker.SpectralTruncation
public import Paper.Math.Kronecker.RationalRates
public import Paper.Math.Kronecker.TensionEoS
public import Paper.Math.Kronecker.BackpropRates
public import Paper.Math.Kronecker.RateDuality
public import Paper.Math.Kronecker.KFAC
public import Paper.Math.Kronecker.ConstructiveUpgrades
public import Paper.Math.Kronecker.AlignmentAndWarmup
public import Paper.Assumptions
public import Paper.Derived.PointLocal
public import Paper.Derived.Trajectory
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch1_KroneckerAndAlignment — Chapter 1 (Section 2.1)

Exports the Kronecker transport, Parseval filtration, rational effective-rate law, CC-fiber EoS
compactification, and Phase-0 cone-alignment results over `Paper.Math.Kronecker.*` and
`Paper.Assumptions` / `Paper.Derived.*`, and proves `ch1_phase0_cone_alignment_and_pinch`
covering `(C1)` and `(C2)` of `vanilla_coherent_fitting_strict_four_assumptions`.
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

/-- **Chapter 1 Theorem (`ch1_phase0_cone_alignment_and_pinch`)**:
Establishes concrete `VanillaSetting` trajectory & first-layer slice step laws `(C1)` together with
small-initialization activation laws, Phase-0 bounded-horizon cone alignment, and Phase-1 `τ_k`
pinch activation `(C2)`. -/
theorem ch1_phase0_cone_alignment_and_pinch
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    let Ω : Type := Fin m_b → Fin n_pool
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    let T_warm : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act η
        A4.a_min ‖arch.b_coh‖ A4.ξ_bar A3.γ_target
    -- (C1) Concrete `VanillaSetting` Trajectory Update Law & Microscopic Slices
    ((vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ 0) = vanillaParamsToEuclid θ₀ ∧
      ∀ t : ℕ,
        vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ (t + 1)) =
          sgdStep (vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches t)) η
            (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t))) ∧
      (∀ (N k : ℕ) (hk : k ≤ N),
        prefixStochTraj (vanillaStochStep setting) θ₀
          (fun j : Fin N => setting.opt.batches j.val) k hk =
          vanillaCESGDTraj setting θ₀ k) ∧
      (∀ {N : ℕ} (θ_start : VanillaParams setting.model) (ω : Fin N → Ω)
        (k : ℕ) (hk : k + 1 ≤ N),
        vanillaParamsToEuclid
          (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk) =
        sgdStep (vanillaEuclidMiniBatchCEGrad setting (ω ⟨k, Nat.lt_of_succ_le hk⟩)) η
          (vanillaParamsToEuclid
            (prefixStochTraj (vanillaStochStep setting) θ_start ω k
              (Nat.le_of_succ_le hk)))) ∧
      (∀ (z : Fin C_out → ℝ) (y c : Fin C_out), |vanillaCELogitGrad z y c| ≤ 1) ∧
      (∀ (j : Fin (setting.model.widths 1)) (B : Ω) (θ : VanillaParams setting.model),
        vanillaFirstLayerUnitWeight setting j (vanillaCESGDStep setting B θ) =
          vanillaFirstLayerUnitWeight setting j θ -
            η • vanillaFirstLayerUnitGrad setting j B θ) ∧
      (∀ (j₁ j₂ : Fin (setting.model.widths 1)) (B : Ω) (θ : VanillaParams setting.model),
        vanillaFirstLayerPairHalfDiff setting j₁ j₂ (vanillaCESGDStep setting B θ) =
          vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ -
            η •
              ((1 / 2 : ℝ) •
                (vanillaFirstLayerUnitGrad setting j₁ B θ -
                  vanillaFirstLayerUnitGrad setting j₂ B θ))) ∧
      (∀ (U : Submodule ℝ (VanillaParamSpace setting.model))
        (j₁ j₂ : Fin (setting.model.widths 1)),
        j₁ ≠ j₂ →
        (∀ v ∈ U, ∀ c : Fin (setting.model.widths 0),
          (euclidToVanillaParams v 0).W j₁ c = (euclidToVanillaParams v 0).W j₂ c) →
        ∀ θ : VanillaParams setting.model,
          2 * ‖vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ‖ ^ 2 ≤
            ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ ^ 2)) ∧
    -- (C2) Small-Init Phase-0 Cone Alignment (Within Horizon Ball) & Phase-1 `τ_k` Pinch
    (((∀ z : ℝ, HasDerivAt VanillaActivation.tanh.eval (VanillaActivation.tanh.deriv z) z ∧
        |VanillaActivation.tanh.eval z| ≤ |z| ∧
        |VanillaActivation.tanh.deriv z - 1| ≤ z ^ 2) ∧
      (∀ {α : ℝ}, 0 ≤ α → ∀ z : ℝ,
        VanillaActivation.relu.eval (α * z) = α * VanillaActivation.relu.eval z)) ∧
      (A3.M_unpinched <
        Paper.Ch1.pinchRadius arch.k_copy η A3.lam_w0
          (4 * (arch.δ_tube 0) ^ 2) A3.E0_init) ∧
      (∀ t : ℕ, (t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          (t : ℝ) * (η * arch.derivedStepGradCap) ≤ arch.R_horizon →
        arch.r_loc (vanillaCESGDTraj setting θ₀ t) ≤ A3.r_EoS ∧
        A3.S_loc (vanillaCESGDTraj setting θ₀ t) ≤ 2 / η) ∧
      (0 < T_warm ∧
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          (T_warm : ℝ) * (η * arch.derivedStepGradCap) ≤ arch.R_horizon ∧
        ∀ t : ℕ, T_warm ≤ t →
          ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
            (t : ℝ) * (η * arch.derivedStepGradCap) ≤ arch.R_horizon →
          let θ_t := vanillaCESGDTraj setting θ₀ t
          (∀ j : Fin arch.k_copy,
            A3.r_act ≤ inner ℝ (arch.w_unit j θ_t) u_phase0 ∧
            A3.r_act ≤ ‖arch.w_unit j θ_t‖ ∧
            1 - (inner ℝ (arch.w_unit j θ_t) u_phase0 / ‖arch.w_unit j θ_t‖) ^ 2 ≤
              A3.γ_target ^ 2) ∧
          (∀ j l : Fin arch.k_copy,
            1 - 2 * A3.γ_target ^ 2 ≤
              inner ℝ (arch.w_unit j θ_t) (arch.w_unit l θ_t) /
                (‖arch.w_unit j θ_t‖ * ‖arch.w_unit l θ_t‖))) ∧
      (∀ (s : Fin K) (r : Fin arch.p_blk) (θ_act : VanillaParams setting.model),
        A1.InSubEoSRegion s θ_act →
        |arch.stageMarginObs s θ_act| ≤ A3.γ_warm →
        let g₁ := vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s)
        let g₂ := vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s)
        let θ_E := vanillaParamsToEuclid θ_act
        let U_s := arch.U s.castSucc
        let C_max_act : ℝ :=
          48 * (arch.δ_tube s.castSucc) ^ 2 + η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * A2.E_min s
        ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
          (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
          (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        0 < Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ∧
        Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ≤
          Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s θ_act) ∧
        ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 =
          Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ) ∧
        ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 ≤
          Paper.Ch1.dynamicPinchRadius arch.k_copy η A1.C_ov
            (A1.lam_w s) C_max_act (A2.E_min s))) := by
  intro η n_pool m_b C_out Ω u_phase0 T_warm
  have hη : 0 < η := A1.hη_pos
  have hk_pos_nat : 0 < arch.k_copy := lt_of_lt_of_le (by decide : 0 < 2) arch.hk_copy
  have hk1_nat : 1 ≤ arch.k_copy := le_trans (by decide : 1 ≤ 2) arch.hk_copy
  have hk_pos_real : (0 : ℝ) < (arch.k_copy : ℝ) := Nat.cast_pos.mpr hk_pos_nat
  have hθ0_ball : arch.InHorizonBall θ₀ := by
    have hnn :
        0 ≤ ((canonicalCumSteps arch θ₀ A4.G_stage A4.β_s A4.κ_pre A4.δ_stage K + 2 : ℕ) : ℝ) *
          (η * arch.derivedStepGradCap) := by
      have := arch.derivedStepGradCap_nn; positivity
    unfold VanillaStageArchitecture.InHorizonBall
    linarith [A4.hball_horizon_budget]
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hξ_bar_nn : 0 ≤ A4.ξ_bar :=
    (norm_nonneg _).trans
      (A4.hξ_ub ⟨0, hk_pos_nat⟩ θ₀ (fun _ => ⟨0, hn_pos_nat⟩) hθ0_ball)
  have hr_EoS_pos : 0 < A3.r_EoS :=
    (arch.hr_loc_nn θ₀ hθ0_ball).trans_lt A3.hr0_lt_EoS
  have hC_S_pos : 0 < A3.C_S := by
    unfold SmallInitEnvelope.C_S
    positivity
  have hEoS_wall : A3.C_S * A3.r_EoS ^ (2 * setting.model.depth) = 2 / η := by
    unfold SmallInitEnvelope.C_S
    exact div_mul_cancel₀ _ (pow_pos hr_EoS_pos _).ne'
  refine ⟨?_, ?_⟩
  · refine ⟨vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀,
      (vanilla_prefixStochTraj_bridge setting θ₀).1,
      (vanilla_prefixStochTraj_bridge setting θ₀).2,
      fun z y c => vanillaCELogitGrad_abs_le_one z y c,
      fun j B θ => vanillaFirstLayerUnitWeight_step_eq setting j B θ,
      fun j₁ j₂ B θ => vanillaFirstLayerPairHalfDiff_step_eq setting j₁ j₂ B θ,
      fun U j₁ j₂ _hjs_ne hU_sym θ =>
        vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl setting U j₁ j₂ hU_sym θ⟩
  · have hact_laws :
        (∀ z : ℝ, HasDerivAt VanillaActivation.tanh.eval (VanillaActivation.tanh.deriv z) z ∧
          |VanillaActivation.tanh.eval z| ≤ |z| ∧
          |VanillaActivation.tanh.deriv z - 1| ≤ z ^ 2) ∧
        (∀ {α : ℝ}, 0 ≤ α → ∀ z : ℝ,
          VanillaActivation.relu.eval (α * z) = α * VanillaActivation.relu.eval z) := by
      obtain ⟨_, _, habs_t, hder_t⟩ := Paper.Ch1.real_tanh_small_init_bounds
      refine ⟨fun z => ⟨vanillaActivation_deriv_spec.1 z, ?_, ?_⟩,
        fun hα z => Paper.Ch1.relu_pos_homog hα z⟩
      · simpa [VanillaActivation.eval] using habs_t z
      · have hd := hder_t z
        dsimp [VanillaActivation.deriv]
        rw [hd.1]
        exact hd.2
    let θ_traj : ℕ → VanillaParams setting.model := vanillaCESGDTraj setting θ₀
    let stayBall : ℕ → Prop := fun t => ∀ τ ≤ t, arch.InHorizonBall (θ_traj τ)
    have hstay_mono : ∀ {a b : ℕ}, a ≤ b → stayBall b → stayBall a := fun hab hb τ hτ =>
      hb τ (le_trans hτ hab)
    let r_env : ℕ → ℝ := fun t =>
      Nat.recOn t (arch.r_loc θ₀) fun n acc =>
        if stayBall (n + 1) then arch.r_loc (θ_traj (n + 1)) else acc + η * arch.G_env
    have hr_env_eq : ∀ t : ℕ, stayBall t → r_env t = arch.r_loc (θ_traj t) := by
      intro t
      cases t with
      | zero => intro _; rfl
      | succ n =>
        intro hst
        dsimp [r_env]
        simp only [hst, ↓reduceIte]
    have hrenv_step : ∀ t : ℕ, 0 ≤ r_env t ∧ r_env (t + 1) ≤ r_env t + η * arch.G_env := by
      have hnn : ∀ t : ℕ, 0 ≤ r_env t := by
        intro t
        induction t with
        | zero => exact arch.hr_loc_nn θ₀ hθ0_ball
        | succ n ih =>
          change 0 ≤ if stayBall (n + 1) then arch.r_loc (θ_traj (n + 1)) else r_env n + η * arch.G_env
          split_ifs with hst
          · exact arch.hr_loc_nn (θ_traj (n + 1)) (hst (n + 1) le_rfl)
          · exact add_nonneg ih (mul_nonneg hη.le arch.hG_env_pos.le)
      intro t
      refine ⟨hnn t, ?_⟩
      change (if stayBall (t + 1) then arch.r_loc (θ_traj (t + 1)) else r_env t + η * arch.G_env) ≤
        r_env t + η * arch.G_env
      split_ifs with hst1
      · have hst_prev : stayBall t := hstay_mono (Nat.le_succ t) hst1
        rw [hr_env_eq t hst_prev]
        exact arch.hr_loc_step (θ_traj t) (setting.opt.batches t) hη.le (hst_prev t le_rfl)
      · exact le_rfl
    let S_seq : ℕ → ℝ := fun t => if stayBall t then A3.S_loc (θ_traj t) else 0
    have hS_env : ∀ t : ℕ, S_seq t ≤ A3.C_S * (r_env t) ^ (2 * setting.model.depth) := by
      intro t
      dsimp [S_seq]
      split_ifs with hst
      · rw [hr_env_eq t hst]
        exact le_rfl
      · exact mul_nonneg hC_S_pos.le (pow_nonneg (hrenv_step t).1 _)
    let a_gain : Fin arch.k_copy → ℕ → ℝ := fun j τ =>
      if arch.InHorizonBall (θ_traj τ) then arch.a_gain_loc j (θ_traj τ) (setting.opt.batches τ)
      else A4.a_min
    let ξ_seq : Fin arch.k_copy → ℕ → VanillaInputEuclid setting := fun j τ =>
      if arch.InHorizonBall (θ_traj τ) then arch.ξ_loc j (θ_traj τ) (setting.opt.batches τ)
      else 0
    have hw_unit_eq : ∀ (j : Fin arch.k_copy) (t : ℕ),
        stayBall t →
        arch.w_unit j (θ_traj t) =
          Paper.Ch1.sgdUnitTraj (arch.w_unit j θ₀) arch.b_coh η (a_gain j) (ξ_seq j) t := by
      intro j t
      induction t with
      | zero => intro _; rfl
      | succ t ih =>
        intro hst1
        have hst : stayBall t := hstay_mono (Nat.le_succ t) hst1
        have ht_ball : arch.InHorizonBall (θ_traj t) := hst t le_rfl
        dsimp [θ_traj, vanillaCESGDTraj, Paper.Ch1.sgdUnitTraj]
        rw [arch.hw_unit_step j (vanillaCESGDTraj setting θ₀ t) (setting.opt.batches t) ht_ball]
        dsimp [θ_traj] at ih
        rw [ih hst]
        dsimp [a_gain, ξ_seq]
        split_ifs
        rfl
    have ha_bd : ∀ (j : Fin arch.k_copy) (τ : ℕ), A4.a_min ≤ a_gain j τ := by
      intro j τ
      dsimp [a_gain]
      split_ifs with hb
      · exact A4.ha_gain_lb j (θ_traj τ) (setting.opt.batches τ) hb
      · exact le_rfl
    have hξ_bd : ∀ (j : Fin arch.k_copy) (t : ℕ),
        ‖∑ τ ∈ Finset.range t, ξ_seq j τ‖ ≤ (t : ℝ) * A4.ξ_bar := by
      intro j t
      calc ‖∑ τ ∈ Finset.range t, ξ_seq j τ‖
          ≤ ∑ τ ∈ Finset.range t, ‖ξ_seq j τ‖ := norm_sum_le _ _
        _ ≤ ∑ _τ ∈ Finset.range t, A4.ξ_bar := by
            refine Finset.sum_le_sum fun τ _ => ?_
            dsimp [ξ_seq]
            split_ifs with hb
            · exact A4.hξ_ub j (θ_traj τ) (setting.opt.batches τ) hb
            · rw [norm_zero]; exact hξ_bar_nn
        _ = (t : ℝ) * A4.ξ_bar := by
            rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    let a_bal : Fin arch.k_copy → ℝ := fun _ => 1 / (arch.k_copy : ℝ)
    have ha_bal_cc : Paper.Ch1.IsCCAlloc a_bal := by
      unfold Paper.Ch1.IsCCAlloc
      dsimp [a_bal]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_one_div_cancel hk_pos_real.ne']
    have hτ_bal : Paper.Ch1.cancellationTension a_bal = 1 / (arch.k_copy : ℝ) := by
      unfold Paper.Ch1.cancellationTension Paper.Ch1.sqNorm
      dsimp [a_bal]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hk_pos_real.ne']
    have hCmax0_pos : 0 < 4 * (arch.δ_tube 0) ^ 2 := by
      have := arch.hδ_tube0_pos; positivity
    have hk_inv_le1 : 1 / (arch.k_copy : ℝ) ≤ 1 := by
      rw [div_le_one hk_pos_real]
      exact_mod_cast hk1_nat
    have hE_bal_pos : 0 < (4 * (arch.δ_tube 0) ^ 2) / η ^ 4 :=
      div_pos hCmax0_pos (pow_pos hη 4)
    have htub_hol_bal :
        η ^ 4 * (Paper.Ch1.cancellationTension a_bal) ^ 3 *
          ((4 * (arch.δ_tube 0) ^ 2) / η ^ 4) ≤ 4 * (arch.δ_tube 0) ^ 2 := by
      rw [hτ_bal]
      have hcube_le1 : (1 / (arch.k_copy : ℝ)) ^ 3 ≤ 1 := by
        have hnn : 0 ≤ 1 / (arch.k_copy : ℝ) := by positivity
        calc (1 / (arch.k_copy : ℝ)) ^ 3
            ≤ 1 ^ 3 := pow_le_pow_left₀ hnn hk_inv_le1 3
          _ = 1 := one_pow 3
      have hrew :
          η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * ((4 * (arch.δ_tube 0) ^ 2) / η ^ 4) =
            (1 / (arch.k_copy : ℝ)) ^ 3 * (4 * (arch.δ_tube 0) ^ 2) := by
        field_simp [hη.ne']
      rw [hrew]
      nlinarith
    have hdum_eos : (1 : ℝ) ≤ 2 / η + (A1.C_ov + 1) := by
      have := div_pos (by norm_num : (0 : ℝ) < 2) hη
      have := A1.hC_ov_nn
      linarith
    have hG1_phase0 :=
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
    have hsub_eos_2a : ∀ t : ℕ, (t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
        r_env t ≤ A3.r_EoS ∧ S_seq t ≤ 2 / η := by
      have hlin : ∀ t : ℕ, r_env t ≤ arch.r_loc θ₀ + (t : ℝ) * (η * arch.G_env) := by
        intro t
        induction t with
        | zero => simp [r_env]
        | succ m ih =>
          have hcast : ((m + 1 : ℕ) : ℝ) = (m : ℝ) + 1 := by push_cast; ring
          rw [hcast]
          linarith [(hrenv_step m).2, ih]
      intro t ht
      have hr_le : r_env t ≤ A3.r_EoS := by linarith [hlin t]
      have hpow : (r_env t) ^ (2 * setting.model.depth) ≤ A3.r_EoS ^ (2 * setting.model.depth) :=
        pow_le_pow_left₀ (hrenv_step t).1 hr_le (2 * setting.model.depth)
      have hS_le : S_seq t ≤ 2 / η := by
        calc S_seq t ≤ A3.C_S * (r_env t) ^ (2 * setting.model.depth) := hS_env t
          _ ≤ A3.C_S * A3.r_EoS ^ (2 * setting.model.depth) :=
            mul_le_mul_of_nonneg_left hpow hC_S_pos.le
          _ = 2 / η := hEoS_wall
      exact ⟨hr_le, hS_le⟩
    have hTwarm_budget :
        ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
          (T_warm : ℝ) * (η * arch.derivedStepGradCap) ≤ arch.R_horizon :=
      A4.hTwarm_ball_budget
    refine ⟨hact_laws, hG1_phase0.1, ?_, ?_, ?_⟩
    · intro t ht_eos ht_ball
      have hstay_t : stayBall t := detTraj_inHorizonBall_of_budget arch A1 A3 ht_ball
      obtain ⟨hr_le, hS_le⟩ := hsub_eos_2a t ht_eos
      rw [hr_env_eq t hstay_t] at hr_le
      dsimp [S_seq] at hS_le
      simp only [hstay_t, ↓reduceIte] at hS_le
      exact ⟨hr_le, hS_le⟩
    · refine ⟨hG1_phase0.2.2.1.1, hTwarm_budget, ?_⟩
      intro t ht ht_ball
      have hstay_t : stayBall t := detTraj_inHorizonBall_of_budget arch A1 A3 ht_ball
      obtain ⟨hrad, hcone, hcos⟩ := hG1_phase0.2.2.1.2 t ht
      refine ⟨fun j => ?_, fun j l => ?_⟩
      · have hj1 := hrad j
        have hj2 := hcone j
        dsimp only at hj1 hj2
        rw [← hw_unit_eq j t hstay_t] at hj1 hj2
        exact ⟨hj1.1, hj1.2, hj2⟩
      · have hjl := hcos j l
        dsimp only at hjl
        rw [← hw_unit_eq j t hstay_t, ← hw_unit_eq l t hstay_t] at hjl
        exact hjl
    · intro s r θ_act hsub_act hmargin_act g₁ g₂ θ_E U_s C_max_act h12_s h21_s
      have hE_min_pos : 0 < A2.E_min s :=
        (Finset.lt_inf'_iff _).mpr fun r' _ => A2.hE₀_pos s r'
      have hE_min_le : ∀ r' : Fin arch.p_blk, A2.E_min s ≤ A2.E₀ s r' := fun r' =>
        Finset.inf'_le (A2.E₀ s) (Finset.mem_univ r')
      have hD_max_nn : 0 ≤ A1.D_max s :=
        (mul_nonneg hη.le (norm_nonneg _)).trans
          (A1.hsubEoS_disp s θ_act (fun _ => ⟨0, hn_pos_nat⟩) hsub_act)
      have hδ0_le_s : arch.δ_tube 0 ≤ arch.δ_tube s.castSucc := by
        have hδ_nat : ∀ n (hn : n ≤ K), arch.δ_tube 0 ≤ arch.δ_tube ⟨n, Nat.lt_succ_of_le hn⟩ := by
          intro n
          induction n with
          | zero => intro _; exact le_rfl
          | succ n ih =>
            intro hn
            have hn_lt : n < K := hn
            exact (ih (Nat.le_of_lt hn_lt)).trans (arch.hδ_tube_mono ⟨n, hn_lt⟩)
        exact hδ_nat s.val (Nat.le_of_lt s.isLt)
      have ha_cc_all : ∀ r' : Fin arch.p_blk, Paper.Ch1.IsCCAlloc (arch.a_of s θ_act r') :=
        fun r' => vanillaCCAlloc_sum_eq_one setting hk1_nat arch.layout s θ_act r'
      have hhol_quarter_act :
          ∑ r' : Fin arch.p_blk,
            η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ_act r')) ^ 2 *
              (Paper.Ch1.cancellationTension (arch.a_of s θ_act r') - 1 / (arch.k_copy : ℝ)) *
              (A2.E₀ s r' / 4) ≤
            ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 := by
        have hper : ∀ r' : Fin arch.p_blk,
            η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ_act r')) ^ 2 *
              (Paper.Ch1.cancellationTension (arch.a_of s θ_act r') - 1 / (arch.k_copy : ℝ)) *
              (A2.E₀ s r' / 4) ≤
            ∑ j : Fin arch.k_copy,
              ‖arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r' j‖ ^ 2 := by
          intro r'
          have hE₀_pos := A2.hE₀_pos s r'
          obtain ⟨u_hol, hu_hol, herr_all⟩ := A1.hsubEoS_taylor s θ_act r' hsub_act
          have herr := herr_all (A2.b₁ s) (A2.b₂ s) (A2.hb_active s)
          let a := arch.a_of s θ_act r'
          let err_taylor : Fin arch.k_copy → VanillaInputEuclid setting := fun j =>
            arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r' j -
              (η ^ 2 * Paper.Ch1.cancellationTension a *
                (a j - 1 / (arch.k_copy : ℝ))) • u_hol
          have hblk_proj :
              ∑ j : Fin arch.k_copy,
                  ‖arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r' j‖ ^ 2 ≤
                ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 :=
            vanillaCommPerp_sq_sum_le_starProj setting (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
              (fun s' r'' j₁ j₂ hj =>
                (Prod.mk.inj (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0 s' hj)).2)
              U_s s r' (fun v hv j₁ j₂ => arch.hlayout_U_sym s v hv r' j₁ j₂)
              θ_act (A2.b₁ s) (A2.b₂ s)
          have hdecomp :
              let c_gn : Fin arch.k_copy → VanillaInputEuclid setting :=
                fun j => (η ^ 2 * Paper.Ch1.cancellationTension a * a j) • u_hol
              let c_bar : VanillaInputEuclid setting :=
                (1 / (arch.k_copy : ℝ)) • ∑ i : Fin arch.k_copy, c_gn i
              ∀ j : Fin arch.k_copy,
                arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r' j =
                  (c_gn j - c_bar) + err_taylor j := by
            intro c_gn c_bar j
            have hc_bar_eq :
                c_bar =
                  (η ^ 2 * Paper.Ch1.cancellationTension a * (1 / (arch.k_copy : ℝ))) • u_hol := by
              dsimp [c_bar, c_gn]
              have hsum :
                  (∑ i : Fin arch.k_copy,
                      (η ^ 2 * Paper.Ch1.cancellationTension a * a i) • u_hol) =
                    (η ^ 2 * Paper.Ch1.cancellationTension a *
                      ∑ i : Fin arch.k_copy, a i) • u_hol := by
                rw [← Finset.sum_smul, Finset.mul_sum]
              have ha1 : ∑ i : Fin arch.k_copy, a i = 1 := ha_cc_all r'
              rw [hsum, ha1, mul_one, smul_smul]
              congr 1; ring
            have hdiff : c_gn j - c_bar =
                (η ^ 2 * Paper.Ch1.cancellationTension a *
                  (a j - 1 / (arch.k_copy : ℝ))) • u_hol := by
              rw [hc_bar_eq]; dsimp [c_gn]; rw [← sub_smul]; congr 1; ring
            rw [hdiff]; dsimp [err_taylor]; abel
          have herr_t :
              Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2) ≤
                η ^ 2 * Paper.Ch1.cancellationTension a *
                  Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
                  ((1 / 2 : ℝ) * Real.sqrt (A2.E₀ s r') +
                    0 * η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) := by
            calc Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2)
                ≤ (1 / 2 : ℝ) * η ^ 2 * Paper.Ch1.cancellationTension a *
                    Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
                    Real.sqrt (A2.E₀ s r') := herr
              _ = η ^ 2 * Paper.Ch1.cancellationTension a *
                    Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
                    ((1 / 2 : ℝ) * Real.sqrt (A2.E₀ s r') +
                      0 * η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) := by ring
          have hnc :=
            Paper.Math.DynamicEoS.noncircular_subEoS_holonomy_with_taylor_validity
              U_s arch.hk_copy (ha_cc_all r') g₁ g₂ θ_E u_hol
              (arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r') err_taylor
              (Δ_res := (1 / 2 : ℝ) * Real.sqrt (A2.E₀ s r')) (C_T := 0) (G_w := 0)
              hη hD_max_nn hE₀_pos (A1.hlam_w_pos s)
              (A1.hsubEoS_disp s θ_act (A2.b₁ s) hsub_act)
              (A1.hsubEoS_disp s θ_act (A2.b₂ s) hsub_act)
              (A1.hsubEoS_seg_lip s θ_act (A2.b₁ s) (A2.b₂ s) hsub_act)
              (A1.hsubEoS_seg_lip s θ_act (A2.b₂ s) (A2.b₁ s) hsub_act)
              hu_hol hblk_proj hdecomp herr_t (by linarith)
          calc η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ_act r')) ^ 2 *
                (Paper.Ch1.cancellationTension (arch.a_of s θ_act r') - 1 / (arch.k_copy : ℝ)) *
                (A2.E₀ s r' / 4)
              = (1 / 4 : ℝ) * η ^ 4 *
                  (Paper.Ch1.cancellationTension (arch.a_of s θ_act r')) ^ 2 *
                  (Paper.Ch1.cancellationTension (arch.a_of s θ_act r') - 1 / (arch.k_copy : ℝ)) *
                  A2.E₀ s r' := by ring
            _ ≤ ∑ j : Fin arch.k_copy,
                  ‖arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r' j‖ ^ 2 := hnc.2.1
        calc ∑ r' : Fin arch.p_blk, _
            ≤ ∑ r' : Fin arch.p_blk, ∑ j : Fin arch.k_copy,
                ‖arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r' j‖ ^ 2 :=
              Finset.sum_le_sum fun r' _ => hper r'
          _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 :=
              vanillaCommPerp_sq_sum_le_starProj_multi setting
                (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
                (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0)
                U_s s (arch.hlayout_U_sym s) θ_act (A2.b₁ s) (A2.b₂ s)
      have hpinch_act :=
        Paper.Math.DynamicEoS.subspace_tube_normal_commutator_holonomy_pinch
          U_s hk1_nat (arch.a_of s θ_act) ha_cc_all
          g₁ g₂ θ_E (fun r' => A2.E₀ s r' / 4) hη (arch.hδ_tube_nn s.castSucc)
          (div_pos hE_min_pos (by norm_num : (0 : ℝ) < 4))
          (fun r' => div_le_div_of_nonneg_right (hE_min_le r') (by norm_num))
          h12_s h21_s hhol_quarter_act
      set τ_r := Paper.Ch1.cancellationTension (arch.a_of s θ_act r)
      set c_k : ℝ := 1 / (arch.k_copy : ℝ)
      have hcc_r := Paper.Math.DynamicEoS.ccAlloc_normal_tension_inequalities hk1_nat (ha_cc_all r)
      have hc_pos : 0 < c_k := by dsimp [c_k]; positivity
      have hc_le_τ : c_k ≤ τ_r := hcc_r.2.2.1
      have hcube_split : τ_r ^ 3 ≤ c_k ^ 3 + 3 * (τ_r ^ 2 * (τ_r - c_k)) := by
        have hid : τ_r ^ 3 - c_k ^ 3 = (τ_r - c_k) * (τ_r ^ 2 + τ_r * c_k + c_k ^ 2) := by ring
        have hquad_le : τ_r ^ 2 + τ_r * c_k + c_k ^ 2 ≤ 3 * τ_r ^ 2 := by
          nlinarith [hc_pos, hc_le_τ]
        have hmul := mul_le_mul_of_nonneg_left hquad_le (sub_nonneg.mpr hc_le_τ)
        linarith
      have hden_act : 0 < η ^ 4 * A2.E_min s := mul_pos (pow_pos hη 4) hE_min_pos
      have hcent_mul :
          (η ^ 4 * A2.E_min s) * (τ_r ^ 2 * (τ_r - c_k)) ≤ 16 * (arch.δ_tube s.castSucc) ^ 2 := by
        have hle := hpinch_act.2.1 r
        have hden4 : 0 < η ^ 4 * (A2.E_min s / 4) :=
          mul_pos (pow_pos hη 4) (div_pos hE_min_pos (by norm_num))
        rw [le_div_iff₀ hden4] at hle
        linarith
      have htub_hol_act : η ^ 4 * τ_r ^ 3 * A2.E_min s ≤ C_max_act := by
        have hm := mul_le_mul_of_nonneg_left hcube_split hden_act.le
        dsimp [C_max_act, c_k] at hm hcent_mul ⊢
        linarith
      have hCmax_act_pos : 0 < C_max_act := by
        dsimp [C_max_act]
        positivity
      have hsmall_hol_act :
          η ^ 4 * (A3.E0_init * (arch.r_loc θ₀) ^ (6 * 0)) *
            (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3 < C_max_act := by
        have hδ_sq_le : (arch.δ_tube 0) ^ 2 ≤ (arch.δ_tube s.castSucc) ^ 2 :=
          pow_le_pow_left₀ arch.hδ_tube0_pos.le hδ0_le_s 2
        have h4_le : 4 * (arch.δ_tube 0) ^ 2 ≤ C_max_act := by
          dsimp [C_max_act]
          have h1 : 0 ≤ η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * A2.E_min s := by
            positivity
          linarith
        simpa using lt_of_lt_of_le A3.hsmall_hol h4_le
      have hγ_warm_nn : 0 ≤ A3.γ_warm := (abs_nonneg _).trans hmargin_act
      have hG1_phase1 :=
        Paper.Ch1.theorem_G1B_part3_two_phase_warmup_to_pinch
          (L := 0) hk_pos_nat
          (C_lam := A3.lam_w0) (C_E := A3.E0_init)
          hη hCmax_act_pos A3.hlam0_pos (by simp : A3.lam_w0 ≤ A3.lam_w0 * (arch.r_loc θ₀) ^ (2 * 0))
          A3.hE0_init_pos (by simp : A3.E0_init ≤ A3.E0_init * (arch.r_loc θ₀) ^ (6 * 0))
          A3.hM_unpinched_nn
          (by simpa using A3.hsmall_eos) hsmall_hol_act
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
          (arch.a_of s θ_act r) (ha_cc_all r)
          A1.hC_ov_nn (A1.hlam_w_pos s) hE_min_pos
          hmargin_act hγ_warm_nn
          (A1.hsubEoS_dyn_eos s θ_act r hsub_act) le_rfl htub_hol_act
      obtain ⟨⟨hfish_le, hfish_pos⟩, hdev_eq, hdev_pinch⟩ := hG1_phase1.2.2.2
      exact ⟨hfish_pos, hfish_le, hdev_eq, hdev_pinch⟩

end

end
end
end Paper.CoherentFitting
