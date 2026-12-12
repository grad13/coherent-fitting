module

public import Paper.Math.Kronecker.AsyncTransport
public import Paper.Math.Kronecker.AlignmentAndWarmup
public import Paper.Assumptions
public import Paper.Derived.PointLocal
public import Paper.Derived.PoolMeanExpectation
public import Paper.Derived.CommutatorTaylor
public import Paper.Derived.RelativeDepthOperator
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch1_KroneckerAndAlignment — Chapter 1 (Section 2.1)

Exports the Kronecker transport, Parseval filtration, rational effective-rate law, CC-fiber EoS
compactification, and Phase-0 cone-alignment results over `Paper.Math.Kronecker.*` and
`Paper.Assumptions` / `Paper.Derived.*`, and proves `ch1_phase0_cone_alignment_and_pinch`
from the clean four Standing Assumptions (`A1`–`A4`).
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
pinch activation `(C2)` directly from `(A1, A2, A3, A4)`. -/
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
      (A3.M_unpinched + 1 / (arch.k_copy : ℝ) < 2 / (η * A3.lam_w0)) ∧
      (∀ t : ℕ, (t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
        (∀ τ < t, arch.InAllCorridors (vanillaCESGDTraj setting θ₀ τ) ∧
          arch.InParamBall (vanillaCESGDTraj setting θ₀ τ)) →
        arch.r_loc (vanillaCESGDTraj setting θ₀ t) ≤ A3.r_EoS ∧
        A3.S_loc (vanillaCESGDTraj setting θ₀ t) ≤ 2 / η) ∧
      (0 < T_warm ∧
        (∀ (θ : VanillaParams setting.model) (j : Fin arch.k_copy),
          arch.InAllCorridors θ →
          (∀ s : Fin K, arch.stageMarginObs s θ < arch.γ₀) →
          A4.a_min ≤ poolAGainLoc setting arch.unitIdx arch.b_coh j θ ∧
          ‖poolXiLoc setting arch.unitIdx arch.b_coh j θ‖ ≤ A4.ξ_bar ∧
          ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B •
              arch.w_unit j (vanillaCESGDStep setting B θ) =
            arch.w_unit j θ +
              η • (poolAGainLoc setting arch.unitIdx arch.b_coh j θ • arch.b_coh +
                poolXiLoc setting arch.unitIdx arch.b_coh j θ)) ∧
        ∀ t : ℕ, T_warm ≤ t →
          (∀ τ < t, arch.InAllCorridors (vanillaCESGDTraj setting θ₀ τ)) →
          (∀ τ < t, ∀ s : Fin K, arch.stageMarginObs s (vanillaCESGDTraj setting θ₀ τ) < arch.γ₀) →
          let w_pool : Fin arch.k_copy → ℕ → VanillaInputEuclid setting := fun j =>
            Paper.Ch1.sgdUnitTraj (arch.w_unit j θ₀) arch.b_coh η
              (fun τ => poolAGainLoc setting arch.unitIdx arch.b_coh j
                (vanillaCESGDTraj setting θ₀ τ))
              (fun τ => poolXiLoc setting arch.unitIdx arch.b_coh j
                (vanillaCESGDTraj setting θ₀ τ))
          (∀ j : Fin arch.k_copy,
            A3.r_act ≤ inner ℝ (w_pool j t) u_phase0 ∧
            A3.r_act ≤ ‖w_pool j t‖ ∧
            1 - (inner ℝ (w_pool j t) u_phase0 / ‖w_pool j t‖) ^ 2 ≤
              A3.γ_target ^ 2) ∧
          (∀ j l : Fin arch.k_copy,
            1 - 2 * A3.γ_target ^ 2 ≤
              inner ℝ (w_pool j t) (w_pool l t) /
                (‖w_pool j t‖ * ‖w_pool l t‖))) ∧
      (∀ (s : Fin K) (r : Fin arch.p_blk) (θ_act : VanillaParams setting.model),
        A1.InSubEoSRegion s θ_act →
        |arch.stageMarginObs s θ_act| ≤ A3.γ_warm →
        let g₁ := vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s)
        let g₂ := vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s)
        let θ_E := vanillaParamsToEuclid θ_act
        let U_s := arch.U s.castSucc
        ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
          (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
          (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        ∀ (u_hol : VanillaInputEuclid setting),
          ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
          Real.sqrt (∑ j : Fin arch.k_copy,
              ‖arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r j -
                (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ_act r) *
                  (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
            η ^ 2 * A1.R_taylor s →
        0 < Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ∧
        Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ≤
          Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s θ_act) ∧
        ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 =
          Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ) ∧
        (Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 6)
            (16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ∧
        ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
            ((16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ^ ((1 : ℝ) / 3)) ∧
        1 < 2 / (η * A1.lam_w s))) := by
  intro η n_pool m_b C_out Ω u_phase0 T_warm
  have hη : 0 < η := A1.hη_pos
  have hk_pos_nat : 0 < arch.k_copy := lt_of_lt_of_le (by decide : 0 < 2) arch.hk_copy
  have hk1_nat : 1 ≤ arch.k_copy := le_trans (by decide : 1 ≤ 2) arch.hk_copy
  have hk_pos_real : (0 : ℝ) < (arch.k_copy : ℝ) := Nat.cast_pos.mpr hk_pos_nat
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hξ_bar_nn : 0 ≤ A4.ξ_bar :=
    (norm_nonneg _).trans (A4.hξ_ub ⟨0, hk_pos_nat⟩ θ₀ A3.hθ0_corridor)
  have hr_EoS_pos : 0 < A3.r_EoS :=
    (arch.hr_loc_nn θ₀).trans_lt A3.hr0_lt_EoS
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
    let a_gain : Fin arch.k_copy → ℕ → ℝ := fun j τ =>
      if arch.InAllCorridors (θ_traj τ) ∧ ∀ s : Fin K, arch.stageMarginObs s (θ_traj τ) < arch.γ₀ then
        poolAGainLoc setting arch.unitIdx arch.b_coh j (θ_traj τ)
      else A4.a_min
    let ξ_seq : Fin arch.k_copy → ℕ → VanillaInputEuclid setting := fun j τ =>
      if arch.InAllCorridors (θ_traj τ) then
        poolXiLoc setting arch.unitIdx arch.b_coh j (θ_traj τ)
      else 0
    have hw_pool_eq : ∀ (j : Fin arch.k_copy) (t : ℕ),
        (∀ τ < t, arch.InAllCorridors (θ_traj τ)) →
        (∀ τ < t, ∀ s : Fin K, arch.stageMarginObs s (θ_traj τ) < arch.γ₀) →
        Paper.Ch1.sgdUnitTraj (arch.w_unit j θ₀) arch.b_coh η
          (fun τ => poolAGainLoc setting arch.unitIdx arch.b_coh j (θ_traj τ))
          (fun τ => poolXiLoc setting arch.unitIdx arch.b_coh j (θ_traj τ)) t =
          Paper.Ch1.sgdUnitTraj (arch.w_unit j θ₀) arch.b_coh η (a_gain j) (ξ_seq j) t := by
      intro j t hstay hpre
      induction t with
      | zero => rfl
      | succ k ih =>
        have hk_stay : ∀ τ < k, arch.InAllCorridors (θ_traj τ) :=
          fun τ hτ => hstay τ (lt_trans hτ (Nat.lt_succ_self k))
        have hk_pre : ∀ τ < k, ∀ s : Fin K, arch.stageMarginObs s (θ_traj τ) < arch.γ₀ :=
          fun τ hτ => hpre τ (lt_trans hτ (Nat.lt_succ_self k))
        have hk_corr : arch.InAllCorridors (θ_traj k) := hstay k (Nat.lt_succ_self k)
        have hk_marg : ∀ s : Fin K, arch.stageMarginObs s (θ_traj k) < arch.γ₀ :=
          hpre k (Nat.lt_succ_self k)
        dsimp [Paper.Ch1.sgdUnitTraj]
        rw [ih hk_stay hk_pre]
        dsimp [a_gain, ξ_seq]
        rw [ite_eq_left ⟨hk_corr, hk_marg⟩, ite_eq_left hk_corr]
    have ha_bd : ∀ (j : Fin arch.k_copy) (τ : ℕ), A4.a_min ≤ a_gain j τ := by
      intro j τ
      dsimp [a_gain]
      split_ifs with hc
      · exact A4.ha_gain_lb j (θ_traj τ) hc.1 hc.2
      · exact le_rfl
    have hξ_bd : ∀ (j : Fin arch.k_copy) (t : ℕ),
        ‖∑ τ ∈ Finset.range t, ξ_seq j τ‖ ≤ (t : ℝ) * A4.ξ_bar := by
      intro j t
      calc ‖∑ τ ∈ Finset.range t, ξ_seq j τ‖
          ≤ ∑ τ ∈ Finset.range t, ‖ξ_seq j τ‖ := norm_sum_le _ _
        _ ≤ ∑ _τ ∈ Finset.range t, A4.ξ_bar := by
            refine Finset.sum_le_sum fun τ _ => ?_
            dsimp [ξ_seq]
            split_ifs with hc
            · exact A4.hξ_ub j (θ_traj τ) hc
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
    have hM_k_pos : 0 < A3.M_unpinched + 1 / (arch.k_copy : ℝ) := by
      have := A3.hM_unpinched_nn; positivity
    let E0_init_loc : ℝ :=
      (2 * (arch.δ_tube 0) ^ 2) / (η ^ 4 * (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3)
    have hE0_init_loc_pos : 0 < E0_init_loc := by
      dsimp [E0_init_loc]; have := arch.hδ_tube0_pos; positivity
    have hsmall_hol_loc :
        η ^ 4 * (E0_init_loc * (arch.r_loc θ₀) ^ (6 * 0)) *
            (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3 <
          4 * (arch.δ_tube 0) ^ 2 := by
      simp only [Nat.mul_zero, pow_zero, mul_one]
      have hEq :
          η ^ 4 * E0_init_loc * (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3 =
            2 * (arch.δ_tube 0) ^ 2 := by
        have hden : η ^ 4 * (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3 ≠ 0 := by positivity
        dsimp [E0_init_loc]
        calc η ^ 4 * (2 * arch.δ_tube 0 ^ 2 / (η ^ 4 * (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3)) *
              (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3
            = (2 * arch.δ_tube 0 ^ 2 / (η ^ 4 * (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3)) *
                (η ^ 4 * (A3.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3) := by ring
          _ = 2 * arch.δ_tube 0 ^ 2 := div_mul_cancel₀ _ hden
      rw [hEq]
      linarith [hCmax0_pos]
    have hG1_phase0 :=
      Paper.Ch1.theorem_G1B_part3_two_phase_warmup_to_pinch
        (L := 0) hk_pos_nat
        (C_lam := A3.lam_w0) (C_E := E0_init_loc)
        hη hCmax0_pos A3.hlam0_pos (by simp : A3.lam_w0 ≤ A3.lam_w0 * (arch.r_loc θ₀) ^ (2 * 0))
        hE0_init_loc_pos (by simp : E0_init_loc ≤ E0_init_loc * (arch.r_loc θ₀) ^ (6 * 0))
        A3.hM_unpinched_nn
        (by simpa using A3.hsmall_eos) hsmall_hol_loc
        (fun _ => arch.r_loc θ₀) (fun _ => (0 : ℝ))
        (r_EoS := arch.r_loc θ₀ + 1) (G_env := 1) (C_S := 2 / η)
        (arch.hr_loc_nn θ₀) (lt_add_one _) zero_lt_one (div_pos two_pos hη)
        (by simp) rfl
        (fun _ => ⟨arch.hr_loc_nn θ₀, le_add_of_nonneg_right (mul_nonneg hη.le zero_le_one)⟩)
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
    have hr_lin_traj : ∀ t : ℕ,
        (∀ τ < t, arch.InParamBall (θ_traj τ)) →
        arch.r_loc (θ_traj t) ≤ arch.r_loc θ₀ + (t : ℝ) * (η * arch.G_env) := by
      intro t
      induction t with
      | zero => intro _; simp [θ_traj, vanillaCESGDTraj]
      | succ m ih =>
        intro hball_m1
        have hball_m : ∀ τ < m, arch.InParamBall (θ_traj τ) :=
          fun τ hτ => hball_m1 τ (lt_trans hτ (Nat.lt_succ_self m))
        have hstep := arch.hr_loc_step (θ_traj m) (setting.opt.batches m) hη.le
          (hball_m1 m (Nat.lt_succ_self m))
        have hcast : ((m + 1 : ℕ) : ℝ) = (m : ℝ) + 1 := by push_cast; ring
        rw [hcast]
        exact hstep.trans (by linarith [ih hball_m])
    have hpool_snr : ∀ (θ : VanillaParams setting.model) (j : Fin arch.k_copy),
        arch.InAllCorridors θ →
        (∀ s : Fin K, arch.stageMarginObs s θ < arch.γ₀) →
        A4.a_min ≤ poolAGainLoc setting arch.unitIdx arch.b_coh j θ ∧
        ‖poolXiLoc setting arch.unitIdx arch.b_coh j θ‖ ≤ A4.ξ_bar ∧
        ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B •
            arch.w_unit j (vanillaCESGDStep setting B θ) =
          arch.w_unit j θ +
            η • (poolAGainLoc setting arch.unitIdx arch.b_coh j θ • arch.b_coh +
              poolXiLoc setting arch.unitIdx arch.b_coh j θ) := by
      intro θ j hcorr hpre
      refine ⟨A4.ha_gain_lb j θ hcorr hpre, A4.hξ_ub j θ hcorr, ?_⟩
      have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_b :=
        pow_pos (Nat.cast_pos.mpr hn_pos_nat) m_b
      have hp_sum : ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B = 1 := by
        dsimp [Paper.Ch5.finitePoolBatchProb, Ω]
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
      have hstep : ∀ B : Ω,
          Paper.Ch5.finitePoolBatchProb n_pool m_b B •
              arch.w_unit j (vanillaCESGDStep setting B θ) =
            Paper.Ch5.finitePoolBatchProb n_pool m_b B • arch.w_unit j θ -
              η • (Paper.Ch5.finitePoolBatchProb n_pool m_b B •
                vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) := fun B => by
        dsimp [VanillaStageArchitecture.w_unit]
        rw [vanillaFirstLayerUnitWeight_step_eq setting (arch.unitIdx j) B θ, smul_sub, smul_comm]
      rw [Finset.sum_congr rfl fun B _ => hstep B, Finset.sum_sub_distrib,
        ← Finset.sum_smul, hp_sum, one_smul, ← Finset.smul_sum,
        expect_firstLayerUnitGrad_eq_pool setting (arch.unitIdx j) θ]
      have hdecomp :
          poolAGainLoc setting arch.unitIdx arch.b_coh j θ • arch.b_coh +
            poolXiLoc setting arch.unitIdx arch.b_coh j θ =
          -vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ := by
        dsimp [poolXiLoc]
        abel
      rw [hdecomp, smul_neg, sub_eq_add_neg]
    have hunpinched_eos : A3.M_unpinched + 1 / (arch.k_copy : ℝ) < 2 / (η * A3.lam_w0) := by
      rw [lt_div_iff₀ (mul_pos hη A3.hlam0_pos), mul_comm]
      exact A3.hsmall_eos
    refine ⟨hact_laws, hunpinched_eos, ?_, ?_, ?_⟩
    · intro t ht_eos hstay
      have hr_le : arch.r_loc (θ_traj t) ≤ A3.r_EoS :=
        (hr_lin_traj t (fun τ hτ => (hstay τ hτ).2)).trans (by linarith)
      have hr_nn : 0 ≤ arch.r_loc (θ_traj t) :=
        vanillaWeightSubFrobNorm_nonneg setting.model arch.rLocLayers (θ_traj t)
      have hpow : (arch.r_loc (θ_traj t)) ^ (2 * setting.model.depth) ≤
          A3.r_EoS ^ (2 * setting.model.depth) :=
        pow_le_pow_left₀ hr_nn hr_le (2 * setting.model.depth)
      refine ⟨hr_le, ?_⟩
      calc A3.S_loc (θ_traj t) = A3.C_S * (arch.r_loc (θ_traj t)) ^ (2 * setting.model.depth) := rfl
        _ ≤ A3.C_S * A3.r_EoS ^ (2 * setting.model.depth) :=
            mul_le_mul_of_nonneg_left hpow hC_S_pos.le
        _ = 2 / η := hEoS_wall
    · refine ⟨hG1_phase0.2.2.1.1, hpool_snr, ?_⟩
      intro t ht hstay hpre
      obtain ⟨hrad, hcone, hcos⟩ := hG1_phase0.2.2.1.2 t ht
      refine ⟨fun j => ?_, fun j l => ?_⟩
      · have hj1 := hrad j
        have hj2 := hcone j
        dsimp only at hj1 hj2
        rw [← hw_pool_eq j t hstay hpre] at hj1 hj2
        exact ⟨hj1.1, hj1.2, hj2⟩
      · have hjl := hcos j l
        dsimp only at hjl
        rw [← hw_pool_eq j t hstay hpre, ← hw_pool_eq l t hstay hpre] at hjl
        exact hjl
    · intro s r θ_act hsub_act hmargin_act g₁ g₂ θ_E U_s h12_s h21_s u_hol hu_hol htaylor
      have hγ_warm_nn : 0 ≤ A3.γ_warm := (abs_nonneg _).trans hmargin_act
      have hG1_phase1 :=
        Paper.Ch1.theorem_G1B_part3_two_phase_warmup_to_pinch
          (L := 0) hk_pos_nat
          (C_lam := A3.lam_w0) (C_E := E0_init_loc)
          hη hCmax0_pos A3.hlam0_pos (by simp : A3.lam_w0 ≤ A3.lam_w0 * (arch.r_loc θ₀) ^ (2 * 0))
          hE0_init_loc_pos (by simp : E0_init_loc ≤ E0_init_loc * (arch.r_loc θ₀) ^ (6 * 0))
          A3.hM_unpinched_nn
          (by simpa using A3.hsmall_eos) hsmall_hol_loc
          (fun _ => arch.r_loc θ₀) (fun _ => (0 : ℝ))
          (r_EoS := arch.r_loc θ₀ + 1) (G_env := 1) (C_S := 2 / η)
          (arch.hr_loc_nn θ₀) (lt_add_one _) zero_lt_one (div_pos two_pos hη)
          (by simp) rfl
          (fun _ => ⟨arch.hr_loc_nn θ₀, le_add_of_nonneg_right (mul_nonneg hη.le zero_le_one)⟩)
          (fun _ => by simp; exact (div_pos two_pos hη).le)
          (fun j => arch.w_unit j θ₀) arch.b_coh arch.hb_coh_pos
          a_gain ξ_seq A4.ha_min_pos hξ_bar_nn A3.hr_act_pos
          A3.hγ_target_pos A3.hγ_target_lt1 A4.hphase0_snr
          (fun j => arch.hw_unit_norm_le_r_loc j θ₀) ha_bd hξ_bd
          a_bal ha_bal_cc
          (C_ov := A1.C_ov + 1) (lam_act := 1)
          (E_act := (4 * (arch.δ_tube 0) ^ 2) / η ^ 4) (S_post := 1)
          (γ_margin := arch.stageMarginObs s θ_act) (γ_warm := A3.γ_warm)
          (by linarith [A1.hC_ov_nn]) (by norm_num) hE_bal_pos
          hmargin_act hγ_warm_nn
          (by rw [hτ_bal, mul_one]; exact hk_inv_le1) hdum_eos htub_hol_bal
      obtain ⟨hfish_le, hfish_pos⟩ := hG1_phase1.2.2.2.1
      have ha_cc : Paper.Ch1.IsCCAlloc (arch.a_of s θ_act r) :=
        arch.ha_cc s θ_act r hsub_act
      have hdev_eq :
          ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 =
            Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ) :=
        (Paper.Math.DynamicEoS.ccAlloc_normal_tension_inequalities hk1_nat ha_cc).1
      have hcomm_sq :
          ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
            4 * (arch.δ_tube s.castSucc) ^ 2 :=
        (Paper.Math.DynamicEoS.subspace_tube_normal_commutator_bound
          U_s g₁ g₂ η (arch.δ_tube s.castSucc) θ_E h12_s h21_s).2
      have hcomm_ub :
          ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r j‖ ^ 2 ≤
            4 * (arch.δ_tube s.castSucc) ^ 2 :=
        (vanillaCommPerp_sq_sum_le_starProj setting (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
          (fun s' r' j₁ j₂ hj =>
            (Prod.mk.inj (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0 s' hj)).2)
          U_s s r (fun v hv j₁ j₂ => arch.hlayout_U_sym s v hv r j₁ j₂)
          θ_act (A2.b₁ s) (A2.b₂ s)).trans hcomm_sq
      have hpinch := arch.derived_subspace_tube_pinch_of_R_taylor A2 A1 s θ_act
        (A2.b₁ s) (A2.b₂ s) r hsub_act u_hol hu_hol (by positivity) hcomm_ub htaylor
      have hE_min_pos : 0 < A2.E_min s := A2_E_min_pos A2 s
      have hE_le : A2.E_min s ≤ A2.E₀ s r := A2_E_min_le A2 s r
      have hnum_nn : 0 ≤ 2 * (arch.k_copy : ℝ) * A1.R_taylor s := by
        have := A1.hR_taylor_nn s; positivity
      have htay_le :
          2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r) ≤
            2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s) :=
        div_le_div_of_nonneg_left hnum_nn (Real.sqrt_pos.mpr hE_min_pos)
          (Real.sqrt_le_sqrt hE_le)
      have htay_nn : 0 ≤ 2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r) :=
        div_nonneg hnum_nn (Real.sqrt_nonneg _)
      have htay2_le := pow_le_pow_left₀ htay_nn htay_le 2
      have htay6_le := pow_le_pow_left₀ htay_nn htay_le 6
      have hhol_num_nn : 0 ≤ 16 * (arch.δ_tube s.castSucc) ^ 2 := by positivity
      have hhol_div_le :
          4 * (4 * (arch.δ_tube s.castSucc) ^ 2) / (η ^ 4 * A2.E₀ s r) ≤
            16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s) := by
        rw [show 4 * (4 * (arch.δ_tube s.castSucc) ^ 2) = 16 * (arch.δ_tube s.castSucc) ^ 2 by ring]
        exact div_le_div_of_nonneg_left hhol_num_nn
          (mul_pos (pow_pos hη 4) hE_min_pos)
          (mul_le_mul_of_nonneg_left hE_le (pow_pos hη 4).le)
      have hhol_rpow_le :
          (4 * (4 * (arch.δ_tube s.castSucc) ^ 2) / (η ^ 4 * A2.E₀ s r)) ^ ((1 : ℝ) / 3) ≤
            (16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ^ ((1 : ℝ) / 3) :=
        Real.rpow_le_rpow
          (div_nonneg (by positivity) (mul_pos (pow_pos hη 4) (A2.hE₀_pos s r)).le)
          hhol_div_le (by norm_num)
      have hsubEoS_η : η * A1.lam_w s < 2 := by
        calc η * A1.lam_w s
            < A1.η_cat * A1.lam_w s := mul_lt_mul_of_pos_right A1.hη_lt_cat (A1.hlam_w_pos s)
          _ ≤ 2 := A1.hcat_subEoS s
      have h1_lt_eos : 1 < 2 / (η * A1.lam_w s) :=
        (one_lt_div (mul_pos hη (A1.hlam_w_pos s))).mpr hsubEoS_η
      refine ⟨hfish_pos, hfish_le, hdev_eq,
        hpinch.2.1.trans (max_le_max htay6_le hhol_div_le), ?_, h1_lt_eos⟩
      rw [hdev_eq]
      exact hpinch.2.2.1.trans (max_le_max htay2_le hhol_rpow_le)

end

end
end
end Paper.CoherentFitting
