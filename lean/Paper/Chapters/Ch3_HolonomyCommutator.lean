module

public import Paper.Math.Commutator.ExactCommutator
public import Paper.Assumptions
public import Paper.Derived.PointLocal
public import Paper.Derived.CommutatorTaylor
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch3_HolonomyCommutator — Chapter 3 (Section 2.3)

Exports the exact finite-step SGD commutator, local curl decomposition, `C^3` non-potential
theorem, three-way commutativity dichotomy, and weight-decay grokking separation over
`Paper.Math.Commutator.*` and `Paper.Assumptions` / `Paper.Derived.*`, and proves
`ch3_subspace_tube_holonomy_and_subEoS_compression` and `ch3_noncircular_subEoS_of_pairSmooth`
via `CommutatorTaylor.lean` and `A1.R_taylor` / `A1.D_max`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Chapter 3 Theorem (`ch3_subspace_tube_holonomy_and_subEoS_compression`)**:
Additive-remainder dichotomy subspace-tube `orthComplProj` holonomy pinch and non-circular
Sub-EoS tension compression (`1 / k_copy ≤ τ_k < 1 < 2 / (η * lam_w)`) across `InSubEoSRegion`
and at `θ₀`. -/
theorem ch3_subspace_tube_holonomy_and_subEoS_compression
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    (∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
      A1.InSubEoSRegion s θ →
      A2.ActiveHolonomyPair s B₁ B₂ →
      let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
      let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
      let θ_E := vanillaParamsToEuclid θ
      let U_s := arch.U s.castSucc
      ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
        (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
          VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
        (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
          VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
        4 * (arch.δ_tube s.castSucc) ^ 2 ∧
      (∀ (r : Fin arch.p_blk) (u_hol : VanillaInputEuclid setting),
        ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
        Real.sqrt (∑ j : Fin arch.k_copy,
            ‖arch.comm_perp_of s θ B₁ B₂ r j -
              (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) *
                (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
          η ^ 2 * A1.R_taylor s →
        0 ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ∧
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 6)
            (16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
            ((16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ^ ((1 : ℝ) / 3)) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
            (16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 /
              (η ^ 4 * A2.E_min s)) ∧
        (arch.δ_tube s.castSucc = 0 → A1.R_taylor s = 0 →
          Paper.Ch1.cancellationTension (arch.a_of s θ r) = 1 / (arch.k_copy : ℝ)))) ∧
    (∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
      arch.InParamBall θ →
      A1.InSubEoSRegion s θ →
      A2.ActiveHolonomyPair s B₁ B₂ →
      ∀ {L_seg : ℝ}, 0 ≤ L_seg →
      ‖vanillaEuclidMiniBatchCEGrad setting B₁
          (vanillaParamsToEuclid θ -
            η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ →
      ‖vanillaEuclidMiniBatchCEGrad setting B₂
          (vanillaParamsToEuclid θ -
            η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ →
      ∀ (r : Fin arch.p_blk) (u_hol : VanillaInputEuclid setting),
        ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
        Real.sqrt (∑ j : Fin arch.k_copy,
            ‖arch.comm_perp_of s θ B₁ B₂ r j -
              (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) *
                (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
          η ^ 2 * A1.R_taylor s →
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 6)
            (16 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
            (16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
        ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2 <
            1 - 1 / (arch.k_copy : ℝ) →
          16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 <
            (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 2 * A2.E₀ s r) →
          1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1) ∧
        1 < 2 / (η * A1.lam_w s)) ∧
    (∀ (s : Fin K) (r : Fin arch.p_blk) {L_seg : ℝ}, 0 ≤ L_seg →
      ‖vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s)
          (vanillaParamsToEuclid θ₀ -
            η • vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s) (vanillaParamsToEuclid θ₀)) -
        vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s) (vanillaParamsToEuclid θ₀)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s) (vanillaParamsToEuclid θ₀)‖ →
      ‖vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s)
          (vanillaParamsToEuclid θ₀ -
            η • vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s) (vanillaParamsToEuclid θ₀)) -
        vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s) (vanillaParamsToEuclid θ₀)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s) (vanillaParamsToEuclid θ₀)‖ →
      ∀ (u_hol : VanillaInputEuclid setting),
        ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
        Real.sqrt (∑ j : Fin arch.k_copy,
            ‖arch.comm_perp_of s θ₀ (A2.b₁ s) (A2.b₂ s) r j -
              (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) *
                (arch.a_of s θ₀ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
          η ^ 2 * A1.R_taylor s →
        (2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2 <
          1 - 1 / (arch.k_copy : ℝ) →
        16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 <
          (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 2 * A2.E₀ s r) →
        1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) < 1 ∧
        1 < 2 / (η * A1.lam_w s)) := by
  intro η n_pool m_b Ω
  have hη : 0 < η := A1.hη_pos
  have hsubEoS_η : ∀ s : Fin K, η * A1.lam_w s < 2 := by
    intro s
    calc η * A1.lam_w s
        < A1.η_cat * A1.lam_w s := mul_lt_mul_of_pos_right A1.hη_lt_cat (A1.hlam_w_pos s)
      _ ≤ 2 := A1.hcat_subEoS s
  have h1_lt_eos : ∀ s : Fin K, 1 < 2 / (η * A1.lam_w s) := fun s =>
    (one_lt_div (mul_pos hη (A1.hlam_w_pos s))).mpr (hsubEoS_η s)
  have htube_pinch :
      ∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
        A1.InSubEoSRegion s θ →
        A2.ActiveHolonomyPair s B₁ B₂ →
        let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
        let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
        let θ_E := vanillaParamsToEuclid θ
        let U_s := arch.U s.castSucc
        ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
          (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
          (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
          4 * (arch.δ_tube s.castSucc) ^ 2 ∧
        (∀ (r : Fin arch.p_blk) (u_hol : VanillaInputEuclid setting),
          ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
          Real.sqrt (∑ j : Fin arch.k_copy,
              ‖arch.comm_perp_of s θ B₁ B₂ r j -
                (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) *
                  (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
            η ^ 2 * A1.R_taylor s →
          0 ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ∧
          (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
            max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 6)
              (16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
            max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
              ((16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ^ ((1 : ℝ) / 3)) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
            max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
              (16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 /
                (η ^ 4 * A2.E_min s)) ∧
          (arch.δ_tube s.castSucc = 0 → A1.R_taylor s = 0 →
            Paper.Ch1.cancellationTension (arch.a_of s θ r) = 1 / (arch.k_copy : ℝ))) := by
    intro s θ B₁ B₂ hsub _hact g₁ g₂ θ_E U_s h12 h21
    have hcomm_sq :
        ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
          4 * (arch.δ_tube s.castSucc) ^ 2 :=
      (Paper.Math.DynamicEoS.subspace_tube_normal_commutator_bound
        U_s g₁ g₂ η (arch.δ_tube s.castSucc) θ_E h12 h21).2
    refine ⟨hcomm_sq, fun r u_hol hu_hol htaylor => ?_⟩
    have hcomm_ub :
        ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j‖ ^ 2 ≤
          4 * (arch.δ_tube s.castSucc) ^ 2 :=
      (vanillaCommPerp_sq_sum_le_starProj setting (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
        (fun s' r' j₁ j₂ hj =>
          (Prod.mk.inj (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0 s' hj)).2)
        U_s s r (fun v hv j₁ j₂ => arch.hlayout_U_sym s v hv r j₁ j₂) θ B₁ B₂).trans hcomm_sq
    obtain ⟨hΔ_nn, hcub, hrpow, hlin⟩ :=
      arch.derived_subspace_tube_pinch_of_R_taylor A2 A1 s θ B₁ B₂ r hsub
        u_hol hu_hol (by positivity) hcomm_ub htaylor
    have hE_min_pos : 0 < A2.E_min s := A2_E_min_pos A2 s
    have hE_le : A2.E_min s ≤ A2.E₀ s r := A2_E_min_le A2 s r
    have hnum_nn : 0 ≤ 2 * (arch.k_copy : ℝ) * A1.R_taylor s := by
      have := A1.hR_taylor_nn s; positivity
    have htay_le :
        2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r) ≤
          2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s) :=
      div_le_div_of_nonneg_left hnum_nn (Real.sqrt_pos.mpr hE_min_pos) (Real.sqrt_le_sqrt hE_le)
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
      Real.rpow_le_rpow (div_nonneg (by positivity) (mul_pos (pow_pos hη 4) (A2.hE₀_pos s r)).le)
        hhol_div_le (by norm_num)
    have hlin_num_nn : 0 ≤ 16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 := by
      positivity
    have hhol_lin_le :
        4 * (arch.k_copy : ℝ) ^ 2 * (4 * (arch.δ_tube s.castSucc) ^ 2) / (η ^ 4 * A2.E₀ s r) ≤
          16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s) := by
      rw [show 4 * (arch.k_copy : ℝ) ^ 2 * (4 * (arch.δ_tube s.castSucc) ^ 2) =
          16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 by ring]
      exact div_le_div_of_nonneg_left hlin_num_nn
        (mul_pos (pow_pos hη 4) hE_min_pos)
        (mul_le_mul_of_nonneg_left hE_le (pow_pos hη 4).le)
    have hlin_min := hlin.trans (max_le_max htay2_le hhol_lin_le)
    refine ⟨hΔ_nn, hcub.trans (max_le_max htay6_le hhol_div_le),
      hrpow.trans (max_le_max htay2_le hhol_rpow_le), hlin_min, ?_⟩
    intro hδ0 hR0
    rw [hδ0, hR0] at hlin_min
    have hzero :
        max ((2 * (arch.k_copy : ℝ) * 0 / Real.sqrt (A2.E_min s)) ^ 2)
          (16 * (arch.k_copy : ℝ) ^ 2 * (0 : ℝ) ^ 2 / (η ^ 4 * A2.E_min s)) = 0 := by
      simp
    rw [hzero] at hlin_min
    linarith
  have hnoncirc_all :
      ∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
        arch.InParamBall θ →
        A1.InSubEoSRegion s θ →
        A2.ActiveHolonomyPair s B₁ B₂ →
        ∀ {L_seg : ℝ}, 0 ≤ L_seg →
        ‖vanillaEuclidMiniBatchCEGrad setting B₁
            (vanillaParamsToEuclid θ -
              η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)) -
          vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ ≤
          L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ →
        ‖vanillaEuclidMiniBatchCEGrad setting B₂
            (vanillaParamsToEuclid θ -
              η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)) -
          vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ ≤
          L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ →
        ∀ (r : Fin arch.p_blk) (u_hol : VanillaInputEuclid setting),
          ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
          Real.sqrt (∑ j : Fin arch.k_copy,
              ‖arch.comm_perp_of s θ B₁ B₂ r j -
                (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) *
                  (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
            η ^ 2 * A1.R_taylor s →
          (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
            max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 6)
              (16 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
            max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
              (16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
          ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2 <
              1 - 1 / (arch.k_copy : ℝ) →
            16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 <
              (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 2 * A2.E₀ s r) →
            1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
            Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1) ∧
          1 < 2 / (η * A1.lam_w s) := by
    intro s θ B₁ B₂ hball hsub _hact L_seg hL_seg hlip₁ hlip₂ r u_hol hu_hol htaylor
    have hcomp := arch.derived_noncircular_subEoS_of_R_taylor A2 A1 s θ B₁ B₂ r
      hball hsub hL_seg hlip₁ hlip₂ u_hol hu_hol htaylor
    exact ⟨hcomp.2.1, hcomp.2.2.2.1, hcomp.2.2.2.2, h1_lt_eos s⟩
  refine ⟨htube_pinch, hnoncirc_all, fun s r L_seg hL_seg hlip₁ hlip₂ u_hol hu_hol htaylor htay_lt hlt => ?_⟩
  have h0 := hnoncirc_all s θ₀ (A2.b₁ s) (A2.b₂ s) (A3.hθ0_corridor s).1 (A3.hθ0_subEoS s)
    (A2.hb_active s) hL_seg hlip₁ hlip₂ r u_hol hu_hol htaylor
  exact ⟨(h0.2.2.1 htay_lt hlt).1, (h0.2.2.1 htay_lt hlt).2, h0.2.2.2⟩

/-- **Derived `VanillaPairSmooth` Specialization of Non-Circular Sub-EoS Compression
(`ch3_noncircular_subEoS_of_pairSmooth`)**:
Discharges `L_seg`, `hlip₁`, and `hlip₂` automatically via `derivedGradLip` on
`B(0, arch.R_par + A1.D_max)` (unconditional for `.tanh`, segment-smooth for `.relu`). -/
theorem ch3_noncircular_subEoS_of_pairSmooth
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (r : Fin arch.p_blk)
    (hball : arch.InParamBall θ)
    (hsub : A1.InSubEoSRegion s θ)
    (hact : A2.ActiveHolonomyPair s B₁ B₂)
    (hs₁ : ∀ m : Fin setting.opt.batchSize,
      VanillaPairSmooth setting.model
        (euclidToVanillaParams
          (vanillaParamsToEuclid θ -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)))
        θ (setting.data.X (B₁ m)))
    (hs₂ : ∀ m : Fin setting.opt.batchSize,
      VanillaPairSmooth setting.model
        (euclidToVanillaParams
          (vanillaParamsToEuclid θ -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)))
        θ (setting.data.X (B₂ m)))
    (u_hol : VanillaInputEuclid setting)
    (hu_hol : ‖u_hol‖ = Real.sqrt (A2.E₀ s r))
    (htaylor :
      Real.sqrt (∑ j : Fin arch.k_copy,
          ‖arch.comm_perp_of s θ B₁ B₂ r j -
            (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) *
              (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
        setting.opt.η ^ 2 * A1.R_taylor s) :
    let η : ℝ := setting.opt.η
    let L_seg : ℝ := derivedGradLip setting.model (arch.R_par + A1.D_max) setting.R_x
    (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 6)
        (16 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
    Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
        (16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
    ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2 <
        1 - 1 / (arch.k_copy : ℝ) →
      16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 <
        (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 2 * A2.E₀ s r) →
      1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
      Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1) ∧
    1 < 2 / (η * A1.lam_w s) := by
  intro η L_seg
  have hL_nn : 0 ≤ L_seg := Real.sqrt_nonneg _
  have hθ_ext : ‖vanillaParamsToEuclid θ‖ ≤ arch.R_par + A1.D_max :=
    le_trans hball (le_add_of_nonneg_right (A1_D_max_nn A1))
  have hstep_ball : ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      ‖vanillaParamsToEuclid θ -
        η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤
      arch.R_par + A1.D_max := fun B => by
    have hg : ‖η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ A1.D_max := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos A1.hη_pos]
      exact mul_le_mul_of_nonneg_left (arch.arch_step_euclid_bd θ B hball) A1.hη_pos.le
    exact (norm_sub_le _ _).trans (add_le_add hball hg)
  have hlip_gen : ∀ B₁' B₂' : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      (∀ m, VanillaPairSmooth setting.model
        (euclidToVanillaParams
          (vanillaParamsToEuclid θ -
            η • vanillaEuclidMiniBatchCEGrad setting B₂' (vanillaParamsToEuclid θ)))
        θ (setting.data.X (B₁' m))) →
      ‖vanillaEuclidMiniBatchCEGrad setting B₁'
          (vanillaParamsToEuclid θ -
            η • vanillaEuclidMiniBatchCEGrad setting B₂' (vanillaParamsToEuclid θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₁' (vanillaParamsToEuclid θ)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting B₂' (vanillaParamsToEuclid θ)‖ := by
    intro B₁' B₂' hs'
    have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
    have h := vanillaEuclidMiniBatchCEGrad_lip_on_ball setting setting.dataset_input_norm_le_R_x
      B₁'
      (vanillaParamsToEuclid θ -
        η • vanillaEuclidMiniBatchCEGrad setting B₂' (vanillaParamsToEuclid θ))
      (vanillaParamsToEuclid θ) (hstep_ball B₂') hθ_ext
      (fun m => by simpa [hθ_rt] using hs' m)
    refine h.trans_eq ?_
    congr 1
    rw [sub_sub_cancel_left, norm_neg]
  have hmain := (ch3_subspace_tube_holonomy_and_subEoS_compression setting θ₀ arch A2 A1 A3).2.1
    s θ B₁ B₂ hball hsub hact hL_nn (hlip_gen B₁ B₂ hs₁) (hlip_gen B₂ B₁ hs₂)
    r u_hol hu_hol htaylor
  exact hmain

end
end
end Paper.CoherentFitting
