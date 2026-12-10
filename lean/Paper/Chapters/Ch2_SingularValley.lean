module

public import Paper.Math.Spectral.SchurSingularValley
public import Paper.Math.Spectral.SpectralMoorePenrose
public import Paper.Assumptions
public import Paper.Derived.PointLocal
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch2_SingularValley — Chapter 2 (Section 2.2)

Exports the singular-valley Moore–Penrose Schur complement, Gauss–Newton Cross-Hessian rank,
and spectral variance bounds over `Paper.Math.Spectral.*` and `Paper.Assumptions` / `Paper.Derived.*`,
and proves `ch2_stableRank_confinement_on_horizon_ball` (width-independent `stableRank`
confinement on `InHorizonBall` from `(C5)`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Chapter 2 Theorem (`ch2_stableRank_confinement_on_horizon_ball`)**:
Width-independent Cross-Hessian `stableRank` confinement & orthogonal-complement projection
bound on `arch.InHorizonBall θ` (`(C5)` of `vanilla_coherent_fitting_strict_four_assumptions`). -/
theorem ch2_stableRank_confinement_on_horizon_ball
    (setting : VanillaSetting)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    ∀ (m : Fin (K + 1)) (θ : VanillaParams setting.model) {σ_par : ℝ},
      arch.InHorizonBall θ →
      0 < σ_par →
      σ_par ≤
        ‖Paper.Ch5.colLinMap
          (fun j =>
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model))‖ →
      Paper.Ch5.stableRank (arch.v_M_of θ) ≤
        (Module.finrank ℝ (arch.U m) : ℝ) +
          (C_out : ℝ) * A4.L_M ^ 2 *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 /
            σ_par ^ 2 := by
  intro C_out m θ σ_par hball hσ_pos hσ_le
  have hop_pos :
      0 <
        ‖Paper.Ch5.colLinMap
          (fun j =>
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model))‖ :=
    lt_of_lt_of_le hσ_pos hσ_le
  have hsr :=
    (stableRank_bound_near_coherent_subspace (arch.v_M_of θ) (arch.U m) hop_pos).2.2
  have hperp_sq :
      Paper.Ch5.colFrobNormSq
        (fun j =>
          arch.v_M_of θ j -
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model)) ≤
      (C_out : ℝ) * A4.L_M ^ 2 *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 := by
    unfold Paper.Ch5.colFrobNormSq
    calc ∑ j : Fin C_out,
          ‖arch.v_M_of θ j -
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model)‖ ^ 2
        ≤ ∑ _j : Fin C_out,
            (A4.L_M *
              ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m)
                (vanillaParamsToEuclid θ)‖) ^ 2 :=
          Finset.sum_le_sum fun j _ =>
            pow_le_pow_left₀ (norm_nonneg _) (A4.hv_M_lip m θ j hball) 2
      _ = (C_out : ℝ) * A4.L_M ^ 2 *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m)
              (vanillaParamsToEuclid θ)‖ ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
  have hσ_sq_le :
      σ_par ^ 2 ≤
        ‖Paper.Ch5.colLinMap
          (fun j =>
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model))‖ ^ 2 :=
    pow_le_pow_left₀ hσ_pos.le hσ_le 2
  have hfrob_nn :
      0 ≤
        Paper.Ch5.colFrobNormSq
          (fun j =>
            arch.v_M_of θ j -
              ((arch.U m).starProjection (arch.v_M_of θ j) :
                VanillaParamSpace setting.model)) :=
    Finset.sum_nonneg fun j _ => sq_nonneg _
  have hquot_le :
      Paper.Ch5.colFrobNormSq
        (fun j =>
          arch.v_M_of θ j -
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model)) /
        ‖Paper.Ch5.colLinMap
          (fun j =>
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model))‖ ^ 2 ≤
      (C_out : ℝ) * A4.L_M ^ 2 *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 /
        σ_par ^ 2 := by
    calc Paper.Ch5.colFrobNormSq _ / ‖Paper.Ch5.colLinMap _‖ ^ 2
        ≤ Paper.Ch5.colFrobNormSq _ / σ_par ^ 2 :=
          div_le_div_of_nonneg_left hfrob_nn (pow_pos hσ_pos 2) hσ_sq_le
      _ ≤ (C_out : ℝ) * A4.L_M ^ 2 *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 /
            σ_par ^ 2 :=
          div_le_div_of_nonneg_right hperp_sq (pow_pos hσ_pos 2).le
  linarith

end
end
end Paper.CoherentFitting
