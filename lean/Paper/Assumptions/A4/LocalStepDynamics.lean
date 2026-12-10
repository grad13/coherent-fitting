module

public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Math.Splitting.DiscreteClosureAndMulticlass

/-!
# Paper.Assumptions.A4.LocalStepDynamics — 1-Step Data-Margin, Seed & Jacobian Conditions (A4)

Isolates the **5** point-local 1-step data/margin/seed/Jacobian equations formalizing Standing
Assumption (A4):
1. `hm_dir_step_loc` — pre-saturation 1-step directional margin increase
2. `hm_self_step_loc` — post-saturation CE self-repair step
3. `hm_pre_step_loc` — pre-stage 1-step margin drift floor `κ_pre`
4. `hs_surv_loc` — 1-step transverse symmetry-breaking seed survival
5. `hv_M_lip` — logit-Jacobian orthogonal-complement Lipschitzness

See `Paper/Assumptions/A4/README.md`. All multi-step consequences live strictly in `Paper/Derived/`.
Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A4 Point-Local 1-Step Margin, Seed & Jacobian Coupling (`LocalStepDynamics`)**:
Explicit 1-step equations connecting the data-graph gradient field, CE self-repair, transverse
symmetry-breaking seeds, and logit Jacobian columns to a single `vanillaCESGDStep`. -/
structure LocalStepDynamics
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (u_dir : Fin K → EuclideanSpace ℝ (Fin arch.d_feat))
    (g_pool : Fin K → VanillaParams setting.model →
      Fin setting.data.n_samples → EuclideanSpace ℝ (Fin arch.d_feat))
    (g_self κ_pre L_trans : Fin K → ℝ)
    (L_M : ℝ) where
  hm_dir_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InStageActive s θ →
    arch.stageMarginObs s θ < arch.γ₀ →
    arch.stageMarginObs s θ +
      setting.opt.η *
        inner ℝ (u_dir s)
          ((1 / (setting.opt.batchSize : ℝ)) •
            ∑ r : Fin setting.opt.batchSize, g_pool s θ (B r)) ≤
      arch.stageMarginObs s (vanillaCESGDStep setting B θ)
  hm_self_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InStageActive s θ →
    arch.InStageTube s (vanillaCESGDStep setting B θ) →
    arch.m_self_of s θ +
      setting.opt.η *
        (g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s θ))) ≤
      arch.m_self_of s (vanillaCESGDStep setting B θ)
  hm_pre_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InStageActive s θ →
    arch.stageMarginObs s θ - setting.opt.η * κ_pre s ≤
      arch.stageMarginObs s (vanillaCESGDStep setting B θ)
  hs_surv_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InStageActive s θ →
    (1 - setting.opt.η * L_trans s) * A3.s_pos_of s θ ≤
      A3.s_pos_of s (vanillaCESGDStep setting B θ)
  hv_M_lip : ∀ (m : Fin (K + 1)) (θ : VanillaParams setting.model)
      (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))),
    arch.InHorizonBall θ →
    ‖arch.v_M_of θ j -
        ((arch.U m).starProjection (arch.v_M_of θ j) : VanillaParamSpace setting.model)‖ ≤
      L_M * ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖

end
end
end Paper.CoherentFitting
