module

public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Paper.Math.Poincare.GraphDirichletPoincare

/-!
# Paper.Math.VanillaBounds.CorridorSupDefs — Layer 0 Pure Pool & Corridor Supremum Definitions

Pure `def`s (zero proofs) for full-pool gradients (`vanillaEuclidPoolCEGrad`,
`vanillaFirstLayerUnitPoolGrad`), segment margin gradients (`stepSegmentPoint`,
`corridorLogitGrad`, `corridorSubsetMarginGrad`, `corridorCoarsePerturbGradW`,
`corridorStageMarginGrad`), joint corridor residence (`InAllCorridors`), and the 8 tight
corridor supremum constants (`G_corridor_sup`, `G_stage_sup`, `M_frob_sq_sup`, `G_Δ_sup`,
`L_trans_sup`, `κ_pre_sup`, `κ_hit_sup`, `L_noisy_sup`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Full-pool Euclidean cross-entropy gradient `(1 / n) ∑_u ∇_θ L_CE(θ; x_u, y_u)`. -/
def vanillaEuclidPoolCEGrad (setting : VanillaSetting)
    (v : VanillaParamSpace setting.model) : VanillaParamSpace setting.model :=
  (setting.data.n_samples : ℝ)⁻¹ •
    ∑ u : Fin setting.data.n_samples,
      vanillaParamsToEuclid (vanillaSampleCEGrad setting u (euclidToVanillaParams v))

/-- Full-pool first-layer unit gradient `(1 / n) ∑_u ∇_{w_j} L_CE(θ; x_u, y_u)`. -/
def vanillaFirstLayerUnitPoolGrad (setting : VanillaSetting)
    (j : Fin (setting.model.widths 1)) (θ : VanillaParams setting.model) :
    VanillaInputEuclid setting :=
  (setting.data.n_samples : ℝ)⁻¹ •
    ∑ u : Fin setting.data.n_samples,
      (WithLp.toLp 2 (fun c => (vanillaSampleCEGrad setting u θ 0).W j c) :
        VanillaInputEuclid setting)

/-- Joint corridor residence across all `K` stages (`∀ s : Fin K, arch.StageCorridor s θ`). -/
def VanillaStageArchitecture.InAllCorridors {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (θ : VanillaParams setting.model) : Prop :=
  ∀ s : Fin K, arch.StageCorridor s θ

/-- Point along the 1-step negative-gradient segment `θ_t = θ - (t * η) • g_B(θ)` (`t ∈ [0, 1]`). -/
def stepSegmentPoint (setting : VanillaSetting) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (t : ℝ) :
    VanillaParams setting.model :=
  euclidToVanillaParams
    (vanillaParamsToEuclid θ -
      (t * setting.opt.η) •
        vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))

/-- Concrete backpropagation gradient of logit `c` at input `x`. -/
def corridorLogitGrad (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    VanillaParamSpace cfg :=
  vanillaParamsToEuclid (vanillaBackpropGrad cfg θ x (Pi.single c 1))

/-- Concrete backpropagation gradient of `vanillaSubsetMargin` on `(pool, c_pos, c_neg)`. -/
def corridorSubsetMarginGrad (setting : VanillaSetting)
    (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (θ : VanillaParams setting.model) : VanillaParamSpace setting.model :=
  (pool.card : ℝ)⁻¹ • ∑ u ∈ pool,
    (corridorLogitGrad setting.model θ (setting.data.X u) c_pos -
      corridorLogitGrad setting.model θ (setting.data.X u) c_neg)

/-- Concrete gradient of `symmetricSplitCoarsePerturb` with respect to `dw`. -/
def corridorCoarsePerturbGradW {W V : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (act : VanillaActivation) (w_bar : W) (u_coarse v₀ Δv : V) (dw x : W) : W :=
  (inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ + Δv) * act.deriv (inner ℝ (w_bar + dw) x) -
    inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ - Δv) * act.deriv (inner ℝ (w_bar - dw) x)) • x

/-- Concrete gradient of `arch.stageMarginObs s` at `θ`. -/
def corridorStageMarginGrad {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : VanillaParamSpace setting.model :=
  corridorSubsetMarginGrad setting (arch.cleanPool s) (arch.posClass s) (arch.negClass s) θ +
    (setting.data.n_samples : ℝ)⁻¹ • ∑ u : Fin setting.data.n_samples,
      (1 / 2 : ℝ) • ∑ c : Fin (setting.model.widths 0),
        (corridorCoarsePerturbGradW setting.model.activation (arch.w_bar s)
          (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
          (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u) c) •
        (WithLp.toLp 2 (Pi.single (⟨0, Sum.inl ((arch.splitPair s).1, c)⟩ :
            VanillaParamIdx setting.model) (1 : ℝ)) -
          WithLp.toLp 2 (Pi.single (⟨0, Sum.inl ((arch.splitPair s).2, c)⟩ :
            VanillaParamIdx setting.model) (1 : ℝ)))

/-- Tight corridor Euclidean mini-batch gradient norm supremum on `arch.InAllCorridors`. -/
def VanillaStageArchitecture.G_corridor_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ B, arch.InAllCorridors θ ∧
    x = ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖}

/-- Tight stage-`s` gradient feature norm supremum on `arch.StageCorridor s`. -/
def VanillaStageArchitecture.G_stage_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ u, arch.StageCorridor s θ ∧ x = ‖arch.g_pool_of s θ u‖}

/-- Tight stage-`s` Dirichlet energy supremum on `arch.StageCorridor s`. -/
def VanillaStageArchitecture.M_frob_sq_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (W_graph : Matrix (Fin setting.data.n_samples) (Fin setting.data.n_samples) ℝ) (s : Fin K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ, arch.StageCorridor s θ ∧
    x = Paper.Ch4.weightedVecDirichlet W_graph (arch.g_pool_of s θ)}

/-- Tight stage-`s` split-pair half-difference gradient norm supremum on `arch.StageCorridor s`. -/
def VanillaStageArchitecture.G_Δ_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ B, arch.StageCorridor s θ ∧ x = ‖arch.g_Δw_of s θ B‖}

/-- Tight stage-`s` transverse gradient ratio supremum on `arch.StageCorridor s`. -/
def VanillaStageArchitecture.L_trans_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ B, arch.StageCorridor s θ ∧ 0 < arch.s_pos_of s θ ∧
    x = ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
      (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ}

/-- Tight stage-`s` segment pre-drift supremum on `arch.StageCorridor s` and `t ∈ [0, 1]`. -/
def VanillaStageArchitecture.κ_pre_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ B t, arch.StageCorridor s θ ∧ 0 ≤ t ∧ t ≤ 1 ∧
    x = |inner ℝ (corridorStageMarginGrad arch s (stepSegmentPoint setting θ B t))
      (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))|}

/-- Tight stage-`s` segment pre-saturation drift supremum on `arch.StageCorridor s`,
`arch.stageMarginObs s θ < arch.γ₀`, and `t ∈ [0, 1]`. -/
def VanillaStageArchitecture.κ_hit_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ B t, arch.StageCorridor s θ ∧
    arch.stageMarginObs s θ < arch.γ₀ ∧ 0 ≤ t ∧ t ≤ 1 ∧
    x = |inner ℝ (corridorStageMarginGrad arch s (stepSegmentPoint setting θ B t))
      (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))|}

/-- Tight segment noisy-margin directional derivative supremum on `arch.InAllCorridors` and `t ∈ [0, 1]`. -/
def VanillaStageArchitecture.L_noisy_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : ℝ :=
  sSup {x : ℝ | x = 0 ∨ ∃ θ B t, arch.InAllCorridors θ ∧ 0 ≤ t ∧ t ≤ 1 ∧
    x = |inner ℝ (corridorSubsetMarginGrad setting arch.noisyPool arch.noisyPosClass arch.noisyNegClass
      (stepSegmentPoint setting θ B t))
      (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))|}

end
end
end Paper.CoherentFitting
