module

public import Paper.Vanilla.Loss
import Mathlib.Tactic

/-! # Paper.Vanilla.Optimizer — Pure Vanilla Mini-Batch CE-SGD Optimizer, `VanillaSetting` & Trajectory Bridge -/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Strictly vanilla mini-batch SGD configuration (zero momentum, zero weight decay). -/
structure VanillaOptimizerConfig (n_samples : ℕ) where
  η : ℝ
  batchSize : ℕ
  hbatchSize : 1 ≤ batchSize
  batches : ℕ → Fin batchSize → Fin n_samples

/-- Pure, recurrence-free canonical problem specification: model, dataset, CE loss, and
vanilla mini-batch SGD optimizer. -/
structure VanillaSetting where
  model : VanillaModelConfig
  data : VanillaDataset (model.widths 0) (model.widths (Fin.last (model.depth + 1)))
  opt : VanillaOptimizerConfig data.n_samples

/-- Per-sample cross-entropy parameter gradient at dataset index `idx`. -/
def vanillaSampleCEGrad (setting : VanillaSetting)
    (idx : Fin setting.data.n_samples) (θ : VanillaParams setting.model) :
    VanillaParams setting.model :=
  let logits := vanillaLogits setting.model θ (setting.data.X idx)
  vanillaBackpropGrad setting.model θ (setting.data.X idx)
    (vanillaCELogitGrad logits (setting.data.Y idx))

/-- Mini-batch averaged cross-entropy parameter gradient over batch draw `B`. -/
def vanillaMiniBatchCEGrad (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) : VanillaParams setting.model :=
  fun i =>
    { W := fun r col =>
        (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ m : Fin setting.opt.batchSize,
            (vanillaSampleCEGrad setting (B m) θ i).W r col
      b := fun r =>
        (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ m : Fin setting.opt.batchSize,
            (vanillaSampleCEGrad setting (B m) θ i).b r }

/-- Mini-batch cross-entropy gradient lifted to Euclidean parameter space `VanillaParamSpace`. -/
def vanillaEuclidMiniBatchCEGrad (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (v : VanillaParamSpace setting.model) : VanillaParamSpace setting.model :=
  vanillaParamsToEuclid (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams v))

/-- Single finite-`η` plain mini-batch CE-SGD step on `VanillaParams setting.model`. -/
def vanillaCESGDStep (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) : VanillaParams setting.model :=
  let g := vanillaMiniBatchCEGrad setting B θ
  fun i =>
    { W := (θ i).W - setting.opt.η • (g i).W
      b := (θ i).b - setting.opt.η • (g i).b }

/-- Full discrete trajectory of vanilla mini-batch CE-SGD from initialization `θ₀`. -/
def vanillaCESGDTraj (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model) : ℕ → VanillaParams setting.model
  | 0 => θ₀
  | t + 1 => vanillaCESGDStep setting (setting.opt.batches t) (vanillaCESGDTraj setting θ₀ t)

/-- **Exact Vanilla CE-SGD Trajectory Bridge (`vanillaCESGDTraj_euclid_eq_sgdStep`)**:
Under `vanillaParamsToEuclid`, the concrete neural-network CE-SGD trajectory `vanillaCESGDTraj`
satisfies the Hilbert-space `sgdStep` update equation at every discrete step `t : ℕ`. -/
theorem vanillaCESGDTraj_euclid_eq_sgdStep
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) :
    vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ 0) = vanillaParamsToEuclid θ₀ ∧
    ∀ t : ℕ,
      vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ (t + 1)) =
        sgdStep (vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches t))
          setting.opt.η
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t)) := by
  refine ⟨rfl, fun t => ?_⟩
  ext ⟨i, s⟩
  cases s with
  | inl rc => rfl
  | inr r => rfl

end
end
end Paper.Vanilla
