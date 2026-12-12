module

public import Paper.Vanilla.Activation
import Mathlib.Tactic

/-! # Paper.Vanilla.Model — Arbitrary-Depth MLP Architecture, Euclidean Space & Reverse-Mode Backprop -/

namespace Paper.Vanilla

open Matrix
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- One affine layer `W ∈ ℝ^{d_out × d_in}`, `b ∈ ℝ^{d_out}` for the canonical vanilla model. -/
structure VanillaLayer (d_in d_out : ℕ) where
  W : Matrix (Fin d_out) (Fin d_in) ℝ
  b : Fin d_out → ℝ

/-- Arbitrary-depth `depth` sequential MLP architecture specification (`ReLU` or `tanh`). -/
structure VanillaModelConfig where
  depth : ℕ
  widths : Fin (depth + 2) → ℕ
  activation : VanillaActivation
  hd_in : 0 < widths 0
  hd_out : 0 < widths (Fin.last (depth + 1))
  useBias : Bool := true

/-- Multiplicative bias switch (`1` when `cfg.useBias = true`, `0` when `false`). -/
def biasFactor (cfg : VanillaModelConfig) : ℝ := if cfg.useBias then 1 else 0

lemma biasFactor_nonneg (cfg : VanillaModelConfig) : 0 ≤ biasFactor cfg := by
  unfold biasFactor; split_ifs <;> norm_num

lemma biasFactor_sq_le_one (cfg : VanillaModelConfig) : (biasFactor cfg) ^ 2 ≤ 1 := by
  unfold biasFactor; split_ifs <;> norm_num

/-- Full tuple of layer parameters for `cfg : VanillaModelConfig`. -/
abbrev VanillaParams (cfg : VanillaModelConfig) : Type :=
  ∀ i : Fin (cfg.depth + 1), VanillaLayer (cfg.widths i.castSucc) (cfg.widths i.succ)

/-- Flat coordinate index type for `VanillaParams cfg`. -/
abbrev VanillaParamIdx (cfg : VanillaModelConfig) : Type :=
  Σ i : Fin (cfg.depth + 1),
    (Fin (cfg.widths i.succ) × Fin (cfg.widths i.castSucc)) ⊕ Fin (cfg.widths i.succ)

/-- Canonical Euclidean inner-product parameter space `ℝ^P` for `cfg : VanillaModelConfig`. -/
abbrev VanillaParamSpace (cfg : VanillaModelConfig) : Type :=
  EuclideanSpace ℝ (VanillaParamIdx cfg)

/-- Canonical isometric embedding of `VanillaParams cfg` into `VanillaParamSpace cfg`. -/
def vanillaParamsToEuclid {cfg : VanillaModelConfig} (θ : VanillaParams cfg) :
    VanillaParamSpace cfg :=
  (WithLp.linearEquiv 2 ℝ (VanillaParamIdx cfg → ℝ)).symm fun idx =>
    match idx with
    | ⟨i, Sum.inl (r, c)⟩ => (θ i).W r c
    | ⟨i, Sum.inr r⟩ => (θ i).b r

/-- Canonical inverse map from `VanillaParamSpace cfg` back to `VanillaParams cfg`. -/
def euclidToVanillaParams {cfg : VanillaModelConfig} (v : VanillaParamSpace cfg) :
    VanillaParams cfg :=
  fun i =>
    { W := Matrix.of fun r c => v ⟨i, Sum.inl (r, c)⟩
      b := fun r => v ⟨i, Sum.inr r⟩ }

/-- Layer-by-layer activations of a `VanillaModelConfig` network (activation applied on hidden
layers `i < cfg.depth`, linear readout at the output layer). -/
def vanillaActivations (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) : (t : Fin (cfg.depth + 2)) → Fin (cfg.widths t) → ℝ :=
  Fin.induction x fun i a =>
    let aff : Fin (cfg.widths i.succ) → ℝ :=
      fun r => ((θ i).W r ⬝ᵥ a) + biasFactor cfg * (θ i).b r
    if i.val < cfg.depth then fun r => cfg.activation.eval (aff r) else aff

/-- Layer-`i` affine pre-activation `W_i h_i(x) + biasFactor cfg * b_i` for `VanillaParams cfg`. -/
def vanillaPreactivations (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (i : Fin (cfg.depth + 1)) : Fin (cfg.widths i.succ) → ℝ :=
  fun r => ((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r

/-- Output logits `vanillaLogits cfg θ x` at the final layer. -/
def vanillaLogits (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ :=
  vanillaActivations cfg θ x (Fin.last (cfg.depth + 1))

/-- Reverse-mode backpropagated pre-activation sensitivities `δ_i = ∂L / ∂z_i`. -/
def vanillaBackpropSensitivities (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) :
    (i : Fin (cfg.depth + 1)) → Fin (cfg.widths i.succ) → ℝ :=
  Fin.reverseInduction δ_out fun i δ_next r =>
    cfg.activation.deriv (vanillaPreactivations cfg θ x i.castSucc r) *
      (((θ i.succ).Wᵀ *ᵥ δ_next) r)

/-- Exact reverse-mode parameter gradient `(∇_{W_i} L, ∇_{b_i} L)` for `VanillaParams cfg`. -/
def vanillaBackpropGrad (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) : VanillaParams cfg :=
  let δ := vanillaBackpropSensitivities cfg θ x δ_out
  let h := vanillaActivations cfg θ x
  fun i =>
    { W := fun r col => δ i r * h i.castSucc col
      b := fun r => biasFactor cfg * δ i r }

/-- Class-separated bias-free 2-layer ReLU network logits (`C = 3`, `m_c = 2` units per class). -/
def classSeparatedReLULogits {d : ℕ}
    (w : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d))
    (a : Fin 3 → Fin 2 → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : Fin 3 → ℝ :=
  fun c => ∑ j : Fin 2, a c j * Paper.Vanilla.relu (inner ℝ (w c j) x)

end
end
end Paper.Vanilla
