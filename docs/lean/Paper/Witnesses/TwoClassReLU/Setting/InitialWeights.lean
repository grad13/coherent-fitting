module

public import Paper.Witnesses.TwoClassReLU.Setting.Dataset
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Setting.InitialWeights — Initial Weights, Subspace, Observables & Cone

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for `witnessSeedEps`, `witnessTheta0`,
`witnessThetaSym`, swap-symmetry subspace `witnessU0`, closed-form `.relu` prototype/sample
forward and margin definitions, and the 20 coordinate-normalized linear box-cone inequalities.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Transverse symmetry-breaking seed `ε_seed = 2⁻⁴⁰` on `W₀[:, 0]`. -/
def witnessSeedEps : ℝ := (1 : ℝ) / 2 ^ 40

/-- Initial parameters `witnessTheta0`:
`W₀ = [1/4 + witnessSeedEps, 1/4 - witnessSeedEps]ᵀ`, `b₀ = [1/4, 1/4]`,
`W₁ = [[3/8, 3/8], [-3/8, -3/8]]`, and `b₁ = [0, 0]`. -/
def witnessTheta0 : VanillaParams witnessSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j _ =>
        if j = 0 then (1 / 4 : ℝ) + witnessSeedEps else (1 / 4 : ℝ) - witnessSeedEps
      b := fun _ => (1 / 4 : ℝ) }
  else
    { W := Matrix.of fun c _ => if c = 0 then (3 / 8 : ℝ) else (-3 / 8 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Nearest symmetric reference point in `witnessU0`. -/
def witnessThetaSym : VanillaParams witnessSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun _ _ => (1 / 4 : ℝ)
      b := fun _ => (1 / 4 : ℝ) }
  else
    { W := Matrix.of fun c _ => if c = 0 then (3 / 8 : ℝ) else (-3 / 8 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Symmetric hidden-unit swap-invariant parameter subspace `U₀ ≤ VanillaParamSpace witnessModel`. -/
abbrev witnessU0 : Submodule ℝ (VanillaParamSpace witnessSetting.model) :=
  twoLayer_swapU0 witnessSetting.model rfl rfl

/-- Prototype hidden preactivation `z_{0,j}(θ, witnessProtoX p)`. -/
def witnessProtoZ0 (θ : VanillaParams witnessSetting.model) (j : Fin 2) (p : Fin 3) : ℝ :=
  (θ 0).W j 0 * witnessProtoX p 0 + (θ 0).b j

/-- Sample hidden preactivation `z_{0,j}(θ, x_u)`. -/
def witnessZ0 (θ : VanillaParams witnessSetting.model) (j : Fin 2) (u : Fin 256) : ℝ :=
  witnessProtoZ0 θ j (witnessProto u)

/-- Readout difference `d_j(θ) = (θ 1).W 0 j - (θ 1).W 1 j`. -/
def witnessReadoutDiff (θ : VanillaParams witnessSetting.model) (j : Fin 2) : ℝ :=
  (θ 1).W 0 j - (θ 1).W 1 j

/-- Active-ReLU prototype logit margin `(z₀ - z₁)(θ, witnessProtoX p)`. -/
def witnessProtoMargin (θ : VanillaParams witnessSetting.model) (p : Fin 3) : ℝ :=
  witnessReadoutDiff θ 0 * witnessProtoZ0 θ 0 p +
    witnessReadoutDiff θ 1 * witnessProtoZ0 θ 1 p +
    ((θ 1).b 0 - (θ 1).b 1)

/-- Active-ReLU sample logit margin `M_u(θ) = d₀ z₀ + d₁ z₁ + (b₁₀ - b₁₁)`. -/
def witnessMargin (θ : VanillaParams witnessSetting.model) (u : Fin 256) : ℝ :=
  witnessProtoMargin θ (witnessProto u)

/-- True network logit margin `(z₀ - z₁)(x_u)` for **every** `θ : VanillaParams witnessSetting.model`. -/
def witnessTrueMargin (θ : VanillaParams witnessSetting.model) (u : Fin 256) : ℝ :=
  vanillaLogits witnessSetting.model θ (witnessX u) 0 -
    vanillaLogits witnessSetting.model θ (witnessX u) 1

/-- Clean-label (`Y = 0`) wrong-class softmax probability `(1 + exp (witnessProtoMargin θ p))⁻¹`. -/
def witnessProtoQ (θ : VanillaParams witnessSetting.model) (p : Fin 3) : ℝ :=
  (1 + Real.exp (witnessProtoMargin θ p))⁻¹

/-- Clean-label (`Y = 0`) wrong-class softmax probability `q_u(θ)` on sample `u`. -/
def witnessQ (θ : VanillaParams witnessSetting.model) (u : Fin 256) : ℝ :=
  witnessProtoQ θ (witnessProto u)

/-- Noisy-label (`Y = 1`) wrong-class softmax probability `(1 + exp (-witnessProtoMargin θ p))⁻¹`. -/
def witnessProtoNoisyQ (θ : VanillaParams witnessSetting.model) (p : Fin 3) : ℝ :=
  (1 + Real.exp (-witnessProtoMargin θ p))⁻¹

/-- Noisy-label (`Y = 1`) wrong-class softmax probability on sample `u`. -/
def witnessNoisyQ (θ : VanillaParams witnessSetting.model) (u : Fin 256) : ℝ :=
  witnessProtoNoisyQ θ (witnessProto u)

/-- Bijective enumeration of the 10 scalar parameter indices of `witnessModel` (`1 → 2 → 2`). -/
def witnessConeIdx (k : Fin 10) : VanillaParamIdx witnessSetting.model :=
  if k.val = 0 then ⟨0, Sum.inl (0, 0)⟩
  else if k.val = 1 then ⟨0, Sum.inl (1, 0)⟩
  else if k.val = 2 then ⟨0, Sum.inr 0⟩
  else if k.val = 3 then ⟨0, Sum.inr 1⟩
  else if k.val = 4 then ⟨1, Sum.inl (0, 0)⟩
  else if k.val = 5 then ⟨1, Sum.inl (0, 1)⟩
  else if k.val = 6 then ⟨1, Sum.inl (1, 0)⟩
  else if k.val = 7 then ⟨1, Sum.inl (1, 1)⟩
  else if k.val = 8 then ⟨1, Sum.inr 0⟩
  else ⟨1, Sum.inr 1⟩

/-- Coordinate box interval `[lo, hi]` for each of the 10 scalar parameters of `witnessModel`. -/
def witnessBoxBounds (k : Fin 10) : ℝ × ℝ :=
  if k.val = 0 then (47 / 200, 41 / 100)
  else if k.val = 1 then (47 / 200, 41 / 100)
  else if k.val = 2 then (23 / 100, 12 / 25)
  else if k.val = 3 then (23 / 100, 12 / 25)
  else if k.val = 4 then (9 / 25, 27 / 50)
  else if k.val = 5 then (9 / 25, 27 / 50)
  else if k.val = 6 then (-27 / 50, -9 / 25)
  else if k.val = 7 then (-27 / 50, -9 / 25)
  else if k.val = 8 then (-9 / 500, 23 / 100)
  else (-23 / 100, 9 / 500)

/-- Rational per-coordinate sample-gradient caps `g_cap_k` so `|g_u(θ)_k| ≤ g_cap_k` on the box. -/
def witnessConeGradCap (k : Fin 10) : ℝ :=
  if k.val = 0 then 18 / 25
  else if k.val = 1 then 18 / 25
  else if k.val = 2 then 24 / 25
  else if k.val = 3 then 24 / 25
  else if k.val = 4 then 7 / 10
  else if k.val = 5 then 7 / 10
  else if k.val = 6 then 7 / 10
  else if k.val = 7 then 7 / 10
  else if k.val = 8 then 881 / 1000
  else 881 / 1000

/-- 20 coordinate-normalized linear box-cone direction vectors `w_cone r` (`G_cone = 1`). -/
def witnessConeVec (r : Fin 20) : VanillaParamSpace witnessSetting.model :=
  let k : Fin 10 := ⟨r.val / 2, by omega⟩
  let sgn : ℝ := if r.val % 2 = 0 then 1 else -1
  (sgn / witnessConeGradCap k) • EuclideanSpace.single (witnessConeIdx k) (1 : ℝ)

/-- 20 normalized box-cone thresholds `coneThresh r`. -/
def witnessConeThresh (r : Fin 20) : ℝ :=
  let k : Fin 10 := ⟨r.val / 2, by omega⟩
  if r.val % 2 = 0 then (witnessBoxBounds k).1 / witnessConeGradCap k
  else -(witnessBoxBounds k).2 / witnessConeGradCap k

/-- Linear box-cone coordinate `⟪w_cone r, vanillaParamsToEuclid θ⟫`. -/
def witnessConeCoord (r : Fin 20) (θ : VanillaParams witnessSetting.model) : ℝ :=
  inner ℝ (witnessConeVec r) (vanillaParamsToEuclid θ)

/-- Forward-invariant linear box cone (`M_cone = 20` coordinate-normalized inequalities). -/
def witnessInBoxCone (θ : VanillaParams witnessSetting.model) : Prop :=
  ∀ r : Fin 20, witnessConeThresh r ≤ witnessConeCoord r θ

end
end
end Paper.CoherentFitting
