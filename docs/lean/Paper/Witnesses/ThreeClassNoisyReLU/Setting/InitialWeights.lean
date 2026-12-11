module

public import Paper.Witnesses.ThreeClassNoisyReLU.Setting.Dataset
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Setting.InitialWeights — Initial Weights, Subspace, Observables & Cone

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for `witness2SeedEps`, `witness2Theta0`,
`witness2ThetaSym`, swap-symmetry subspace `witness2U0`, closed-form `.relu` prototype/sample
forward, margin, and 3-class softmax definitions, and the 26 coordinate-normalized linear
box-cone inequalities.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Transverse symmetry-breaking seed `ε_seed = 2⁻⁴⁵` on `W₀[:, 0]`. -/
def witness2SeedEps : ℝ := (1 : ℝ) / 2 ^ 45

/-- Initial parameters `witness2Theta0`:
`W₀ = [1/4 + witness2SeedEps, 1/4 - witness2SeedEps]ᵀ`, `b₀ = [1/4, 1/4]`,
`W₁ = [[1/2, 1/2], [-1/4, -1/4], [0, 0]]`, and `b₁ = [0, 0, -1]`. -/
def witness2Theta0 : VanillaParams witness2Setting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j _ =>
        if j = 0 then (1 / 4 : ℝ) + witness2SeedEps else (1 / 4 : ℝ) - witness2SeedEps
      b := fun _ => (1 / 4 : ℝ) }
  else
    { W := Matrix.of fun c _ =>
        if c.val = 0 then (1 / 2 : ℝ)
        else if c.val = 1 then (-1 / 4 : ℝ)
        else (0 : ℝ)
      b := fun c => if c.val = 2 then (-1 : ℝ) else (0 : ℝ) }

/-- Nearest symmetric reference point in `witness2U0`. -/
def witness2ThetaSym : VanillaParams witness2Setting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun _ _ => (1 / 4 : ℝ)
      b := fun _ => (1 / 4 : ℝ) }
  else
    { W := Matrix.of fun c _ =>
        if c.val = 0 then (1 / 2 : ℝ)
        else if c.val = 1 then (-1 / 4 : ℝ)
        else (0 : ℝ)
      b := fun c => if c.val = 2 then (-1 : ℝ) else (0 : ℝ) }

/-- Symmetric hidden-unit swap-invariant parameter subspace `U₀ ≤ VanillaParamSpace witness2Model`. -/
abbrev witness2U0 : Submodule ℝ (VanillaParamSpace witness2Setting.model) :=
  twoLayer_swapU0 witness2Setting.model rfl rfl

/-- Prototype hidden preactivation `z_{0,j}(θ, witness2ProtoX p)`. -/
def witness2ProtoZ0 (θ : VanillaParams witness2Setting.model) (j : Fin 2) (p : Fin 3) : ℝ :=
  (θ 0).W j 0 * witness2ProtoX p 0 + (θ 0).b j

/-- Sample hidden preactivation `z_{0,j}(θ, x_u)`. -/
def witness2Z0 (θ : VanillaParams witness2Setting.model) (j : Fin 2) (u : Fin 256) : ℝ :=
  witness2ProtoZ0 θ j (witness2Proto u)

/-- Pairwise readout difference `d_{c₁,c₂,j}(θ) = (θ 1).W c₁ j - (θ 1).W c₂ j`. -/
def witness2ReadoutDiff (θ : VanillaParams witness2Setting.model) (c₁ c₂ : Fin 3) (j : Fin 2) : ℝ :=
  (θ 1).W c₁ j - (θ 1).W c₂ j

/-- Active-ReLU prototype logit margin `(z_{c₁} - z_{c₂})(θ, witness2ProtoX p)`. -/
def witness2ProtoMargin (θ : VanillaParams witness2Setting.model) (c₁ c₂ : Fin 3) (p : Fin 3) : ℝ :=
  witness2ReadoutDiff θ c₁ c₂ 0 * witness2ProtoZ0 θ 0 p +
    witness2ReadoutDiff θ c₁ c₂ 1 * witness2ProtoZ0 θ 1 p +
    ((θ 1).b c₁ - (θ 1).b c₂)

/-- Active-ReLU sample logit margin `M_{c₁,c₂,u}(θ) = d_{c₁,c₂,0} z₀ + d_{c₁,c₂,1} z₁ + (b₁,c₁ - b₁,c₂)`. -/
def witness2Margin (θ : VanillaParams witness2Setting.model) (c₁ c₂ : Fin 3) (u : Fin 256) : ℝ :=
  witness2ProtoMargin θ c₁ c₂ (witness2Proto u)

/-- True network logit margin `(z_{c₁} - z_{c₂})(x_u)` for **every** `θ : VanillaParams witness2Setting.model`. -/
def witness2TrueMargin (θ : VanillaParams witness2Setting.model) (c₁ c₂ : Fin 3) (u : Fin 256) : ℝ :=
  vanillaLogits witness2Setting.model θ (witness2X u) c₁ -
    vanillaLogits witness2Setting.model θ (witness2X u) c₂

/-- Active-ReLU prototype 3-class softmax probability `p_c(θ, witness2ProtoX p)`. -/
def witness2ProtoProb (θ : VanillaParams witness2Setting.model) (c : Fin 3) (p : Fin 3) : ℝ :=
  (∑ k : Fin 3, Real.exp (witness2ProtoMargin θ k c p))⁻¹

/-- Active-ReLU sample 3-class softmax probability `p_{c,u}(θ)` on sample `u`. -/
def witness2Prob (θ : VanillaParams witness2Setting.model) (c : Fin 3) (u : Fin 256) : ℝ :=
  witness2ProtoProb θ c (witness2Proto u)

/-- Clean-label (`Y = 0`) wrong-class softmax probability `(p₁ + p₂)(θ, witness2ProtoX p)`. -/
def witness2ProtoQ (θ : VanillaParams witness2Setting.model) (p : Fin 3) : ℝ :=
  witness2ProtoProb θ 1 p + witness2ProtoProb θ 2 p

/-- Clean-label (`Y = 0`) wrong-class softmax probability `q_u(θ)` on sample `u`. -/
def witness2Q (θ : VanillaParams witness2Setting.model) (u : Fin 256) : ℝ :=
  witness2ProtoQ θ (witness2Proto u)

/-- Noisy-label (`Y = 2`) wrong-class softmax probability `(p₀ + p₁)(θ, witness2ProtoX p)`. -/
def witness2ProtoNoisyQ (θ : VanillaParams witness2Setting.model) (p : Fin 3) : ℝ :=
  witness2ProtoProb θ 0 p + witness2ProtoProb θ 1 p

/-- Noisy-label (`Y = 2`) wrong-class softmax probability on sample `u`. -/
def witness2NoisyQ (θ : VanillaParams witness2Setting.model) (u : Fin 256) : ℝ :=
  witness2ProtoNoisyQ θ (witness2Proto u)

/-- Bijective enumeration of the 13 scalar parameter indices of `witness2Model` (`1 → 2 → 3`). -/
def witness2ConeIdx (k : Fin 13) : VanillaParamIdx witness2Setting.model :=
  if k.val = 0 then ⟨0, Sum.inl (0, 0)⟩
  else if k.val = 1 then ⟨0, Sum.inl (1, 0)⟩
  else if k.val = 2 then ⟨0, Sum.inr 0⟩
  else if k.val = 3 then ⟨0, Sum.inr 1⟩
  else if k.val = 4 then ⟨1, Sum.inl (0, 0)⟩
  else if k.val = 5 then ⟨1, Sum.inl (0, 1)⟩
  else if k.val = 6 then ⟨1, Sum.inl (1, 0)⟩
  else if k.val = 7 then ⟨1, Sum.inl (1, 1)⟩
  else if k.val = 8 then ⟨1, Sum.inl (2, 0)⟩
  else if k.val = 9 then ⟨1, Sum.inl (2, 1)⟩
  else if k.val = 10 then ⟨1, Sum.inr 0⟩
  else if k.val = 11 then ⟨1, Sum.inr 1⟩
  else ⟨1, Sum.inr 2⟩

/-- Coordinate box interval `[lo, hi]` for each of the 13 scalar parameters of `witness2Model`. -/
def witness2BoxBounds (k : Fin 13) : ℝ × ℝ :=
  if k.val = 0 then (61 / 250, 329 / 1000)
  else if k.val = 1 then (61 / 250, 329 / 1000)
  else if k.val = 2 then (243 / 1000, 187 / 500)
  else if k.val = 3 then (243 / 1000, 187 / 500)
  else if k.val = 4 then (493 / 1000, 59 / 100)
  else if k.val = 5 then (493 / 1000, 59 / 100)
  else if k.val = 6 then (-309 / 1000, -123 / 500)
  else if k.val = 7 then (-309 / 1000, -123 / 500)
  else if k.val = 8 then (-19 / 500, 1 / 100)
  else if k.val = 9 then (-19 / 500, 1 / 100)
  else if k.val = 10 then (-3 / 250, 39 / 250)
  else if k.val = 11 then (-51 / 500, 3 / 500)
  else (-533 / 500, -491 / 500)

/-- Rational per-coordinate sample-gradient caps `g_cap_k` so `|g_u(θ)_k| ≤ g_cap_k` on the box. -/
def witness2ConeGradCap (k : Fin 13) : ℝ :=
  if k.val = 0 then 2967 / 10000
  else if k.val = 1 then 2967 / 10000
  else if k.val = 2 then 2067 / 5000
  else if k.val = 3 then 2067 / 5000
  else if k.val = 4 then 933 / 2500
  else if k.val = 5 then 933 / 2500
  else if k.val = 6 then 251 / 1250
  else if k.val = 7 then 251 / 1250
  else if k.val = 8 then 1113 / 2000
  else if k.val = 9 then 1113 / 2000
  else if k.val = 10 then 6929 / 10000
  else if k.val = 11 then 681 / 2000
  else 5167 / 5000

/-- 26 coordinate-normalized linear box-cone direction vectors `w_cone r` (`G_cone = 1`). -/
def witness2ConeVec (r : Fin 26) : VanillaParamSpace witness2Setting.model :=
  let k : Fin 13 := ⟨r.val / 2, by omega⟩
  let sgn : ℝ := if r.val % 2 = 0 then 1 else -1
  (sgn / witness2ConeGradCap k) • EuclideanSpace.single (witness2ConeIdx k) (1 : ℝ)

/-- 26 normalized box-cone thresholds `coneThresh r`. -/
def witness2ConeThresh (r : Fin 26) : ℝ :=
  let k : Fin 13 := ⟨r.val / 2, by omega⟩
  if r.val % 2 = 0 then (witness2BoxBounds k).1 / witness2ConeGradCap k
  else -(witness2BoxBounds k).2 / witness2ConeGradCap k

/-- Linear box-cone coordinate `⟪w_cone r, vanillaParamsToEuclid θ⟫`. -/
def witness2ConeCoord (r : Fin 26) (θ : VanillaParams witness2Setting.model) : ℝ :=
  inner ℝ (witness2ConeVec r) (vanillaParamsToEuclid θ)

/-- Forward-invariant linear box cone (`M_cone = 26` coordinate-normalized inequalities). -/
def witness2InBoxCone (θ : VanillaParams witness2Setting.model) : Prop :=
  ∀ r : Fin 26, witness2ConeThresh r ≤ witness2ConeCoord r θ

end
end
end Paper.CoherentFitting
