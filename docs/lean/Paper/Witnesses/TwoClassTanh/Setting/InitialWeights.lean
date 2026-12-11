module

public import Paper.Witnesses.TwoClassTanh.Setting.Dataset
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Setting.InitialWeights — `.tanh` Init, Observables & Box Cone

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for `tanhSeedEps`, `tanhTheta0`,
`tanhThetaSym`, swap-symmetry subspace `tanhU0`, closed-form `.tanh` prototype/sample forward
observables, and the 25 coordinate-normalized linear box-cone vectors (`G_cone = 1`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Transverse symmetry-breaking seed `ε_seed = 2⁻⁴⁰` on `W₀[:, 0]`. -/
def tanhSeedEps : ℝ := (1 : ℝ) / 2 ^ 40

/-- Macro initial parameters `tanhTheta0`:
`W₀ = [[1/16 + ε_seed, 0], [1/16 - ε_seed, 0]]`, `b₀ = [1/8, 1/8]`,
`W₁ = [[1/2, 1/2], [-1/2, -1/2]]`, `b₁ = [0, 0]`. -/
def tanhTheta0 : VanillaParams tanhSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j c =>
        if c.val = 0 then (1 / 16 : ℝ) + (if j.val = 0 then tanhSeedEps else -tanhSeedEps)
        else (0 : ℝ)
      b := fun _ => (1 / 8 : ℝ) }
  else
    { W := Matrix.of fun c _ => if c.val = 0 then (1 / 2 : ℝ) else (-1 / 2 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Nearest symmetric reference point `tanhThetaSym ∈ tanhU0` (`ε_seed = 0`). -/
def tanhThetaSym : VanillaParams tanhSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun _ c => if c.val = 0 then (1 / 16 : ℝ) else (0 : ℝ)
      b := fun _ => (1 / 8 : ℝ) }
  else
    { W := Matrix.of fun c _ => if c.val = 0 then (1 / 2 : ℝ) else (-1 / 2 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Symmetric hidden-unit swap-invariant parameter subspace `U₀ ≤ VanillaParamSpace tanhModel`. -/
abbrev tanhU0 : Submodule ℝ (VanillaParamSpace tanhSetting.model) :=
  twoLayer_swapU0 tanhSetting.model rfl rfl

/-- Prototype hidden preactivation `z_{0,j}(θ, tanhProtoX p)`. -/
def tanhProtoZ0 (θ : VanillaParams tanhSetting.model) (j : Fin 2) (p : Fin 3) : ℝ :=
  (θ 0).W j 0 * tanhProtoX p 0 + (θ 0).W j 1 * tanhProtoX p 1 + (θ 0).b j

/-- Sample hidden preactivation `z_{0,j}(θ, x_u)`. -/
def tanhZ0 (θ : VanillaParams tanhSetting.model) (j : Fin 2) (u : Fin 256) : ℝ :=
  tanhProtoZ0 θ j (tanhProto u)

/-- Prototype hidden post-activation `h_j(θ, tanhProtoX p) = Real.tanh (tanhProtoZ0 θ j p)`. -/
def tanhProtoH0 (θ : VanillaParams tanhSetting.model) (j : Fin 2) (p : Fin 3) : ℝ :=
  Real.tanh (tanhProtoZ0 θ j p)

/-- Sample hidden post-activation `h_j(θ, x_u) = Real.tanh (tanhZ0 θ j u)`. -/
def tanhH0 (θ : VanillaParams tanhSetting.model) (j : Fin 2) (u : Fin 256) : ℝ :=
  tanhProtoH0 θ j (tanhProto u)

/-- Prototype hidden activation derivative `σ'_j(θ, tanhProtoX p) = 1 - tanh(...)^2`. -/
def tanhProtoS0 (θ : VanillaParams tanhSetting.model) (j : Fin 2) (p : Fin 3) : ℝ :=
  1 - (tanhProtoH0 θ j p) ^ 2

/-- Sample hidden activation derivative `σ'_j(θ, x_u) = 1 - tanh(tanhZ0 θ j u)^2`. -/
def tanhS0 (θ : VanillaParams tanhSetting.model) (j : Fin 2) (u : Fin 256) : ℝ :=
  tanhProtoS0 θ j (tanhProto u)

/-- Readout difference `d_j(θ) = (θ 1).W 0 j - (θ 1).W 1 j`. -/
def tanhReadoutDiff (θ : VanillaParams tanhSetting.model) (j : Fin 2) : ℝ :=
  (θ 1).W 0 j - (θ 1).W 1 j

/-- Closed-form prototype `.tanh` logit margin `(z₀ - z₁)(θ, tanhProtoX p)`. -/
def tanhProtoMargin (θ : VanillaParams tanhSetting.model) (p : Fin 3) : ℝ :=
  tanhReadoutDiff θ 0 * tanhProtoH0 θ 0 p +
    tanhReadoutDiff θ 1 * tanhProtoH0 θ 1 p +
    ((θ 1).b 0 - (θ 1).b 1)

/-- Closed-form sample `.tanh` logit margin `(z₀ - z₁)(θ, x_u)`. -/
def tanhMargin (θ : VanillaParams tanhSetting.model) (u : Fin 256) : ℝ :=
  tanhProtoMargin θ (tanhProto u)

/-- True network logit margin `z₀(x_u) - z₁(x_u)` for **every** `θ : VanillaParams tanhSetting.model`. -/
def tanhTrueMargin (θ : VanillaParams tanhSetting.model) (u : Fin 256) : ℝ :=
  vanillaLogits tanhSetting.model θ (tanhX u) 0 -
    vanillaLogits tanhSetting.model θ (tanhX u) 1

/-- Prototype wrong-class softmax probability `1 - p_{Y p}(θ, tanhProtoX p)`. -/
def tanhProtoQ (θ : VanillaParams tanhSetting.model) (p : Fin 3) : ℝ :=
  (1 + Real.exp (if tanhProtoY p = 0 then tanhProtoMargin θ p else -tanhProtoMargin θ p))⁻¹

/-- Sample wrong-class softmax probability `1 - p_{Y u}(θ, x_u)`. -/
def tanhQ (θ : VanillaParams tanhSetting.model) (u : Fin 256) : ℝ :=
  tanhProtoQ θ (tanhProto u)

/-- Bijective enumeration of the 12 scalar parameter indices of `tanhModel` (`2 → 2 → 2`). -/
def tanhConeIdx (k : Fin 12) : VanillaParamIdx tanhSetting.model :=
  if k.val = 0 then ⟨0, Sum.inl (0, 0)⟩
  else if k.val = 1 then ⟨0, Sum.inl (1, 0)⟩
  else if k.val = 2 then ⟨0, Sum.inl (0, 1)⟩
  else if k.val = 3 then ⟨0, Sum.inl (1, 1)⟩
  else if k.val = 4 then ⟨0, Sum.inr 0⟩
  else if k.val = 5 then ⟨0, Sum.inr 1⟩
  else if k.val = 6 then ⟨1, Sum.inl (0, 0)⟩
  else if k.val = 7 then ⟨1, Sum.inl (0, 1)⟩
  else if k.val = 8 then ⟨1, Sum.inl (1, 0)⟩
  else if k.val = 9 then ⟨1, Sum.inl (1, 1)⟩
  else if k.val = 10 then ⟨1, Sum.inr 0⟩
  else ⟨1, Sum.inr 1⟩

/-- Coordinate box interval `[lo, hi]` for each of the 12 scalar parameters of `tanhModel`. -/
def tanhBoxBounds (k : Fin 12) : ℝ × ℝ :=
  if k.val = 0 then (3 / 128, 183 / 256)
  else if k.val = 1 then (3 / 128, 183 / 256)
  else if k.val = 2 then (-1 / 64, 1 / 64)
  else if k.val = 3 then (-1 / 64, 1 / 64)
  else if k.val = 4 then (5 / 64, 185 / 256)
  else if k.val = 5 then (5 / 64, 185 / 256)
  else if k.val = 6 then (15 / 32, 101 / 128)
  else if k.val = 7 then (15 / 32, 101 / 128)
  else if k.val = 8 then (-101 / 128, -15 / 32)
  else if k.val = 9 then (-101 / 128, -15 / 32)
  else if k.val = 10 then (-1 / 32, 111 / 256)
  else (-111 / 256, 1 / 32)

/-- Rational per-coordinate sample-gradient caps `g_cap_k` so `|g_u(θ)_k| ≤ g_cap_k` on the box. -/
def tanhConeGradCap (k : Fin 12) : ℝ :=
  if k.val = 0 then 15239 / 10000
  else if k.val = 1 then 15239 / 10000
  else if k.val = 2 then 239 / 10000
  else if k.val = 3 then 239 / 10000
  else if k.val = 4 then 15239 / 10000
  else if k.val = 5 then 15239 / 10000
  else if k.val = 6 then 1743 / 2000
  else if k.val = 7 then 1743 / 2000
  else if k.val = 8 then 1743 / 2000
  else if k.val = 9 then 1743 / 2000
  else 2439 / 2500

/-- Gradient cap `2439 / 1250` for the readout-bias difference wall `b₁[0] - b₁[1] ≥ -1 / 16`. -/
def tanhConeDiffGradCap : ℝ := 2439 / 1250

/-- 25 coordinate-normalized linear box-cone direction vectors `w_cone r` (`G_cone = 1`). -/
def tanhConeVec (r : Fin 25) : VanillaParamSpace tanhSetting.model :=
  if hr : r.val < 24 then
    let k : Fin 12 := ⟨r.val / 2, by omega⟩
    let sgn : ℝ := if r.val % 2 = 0 then 1 else -1
    (sgn / tanhConeGradCap k) • EuclideanSpace.single (tanhConeIdx k) (1 : ℝ)
  else
    (1 / tanhConeDiffGradCap) •
      (EuclideanSpace.single (⟨1, Sum.inr 0⟩ : VanillaParamIdx tanhSetting.model) (1 : ℝ) -
        EuclideanSpace.single (⟨1, Sum.inr 1⟩ : VanillaParamIdx tanhSetting.model) (1 : ℝ))

/-- 25 normalized box-cone thresholds `coneThresh r`. -/
def tanhConeThresh (r : Fin 25) : ℝ :=
  if hr : r.val < 24 then
    let k : Fin 12 := ⟨r.val / 2, by omega⟩
    if r.val % 2 = 0 then (tanhBoxBounds k).1 / tanhConeGradCap k
    else -(tanhBoxBounds k).2 / tanhConeGradCap k
  else (-1 / 16 : ℝ) / tanhConeDiffGradCap

/-- Linear box-cone coordinate `⟪w_cone r, vanillaParamsToEuclid θ⟫`. -/
def tanhConeCoord (r : Fin 25) (θ : VanillaParams tanhSetting.model) : ℝ :=
  inner ℝ (tanhConeVec r) (vanillaParamsToEuclid θ)

/-- Forward-invariant linear box cone (`M_cone = 25` coordinate-normalized inequalities). -/
def tanhInBoxCone (θ : VanillaParams tanhSetting.model) : Prop :=
  ∀ r : Fin 25, tanhConeThresh r ≤ tanhConeCoord r θ

end
end
end Paper.CoherentFitting
