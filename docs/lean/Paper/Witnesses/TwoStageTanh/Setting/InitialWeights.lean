module

public import Paper.Witnesses.TwoStageTanh.Setting.Dataset
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Setting.InitialWeights — `.tanh` Init, Observables & 54-Wall Box Cone

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for `tsSeedEps`, `tsTheta0`, symmetric
references `tsThetaSym0` / `tsThetaSym1`, closed-form `.tanh` prototype/sample forward and margin
observables, and the 54 coordinate-normalized linear box-cone vectors (`M_cone = 54`, `G_cone = 1`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Transverse symmetry-breaking seed `ε_seed = 2⁻⁵⁰` on hidden pairs `(0, 1)` and `(2, 3)`. -/
def tsSeedEps : ℝ := (1 : ℝ) / 2 ^ 50

/-- Macro initial parameters `tsTheta0` (`2 → 4 → 3`):
`W₀` rows `(0, 1)` at `(3/16 ± ε, 3/16 ± ε)` and rows `(2, 3)` at `(3/16 ± ε, -3/16 ∓ ε)`,
`b₀ = 0`, `W₁ = [[7/4, 7/4, 0, 0], [-1/8, -1/8, 0, 0], [-1/8, -1/8, 0, 0]]`, `b₁ = 0`. -/
def tsTheta0 : VanillaParams tsSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j c =>
        let seed := if j.val % 2 = 0 then tsSeedEps else -tsSeedEps
        if c.val = 0 then (3 / 16 : ℝ) + seed
        else if j.val < 2 then (3 / 16 : ℝ) + seed
        else -(3 / 16 : ℝ) - seed
      b := fun _ => (0 : ℝ) }
  else
    { W := Matrix.of fun c j =>
        if c.val = 0 then (if j.val < 2 then (7 / 4 : ℝ) else (0 : ℝ))
        else (if j.val < 2 then (-1 / 8 : ℝ) else (0 : ℝ))
      b := fun _ => (0 : ℝ) }

/-- Stage-0 symmetric reference point (`ε_seed = 0` on both `(0, 1)` and `(2, 3)`). -/
def tsThetaSym0 : VanillaParams tsSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j c =>
        if c.val = 0 then (3 / 16 : ℝ)
        else if j.val < 2 then (3 / 16 : ℝ)
        else -(3 / 16 : ℝ)
      b := fun _ => (0 : ℝ) }
  else
    { W := Matrix.of fun c j =>
        if c.val = 0 then (if j.val < 2 then (7 / 4 : ℝ) else (0 : ℝ))
        else (if j.val < 2 then (-1 / 8 : ℝ) else (0 : ℝ))
      b := fun _ => (0 : ℝ) }

/-- Stage-1 symmetric reference point (`(0, 1)` retains `tsTheta0`, `(2, 3)` has `ε_seed = 0`). -/
def tsThetaSym1 : VanillaParams tsSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j c =>
        let seed := if j.val < 2 then (if j.val % 2 = 0 then tsSeedEps else -tsSeedEps) else 0
        if c.val = 0 then (3 / 16 : ℝ) + seed
        else if j.val < 2 then (3 / 16 : ℝ) + seed
        else -(3 / 16 : ℝ)
      b := fun _ => (0 : ℝ) }
  else
    { W := Matrix.of fun c j =>
        if c.val = 0 then (if j.val < 2 then (7 / 4 : ℝ) else (0 : ℝ))
        else (if j.val < 2 then (-1 / 8 : ℝ) else (0 : ℝ))
      b := fun _ => (0 : ℝ) }

/-- Prototype hidden preactivation `z_{0,j}(θ, tsProtoX p)`. -/
def tsProtoZ0 (θ : VanillaParams tsSetting.model) (j : Fin 4) (p : Fin 4) : ℝ :=
  (θ 0).W j 0 * tsProtoX p 0 + (θ 0).W j 1 * tsProtoX p 1 + (θ 0).b j

/-- Sample hidden preactivation `z_{0,j}(θ, x_u)`. -/
def tsZ0 (θ : VanillaParams tsSetting.model) (j : Fin 4) (u : Fin 1024) : ℝ :=
  tsProtoZ0 θ j (tsProto u)

/-- Prototype hidden post-activation `h_j(θ, tsProtoX p) = Real.tanh (tsProtoZ0 θ j p)`. -/
def tsProtoH0 (θ : VanillaParams tsSetting.model) (j : Fin 4) (p : Fin 4) : ℝ :=
  Real.tanh (tsProtoZ0 θ j p)

/-- Sample hidden post-activation `h_j(θ, x_u) = Real.tanh (tsZ0 θ j u)`. -/
def tsH0 (θ : VanillaParams tsSetting.model) (j : Fin 4) (u : Fin 1024) : ℝ :=
  tsProtoH0 θ j (tsProto u)

/-- Prototype hidden activation derivative `σ'_j(θ, tsProtoX p) = 1 - tanh(...)^2`. -/
def tsProtoS0 (θ : VanillaParams tsSetting.model) (j : Fin 4) (p : Fin 4) : ℝ :=
  1 - (tsProtoH0 θ j p) ^ 2

/-- Sample hidden activation derivative `σ'_j(θ, x_u) = 1 - tanh(tsZ0 θ j u)^2`. -/
def tsS0 (θ : VanillaParams tsSetting.model) (j : Fin 4) (u : Fin 1024) : ℝ :=
  tsProtoS0 θ j (tsProto u)

/-- Readout difference `d_{cp, cn, j}(θ) = (θ 1).W cp j - (θ 1).W cn j`. -/
def tsReadoutDiff (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (j : Fin 4) : ℝ :=
  (θ 1).W cp j - (θ 1).W cn j

/-- Prototype class-`c` output logit `z_c(θ, tsProtoX p)`. -/
def tsProtoLogit (θ : VanillaParams tsSetting.model) (c : Fin 3) (p : Fin 4) : ℝ :=
  (∑ j : Fin 4, (θ 1).W c j * tsProtoH0 θ j p) + (θ 1).b c

/-- Sample class-`c` output logit `z_c(θ, x_u)`. -/
def tsLogit (θ : VanillaParams tsSetting.model) (c : Fin 3) (u : Fin 1024) : ℝ :=
  tsProtoLogit θ c (tsProto u)

/-- Prototype class-pair logit margin `(z_{cp} - z_{cn})(θ, tsProtoX p)`. -/
def tsProtoMargin (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (p : Fin 4) : ℝ :=
  (∑ j : Fin 4, tsReadoutDiff θ cp cn j * tsProtoH0 θ j p) + ((θ 1).b cp - (θ 1).b cn)

/-- Closed-form class-pair logit margin `(z_{cp} - z_{cn})(θ, x_u)` on sample `u`. -/
def tsMargin (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (u : Fin 1024) : ℝ :=
  tsProtoMargin θ cp cn (tsProto u)

/-- True network class-pair logit margin `vanillaLogits ... cp - vanillaLogits ... cn` on sample `u`. -/
def tsTrueMargin (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (u : Fin 1024) : ℝ :=
  vanillaLogits tsSetting.model θ (tsX u) cp - vanillaLogits tsSetting.model θ (tsX u) cn

/-- Prototype softmax probability `p_c(θ, tsProtoX p)`. -/
def tsProtoSoftmax (θ : VanillaParams tsSetting.model) (c : Fin 3) (p : Fin 4) : ℝ :=
  Real.exp (tsProtoLogit θ c p) / ∑ k : Fin 3, Real.exp (tsProtoLogit θ k p)

/-- Sample softmax probability `p_c(θ, x_u)`. -/
def tsSoftmax (θ : VanillaParams tsSetting.model) (c : Fin 3) (u : Fin 1024) : ℝ :=
  tsProtoSoftmax θ c (tsProto u)

/-- Wrong-class softmax probability mass `1 - p_{Y u}(θ, x_u)` on sample `u`. -/
def tsQ (θ : VanillaParams tsSetting.model) (u : Fin 1024) : ℝ :=
  1 - tsSoftmax θ (tsY u) u

/-- Bijective enumeration of the 27 scalar parameter indices of `tsModel` (`2 → 4 → 3`):
`0..7` = `W₀[j, c]` (`j = k / 2`, `c = k % 2`),
`8..11` = `b₀[k - 8]`,
`12..23` = `W₁[c, j]` (`c = (k - 12) / 4`, `j = (k - 12) % 4`),
`24..26` = `b₁[k - 24]`. -/
def tsConeIdx (k : Fin 27) : VanillaParamIdx tsSetting.model :=
  if hk8 : k.val < 8 then
    ⟨0, Sum.inl (⟨k.val / 2, by dsimp [tsSetting, tsModel]; omega⟩,
      ⟨k.val % 2, by dsimp [tsSetting, tsModel]; omega⟩)⟩
  else if hk12 : k.val < 12 then
    ⟨0, Sum.inr ⟨k.val - 8, by dsimp [tsSetting, tsModel]; omega⟩⟩
  else if hk24 : k.val < 24 then
    ⟨1, Sum.inl (⟨(k.val - 12) / 4, by dsimp [tsSetting, tsModel]; omega⟩,
      ⟨(k.val - 12) % 4, by dsimp [tsSetting, tsModel]; omega⟩)⟩
  else
    ⟨1, Sum.inr ⟨k.val - 24, by dsimp [tsSetting, tsModel]; omega⟩⟩

/-- Coordinate box interval `[lo, hi]` for each of the 27 scalar parameters of `tsModel`. -/
def tsBoxBounds (k : Fin 27) : ℝ × ℝ :=
  if k.val = 0 ∨ k.val = 2 then (635 / 4096, 745 / 512)
  else if k.val = 1 ∨ k.val = 3 then (191 / 1024, 835 / 4096)
  else if k.val = 4 ∨ k.val = 6 then (731 / 4096, 687 / 2048)
  else if k.val = 5 ∨ k.val = 7 then (-771 / 4096, -379 / 2048)
  else if k.val = 8 ∨ k.val = 9 then (-113 / 4096, 1037 / 1024)
  else if k.val = 10 ∨ k.val = 11 then (-31 / 4096, 485 / 4096)
  else if k.val = 12 ∨ k.val = 13 then (1781 / 1024, 4403 / 2048)
  else if k.val = 14 ∨ k.val = 15 then (-5 / 1024, 395 / 2048)
  else if k.val = 16 ∨ k.val = 17 then (-379 / 1024, -469 / 4096)
  else if k.val = 18 ∨ k.val = 19 then (-121 / 1024, 21 / 4096)
  else if k.val = 20 ∨ k.val = 21 then (-1517 / 4096, -235 / 2048)
  else if k.val = 22 ∨ k.val = 23 then (-485 / 4096, 5 / 1024)
  else if k.val = 24 then (-39 / 4096, 411 / 1024)
  else if k.val = 25 then (-1011 / 4096, 39 / 4096)
  else (-1007 / 4096, 39 / 4096)

/-- Rational per-coordinate sample-gradient caps `g_cap_k` so `|g_u(θ)_k| ≤ g_cap_k` on the box. -/
def tsConeGradCap (k : Fin 27) : ℝ :=
  if k.val = 0 ∨ k.val = 2 then 30529 / 10000
  else if k.val = 1 ∨ k.val = 3 then 191 / 5000
  else if k.val = 4 ∨ k.val = 6 then 1899 / 5000
  else if k.val = 5 ∨ k.val = 7 then 47 / 10000
  else if k.val = 8 ∨ k.val = 9 then 24423 / 10000
  else if k.val = 10 ∨ k.val = 11 then 3039 / 10000
  else if k.val = 12 ∨ k.val = 13 then 9881 / 10000
  else if k.val = 14 ∨ k.val = 15 then 491 / 1000
  else if k.val = 16 ∨ k.val = 17 then 4953 / 5000
  else if k.val = 18 ∨ k.val = 19 then 4923 / 10000
  else if k.val = 20 ∨ k.val = 21 then 4953 / 5000
  else if k.val = 22 ∨ k.val = 23 then 4879 / 10000
  else if k.val = 24 then 9949 / 10000
  else 399 / 400

/-- 54 coordinate-normalized linear box-cone direction vectors `w_cone r` (`G_cone = 1`). -/
def tsConeVec (r : Fin 54) : VanillaParamSpace tsSetting.model :=
  let k : Fin 27 := ⟨r.val / 2, by omega⟩
  let sgn : ℝ := if r.val % 2 = 0 then 1 else -1
  (sgn / tsConeGradCap k) • EuclideanSpace.single (tsConeIdx k) (1 : ℝ)

/-- 54 normalized box-cone thresholds `coneThresh r`. -/
def tsConeThresh (r : Fin 54) : ℝ :=
  let k : Fin 27 := ⟨r.val / 2, by omega⟩
  if r.val % 2 = 0 then (tsBoxBounds k).1 / tsConeGradCap k
  else -(tsBoxBounds k).2 / tsConeGradCap k

/-- Linear box-cone coordinate `⟪w_cone r, vanillaParamsToEuclid θ⟫`. -/
def tsConeCoord (r : Fin 54) (θ : VanillaParams tsSetting.model) : ℝ :=
  inner ℝ (tsConeVec r) (vanillaParamsToEuclid θ)

/-- Forward-invariant linear box cone (`M_cone = 54` coordinate-normalized inequalities). -/
def tsInBoxCone (θ : VanillaParams tsSetting.model) : Prop :=
  ∀ r : Fin 54, tsConeThresh r ≤ tsConeCoord r θ

end
end
end Paper.CoherentFitting
