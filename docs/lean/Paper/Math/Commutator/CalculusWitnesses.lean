module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.FDeriv.Symmetric
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Module.HahnBanach
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Paper.Math.Commutator.NonPotentialLoopWork
import Mathlib.Tactic

/-!
# Chapter 3.4 — Differentiated Binary Cross-Entropy `Real.tanh` and `relu` 2D Calculus Witnesses
-/

namespace Paper.Ch3

open Matrix
open Paper.Vanilla hiding sgdStep staleErr sgdComm
open scoped BigOperators InnerProductSpace Topology

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ### Differentiated Binary Cross-Entropy `Real.tanh` and `relu` 2D Calculus Witnesses -/

/-- Exact Binary Cross-Entropy loss `ℓ_BCE(z, y) = log(1 + exp(z)) - y * z`. -/
def bceLoss (z y : ℝ) : ℝ := Real.log (1 + Real.exp z) - y * z

/-- First derivative of Binary Cross-Entropy loss: `(d/dz) ℓ_BCE(z, y) = sigmoid(z) - y`. -/
lemma hasDerivAt_bceLoss (z y : ℝ) :
    HasDerivAt (fun t => bceLoss t y) (sigmoid z - y) z := by
  have h1 : HasDerivAt (fun t => 1 + Real.exp t) (Real.exp z) z := by
    simpa using (Real.hasDerivAt_exp z).const_add 1
  have hlog : HasDerivAt (fun t => Real.log (1 + Real.exp t))
      (Real.exp z / (1 + Real.exp z)) z :=
    h1.log (by positivity)
  have hlin : HasDerivAt (fun t => y * t) y z := by
    simpa using (hasDerivAt_id z).const_mul y
  refine (hlog.sub hlin).congr_deriv ?_
  rw [sigmoid_eq_exp_div]

/-- First derivative of `sigmoid`: `sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))`. -/
lemma hasDerivAt_sigmoid (z : ℝ) :
    HasDerivAt sigmoid (sigmoid z * (1 - sigmoid z)) z := by
  unfold sigmoid
  have h1 : HasDerivAt (fun t => 1 + Real.exp (-t)) (-Real.exp (-z)) z := by
    simpa using ((Real.hasDerivAt_exp (-z)).comp z (hasDerivAt_neg z)).const_add 1
  have hne : 1 + Real.exp (-z) ≠ 0 := by positivity
  refine (h1.inv hne).congr_deriv ?_
  field_simp [hne]
  ring

/-- Second derivative of Binary Cross-Entropy loss:
`(d/dz)(sigmoid(z) - y) = sigmoid(z) * (1 - sigmoid(z))`. -/
lemma hasDerivAt_bceDeriv1 (z y : ℝ) :
    HasDerivAt (fun t => sigmoid t - y) (sigmoid z * (1 - sigmoid z)) z := by
  simpa using (hasDerivAt_sigmoid z).sub_const y

/-- Exact derivative of `relu` on the open active half-line `z > 0`. -/
lemma hasDerivAt_relu_of_pos {z : ℝ} (hz : 0 < z) : HasDerivAt relu 1 z := by
  have hev : relu =ᶠ[𝓝 z] id := by
    filter_upwards [isOpen_Ioi.mem_nhds hz] with t (ht : 0 < t)
    exact max_eq_left ht.le
  exact (hasDerivAt_id z).congr_of_eventuallyEq hev

/-- 2D Binary Cross-Entropy `Real.tanh` loss `ℓ_BCE(θ₁ * tanh(θ₀ * x), 0)` on `(θ₀, θ₁)`. -/
def tanh2dBceLoss (x : ℝ) (θ : EuclideanSpace ℝ (Fin 2)) : ℝ :=
  bceLoss (θ 1 * Real.tanh (θ 0 * x)) 0

/-- 2D Binary Cross-Entropy `relu` loss `ℓ_BCE(θ₁ * relu(θ₀ * x), 0)` on `(θ₀, θ₁)`. -/
def relu2dBceLoss (x : ℝ) (θ : EuclideanSpace ℝ (Fin 2)) : ℝ :=
  bceLoss (θ 1 * relu (θ 0 * x)) 0

/-- Open active half-space `{θ ∈ ℝ² | 0 < θ₀}` for the 2D `relu` witness (`x > 0`). -/
def activeHalfSpace2d : Set (EuclideanSpace ℝ (Fin 2)) := {θ | 0 < θ 0}

private def coordCLM2 (i : Fin 2) : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ :=
  innerSL ℝ (stdBasis 2 i)

@[simp] private lemma coordCLM2_apply (i : Fin 2) (θ : EuclideanSpace ℝ (Fin 2)) :
    coordCLM2 i θ = θ i := by
  simp [coordCLM2, real_inner_comm, stdBasis_inner_left]

private lemma coord_eq_coordCLM2 (i : Fin 2) :
    (fun θ : EuclideanSpace ℝ (Fin 2) => θ i) = ⇑(coordCLM2 i) := by
  ext θ; exact (coordCLM2_apply i θ).symm

private lemma hasFDerivAt_coord2 (i : Fin 2) (θ : EuclideanSpace ℝ (Fin 2)) :
    HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v i) (coordCLM2 i) θ := by
  rw [coord_eq_coordCLM2 i]
  exact (coordCLM2 i).hasFDerivAt

private lemma differentiable_coord2 (i : Fin 2) :
    Differentiable ℝ (fun v : EuclideanSpace ℝ (Fin 2) => v i) :=
  fun θ => (hasFDerivAt_coord2 i θ).differentiableAt

private lemma continuous_coord2 (i : Fin 2) :
    Continuous (fun v : EuclideanSpace ℝ (Fin 2) => v i) := by
  rw [coord_eq_coordCLM2 i]
  exact (coordCLM2 i).continuous

private lemma hasDerivAt_tanhSlope (z : ℝ) :
    HasDerivAt tanhSlope (-2 * Real.tanh z * tanhSlope z) z := by
  have hfn : tanhSlope = fun t => 1 - Real.tanh t * Real.tanh t := by
    ext t; unfold tanhSlope; ring
  have ht := hasDerivAt_tanh z
  have hd : HasDerivAt (fun t => 1 - Real.tanh t * Real.tanh t)
      (-2 * Real.tanh z * tanhSlope z) z :=
    ((ht.mul ht).const_sub 1).congr_deriv (by ring)
  rwa [← hfn] at hd

private lemma differentiable_tanh : Differentiable ℝ Real.tanh :=
  fun z => (hasDerivAt_tanh z).differentiableAt

private lemma differentiable_tanhSlope : Differentiable ℝ tanhSlope :=
  fun z => (hasDerivAt_tanhSlope z).differentiableAt

private lemma differentiable_sigmoid : Differentiable ℝ sigmoid :=
  fun z => (hasDerivAt_sigmoid z).differentiableAt

private lemma hasFDerivAt_bce0_comp_logit
    {z : EuclideanSpace ℝ (Fin 2) → ℝ}
    {gz : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2)}
    {Hz : EuclideanSpace ℝ (Fin 2) →
      (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))}
    {U : Set (EuclideanSpace ℝ (Fin 2))}
    (hz : ∀ θ ∈ U, HasFDerivAt z (innerSL ℝ (gz θ)) θ)
    (hgz : ∀ θ ∈ U, HasFDerivAt gz (Hz θ) θ) :
    let gL : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => sigmoid (z θ) • gz θ
    let HL : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ => (sigmoid (z θ) * (1 - sigmoid (z θ))) •
        (innerSL ℝ (gz θ)).smulRight (gz θ) + sigmoid (z θ) • Hz θ
    (∀ θ ∈ U, HasFDerivAt (fun v => bceLoss (z v) 0) (innerSL ℝ (gL θ)) θ) ∧
    (∀ θ ∈ U, HasFDerivAt gL (HL θ) θ) := by
  intro gL HL
  constructor
  · intro θ hθ
    have hcomp := (hasDerivAt_bceLoss (z θ) 0).comp_hasFDerivAt θ (hz θ hθ)
    refine hcomp.congr_fderiv ?_
    ext w
    simp [gL, sub_zero, innerSL_apply_apply]
  · intro θ hθ
    have hsig : HasFDerivAt (sigmoid ∘ z)
        ((sigmoid (z θ) * (1 - sigmoid (z θ))) • innerSL ℝ (gz θ)) θ :=
      (hasDerivAt_sigmoid (z θ)).comp_hasFDerivAt θ (hz θ hθ)
    have hsig' : HasFDerivAt (fun v => sigmoid (z v))
        ((sigmoid (z θ) * (1 - sigmoid (z θ))) • innerSL ℝ (gz θ)) θ := hsig
    refine (hsig'.smul (hgz θ hθ)).congr_fderiv ?_
    ext w i
    simp only [HL, ContinuousLinearMap.smulRight_apply, _root_.add_apply, _root_.smul_apply,
      innerSL_apply_apply, smul_smul, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    ring

/-- **Genuine Differentiated Binary Cross-Entropy `Real.tanh` and `relu` Witnesses**:
1. For `Real.tanh` at `θ_* = (0, 1)`, `tanh2dBceLoss x` is globally `C³` with exact Fréchet
   gradient `tanh2dGrad0 x` and exact Fréchet Hessian matrix `tanh2dHess0 x`; for two inputs
   `x = 1, 2` and any `η ≠ 0`, `[H₂(θ_*), H₁(θ_*)] ≠ 0` and **no scalar potential `Φ`** exists
   on any neighborhood of `θ_*`.
2. For `relu` with `x > 0` on the open active half-space `activeHalfSpace2d = {θ | 0 < θ₀}`
   containing `θ_+ = (1, 0)`, `relu2dBceLoss x` is `C³` on `activeHalfSpace2d` with exact
   Fréchet gradient `relu2dGrad0 x` and exact Fréchet Hessian matrix `relu2dHess0 x` at `θ_+`;
   for `x = 1, 2` and any `η ≠ 0`, `[H₂(θ_+), H₁(θ_+)] ≠ 0` and **no scalar potential `Φ`**
   exists on any neighborhood of `θ_+`. -/
theorem bce_tanh_and_relu_calculus_witnesses :
    let θ_tanh : EuclideanSpace ℝ (Fin 2) :=
      (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, 1]
    let θ_relu : EuclideanSpace ℝ (Fin 2) :=
      (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![1, 0]
    (∀ x : ℝ, ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
      (∀ θ, HasFDerivAt (tanh2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
      (∀ θ, HasFDerivAt g (H θ) θ) ∧
      HasFDerivAt H DH θ_tanh ∧
      g θ_tanh = tanh2dGrad0 x ∧
      clmToMatrix (H θ_tanh) = tanh2dHess0 x) ∧
    (IsOpen activeHalfSpace2d ∧ θ_relu ∈ activeHalfSpace2d ∧
      ∀ {x : ℝ}, 0 < x →
        ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
          (H : EuclideanSpace ℝ (Fin 2) →
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
          (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g (H θ) θ) ∧
        HasFDerivAt H DH θ_relu ∧
        g θ_relu = relu2dGrad0 x ∧
        clmToMatrix (H θ_relu) = relu2dHess0 x) ∧
    (∀ {η : ℝ}, η ≠ 0 →
      (∃ (g₁ g₂ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
          (H₁ H₂ : EuclideanSpace ℝ (Fin 2) →
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
        (∀ θ, HasFDerivAt (tanh2dBceLoss 1) (innerSL ℝ (g₁ θ)) θ) ∧
        (∀ θ, HasFDerivAt (tanh2dBceLoss 2) (innerSL ℝ (g₂ θ)) θ) ∧
        (∀ θ, HasFDerivAt g₁ (H₁ θ) θ) ∧
        (∀ θ, HasFDerivAt g₂ (H₂ θ) θ) ∧
        (H₂ θ_tanh).comp (H₁ θ_tanh) ≠ (H₁ θ_tanh).comp (H₂ θ_tanh) ∧
        ∀ s ∈ 𝓝 θ_tanh, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
          ∀ θ ∈ s, HasFDerivAt Φ
            (-innerSL ℝ (beaModField21 η g₁ g₂
              (fun v => (H₁ v).toLinearMap) (fun v => (H₂ v).toLinearMap) θ)) θ) ∧
      (∃ (g₁ g₂ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
          (H₁ H₂ : EuclideanSpace ℝ (Fin 2) →
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss 1) (innerSL ℝ (g₁ θ)) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss 2) (innerSL ℝ (g₂ θ)) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g₁ (H₁ θ) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g₂ (H₂ θ) θ) ∧
        (H₂ θ_relu).comp (H₁ θ_relu) ≠ (H₁ θ_relu).comp (H₂ θ_relu) ∧
        ∀ s ∈ 𝓝 θ_relu, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
          ∀ θ ∈ (s ∩ activeHalfSpace2d), HasFDerivAt Φ
            (-innerSL ℝ (beaModField21 η g₁ g₂
              (fun v => (H₁ v).toLinearMap) (fun v => (H₂ v).toLinearMap) θ)) θ)) := by
  intro θ_tanh θ_relu
  let e0 : EuclideanSpace ℝ (Fin 2) := stdBasis 2 0
  let e1 : EuclideanSpace ℝ (Fin 2) := stdBasis 2 1
  -- 1. Real.tanh 2D BCE calculus witness
  have htanh_wit : ∀ x : ℝ,
      ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
      (∀ θ, HasFDerivAt (tanh2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
      (∀ θ, HasFDerivAt g (H θ) θ) ∧
      HasFDerivAt H DH θ_tanh ∧
      g θ_tanh = tanh2dGrad0 x ∧
      clmToMatrix (H θ_tanh) = tanh2dHess0 x := by
    intro x
    let z : EuclideanSpace ℝ (Fin 2) → ℝ := fun θ => θ 1 * Real.tanh (θ 0 * x)
    let gz : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => (θ 1 * x * tanhSlope (θ 0 * x)) • e0 + Real.tanh (θ 0 * x) • e1
    let Hz : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ =>
        (θ 1 * x ^ 2 * (-2 * Real.tanh (θ 0 * x) * tanhSlope (θ 0 * x))) •
          (coordCLM2 0).smulRight e0 +
        (x * tanhSlope (θ 0 * x)) • (coordCLM2 1).smulRight e0 +
        (x * tanhSlope (θ 0 * x)) • (coordCLM2 0).smulRight e1
    have hθ0x : ∀ θ, HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 0 * x)
        (x • coordCLM2 0) θ := fun θ => by
      refine ((hasFDerivAt_coord2 0 θ).mul_const x).congr_fderiv ?_
      ext w; simp
    have hz : ∀ θ ∈ (Set.univ : Set (EuclideanSpace ℝ (Fin 2))),
        HasFDerivAt z (innerSL ℝ (gz θ)) θ := fun θ _ => by
      have ht0 := (hasDerivAt_tanh (θ 0 * x)).comp_hasFDerivAt θ (hθ0x θ)
      have ht : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => Real.tanh (v 0 * x))
          (tanhSlope (θ 0 * x) • (x • coordCLM2 0)) θ := ht0
      have hc1 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 1) (coordCLM2 1) θ :=
        hasFDerivAt_coord2 1 θ
      refine (hc1.mul ht).congr_fderiv ?_
      ext w
      simp only [_root_.add_apply, _root_.smul_apply, coordCLM2_apply, smul_eq_mul,
        innerSL_apply_apply, gz, inner_add_left, real_inner_smul_left]
      have hw0 : inner ℝ e0 w = w 0 := by rw [real_inner_comm, stdBasis_inner_left]
      have hw1 : inner ℝ e1 w = w 1 := by rw [real_inner_comm, stdBasis_inner_left]
      rw [hw0, hw1]; ring
    have hgz : ∀ θ ∈ (Set.univ : Set (EuclideanSpace ℝ (Fin 2))),
        HasFDerivAt gz (Hz θ) θ := fun θ _ => by
      have hts0 := (hasDerivAt_tanhSlope (θ 0 * x)).comp_hasFDerivAt θ (hθ0x θ)
      have hts : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => tanhSlope (v 0 * x))
          ((-2 * Real.tanh (θ 0 * x) * tanhSlope (θ 0 * x)) • (x • coordCLM2 0)) θ := hts0
      have ht0 := (hasDerivAt_tanh (θ 0 * x)).comp_hasFDerivAt θ (hθ0x θ)
      have ht : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => Real.tanh (v 0 * x))
          (tanhSlope (θ 0 * x) • (x • coordCLM2 0)) θ := ht0
      have hc1x : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 1 * x)
          (x • coordCLM2 1) θ := by
        refine ((hasFDerivAt_coord2 1 θ).mul_const x).congr_fderiv ?_
        ext w; simp
      have hterm0 := (hc1x.mul hts).smul_const e0
      have hterm1 := ht.smul_const e1
      refine (hterm0.fun_add hterm1).congr_fderiv ?_
      ext w i
      simp only [Hz, _root_.add_apply, _root_.smul_apply, ContinuousLinearMap.smulRight_apply,
        coordCLM2_apply, smul_smul, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
      ring
    obtain ⟨hL, hgL⟩ := hasFDerivAt_bce0_comp_logit hz hgz
    let gL : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => sigmoid (z θ) • gz θ
    let HL : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ => (sigmoid (z θ) * (1 - sigmoid (z θ))) •
        (innerSL ℝ (gz θ)).smulRight (gz θ) + sigmoid (z θ) • Hz θ
    have hHL_diff : Differentiable ℝ HL := by
      have hc0 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 0) :=
        differentiable_coord2 0
      have hc1 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 1) :=
        differentiable_coord2 1
      have harg : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 0 * x) :=
        hc0.mul_const x
      have hdt : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => Real.tanh (θ 0 * x)) :=
        differentiable_tanh.comp harg
      have hdts : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => tanhSlope (θ 0 * x)) :=
        differentiable_tanhSlope.comp harg
      have hdz : Differentiable ℝ z := hc1.mul hdt
      have hdsig : Differentiable ℝ (fun θ => sigmoid (z θ)) :=
        differentiable_sigmoid.comp hdz
      have hdgz : Differentiable ℝ gz :=
        (((hc1.mul_const x).mul hdts).smul_const e0).add (hdt.smul_const e1)
      have hdHz : Differentiable ℝ Hz := by
        refine ((((hc1.mul_const (x ^ 2)).mul (((hdt.const_mul (-2)).mul hdts))).smul_const
          ((coordCLM2 0).smulRight e0)).add
          ((hdts.const_mul x).smul_const ((coordCLM2 1).smulRight e0))).add
          ((hdts.const_mul x).smul_const ((coordCLM2 0).smulRight e1))
      let smulR : (EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ) →L[ℝ]
          EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
        ContinuousLinearMap.smulRightL ℝ (EuclideanSpace ℝ (Fin 2)) (EuclideanSpace ℝ (Fin 2))
      have hrank1 : Differentiable ℝ
          (fun θ => (innerSL ℝ (gz θ)).smulRight (gz θ)) := fun θ =>
        (smulR.hasFDerivAt_of_bilinear
          (((innerBilCLM (EuclideanSpace ℝ (Fin 2))).differentiable.comp hdgz) θ).hasFDerivAt
          (hdgz θ).hasFDerivAt).differentiableAt
      exact ((hdsig.mul (hdsig.const_sub 1)).smul hrank1).add (hdsig.smul hdHz)
    refine ⟨gL, HL, fderiv ℝ HL θ_tanh, fun θ => hL θ trivial, fun θ => hgL θ trivial,
      (hHL_diff θ_tanh).hasFDerivAt, ?_, ?_⟩
    · have ht0 : θ_tanh 0 = 0 := rfl
      have ht1 : θ_tanh 1 = 1 := rfl
      ext i
      (fin_cases i <;>
        simp [gL, z, gz, ht0, ht1, Real.tanh_zero, tanhSlope, sigmoid_zero,
          e0, e1, stdBasis_apply, tanh2dGrad0]); ring
    · have ht0 : θ_tanh 0 = 0 := rfl
      have ht1 : θ_tanh 1 = 1 := rfl
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [clmToMatrix, HL, z, gz, Hz, ht0, ht1, Real.tanh_zero, tanhSlope, sigmoid_zero,
          e0, e1, stdBasis_apply, tanh2dHess0, PiLp.inner_apply] <;> ring
  -- 2. relu 2D BCE calculus witness on activeHalfSpace2d
  have hopen_relu : IsOpen activeHalfSpace2d :=
    isOpen_lt continuous_const (continuous_coord2 0)
  have hmem_relu : θ_relu ∈ activeHalfSpace2d := by
    change (0 : ℝ) < (1 : ℝ); norm_num
  have hrelu_wit : ∀ {x : ℝ}, 0 < x →
      ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g (H θ) θ) ∧
      HasFDerivAt H DH θ_relu ∧
      g θ_relu = relu2dGrad0 x ∧
      clmToMatrix (H θ_relu) = relu2dHess0 x := by
    intro x hx
    let z : EuclideanSpace ℝ (Fin 2) → ℝ := fun θ => θ 1 * (θ 0 * x)
    let gz : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => (θ 1 * x) • e0 + (θ 0 * x) • e1
    let Hz_const : EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2) :=
      x • (coordCLM2 1).smulRight e0 + x • (coordCLM2 0).smulRight e1
    let Hz : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun _ => Hz_const
    have hz : ∀ θ ∈ activeHalfSpace2d, HasFDerivAt z (innerSL ℝ (gz θ)) θ := fun θ _ => by
      have hc0x : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 0 * x)
          (x • coordCLM2 0) θ := by
        refine ((hasFDerivAt_coord2 0 θ).mul_const x).congr_fderiv ?_
        ext w; simp
      have hc1 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 1) (coordCLM2 1) θ :=
        hasFDerivAt_coord2 1 θ
      refine (hc1.mul hc0x).congr_fderiv ?_
      ext w
      simp only [_root_.add_apply, _root_.smul_apply, coordCLM2_apply, smul_eq_mul,
        innerSL_apply_apply, gz, inner_add_left, real_inner_smul_left]
      have hw0 : inner ℝ e0 w = w 0 := by rw [real_inner_comm, stdBasis_inner_left]
      have hw1 : inner ℝ e1 w = w 1 := by rw [real_inner_comm, stdBasis_inner_left]
      rw [hw0, hw1]; ring
    have hgz : ∀ θ ∈ activeHalfSpace2d, HasFDerivAt gz (Hz θ) θ := fun θ _ => by
      have h0 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => (v 1 * x) • e0)
          (x • (coordCLM2 1).smulRight e0) θ := by
        refine (((hasFDerivAt_coord2 1 θ).mul_const x).smul_const e0).congr_fderiv ?_
        ext w; simp [ContinuousLinearMap.smulRight_apply, smul_smul]
      have h1 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => (v 0 * x) • e1)
          (x • (coordCLM2 0).smulRight e1) θ := by
        refine (((hasFDerivAt_coord2 0 θ).mul_const x).smul_const e1).congr_fderiv ?_
        ext w; simp [ContinuousLinearMap.smulRight_apply, smul_smul]
      exact h0.fun_add h1
    obtain ⟨hL_lin, hgL⟩ := hasFDerivAt_bce0_comp_logit hz hgz
    let gL : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => sigmoid (z θ) • gz θ
    let HL : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ => (sigmoid (z θ) * (1 - sigmoid (z θ))) •
        (innerSL ℝ (gz θ)).smulRight (gz θ) + sigmoid (z θ) • Hz θ
    have hL_relu : ∀ θ ∈ activeHalfSpace2d,
        HasFDerivAt (relu2dBceLoss x) (innerSL ℝ (gL θ)) θ := fun θ hθ => by
      have hev : relu2dBceLoss x =ᶠ[𝓝 θ] (fun v => bceLoss (z v) 0) := by
        filter_upwards [hopen_relu.mem_nhds hθ] with v (hv : 0 < v 0)
        simp only [relu2dBceLoss, relu, z]
        rw [max_eq_left (mul_pos hv hx).le]
      exact (hL_lin θ hθ).congr_of_eventuallyEq hev
    have hHL_diff : Differentiable ℝ HL := by
      have hc0 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 0) :=
        differentiable_coord2 0
      have hc1 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 1) :=
        differentiable_coord2 1
      have hdz : Differentiable ℝ z := hc1.mul (hc0.mul_const x)
      have hdsig : Differentiable ℝ (fun θ => sigmoid (z θ)) :=
        differentiable_sigmoid.comp hdz
      have hdgz : Differentiable ℝ gz :=
        ((hc1.mul_const x).smul_const e0).add ((hc0.mul_const x).smul_const e1)
      let smulR : (EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ) →L[ℝ]
          EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
        ContinuousLinearMap.smulRightL ℝ (EuclideanSpace ℝ (Fin 2)) (EuclideanSpace ℝ (Fin 2))
      have hrank1 : Differentiable ℝ
          (fun θ => (innerSL ℝ (gz θ)).smulRight (gz θ)) := fun θ =>
        (smulR.hasFDerivAt_of_bilinear
          (((innerBilCLM (EuclideanSpace ℝ (Fin 2))).differentiable.comp hdgz) θ).hasFDerivAt
          (hdgz θ).hasFDerivAt).differentiableAt
      exact ((hdsig.mul (hdsig.const_sub 1)).smul hrank1).add (hdsig.smul_const Hz_const)
    refine ⟨gL, HL, fderiv ℝ HL θ_relu, hL_relu, hgL, (hHL_diff θ_relu).hasFDerivAt, ?_, ?_⟩
    · have hr0 : θ_relu 0 = 1 := rfl
      have hr1 : θ_relu 1 = 0 := rfl
      ext i
      (fin_cases i <;>
        simp [gL, z, gz, hr0, hr1, sigmoid_zero, e0, e1, stdBasis_apply, relu2dGrad0]); ring
    · have hr0 : θ_relu 0 = 1 := rfl
      have hr1 : θ_relu 1 = 0 := rfl
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [clmToMatrix, HL, z, gz, Hz, Hz_const, hr0, hr1, sigmoid_zero,
          e0, e1, stdBasis_apply, relu2dHess0, PiLp.inner_apply] <;> ring
  refine ⟨htanh_wit, ⟨hopen_relu, hmem_relu, fun hx => hrelu_wit hx⟩, fun {η} hη => ⟨?_, ?_⟩⟩
  · obtain ⟨g₁, H₁, DH₁, hL₁, hg₁, hH₁, _, hM₁⟩ := htanh_wit 1
    obtain ⟨g₂, H₂, DH₂, hL₂, hg₂, hH₂, _, hM₂⟩ := htanh_wit 2
    have hnoncomm : (H₂ θ_tanh).comp (H₁ θ_tanh) ≠ (H₁ θ_tanh).comp (H₂ θ_tanh) := by
      intro heq
      have hmat := congrArg clmToMatrix heq
      rw [clmToMatrix_comp, clmToMatrix_comp, hM₁, hM₂] at hmat
      have h01 := congrArg (fun M => M 0 1) hmat
      simp [Matrix.mul_apply, Fin.sum_univ_two, tanh2dHess0] at h01
      norm_num at h01
    refine ⟨g₁, g₂, H₁, H₂, hL₁, hL₂, hg₁, hg₂, hnoncomm, fun s hs => ?_⟩
    exact (no_scalar_potential_of_noncommuting_hessians_c3 hη hs
      (fun θ _ => hL₁ θ) (fun θ _ => hL₂ θ) (fun θ _ => hg₁ θ) (fun θ _ => hg₂ θ)
      hH₁ hH₂ hnoncomm).1
  · obtain ⟨g₁, H₁, DH₁, hL₁, hg₁, hH₁, _, hM₁⟩ := hrelu_wit (by norm_num : (0 : ℝ) < 1)
    obtain ⟨g₂, H₂, DH₂, hL₂, hg₂, hH₂, _, hM₂⟩ := hrelu_wit (by norm_num : (0 : ℝ) < 2)
    have hnoncomm : (H₂ θ_relu).comp (H₁ θ_relu) ≠ (H₁ θ_relu).comp (H₂ θ_relu) := by
      intro heq
      have hmat := congrArg clmToMatrix heq
      rw [clmToMatrix_comp, clmToMatrix_comp, hM₁, hM₂] at hmat
      have h01 := congrArg (fun M => M 0 1) hmat
      simp [Matrix.mul_apply, Fin.sum_univ_two, relu2dHess0] at h01
      norm_num at h01
    refine ⟨g₁, g₂, H₁, H₂, hL₁, hL₂, hg₁, hg₂, hnoncomm, fun s hs => ?_⟩
    have hs_inter : s ∩ activeHalfSpace2d ∈ 𝓝 θ_relu :=
      Filter.inter_mem hs (hopen_relu.mem_nhds hmem_relu)
    exact (no_scalar_potential_of_noncommuting_hessians_c3 hη hs_inter
      (fun θ hθ => hL₁ θ hθ.2) (fun θ hθ => hL₂ θ hθ.2)
      (fun θ hθ => hg₁ θ hθ.2) (fun θ hθ => hg₂ θ hθ.2)
      hH₁ hH₂ hnoncomm).1

end
end
end Paper.Ch3
