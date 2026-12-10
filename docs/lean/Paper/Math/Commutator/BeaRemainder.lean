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
public import Paper.Math.Commutator.HelmholtzHodge
import Mathlib.Tactic

/-!
# Chapter 3.3a — Finite-Step `sgdStep` BEA Link & C² Remainder Bound (Section 2B)
-/

namespace Paper.Ch3

open Matrix
open Paper.Vanilla hiding sgdStep staleErr sgdComm
open scoped BigOperators InnerProductSpace Topology

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ### Section 2B: Finite-Step `sgdStep` BEA Link, Non-Existence of Scalar Potential, Closed-Loop Circulation, and Differentiated BCE `tanh`/`relu` Witnesses -/

/-- Reversed-order two-batch BEA modified vector field `F_{12}^{BEA} = F_{SymZero}^{BEA} - F_{curl}`. -/
def beaModField12 {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  beaModFieldSymZero η g₁ g₂ H₁ H₂ θ - modFieldCurl η g₁ g₂ H₁ H₂ θ

/-- Conservative Euler `SymZero` modified vector field
`-(g₁ + g₂) + (η / 2)(H₁ g₁ + H₂ g₂ + H₂ g₁ + H₁ g₂)`. -/
def modFieldSymZero {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  -(g₁ θ + g₂ θ) + ((1 / 2 : ℝ) * η) •
    (H₁ θ (g₁ θ) + H₂ θ (g₂ θ) + H₂ θ (g₁ θ) + H₁ θ (g₂ θ))

/-- Forward-order (`b₁` then `b₂`) Euler modified vector field
`-(g₁ + g₂) + (η / 2)(H₁ g₁ + H₂ g₂ + 2 H₂ g₁) = modFieldSymZero + modFieldCurl`. -/
def modField21 {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  -(g₁ θ + g₂ θ) + ((1 / 2 : ℝ) * η) •
    (H₁ θ (g₁ θ) + H₂ θ (g₂ θ) + (2 : ℝ) • H₂ θ (g₁ θ))

/-- Reversed-order (`b₂` then `b₁`) Euler modified vector field
`-(g₁ + g₂) + (η / 2)(H₁ g₁ + H₂ g₂ + 2 H₁ g₂) = modFieldSymZero - modFieldCurl`. -/
def modField12 {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  -(g₁ θ + g₂ θ) + ((1 / 2 : ℝ) * η) •
    (H₁ θ (g₁ θ) + H₂ θ (g₂ θ) + (2 : ℝ) • H₁ θ (g₂ θ))

/-- Exact conservative scalar potential for `modFieldSymZero`:
`L̃_{SymZero}(θ) = L₁(θ) + L₂(θ) - (η / 4) ‖g₁(θ) + g₂(θ)‖²`. -/
def symZeroPotential {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) (L₁ L₂ : E → ℝ) (g₁ g₂ : E → E) (θ : E) : ℝ :=
  L₁ θ + L₂ θ - ((1 / 4 : ℝ) * η) * ‖g₁ θ + g₂ θ‖ ^ 2

/-- Predicate stating that `F` is the negative Fréchet gradient of `Φ` on `s`. -/
def IsNegGradOn {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (Φ : E → ℝ) (s : Set E) : Prop :=
  ∀ θ ∈ s, HasFDerivAt Φ (-innerSL ℝ (F θ)) θ

/-- **Exact 2-Step `sgdStep` to Modified Vector Field & BEA Link on Quadratic Losses**:
For quadratic batch gradients `g(b₁, θ) = g₁⁰ + H₁ θ` and `g(b₂, θ) = g₂⁰ + H₂ θ`:
1. `modField21 = modFieldSymZero + modFieldCurl`, `modField12 = modFieldSymZero - modFieldCurl`,
   and `beaModField21 - beaModField12 = modField21 - modField12 = 2 • modFieldCurl`.
2. The exact two-step finite-`η` SGD displacement `T_{b₂}(T_{b₁} θ) - θ` equals
   `-(η • (g₁ θ + g₂ θ)) + η² • H₂ (g₁ θ)`
   `= η • beaModField21 θ + (η² / 2) • (H₁ + H₂)(g₁ θ + g₂ θ)`
   `= η • modField21 θ - (η² / 2) • (H₁ (g₁ θ) + H₂ (g₂ θ))`,
   and the 2nd-order BEA ODE flow step `η F_{BEA} - (η² / 2)(H₁ + H₂) F_{BEA}` matches
   `T_{b₂}(T_{b₁} θ) - θ` up to the explicit `O(η³)` term
   `(η³ / 4) • (H₁ + H₂)(H₁ (g₁ θ) + H₂ (g₂ θ) - H₂ (g₁ θ) + H₁ (g₂ θ))`.
3. The exact finite-step commutator `sgdComm g η b₁ b₂ θ` equals `(2 * η) • modFieldCurl θ`. -/
theorem sgdTwoStep_quadratic_bea_exact
    {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η : ℝ) (b₁ b₂ : B)
    (g1_0 g2_0 : E) (H₁ H₂ : E →ₗ[ℝ] E)
    (hg₁ : ∀ θ, g b₁ θ = g1_0 + H₁ θ)
    (hg₂ : ∀ θ, g b₂ θ = g2_0 + H₂ θ)
    (θ : E) :
    let g₁ := g b₁
    let g₂ := g b₂
    let Hc₁ : E → (E →ₗ[ℝ] E) := fun _ => H₁
    let Hc₂ : E → (E →ₗ[ℝ] E) := fun _ => H₂
    (modField21 η g₁ g₂ Hc₁ Hc₂ θ =
        modFieldSymZero η g₁ g₂ Hc₁ Hc₂ θ + modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ ∧
      modField12 η g₁ g₂ Hc₁ Hc₂ θ =
        modFieldSymZero η g₁ g₂ Hc₁ Hc₂ θ - modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ ∧
      beaModField21 η g₁ g₂ Hc₁ Hc₂ θ - beaModField12 η g₁ g₂ Hc₁ Hc₂ θ =
        (2 : ℝ) • modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ ∧
      modField21 η g₁ g₂ Hc₁ Hc₂ θ - modField12 η g₁ g₂ Hc₁ Hc₂ θ =
        (2 : ℝ) • modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ) ∧
    (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
        -(η • (g₁ θ + g₂ θ)) + η ^ 2 • H₂ (g₁ θ) ∧
      sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
        η • beaModField21 η g₁ g₂ Hc₁ Hc₂ θ +
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ + H₂) (g₁ θ + g₂ θ)) ∧
      sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
        η • modField21 η g₁ g₂ Hc₁ Hc₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • (H₁ (g₁ θ) + H₂ (g₂ θ)) ∧
      (η • beaModField21 η g₁ g₂ Hc₁ Hc₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ + H₂) (beaModField21 η g₁ g₂ Hc₁ Hc₂ θ))) -
        (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) =
        ((1 / 4 : ℝ) * η ^ 3) •
          ((H₁ + H₂) (H₁ (g₁ θ) + H₂ (g₂ θ) - H₂ (g₁ θ) + H₁ (g₂ θ)))) ∧
    sgdComm g η b₁ b₂ θ = (2 * η) • modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ := by
  intro g₁ g₂ Hc₁ Hc₂
  have hstep12 : sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
      -(η • (g₁ θ + g₂ θ)) + η ^ 2 • H₂ (g₁ θ) := by
    dsimp only [g₁, g₂]
    rw [sgdStep, sgdStep, hg₂ (θ - η • g b₁ θ), hg₂ θ]
    simp only [map_sub, map_smul, smul_add, smul_sub, smul_smul]
    have hpow : η * η = η ^ 2 := (sq η).symm
    rw [hpow]
    module
  have hstep21 : sgdStep g η b₁ (sgdStep g η b₂ θ) - θ =
      -(η • (g₁ θ + g₂ θ)) + η ^ 2 • H₁ (g₂ θ) := by
    dsimp only [g₁, g₂]
    rw [sgdStep, sgdStep, hg₁ (θ - η • g b₂ θ), hg₁ θ]
    simp only [map_sub, map_smul, smul_add, smul_sub, smul_smul]
    have hpow : η * η = η ^ 2 := (sq η).symm
    rw [hpow]
    module
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨hstep12, ?_, ?_, ?_⟩, ?_⟩
  · unfold modField21 modFieldSymZero modFieldCurl; module
  · unfold modField12 modFieldSymZero modFieldCurl; module
  · unfold beaModField21 beaModField12; module
  · unfold modField21 modField12 modFieldCurl; module
  · rw [hstep12]
    unfold beaModField21 beaModFieldSymZero modFieldCurl
    dsimp only [Hc₁, Hc₂]
    simp only [LinearMap.add_apply, map_add]
    module
  · rw [hstep12]
    unfold modField21
    dsimp only [Hc₁, Hc₂]
    module
  · rw [hstep12]
    unfold beaModField21 beaModFieldSymZero modFieldCurl
    dsimp only [Hc₁, Hc₂]
    simp only [LinearMap.add_apply, map_add, map_sub, map_neg, map_smul]
    module
  · have hcomm : sgdComm g η b₁ b₂ θ =
        (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
          (sgdStep g η b₁ (sgdStep g η b₂ θ) - θ) := by
      unfold sgdComm; abel
    rw [hcomm, hstep12, hstep21]
    unfold modFieldCurl
    dsimp only [Hc₁, Hc₂]
    module

/-- **General `C²` / Lipschitz-Hessian 2-Step `sgdStep` BEA Taylor Remainder Bound**:
Whenever `‖g₂(θ - η g₁(θ)) - g₂(θ) + η H₂(θ) g₁(θ)‖ ≤ (L_H / 2) * η² * ‖g₁(θ)‖²`,
the 2-step `sgdStep` displacement differs from the 2nd-order BEA flow step (and from the
self-step-corrected `modField21` Euler step) by at most `(L_H / 2) * |η|³ * ‖g₁(θ)‖²`,
from the raw `modField21` Euler step by at most
`(η² / 2) * ‖H₁(θ) g₁(θ) + H₂(θ) g₂(θ)‖ + (L_H / 2) * |η|³ * ‖g₁(θ)‖²`,
and (when the symmetric bound holds for `g₁`) the commutator `sgdComm` differs from
`(2 * η) • modFieldCurl` by at most `(L_H / 2) * |η|³ * (‖g₁(θ)‖² + ‖g₂(θ)‖²)`. -/
theorem sgdTwoStep_c2_bea_remainder_bound
    {E B : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (g : B → E → E) (η L_H : ℝ) (b₁ b₂ : B)
    (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E)
    (hTay₁₂ : ‖g b₂ (sgdStep g η b₁ θ) - g b₂ θ + η • H₂ θ (g b₁ θ)‖ ≤
      (L_H / 2) * η ^ 2 * ‖g b₁ θ‖ ^ 2) :
    let g₁ := g b₁
    let g₂ := g b₂
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • beaModField21 η g₁ g₂ H₁ H₂ θ +
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ θ + H₂ θ) (g₁ θ + g₂ θ)))‖ ≤
      (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • modField21 η g₁ g₂ H₁ H₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ)))‖ ≤
      (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        η • modField21 η g₁ g₂ H₁ H₂ θ‖ ≤
      (1 / 2 : ℝ) * η ^ 2 * ‖H₁ θ (g₁ θ) + H₂ θ (g₂ θ)‖ +
        (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    (‖g b₁ (sgdStep g η b₂ θ) - g b₁ θ + η • H₁ θ (g b₂ θ)‖ ≤
        (L_H / 2) * η ^ 2 * ‖g b₂ θ‖ ^ 2 →
      ‖sgdComm g η b₁ b₂ θ - (2 * η) • modFieldCurl η g₁ g₂ H₁ H₂ θ‖ ≤
        (L_H / 2) * |η| ^ 3 * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)) := by
  intro g₁ g₂
  let R₁₂ : E := g₂ (sgdStep g η b₁ θ) - g₂ θ + η • H₂ θ (g₁ θ)
  have hR₁₂_bound : ‖(-η) • R₁₂‖ ≤ (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_neg]
    calc |η| * ‖R₁₂‖
        ≤ |η| * ((L_H / 2) * η ^ 2 * ‖g₁ θ‖ ^ 2) :=
          mul_le_mul_of_nonneg_left hTay₁₂ (abs_nonneg η)
      _ = (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
          have hsq : η ^ 2 = |η| ^ 2 := (sq_abs η).symm
          rw [hsq]; ring
  have hid_bea :
      (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • beaModField21 η g₁ g₂ H₁ H₂ θ +
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ θ + H₂ θ) (g₁ θ + g₂ θ))) = (-η) • R₁₂ := by
    dsimp only [R₁₂, g₁, g₂]
    unfold sgdStep beaModField21 beaModFieldSymZero modFieldCurl
    simp only [LinearMap.add_apply, map_add]
    module
  have hid_mod :
      (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • modField21 η g₁ g₂ H₁ H₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ))) = (-η) • R₁₂ := by
    dsimp only [R₁₂, g₁, g₂]
    unfold sgdStep modField21
    module
  have heuler :
      ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) - η • modField21 η g₁ g₂ H₁ H₂ θ‖ ≤
        (1 / 2 : ℝ) * η ^ 2 * ‖H₁ θ (g₁ θ) + H₂ θ (g₂ θ)‖ +
          (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
    have hsplit :
        (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) - η • modField21 η g₁ g₂ H₁ H₂ θ =
          (-((1 / 2 : ℝ) * η ^ 2)) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ)) + (-η) • R₁₂ := by
      rw [← hid_mod]; module
    rw [hsplit]
    calc ‖(-((1 / 2 : ℝ) * η ^ 2)) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ)) + (-η) • R₁₂‖
        ≤ ‖(-((1 / 2 : ℝ) * η ^ 2)) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ))‖ + ‖(-η) • R₁₂‖ :=
          norm_add_le _ _
      _ ≤ (1 / 2 : ℝ) * η ^ 2 * ‖H₁ θ (g₁ θ) + H₂ θ (g₂ θ)‖ +
          (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
          refine add_le_add ?_ hR₁₂_bound
          rw [norm_smul, Real.norm_eq_abs, abs_neg,
            abs_of_nonneg (mul_nonneg (by norm_num) (sq_nonneg η))]
  refine ⟨hid_bea ▸ hR₁₂_bound, hid_mod ▸ hR₁₂_bound, heuler, fun hTay₂₁ => ?_⟩
  let R₂₁ : E := g₁ (sgdStep g η b₂ θ) - g₁ θ + η • H₁ θ (g₂ θ)
  have hR₂₁_bound : ‖η • R₂₁‖ ≤ (L_H / 2) * |η| ^ 3 * ‖g₂ θ‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs]
    calc |η| * ‖R₂₁‖
        ≤ |η| * ((L_H / 2) * η ^ 2 * ‖g₂ θ‖ ^ 2) :=
          mul_le_mul_of_nonneg_left hTay₂₁ (abs_nonneg η)
      _ = (L_H / 2) * |η| ^ 3 * ‖g₂ θ‖ ^ 2 := by
          have hsq : η ^ 2 = |η| ^ 2 := (sq_abs η).symm
          rw [hsq]; ring
  have hid_comm :
      sgdComm g η b₁ b₂ θ - (2 * η) • modFieldCurl η g₁ g₂ H₁ H₂ θ =
        (-η) • R₁₂ + η • R₂₁ := by
    dsimp only [R₁₂, R₂₁, g₁, g₂]
    unfold sgdComm sgdStep modFieldCurl
    module
  rw [hid_comm]
  calc ‖(-η) • R₁₂ + η • R₂₁‖
      ≤ ‖(-η) • R₁₂‖ + ‖η • R₂₁‖ := norm_add_le _ _
    _ ≤ (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 + (L_H / 2) * |η| ^ 3 * ‖g₂ θ‖ ^ 2 :=
        add_le_add hR₁₂_bound hR₂₁_bound
    _ = (L_H / 2) * |η| ^ 3 * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) := by ring

/-- **Conservative `SymZero` Potential Theorem (`hasFDerivAt_symZeroPotential`)**:
For any `C²` losses `L₁, L₂` on `s` with gradients `g₁, g₂` and symmetric Hessians `H₁, H₂`,
`modFieldSymZero` is the exact negative Fréchet gradient of `symZeroPotential`, and
`beaModFieldSymZero` is the exact negative Fréchet gradient of `beaSymZeroPotential`. -/
theorem hasFDerivAt_symZeroPotential
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) {L₁ L₂ : E → ℝ} {g₁ g₂ : E → E} {H₁ H₂ : E → (E →L[ℝ] E)} {s : Set E}
    (hL₁ : ∀ θ ∈ s, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ)
    (hL₂ : ∀ θ ∈ s, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ)
    (hg₁ : ∀ θ ∈ s, HasFDerivAt g₁ (H₁ θ) θ)
    (hg₂ : ∀ θ ∈ s, HasFDerivAt g₂ (H₂ θ) θ)
    (hSym₁ : ∀ θ ∈ s, IsSymmCLM (H₁ θ))
    (hSym₂ : ∀ θ ∈ s, IsSymmCLM (H₂ θ)) :
    IsNegGradOn
      (modFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      (symZeroPotential η L₁ L₂ g₁ g₂) s ∧
    IsNegGradOn
      (beaModFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      (beaSymZeroPotential η L₁ L₂ g₁ g₂) s := by
  constructor
  · intro θ hθ
    have hgsum : HasFDerivAt (fun x => g₁ x + g₂ x) (H₁ θ + H₂ θ) θ :=
      (hg₁ θ hθ).fun_add (hg₂ θ hθ)
    have hSymsum : IsSymmCLM (H₁ θ + H₂ θ) := fun u v => by
      simp only [_root_.add_apply, inner_add_left, inner_add_right]
      rw [hSym₁ θ hθ u v, hSym₂ θ hθ u v]
    have hnsq := (hasFDerivAt_norm_sq_comp hgsum hSymsum).const_mul ((1 / 4 : ℝ) * η)
    have hfull := ((hL₁ θ hθ).fun_add (hL₂ θ hθ)).fun_sub hnsq
    refine hfull.congr_fderiv ?_
    ext w
    simp only [_root_.neg_apply, _root_.sub_apply, _root_.add_apply, _root_.smul_apply,
      innerSL_apply_apply, smul_eq_mul, modFieldSymZero, ContinuousLinearMap.coe_coe,
      map_add, inner_neg_left, inner_add_left, real_inner_smul_left]
    ring
  · intro θ hθ
    have h1 := hasFDerivAt_norm_sq_comp (hg₁ θ hθ) (hSym₁ θ hθ)
    have h2 := hasFDerivAt_norm_sq_comp (hg₂ θ hθ) (hSym₂ θ hθ)
    have hfull := ((hL₁ θ hθ).fun_add (hL₂ θ hθ)).fun_add
      ((h1.fun_add h2).const_mul ((1 / 4 : ℝ) * η))
    refine hfull.congr_fderiv ?_
    ext w
    simp only [_root_.neg_apply, _root_.add_apply, _root_.smul_apply,
      innerSL_apply_apply, smul_eq_mul, beaModFieldSymZero, ContinuousLinearMap.coe_coe,
      inner_sub_left, inner_neg_left, inner_add_left, real_inner_smul_left]
    ring

lemma clm_eq_of_clmToMatrix_eq {p : ℕ}
    {T₁ T₂ : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)}
    (h : clmToMatrix T₁ = clmToMatrix T₂) : T₁ = T₂ :=
  ContinuousLinearMap.ext fun v => by
    rw [euclid_eq_sum_stdBasis v, map_sum, map_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hk : T₁ (stdBasis p k) = T₂ (stdBasis p k) := by
      ext j
      exact congrArg (fun M => M j k) h
    rw [map_smul, map_smul, hk]

lemma skewPart_eq_zero_of_isSymmCLM {p : ℕ}
    {J : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)} (hJ : IsSymmCLM J) :
    skewPart (clmToMatrix J) = 0 := by
  have hT := clmToMatrix_transpose_of_isSymm hJ
  ext i j
  have hij := congrArg (fun M => M i j) hT
  simp only [skewPart, Matrix.smul_apply, Matrix.sub_apply, Matrix.transpose_apply,
    Matrix.zero_apply, smul_eq_mul] at hij ⊢
  linarith

end
end
end Paper.Ch3
