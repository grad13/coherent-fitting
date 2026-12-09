module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.FDeriv.Symmetric
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Module.HahnBanach
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Paper.Ch3.HelmholtzHodge
import Mathlib.Tactic

/-!
# Chapter 3.3 — BEA Link, Non-Existence of Scalar Potential, and Closed-Loop Work (Section 2B)
-/

namespace Paper.Ch3

open Matrix
open Paper.Shared hiding sgdStep staleErr sgdComm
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

private lemma clm_eq_of_clmToMatrix_eq {p : ℕ}
    {T₁ T₂ : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)}
    (h : clmToMatrix T₁ = clmToMatrix T₂) : T₁ = T₂ :=
  ContinuousLinearMap.ext fun v => by
    rw [euclid_eq_sum_stdBasis v, map_sum, map_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hk : T₁ (stdBasis p k) = T₂ (stdBasis p k) := by
      ext j
      exact congrArg (fun M => M j k) h
    rw [map_smul, map_smul, hk]

private lemma skewPart_eq_zero_of_isSymmCLM {p : ℕ}
    {J : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)} (hJ : IsSymmCLM J) :
    skewPart (clmToMatrix J) = 0 := by
  have hT := clmToMatrix_transpose_of_isSymm hJ
  ext i j
  have hij := congrArg (fun M => M i j) hT
  simp only [skewPart, Matrix.smul_apply, Matrix.sub_apply, Matrix.transpose_apply,
    Matrix.zero_apply, smul_eq_mul] at hij ⊢
  linarith

/-- **General `C³` Non-Existence of Any Scalar Potential When `[H₂(θ₀), H₁(θ₀)] ≠ 0`**:
For any `C³` batch losses `L₁, L₂` on a neighborhood `s ∈ 𝓝 θ₀` with `η ≠ 0` and
`H₂(θ₀) ∘ H₁(θ₀) ≠ H₁(θ₀) ∘ H₂(θ₀)`, Schwarz symmetry of second Fréchet derivatives rules out
the existence of ANY scalar potential `Φ` on `s` whose negative (or positive) Fréchet gradient
equals `beaModField21`, `modField21`, or `modFieldCurl`. -/
theorem no_scalar_potential_of_noncommuting_hessians_c3
    {p : ℕ} {η : ℝ} (hη : η ≠ 0)
    {L₁ L₂ : EuclideanSpace ℝ (Fin p) → ℝ}
    {g₁ g₂ : EuclideanSpace ℝ (Fin p) → EuclideanSpace ℝ (Fin p)}
    {H₁ H₂ : EuclideanSpace ℝ (Fin p) →
      (EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))}
    {DH₁ DH₂ : EuclideanSpace ℝ (Fin p) →L[ℝ]
      (EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))}
    {s : Set (EuclideanSpace ℝ (Fin p))} {θ₀ : EuclideanSpace ℝ (Fin p)}
    (hs : s ∈ 𝓝 θ₀)
    (hL₁ : ∀ θ ∈ s, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ)
    (hL₂ : ∀ θ ∈ s, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ)
    (hg₁ : ∀ θ ∈ s, HasFDerivAt g₁ (H₁ θ) θ)
    (hg₂ : ∀ θ ∈ s, HasFDerivAt g₂ (H₂ θ) θ)
    (hH₁ : HasFDerivAt H₁ DH₁ θ₀) (hH₂ : HasFDerivAt H₂ DH₂ θ₀)
    (hnoncomm : (H₂ θ₀).comp (H₁ θ₀) ≠ (H₁ θ₀).comp (H₂ θ₀)) :
    let Hlin₁ := fun θ => (H₁ θ).toLinearMap
    let Hlin₂ := fun θ => (H₂ θ).toLinearMap
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ ∈ s, HasFDerivAt Φ (-innerSL ℝ (beaModField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ ∈ s, HasFDerivAt Φ (-innerSL ℝ (modField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ ∈ s, HasFDerivAt Φ (innerSL ℝ (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) := by
  intro Hlin₁ Hlin₂
  let Ep := EuclideanSpace ℝ (Fin p)
  let t : Set Ep := interior s
  have ht_open : IsOpen t := isOpen_interior
  have hθ₀_t : θ₀ ∈ t := mem_interior_iff_mem_nhds.mpr hs
  obtain ⟨⟨_, J_sym, J_curl, hFsym, hFcurl, hFbea, hJsym_T, hskew_bea, _, _, _⟩, _, _⟩ :=
    theorem_3_2_helmholtz_hodge_and_magnus_drift η hs hL₁ hL₂ hg₁ hg₂ hH₁ hH₂
      (fun _ : Fin 0 => (0 : Fin 1)) (fun _ : Fin 1 => (0 : ℝ))
      (fun _ : Fin 1 => (0 : ℝ →ₗ[ℝ] ℝ)) (0 : ℝ)
  have hskew_ne :
      ((1 / 2 : ℝ) * η) •
        (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) -
          clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) ≠ 0 := by
    intro hzero
    have hc : (1 / 2 : ℝ) * η ≠ 0 := mul_ne_zero (by norm_num) hη
    rcases smul_eq_zero.mp hzero with hsc | hmat
    · exact hc hsc
    · have hmul_eq : clmToMatrix ((H₂ θ₀).comp (H₁ θ₀)) = clmToMatrix ((H₁ θ₀).comp (H₂ θ₀)) := by
        rw [clmToMatrix_comp, clmToMatrix_comp]
        exact sub_eq_zero.mp hmat
      exact hnoncomm (clm_eq_of_clmToMatrix_eq hmul_eq)
  have hskew_curl :
      skewPart (clmToMatrix J_curl) =
        ((1 / 2 : ℝ) * η) •
          (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) -
            clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) := by
    have hlin : skewPart (clmToMatrix (J_sym + J_curl)) =
        skewPart (clmToMatrix J_sym) + skewPart (clmToMatrix J_curl) := by
      ext i j; simp [skewPart, clmToMatrix]; ring
    have hsym0 : skewPart (clmToMatrix J_sym) = 0 := by
      ext i j
      have hij := congrArg (fun M => M i j) hJsym_T
      simp only [skewPart, Matrix.smul_apply, Matrix.sub_apply, Matrix.transpose_apply,
        Matrix.zero_apply, smul_eq_mul] at hij ⊢
      linarith
    rw [hlin, hsym0, zero_add] at hskew_bea
    exact hskew_bea
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨Φ, hΦ⟩
    have hΨ : ∀ θ ∈ t, HasFDerivAt (fun x => -Φ x)
        (innerSL ℝ (beaModField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ := fun θ hθ => by
      refine ((hΦ θ (interior_subset hθ)).fun_neg).congr_fderiv ?_
      ext w; simp
    have hsym := isSymmCLM_of_grad_on_open ht_open hθ₀_t hΨ
      (H := fun _ => J_sym + J_curl) hFbea
    exact hskew_ne (hskew_bea.symm.trans (skewPart_eq_zero_of_isSymmCLM hsym))
  · rintro ⟨Φ, hΦ⟩
    have hg₁_t : ∀ θ ∈ t, HasFDerivAt g₁ (H₁ θ) θ := fun θ hθ => hg₁ θ (interior_subset hθ)
    have hg₂_t : ∀ θ ∈ t, HasFDerivAt g₂ (H₂ θ) θ := fun θ hθ => hg₂ θ (interior_subset hθ)
    have hL₁_t : ∀ θ ∈ t, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ :=
      fun θ hθ => hL₁ θ (interior_subset hθ)
    have hL₂_t : ∀ θ ∈ t, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ :=
      fun θ hθ => hL₂ θ (interior_subset hθ)
    have hSym₁ : ∀ θ ∈ t, IsSymmCLM (H₁ θ) :=
      fun θ hθ => isSymmCLM_of_grad_on_open ht_open hθ hL₁_t (hg₁_t θ hθ)
    have hSym₂ : ∀ θ ∈ t, IsSymmCLM (H₂ θ) :=
      fun θ hθ => isSymmCLM_of_grad_on_open ht_open hθ hL₂_t (hg₂_t θ hθ)
    have hpot_diff : ∀ θ ∈ t, HasFDerivAt
        (fun x => symZeroPotential η L₁ L₂ g₁ g₂ x - beaSymZeroPotential η L₁ L₂ g₁ g₂ x)
        (innerSL ℝ (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ -
          modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ)) θ := by
      have hp := hasFDerivAt_symZeroPotential η hL₁_t hL₂_t hg₁_t hg₂_t hSym₁ hSym₂
      intro θ hθ
      refine ((hp.1 θ hθ).fun_sub (hp.2 θ hθ)).congr_fderiv ?_
      ext w
      dsimp only [Hlin₁, Hlin₂]
      simp only [_root_.sub_apply, _root_.neg_apply, innerSL_apply_apply, inner_sub_left]
      ring
    let Bil : (Ep →L[ℝ] Ep) →L[ℝ] Ep →L[ℝ] Ep := ContinuousLinearMap.id ℝ (Ep →L[ℝ] Ep)
    have d11 := Bil.hasFDerivAt_of_bilinear hH₁ (hg₁_t θ₀ hθ₀_t)
    have d22 := Bil.hasFDerivAt_of_bilinear hH₂ (hg₂_t θ₀ hθ₀_t)
    have d21 := Bil.hasFDerivAt_of_bilinear hH₂ (hg₁_t θ₀ hθ₀_t)
    have d12 := Bil.hasFDerivAt_of_bilinear hH₁ (hg₂_t θ₀ hθ₀_t)
    let J_modSym : Ep →L[ℝ] Ep := -(H₁ θ₀ + H₂ θ₀) + ((1 / 2 : ℝ) * η) •
      ((Bil.precompR Ep (H₁ θ₀) (H₁ θ₀) + Bil.precompL Ep DH₁ (g₁ θ₀)) +
       (Bil.precompR Ep (H₂ θ₀) (H₂ θ₀) + Bil.precompL Ep DH₂ (g₂ θ₀)) +
       (Bil.precompR Ep (H₂ θ₀) (H₁ θ₀) + Bil.precompL Ep DH₂ (g₁ θ₀)) +
       (Bil.precompR Ep (H₁ θ₀) (H₂ θ₀) + Bil.precompL Ep DH₁ (g₂ θ₀)))
    have hFmodSym : HasFDerivAt (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) J_modSym θ₀ := by
      refine ((((hg₁_t θ₀ hθ₀_t).fun_add (hg₂_t θ₀ hθ₀_t)).fun_neg).fun_add
        ((((d11.fun_add d22).fun_add d21).fun_add d12).const_smul
          ((1 / 2 : ℝ) * η))).congr_fderiv ?_
      ext u; rfl
    have hJdiff_sym : IsSymmCLM (J_sym - J_modSym) :=
      isSymmCLM_of_grad_on_open ht_open hθ₀_t hpot_diff
        (H := fun _ => J_sym - J_modSym) (hFsym.fun_sub hFmodSym)
    have hFmod21 : HasFDerivAt (modField21 η g₁ g₂ Hlin₁ Hlin₂) (J_modSym + J_curl) θ₀ := by
      have heq : modField21 η g₁ g₂ Hlin₁ Hlin₂ =
          fun θ => modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := by
        ext θ i
        have h : modField21 η g₁ g₂ Hlin₁ Hlin₂ θ =
            modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := by
          unfold modField21 modFieldSymZero modFieldCurl; module
        rw [h]
      rw [heq]
      exact hFmodSym.fun_add hFcurl
    have hΨ : ∀ θ ∈ t, HasFDerivAt (fun x => -Φ x)
        (innerSL ℝ (modField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ := fun θ hθ => by
      refine ((hΦ θ (interior_subset hθ)).fun_neg).congr_fderiv ?_
      ext w; simp
    have hsym21 := isSymmCLM_of_grad_on_open ht_open hθ₀_t hΨ
      (H := fun _ => J_modSym + J_curl) hFmod21
    have hsum_sym : IsSymmCLM ((J_sym - J_modSym) + (J_modSym + J_curl)) := fun u v => by
      have h1 := hJdiff_sym u v
      have h2 := hsym21 u v
      change inner ℝ ((J_sym - J_modSym) u + (J_modSym + J_curl) u) v =
        inner ℝ u ((J_sym - J_modSym) v + (J_modSym + J_curl) v)
      rw [inner_add_left, inner_add_right, h1, h2]
    have hsum_eq : (J_sym - J_modSym) + (J_modSym + J_curl) = J_sym + J_curl := by
      ext u; simp; abel
    rw [hsum_eq] at hsum_sym
    exact hskew_ne (hskew_bea.symm.trans (skewPart_eq_zero_of_isSymmCLM hsum_sym))
  · rintro ⟨Φ, hΦ⟩
    have hΦ_t : ∀ θ ∈ t, HasFDerivAt Φ
        (innerSL ℝ (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ)) θ :=
      fun θ hθ => hΦ θ (interior_subset hθ)
    have hsym := isSymmCLM_of_grad_on_open ht_open hθ₀_t hΦ_t
      (H := fun _ => J_curl) hFcurl
    exact hskew_ne (hskew_curl.symm.trans (skewPart_eq_zero_of_isSymmCLM hsym))

private lemma hasFDerivAt_quadratic_loss {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g₀ : E) (H : E →L[ℝ] E) (hH : IsSymmCLM H) (θ : E) :
    HasFDerivAt (fun x => inner ℝ g₀ x + (1 / 2 : ℝ) * inner ℝ (H x) x)
      (innerSL ℝ (g₀ + H θ)) θ := by
  have h1 : HasFDerivAt (fun x => inner ℝ g₀ x) (innerSL ℝ g₀) θ :=
    (innerSL ℝ g₀).hasFDerivAt
  have h2 := (HasFDerivAt.inner ℝ H.hasFDerivAt (hasFDerivAt_id θ)).const_mul (1 / 2 : ℝ)
  refine (h1.fun_add h2).congr_fderiv ?_
  ext w
  simp only [_root_.add_apply, _root_.smul_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.prod_apply, fderivInnerCLM_apply, ContinuousLinearMap.id_apply,
    innerSL_apply_apply, smul_eq_mul, inner_add_left, id_eq]
  rw [hH w θ, real_inner_comm w (H θ)]
  ring

/-- **Non-Existence of Any Scalar Potential for Quadratic Losses with Non-Commuting Hessians**:
For quadratic losses `g₁(θ) = g₁⁰ + H₁ θ` and `g₂(θ) = g₂⁰ + H₂ θ` on `EuclideanSpace ℝ (Fin p)`
with symmetric Hessians `H₁, H₂`, `η ≠ 0`, and `H₂ ∘ H₁ ≠ H₁ ∘ H₂`, there exists NO scalar
potential `Φ` satisfying `∀ θ, ∇Φ(θ) = -beaModField21(θ)`, `∀ θ, ∇Φ(θ) = -modField21(θ)`, or
`∀ θ, ∇Φ(θ) = modFieldCurl(θ)`. -/
theorem no_scalar_potential_of_noncommuting_hessians
    {p : ℕ} {η : ℝ} (hη : η ≠ 0)
    (g1_0 g2_0 : EuclideanSpace ℝ (Fin p))
    (H₁ H₂ : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))
    (hSym₁ : IsSymmCLM H₁) (hSym₂ : IsSymmCLM H₂)
    (hnoncomm : H₂.comp H₁ ≠ H₁.comp H₂) :
    let g₁ := fun θ => g1_0 + H₁ θ
    let g₂ := fun θ => g2_0 + H₂ θ
    let Hlin₁ := fun _ : EuclideanSpace ℝ (Fin p) => H₁.toLinearMap
    let Hlin₂ := fun _ : EuclideanSpace ℝ (Fin p) => H₂.toLinearMap
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ, HasFDerivAt Φ (-innerSL ℝ (beaModField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ, HasFDerivAt Φ (-innerSL ℝ (modField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ, HasFDerivAt Φ (innerSL ℝ (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) := by
  intro g₁ g₂ Hlin₁ Hlin₂
  let L₁ : EuclideanSpace ℝ (Fin p) → ℝ := fun x => inner ℝ g1_0 x + (1 / 2 : ℝ) * inner ℝ (H₁ x) x
  let L₂ : EuclideanSpace ℝ (Fin p) → ℝ := fun x => inner ℝ g2_0 x + (1 / 2 : ℝ) * inner ℝ (H₂ x) x
  have hc3 := no_scalar_potential_of_noncommuting_hessians_c3 (p := p) hη
    (L₁ := L₁) (L₂ := L₂) (g₁ := g₁) (g₂ := g₂)
    (H₁ := fun _ => H₁) (H₂ := fun _ => H₂)
    (DH₁ := 0) (DH₂ := 0) (s := Set.univ) (θ₀ := 0)
    Filter.univ_mem
    (fun θ _ => hasFDerivAt_quadratic_loss g1_0 H₁ hSym₁ θ)
    (fun θ _ => hasFDerivAt_quadratic_loss g2_0 H₂ hSym₂ θ)
    (fun θ _ => (H₁.hasFDerivAt (x := θ)).const_add g1_0)
    (fun θ _ => (H₂.hasFDerivAt (x := θ)).const_add g2_0)
    (hasFDerivAt_const H₁ 0) (hasFDerivAt_const H₂ 0)
    hnoncomm
  exact ⟨fun ⟨Φ, hΦ⟩ => hc3.1 ⟨Φ, fun θ _ => hΦ θ⟩,
    fun ⟨Φ, hΦ⟩ => hc3.2.1 ⟨Φ, fun θ _ => hΦ θ⟩,
    fun ⟨Φ, hΦ⟩ => hc3.2.2 ⟨Φ, fun θ _ => hΦ θ⟩⟩

/-- Oriented line-integral work of vector field `F` along straight segment `[a, b]`. -/
def segWork {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (a b : E) : ℝ :=
  ∫ t in (0 : ℝ)..1, inner ℝ (F (a + t • (b - a))) (b - a)

/-- Closed-loop circulation around rectangle `θ₀ → θ₀ + u → θ₀ + u + v → θ₀ + v → θ₀`. -/
def rectLoopWork {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (θ₀ u v : E) : ℝ :=
  segWork F θ₀ (θ₀ + u) +
    segWork F (θ₀ + u) (θ₀ + u + v) +
    segWork F (θ₀ + u + v) (θ₀ + v) +
    segWork F (θ₀ + v) θ₀

private lemma segWork_eq_sub_of_isNegGradOn {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {F : E → E} {Φ : E → ℝ} {U : Set E} {a b : E}
    (hpot : IsNegGradOn F Φ U)
    (hseg : ∀ t ∈ Set.Icc (0 : ℝ) 1, a + t • (b - a) ∈ U)
    (hcont : ContinuousOn (fun t : ℝ => inner ℝ (F (a + t • (b - a))) (b - a)) (Set.Icc 0 1)) :
    segWork F a b = Φ a - Φ b := by
  have hderiv : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => -Φ (a + s • (b - a)))
        (inner ℝ (F (a + t • (b - a))) (b - a)) t := by
    intro t ht
    rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
    have hγ : HasDerivAt (fun s : ℝ => a + s • (b - a)) (b - a) t := by
      simpa using ((hasDerivAt_id t).smul_const (b - a)).const_add a
    have hΦ := hpot (a + t • (b - a)) (hseg t ht)
    exact ((hΦ.comp_hasDerivAt t hγ).fun_neg).congr_deriv (by simp [innerSL_apply_apply])
  have hint := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
    (hcont.intervalIntegrable_of_Icc (by norm_num))
  simpa [segWork, sub_eq_add_neg, add_comm] using hint

private lemma rectLoopWork_eq_zero_of_global_negGrad {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {F : E → E} {Φ : E → ℝ}
    (hpot : IsNegGradOn F Φ Set.univ) (hcont : Continuous F) (θ₀ u v : E) :
    rectLoopWork F θ₀ u v = 0 := by
  have hseg : ∀ a b : E, segWork F a b = Φ a - Φ b := fun a b =>
    segWork_eq_sub_of_isNegGradOn hpot (fun _ _ => trivial)
      (((hcont.comp (continuous_const.add (continuous_id.smul continuous_const))).inner
        continuous_const).continuousOn)
  unfold rectLoopWork
  rw [hseg, hseg, hseg, hseg]
  ring

private lemma segWork_affine {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (c₀ : E) (A : E →L[ℝ] E) (a b : E) :
    segWork (fun θ => c₀ + A θ) a b =
      inner ℝ (c₀ + A a) (b - a) + (1 / 2 : ℝ) * inner ℝ (A (b - a)) (b - a) := by
  let α : ℝ := inner ℝ (c₀ + A a) (b - a)
  let β : ℝ := inner ℝ (A (b - a)) (b - a)
  have hfn : (fun t : ℝ => inner ℝ ((c₀ + A (a + t • (b - a)))) (b - a)) =
      fun t : ℝ => α + β * t := by
    ext t
    dsimp only [α, β]
    rw [map_add, map_smul, ← add_assoc, inner_add_left, real_inner_smul_left]
    ring
  unfold segWork
  rw [hfn]
  have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => α * s + (1 / 2 : ℝ) * β * s ^ 2) (α + β * t) t := fun t _ => by
    refine (((hasDerivAt_id t).const_mul α).add
      ((hasDerivAt_pow 2 t).const_mul ((1 / 2 : ℝ) * β))).congr_deriv ?_
    ring
  have hc : Continuous (fun t : ℝ => α + β * t) :=
    continuous_const.add (continuous_const.mul continuous_id)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hc.intervalIntegrable 0 1)]
  ring

/-- **Exact Closed-Rectangle Loop Circulation (`SymZero = 0` vs. Non-Zero Curl)**:
For quadratic batch gradients `g₁(θ) = g₁⁰ + H₁ θ` and `g₂(θ) = g₂⁰ + H₂ θ` with symmetric
Hessians `H₁, H₂`:
1. Both conservative `SymZero` vector fields (`modFieldSymZero` and `beaModFieldSymZero`) have
   **exact zero circulation** around EVERY closed rectangle `(θ₀, u, v)`.
2. The full modified vector fields `beaModField21` and `modField21` (and `modFieldCurl`) have
   exact closed-rectangle circulation `η * ⟪v, (H₂ H₁ - H₁ H₂) u⟫`.
3. Whenever `η ≠ 0` and `H₂ ∘ H₁ ≠ H₁ ∘ H₂`, there exist directions `(u, v)` with strictly
   non-zero closed-loop circulation around every basepoint `θ₀`. -/
theorem rectLoopWork_symZero_zero_and_curl_nonzero
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) (g1_0 g2_0 : E) (H₁ H₂ : E →L[ℝ] E)
    (hSym₁ : IsSymmCLM H₁) (hSym₂ : IsSymmCLM H₂) :
    let g₁ := fun θ => g1_0 + H₁ θ
    let g₂ := fun θ => g2_0 + H₂ θ
    let Hlin₁ := fun _ : E => H₁.toLinearMap
    let Hlin₂ := fun _ : E => H₂.toLinearMap
    (∀ θ₀ u v : E,
      rectLoopWork (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u))) ∧
    (η ≠ 0 → H₂.comp H₁ ≠ H₁.comp H₂ →
      ∀ θ₀ : E, ∃ u v : E,
        rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v ≠ 0 ∧
        rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v ≠ 0) := by
  intro g₁ g₂ Hlin₁ Hlin₂
  let L₁ : E → ℝ := fun x => inner ℝ g1_0 x + (1 / 2 : ℝ) * inner ℝ (H₁ x) x
  let L₂ : E → ℝ := fun x => inner ℝ g2_0 x + (1 / 2 : ℝ) * inner ℝ (H₂ x) x
  have hpot := hasFDerivAt_symZeroPotential η (s := Set.univ)
    (fun θ _ => hasFDerivAt_quadratic_loss g1_0 H₁ hSym₁ θ)
    (fun θ _ => hasFDerivAt_quadratic_loss g2_0 H₂ hSym₂ θ)
    (fun θ _ => (H₁.hasFDerivAt (x := θ)).const_add g1_0)
    (fun θ _ => (H₂.hasFDerivAt (x := θ)).const_add g2_0)
    (fun _ _ => hSym₁) (fun _ _ => hSym₂)
  have hg₁_cont : Continuous g₁ := continuous_const.add H₁.continuous
  have hg₂_cont : Continuous g₂ := continuous_const.add H₂.continuous
  have hmodSym_cont : Continuous (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) := by
    unfold modFieldSymZero
    exact (hg₁_cont.add hg₂_cont).neg.add
      (((((H₁.continuous.comp hg₁_cont).add (H₂.continuous.comp hg₂_cont)).add
        (H₂.continuous.comp hg₁_cont)).add (H₁.continuous.comp hg₂_cont)).const_smul _)
  have hbeaSym_cont : Continuous (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) := by
    unfold beaModFieldSymZero
    exact (hg₁_cont.add hg₂_cont).neg.sub
      (((H₁.continuous.comp hg₁_cont).add (H₂.continuous.comp hg₂_cont)).const_smul _)
  let c₀ : E := ((1 / 2 : ℝ) * η) • (H₂ g1_0 - H₁ g2_0)
  let A : E →L[ℝ] E := ((1 / 2 : ℝ) * η) • (H₂.comp H₁ - H₁.comp H₂)
  have hcurl_aff : modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ = fun θ => c₀ + A θ := by
    ext θ
    dsimp only [modFieldCurl, g₁, g₂, Hlin₁, Hlin₂, c₀, A]
    simp only [ContinuousLinearMap.coe_coe, _root_.smul_apply, _root_.sub_apply,
      ContinuousLinearMap.comp_apply, map_add]
    module
  have hcurl_cont : Continuous (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) := by
    rw [hcurl_aff]; exact continuous_const.add A.continuous
  have hloop_all : ∀ θ₀ u v : E,
      rectLoopWork (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
    intro θ₀ u v
    have hs0 := rectLoopWork_eq_zero_of_global_negGrad hpot.1 hmodSym_cont θ₀ u v
    have hb0 := rectLoopWork_eq_zero_of_global_negGrad hpot.2 hbeaSym_cont θ₀ u v
    have hcurl_val : rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
      rw [hcurl_aff]
      unfold rectLoopWork
      rw [segWork_affine, segWork_affine, segWork_affine, segWork_affine]
      have hd1 : (θ₀ + u) - θ₀ = u := by abel
      have hd2 : (θ₀ + u + v) - (θ₀ + u) = v := by abel
      have hd3 : (θ₀ + v) - (θ₀ + u + v) = -u := by abel
      have hd4 : θ₀ - (θ₀ + v) = -v := by abel
      rw [hd1, hd2, hd3, hd4]
      simp only [map_add, map_neg, inner_add_left, inner_neg_left, inner_neg_right]
      have hskew : inner ℝ (A u) v - inner ℝ (A v) u =
          η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
        dsimp only [A]
        simp only [_root_.smul_apply, _root_.sub_apply, ContinuousLinearMap.comp_apply,
          real_inner_smul_left, inner_sub_left]
        rw [hSym₂ (H₁ v) u, hSym₁ v (H₂ u), hSym₁ (H₂ v) u, hSym₂ v (H₁ u),
          inner_sub_right, real_inner_comm v (H₂ (H₁ u)), real_inner_comm v (H₁ (H₂ u))]
        ring
      linarith
    have hadd_loop : ∀ (Fs : E → E), Continuous Fs →
        rectLoopWork (fun θ => Fs θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ) θ₀ u v =
          rectLoopWork Fs θ₀ u v + rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v := by
      intro Fs hFs
      have hseg_add : ∀ a b : E,
          segWork (fun θ => Fs θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ) a b =
            segWork Fs a b + segWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) a b := fun a b => by
        unfold segWork
        simp_rw [inner_add_left]
        exact intervalIntegral.integral_add
          (((hFs.comp (continuous_const.add (continuous_id.smul continuous_const))).inner
            continuous_const).intervalIntegrable 0 1)
          (((hcurl_cont.comp (continuous_const.add (continuous_id.smul continuous_const))).inner
            continuous_const).intervalIntegrable 0 1)
      unfold rectLoopWork
      rw [hseg_add, hseg_add, hseg_add, hseg_add]
      ring
    have hbea_eq : beaModField21 η g₁ g₂ Hlin₁ Hlin₂ =
        fun θ => beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ +
          modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := rfl
    have hmod_eq : modField21 η g₁ g₂ Hlin₁ Hlin₂ =
        fun θ => modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ +
          modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := by
      ext θ; unfold modField21 modFieldSymZero modFieldCurl; module
    have hbea_val : rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
      rw [hbea_eq, hadd_loop _ hbeaSym_cont, hb0, zero_add, hcurl_val]
    have hmod_val : rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
      rw [hmod_eq, hadd_loop _ hmodSym_cont, hs0, zero_add, hcurl_val]
    exact ⟨hs0, hb0, hcurl_val, hbea_val, hmod_val⟩
  refine ⟨hloop_all, fun hη hnoncomm θ₀ => ?_⟩
  have hex : ∃ u : E, H₂ (H₁ u) - H₁ (H₂ u) ≠ 0 := by
    by_contra hnot
    push Not at hnot
    apply hnoncomm
    ext u
    exact sub_eq_zero.mp (hnot u)
  obtain ⟨u, hu⟩ := hex
  let v : E := H₂ (H₁ u) - H₁ (H₂ u)
  have hpos : 0 < inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
    change 0 < inner ℝ v v
    rw [real_inner_self_eq_norm_sq]
    exact sq_pos_of_pos (norm_pos_iff.mpr hu)
  have hprod_ne : η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ≠ 0 :=
    mul_ne_zero hη hpos.ne'
  refine ⟨u, v, ?_, ?_⟩
  · rw [(hloop_all θ₀ u v).2.2.2.1]; exact hprod_ne
  · rw [(hloop_all θ₀ u v).2.2.2.2]; exact hprod_ne

end
end
end Paper.Ch3
