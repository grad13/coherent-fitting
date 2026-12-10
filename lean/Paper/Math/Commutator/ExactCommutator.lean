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
import Mathlib.Tactic

/-!
# Chapter 3.1 — Exact Finite-Step SGD Commutator & Multistage Projection Hierarchy (Section 1)
-/

namespace Paper.Ch3

open Matrix
open Paper.Vanilla hiding sgdStep staleErr sgdComm
open scoped BigOperators InnerProductSpace Topology

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Exact Finite-Step SGD Commutator & Multistage Projection Hierarchy (Theorem 3.1) -/

/-- Single finite-step SGD update `T_b(θ) = θ - η g(b, θ)`. -/
def sgdStep {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η : ℝ) (b : B) (θ : E) : E :=
  θ - η • g b θ

/-- One-step gradient staleness error `Δ_stale(b, θ_s, θ_t) = g(b, θ_s) - g(b, θ_t)`. -/
def staleErr {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (b : B) (θ_s θ_t : E) : E :=
  g b θ_s - g b θ_t

/-- Exact two-step finite SGD commutator `[T_{b₁}, T_{b₂}](θ) = T_{b₂}(T_{b₁} θ) - T_{b₁}(T_{b₂} θ)`. -/
def sgdComm {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η : ℝ) (b₁ b₂ : B) (θ : E) : E :=
  sgdStep g η b₂ (sgdStep g η b₁ θ) - sgdStep g η b₁ (sgdStep g η b₂ θ)

lemma starProjection_eq_self_of_mem {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {U : Submodule ℝ E} {v : E} (hv : v ∈ U) :
    U.starProjection v = v := by
  have hmem : v - U.starProjection v ∈ U := U.sub_mem hv (U.starProjection_apply_mem v)
  have horth : inner ℝ (v - U.starProjection v) (v - U.starProjection v) = 0 :=
    U.starProjection_inner_eq_zero v (v - U.starProjection v) hmem
  have hnorm : ‖v - U.starProjection v‖ ^ 2 = 0 := by
    simpa [real_inner_self_eq_norm_sq] using horth
  exact (sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hnorm))).symm

private lemma norm_sq_proj_le {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] (U : Submodule ℝ E) (v : E) :
    ‖U.starProjection v‖ ^ 2 ≤ ‖v‖ ^ 2 := by
  have h := subspace_pythagoras U v
  nlinarith [sq_nonneg ‖v - U.starProjection v‖]

private lemma norm_sq_proj_mono {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] {U₀ U₁ : Submodule ℝ E} (hle : U₀ ≤ U₁) (v : E) :
    ‖U₀.starProjection v‖ ^ 2 ≤ ‖U₁.starProjection v‖ ^ 2 := by
  have hproj : U₀.starProjection (U₁.starProjection v) = U₀.starProjection v := by
    let w := v - U₁.starProjection v
    have h0 : U₀.starProjection w = 0 := by
      have hmem := U₀.starProjection_apply_mem w
      have h1 : inner ℝ (U₀.starProjection w) w = 0 := by
        rw [real_inner_comm]
        exact U₁.starProjection_inner_eq_zero v (U₀.starProjection w) (hle hmem)
      have h2 : inner ℝ (U₀.starProjection w) (w - U₀.starProjection w) = 0 := by
        rw [real_inner_comm]
        exact U₀.starProjection_inner_eq_zero w (U₀.starProjection w) hmem
      have hself : inner ℝ (U₀.starProjection w) (U₀.starProjection w) = 0 := by
        have hid : inner ℝ (U₀.starProjection w) (U₀.starProjection w) =
            inner ℝ (U₀.starProjection w) w -
              inner ℝ (U₀.starProjection w) (w - U₀.starProjection w) := by
          rw [← inner_sub_right]; simp
        rw [hid, h1, h2, sub_zero]
      exact norm_eq_zero.mp (sq_eq_zero_iff.mp (by simpa [real_inner_self_eq_norm_sq] using hself))
    have hsub : U₀.starProjection v - U₀.starProjection (U₁.starProjection v) = 0 := by
      rw [← map_sub]; exact h0
    exact (sub_eq_zero.mp hsub).symm
  rw [← hproj]
  exact norm_sq_proj_le U₀ (U₁.starProjection v)

lemma norm_sq_proj_lt_of_not_mem {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {U : Submodule ℝ E} {v : E} (hv : v ∉ U) :
    ‖U.starProjection v‖ ^ 2 < ‖v‖ ^ 2 := by
  have hpyth := subspace_pythagoras U v
  have hne : v - U.starProjection v ≠ 0 := by
    intro h0
    exact hv ((sub_eq_zero.mp h0) ▸ U.starProjection_apply_mem v)
  have hpos : 0 < ‖v - U.starProjection v‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hne)
  linarith

/-- **Theorem 3.1 (Exact Finite-Step SGD Commutator Identity & Multistage Projection Hierarchy)**:
1. Activation-independent exact identity:
   `C = η • (Δ_stale(b₂, θ, T_{b₁} θ) - Δ_stale(b₁, θ, T_{b₂} θ)) = (-η) • (Δ₁₂ - Δ₂₁)`.
2. Identical-batch negative control (`b₁ = b₂ ⇒ C = 0`) and zero-staleness commutativity.
3. For any nested subspaces `U₀ ≤ U₁`, `‖P_{U₀}(C)‖² ≤ ‖P_{U₁}(C)‖² ≤ ‖C‖²`, with exact norm
   preservation (zero leakage into `U₀ᗮ`) whenever `C ∈ U₀`. -/
theorem theorem_3_1_exact_sgd_commutator_and_projection_hierarchy
    {E B : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (g : B → E → E) (η : ℝ) (b₁ b₂ : B) (θ : E)
    {U₀ U₁ : Submodule ℝ E} (hle : U₀ ≤ U₁) :
    let C := sgdComm g η b₁ b₂ θ
    let Δ₁₂ := g b₂ (sgdStep g η b₁ θ) - g b₂ θ
    let Δ₂₁ := g b₁ (sgdStep g η b₂ θ) - g b₁ θ
    C = η • (staleErr g b₂ θ (sgdStep g η b₁ θ) - staleErr g b₁ θ (sgdStep g η b₂ θ)) ∧
    C = (-η) • (Δ₁₂ - Δ₂₁) ∧
    (b₁ = b₂ → C = 0) ∧
    (staleErr g b₂ θ (sgdStep g η b₁ θ) = 0 ∧ staleErr g b₁ θ (sgdStep g η b₂ θ) = 0 →
      sgdStep g η b₂ (sgdStep g η b₁ θ) = sgdStep g η b₁ (sgdStep g η b₂ θ)) ∧
    (‖U₀.starProjection C‖ ^ 2 ≤ ‖U₁.starProjection C‖ ^ 2 ∧
      ‖U₁.starProjection C‖ ^ 2 ≤ ‖C‖ ^ 2) ∧
    (C ∈ U₀ → ‖U₀.starProjection C‖ ^ 2 = ‖C‖ ^ 2) := by
  intro C Δ₁₂ Δ₂₁
  have hid1 : C = η • (staleErr g b₂ θ (sgdStep g η b₁ θ) - staleErr g b₁ θ (sgdStep g η b₂ θ)) := by
    simp only [C, sgdComm, sgdStep, staleErr]
    module
  have hid2 : C = (-η) • (Δ₁₂ - Δ₂₁) := by
    simp only [C, Δ₁₂, Δ₂₁, sgdComm, sgdStep]
    module
  refine ⟨hid1, hid2, ?_, ?_, ⟨norm_sq_proj_mono hle C, norm_sq_proj_le U₁ C⟩, ?_⟩
  · intro heq; subst heq; simp [C, sgdComm]
  · rintro ⟨h2, h1⟩
    have hC0 : C = 0 := by rw [hid1, h2, h1, sub_self, smul_zero]
    exact sub_eq_zero.mp hC0
  · intro hmem
    rw [starProjection_eq_self_of_mem hmem]

end
end
end Paper.Ch3
