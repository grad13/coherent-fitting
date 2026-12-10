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
public import Paper.Math.Commutator.CalculusWitnesses
public import Paper.Math.Commutator.DichotomySetup
import Mathlib.Tactic

/-!
# Chapter 3.5 — Three-Way Commutativity Dichotomy & Commutator Staircase (Section 3)
-/

namespace Paper.Ch3

open Matrix
open Paper.Vanilla hiding sgdStep staleErr sgdComm
open scoped BigOperators InnerProductSpace Topology

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma regime3_interference (σ slope : ℝ → ℝ)
    (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1)
    (hσ_pos : ∀ z, 0 < z → 0 < σ z)
    (hs_bounds : ∀ z, 0 < z → 0 < slope z ∧ slope z ≤ 1)
    (η a x₀ x₁ : ℝ) (hη : 0 < η) (ha : 0 < a) (hx₁ : x₁ ≠ 0) (hdom : x₁ ^ 2 ≤ x₀ ^ 2) :
    let B₁ := microBatch₁ x₀ x₁ 1
    let B₂ := microBatch₂ x₀ x₁ 1
    let θ := symZeroInit a
    0 < inner ℝ (batchGrad σ slope B₁ θ) (batchGrad σ slope B₂ θ) ∧
    mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 0 = 0 ∧
    mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 1 ≠ 0 ∧
    sgdComm (batchGrad σ slope) η B₁ B₂ θ ≠ 0 := by
  intro B₁ B₂ θ
  have hg_eval : ∀ v : ℝ,
      let Bv := [⟨![x₀, v], fun _ => (1 : ℝ), fun _ => 1⟩]
      mlpW0 (batchGrad σ slope Bv θ) 0 0 = -(1 / 2) * a * x₀ ∧
      mlpW0 (batchGrad σ slope Bv θ) 0 1 = -(1 / 2) * a * v ∧
      mlpb0 (batchGrad σ slope Bv θ) 0 = -(1 / 2) * a ∧
      mlpW1 (batchGrad σ slope Bv θ) 0 0 = 0 ∧
      mlpb1 (batchGrad σ slope Bv θ) 0 = -(1 / 2) := fun v => by
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [mlpW0, mlpb0, mlpW1, mlpb1, batchGrad, sampleGrad, mkMLP2, θ, symZeroInit,
        hσ0, hs0, sigmoid_zero] <;> ring
  have h1 : mlpW0 (batchGrad σ slope B₁ θ) 0 0 = -(1 / 2) * a * x₀ ∧
      mlpW0 (batchGrad σ slope B₁ θ) 0 1 = -(1 / 2) * a * x₁ ∧
      mlpb0 (batchGrad σ slope B₁ θ) 0 = -(1 / 2) * a ∧
      mlpW1 (batchGrad σ slope B₁ θ) 0 0 = 0 ∧
      mlpb1 (batchGrad σ slope B₁ θ) 0 = -(1 / 2) := hg_eval x₁
  have h2 : mlpW0 (batchGrad σ slope B₂ θ) 0 0 = -(1 / 2) * a * x₀ ∧
      mlpW0 (batchGrad σ slope B₂ θ) 0 1 = -(1 / 2) * a * (-x₁) ∧
      mlpb0 (batchGrad σ slope B₂ θ) 0 = -(1 / 2) * a ∧
      mlpW1 (batchGrad σ slope B₂ θ) 0 0 = 0 ∧
      mlpb1 (batchGrad σ slope B₂ θ) 0 = -(1 / 2) := hg_eval (-x₁)
  have hinner : inner ℝ (batchGrad σ slope B₁ θ) (batchGrad σ slope B₂ θ) =
      (1 / 4) * a ^ 2 * (x₀ ^ 2 - x₁ ^ 2) + (1 / 4) * a ^ 2 + (1 / 4) := by
    rw [PiLp.inner_apply]
    simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, Fin.sum_univ_one, Fin.sum_univ_two]
    change mlpW0 (batchGrad σ slope B₂ θ) 0 0 * mlpW0 (batchGrad σ slope B₁ θ) 0 0 +
      mlpW0 (batchGrad σ slope B₂ θ) 0 1 * mlpW0 (batchGrad σ slope B₁ θ) 0 1 +
      (mlpb0 (batchGrad σ slope B₂ θ) 0 * mlpb0 (batchGrad σ slope B₁ θ) 0 +
      (mlpW1 (batchGrad σ slope B₂ θ) 0 0 * mlpW1 (batchGrad σ slope B₁ θ) 0 0 +
      mlpb1 (batchGrad σ slope B₂ θ) 0 * mlpb1 (batchGrad σ slope B₁ θ) 0)) = _
    rw [h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2,
      h2.1, h2.2.1, h2.2.2.1, h2.2.2.2.1, h2.2.2.2.2]
    ring
  have hinner_pos : 0 < inner ℝ (batchGrad σ slope B₁ θ) (batchGrad σ slope B₂ θ) := by
    rw [hinner]; nlinarith
  let z0 : ℝ := (1 / 2) * η * a * (x₀ ^ 2 - x₁ ^ 2 + 1)
  have hz0_pos : 0 < z0 := by
    have : 0 < x₀ ^ 2 - x₁ ^ 2 + 1 := by linarith
    positivity
  let z1 : ℝ := a * σ z0 + (1 / 2) * η
  have hz1_pos : 0 < z1 := by
    have hsp := hσ_pos z0 hz0_pos
    positivity
  let δ0' : ℝ := a * (sigmoid z1 - 1) * slope z0
  have hstep1_B2 :
      mlpW0 (batchGrad σ slope B₂ (sgdStep (batchGrad σ slope) η B₁ θ)) 0 0 = δ0' * x₀ ∧
      mlpW0 (batchGrad σ slope B₂ (sgdStep (batchGrad σ slope) η B₁ θ)) 0 1 = δ0' * (-x₁) := by
    have hpre : (∑ k : Fin 2, mlpW0 (sgdStep (batchGrad σ slope) η B₁ θ) 0 k *
        (![x₀, -x₁] : Fin 2 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η B₁ θ) 0 = z0 := by
      simp only [Fin.sum_univ_two, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      have hθ00 : mlpW0 θ 0 0 = 0 := rfl
      have hθ01 : mlpW0 θ 0 1 = 0 := rfl
      have hθb0 : mlpb0 θ 0 = 0 := rfl
      rw [hθ00, hθ01, hθb0, h1.1, h1.2.1, h1.2.2.1]; simp only [z0]; ring
    have hW1_eq : mlpW1 (sgdStep (batchGrad σ slope) η B₁ θ) 0 0 = a := by
      simp only [sgdStep, mlpW1_sub, mlpW1_smul, h1.2.2.2.1]
      change a - η * 0 = a; ring
    have hb1_eq : mlpb1 (sgdStep (batchGrad σ slope) η B₁ θ) 0 = (1 / 2) * η := by
      simp only [sgdStep, mlpb1_sub, mlpb1_smul, h1.2.2.2.2]
      change 0 - η * -(1 / 2) = _; ring
    constructor
    · simp only [B₂, microBatch₂, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_zero, z1, δ0']
    · simp only [B₂, microBatch₂, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_one, Matrix.cons_val_zero, z1, δ0']
  have hstep2_B1 :
      mlpW0 (batchGrad σ slope B₁ (sgdStep (batchGrad σ slope) η B₂ θ)) 0 0 = δ0' * x₀ ∧
      mlpW0 (batchGrad σ slope B₁ (sgdStep (batchGrad σ slope) η B₂ θ)) 0 1 = δ0' * x₁ := by
    have hpre : (∑ k : Fin 2, mlpW0 (sgdStep (batchGrad σ slope) η B₂ θ) 0 k *
        (![x₀, x₁] : Fin 2 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η B₂ θ) 0 = z0 := by
      simp only [Fin.sum_univ_two, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      have hθ00 : mlpW0 θ 0 0 = 0 := rfl
      have hθ01 : mlpW0 θ 0 1 = 0 := rfl
      have hθb0 : mlpb0 θ 0 = 0 := rfl
      rw [hθ00, hθ01, hθb0, h2.1, h2.2.1, h2.2.2.1]; simp only [z0]; ring
    have hW1_eq : mlpW1 (sgdStep (batchGrad σ slope) η B₂ θ) 0 0 = a := by
      simp only [sgdStep, mlpW1_sub, mlpW1_smul, h2.2.2.2.1]
      change a - η * 0 = a; ring
    have hb1_eq : mlpb1 (sgdStep (batchGrad σ slope) η B₂ θ) 0 = (1 / 2) * η := by
      simp only [sgdStep, mlpb1_sub, mlpb1_smul, h2.2.2.2.2]
      change 0 - η * -(1 / 2) = _; ring
    constructor
    · simp only [B₁, microBatch₁, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_zero, z1, δ0']
    · simp only [B₁, microBatch₁, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_one, Matrix.cons_val_zero, z1, δ0']
  have hcomm_id := (theorem_3_1_exact_sgd_commutator_and_projection_hierarchy
    (batchGrad σ slope) η B₁ B₂ θ (le_refl (⊥ : Submodule ℝ (MLP2 2 1 1)))).1
  have hc00 : mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 0 = 0 := by
    rw [hcomm_id]
    simp only [staleErr, mlpW0_smul, mlpW0_sub]
    rw [h1.1, h2.1, hstep1_B2.1, hstep2_B1.1]; ring
  have hc01 : mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 1 =
      2 * η * x₁ * (δ0' + (1 / 2) * a) := by
    rw [hcomm_id]
    simp only [staleErr, mlpW0_smul, mlpW0_sub]
    rw [h1.2.1, h2.2.1, hstep1_B2.2, hstep2_B1.2]; ring
  have hdiff_pos : 0 < δ0' + (1 / 2) * a := by
    have hsig_gt : 1 / 2 < sigmoid z1 := sigmoid_gt_half_of_pos hz1_pos
    have hsig_lt : sigmoid z1 < 1 := sigmoid_lt_one z1
    have hsb := hs_bounds z0 hz0_pos
    have hneg : sigmoid z1 - 1 < 0 := by linarith
    have hge : -(1 / 2 : ℝ) < (sigmoid z1 - 1) * slope z0 := by nlinarith
    dsimp [δ0']
    nlinarith
  have hc01_ne : mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 1 ≠ 0 := by
    rw [hc01]
    have h1ne : 2 * η * x₁ ≠ 0 := mul_ne_zero (mul_ne_zero (by norm_num) hη.ne') hx₁
    exact mul_ne_zero h1ne hdiff_pos.ne'
  refine ⟨hinner_pos, hc00, hc01_ne, fun h0 => hc01_ne (by rw [h0]; rfl)⟩

private lemma stair_subspace_preserves (σ slope : ℝ → ℝ) (B : List (BCESample 3 1)) :
    (∀ θ ∈ stage0Subspace, batchGrad σ slope B θ ∈ stage0Subspace) ∧
    (∀ θ ∈ stage1Subspace, batchGrad σ slope B θ ∈ stage1Subspace) := by
  have hsample0 : ∀ s : BCESample 3 1, ∀ θ ∈ stage0Subspace, sampleGrad σ slope s θ ∈ stage0Subspace := by
    intro s θ hθ j
    have hpre : (∑ k : Fin 3, mlpW0 θ j k * s.x k) + mlpb0 θ j =
        (∑ k : Fin 3, mlpW0 θ 0 k * s.x k) + mlpb0 θ 0 := by
      rw [Finset.sum_congr rfl fun k _ => by rw [(hθ j).1 k], (hθ j).2.1]
    refine ⟨fun k => ?_, ?_, ?_⟩ <;>
      simp [sampleGrad, hpre, (hθ j).2.2]
  have hsample1 : ∀ s : BCESample 3 1, ∀ θ ∈ stage1Subspace, sampleGrad σ slope s θ ∈ stage1Subspace := by
    intro s θ hθ
    have hpre01 : (∑ k : Fin 3, mlpW0 θ 0 k * s.x k) + mlpb0 θ 0 =
        (∑ k : Fin 3, mlpW0 θ 1 k * s.x k) + mlpb0 θ 1 := by
      rw [Finset.sum_congr rfl fun k _ => by rw [(hθ.1 k).1], hθ.2.1]
    have hpre23 : (∑ k : Fin 3, mlpW0 θ 2 k * s.x k) + mlpb0 θ 2 =
        (∑ k : Fin 3, mlpW0 θ 3 k * s.x k) + mlpb0 θ 3 := by
      rw [Finset.sum_congr rfl fun k _ => by rw [(hθ.1 k).2], hθ.2.2.1]
    refine ⟨fun k => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_⟩ <;>
      simp [sampleGrad, hpre01, hpre23, hθ.2.2.2.1, hθ.2.2.2.2]
  have hlist : ∀ (U : Submodule ℝ (MLP2 3 4 1)),
      (∀ s θ, θ ∈ U → sampleGrad σ slope s θ ∈ U) →
      ∀ θ ∈ U, batchGrad σ slope B θ ∈ U := fun U hU θ hθ => by
    unfold batchGrad
    refine U.smul_mem _ ?_
    induction B with
    | nil => simp [U.zero_mem]
    | cons s tl ih => simp [U.add_mem (hU s θ hθ) ih]
  exact ⟨hlist stage0Subspace (fun s θ hθ => hsample0 s θ hθ),
    hlist stage1Subspace (fun s θ hθ => hsample1 s θ hθ)⟩

private lemma stair_comm_coord (σ slope : ℝ → ℝ)
    (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1) (hσ_pos : ∀ z, 0 < z → 0 < σ z)
    (η : ℝ) (hη : 0 < η) (a : Fin 4 → ℝ) (ha : ∀ j, 0 < a j) :
    let θ := stairInit a
    let z1 := (∑ r : Fin 4, a r * σ ((1 / 2) * η * a r)) + (1 / 2) * η
    0 < z1 ∧
    ∀ j : Fin 4,
      mlpW0 (sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ) j 1 =
        2 * η * a j * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) := by
  intro θ z1
  have hz1_pos : 0 < z1 := by
    have hsum : 0 ≤ ∑ r : Fin 4, a r * σ ((1 / 2) * η * a r) :=
      Finset.sum_nonneg fun r _ => mul_nonneg (ha r).le (hσ_pos _ (by have := ha r; positivity)).le
    dsimp [z1]; linarith
  have hg_init : ∀ v : ℝ,
      let Bv := [⟨![1, v, 0], fun _ => (1 : ℝ), fun _ => 1⟩]
      (∀ j, mlpW0 (batchGrad σ slope Bv θ) j 0 = -(1 / 2) * a j) ∧
      (∀ j, mlpW0 (batchGrad σ slope Bv θ) j 1 = -(1 / 2) * a j * v) ∧
      (∀ j, mlpW0 (batchGrad σ slope Bv θ) j 2 = 0) ∧
      (∀ j, mlpb0 (batchGrad σ slope Bv θ) j = -(1 / 2) * a j) ∧
      (∀ j, mlpW1 (batchGrad σ slope Bv θ) 0 j = 0) ∧
      mlpb1 (batchGrad σ slope Bv θ) 0 = -(1 / 2) := fun v => by
    refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, ?_⟩ <;>
      simp [mlpW0, mlpb0, mlpW1, mlpb1, batchGrad, sampleGrad, mkMLP2, θ, stairInit,
        hσ0, hs0, sigmoid_zero] <;> ring
  have h1 : (∀ j, mlpW0 (batchGrad σ slope stairBatch₁ θ) j 0 = -(1 / 2) * a j) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₁ θ) j 1 = -(1 / 2) * a j * 1) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₁ θ) j 2 = 0) ∧
      (∀ j, mlpb0 (batchGrad σ slope stairBatch₁ θ) j = -(1 / 2) * a j) ∧
      (∀ j, mlpW1 (batchGrad σ slope stairBatch₁ θ) 0 j = 0) ∧
      mlpb1 (batchGrad σ slope stairBatch₁ θ) 0 = -(1 / 2) := hg_init 1
  have h2 : (∀ j, mlpW0 (batchGrad σ slope stairBatch₂ θ) j 0 = -(1 / 2) * a j) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₂ θ) j 1 = -(1 / 2) * a j * (-1)) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₂ θ) j 2 = 0) ∧
      (∀ j, mlpb0 (batchGrad σ slope stairBatch₂ θ) j = -(1 / 2) * a j) ∧
      (∀ j, mlpW1 (batchGrad σ slope stairBatch₂ θ) 0 j = 0) ∧
      mlpb1 (batchGrad σ slope stairBatch₂ θ) 0 = -(1 / 2) := hg_init (-1)
  have hpre12 : ∀ j : Fin 4,
      (∑ k : Fin 3, mlpW0 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) j k *
        (![1, -1, 0] : Fin 3 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) j =
      (1 / 2) * η * a j := fun j => by
    simp only [Fin.sum_univ_three, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    have h0 : ∀ k, mlpW0 θ j k = 0 := fun _ => rfl
    have hb : mlpb0 θ j = 0 := rfl
    rw [h0 0, h0 1, h0 2, hb, h1.1 j, h1.2.1 j, h1.2.2.1 j, h1.2.2.2.1 j]; ring
  have hpre21 : ∀ j : Fin 4,
      (∑ k : Fin 3, mlpW0 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) j k *
        (![1, 1, 0] : Fin 3 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) j =
      (1 / 2) * η * a j := fun j => by
    simp only [Fin.sum_univ_three, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    have h0 : ∀ k, mlpW0 θ j k = 0 := fun _ => rfl
    have hb : mlpb0 θ j = 0 := rfl
    rw [h0 0, h0 1, h0 2, hb, h2.1 j, h2.2.1 j, h2.2.2.1 j, h2.2.2.2.1 j]; ring
  have hW1_1 : ∀ j, mlpW1 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) 0 j = a j := fun j => by
    simp only [sgdStep, mlpW1_sub, mlpW1_smul, h1.2.2.2.2.1 j]
    change a j - η * 0 = a j; ring
  have hW1_2 : ∀ j, mlpW1 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) 0 j = a j := fun j => by
    simp only [sgdStep, mlpW1_sub, mlpW1_smul, h2.2.2.2.2.1 j]
    change a j - η * 0 = a j; ring
  have hb1_1 : mlpb1 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) 0 = (1 / 2) * η := by
    simp only [sgdStep, mlpb1_sub, mlpb1_smul, h1.2.2.2.2.2]
    change 0 - η * -(1 / 2) = _; ring
  have hb1_2 : mlpb1 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) 0 = (1 / 2) * η := by
    simp only [sgdStep, mlpb1_sub, mlpb1_smul, h2.2.2.2.2.2]
    change 0 - η * -(1 / 2) = _; ring
  refine ⟨hz1_pos, fun j => ?_⟩
  have hg12 : mlpW0 (batchGrad σ slope stairBatch₂ (sgdStep (batchGrad σ slope) η stairBatch₁ θ)) j 1 =
      -(a j * (sigmoid z1 - 1) * slope ((1 / 2) * η * a j)) := by
    simp [stairBatch₂, sampleGrad, hpre12, hW1_1, hb1_1, z1]
  have hg21 : mlpW0 (batchGrad σ slope stairBatch₁ (sgdStep (batchGrad σ slope) η stairBatch₂ θ)) j 1 =
      a j * (sigmoid z1 - 1) * slope ((1 / 2) * η * a j) := by
    simp [stairBatch₁, sampleGrad, hpre21, hW1_2, hb1_2, z1]
  have hcomm_id := (theorem_3_1_exact_sgd_commutator_and_projection_hierarchy
    (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ stage0_le_stage1).1
  rw [hcomm_id]
  simp only [staleErr, mlpW0_smul, mlpW0_sub]
  rw [h1.2.1 j, h2.2.1 j, hg12, hg21]; ring

private lemma two_stage_staircase (σ slope : ℝ → ℝ)
    (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1)
    (hσ_pos : ∀ z, 0 < z → 0 < σ z)
    (hs_bounds : ∀ z, 0 < z → 0 < slope z ∧ slope z ≤ 1)
    (hs_anti : ∀ a b, 0 < a → a < b → slope b ≤ slope a)
    (η : ℝ) (hη : 0 < η) :
    let θ₀ := stairInit ![1, 1, 1, 1]
    let θ₁ := stairInit ![1, 1, 2, 2]
    let θ₂ := stairInit ![1, 2, 2, 2]
    let C₀ := sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ₀
    let C₁ := sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ₁
    let C₂ := sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ₂
    (C₀ ∈ stage0Subspace ∧ C₀ ≠ 0 ∧ ‖stage0Subspace.starProjection C₀‖ ^ 2 = ‖C₀‖ ^ 2) ∧
    (C₁ ∈ stage1Subspace ∧ C₁ ∉ stage0Subspace ∧
      ‖stage0Subspace.starProjection C₁‖ ^ 2 < ‖stage1Subspace.starProjection C₁‖ ^ 2 ∧
      ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2) ∧
    (C₂ ∉ stage1Subspace ∧ ‖stage1Subspace.starProjection C₂‖ ^ 2 < ‖C₂‖ ^ 2) := by
  intro θ₀ θ₁ θ₂ C₀ C₁ C₂
  have hcomm_mem : ∀ (U : Submodule ℝ (MLP2 3 4 1)),
      (∀ B, ∀ θ ∈ U, batchGrad σ slope B θ ∈ U) →
      ∀ θ ∈ U, sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ ∈ U := fun U hU θ hθ => by
    unfold sgdComm sgdStep
    have h1 : θ - η • batchGrad σ slope stairBatch₁ θ ∈ U :=
      U.sub_mem hθ (U.smul_mem _ (hU _ θ hθ))
    have h2 : θ - η • batchGrad σ slope stairBatch₂ θ ∈ U :=
      U.sub_mem hθ (U.smul_mem _ (hU _ θ hθ))
    exact U.sub_mem (U.sub_mem h1 (U.smul_mem _ (hU _ _ h1)))
      (U.sub_mem h2 (U.smul_mem _ (hU _ _ h2)))
  have hθ₀_mem : θ₀ ∈ stage0Subspace := fun j => by
    fin_cases j <;> exact ⟨fun _ => rfl, rfl, rfl⟩
  have hθ₁_mem : θ₁ ∈ stage1Subspace := ⟨fun _ => ⟨rfl, rfl⟩, rfl, rfl, rfl, rfl⟩
  have hC₀_mem : C₀ ∈ stage0Subspace :=
    hcomm_mem stage0Subspace (fun B => (stair_subspace_preserves σ slope B).1) θ₀ hθ₀_mem
  have hC₁_mem : C₁ ∈ stage1Subspace :=
    hcomm_mem stage1Subspace (fun B => (stair_subspace_preserves σ slope B).2) θ₁ hθ₁_mem
  have hsep : ∀ (a : Fin 4 → ℝ) (ha : ∀ j, 0 < a j) (j k : Fin 4),
      a j < a k →
      mlpW0 (sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ (stairInit a)) j 1 <
        mlpW0 (sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ (stairInit a)) k 1 := by
    intro a ha j k hjk
    let z1 := (∑ r : Fin 4, a r * σ ((1 / 2) * η * a r)) + (1 / 2) * η
    obtain ⟨hz1, hcoord⟩ := stair_comm_coord σ slope hσ0 hs0 hσ_pos η hη a ha
    rw [hcoord j, hcoord k]
    have hsig_gt : 1 / 2 < sigmoid z1 := sigmoid_gt_half_of_pos hz1
    have hsig_lt : sigmoid z1 < 1 := sigmoid_lt_one z1
    have hneg : sigmoid z1 - 1 < 0 := by linarith
    have hsj := hs_bounds ((1 / 2) * η * a j) (by have := ha j; positivity)
    have hsk_le : slope ((1 / 2) * η * a k) ≤ slope ((1 / 2) * η * a j) :=
      hs_anti _ _ (by have := ha j; positivity) (by nlinarith)
    have hterm_j_pos : 0 < (sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2 := by nlinarith
    have hterm_le : (sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2 ≤
        (sigmoid z1 - 1) * slope ((1 / 2) * η * a k) + 1 / 2 := by nlinarith
    have h1 : 2 * η * a j * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) <
        2 * η * a k * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) := by
      have : 0 < 2 * η * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) := by positivity
      nlinarith
    have h2 : 2 * η * a k * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) ≤
        2 * η * a k * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a k) + 1 / 2) := by
      have : 0 < 2 * η * a k := by have := ha k; positivity
      nlinarith
    linarith
  have hC₀_ne : C₀ ≠ 0 := by
    let z1 := (∑ r : Fin 4, (![1, 1, 1, 1] : Fin 4 → ℝ) r *
      σ ((1 / 2) * η * (![1, 1, 1, 1] : Fin 4 → ℝ) r)) + (1 / 2) * η
    obtain ⟨hz1, hcoord⟩ := stair_comm_coord σ slope hσ0 hs0 hσ_pos η hη ![1, 1, 1, 1]
      (fun j => by fin_cases j <;> norm_num)
    intro h0
    have hval : mlpW0 C₀ 0 1 = 0 := by rw [h0]; rfl
    rw [hcoord 0] at hval
    have hsig_gt : 1 / 2 < sigmoid z1 := sigmoid_gt_half_of_pos hz1
    have hsig_lt : sigmoid z1 < 1 := sigmoid_lt_one z1
    have hs0' := hs_bounds ((1 / 2) * η * 1) (by positivity)
    have htp : 0 < (sigmoid z1 - 1) * slope ((1 / 2) * η * 1) + 1 / 2 := by nlinarith
    have hpos : 0 < 2 * η * 1 * ((sigmoid z1 - 1) * slope ((1 / 2) * η * 1) + 1 / 2) := by positivity
    change 2 * η * 1 * ((sigmoid z1 - 1) * slope ((1 / 2) * η * 1) + 1 / 2) = 0 at hval
    linarith
  have hC₁_not0 : C₁ ∉ stage0Subspace := by
    intro hmem
    have heq := (hmem 2).1 1
    have hlt := hsep ![1, 1, 2, 2] (fun j => by fin_cases j <;> norm_num) 0 2 (by norm_num)
    linarith
  have hC₂_not1 : C₂ ∉ stage1Subspace := by
    intro hmem
    have heq := (hmem.1 1).1
    have hlt := hsep ![1, 2, 2, 2] (fun j => by fin_cases j <;> norm_num) 0 1 (by norm_num)
    linarith
  have hC₁_eq : ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2 := by
    rw [starProjection_eq_self_of_mem hC₁_mem]
  refine ⟨⟨hC₀_mem, hC₀_ne, by rw [starProjection_eq_self_of_mem hC₀_mem]⟩,
    ⟨hC₁_mem, hC₁_not0, hC₁_eq.symm ▸ norm_sq_proj_lt_of_not_mem hC₁_not0, hC₁_eq⟩,
    ⟨hC₂_not1, norm_sq_proj_lt_of_not_mem hC₂_not1⟩⟩

/-- **Theorem 3.3 (Three-Way Commutativity Dichotomy & Two-Stage Commutator Staircase; ReLU & `tanh`)**:
Under exact finite-step Binary Cross-Entropy SGD (`η > 0`), BOTH `Real.tanh` and `relu` exhibit:
1. **Three-way commutativity dichotomy**:
   - Regime 1 (Shared coherent features): `⟨g₁, g₂⟩ > 0` and `comm = 0`.
   - Regime 2 (Decoupled parallel-branch memorization): `g₁, g₂ ≠ 0`, `⟨g₁, g₂⟩ = 0`, zero
     cross-staleness, and `comm = 0` for all `η : ℝ`.
   - Regime 3 (Coupled partial-sharing interference): `⟨g₁, g₂⟩ > 0`, coherent coordinate
     commutator `= 0`, transverse coordinate commutator `≠ 0` (`comm ≠ 0`).
2. **Two-stage commutator staircase** along `stage0Subspace ≤ stage1Subspace`:
   - Stage 0: `C₀ ∈ U₀`, `C₀ ≠ 0`, `‖P_{U₀}(C₀)‖² = ‖C₀‖²`.
   - Stage 1: `C₁ ∈ U₁ \ U₀`, `‖P_{U₀}(C₁)‖² < ‖P_{U₁}(C₁)‖² = ‖C₁‖²`.
   - Stage 2: `C₂ ∉ U₁`, `‖P_{U₁}(C₂)‖² < ‖C₂‖²`. -/
theorem theorem_3_3_commutativity_dichotomy_and_staircase
    {η a x₀ x₁ w₀ w₁ x₀' x₁' : ℝ}
    (hη : 0 < η) (ha : 0 < a) (hx₀ : x₀ ≠ 0) (hx₁ : x₁ ≠ 0) (hdom : x₁ ^ 2 ≤ x₀ ^ 2)
    (hwx₀ : 0 < w₀ * x₀') (hwx₁ : 0 < w₁ * x₁') :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let B₁ := microBatch₁ x₀ x₁ 1
    let B₂ := microBatch₂ x₀ x₁ 1
    let θc := symZeroInit a
    let P₁ := branchBatch 0 x₀' 1
    let P₂ := branchBatch 1 x₁' 1
    let θb := decoupledInit w₀ w₁
    let θ₀ := stairInit ![1, 1, 1, 1]
    let θ₁ := stairInit ![1, 1, 2, 2]
    let θ₂ := stairInit ![1, 2, 2, 2]
    -- Real.tanh
    ((0 < inner ℝ (batchGrad Real.tanh tanhSlope Bc θc) (batchGrad Real.tanh tanhSlope Bs θc) ∧
        sgdComm (batchGrad Real.tanh tanhSlope) η Bc Bs θc = 0) ∧
      (batchGrad Real.tanh tanhSlope P₁ θb ≠ 0 ∧ batchGrad Real.tanh tanhSlope P₂ θb ≠ 0 ∧
        inner ℝ (batchGrad Real.tanh tanhSlope P₁ θb) (batchGrad Real.tanh tanhSlope P₂ θb) = 0 ∧
        ∀ η' : ℝ,
          staleErr (batchGrad Real.tanh tanhSlope) P₂ θb
            (sgdStep (batchGrad Real.tanh tanhSlope) η' P₁ θb) = 0 ∧
          staleErr (batchGrad Real.tanh tanhSlope) P₁ θb
            (sgdStep (batchGrad Real.tanh tanhSlope) η' P₂ θb) = 0 ∧
          sgdComm (batchGrad Real.tanh tanhSlope) η' P₁ P₂ θb = 0) ∧
      (0 < inner ℝ (batchGrad Real.tanh tanhSlope B₁ θc) (batchGrad Real.tanh tanhSlope B₂ θc) ∧
        mlpW0 (sgdComm (batchGrad Real.tanh tanhSlope) η B₁ B₂ θc) 0 0 = 0 ∧
        mlpW0 (sgdComm (batchGrad Real.tanh tanhSlope) η B₁ B₂ θc) 0 1 ≠ 0 ∧
        sgdComm (batchGrad Real.tanh tanhSlope) η B₁ B₂ θc ≠ 0) ∧
      let C₀ := sgdComm (batchGrad Real.tanh tanhSlope) η stairBatch₁ stairBatch₂ θ₀
      let C₁ := sgdComm (batchGrad Real.tanh tanhSlope) η stairBatch₁ stairBatch₂ θ₁
      let C₂ := sgdComm (batchGrad Real.tanh tanhSlope) η stairBatch₁ stairBatch₂ θ₂
      (C₀ ∈ stage0Subspace ∧ C₀ ≠ 0 ∧ ‖stage0Subspace.starProjection C₀‖ ^ 2 = ‖C₀‖ ^ 2) ∧
      (C₁ ∈ stage1Subspace ∧ C₁ ∉ stage0Subspace ∧
        ‖stage0Subspace.starProjection C₁‖ ^ 2 < ‖stage1Subspace.starProjection C₁‖ ^ 2 ∧
        ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2) ∧
      (C₂ ∉ stage1Subspace ∧ ‖stage1Subspace.starProjection C₂‖ ^ 2 < ‖C₂‖ ^ 2)) ∧
    -- relu
    ((0 < inner ℝ (batchGrad relu reluRightSlope Bc θc) (batchGrad relu reluRightSlope Bs θc) ∧
        sgdComm (batchGrad relu reluRightSlope) η Bc Bs θc = 0) ∧
      (batchGrad relu reluRightSlope P₁ θb ≠ 0 ∧ batchGrad relu reluRightSlope P₂ θb ≠ 0 ∧
        inner ℝ (batchGrad relu reluRightSlope P₁ θb) (batchGrad relu reluRightSlope P₂ θb) = 0 ∧
        ∀ η' : ℝ,
          staleErr (batchGrad relu reluRightSlope) P₂ θb
            (sgdStep (batchGrad relu reluRightSlope) η' P₁ θb) = 0 ∧
          staleErr (batchGrad relu reluRightSlope) P₁ θb
            (sgdStep (batchGrad relu reluRightSlope) η' P₂ θb) = 0 ∧
          sgdComm (batchGrad relu reluRightSlope) η' P₁ P₂ θb = 0) ∧
      (0 < inner ℝ (batchGrad relu reluRightSlope B₁ θc) (batchGrad relu reluRightSlope B₂ θc) ∧
        mlpW0 (sgdComm (batchGrad relu reluRightSlope) η B₁ B₂ θc) 0 0 = 0 ∧
        mlpW0 (sgdComm (batchGrad relu reluRightSlope) η B₁ B₂ θc) 0 1 ≠ 0 ∧
        sgdComm (batchGrad relu reluRightSlope) η B₁ B₂ θc ≠ 0) ∧
      let C₀ := sgdComm (batchGrad relu reluRightSlope) η stairBatch₁ stairBatch₂ θ₀
      let C₁ := sgdComm (batchGrad relu reluRightSlope) η stairBatch₁ stairBatch₂ θ₁
      let C₂ := sgdComm (batchGrad relu reluRightSlope) η stairBatch₁ stairBatch₂ θ₂
      (C₀ ∈ stage0Subspace ∧ C₀ ≠ 0 ∧ ‖stage0Subspace.starProjection C₀‖ ^ 2 = ‖C₀‖ ^ 2) ∧
      (C₁ ∈ stage1Subspace ∧ C₁ ∉ stage0Subspace ∧
        ‖stage0Subspace.starProjection C₁‖ ^ 2 < ‖stage1Subspace.starProjection C₁‖ ^ 2 ∧
        ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2) ∧
      (C₂ ∉ stage1Subspace ∧ ‖stage1Subspace.starProjection C₂‖ ^ 2 < ‖C₂‖ ^ 2)) := by
  have htanh_s0 : tanhSlope 0 = 1 := by simp [tanhSlope]
  have htanh_sb : ∀ z, 0 < z → 0 < tanhSlope z ∧ tanhSlope z ≤ 1 := fun z _ =>
    ⟨tanhSlope_pos z, by unfold tanhSlope; nlinarith⟩
  have hrelu_0 : relu 0 = 0 := by simp [relu]
  have hrelu_s0 : reluRightSlope 0 = 1 := by simp [reluRightSlope]
  have hrelu_pos : ∀ z, 0 < z → 0 < relu z := fun z hz => by simp [relu, max_eq_left hz.le, hz]
  have hrelu_sb : ∀ z, 0 < z → 0 < reluRightSlope z ∧ reluRightSlope z ≤ 1 := fun z hz => by
    simp [reluRightSlope, hz.le]
  have hrelu_anti : ∀ a b, 0 < a → a < b → reluRightSlope b ≤ reluRightSlope a := fun a b ha hab => by
    have hb : 0 ≤ b := by linarith
    simp [reluRightSlope, ha.le, hb]
  exact ⟨⟨regime1_shared_coherent Real.tanh tanhSlope Real.tanh_zero htanh_s0 η a x₀ x₁ ha hx₀,
      regime2_decoupled Real.tanh tanhSlope Real.tanh_zero w₀ w₁ x₀' x₁'
        (tanh_pos_of_pos hwx₀) (tanh_pos_of_pos hwx₁),
      regime3_interference Real.tanh tanhSlope Real.tanh_zero htanh_s0
        (fun z hz => tanh_pos_of_pos hz) htanh_sb η a x₀ x₁ hη ha hx₁ hdom,
      two_stage_staircase Real.tanh tanhSlope Real.tanh_zero htanh_s0
        (fun z hz => tanh_pos_of_pos hz) htanh_sb
        (fun u v hu huv => (tanhSlope_lt_of_pos_lt hu huv).le) η hη⟩,
    ⟨regime1_shared_coherent relu reluRightSlope hrelu_0 hrelu_s0 η a x₀ x₁ ha hx₀,
      regime2_decoupled relu reluRightSlope hrelu_0 w₀ w₁ x₀' x₁'
        (hrelu_pos _ hwx₀) (hrelu_pos _ hwx₁),
      regime3_interference relu reluRightSlope hrelu_0 hrelu_s0 hrelu_pos hrelu_sb
        η a x₀ x₁ hη ha hx₁ hdom,
      two_stage_staircase relu reluRightSlope hrelu_0 hrelu_s0 hrelu_pos hrelu_sb
        hrelu_anti η hη⟩⟩

end
end
end Paper.Ch3
