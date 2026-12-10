module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Shared Primitives -/

/-- Euclidean squared `ℓ₂` norm on `Fin n → ℝ`. -/
def sqNorm {n : ℕ} (x : Fin n → ℝ) : ℝ := ∑ i : Fin n, (x i) ^ 2

abbrev frobSq {p q : ℕ} := @frobNormSq p q

/-- Euclidean squared `ℓ₂` norm on the product space `Fin k × Fin d → ℝ`. -/
def sqNormProd {k d : ℕ} (U : Fin k × Fin d → ℝ) : ℝ :=
  ∑ p : Fin k × Fin d, (U p) ^ 2

lemma sqNorm_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ sqNorm x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma sqNorm_zero {n : ℕ} : sqNorm (0 : Fin n → ℝ) = 0 := by
  simp [sqNorm]

lemma sqNorm_smul {n : ℕ} (c : ℝ) (x : Fin n → ℝ) :
    sqNorm (c • x) = c ^ 2 * sqNorm x := by
  simp only [sqNorm, Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

lemma frobSq_smul {p q : ℕ} (c : ℝ) (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq (c • M) = c ^ 2 * frobSq M := by
  simp only [frobSq, frobNormSq, Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

lemma sqNorm_eq_zero_iff {n : ℕ} (x : Fin n → ℝ) :
    sqNorm x = 0 ↔ x = 0 := by
  constructor
  · intro h
    ext i
    have hle : (x i) ^ 2 ≤ sqNorm x :=
      Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp (le_antisymm (h ▸ hle) (sq_nonneg _))
  · rintro rfl
    exact sqNorm_zero

lemma sqNorm_pos_iff {n : ℕ} (x : Fin n → ℝ) :
    0 < sqNorm x ↔ x ≠ 0 := by
  constructor
  · intro h h0
    rw [h0, sqNorm_zero] at h
    exact lt_irrefl 0 h
  · intro hne
    exact lt_of_le_of_ne (sqNorm_nonneg x) (Ne.symm ((sqNorm_eq_zero_iff x).not.mpr hne))

lemma sum_mul_sq_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ) :
    (∑ j ∈ s, a j * b j) ^ 2 ≤ (∑ j ∈ s, (a j) ^ 2) * (∑ j ∈ s, (b j) ^ 2) :=
  Finset.sum_mul_sq_le_sq_mul_sq s a b

/-! ## Section 1: Multistage and Mixed-Stage Asynchronous SGD Transport (Theorem 1.1) -/

/-- Rate-scaled narrow asynchronous SGD trajectory for non-isometric compatible embeddings. -/
def asyncRateTraj {q : ℕ} (rate : Fin q → ℝ) (g : ℕ → (Fin q → ℝ) → (Fin q → ℝ))
    (η : ℕ → ℝ) (s : ℕ → ℕ) (φ₀ : Fin q → ℝ) : ℕ → Fin q → ℝ
  | 0 => φ₀
  | t + 1 =>
      let curr := asyncRateTraj rate g η s φ₀ t
      let stale := asyncRateTraj rate g η s φ₀ (min (s t) t)
      curr - η t • (fun c => rate c * g t stale c)

abbrev sgdStepVec {P : ℕ} := @sgdStep (Fin P → ℝ) _ _
abbrev sgdCommutator {P : ℕ} := @sgdComm (Fin P → ℝ) _ _

private lemma sqNorm_mulVec_of_isometry {P q : ℕ}
    (C : Matrix (Fin P) (Fin q) ℝ) (hC : Cᵀ * C = 1) (v : Fin q → ℝ) :
    sqNorm (C *ᵥ v) = sqNorm v := by
  have hdot : (C *ᵥ v) ⬝ᵥ (C *ᵥ v) = v ⬝ᵥ v := by
    calc
      (C *ᵥ v) ⬝ᵥ (C *ᵥ v) = v ⬝ᵥ (Cᵀ *ᵥ (C *ᵥ v)) := by
        rw [dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]
      _ = v ⬝ᵥ ((Cᵀ * C) *ᵥ v) := by rw [Matrix.mulVec_mulVec]
      _ = v ⬝ᵥ v := by rw [hC, Matrix.one_mulVec]
  simpa only [sqNorm, dotProduct, sq] using hdot

private lemma compatible_asyncTraj_eq {q P : ℕ}
    (J : Matrix (Fin P) (Fin q) ℝ) (e₀ : Fin P → ℝ) (rate : Fin q → ℝ)
    (g_wide : ℕ → (Fin P → ℝ) → (Fin P → ℝ))
    (g_narrow : ℕ → (Fin q → ℝ) → (Fin q → ℝ))
    (hlift : ∀ t z, g_wide t (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow t z c))
    (η : ℕ → ℝ) (s : ℕ → ℕ) (φ₀ : Fin q → ℝ) (t : ℕ) :
    asyncTraj g_wide η s (J *ᵥ φ₀ + e₀) t =
      J *ᵥ asyncRateTraj rate g_narrow η s φ₀ t + e₀ := by
  induction t using Nat.strong_induction_on with
  | h t ih =>
    cases t with
    | zero => simp [asyncTraj, asyncRateTraj]
    | succ k =>
      simp only [asyncTraj, asyncRateTraj]
      rw [ih k (Nat.lt_succ_self k),
        ih (min (s k) k) (Nat.lt_succ_of_le (Nat.min_le_right _ _)), hlift]
      rw [Matrix.mulVec_sub, Matrix.mulVec_smul]
      abel

/-- **Theorem 1.1 (Exact Multistage and Mixed-Stage Asynchronous SGD Transport)**:
- **(A) Isometric Copy Chains (ReLU-type)**: exact async-SGD trajectory transport,
  width-independent staleness squared-norm preservation, and zero leakage into `(range C)⊥`.
- **(B) Compatible Embeddings (`tanh` and ReLU, non-isometric)**: exact rate-scaled async-SGD
  trajectory transport, exact dual staleness pairing under pullback metric `Jᵀ J = diag(rate⁻¹)`,
  and confinement of both staleness errors and two-step SGD commutators to `range J`.
- **(C) Mixed-Stage Confluence**: if two compatible embeddings `E₁, E₂` meet componentwise at
  `θ₀ = E₁(φ₁) = E₂(φ₂)`, then `θ_t ∈ range E₁ ∩ range E₂` for all `t : ℕ`. -/
theorem theorem_1_1_multistage_async_transport
    -- (A) Isometric ReLU copy chain data
    {q_iso P : ℕ} (C : Matrix (Fin P) (Fin q_iso) ℝ) (hC : Cᵀ * C = 1)
    (g_wide : ℕ → (Fin P → ℝ) → (Fin P → ℝ))
    (g_iso : ℕ → (Fin q_iso → ℝ) → (Fin q_iso → ℝ))
    (hiso_grad : ∀ t φ, g_wide t (C *ᵥ φ) = C *ᵥ g_iso t φ)
    -- (B) Non-isometric compatible embedding data (tanh & ReLU)
    {q₁ q₂ : ℕ}
    (J₁ : Matrix (Fin P) (Fin q₁) ℝ) (e₁ : Fin P → ℝ) (rate₁ : Fin q₁ → ℝ)
    (hrate₁ : ∀ c, rate₁ c ≠ 0)
    (hmetric₁ : J₁ᵀ * J₁ = Matrix.diagonal (fun c => (rate₁ c)⁻¹))
    (g_n₁ : ℕ → (Fin q₁ → ℝ) → (Fin q₁ → ℝ))
    (hlift₁ : ∀ t z, g_wide t (J₁ *ᵥ z + e₁) = J₁ *ᵥ (fun c => rate₁ c * g_n₁ t z c))
    -- (C) Second compatible embedding for mixed-stage confluence
    (J₂ : Matrix (Fin P) (Fin q₂) ℝ) (e₂ : Fin P → ℝ) (rate₂ : Fin q₂ → ℝ)
    (g_n₂ : ℕ → (Fin q₂ → ℝ) → (Fin q₂ → ℝ))
    (hlift₂ : ∀ t z, g_wide t (J₂ *ᵥ z + e₂) = J₂ *ᵥ (fun c => rate₂ c * g_n₂ t z c))
    -- Arbitrary learning-rate schedule and causal delay schedule
    (η : ℕ → ℝ) (s : ℕ → ℕ) :
    -- (A) Isometric transport, staleness norm preservation, zero transverse leakage
    (∀ φ₀ t, asyncTraj g_wide η s (C *ᵥ φ₀) t = C *ᵥ asyncTraj g_iso η s φ₀ t) ∧
    (∀ t φ_s φ_c,
      sqNorm (g_wide t (C *ᵥ φ_s) - g_wide t (C *ᵥ φ_c)) =
        sqNorm (g_iso t φ_s - g_iso t φ_c)) ∧
    (∀ t φ_s φ_c (w : Fin P → ℝ), Cᵀ *ᵥ w = 0 →
      w ⬝ᵥ (g_wide t (C *ᵥ φ_s) - g_wide t (C *ᵥ φ_c)) = 0) ∧
    -- (B) Non-isometric compatible async transport, dual staleness pairing, commutator confinement
    (∀ φ₀ t, asyncTraj g_wide η s (J₁ *ᵥ φ₀ + e₁) t =
      J₁ *ᵥ asyncRateTraj rate₁ g_n₁ η s φ₀ t + e₁) ∧
    (∀ t (ξ z_s z_c : Fin q₁ → ℝ),
      (J₁ *ᵥ ξ) ⬝ᵥ (g_wide t (J₁ *ᵥ z_s + e₁) - g_wide t (J₁ *ᵥ z_c + e₁)) =
        ξ ⬝ᵥ (g_n₁ t z_s - g_n₁ t z_c)) ∧
    (∀ t₁ t₂ (η₀ : ℝ) (z : Fin q₁ → ℝ),
      ∃ δ : Fin q₁ → ℝ,
        sgdCommutator (g_wide t₁) (g_wide t₂) η₀ (J₁ *ᵥ z + e₁) = J₁ *ᵥ δ) ∧
    -- (C) Mixed-stage confluence
    (∀ θ₀ φ₁ φ₂, θ₀ = J₁ *ᵥ φ₁ + e₁ → θ₀ = J₂ *ᵥ φ₂ + e₂ →
      ∀ t, (∃ z₁, asyncTraj g_wide η s θ₀ t = J₁ *ᵥ z₁ + e₁) ∧
           (∃ z₂, asyncTraj g_wide η s θ₀ t = J₂ *ᵥ z₂ + e₂)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (A1) Isometric async trajectory transport
    intro φ₀ t
    have h1 := compatible_asyncTraj_eq C 0 (fun _ => 1) g_wide g_iso
      (fun k z => by simpa using hiso_grad k z) η s φ₀ t
    have hrate_eq : ∀ k, asyncRateTraj (fun _ => (1 : ℝ)) g_iso η s φ₀ k =
        asyncTraj g_iso η s φ₀ k := by
      intro k
      induction k using Nat.strong_induction_on with
      | h k ih =>
        cases k with
        | zero => simp [asyncRateTraj, asyncTraj]
        | succ m =>
          simp only [asyncRateTraj, asyncTraj, one_mul]
          rw [ih m (Nat.lt_succ_self m),
            ih (min (s m) m) (Nat.lt_succ_of_le (Nat.min_le_right _ _))]
    simpa [hrate_eq t] using h1
  · -- (A2) Isometric staleness squared-norm preservation
    intro t φ_s φ_c
    rw [hiso_grad, hiso_grad, ← Matrix.mulVec_sub]
    exact sqNorm_mulVec_of_isometry C hC _
  · -- (A3) Zero transverse leakage into (range C)⊥
    intro t φ_s φ_c w hw
    rw [hiso_grad, hiso_grad, ← Matrix.mulVec_sub, dotProduct_mulVec,
      ← Matrix.mulVec_transpose, hw, zero_dotProduct]
  · -- (B1) Compatible non-isometric async trajectory transport
    intro φ₀ t
    exact compatible_asyncTraj_eq J₁ e₁ rate₁ g_wide g_n₁ hlift₁ η s φ₀ t
  · -- (B2) Dual staleness pairing
    intro t ξ z_s z_c
    rw [hlift₁, hlift₁, ← Matrix.mulVec_sub]
    have hsub : (fun c => rate₁ c * g_n₁ t z_s c) - (fun c => rate₁ c * g_n₁ t z_c c) =
        fun c => rate₁ c * (g_n₁ t z_s - g_n₁ t z_c) c := by
      ext c; simp [mul_sub]
    rw [hsub]
    calc
      (J₁ *ᵥ ξ) ⬝ᵥ (J₁ *ᵥ fun c => rate₁ c * (g_n₁ t z_s - g_n₁ t z_c) c)
          = ξ ⬝ᵥ (J₁ᵀ *ᵥ (J₁ *ᵥ fun c => rate₁ c * (g_n₁ t z_s - g_n₁ t z_c) c)) := by
            rw [dotProduct_comm, dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]
      _ = ξ ⬝ᵥ ((J₁ᵀ * J₁) *ᵥ fun c => rate₁ c * (g_n₁ t z_s - g_n₁ t z_c) c) := by
            rw [Matrix.mulVec_mulVec]
      _ = ξ ⬝ᵥ (g_n₁ t z_s - g_n₁ t z_c) := by
            rw [hmetric₁]
            congr 1
            ext c
            simp [Matrix.mulVec_diagonal, ← mul_assoc, inv_mul_cancel₀ (hrate₁ c)]
  · -- (B3) Two-step SGD commutator confinement to range J₁
    intro t₁ t₂ η₀ z
    have hstep : ∀ k (u : Fin q₁ → ℝ),
        sgdStep (g_wide k) η₀ (J₁ *ᵥ u + e₁) =
          J₁ *ᵥ (u - η₀ • fun c => rate₁ c * g_n₁ k u c) + e₁ := by
      intro k u
      simp only [sgdStep, hlift₁, Matrix.mulVec_sub, Matrix.mulVec_smul]
      abel
    unfold sgdCommutator sgdComm
    rw [hstep t₁ z, hstep t₂ _, hstep t₂ z, hstep t₁ _]
    exact ⟨_, by rw [add_sub_add_right_eq_sub, ← Matrix.mulVec_sub]⟩
  · -- (C) Mixed-stage confluence
    intro θ₀ φ₁ φ₂ h₁ h₂ t
    constructor
    · refine ⟨asyncRateTraj rate₁ g_n₁ η s φ₁ t, ?_⟩
      rw [h₁]
      exact compatible_asyncTraj_eq J₁ e₁ rate₁ g_wide g_n₁ hlift₁ η s φ₁ t
    · refine ⟨asyncRateTraj rate₂ g_n₂ η s φ₂ t, ?_⟩
      rw [h₂]
      exact compatible_asyncTraj_eq J₂ e₂ rate₂ g_wide g_n₂ hlift₂ η s φ₂ t

end
end
end Paper.Ch1
