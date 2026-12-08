module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# Chapter 1 — Redundancy Geometry: Multistage Structure, Parseval Spectral Bands, Rational Scale Groups, and Cancellation Tension

Standalone, minimal Lean 4 formalisation of the exact Chapter 1 theorems (Theorems 1.1–1.6):
1. `theorem_1_1_multistage_async_transport`:
   Isometric ReLU copy-chain async-SGD transport & staleness norm preservation,
   non-isometric `tanh`/ReLU compatible-embedding async-SGD transport & dual staleness pairing,
   and mixed-stage confluence `θ_t ∈ range E₁ ∩ range E₂`.
2. `theorem_1_2_parseval_and_unbalanced_exit`:
   `K`-stage orthogonal band Parseval energy conservation (`‖v‖² = ∑ m, ‖Π_m v‖²`),
   permutation-orbit band isometry, and strict step-1 exit of the unbalanced `1 → 2 → 3`
   composition for every `η ≠ 0`.
3. `theorem_1_3_spectral_truncation_and_converse`:
   Arbitrary-depth `L` function-space spectral truncation bound for 1-Lipschitz `σ` with `σ 0 = 0`
   (covering `Real.tanh` and `relu`, excluding `exp(-z²)`), plus the monotone `M₀ ⊂neq_{fn} M₁`
   three-point bump separation and Parseval tail lower bound.
4. `theorem_1_4_rational_effective_rate_law`:
   Arbitrary-depth `L` Kronecker copy function preservation (`tanh` & `relu`), exact layer
   effective-rate law `rate_{W_i} = c_i / c_{i+1}` and `rate_{b_i} = 1 / c_{i+1}`,
   dense `ℚ_{>0}` realization at depth `L = 2`, and impossibility of rate `2 / 3` at depth `L = 1`.
5. `theorem_1_5_eos_compactification_and_generic_bounds`:
   Activation-independent (`tanh` & `relu`) CC sharpness inflation `τ_k(a) λ_w`,
   finite-step EoS compactification on both the ReLU `(α, 1/α)` fiber and the universal CC
   hyperplane `𝒜_k` (`‖a - a^K‖² ≤ 2/(η λ_w) - 1/k`), alignment-free generic principal-submatrix
   (`τ_k(V)/k`) and trace/noise (no `1/k`) lower bounds, and Bridge 4 tubular sharpness recovery
   (`1/k → 1` and `1/k → 1/r`).
6. `theorem_1_6_deriving_k_from_cancellation_tension`:
   Variational and dynamical derivation of Kronecker expansion `a^K = (1/k) 1_k` on `𝒜_k`:
   unique minimum `τ_k(a) = 1/k`, 1-step plain-SGD invariance iff `a = a^K`, unique EoS pinch
   survivor, and simultaneous minimum of outgoing weight, gradient, Cross-Hessian, and staleness
   energies.
-/

namespace Paper.Ch1

open Matrix Paper.Shared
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

private lemma sqNorm_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ sqNorm x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma sqNorm_zero {n : ℕ} : sqNorm (0 : Fin n → ℝ) = 0 := by
  simp [sqNorm]

private lemma sqNorm_smul {n : ℕ} (c : ℝ) (x : Fin n → ℝ) :
    sqNorm (c • x) = c ^ 2 * sqNorm x := by
  simp only [sqNorm, Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

private lemma frobSq_smul {p q : ℕ} (c : ℝ) (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq (c • M) = c ^ 2 * frobSq M := by
  simp only [frobSq, frobNormSq, Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

private lemma sqNorm_eq_zero_iff {n : ℕ} (x : Fin n → ℝ) :
    sqNorm x = 0 ↔ x = 0 := by
  constructor
  · intro h
    ext i
    have hle : (x i) ^ 2 ≤ sqNorm x :=
      Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp (le_antisymm (h ▸ hle) (sq_nonneg _))
  · rintro rfl
    exact sqNorm_zero

private lemma sqNorm_pos_iff {n : ℕ} (x : Fin n → ℝ) :
    0 < sqNorm x ↔ x ≠ 0 := by
  constructor
  · intro h h0
    rw [h0, sqNorm_zero] at h
    exact lt_irrefl 0 h
  · intro hne
    exact lt_of_le_of_ne (sqNorm_nonneg x) (Ne.symm ((sqNorm_eq_zero_iff x).not.mpr hne))

private lemma sum_mul_sq_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ) :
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

/-! ## Section 2: K-Stage Parseval Conservation and Unbalanced Exit (Theorem 1.2) -/

section ParsevalBands

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

private lemma bandProj_zero {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (v : E) :
    bandProj U 0 v = (U 0).starProjection v := rfl

private lemma bandProj_succ {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (j : Fin K) (v : E) :
    bandProj U j.succ v = (U j.succ).starProjection v - (U j.castSucc).starProjection v := rfl

private lemma bandProj_succ_inner_eq_zero {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E)
    (hmono : Monotone U) (j : Fin K) (v : E) {w : E} (hw : w ∈ U j.castSucc) :
    @inner ℝ E _ (bandProj U j.succ v) w = 0 := by
  rw [bandProj_succ]
  have hle : j.castSucc ≤ j.succ := by change j.val ≤ j.val + 1; omega
  have h1 : @inner ℝ E _ (v - (U j.castSucc).starProjection v) w = 0 :=
    (U j.castSucc).starProjection_inner_eq_zero v w hw
  have h2 : @inner ℝ E _ (v - (U j.succ).starProjection v) w = 0 :=
    (U j.succ).starProjection_inner_eq_zero v w (hmono hle hw)
  have hdiff : (U j.succ).starProjection v - (U j.castSucc).starProjection v =
      (v - (U j.castSucc).starProjection v) - (v - (U j.succ).starProjection v) := by abel
  rw [hdiff, inner_sub_left, h1, h2, sub_zero]

private lemma bandProj_inner_eq_zero_of_lt {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E)
    (hmono : Monotone U) (v : E) {a b : Fin (K + 1)} (hab : a < b) :
    @inner ℝ E _ (bandProj U a v) (bandProj U b v) = 0 := by
  cases b using Fin.cases with
  | zero => exact absurd hab (Fin.not_lt_zero a)
  | succ j =>
    have ha_le : a ≤ j.castSucc := by
      change a.val ≤ j.val
      have : a.val < j.val + 1 := hab
      omega
    have hmem : bandProj U a v ∈ U j.castSucc := hmono ha_le (bandProj_mem U hmono a v)
    rw [real_inner_comm]
    exact bandProj_succ_inner_eq_zero U hmono j v hmem

private lemma bandProj_inner_eq_zero {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E)
    (hmono : Monotone U) (v : E) {a b : Fin (K + 1)} (hab : a ≠ b) :
    @inner ℝ E _ (bandProj U a v) (bandProj U b v) = 0 := by
  rcases lt_or_gt_of_ne hab with hlt | hgt
  · exact bandProj_inner_eq_zero_of_lt U hmono v hlt
  · rw [real_inner_comm]
    exact bandProj_inner_eq_zero_of_lt U hmono v hgt

omit [FiniteDimensional ℝ E] in
private lemma norm_sq_sum_orthogonal {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (f : ι → E)
    (horth : ∀ j ∈ s, ∀ k ∈ s, j ≠ k → @inner ℝ E _ (f j) (f k) = 0) :
    ‖∑ k ∈ s, f k‖ ^ 2 = ∑ k ∈ s, ‖f k‖ ^ 2 := by
  induction s using Finset.induction with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    have hinner : @inner ℝ E _ (f a) (∑ k ∈ s, f k) = 0 := by
      rw [inner_sum]
      exact Finset.sum_eq_zero fun k hk =>
        horth a (Finset.mem_insert_self _ _) k (Finset.mem_insert_of_mem hk)
          (fun h => ha (h ▸ hk))
    have hpyth := norm_add_sq_eq_norm_sq_add_norm_sq_real hinner
    simp only [← sq] at hpyth
    rw [hpyth, ih (fun j hj k hk hne =>
      horth j (Finset.mem_insert_of_mem hj) k (Finset.mem_insert_of_mem hk) hne)]

private lemma starProjection_eq_sum_bandProj_le {K : ℕ}
    (U : Fin (K + 1) → Submodule ℝ E) (m : Fin (K + 1)) (v : E) :
    (U m).starProjection v = ∑ j : Fin (K + 1), if j ≤ m then bandProj U j v else 0 := by
  induction m using Fin.induction with
  | zero =>
    rw [Finset.sum_eq_single 0]
    · simp [bandProj_zero]
    · intro j _ hj
      have hnot : ¬ j ≤ 0 := fun h => hj (Fin.le_zero_iff.mp h)
      rw [ite_eq_right hnot]
    · intro h; exact absurd (Finset.mem_univ 0) h
  | succ k ih =>
    have hsplit : ∀ j : Fin (K + 1),
        (if j ≤ k.succ then bandProj U j v else 0) =
          (if j ≤ k.castSucc then bandProj U j v else 0) +
            (if j = k.succ then bandProj U j v else 0) := by
      intro j
      by_cases h1 : j ≤ k.castSucc
      · have hle : j ≤ k.succ := le_trans h1 (by change k.val ≤ k.val + 1; omega)
        have hne : j ≠ k.succ := by
          intro he; subst he
          have : k.val + 1 ≤ k.val := h1
          omega
        rw [ite_eq_left hle, ite_eq_left h1, ite_eq_right hne, add_zero]
      · by_cases h2 : j = k.succ
        · subst h2; rw [ite_eq_left le_rfl, ite_eq_right h1, ite_eq_left rfl, zero_add]
        · have hnot : ¬ j ≤ k.succ := by
            intro hle
            have h1' : k.val < j.val := not_le.mp h1
            have hle' : j.val ≤ k.val + 1 := hle
            have heq : j.val = k.val + 1 := by omega
            exact h2 (Fin.ext heq)
          rw [ite_eq_right hnot, ite_eq_right h1, ite_eq_right h2, add_zero]
    simp_rw [hsplit, Finset.sum_add_distrib]
    rw [← ih, Finset.sum_ite_eq' Finset.univ k.succ (fun j => bandProj U j v),
      ite_eq_left (Finset.mem_univ _), bandProj_succ]
    abel

private lemma norm_sq_sub_starProjection_eq_tail {K : ℕ}
    (U : Fin (K + 1) → Submodule ℝ E) (hmono : Monotone U)
    (htop : U (Fin.last K) = ⊤) (m : Fin (K + 1)) (v : E) :
    ‖v - (U m).starProjection v‖ ^ 2 =
      ∑ j : Fin (K + 1), if m < j then ‖bandProj U j v‖ ^ 2 else 0 := by
  have hsum : ∑ j : Fin (K + 1), bandProj U j v = v := by
    rw [bandProj_sum_eq_last, htop]
    exact Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top
  have hsub : v - (U m).starProjection v =
      ∑ j : Fin (K + 1), if m < j then bandProj U j v else 0 := by
    calc v - (U m).starProjection v
        = (∑ j : Fin (K + 1), bandProj U j v) -
            (∑ j : Fin (K + 1), if j ≤ m then bandProj U j v else 0) := by
          rw [hsum, starProjection_eq_sum_bandProj_le]
      _ = ∑ j : Fin (K + 1), (bandProj U j v - if j ≤ m then bandProj U j v else 0) := by
          rw [← Finset.sum_sub_distrib]
      _ = ∑ j : Fin (K + 1), if m < j then bandProj U j v else 0 := by
          refine Finset.sum_congr rfl fun j _ => ?_
          by_cases hj : j ≤ m
          · rw [ite_eq_left hj, ite_eq_right (not_lt.mpr hj), sub_self]
          · rw [ite_eq_right hj, ite_eq_left (lt_of_not_ge hj), sub_zero]
  rw [hsub]
  have horth : ∀ a ∈ (Finset.univ : Finset (Fin (K + 1))),
      ∀ b ∈ (Finset.univ : Finset (Fin (K + 1))), a ≠ b →
        @inner ℝ E _ (if m < a then bandProj U a v else 0)
          (if m < b then bandProj U b v else 0) = 0 := by
    intro a _ b _ hab
    split_ifs
    · exact bandProj_inner_eq_zero U hmono v hab
    · simp
    · simp
    · simp
  rw [norm_sq_sum_orthogonal Finset.univ _ horth]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> simp

private lemma starProjection_map_isometry (S : Submodule ℝ E) (π : E ≃ₗᵢ[ℝ] E) (v : E) :
    (S.map π.toLinearMap).starProjection (π v) = π (S.starProjection v) := by
  apply (S.map π.toLinearMap).eq_starProjection_of_mem_of_inner_eq_zero
  · exact Submodule.mem_map_of_mem (S.starProjection_apply_mem v)
  · intro w hw
    rcases Submodule.mem_map.mp hw with ⟨u, hu, rfl⟩
    change @inner ℝ E _ (π v - π (S.starProjection v)) (π u) = 0
    rw [← map_sub, π.inner_map_map]
    exact S.starProjection_inner_eq_zero v u hu

end ParsevalBands

/-- Unbalanced `1 → 2 → 3` readout allocation `(1/4, 1/4, 1/2)`: preserves the represented
function (`1/4 + 1/4 + 1/2 = 1`) yet assigns unequal effective rates `1/4 ≠ 1/2`. -/
def unbalancedAlloc123 : Fin 3 → ℝ := ![1 / 4, 1 / 4, 1 / 2]

/-- **Theorem 1.2 (K-Stage Parseval Conservation, Unbalanced Exit Obstruction, and Permutation Equivariance)**:
1. For any monotone subspace filtration `U₀ ≤ ⋯ ≤ U_K = ⊤` on a finite-dimensional real inner
   product space `E`, the orthogonal band projections `Π_m` satisfy exact inversion, pairwise
   orthogonality, Parseval energy conservation `‖v‖² = ∑ m, ‖Π_m v‖²`, and exact tail energy.
2. Any linear isometry (in particular any hidden-unit permutation) `π : E ≃ₗᵢ[ℝ] E` preserves
   every Parseval band norm isometrically.
3. The unbalanced two-stage composition `1 → 2 → 3` (`unbalancedAlloc123 = ![1/4, 1/4, 1/2]`)
   sums to `1` (exact function preservation for both `tanh` and `relu`), yet under 1 step of plain
   finite-step SGD (`w'_j = w - η (a_j • g_w)`) with `η ≠ 0` and `g_w ≠ 0`, exits the uniform
   subspace `{w₀ = w₁ = w₂}` strictly on step 1 (`w'₂ ≠ w'₀`). -/
theorem theorem_1_2_parseval_and_unbalanced_exit
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (hmono : Monotone U) (htop : U (Fin.last K) = ⊤)
    (π : E ≃ₗᵢ[ℝ] E) {d_in : ℕ} :
    -- 1. Reconstruction, pairwise orthogonality, Parseval conservation, and tail identity
    (∀ v : E, ∑ m : Fin (K + 1), bandProj U m v = v) ∧
    (∀ (v : E) (j m : Fin (K + 1)), j ≠ m →
      @inner ℝ E _ (bandProj U j v) (bandProj U m v) = 0) ∧
    (∀ v : E, ‖v‖ ^ 2 = ∑ m : Fin (K + 1), ‖bandProj U m v‖ ^ 2) ∧
    (∀ (v : E) (m : Fin (K + 1)),
      ‖v - (U m).starProjection v‖ ^ 2 =
        ∑ j : Fin (K + 1), if m < j then ‖bandProj U j v‖ ^ 2 else 0) ∧
    -- 2. Permutation-orbit band isometry
    (∀ (v : E) (m : Fin (K + 1)),
      ‖bandProj (fun k => (U k).map π.toLinearMap) m (π v)‖ ^ 2 = ‖bandProj U m v‖ ^ 2) ∧
    -- 3. Unbalanced 1 → 2 → 3 strict step-1 exit for every η ≠ 0 and g_w ≠ 0
    ((∑ j : Fin 3, unbalancedAlloc123 j = 1) ∧
      ∀ (w g_w : Fin d_in → ℝ) (η : ℝ), η ≠ 0 → g_w ≠ 0 →
        w - (η * unbalancedAlloc123 2) • g_w ≠ w - (η * unbalancedAlloc123 0) • g_w) := by
  have hsum : ∀ v : E, ∑ m : Fin (K + 1), bandProj U m v = v := by
    intro v
    rw [bandProj_sum_eq_last, htop]
    exact Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top
  refine ⟨hsum, fun v j m hne => bandProj_inner_eq_zero U hmono v hne, ?_,
    fun v m => norm_sq_sub_starProjection_eq_tail U hmono htop m v, ?_, ?_⟩
  · intro v
    have horth : ∀ j ∈ (Finset.univ : Finset (Fin (K + 1))),
        ∀ m ∈ (Finset.univ : Finset (Fin (K + 1))), j ≠ m →
          @inner ℝ E _ (bandProj U j v) (bandProj U m v) = 0 :=
      fun j _ m _ hne => bandProj_inner_eq_zero U hmono v hne
    rw [← norm_sq_sum_orthogonal Finset.univ _ horth, hsum v]
  · intro v m
    have hmap : bandProj (fun k => (U k).map π.toLinearMap) m (π v) = π (bandProj U m v) := by
      cases m using Fin.cases with
      | zero =>
        rw [bandProj_zero, bandProj_zero]
        exact starProjection_map_isometry (U 0) π v
      | succ j =>
        rw [bandProj_succ, bandProj_succ, starProjection_map_isometry,
          starProjection_map_isometry, ← map_sub]
    rw [hmap, π.norm_map]
  · refine ⟨by simp [unbalancedAlloc123, Fin.sum_univ_three]; norm_num, ?_⟩
    intro w g_w η hη hgw heq
    have hdiff : (η * (unbalancedAlloc123 2 - unbalancedAlloc123 0)) • g_w = 0 := by
      have h1 : (η * unbalancedAlloc123 2) • g_w = (η * unbalancedAlloc123 0) • g_w := by
        have := congrArg (fun z => w - z) heq
        simpa [sub_sub_cancel] using this
      rw [mul_sub, sub_smul, h1, sub_self]
    have hcoeff : η * (unbalancedAlloc123 2 - unbalancedAlloc123 0) ≠ 0 := by
      have hrate : unbalancedAlloc123 2 - unbalancedAlloc123 0 = 1 / 4 := by
        simp [unbalancedAlloc123]; norm_num
      rw [hrate]
      exact mul_ne_zero hη (by norm_num)
    exact hgw ((smul_eq_zero.mp hdiff).resolve_left hcoeff)

/-! ## Section 3: Arbitrary-Depth Spectral Truncation and Function-Space Converse (Theorem 1.3) -/

/-- One affine layer `W ∈ ℝ^{d_out × d_in}`, `b ∈ ℝ^{d_out}`. -/
structure Layer (d_in d_out : ℕ) where
  W : Matrix (Fin d_out) (Fin d_in) ℝ
  b : Fin d_out → ℝ

/-- Arbitrary-depth `L` sequential neural network parameters with widths `n : Fin (L + 2) → ℕ`. -/
abbrev Params {L : ℕ} (n : Fin (L + 2) → ℕ) :=
  (i : Fin (L + 1)) → Layer (n i.castSucc) (n i.succ)

/-- Layer-by-layer activations of a depth-`L` MLP (activation `σ` applied at hidden layers
`i < L`, linear readout at the final layer `i = L`). -/
def activations {L : ℕ} {n : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params n)
    (x : Fin (n 0) → ℝ) : (t : Fin (L + 2)) → Fin (n t) → ℝ :=
  Fin.induction x fun i a =>
    let aff : Fin (n i.succ) → ℝ := fun r => ((θ i).W r ⬝ᵥ a) + (θ i).b r
    if i.val < L then fun r => σ (aff r) else aff

/-- Network output logits `eval σ θ x = activations σ θ x (Fin.last (L + 1))`. -/
def eval {L : ℕ} {n : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params n)
    (x : Fin (n 0) → ℝ) : Fin (n (Fin.last (L + 1))) → ℝ :=
  activations σ θ x (Fin.last (L + 1))

private lemma activations_succ {L : ℕ} {n : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params n)
    (x : Fin (n 0) → ℝ) (i : Fin (L + 1)) (r : Fin (n i.succ)) :
    activations σ θ x i.succ r =
      let aff := ((θ i).W r ⬝ᵥ activations σ θ x i.castSucc) + (θ i).b r
      if i.val < L then σ aff else aff := by
  simp only [activations, Fin.induction_succ]
  split_ifs <;> rfl

/-- Layer-`i` squared Euclidean parameter norm `‖W_i‖_F² + ‖b_i‖₂²`. -/
def layerParamSq {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) (i : Fin (L + 1)) : ℝ :=
  frobSq (θ i).W + sqNorm (θ i).b

/-- Total squared Euclidean parameter norm `‖θ‖₂² = ∑_i (‖W_i‖_F² + ‖b_i‖₂²)`. -/
def paramSqNorm {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) : ℝ :=
  ∑ i : Fin (L + 1), layerParamSq θ i

/-- Componentwise parameter difference `θ - θ'`. -/
def paramSub {L : ℕ} {n : Fin (L + 2) → ℕ} (θ θ' : Params n) : Params n :=
  fun i => ⟨(θ i).W - (θ' i).W, (θ i).b - (θ' i).b⟩

private def prefixParamSq {L : ℕ} {n : Fin (L + 2) → ℕ} (φ : Params n) (k : ℕ) : ℝ :=
  ∑ i : Fin (L + 1), if i.val < k then layerParamSq φ i else 0

private lemma layerParamSq_nonneg {L : ℕ} {n : Fin (L + 2) → ℕ}
    (θ : Params n) (i : Fin (L + 1)) : 0 ≤ layerParamSq θ i :=
  add_nonneg (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
    (sqNorm_nonneg _)

private lemma paramSqNorm_nonneg {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) :
    0 ≤ paramSqNorm θ :=
  Finset.sum_nonneg fun i _ => layerParamSq_nonneg θ i

private lemma prefixParamSq_nonneg {L : ℕ} {n : Fin (L + 2) → ℕ} (φ : Params n) (k : ℕ) :
    0 ≤ prefixParamSq φ k :=
  Finset.sum_nonneg fun i _ => by split_ifs; exact layerParamSq_nonneg φ i; exact le_rfl

private lemma prefixParamSq_succ {L : ℕ} {n : Fin (L + 2) → ℕ} (φ : Params n) (i : Fin (L + 1)) :
    prefixParamSq φ (i.val + 1) = prefixParamSq φ i.val + layerParamSq φ i := by
  unfold prefixParamSq
  have hsplit : ∀ j : Fin (L + 1),
      (if j.val < i.val + 1 then layerParamSq φ j else 0) =
        (if j.val < i.val then layerParamSq φ j else 0) +
          (if j = i then layerParamSq φ j else 0) := by
    intro j
    by_cases hlt : j.val < i.val
    · have hne : j ≠ i := fun h => by subst h; omega
      rw [ite_eq_left (by omega), ite_eq_left hlt, ite_eq_right hne, add_zero]
    · by_cases heq : j = i
      · subst heq; rw [ite_eq_left (Nat.lt_succ_self _), ite_eq_right hlt, ite_eq_left rfl, zero_add]
      · have hnot : ¬ j.val < i.val + 1 := by
          intro h
          have : j.val = i.val := by omega
          exact heq (Fin.ext this)
        rw [ite_eq_right hnot, ite_eq_right hlt, ite_eq_right heq, add_zero]
  simp_rw [hsplit, Finset.sum_add_distrib]
  rw [Finset.sum_ite_eq' Finset.univ i (fun j => layerParamSq φ j), ite_eq_left (Finset.mem_univ _)]

private lemma prefixParamSq_le_paramSqNorm {L : ℕ} {n : Fin (L + 2) → ℕ}
    (φ : Params n) (k : ℕ) : prefixParamSq φ k ≤ paramSqNorm φ := by
  unfold prefixParamSq paramSqNorm
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs
  · exact le_rfl
  · exact layerParamSq_nonneg φ i

private lemma affine_cauchy_schwarz {d : ℕ} (w a : Fin d → ℝ) (b : ℝ) :
    ((w ⬝ᵥ a) + b) ^ 2 ≤ ((∑ j : Fin d, (w j) ^ 2) + b ^ 2) * (sqNorm a + 1) := by
  let f : Option (Fin d) → ℝ := fun o => match o with | none => b | some j => w j
  let g : Option (Fin d) → ℝ := fun o => match o with | none => 1 | some j => a j
  have hcs := sum_mul_sq_le (Finset.univ : Finset (Option (Fin d))) f g
  have h1 : ∑ o : Option (Fin d), f o * g o = (w ⬝ᵥ a) + b := by
    rw [Fintype.sum_option]; change b * 1 + ∑ j, w j * a j = _; unfold dotProduct; ring
  have h2 : ∑ o : Option (Fin d), (f o) ^ 2 = (∑ j : Fin d, (w j) ^ 2) + b ^ 2 := by
    rw [Fintype.sum_option]; change b ^ 2 + ∑ j, (w j) ^ 2 = _; ring
  have h3 : ∑ o : Option (Fin d), (g o) ^ 2 = sqNorm a + 1 := by
    rw [Fintype.sum_option]; change (1 : ℝ) ^ 2 + sqNorm a = _; ring
  rwa [h1, h2, h3] at hcs

private lemma activations_sqNorm_bound {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ}
    (hLip : ∀ a b : ℝ, |σ a - σ b| ≤ |a - b|) (hZero : σ 0 = 0)
    (θ' : Params n) (x : Fin (n 0) → ℝ) :
    ∀ t : Fin (L + 2),
      sqNorm (activations σ θ' x t) + 1 ≤
        (paramSqNorm θ' + 1) ^ t.val * (sqNorm x + 1) := by
  set P' := paramSqNorm θ'
  have hP'_nn : 0 ≤ P' := paramSqNorm_nonneg θ'
  intro t
  induction t using Fin.induction with
  | zero =>
    change sqNorm x + 1 ≤ (P' + 1) ^ 0 * (sqNorm x + 1)
    rw [pow_zero, one_mul]
  | succ i ih =>
    have hstep_sq : ∀ r : Fin (n i.succ),
        (activations σ θ' x i.succ r) ^ 2 ≤
          (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r) ^ 2 := by
      intro r
      rw [activations_succ]
      by_cases hi : i.val < L
      · rw [ite_eq_left hi]
        have h0 : |σ (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r)| ≤
            |((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r| := by
          simpa [hZero] using hLip (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r) 0
        exact sq_le_sq.mpr h0
      · rw [ite_eq_right hi]
    have hlayer_sq : sqNorm (activations σ θ' x i.succ) ≤
        layerParamSq θ' i * (sqNorm (activations σ θ' x i.castSucc) + 1) := by
      calc sqNorm (activations σ θ' x i.succ)
          ≤ ∑ r : Fin (n i.succ),
              (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r) ^ 2 :=
            Finset.sum_le_sum fun r _ => hstep_sq r
        _ ≤ ∑ r : Fin (n i.succ),
              ((∑ j : Fin (n i.castSucc), (θ' i).W r j ^ 2) + (θ' i).b r ^ 2) *
                (sqNorm (activations σ θ' x i.castSucc) + 1) :=
            Finset.sum_le_sum fun r _ =>
              affine_cauchy_schwarz ((θ' i).W r) (activations σ θ' x i.castSucc) ((θ' i).b r)
        _ = layerParamSq θ' i * (sqNorm (activations σ θ' x i.castSucc) + 1) := by
            rw [← Finset.sum_mul, Finset.sum_add_distrib]; rfl
    have hle_P' : layerParamSq θ' i ≤ P' :=
      Finset.single_le_sum (fun m _ => layerParamSq_nonneg θ' m) (Finset.mem_univ i)
    have hpos_a : 0 ≤ sqNorm (activations σ θ' x i.castSucc) + 1 :=
      add_nonneg (sqNorm_nonneg _) zero_le_one
    have h1_le : 1 ≤ sqNorm (activations σ θ' x i.castSucc) + 1 := by
      linarith [sqNorm_nonneg (activations σ θ' x i.castSucc)]
    calc sqNorm (activations σ θ' x i.succ) + 1
        ≤ layerParamSq θ' i * (sqNorm (activations σ θ' x i.castSucc) + 1) + 1 := by linarith
      _ ≤ P' * (sqNorm (activations σ θ' x i.castSucc) + 1) +
            (sqNorm (activations σ θ' x i.castSucc) + 1) := by
          have := mul_le_mul_of_nonneg_right hle_P' hpos_a
          linarith
      _ = (P' + 1) * (sqNorm (activations σ θ' x i.castSucc) + 1) := by ring
      _ ≤ (P' + 1) * ((P' + 1) ^ i.val * (sqNorm x + 1)) :=
          mul_le_mul_of_nonneg_left ih (by linarith)
      _ = (P' + 1) ^ i.succ.val * (sqNorm x + 1) := by
          change (P' + 1) * ((P' + 1) ^ i.val * (sqNorm x + 1)) =
            (P' + 1) ^ (i.val + 1) * (sqNorm x + 1)
          rw [pow_succ']; ring

private lemma activations_diff_sqNorm_bound {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ}
    (hLip : ∀ a b : ℝ, |σ a - σ b| ≤ |a - b|) (hZero : σ 0 = 0)
    (θ θ' : Params n) (hnorm : paramSqNorm θ' ≤ paramSqNorm θ)
    (x : Fin (n 0) → ℝ) :
    ∀ t : Fin (L + 2),
      sqNorm (activations σ θ x t - activations σ θ' x t) ≤
        ((paramSqNorm θ + 1) ^ t.val - (paramSqNorm θ) ^ t.val) *
          (sqNorm x + 1) * prefixParamSq (paramSub θ θ') t.val := by
  set P := paramSqNorm θ
  set φ := paramSub θ θ'
  have hP_nn : 0 ≤ P := paramSqNorm_nonneg θ
  have hX_nn : 0 ≤ sqNorm x + 1 := add_nonneg (sqNorm_nonneg x) zero_le_one
  intro t
  induction t using Fin.induction with
  | zero =>
    have h0 : activations σ θ x 0 - activations σ θ' x 0 = 0 := by
      change x - x = 0; simp
    rw [h0, sqNorm_zero]; simp
  | succ i ih =>
    let a := activations σ θ x i.castSucc
    let a' := activations σ θ' x i.castSucc
    let E := sqNorm (a - a')
    let W := frobSq (θ i).W
    let Δ := layerParamSq φ i
    let R := sqNorm a' + 1
    let S := prefixParamSq φ i.val
    let A := ((P + 1) ^ i.val - P ^ i.val) * (sqNorm x + 1)
    have hA_nn : 0 ≤ A :=
      mul_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ hP_nn (by linarith) _)) hX_nn
    have hR_nn : 0 ≤ R := add_nonneg (sqNorm_nonneg a') zero_le_one
    have hS_nn : 0 ≤ S := prefixParamSq_nonneg φ i.val
    have hΔ_nn : 0 ≤ Δ := layerParamSq_nonneg φ i
    have hE_nn : 0 ≤ E := sqNorm_nonneg _
    have hW_nn : 0 ≤ W := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    let u : Fin (n i.succ) → ℝ := fun r => |(θ i).W r ⬝ᵥ (a - a')|
    let v : Fin (n i.succ) → ℝ := fun r =>
      |(((θ i).W r - (θ' i).W r) ⬝ᵥ a') + ((θ i).b r - (θ' i).b r)|
    have hdiff_r : ∀ r : Fin (n i.succ),
        (activations σ θ x i.succ r - activations σ θ' x i.succ r) ^ 2 ≤ (u r + v r) ^ 2 := by
      intro r
      have hact : (activations σ θ x i.succ r - activations σ θ' x i.succ r) ^ 2 ≤
          ((((θ i).W r ⬝ᵥ a) + (θ i).b r) - (((θ' i).W r ⬝ᵥ a') + (θ' i).b r)) ^ 2 := by
        rw [activations_succ, activations_succ]
        by_cases hi : i.val < L
        · rw [ite_eq_left hi, ite_eq_left hi]; exact sq_le_sq.mpr (hLip _ _)
        · rw [ite_eq_right hi, ite_eq_right hi]
      have hsplit : |(((θ i).W r ⬝ᵥ a) + (θ i).b r) - (((θ' i).W r ⬝ᵥ a') + (θ' i).b r)| ≤
          u r + v r := by
        have hdecomp : (((θ i).W r ⬝ᵥ a) + (θ i).b r) - (((θ' i).W r ⬝ᵥ a') + (θ' i).b r) =
            ((θ i).W r ⬝ᵥ (a - a')) +
              ((((θ i).W r - (θ' i).W r) ⬝ᵥ a') + ((θ i).b r - (θ' i).b r)) := by
          simp only [dotProduct, Pi.sub_apply]
          calc (∑ j, (θ i).W r j * a j) + (θ i).b r - ((∑ j, (θ' i).W r j * a' j) + (θ' i).b r)
              = (∑ j, ((θ i).W r j * a j - (θ' i).W r j * a' j)) + ((θ i).b r - (θ' i).b r) := by
                rw [Finset.sum_sub_distrib]; ring
            _ = (∑ j, ((θ i).W r j * (a j - a' j) + ((θ i).W r j - (θ' i).W r j) * a' j)) +
                  ((θ i).b r - (θ' i).b r) := by
                congr 1; exact Finset.sum_congr rfl fun j _ => by ring
            _ = _ := by rw [Finset.sum_add_distrib, add_assoc]
        rw [hdecomp]; exact abs_add_le _ _
      have huv_nn : 0 ≤ u r + v r := add_nonneg (abs_nonneg _) (abs_nonneg _)
      exact le_trans hact (sq_le_sq.mpr (by rw [abs_of_nonneg huv_nn]; exact hsplit))
    let U := ∑ r : Fin (n i.succ), (u r) ^ 2
    let V := ∑ r : Fin (n i.succ), (v r) ^ 2
    let C := ∑ r : Fin (n i.succ), u r * v r
    have hsum_uv : sqNorm (activations σ θ x i.succ - activations σ θ' x i.succ) ≤ U + 2 * C + V := by
      calc sqNorm (activations σ θ x i.succ - activations σ θ' x i.succ)
          ≤ ∑ r : Fin (n i.succ), (u r + v r) ^ 2 := Finset.sum_le_sum fun r _ => hdiff_r r
        _ = ∑ r : Fin (n i.succ), ((u r) ^ 2 + 2 * (u r * v r) + (v r) ^ 2) :=
            Finset.sum_congr rfl fun r _ => by ring
        _ = U + 2 * C + V := by rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hU_le : U ≤ W * E := by
      have hterm : ∀ r : Fin (n i.succ), (u r) ^ 2 ≤ (∑ j : Fin (n i.castSucc), (θ i).W r j ^ 2) * E := by
        intro r; dsimp only [u]; rw [sq_abs]; exact sum_mul_sq_le Finset.univ ((θ i).W r) (a - a')
      calc U ≤ ∑ r : Fin (n i.succ), (∑ j : Fin (n i.castSucc), (θ i).W r j ^ 2) * E :=
            Finset.sum_le_sum fun r _ => hterm r
        _ = W * E := by rw [← Finset.sum_mul]; rfl
    have hV_le : V ≤ Δ * R := by
      have hterm : ∀ r : Fin (n i.succ),
          (v r) ^ 2 ≤ ((∑ j : Fin (n i.castSucc), (φ i).W r j ^ 2) + (φ i).b r ^ 2) * R := by
        intro r; dsimp only [v]; rw [sq_abs]
        exact affine_cauchy_schwarz ((φ i).W r) a' ((φ i).b r)
      calc V ≤ ∑ r : Fin (n i.succ),
              ((∑ j : Fin (n i.castSucc), (φ i).W r j ^ 2) + (φ i).b r ^ 2) * R :=
            Finset.sum_le_sum fun r _ => hterm r
        _ = Δ * R := by rw [← Finset.sum_mul, Finset.sum_add_distrib]; rfl
    have hC_sq : C ^ 2 ≤ U * V := sum_mul_sq_le Finset.univ u v
    have hU_nn : 0 ≤ U := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hV_nn : 0 ≤ V := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hW_le_P : W ≤ P := by
      have h1 : W ≤ layerParamSq θ i := le_add_of_nonneg_right (sqNorm_nonneg _)
      exact le_trans h1 (Finset.single_le_sum (fun m _ => layerParamSq_nonneg θ m) (Finset.mem_univ i))
    have hR_le : R ≤ (P + 1) ^ i.val * (sqNorm x + 1) := by
      have h1 := activations_sqNorm_bound hLip hZero θ' x i.castSucc
      have h2 : (paramSqNorm θ' + 1) ^ i.val ≤ (P + 1) ^ i.val :=
        pow_le_pow_left₀ (add_nonneg (paramSqNorm_nonneg θ') zero_le_one) (by linarith) _
      exact le_trans h1 (mul_le_mul_of_nonneg_right h2 hX_nn)
    have hU_bound : U ≤ P * A * S := by
      calc U ≤ W * E := hU_le
        _ ≤ P * E := mul_le_mul_of_nonneg_right hW_le_P hE_nn
        _ ≤ P * (A * S) := mul_le_mul_of_nonneg_left ih hP_nn
        _ = P * A * S := by ring
    have hV_bound : V ≤ ((P + 1) ^ i.val * (sqNorm x + 1)) * Δ := by
      calc V ≤ Δ * R := hV_le
        _ ≤ Δ * ((P + 1) ^ i.val * (sqNorm x + 1)) := mul_le_mul_of_nonneg_left hR_le hΔ_nn
        _ = ((P + 1) ^ i.val * (sqNorm x + 1)) * Δ := by ring
    set B := (P + 1) ^ i.val * (sqNorm x + 1)
    have hB_nn : 0 ≤ B := mul_nonneg (pow_nonneg (by linarith) _) hX_nn
    have hcoeff_eq : P * A + B = ((P + 1) ^ (i.val + 1) - P ^ (i.val + 1)) * (sqNorm x + 1) := by
      dsimp only [A, B]; rw [pow_succ', pow_succ']; ring
    have hmain : U + 2 * C + V ≤ (P * A + B) * (S + Δ) := by
      have hUV_sq : (Real.sqrt U + Real.sqrt V) ^ 2 = U + 2 * (Real.sqrt U * Real.sqrt V) + V := by
        rw [add_sq, Real.sq_sqrt hU_nn, Real.sq_sqrt hV_nn]; ring
      have hC_le_sqrt : C ≤ Real.sqrt U * Real.sqrt V := by
        have h1 : C ≤ Real.sqrt (C ^ 2) := by
          rw [Real.sqrt_sq_eq_abs]; exact le_abs_self C
        exact le_trans h1 (by rw [← Real.sqrt_mul hU_nn]; exact Real.sqrt_le_sqrt hC_sq)
      have h1 : U + 2 * C + V ≤ (Real.sqrt (P * A * S) + Real.sqrt (B * Δ)) ^ 2 := by
        have hle_s : Real.sqrt U + Real.sqrt V ≤ Real.sqrt (P * A * S) + Real.sqrt (B * Δ) :=
          add_le_add (Real.sqrt_le_sqrt hU_bound) (Real.sqrt_le_sqrt hV_bound)
        have hsq := mul_self_le_mul_self (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)) hle_s
        rw [← sq, ← sq, hUV_sq] at hsq
        linarith
      have hcs2 : (Real.sqrt (P * A * S) + Real.sqrt (B * Δ)) ^ 2 ≤ (P * A + B) * (S + Δ) := by
        rw [add_sq, Real.sq_sqrt (mul_nonneg (mul_nonneg hP_nn hA_nn) hS_nn),
          Real.sq_sqrt (mul_nonneg hB_nn hΔ_nn)]
        have h2 : 2 * Real.sqrt (P * A * S) * Real.sqrt (B * Δ) ≤ P * A * Δ + B * S := by
          have hsq_nn : 0 ≤ (Real.sqrt (P * A * Δ) - Real.sqrt (B * S)) ^ 2 := sq_nonneg _
          rw [sub_sq, Real.sq_sqrt (mul_nonneg (mul_nonneg hP_nn hA_nn) hΔ_nn),
            Real.sq_sqrt (mul_nonneg hB_nn hS_nn)] at hsq_nn
          have heq_r : Real.sqrt (P * A * S) * Real.sqrt (B * Δ) =
              Real.sqrt (P * A * Δ) * Real.sqrt (B * S) := by
            rw [← Real.sqrt_mul (mul_nonneg (mul_nonneg hP_nn hA_nn) hS_nn),
              ← Real.sqrt_mul (mul_nonneg (mul_nonneg hP_nn hA_nn) hΔ_nn)]
            congr 1; ring
          linarith
        linarith
      exact le_trans h1 hcs2
    calc sqNorm (activations σ θ x i.succ - activations σ θ' x i.succ)
        ≤ U + 2 * C + V := hsum_uv
      _ ≤ (P * A + B) * (S + Δ) := hmain
      _ = ((P + 1) ^ i.succ.val - P ^ i.succ.val) * (sqNorm x + 1) *
            prefixParamSq φ i.succ.val := by
          change (P * A + B) * (S + Δ) =
            ((P + 1) ^ (i.val + 1) - P ^ (i.val + 1)) * (sqNorm x + 1) *
              prefixParamSq φ (i.val + 1)
          rw [hcoeff_eq, prefixParamSq_succ]

private lemma tanh_abs_sub_le : ∀ a b : ℝ, |Real.tanh a - Real.tanh b| ≤ |a - b| := by
  have hderiv : ∀ x : ℝ, HasDerivAt Real.tanh ((Real.cosh x) ^ 2)⁻¹ x := by
    intro x
    have hcosh : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
    have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hcosh
    have hid : (Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2 =
        (Real.cosh x ^ 2)⁻¹ := by
      have hcs : Real.cosh x ^ 2 - Real.sinh x ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq x
      rw [show Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x = 1 by nlinarith [hcs]]
      rw [one_div]
    rw [hid] at h
    exact h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun y => Real.tanh_eq_sinh_div_cosh y)
  intro a b
  have hbound : ∀ x ∈ (Set.univ : Set ℝ), ‖((Real.cosh x) ^ 2)⁻¹‖ ≤ (1 : ℝ) := by
    intro x _
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have hc1 : 1 ≤ Real.cosh x := Real.one_le_cosh x
    exact inv_le_one_of_one_le₀ (by nlinarith)
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := Real.tanh) (f' := fun x => ((Real.cosh x) ^ 2)⁻¹)
    (fun x _ => (hderiv x).hasDerivWithinAt) hbound convex_univ (Set.mem_univ b) (Set.mem_univ a)
  simpa [Real.norm_eq_abs, one_mul] using hmv

private lemma relu_abs_sub_le : ∀ a b : ℝ, |relu a - relu b| ≤ |a - b| := by
  intro a b
  unfold relu
  rcases le_total a 0 with ha | ha <;> rcases le_total b 0 with hb | hb
  · rw [max_eq_right ha, max_eq_right hb, sub_self, abs_zero]; exact abs_nonneg _
  · rw [max_eq_right ha, max_eq_left hb, zero_sub, abs_neg, abs_of_nonneg hb, abs_sub_comm a b]
    exact le_trans (by linarith) (le_abs_self (b - a))
  · rw [max_eq_left ha, max_eq_right hb, sub_zero, abs_of_nonneg ha]
    exact le_trans (by linarith) (le_abs_self (a - b))
  · rw [max_eq_left ha, max_eq_left hb]

/-- Three-point bump error on `x ∈ {-1, 0, 1}` with targets `(0, 1, 0)`. -/
def threePointBumpErr (f : ℝ → ℝ) : ℝ :=
  max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|))

private lemma monotone_one_unit_bump_ge_half {σ : ℝ → ℝ} (hmono : Monotone σ)
    (v w b c : ℝ) :
    (1 / 2 : ℝ) ≤ threePointBumpErr (fun x => v * σ (w * x + b) + c) := by
  set f : ℝ → ℝ := fun x => v * σ (w * x + b) + c
  have hbet : min (f (-1)) (f 1) ≤ f 0 ∧ f 0 ≤ max (f (-1)) (f 1) := by
    rcases le_total 0 w with hw | hw
    · have h1 : σ (w * (-1) + b) ≤ σ (w * 0 + b) := hmono (by linarith)
      have h2 : σ (w * 0 + b) ≤ σ (w * 1 + b) := hmono (by linarith)
      rcases le_total 0 v with hv | hv
      · have hf1 : f (-1) ≤ f 0 := by dsimp [f]; nlinarith
        have hf2 : f 0 ≤ f 1 := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_left _ _) hf1, le_trans hf2 (le_max_right _ _)⟩
      · have hf1 : f 0 ≤ f (-1) := by dsimp [f]; nlinarith
        have hf2 : f 1 ≤ f 0 := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_right _ _) hf2, le_trans hf1 (le_max_left _ _)⟩
    · have h1 : σ (w * 1 + b) ≤ σ (w * 0 + b) := hmono (by linarith)
      have h2 : σ (w * 0 + b) ≤ σ (w * (-1) + b) := hmono (by linarith)
      rcases le_total 0 v with hv | hv
      · have hf1 : f 1 ≤ f 0 := by dsimp [f]; nlinarith
        have hf2 : f 0 ≤ f (-1) := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_right _ _) hf1, le_trans hf2 (le_max_left _ _)⟩
      · have hf1 : f 0 ≤ f 1 := by dsimp [f]; nlinarith
        have hf2 : f (-1) ≤ f 0 := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_left _ _) hf2, le_trans hf1 (le_max_right _ _)⟩
  have hle_max : f 0 ≤ max (|f (-1)|) (|f 1|) :=
    le_trans hbet.2 (max_le_max (le_abs_self _) (le_abs_self _))
  unfold threePointBumpErr
  rcases le_total (f 0) (1 / 2) with h | h
  · have h1 : 1 / 2 ≤ |f 0 - 1| := by rw [abs_of_nonpos (by linarith)]; linarith
    exact le_trans h1 (le_trans (le_max_left _ _) (le_max_right _ _))
  · rcases le_total (|f (-1)|) (|f 1|) with hm | hm
    · rw [max_eq_right hm] at hle_max
      have h1 : 1 / 2 ≤ |f 1 - 0| := by simpa using le_trans h hle_max
      exact le_trans h1 (le_trans (le_max_right _ _) (le_max_right _ _))
    · rw [max_eq_left hm] at hle_max
      have h1 : 1 / 2 ≤ |f (-1) - 0| := by simpa using le_trans h hle_max
      exact le_trans h1 (le_max_left _ _)

private lemma tanh_three_gt : 31 / 32 < Real.tanh 3 := by
  have hexp3 : (10 : ℝ) ≤ Real.exp 3 := by
    have h1 := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 3 by norm_num) 4
    simp [Finset.sum_range_succ, Nat.factorial] at h1
    linarith
  have hexp6 : (100 : ℝ) ≤ Real.exp 6 := by
    have hsq : Real.exp 6 = Real.exp 3 * Real.exp 3 := by
      rw [← Real.exp_add]; norm_num
    rw [hsq]; nlinarith
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos : 0 < Real.exp 3 + Real.exp (-3) := by positivity
  have hneg : Real.exp (-3) = (Real.exp 3)⁻¹ := Real.exp_neg 3
  have hexp3_pos : 0 < Real.exp 3 := Real.exp_pos 3
  have hmul : (Real.exp 3 - Real.exp (-3)) / 2 / ((Real.exp 3 + Real.exp (-3)) / 2) =
      (Real.exp 6 - 1) / (Real.exp 6 + 1) := by
    have h6 : Real.exp 6 = Real.exp 3 * Real.exp 3 := by rw [← Real.exp_add]; norm_num
    rw [hneg, h6]; field_simp [hexp3_pos.ne']
  rw [hmul, lt_div_iff₀ (by positivity : (0 : ℝ) < Real.exp 6 + 1)]
  linarith

/-- **Theorem 1.3 (Arbitrary-Depth Spectral Truncation and Function-Space Converse)**:
1. **Activation Scope**: Both `Real.tanh` and `relu` are 1-Lipschitz with `σ 0 = 0`, whereas the
   Gaussian bump `exp(-z²)` fails `σ 0 = 0`.
2. **(A) Direct Arbitrary-Depth Bound**: For any 1-Lipschitz `σ` with `σ 0 = 0`, any depth `L`,
   and any truncation `θ'` with `paramSqNorm θ' ≤ paramSqNorm θ` (in particular any orthogonal
   projection `θ' = P_{U_m}(θ)`), every input `x` and output coordinate `o` satisfy
   `(eval σ θ x o - eval σ θ' x o)² ≤ ((‖θ‖² + 1)^{L+1} - (‖θ‖²)^{L+1}) (‖x‖² + 1) ‖θ - θ'‖²`.
3. **(B) Function-Space Converse (`M₀ ⊂neq_{fn} M₁`)**:
   - Every monotone 1-unit network (`tanh` or `relu`) incurs `≥ 1/2` error on the 3-point bump.
   - Two-unit networks (`M₁`) achieve exact `0` error for `relu` and `< 1/32` error for `Real.tanh`.
   - Quantitative tail lower bound: if `θ'` lies in the 1-unit monotone family (`err(θ') ≥ 1/2`)
     and `θ` achieves `err < 1/2` at depth `L = 1` with `paramSqNorm θ' ≤ paramSqNorm θ`, then
     `(1/2 - err)² ≤ 2 * (2 * paramSqNorm θ + 1) * paramSqNorm (paramSub θ θ')`.
   - Non-monotone Gaussian bump achieves `0` error inside `M₀`. -/
theorem theorem_1_3_spectral_truncation_and_converse :
    -- 1. Activation scope
    ((∀ a b, |Real.tanh a - Real.tanh b| ≤ |a - b|) ∧ Real.tanh 0 = 0 ∧
     (∀ a b, |relu a - relu b| ≤ |a - b|) ∧ relu 0 = 0 ∧
     Real.exp (-(0 : ℝ) ^ 2) ≠ 0) ∧
    -- 2. (A) Direct arbitrary-depth L spectral truncation bound
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ},
      (∀ a b, |σ a - σ b| ≤ |a - b|) → σ 0 = 0 →
      ∀ (θ θ' : Params n), paramSqNorm θ' ≤ paramSqNorm θ →
      ∀ (x : Fin (n 0) → ℝ) (o : Fin (n (Fin.last (L + 1)))),
        (eval σ θ x o - eval σ θ' x o) ^ 2 ≤
          ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * paramSqNorm (paramSub θ θ')) ∧
    -- 3. (B) Function-space separation converse (monotone M₀ vs M₁, tail lower bound, Gaussian exclusion)
    ((∀ {σ : ℝ → ℝ}, Monotone σ → ∀ v w b c,
        (1 / 2 : ℝ) ≤ threePointBumpErr (fun x => v * σ (w * x + b) + c)) ∧
     (∃ v₁ w₁ b₁ v₂ w₂ b₂ c : ℝ,
        threePointBumpErr (fun x => v₁ * relu (w₁ * x + b₁) + v₂ * relu (w₂ * x + b₂) + c) = 0) ∧
     (∃ v₁ w₁ b₁ v₂ w₂ b₂ c : ℝ,
        threePointBumpErr
          (fun x => v₁ * Real.tanh (w₁ * x + b₁) + v₂ * Real.tanh (w₂ * x + b₂) + c) < 1 / 32) ∧
     (∀ {n : Fin 3 → ℕ} {σ : ℝ → ℝ} (_hn0 : n 0 = 1) (hn2 : n (Fin.last 2) = 1),
        (∀ a b, |σ a - σ b| ≤ |a - b|) → σ 0 = 0 →
        ∀ (θ θ' : Params n), paramSqNorm θ' ≤ paramSqNorm θ →
        let f : ℝ → ℝ := fun a => eval σ θ (fun _ => a) ⟨0, by rw [hn2]; exact Nat.zero_lt_one⟩
        let f' : ℝ → ℝ := fun a => eval σ θ' (fun _ => a) ⟨0, by rw [hn2]; exact Nat.zero_lt_one⟩
        (1 / 2 : ℝ) ≤ threePointBumpErr f' →
        threePointBumpErr f < 1 / 2 →
          (1 / 2 - threePointBumpErr f) ^ 2 ≤
            2 * (2 * paramSqNorm θ + 1) * paramSqNorm (paramSub θ θ')) ∧
     threePointBumpErr (fun x => Real.exp (-(x ^ 2))) < 1 / 2) := by
  have hdirect : ∀ {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ},
      (∀ a b, |σ a - σ b| ≤ |a - b|) → σ 0 = 0 →
      ∀ (θ θ' : Params n), paramSqNorm θ' ≤ paramSqNorm θ →
      ∀ (x : Fin (n 0) → ℝ) (o : Fin (n (Fin.last (L + 1)))),
        (eval σ θ x o - eval σ θ' x o) ^ 2 ≤
          ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * paramSqNorm (paramSub θ θ') := by
    intro L n σ hLip hZero θ θ' hnorm x o
    have h1 := activations_diff_sqNorm_bound hLip hZero θ θ' hnorm x (Fin.last (L + 1))
    have hcoord : (eval σ θ x o - eval σ θ' x o) ^ 2 ≤
        sqNorm (activations σ θ x (Fin.last (L + 1)) - activations σ θ' x (Fin.last (L + 1))) := by
      simpa [eval, sqNorm, Pi.sub_apply] using
        Finset.single_le_sum
          (f := fun r => (activations σ θ x (Fin.last (L + 1)) r -
            activations σ θ' x (Fin.last (L + 1)) r) ^ 2)
          (fun r _ => sq_nonneg _) (Finset.mem_univ o)
    have hpref : prefixParamSq (paramSub θ θ') (Fin.last (L + 1)).val ≤
        paramSqNorm (paramSub θ θ') :=
      prefixParamSq_le_paramSqNorm _ _
    have hcoeff_nn : 0 ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) * (sqNorm x + 1) :=
      mul_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ (paramSqNorm_nonneg θ) (by linarith) _))
        (add_nonneg (sqNorm_nonneg x) zero_le_one)
    calc (eval σ θ x o - eval σ θ' x o) ^ 2
        ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * prefixParamSq (paramSub θ θ') (L + 1) := le_trans hcoord h1
      _ ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * paramSqNorm (paramSub θ θ') :=
          mul_le_mul_of_nonneg_left hpref hcoeff_nn
  refine ⟨⟨tanh_abs_sub_le, Real.tanh_zero, relu_abs_sub_le, by simp [relu], by simp⟩,
    hdirect, ⟨fun hmono v w b c => monotone_one_unit_bump_ge_half hmono v w b c, ?_, ?_, ?_, ?_⟩⟩
  · -- ReLU 2-unit exact bump: 1 - relu(x) - relu(-x)
    refine ⟨-1, 1, 0, -1, -1, 0, 1, ?_⟩
    unfold threePointBumpErr relu
    norm_num
  · -- tanh 2-unit near-exact bump: (1/2) (tanh(6x + 3) - tanh(6x - 3))
    refine ⟨1 / 2, 6, 3, -1 / 2, 6, -3, 0, ?_⟩
    have h3 : 31 / 32 < Real.tanh 3 := tanh_three_gt
    have h9 : Real.tanh 3 < Real.tanh 9 := by
      have hsub : Real.tanh 9 - Real.tanh 3 =
          Real.sinh 6 / (Real.cosh 9 * Real.cosh 3) := by
        rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh]
        have h1 : Real.cosh 9 ≠ 0 := (Real.cosh_pos 9).ne'
        have h2 : Real.cosh 3 ≠ 0 := (Real.cosh_pos 3).ne'
        rw [div_sub_div _ _ h1 h2]
        have hs : Real.sinh 9 * Real.cosh 3 - Real.cosh 9 * Real.sinh 3 = Real.sinh 6 := by
          have := Real.sinh_sub 9 3
          norm_num at this; linarith
        rw [hs]
      have hsinh6 : 0 < Real.sinh 6 := by
        rw [Real.sinh_eq]
        have : Real.exp (-6) < Real.exp 6 := Real.exp_lt_exp.mpr (by norm_num)
        linarith
      have hpos : 0 < Real.sinh 6 / (Real.cosh 9 * Real.cosh 3) :=
        div_pos hsinh6 (mul_pos (Real.cosh_pos 9) (Real.cosh_pos 3))
      linarith
    have hlt1 : Real.tanh 9 < 1 := by
      rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos 9)]
      rw [Real.sinh_eq, Real.cosh_eq]
      have : 0 < Real.exp (-9) := Real.exp_pos (-9)
      linarith
    have h3lt1 : Real.tanh 3 < 1 := lt_trans h9 hlt1
    unfold threePointBumpErr
    refine max_lt ?_ (max_lt ?_ ?_)
    · dsimp only
      have hv : (1 / 2 : ℝ) * Real.tanh (6 * (-1) + 3) + (-1 / 2) * Real.tanh (6 * (-1) + -3) + 0 =
          (1 / 2) * (Real.tanh 9 - Real.tanh 3) := by
        have hm3 : Real.tanh (6 * (-1) + 3) = -Real.tanh 3 := by
          rw [show (6 * (-1) + 3 : ℝ) = -3 by norm_num, Real.tanh_neg]
        have hm9 : Real.tanh (6 * (-1) + -3) = -Real.tanh 9 := by
          rw [show (6 * (-1) + -3 : ℝ) = -9 by norm_num, Real.tanh_neg]
        rw [hm3, hm9]; ring
      rw [hv, sub_zero, abs_of_pos (by linarith)]; linarith
    · dsimp only
      have hv : (1 / 2 : ℝ) * Real.tanh (6 * 0 + 3) + (-1 / 2) * Real.tanh (6 * 0 + -3) + 0 =
          Real.tanh 3 := by
        have hm3 : Real.tanh (6 * 0 + -3) = -Real.tanh 3 := by
          rw [show (6 * 0 + -3 : ℝ) = -3 by norm_num, Real.tanh_neg]
        have hp3 : Real.tanh (6 * 0 + 3) = Real.tanh 3 := by norm_num
        rw [hp3, hm3]; ring
      rw [hv, abs_of_neg (by linarith)]; linarith
    · dsimp only
      have hv : (1 / 2 : ℝ) * Real.tanh (6 * 1 + 3) + (-1 / 2) * Real.tanh (6 * 1 + -3) + 0 =
          (1 / 2) * (Real.tanh 9 - Real.tanh 3) := by
        have hp9 : Real.tanh (6 * 1 + 3) = Real.tanh 9 := by norm_num
        have hp3 : Real.tanh (6 * 1 + -3) = Real.tanh 3 := by norm_num
        rw [hp9, hp3]; ring
      rw [hv, sub_zero, abs_of_pos (by linarith)]; linarith
  · -- Quantitative Parseval tail lower bound at depth L = 1
    intro n σ hn0 hn2 hLip hZero θ θ' hnorm f f' hf' hf
    have hpt : ∀ a ∈ ({-1, 0, 1} : Finset ℝ),
        (f a - f' a) ^ 2 ≤ 2 * (2 * paramSqNorm θ + 1) * paramSqNorm (paramSub θ θ') := by
      intro a ha
      have hsq : sqNorm (fun _ : Fin (n 0) => a) ≤ 1 := by
        unfold sqNorm
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, hn0, one_nsmul]
        simp only [Finset.mem_insert, Finset.mem_singleton] at ha
        rcases ha with rfl | rfl | rfl <;> norm_num
      have hbd := hdirect hLip hZero θ θ' hnorm (fun _ => a) ⟨0, by rw [hn2]; exact Nat.zero_lt_one⟩
      have hpoly : (paramSqNorm θ + 1) ^ (1 + 1) - (paramSqNorm θ) ^ (1 + 1) =
          2 * paramSqNorm θ + 1 := by ring
      rw [hpoly] at hbd
      have hmul : (2 * paramSqNorm θ + 1) * (sqNorm (fun _ : Fin (n 0) => a) + 1) ≤
          2 * (2 * paramSqNorm θ + 1) := by
        have hnn : 0 ≤ 2 * paramSqNorm θ + 1 := by linarith [paramSqNorm_nonneg θ]
        nlinarith
      exact le_trans hbd (mul_le_mul_of_nonneg_right hmul (paramSqNorm_nonneg _))
    have hdiff_le : ∀ a y : ℝ, a ∈ ({-1, 0, 1} : Finset ℝ) →
        |f' a - y| - |f a - y| ≤ |f a - f' a| := by
      intro a y _
      have htri : |f' a - y| ≤ |f' a - f a| + |f a - y| := by
        simpa [sub_add_sub_cancel] using abs_add_le (f' a - f a) (f a - y)
      rw [abs_sub_comm (f' a) (f a)] at htri
      linarith
    have hex : ∃ a ∈ ({-1, 0, 1} : Finset ℝ), 1 / 2 - threePointBumpErr f ≤ |f a - f' a| := by
      unfold threePointBumpErr at hf' ⊢
      rcases le_max_iff.mp hf' with h1 | h23
      · refine ⟨-1, by simp, ?_⟩
        have hle := hdiff_le (-1) 0 (by simp)
        have hfm : |f (-1) - 0| ≤ max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|)) := le_max_left _ _
        linarith
      · rcases le_max_iff.mp h23 with h2 | h3
        · refine ⟨0, by simp, ?_⟩
          have hle := hdiff_le 0 1 (by simp)
          have hfm : |f 0 - 1| ≤ max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|)) :=
            le_trans (le_max_left _ _) (le_max_right _ _)
          linarith
        · refine ⟨1, by simp, ?_⟩
          have hle := hdiff_le 1 0 (by simp)
          have hfm : |f 1 - 0| ≤ max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|)) :=
            le_trans (le_max_right _ _) (le_max_right _ _)
          linarith
    rcases hex with ⟨a, ha, hgap⟩
    have hsq := mul_self_le_mul_self (by linarith) hgap
    rw [← sq, ← sq, sq_abs] at hsq
    exact le_trans hsq (hpt a ha)
  · -- Gaussian bump counterexample: exp(-x²) achieves < 1/2 error (at x = ±1, exp(-1) < 1/2)
    have hexp1 : (2 : ℝ) < Real.exp 1 := by
      have h1 := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 1 by norm_num) 3
      simp [Finset.sum_range_succ, Nat.factorial] at h1
      linarith
    have hexp_neg : Real.exp (-1) < 1 / 2 := by
      rw [Real.exp_neg, inv_lt_comm₀ (Real.exp_pos 1) (by norm_num)]
      linarith
    unfold threePointBumpErr
    refine max_lt ?_ (max_lt ?_ ?_)
    · dsimp only
      rw [show -((-1 : ℝ) ^ 2) = -1 by norm_num, sub_zero, abs_of_pos (Real.exp_pos (-1))]
      exact hexp_neg
    · norm_num
    · dsimp only
      rw [show -((1 : ℝ) ^ 2) = -1 by norm_num, sub_zero, abs_of_pos (Real.exp_pos (-1))]
      exact hexp_neg

/-! ## Section 4: Arbitrary-Depth Rational Effective-Rate Law (Theorem 1.4) -/

/-- Layer-`i` weight effective rate `c_i / c_{i+1}` induced by Kronecker copy multiplicities `c`. -/
def kroneckerWeightRate {L : ℕ} (c : Fin (L + 2) → ℕ) (i : Fin (L + 1)) : ℝ :=
  (c i.castSucc : ℝ) / (c i.succ : ℝ)

/-- Layer-`i` bias effective rate `1 / c_{i+1}` induced by Kronecker copy multiplicities `c`. -/
def kroneckerBiasRate {L : ℕ} (c : Fin (L + 2) → ℕ) (i : Fin (L + 1)) : ℝ :=
  (1 : ℝ) / (c i.succ : ℝ)

/-- Arbitrary-depth Kronecker copy embedding `Params n → Params (fun i => c i * n i)`:
copies incoming activations `c_i` times and averages incoming weights by `(c_i)⁻¹`. -/
def kroneckerEmbed {L : ℕ} {n : Fin (L + 2) → ℕ} (c : Fin (L + 2) → ℕ)
    (_hc : ∀ i, 0 < c i) (θ : Params n) : Params (fun i => c i * n i) :=
  fun i =>
    { W := fun r k =>
        (c i.castSucc : ℝ)⁻¹ *
          (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨k.val / c i.castSucc, Nat.div_lt_of_lt_mul k.isLt⟩
      b := fun r => (θ i).b ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ }

private def kronEquiv (m a : ℕ) (hm : 0 < m) : Fin a × Fin m ≃ Fin (m * a) where
  toFun p := ⟨m * p.1.val + p.2.val, by
    have h1 : p.1.val + 1 ≤ a := p.1.isLt
    have h2 : p.2.val < m := p.2.isLt
    nlinarith⟩
  invFun j := (⟨j.val / m, Nat.div_lt_of_lt_mul j.isLt⟩, ⟨j.val % m, Nat.mod_lt j.val hm⟩)
  left_inv p := by
    rcases p with ⟨t, q⟩
    ext
    · dsimp
      rw [Nat.mul_add_div hm, Nat.div_eq_of_lt q.isLt, add_zero]
    · dsimp
      rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
  right_inv j := by
    ext; dsimp; exact Nat.div_add_mod j.val m

private lemma kroneckerEmbed_activations {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ i, 0 < c i) (hc0 : c 0 = 1)
    (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ) :
    ∀ (t : Fin (L + 2)) (r : Fin (c t * n t)),
      activations σ (kroneckerEmbed c hc θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) t r =
      activations σ θ x t ⟨r.val / c t, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  intro t
  induction t using Fin.induction with
  | zero =>
    intro r
    change x ⟨r.val, _⟩ = x ⟨r.val / c 0, _⟩
    congr 1; ext; simp [hc0]
  | succ i ih =>
    intro r
    rw [activations_succ, activations_succ]
    have hdot : (kroneckerEmbed c hc θ i).W r ⬝ᵥ
          activations σ (kroneckerEmbed c hc θ)
            (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc =
        (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ ⬝ᵥ
          activations σ θ x i.castSucc := by
      unfold dotProduct
      rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp]
      rw [Fintype.sum_prod_type]
      have hc_ne : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
      calc ∑ k : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
              (kroneckerEmbed c hc θ i).W r (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, q)) *
                activations σ (kroneckerEmbed c hc θ)
                  (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc
                  (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, q))
          = ∑ k : Fin (n i.castSucc), ∑ _q : Fin (c i.castSucc),
              ((c i.castSucc : ℝ)⁻¹ *
                ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ k *
                  activations σ θ x i.castSucc k)) := by
            refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun q _ => ?_
            rw [ih]
            have hdiv : (c i.castSucc * k.val + q.val) / c i.castSucc = k.val := by
              rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt q.isLt, add_zero]
            simp only [kroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
            have hidx : (⟨(c i.castSucc * k.val + q.val) / c i.castSucc,
                Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, q)).isLt⟩ :
                Fin (n i.castSucc)) = k := Fin.ext hdiv
            rw [hidx]; ring
        _ = ∑ k : Fin (n i.castSucc),
              (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ k *
                activations σ θ x i.castSucc k := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [hc_ne]
    rw [hdot]
    rfl

private lemma kroneckerEmbed_frobSq {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ i, 0 < c i) (θ : Params n) (i : Fin (L + 1)) :
    frobSq (kroneckerEmbed c hc θ i).W * kroneckerWeightRate c i = frobSq (θ i).W ∧
    sqNorm (kroneckerEmbed c hc θ i).b * kroneckerBiasRate c i = sqNorm (θ i).b := by
  have hci : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
  have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
  constructor
  · have hW : frobSq (kroneckerEmbed c hc θ i).W =
        ((c i.succ : ℝ) / (c i.castSucc : ℝ)) * frobSq (θ i).W := by
      unfold frobSq frobNormSq
      rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
      simp_rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
        Fintype.sum_prod_type]
      have hterm : ∀ (r : Fin (n i.succ)) (qr : Fin (c i.succ))
          (k : Fin (n i.castSucc)) (qk : Fin (c i.castSucc)),
          ((kroneckerEmbed c hc θ i).W
            (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr))
            (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, qk))) ^ 2 =
            ((c i.castSucc : ℝ)⁻¹) ^ 2 * ((θ i).W r k) ^ 2 := by
        intro r qr k qk
        have hdivr : (c i.succ * r.val + qr.val) / c i.succ = r.val := by
          rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
        have hdivk : (c i.castSucc * k.val + qk.val) / c i.castSucc = k.val := by
          rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt qk.isLt, add_zero]
        simp only [kroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
        have hir : (⟨(c i.succ * r.val + qr.val) / c i.succ,
            Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr)).isLt⟩ :
            Fin (n i.succ)) = r := Fin.ext hdivr
        have hik : (⟨(c i.castSucc * k.val + qk.val) / c i.castSucc,
            Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, qk)).isLt⟩ :
            Fin (n i.castSucc)) = k := Fin.ext hdivk
        rw [hir, hik, mul_pow]
      simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        ← Finset.mul_sum]
      field_simp [hci]
    rw [hW, kroneckerWeightRate]
    field_simp [hci, hcs]
  · have hb : sqNorm (kroneckerEmbed c hc θ i).b = (c i.succ : ℝ) * sqNorm (θ i).b := by
      unfold sqNorm
      rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
      have hterm : ∀ (r : Fin (n i.succ)) (qr : Fin (c i.succ)),
          ((kroneckerEmbed c hc θ i).b
            (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr))) ^ 2 = ((θ i).b r) ^ 2 := by
        intro r qr
        have hdivr : (c i.succ * r.val + qr.val) / c i.succ = r.val := by
          rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
        simp only [kroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
        have hir : (⟨(c i.succ * r.val + qr.val) / c i.succ,
            Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr)).isLt⟩ :
            Fin (n i.succ)) = r := Fin.ext hdivr
        rw [hir]
      simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        ← Finset.mul_sum]
    rw [hb, kroneckerBiasRate]
    field_simp [hcs]

/-- **Theorem 1.4 (Arbitrary-Depth Rational Effective-Rate Law and Dense `ℚ_{>0}` Scale Group)**:
1. **Universal Effective-Rate Law (`tanh` & `relu`, arbitrary depth `L`)**:
   Kronecker copying with positive multiplicities `c` (`c 0 = c (L+1) = 1`) preserves represented
   functions identically for every activation `σ` and obeys the exact pullback metric identities
   `‖W_wide‖_F² · (c_i / c_{i+1}) = ‖W_narrow‖_F²` and `‖b_wide‖₂² · (1 / c_{i+1}) = ‖b_narrow‖₂²`.
2. **Dense `ℚ_{>0}` at depth `L = 2`**: Every positive rational `r : ℚ` (`0 < r`) is realized as
   the middle-layer weight effective rate `kroneckerWeightRate c 1 = (r : ℝ)` via `c = ![1, p, q, 1]`.
3. **Algebraic Impossibility at depth `L = 1`**: No depth-`1` copy embedding (`c 0 = c 2 = 1`)
   can realize rate `2 / 3` on any layer weight or bias. -/
theorem theorem_1_4_rational_effective_rate_law :
    -- 1. Universal function preservation and pullback effective-rate law at arbitrary depth L
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} (c : Fin (L + 2) → ℕ)
      (hc : ∀ i, 0 < c i) (hc0 : c 0 = 1) (hcL : c (Fin.last (L + 1)) = 1)
      (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
      (o : Fin (c (Fin.last (L + 1)) * n (Fin.last (L + 1)))),
        eval σ (kroneckerEmbed c hc θ) (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) o =
          eval σ θ x ⟨o.val, by simpa [hcL] using o.isLt⟩) ∧
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} (c : Fin (L + 2) → ℕ)
      (hc : ∀ i, 0 < c i) (θ : Params n) (i : Fin (L + 1)),
        frobSq (kroneckerEmbed c hc θ i).W * kroneckerWeightRate c i = frobSq (θ i).W ∧
        sqNorm (kroneckerEmbed c hc θ i).b * kroneckerBiasRate c i = sqNorm (θ i).b) ∧
    -- 2. Dense Q_{>0} realization at depth L = 2
    (∀ r : ℚ, 0 < r →
      ∃ c : Fin 4 → ℕ, (∀ i, 0 < c i) ∧ c 0 = 1 ∧ c (Fin.last 3) = 1 ∧
        kroneckerWeightRate c 1 = (r : ℝ)) ∧
    -- 3. Impossibility of rate 2/3 at depth L = 1
    (∀ c : Fin 3 → ℕ, (∀ i, 0 < c i) → c 0 = 1 → c (Fin.last 2) = 1 →
      ∀ i : Fin 2, kroneckerWeightRate c i ≠ 2 / 3 ∧ kroneckerBiasRate c i ≠ 2 / 3) := by
  refine ⟨?_, fun c hc θ i => kroneckerEmbed_frobSq c hc θ i, ?_, ?_⟩
  · intro L n c hc hc0 hcL σ θ x o
    unfold eval
    rw [kroneckerEmbed_activations c hc hc0 σ θ x (Fin.last (L + 1)) o]
    congr 1; ext; simp [hcL]
  · intro r hr
    let p : ℕ := r.num.toNat
    let q : ℕ := r.den
    have hp_pos : 0 < p := by
      have hnum : (0 : ℤ) < r.num := Rat.num_pos.mpr hr
      omega
    have hq_pos : 0 < q := r.pos
    refine ⟨![1, p, q, 1], ?_, rfl, rfl, ?_⟩
    · intro i; fin_cases i <;> simp [hp_pos, hq_pos]
    · unfold kroneckerWeightRate
      change (p : ℝ) / (q : ℝ) = (r : ℝ)
      have hp_int : (p : ℤ) = r.num := Int.toNat_of_nonneg (Rat.num_pos.mpr hr).le
      rw [Rat.cast_def]
      have hpR : (p : ℝ) = (r.num : ℝ) := by exact_mod_cast hp_int
      rw [hpR]
  · intro c hc hc0 hc2 i
    have h1 : 0 < c 1 := hc 1
    fin_cases i
    · unfold kroneckerWeightRate kroneckerBiasRate
      change (c 0 : ℝ) / (c 1 : ℝ) ≠ 2 / 3 ∧ (1 : ℝ) / (c 1 : ℝ) ≠ 2 / 3
      rw [hc0]
      have hne : (1 : ℝ) / (c 1 : ℝ) ≠ 2 / 3 := by
        intro h
        have hc1_ne : (c 1 : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr h1.ne'
        have hnat : 2 * c 1 = 3 := by
          have hreal : (2 : ℝ) * (c 1 : ℝ) = 3 := by
            have := (div_eq_div_iff hc1_ne (by norm_num : (3 : ℝ) ≠ 0)).mp h
            linarith
          exact_mod_cast hreal
        omega
      exact ⟨by simpa using hne, hne⟩
    · unfold kroneckerWeightRate kroneckerBiasRate
      change (c 1 : ℝ) / (c 2 : ℝ) ≠ 2 / 3 ∧ (1 : ℝ) / (c 2 : ℝ) ≠ 2 / 3
      have hc2' : c 2 = 1 := hc2
      rw [hc2']
      constructor
      · intro h
        have hnat : 3 * c 1 = 2 := by
          have hreal : (3 : ℝ) * (c 1 : ℝ) = 2 := by
            simp only [Nat.cast_one, div_one] at h
            linarith
          exact_mod_cast hreal
        omega
      · norm_num

/-! ## Section 5: Cancellation Tension, EoS Compactification, and Generic Bounds (Theorem 1.5) -/

/-- The unbounded `k`-way Cancellation-Copy (CC) affine hyperplane `𝒜_k = {a ∈ ℝ^k | ∑ j, a j = 1}`. -/
def IsCCAlloc {k : ℕ} (a : Fin k → ℝ) : Prop := ∑ j : Fin k, a j = 1

/-- Symmetric Kronecker allocation `a^K = (1/k) 1_k`. -/
def kroneckerAlloc (k : ℕ) : Fin k → ℝ := fun _ => (1 : ℝ) / (k : ℝ)

/-- Deviation from Kronecker: `Δa = a - a^K`. -/
def allocDev {k : ℕ} (a : Fin k → ℝ) : Fin k → ℝ := fun j => a j - (1 : ℝ) / (k : ℝ)

/-- Scalar Cancellation Tension `τ_k(a) := ∑ j, (a j)² = ‖a‖₂²`. -/
def cancellationTension {k : ℕ} (a : Fin k → ℝ) : ℝ := sqNorm a

/-- Vector sum `v_sum = ∑ j, V j` across `k` outgoing readout vectors. -/
def vecSum {k d_out : ℕ} (V : Fin k → Fin d_out → ℝ) : Fin d_out → ℝ :=
  fun c => ∑ j : Fin k, V j c

/-- General-dimension vector Cancellation Tension `τ_k(V) := (∑ j, ‖V j‖₂²) / ‖∑ j, V j‖₂²`. -/
def vecTension {k d_out : ℕ} (V : Fin k → Fin d_out → ℝ) : ℝ :=
  (∑ j : Fin k, sqNorm (V j)) / sqNorm (vecSum V)

/-- ReLU `(α, 1/α)` rescaling fiber top sharpness `max(α² λ_v, α⁻² λ_w)`. -/
def reluScaleSharpness (lam_v lam_w α : ℝ) : ℝ :=
  max (α ^ 2 * lam_v) (α⁻¹ ^ 2 * lam_w)

/-- Embed an incoming-weight perturbation `u : Fin d_in → ℝ` into unit block `j`. -/
def embedUnit {k d_in : ℕ} (j : Fin k) (u : Fin d_in → ℝ) : Fin k × Fin d_in → ℝ :=
  fun p => if p.1 = j then u p.2 else 0

/-- Stacked `k`-unit incoming Gauss–Newton quadratic form
`(1/m) ∑_s z_sᵀ H_z(s) z_s` where `z_s = ∑_j σ'(j, s) (U_j · X_s) V_j`. -/
def gnQuadForm {k m d_out d_in : ℕ}
    (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
    (X : Fin m → Fin d_in → ℝ)
    (V : Fin k → Fin d_out → ℝ)
    (σ' : Fin k → Fin m → ℝ)
    (U : Fin k × Fin d_in → ℝ) : ℝ :=
  (1 / (m : ℝ)) * ∑ s : Fin m,
    let z : Fin d_out → ℝ := fun c =>
      ∑ j : Fin k, V j c * σ' j s * ((fun i => U (j, i)) ⬝ᵥ X s)
    z ⬝ᵥ (H_z s *ᵥ z)

/-- Narrow single-unit incoming Gauss–Newton quadratic form along direction `u`. -/
def narrowGNQuadForm {m d_out d_in : ℕ}
    (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
    (X : Fin m → Fin d_in → ℝ)
    (v : Fin d_out → ℝ) (σ'_star : Fin m → ℝ) (u : Fin d_in → ℝ) : ℝ :=
  (1 / (m : ℝ)) * ∑ s : Fin m,
    (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2

private lemma cc_pythagorean {k : ℕ} (hk : 0 < k) {a : Fin k → ℝ} (ha : IsCCAlloc a) :
    cancellationTension a = (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) := by
  have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have ha' : ∑ j : Fin k, a j = 1 := ha
  have hdev_sum : ∑ j : Fin k, allocDev a j = 0 := by
    simp only [allocDev, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    rw [ha']
    field_simp [hkR]
    ring
  unfold cancellationTension sqNorm
  have hexp : ∀ j : Fin k, (a j) ^ 2 =
      ((1 : ℝ) / (k : ℝ)) ^ 2 + 2 * ((1 : ℝ) / (k : ℝ)) * allocDev a j + (allocDev a j) ^ 2 := by
    intro j; unfold allocDev; ring
  calc ∑ j : Fin k, (a j) ^ 2
      = (∑ _j : Fin k, ((1 : ℝ) / (k : ℝ)) ^ 2) +
          2 * ((1 : ℝ) / (k : ℝ)) * (∑ j : Fin k, allocDev a j) +
          ∑ j : Fin k, (allocDev a j) ^ 2 := by
        simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum]
    _ = (1 : ℝ) / (k : ℝ) + ∑ j : Fin k, (allocDev a j) ^ 2 := by
        rw [hdev_sum, mul_zero, add_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul]
        field_simp [hkR]

private lemma sqNormProd_kron {k d : ℕ} (a : Fin k → ℝ) (u : Fin d → ℝ) :
    sqNormProd (fun p : Fin k × Fin d => a p.1 * u p.2) = sqNorm a * sqNorm u := by
  unfold sqNormProd sqNorm
  rw [Fintype.sum_prod_type]
  simp_rw [mul_pow, ← Finset.mul_sum, ← Finset.sum_mul]

private lemma sqNormProd_embedUnit {k d : ℕ} (j : Fin k) (u : Fin d → ℝ) :
    sqNormProd (embedUnit j u) = sqNorm u := by
  unfold sqNormProd embedUnit sqNorm
  rw [Fintype.sum_prod_type]
  calc ∑ i : Fin k, ∑ r : Fin d, (if i = j then u r else 0) ^ 2
      = ∑ i : Fin k, if i = j then ∑ r : Fin d, (u r) ^ 2 else 0 :=
        Finset.sum_congr rfl fun i _ => by by_cases hi : i = j <;> simp [hi]
    _ = ∑ r : Fin d, (u r) ^ 2 := by simp

private lemma vecTension_ccV {k d_out : ℕ} {a : Fin k → ℝ} (ha : IsCCAlloc a)
    {v : Fin d_out → ℝ} (hv : v ≠ 0) :
    vecTension (fun j => a j • v) = cancellationTension a := by
  unfold vecTension cancellationTension
  have ha' : ∑ j : Fin k, a j = 1 := ha
  have hsum : vecSum (fun j => a j • v) = v := by
    ext c
    simp only [vecSum, Pi.smul_apply, smul_eq_mul, ← Finset.sum_mul]
    rw [ha', one_mul]
  rw [hsum]
  have hnum : ∑ j : Fin k, sqNorm (a j • v) = sqNorm a * sqNorm v := by
    simp_rw [sqNorm_smul, ← Finset.sum_mul]; rfl
  rw [hnum, mul_div_cancel_right₀ _ ((sqNorm_pos_iff v).mpr hv).ne']

private lemma psd_quad_cauchy_schwarz {d : ℕ} (H : Matrix (Fin d) (Fin d) ℝ)
    (hsymm : H.IsSymm) (hpsd : ∀ z, 0 ≤ z ⬝ᵥ (H *ᵥ z)) (a b : Fin d → ℝ) :
    (a ⬝ᵥ (H *ᵥ b)) ^ 2 ≤ (a ⬝ᵥ (H *ᵥ a)) * (b ⬝ᵥ (H *ᵥ b)) := by
  have hsym : ∀ u v : Fin d → ℝ, u ⬝ᵥ (H *ᵥ v) = v ⬝ᵥ (H *ᵥ u) := by
    intro u v
    calc u ⬝ᵥ (H *ᵥ v) = (Hᵀ *ᵥ u) ⬝ᵥ v := by rw [dotProduct_mulVec, Matrix.mulVec_transpose]
      _ = (H *ᵥ u) ⬝ᵥ v := by rw [hsymm]
      _ = v ⬝ᵥ (H *ᵥ u) := dotProduct_comm _ _
  have hexp_t : ∀ t : ℝ, (a + t • b) ⬝ᵥ (H *ᵥ (a + t • b)) =
      a ⬝ᵥ (H *ᵥ a) + 2 * t * (a ⬝ᵥ (H *ᵥ b)) + t ^ 2 * (b ⬝ᵥ (H *ᵥ b)) := by
    intro t
    rw [Matrix.mulVec_add, Matrix.mulVec_smul, add_dotProduct, dotProduct_add, dotProduct_add,
      smul_dotProduct, dotProduct_smul, smul_dotProduct, dotProduct_smul,
      smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul, hsym b a]
    ring
  by_cases hb0 : b ⬝ᵥ (H *ᵥ b) = 0
  · have h0 : a ⬝ᵥ (H *ᵥ b) = 0 := by
      by_contra hne
      set t_opt : ℝ := -(a ⬝ᵥ (H *ᵥ a) + 1) / (2 * (a ⬝ᵥ (H *ᵥ b)))
      have hq := hpsd (a + t_opt • b)
      rw [hexp_t t_opt, hb0, mul_zero, add_zero] at hq
      have hcancel : 2 * t_opt * (a ⬝ᵥ (H *ᵥ b)) = -(a ⬝ᵥ (H *ᵥ a) + 1) := by
        simp only [t_opt]; field_simp [hne]
      linarith
    rw [h0, hb0]; norm_num
  · have hb_pos : 0 < b ⬝ᵥ (H *ᵥ b) := lt_of_le_of_ne (hpsd b) (Ne.symm hb0)
    set t_opt : ℝ := -(a ⬝ᵥ (H *ᵥ b)) / (b ⬝ᵥ (H *ᵥ b))
    have hq := hpsd (a + t_opt • b)
    rw [hexp_t t_opt] at hq
    have hmul := mul_le_mul_of_nonneg_left hq hb_pos.le
    have hsimp : (b ⬝ᵥ (H *ᵥ b)) *
        (a ⬝ᵥ (H *ᵥ a) + 2 * t_opt * (a ⬝ᵥ (H *ᵥ b)) + t_opt ^ 2 * (b ⬝ᵥ (H *ᵥ b))) =
        (a ⬝ᵥ (H *ᵥ a)) * (b ⬝ᵥ (H *ᵥ b)) - (a ⬝ᵥ (H *ᵥ b)) ^ 2 := by
      simp only [t_opt]; field_simp [hb_pos.ne']; ring
    linarith

private lemma tubular_cc_recovery {k m d_out d_in : ℕ}
    (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
    (hHz_psd : ∀ s z, 0 ≤ z ⬝ᵥ (H_z s *ᵥ z))
    (X : Fin m → Fin d_in → ℝ)
    (a : Fin k → ℝ) (ha : IsCCAlloc a) (ha_ne : a ≠ 0)
    (v : Fin d_out → ℝ) (hv : v ≠ 0)
    (σ' : Fin k → Fin m → ℝ) (σ'_star ε : Fin m → ℝ)
    (hσ'_nn : ∀ s, 0 ≤ σ'_star s)
    (hε : ∀ j s, |σ' j s - σ'_star s| ≤ ε s)
    (u : Fin d_in → ℝ) (hu : sqNorm u = 1) :
    ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
      vecTension (fun j => a j • v) *
        ((1 / (m : ℝ)) * ∑ s : Fin m, (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 *
          ((σ'_star s) ^ 2 - 2 * σ'_star s * ε s))
      ≤ gnQuadForm H_z X (fun j => a j • v) σ' U := by
  have ha_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha_ne
  set na : ℝ := Real.sqrt (sqNorm a)
  have hna_pos : 0 < na := Real.sqrt_pos.mpr ha_pos
  set a_hat : Fin k → ℝ := na⁻¹ • a
  have hah_sq : sqNorm a_hat = 1 := by
    rw [sqNorm_smul, inv_pow, Real.sq_sqrt ha_pos.le, inv_mul_cancel₀ ha_pos.ne']
  set U : Fin k × Fin d_in → ℝ := fun p => a_hat p.1 * u p.2
  refine ⟨U, ?_, ?_⟩
  · rw [sqNormProd_kron, hah_sq, hu, mul_one]
  · rw [vecTension_ccV ha hv]
    unfold gnQuadForm cancellationTension
    rw [show sqNorm a * ((1 / (m : ℝ)) * ∑ s : Fin m, (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 *
        ((σ'_star s) ^ 2 - 2 * σ'_star s * ε s)) =
      (1 / (m : ℝ)) * ∑ s : Fin m, sqNorm a * ((v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 *
        ((σ'_star s) ^ 2 - 2 * σ'_star s * ε s)) by rw [← Finset.mul_sum]; ring]
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s _ => ?_) (by positivity)
    set c_s : ℝ := (∑ j : Fin k, (a j) ^ 2 * σ' j s) / na * (u ⬝ᵥ X s)
    have hz_eq : (fun c : Fin d_out => ∑ j : Fin k, (a j • v) c * σ' j s *
        ((fun i => U (j, i)) ⬝ᵥ X s)) = c_s • v := by
      ext c
      simp only [U, a_hat, Pi.smul_apply, smul_eq_mul, c_s]
      have hdot : ∀ j : Fin k, (fun i => na⁻¹ * a j * u i) ⬝ᵥ X s = na⁻¹ * a j * (u ⬝ᵥ X s) := by
        intro j; unfold dotProduct; rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
      calc ∑ j : Fin k, a j * v c * σ' j s * ((fun i => na⁻¹ * a j * u i) ⬝ᵥ X s)
          = (∑ j : Fin k, (a j) ^ 2 * σ' j s) * (na⁻¹ * (u ⬝ᵥ X s) * v c) := by
            rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by rw [hdot j]; ring
        _ = (∑ j : Fin k, (a j) ^ 2 * σ' j s) / na * (u ⬝ᵥ X s) * v c := by
            field_simp [hna_pos.ne']
    dsimp only
    rw [hz_eq, Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    have hcs_sq : c_s * (c_s * (v ⬝ᵥ (H_z s *ᵥ v))) =
        (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 *
          ((∑ j : Fin k, (a j) ^ 2 * σ' j s) ^ 2 / sqNorm a) := by
      simp only [c_s]
      have hna_sq : na ^ 2 = sqNorm a := Real.sq_sqrt ha_pos.le
      rw [← hna_sq]
      field_simp [hna_pos.ne']
    rw [hcs_sq]
    set Δ_bar : ℝ := (∑ j : Fin k, (a j) ^ 2 * (σ' j s - σ'_star s)) / sqNorm a
    have hΔ_abs : |Δ_bar| ≤ ε s := by
      unfold Δ_bar
      rw [abs_div, abs_of_pos ha_pos, div_le_iff₀ ha_pos]
      calc |∑ j : Fin k, (a j) ^ 2 * (σ' j s - σ'_star s)|
          ≤ ∑ j : Fin k, |(a j) ^ 2 * (σ' j s - σ'_star s)| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ j : Fin k, (a j) ^ 2 * |σ' j s - σ'_star s| :=
            Finset.sum_congr rfl fun j _ => by rw [abs_mul, abs_of_nonneg (sq_nonneg _)]
        _ ≤ ∑ j : Fin k, (a j) ^ 2 * ε s :=
            Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hε j s) (sq_nonneg _)
        _ = ε s * sqNorm a := by rw [← Finset.sum_mul, mul_comm]; rfl
    have hsum_eq : ∑ j : Fin k, (a j) ^ 2 * σ' j s = sqNorm a * (σ'_star s + Δ_bar) := by
      have hsplit : ∑ j : Fin k, (a j) ^ 2 * σ' j s =
          (∑ j : Fin k, (a j) ^ 2) * σ'_star s + ∑ j : Fin k, (a j) ^ 2 * (σ' j s - σ'_star s) := by
        rw [Finset.sum_mul, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by ring
      have hmul : sqNorm a * Δ_bar = ∑ j : Fin k, (a j) ^ 2 * (σ' j s - σ'_star s) :=
        mul_div_cancel₀ _ ha_pos.ne'
      unfold sqNorm at hmul ⊢; linarith
    have hquad_lb : sqNorm a * ((σ'_star s) ^ 2 - 2 * σ'_star s * ε s) ≤
        (∑ j : Fin k, (a j) ^ 2 * σ' j s) ^ 2 / sqNorm a := by
      rw [hsum_eq, show (sqNorm a * (σ'_star s + Δ_bar)) ^ 2 / sqNorm a =
          sqNorm a * (σ'_star s + Δ_bar) ^ 2 by field_simp [ha_pos.ne']]
      have hΔ_ge : -ε s ≤ Δ_bar := (abs_le.mp hΔ_abs).1
      exact mul_le_mul_of_nonneg_left (by nlinarith [hσ'_nn s, sq_nonneg Δ_bar]) ha_pos.le
    have hcoeff_nn : 0 ≤ (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 :=
      mul_nonneg (hHz_psd s v) (sq_nonneg _)
    nlinarith [mul_le_mul_of_nonneg_left hquad_lb hcoeff_nn]

private lemma tubular_rank_r_recovery {k m d_out d_in : ℕ}
    (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
    (hHz_symm : ∀ s, (H_z s).IsSymm)
    (hHz_psd : ∀ s z, 0 ≤ z ⬝ᵥ (H_z s *ᵥ z))
    (lam_Hz : Fin m → ℝ) (hlam_nn : ∀ s, 0 ≤ lam_Hz s)
    (hHz_ub : ∀ s z, z ⬝ᵥ (H_z s *ᵥ z) ≤ lam_Hz s * sqNorm z)
    (X : Fin m → Fin d_in → ℝ)
    (V : Fin k → Fin d_out → ℝ) (hsum : vecSum V ≠ 0)
    (a_star : Fin k → ℝ) (ha_star : sqNorm a_star = 1)
    (q_star : Fin d_out → ℝ) (hq_star : sqNorm q_star = 1)
    {σ1 r : ℝ} (hσ1 : 0 ≤ σ1) (hr : 0 < r)
    (hsvd : ∀ c : Fin d_out, ∑ j : Fin k, a_star j * V j c = σ1 * q_star c)
    (hrank : ∑ j : Fin k, sqNorm (V j) ≤ r * σ1 ^ 2)
    (σ' : Fin k → Fin m → ℝ) (σ'_star ε : Fin m → ℝ)
    (hσ'_nn : ∀ s, 0 ≤ σ'_star s)
    (hε : ∀ j s, |σ' j s - σ'_star s| ≤ ε s)
    (u : Fin d_in → ℝ) (hu : sqNorm u = 1) :
    ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
      (vecTension V / r) * sqNorm (vecSum V) *
        ((1 / (m : ℝ)) * ∑ s : Fin m, (q_star ⬝ᵥ (H_z s *ᵥ q_star)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2 -
          2 * Real.sqrt r * ((1 / (m : ℝ)) * ∑ s : Fin m,
            lam_Hz s * σ'_star s * (u ⬝ᵥ X s) ^ 2 * ε s))
      ≤ gnQuadForm H_z X V σ' U := by
  set U : Fin k × Fin d_in → ℝ := fun p => a_star p.1 * u p.2
  refine ⟨U, ?_, ?_⟩
  · rw [sqNormProd_kron, ha_star, hu, mul_one]
  · have hv_pos : 0 < sqNorm (vecSum V) := (sqNorm_pos_iff (vecSum V)).mpr hsum
    have hV_nn : 0 ≤ ∑ j : Fin k, sqNorm (V j) := Finset.sum_nonneg fun _ _ => sqNorm_nonneg _
    set F_V : ℝ := Real.sqrt (∑ j : Fin k, sqNorm (V j))
    have hF_V_le : F_V ≤ Real.sqrt r * σ1 := by
      calc F_V ≤ Real.sqrt (r * σ1 ^ 2) := Real.sqrt_le_sqrt hrank
        _ = Real.sqrt r * Real.sqrt (σ1 ^ 2) := Real.sqrt_mul hr.le _
        _ = Real.sqrt r * σ1 := by rw [Real.sqrt_sq hσ1]
    have hsample : ∀ s : Fin m,
        σ1 ^ 2 * ((q_star ⬝ᵥ (H_z s *ᵥ q_star)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2) -
          2 * σ1 * F_V * (lam_Hz s * σ'_star s * (u ⬝ᵥ X s) ^ 2 * ε s) ≤
        (fun c => ∑ j : Fin k, V j c * σ' j s * ((fun i => U (j, i)) ⬝ᵥ X s)) ⬝ᵥ
          (H_z s *ᵥ (fun c => ∑ j : Fin k, V j c * σ' j s * ((fun i => U (j, i)) ⬝ᵥ X s))) := by
      intro s
      set ux : ℝ := u ⬝ᵥ X s
      set z_star : Fin d_out → ℝ := (σ'_star s * σ1 * ux) • q_star
      set dz : Fin d_out → ℝ :=
        fun c => (∑ j : Fin k, a_star j * V j c * (σ' j s - σ'_star s)) * ux
      have hz_split : (fun c => ∑ j : Fin k, V j c * σ' j s * ((fun i => U (j, i)) ⬝ᵥ X s)) =
          z_star + dz := by
        ext c
        simp only [U, z_star, dz, ux, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        have hdot : ∀ j : Fin k, (fun i => a_star j * u i) ⬝ᵥ X s = a_star j * (u ⬝ᵥ X s) := by
          intro j; unfold dotProduct; rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by ring
        calc ∑ j : Fin k, V j c * σ' j s * ((fun i => a_star j * u i) ⬝ᵥ X s)
            = (∑ j : Fin k, a_star j * V j c * σ'_star s +
                ∑ j : Fin k, a_star j * V j c * (σ' j s - σ'_star s)) * (u ⬝ᵥ X s) := by
              rw [← Finset.sum_add_distrib, Finset.sum_mul]
              exact Finset.sum_congr rfl fun j _ => by rw [hdot j]; ring
          _ = σ'_star s * σ1 * (u ⬝ᵥ X s) * q_star c +
                (∑ j : Fin k, a_star j * V j c * (σ' j s - σ'_star s)) * (u ⬝ᵥ X s) := by
              rw [← Finset.sum_mul, hsvd c]; ring
      rw [hz_split]
      have hsym : ∀ a b : Fin d_out → ℝ, a ⬝ᵥ (H_z s *ᵥ b) = b ⬝ᵥ (H_z s *ᵥ a) := by
        intro a b
        calc a ⬝ᵥ (H_z s *ᵥ b) = ((H_z s)ᵀ *ᵥ a) ⬝ᵥ b := by rw [dotProduct_mulVec, Matrix.mulVec_transpose]
          _ = (H_z s *ᵥ a) ⬝ᵥ b := by rw [hHz_symm s]
          _ = b ⬝ᵥ (H_z s *ᵥ a) := dotProduct_comm _ _
      have hexp : (z_star + dz) ⬝ᵥ (H_z s *ᵥ (z_star + dz)) =
          z_star ⬝ᵥ (H_z s *ᵥ z_star) + 2 * (z_star ⬝ᵥ (H_z s *ᵥ dz)) + dz ⬝ᵥ (H_z s *ᵥ dz) := by
        rw [Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, hsym dz z_star]; ring
      have hpsd_cs := psd_quad_cauchy_schwarz (H_z s) (hHz_symm s) (hHz_psd s) z_star dz
      have hk_pos : 0 < k := by
        by_contra h0; push Not at h0
        have hk0 : k = 0 := Nat.eq_zero_of_le_zero h0
        subst hk0; simp [sqNorm] at ha_star
      have hε_nn : 0 ≤ ε s := le_trans (abs_nonneg _) (hε ⟨0, hk_pos⟩ s)
      have hdz_sq : sqNorm dz ≤ (F_V * ε s * |ux|) ^ 2 := by
        have hcoord : ∀ c : Fin d_out,
            (∑ j : Fin k, a_star j * V j c * (σ' j s - σ'_star s)) ^ 2 ≤
              (∑ j : Fin k, (V j c) ^ 2) * (ε s) ^ 2 := by
          intro c
          have hcs := sum_mul_sq_le Finset.univ a_star (fun j => V j c * (σ' j s - σ'_star s))
          rw [show ∑ j : Fin k, a_star j * (V j c * (σ' j s - σ'_star s)) =
              ∑ j : Fin k, a_star j * V j c * (σ' j s - σ'_star s) by
              exact Finset.sum_congr rfl fun j _ => by ring] at hcs
          have ha1 : ∑ j : Fin k, (a_star j) ^ 2 = 1 := ha_star
          rw [ha1, one_mul] at hcs
          refine le_trans hcs ?_
          rw [Finset.sum_mul]
          refine Finset.sum_le_sum fun j _ => ?_
          rw [mul_pow]
          have hεsq : (σ' j s - σ'_star s) ^ 2 ≤ (ε s) ^ 2 := by
            have := mul_self_le_mul_self (abs_nonneg _) (hε j s)
            simpa [sq, abs_mul_abs_self] using this
          exact mul_le_mul_of_nonneg_left hεsq (sq_nonneg _)
        unfold sqNorm
        calc ∑ c : Fin d_out, ((∑ j : Fin k, a_star j * V j c * (σ' j s - σ'_star s)) * ux) ^ 2
            = (∑ c : Fin d_out, (∑ j : Fin k, a_star j * V j c * (σ' j s - σ'_star s)) ^ 2) * ux ^ 2 := by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun c _ => by ring
          _ ≤ (∑ c : Fin d_out, (∑ j : Fin k, (V j c) ^ 2) * (ε s) ^ 2) * ux ^ 2 :=
              mul_le_mul_of_nonneg_right (Finset.sum_le_sum fun c _ => hcoord c) (sq_nonneg _)
          _ = (∑ j : Fin k, sqNorm (V j)) * (ε s) ^ 2 * ux ^ 2 := by
              rw [← Finset.sum_mul]; congr 2; unfold sqNorm; exact Finset.sum_comm
          _ = (F_V * ε s * |ux|) ^ 2 := by
              rw [mul_pow, mul_pow, Real.sq_sqrt hV_nn, sq_abs]
      have hzs_sq : sqNorm z_star = (σ'_star s * σ1 * |ux|) ^ 2 := by
        simp only [z_star, sqNorm_smul, hq_star, mul_one, mul_pow, sq_abs]
      have hcross_abs : |z_star ⬝ᵥ (H_z s *ᵥ dz)| ≤
          σ1 * F_V * (lam_Hz s * σ'_star s * ux ^ 2 * ε s) := by
        have h1 : z_star ⬝ᵥ (H_z s *ᵥ z_star) ≤ lam_Hz s * (σ'_star s * σ1 * |ux|) ^ 2 := by
          rw [← hzs_sq]; exact hHz_ub s z_star
        have h2 : dz ⬝ᵥ (H_z s *ᵥ dz) ≤ lam_Hz s * (F_V * ε s * |ux|) ^ 2 :=
          le_trans (hHz_ub s dz) (mul_le_mul_of_nonneg_left hdz_sq (hlam_nn s))
        have hrhs_nn : 0 ≤ σ1 * F_V * (lam_Hz s * σ'_star s * ux ^ 2 * ε s) :=
          mul_nonneg (mul_nonneg hσ1 (Real.sqrt_nonneg _))
            (mul_nonneg (mul_nonneg (mul_nonneg (hlam_nn s) (hσ'_nn s)) (sq_nonneg ux)) hε_nn)
        have hprod : (z_star ⬝ᵥ (H_z s *ᵥ dz)) ^ 2 ≤
            (σ1 * F_V * (lam_Hz s * σ'_star s * ux ^ 2 * ε s)) ^ 2 := by
          have hmul := mul_le_mul h1 h2 (hHz_psd s dz) (mul_nonneg (hlam_nn s) (sq_nonneg _))
          have hrew : (lam_Hz s * (σ'_star s * σ1 * |ux|) ^ 2) * (lam_Hz s * (F_V * ε s * |ux|) ^ 2) =
              (σ1 * F_V * (lam_Hz s * σ'_star s * ux ^ 2 * ε s)) ^ 2 := by
            rw [mul_pow, mul_pow, mul_pow, mul_pow, sq_abs]; ring
          exact le_trans hpsd_cs (hrew ▸ hmul)
        have hsqrt := Real.sqrt_le_sqrt hprod
        rwa [Real.sqrt_sq_eq_abs, Real.sqrt_sq hrhs_nn] at hsqrt
      have hzs_val : z_star ⬝ᵥ (H_z s *ᵥ z_star) =
          σ1 ^ 2 * ((q_star ⬝ᵥ (H_z s *ᵥ q_star)) * ux ^ 2 * (σ'_star s) ^ 2) := by
        simp only [z_star, Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring
      rw [hexp, hzs_val]
      have hneg := (abs_le.mp hcross_abs).1
      linarith [hHz_psd s dz]
    set A_val : ℝ := (1 / (m : ℝ)) * ∑ s : Fin m,
      (q_star ⬝ᵥ (H_z s *ᵥ q_star)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2
    set B_val : ℝ := (1 / (m : ℝ)) * ∑ s : Fin m,
      lam_Hz s * σ'_star s * (u ⬝ᵥ X s) ^ 2 * ε s
    have hB_nn : 0 ≤ B_val := by
      have hk_pos : 0 < k := by
        by_contra h0; push Not at h0
        have hk0 : k = 0 := Nat.eq_zero_of_le_zero h0
        subst hk0; simp [sqNorm] at ha_star
      exact mul_nonneg (by positivity) (Finset.sum_nonneg fun s _ =>
        mul_nonneg (mul_nonneg (mul_nonneg (hlam_nn s) (hσ'_nn s)) (sq_nonneg _))
          (le_trans (abs_nonneg _) (hε ⟨0, hk_pos⟩ s)))
    have havg : σ1 ^ 2 * A_val - 2 * σ1 * F_V * B_val ≤ gnQuadForm H_z X V σ' U := by
      unfold gnQuadForm
      have hlhs : σ1 ^ 2 * A_val - 2 * σ1 * F_V * B_val =
          (1 / (m : ℝ)) * ∑ s : Fin m,
            (σ1 ^ 2 * ((q_star ⬝ᵥ (H_z s *ᵥ q_star)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2) -
              2 * σ1 * F_V * (lam_Hz s * σ'_star s * (u ⬝ᵥ X s) ^ 2 * ε s)) := by
        simp only [A_val, B_val, Finset.sum_sub_distrib, ← Finset.mul_sum]; ring
      rw [hlhs]
      exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s _ => hsample s) (by positivity)
    have hstep1 : σ1 ^ 2 * (A_val - 2 * Real.sqrt r * B_val) ≤
        σ1 ^ 2 * A_val - 2 * σ1 * F_V * B_val := by
      have h1 : σ1 * F_V ≤ Real.sqrt r * σ1 ^ 2 := by
        have := mul_le_mul_of_nonneg_left hF_V_le hσ1
        nlinarith
      nlinarith
    have hgn_nn : 0 ≤ gnQuadForm H_z X V σ' U := by
      unfold gnQuadForm
      exact mul_nonneg (by positivity) (Finset.sum_nonneg fun s _ => hHz_psd s _)
    have hten_eq : (vecTension V / r) * sqNorm (vecSum V) = (∑ j : Fin k, sqNorm (V j)) / r := by
      unfold vecTension; field_simp [hv_pos.ne', hr.ne']
    rw [hten_eq]
    by_cases hpos : 0 ≤ A_val - 2 * Real.sqrt r * B_val
    · have hdiv_le : (∑ j : Fin k, sqNorm (V j)) / r ≤ σ1 ^ 2 := (div_le_iff₀ hr).mpr (by linarith)
      calc ((∑ j : Fin k, sqNorm (V j)) / r) * (A_val - 2 * Real.sqrt r * B_val)
          ≤ σ1 ^ 2 * (A_val - 2 * Real.sqrt r * B_val) := mul_le_mul_of_nonneg_right hdiv_le hpos
        _ ≤ σ1 ^ 2 * A_val - 2 * σ1 * F_V * B_val := hstep1
        _ ≤ gnQuadForm H_z X V σ' U := havg
    · push Not at hpos
      exact le_trans (mul_nonpos_of_nonneg_of_nonpos (div_nonneg hV_nn hr.le) hpos.le) hgn_nn

/-- **Theorem 1.5 (EoS Compactification of Dinh et al. 2017, Generic Alignment-Free Lower Bounds, and Tubular Recovery)**:
1. **Activation-independent CC sharpness inflation (`tanh` & `relu`)**: Along `a ∈ 𝒜_k`, the
   aligned Gauss–Newton quadratic form scales identically by `τ_k(a) = ‖a‖₂²`.
2. **Finite-step EoS compactification**:
   - ReLU `(α, 1/α)` fiber: `reluScaleSharpness lam_v lam_w α ≤ 2 / η ↔ √(η λ_w / 2) ≤ α ≤ √(2 / (η λ_v))`.
   - Universal `tanh`/ReLU CC hyperplane `𝒜_k`: `τ_k(a) λ_w ≤ 2 / η ↔ ‖a - a^K‖₂² ≤ 2/(η λ_w) - 1/k`.
3. **Alignment-free generic lower bounds (arbitrary unaligned `w₁, …, w_k`)**:
   - Principal-submatrix bound with `τ_k(V) / k`.
   - Global trace / mini-batch noise bound without any `1/k` factor.
4. **Bridge 4 tubular sharpness recovery**: closes `1/k → 1` (CC rank-1) and `1/k → 1/r` (rank-`r`). -/
theorem theorem_1_5_eos_compactification_and_generic_bounds :
    -- 1. Activation-independent CC sharpness scaling τ_k(a) * λ_w
    (∀ {k m d_out d_in : ℕ}
      (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
      (X : Fin m → Fin d_in → ℝ)
      (a : Fin k → ℝ) (_ha_ne : a ≠ 0) (v : Fin d_out → ℝ)
      (σ'_star : Fin m → ℝ) (u : Fin d_in → ℝ) (_hu : sqNorm u = 1),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        gnQuadForm H_z X (fun j => a j • v) (fun _ s => σ'_star s) U =
          cancellationTension a * narrowGNQuadForm H_z X v σ'_star u) ∧
    -- 2. Finite-step EoS compactification (ReLU rescaling fiber & universal CC hyperplane)
    (∀ {lam_v lam_w η α : ℝ}, 0 < lam_v → 0 < lam_w → 0 < η → 0 < α →
      (reluScaleSharpness lam_v lam_w α ≤ 2 / η ↔
        Real.sqrt (η * lam_w / 2) ≤ α ∧ α ≤ Real.sqrt (2 / (η * lam_v)))) ∧
    (∀ {k : ℕ} (_hk : 0 < k) {a : Fin k → ℝ} (_ha : IsCCAlloc a) {η lam_w : ℝ},
      0 < η → 0 < lam_w →
      (cancellationTension a * lam_w ≤ 2 / η ↔
        sqNorm (allocDev a) ≤ 2 / (η * lam_w) - (1 : ℝ) / (k : ℝ))) ∧
    -- 3. Generic alignment-free principal-submatrix (τ_k(V)/k) and trace/noise (no 1/k) bounds
    (∀ {k d_out d_in : ℕ} (_hk : 0 < k) (V : Fin k → Fin d_out → ℝ) (_hsum : vecSum V ≠ 0)
      (H : Matrix (Fin k × Fin d_in) (Fin k × Fin d_in) ℝ)
      (u : Fin k → Fin d_in → ℝ) (_hu : ∀ j, sqNorm (u j) = 1)
      {c_min : ℝ} (_hc : 0 ≤ c_min)
      (_hblock : ∀ j, sqNorm (V j) * c_min ≤ (embedUnit j (u j)) ⬝ᵥ (H *ᵥ embedUnit j (u j))),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        (vecTension V / (k : ℝ)) * sqNorm (vecSum V) * c_min ≤ U ⬝ᵥ (H *ᵥ U)) ∧
    (∀ {k d_out : ℕ} (V : Fin k → Fin d_out → ℝ) (_hsum : vecSum V ≠ 0)
      (t : Fin k → ℝ) {t_min : ℝ} (_ht : ∀ j, t_min ≤ t j),
      vecTension V * sqNorm (vecSum V) * t_min ≤ ∑ j : Fin k, sqNorm (V j) * t j) ∧
    -- 4. Bridge 4 tubular sharpness recovery (1/k → 1 for CC, 1/k → 1/r for rank-r)
    (∀ {k m d_out d_in : ℕ}
      (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
      (_hHz_psd : ∀ s z, 0 ≤ z ⬝ᵥ (H_z s *ᵥ z))
      (X : Fin m → Fin d_in → ℝ)
      (a : Fin k → ℝ) (_ha : IsCCAlloc a) (_ha_ne : a ≠ 0)
      (v : Fin d_out → ℝ) (_hv : v ≠ 0)
      (σ' : Fin k → Fin m → ℝ) (σ'_star ε : Fin m → ℝ)
      (_hσ'_nn : ∀ s, 0 ≤ σ'_star s)
      (_hε : ∀ j s, |σ' j s - σ'_star s| ≤ ε s)
      (u : Fin d_in → ℝ) (_hu : sqNorm u = 1),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        vecTension (fun j => a j • v) *
          ((1 / (m : ℝ)) * ∑ s : Fin m, (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 *
            ((σ'_star s) ^ 2 - 2 * σ'_star s * ε s))
        ≤ gnQuadForm H_z X (fun j => a j • v) σ' U) ∧
    (∀ {k m d_out d_in : ℕ}
      (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
      (_hHz_symm : ∀ s, (H_z s).IsSymm)
      (_hHz_psd : ∀ s z, 0 ≤ z ⬝ᵥ (H_z s *ᵥ z))
      (lam_Hz : Fin m → ℝ) (_hlam_nn : ∀ s, 0 ≤ lam_Hz s)
      (_hHz_ub : ∀ s z, z ⬝ᵥ (H_z s *ᵥ z) ≤ lam_Hz s * sqNorm z)
      (X : Fin m → Fin d_in → ℝ)
      (V : Fin k → Fin d_out → ℝ) (_hsum : vecSum V ≠ 0)
      (a_star : Fin k → ℝ) (_ha_star : sqNorm a_star = 1)
      (q_star : Fin d_out → ℝ) (_hq_star : sqNorm q_star = 1)
      {σ1 r : ℝ} (_hσ1 : 0 ≤ σ1) (_hr : 0 < r)
      (_hsvd : ∀ c, ∑ j : Fin k, a_star j * V j c = σ1 * q_star c)
      (_hrank : ∑ j : Fin k, sqNorm (V j) ≤ r * σ1 ^ 2)
      (σ' : Fin k → Fin m → ℝ) (σ'_star ε : Fin m → ℝ)
      (_hσ'_nn : ∀ s, 0 ≤ σ'_star s)
      (_hε : ∀ j s, |σ' j s - σ'_star s| ≤ ε s)
      (u : Fin d_in → ℝ) (_hu : sqNorm u = 1),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        (vecTension V / r) * sqNorm (vecSum V) *
          ((1 / (m : ℝ)) * ∑ s : Fin m, (q_star ⬝ᵥ (H_z s *ᵥ q_star)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2 -
            2 * Real.sqrt r * ((1 / (m : ℝ)) * ∑ s : Fin m,
              lam_Hz s * σ'_star s * (u ⬝ᵥ X s) ^ 2 * ε s))
        ≤ gnQuadForm H_z X V σ' U) := by
  refine ⟨?_, ?_, ?_, ?_, ?_,
    fun H_z hpsd X a ha hane v hv σ' σ'_star ε hσ' hε u hu =>
      tubular_cc_recovery H_z hpsd X a ha hane v hv σ' σ'_star ε hσ' hε u hu,
    fun H_z hsymm hpsd lam_Hz hlam hHz_ub X V hsum a_star ha_star q_star hq_star _ _ hσ1 hr hsvd hrank σ' σ'_star ε hσ' hε u hu =>
      tubular_rank_r_recovery H_z hsymm hpsd lam_Hz hlam hHz_ub X V hsum a_star ha_star q_star hq_star hσ1 hr hsvd hrank σ' σ'_star ε hσ' hε u hu⟩
  · -- 1. Exact CC sharpness scaling τ_k(a) * narrowGNQuadForm
    intro k m d_out d_in H_z X a ha_ne v σ'_star u hu
    have ha_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha_ne
    set na : ℝ := Real.sqrt (sqNorm a)
    have hna_pos : 0 < na := Real.sqrt_pos.mpr ha_pos
    set U : Fin k × Fin d_in → ℝ := fun p => (na⁻¹ * a p.1) * u p.2
    refine ⟨U, ?_, ?_⟩
    · have hah : sqNorm (na⁻¹ • a) = 1 := by
        rw [sqNorm_smul, inv_pow, Real.sq_sqrt ha_pos.le, inv_mul_cancel₀ ha_pos.ne']
      simpa [U, Pi.smul_apply, smul_eq_mul] using
        (sqNormProd_kron (na⁻¹ • a) u).trans (by rw [hah, hu, mul_one])
    · unfold gnQuadForm narrowGNQuadForm cancellationTension
      rw [show sqNorm a * ((1 / (m : ℝ)) * ∑ s : Fin m,
          (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2) =
        (1 / (m : ℝ)) * ∑ s : Fin m,
          sqNorm a * ((v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2) by
        rw [← Finset.mul_sum]; ring]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      set c_s : ℝ := na * σ'_star s * (u ⬝ᵥ X s)
      have hz_eq : (fun c : Fin d_out => ∑ j : Fin k, (a j • v) c * σ'_star s *
          ((fun i => U (j, i)) ⬝ᵥ X s)) = c_s • v := by
        ext c
        simp only [U, Pi.smul_apply, smul_eq_mul, c_s]
        have hdot : ∀ j : Fin k, (fun i => na⁻¹ * a j * u i) ⬝ᵥ X s = na⁻¹ * a j * (u ⬝ᵥ X s) := by
          intro j; unfold dotProduct; rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by ring
        calc ∑ j : Fin k, a j * v c * σ'_star s * ((fun i => na⁻¹ * a j * u i) ⬝ᵥ X s)
            = (∑ j : Fin k, (a j) ^ 2) * (na⁻¹ * σ'_star s * (u ⬝ᵥ X s) * v c) := by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by rw [hdot j]; ring
          _ = sqNorm a * (na⁻¹ * σ'_star s * (u ⬝ᵥ X s) * v c) := rfl
          _ = na * σ'_star s * (u ⬝ᵥ X s) * v c := by
              have hna_sq : na ^ 2 = sqNorm a := Real.sq_sqrt ha_pos.le
              rw [← hna_sq]; field_simp [hna_pos.ne']
      dsimp only
      rw [hz_eq, Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
      have hna_sq : na ^ 2 = sqNorm a := Real.sq_sqrt ha_pos.le
      simp only [c_s]; rw [← hna_sq]; ring
  · -- 2a. ReLU (α, 1/α) EoS compact interval
    intro lam_v lam_w η α hv hw hη hα
    unfold reluScaleSharpness
    rw [max_le_iff]
    have h1 : α ^ 2 * lam_v ≤ 2 / η ↔ α ≤ Real.sqrt (2 / (η * lam_v)) := by
      have hrhs_nn : 0 ≤ 2 / (η * lam_v) := by positivity
      constructor
      · intro h
        have hα2 : α ^ 2 ≤ 2 / (η * lam_v) := by
          rw [le_div_iff₀ (mul_pos hη hv)]
          have := (le_div_iff₀ hη).mp h; nlinarith
        calc α = Real.sqrt (α ^ 2) := (Real.sqrt_sq hα.le).symm
          _ ≤ Real.sqrt (2 / (η * lam_v)) := Real.sqrt_le_sqrt hα2
      · intro h
        have hα2 : α ^ 2 ≤ 2 / (η * lam_v) := by
          have hsq := mul_self_le_mul_self hα.le h
          rwa [Real.mul_self_sqrt hrhs_nn, ← sq] at hsq
        rw [le_div_iff₀ hη]
        have := (le_div_iff₀ (mul_pos hη hv)).mp hα2; nlinarith
    have h2 : α⁻¹ ^ 2 * lam_w ≤ 2 / η ↔ Real.sqrt (η * lam_w / 2) ≤ α := by
      have hlhs_nn : 0 ≤ η * lam_w / 2 := by positivity
      have hα2_pos : 0 < α ^ 2 := sq_pos_of_pos hα
      constructor
      · intro h
        have hα2 : η * lam_w / 2 ≤ α ^ 2 := by
          have hmul : η * (α⁻¹ ^ 2 * lam_w) ≤ 2 := by linarith [(le_div_iff₀ hη).mp h]
          have hmul2 := mul_le_mul_of_nonneg_left hmul hα2_pos.le
          have hsimp : α ^ 2 * (η * (α⁻¹ ^ 2 * lam_w)) = η * lam_w := by field_simp [hα.ne']
          linarith
        calc Real.sqrt (η * lam_w / 2) ≤ Real.sqrt (α ^ 2) := Real.sqrt_le_sqrt hα2
          _ = α := Real.sqrt_sq hα.le
      · intro h
        have hα2 : η * lam_w / 2 ≤ α ^ 2 := by
          have hsq := mul_self_le_mul_self (Real.sqrt_nonneg _) h
          rwa [Real.mul_self_sqrt hlhs_nn, ← sq] at hsq
        rw [le_div_iff₀ hη]
        have hmul := mul_le_mul_of_nonneg_left (show η * lam_w ≤ 2 * α ^ 2 by linarith)
          (by positivity : (0 : ℝ) ≤ α⁻¹ ^ 2)
        have hsimp : α⁻¹ ^ 2 * (2 * α ^ 2) = 2 := by field_simp [hα.ne']
        linarith
    exact (and_congr h1 h2).trans and_comm
  · -- 2b. Universal CC EoS compact ball
    intro k hk a ha η lam_w hη hlam
    rw [cc_pythagorean hk ha]
    have hηlam : 0 < η * lam_w := mul_pos hη hlam
    constructor
    · intro h
      have h1 : (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) ≤ 2 / (η * lam_w) := by
        rw [le_div_iff₀ hηlam]
        have := (le_div_iff₀ hη).mp h; nlinarith
      linarith
    · intro h
      have h1 : (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) ≤ 2 / (η * lam_w) := by linarith
      have := (le_div_iff₀ hηlam).mp h1
      rw [le_div_iff₀ hη]; nlinarith
  · -- 3a. Generic alignment-free principal-submatrix lower bound
    intro k d_out d_in hk V hsum H u hu c_min hc hblock
    have hv_pos : 0 < sqNorm (vecSum V) := (sqNorm_pos_iff (vecSum V)).mpr hsum
    have hne : (Finset.univ : Finset (Fin k)).Nonempty := ⟨⟨0, hk⟩, Finset.mem_univ _⟩
    rcases Finset.exists_max_image Finset.univ (fun j => sqNorm (V j)) hne with ⟨j, _, hjmax⟩
    have hj : (∑ l : Fin k, sqNorm (V l)) / (k : ℝ) ≤ sqNorm (V j) := by
      have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk
      rw [div_le_iff₀ hk_pos]
      calc ∑ l : Fin k, sqNorm (V l) ≤ ∑ _l : Fin k, sqNorm (V j) :=
            Finset.sum_le_sum fun l _ => hjmax l (Finset.mem_univ l)
        _ = sqNorm (V j) * (k : ℝ) := by simp [Finset.sum_const, nsmul_eq_mul, mul_comm]
    refine ⟨embedUnit j (u j), by rw [sqNormProd_embedUnit, hu j], ?_⟩
    have havg : (vecTension V / (k : ℝ)) * sqNorm (vecSum V) =
        (∑ l : Fin k, sqNorm (V l)) / (k : ℝ) := by
      unfold vecTension; field_simp [hv_pos.ne']
    rw [havg]
    exact le_trans (mul_le_mul_of_nonneg_right hj hc) (hblock j)
  · -- 3b. Generic alignment-free trace / mini-batch noise lower bound (no 1/k)
    intro k d_out V hsum t t_min ht
    have hv_pos : 0 < sqNorm (vecSum V) := (sqNorm_pos_iff (vecSum V)).mpr hsum
    have hcancel : vecTension V * sqNorm (vecSum V) = ∑ j : Fin k, sqNorm (V j) := by
      unfold vecTension; exact div_mul_cancel₀ _ hv_pos.ne'
    rw [hcancel, Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ht j) (sqNorm_nonneg (V j))

/-! ## Section 6: Deriving K-Expansion from Cancellation Tension (Theorem 1.6) -/

/-- **Theorem 1.6 (Variational and Dynamical Derivation of K-Expansion from Cancellation Tension)**:
For any `k ≥ 1`, any `a ∈ 𝒜_k` (`IsCCAlloc a`), any `η ≠ 0`, `g_w ≠ 0`, `lam_w > 0`,
and any `v, Δ_w, M_w`:
1. `τ_k(a) = 1/k + ‖a - a^K‖₂² ≥ 1/k`, with `τ_k(a) = 1/k ↔ a = a^K`.
2. **1-step plain-SGD invariance iff `a = a^K`**:
   `(∀ j l, w - (η * a j) • g_w = w - (η * a l) • g_w) ↔ a = a^K`.
3. **Unique EoS pinch survivor**: at the pinch `2 / (η_pinch * lam_w) = 1 / k`,
   `τ_k(a) * lam_w ≤ 2 / η_pinch ↔ a = a^K`.
4. **Simultaneous dynamical energy scaling & unique minimum**: outgoing weight energy,
   incoming gradient energy, Cross-Hessian Frobenius energy, and incoming staleness energy
   all scale identically by `τ_k(a)` and are uniquely minimized at `a = a^K`. -/
theorem theorem_1_6_deriving_k_from_cancellation_tension
    {k d_out d_in : ℕ} (hk : 0 < k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (w g_w Δ_w : Fin d_in → ℝ) (v : Fin d_out → ℝ)
    (M_w : Matrix (Fin d_in) (Fin d_in) ℝ)
    {η η_pinch lam_w : ℝ} (hη : η ≠ 0) (hgw : g_w ≠ 0)
    (hηp : 0 < η_pinch) (hlam : 0 < lam_w)
    (hpinch : 2 / (η_pinch * lam_w) = (1 : ℝ) / (k : ℝ)) :
    -- 1. Pythagorean decomposition and unique minimum τ_k(a) = 1/k ↔ a = a^K
    (cancellationTension a = (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) ∧
      (1 : ℝ) / (k : ℝ) ≤ cancellationTension a ∧
      (cancellationTension a = (1 : ℝ) / (k : ℝ) ↔ a = kroneckerAlloc k)) ∧
    -- 2. 1-step plain-SGD invariance iff a = a^K
    ((∀ j l : Fin k, w - (η * a j) • g_w = w - (η * a l) • g_w) ↔ a = kroneckerAlloc k) ∧
    -- 3. Unique EoS pinch survivor
    (cancellationTension a * lam_w ≤ 2 / η_pinch ↔ a = kroneckerAlloc k) ∧
    -- 4. Simultaneous dynamical energy scaling by τ_k(a)
    ((∑ j : Fin k, sqNorm (a j • v) = cancellationTension a * sqNorm v) ∧
     (∑ j : Fin k, sqNorm (a j • g_w) = cancellationTension a * sqNorm g_w) ∧
     (∑ j : Fin k, frobSq (a j • M_w) = cancellationTension a * frobSq M_w) ∧
     (∑ j : Fin k, sqNorm (a j • Δ_w) = cancellationTension a * sqNorm Δ_w)) := by
  have hpyth : cancellationTension a = (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) :=
    cc_pythagorean hk ha
  have hdev_eq : allocDev a = 0 ↔ a = kroneckerAlloc k := by
    constructor
    · intro h; ext j
      have hj : a j - (1 : ℝ) / (k : ℝ) = 0 := congrFun h j
      unfold kroneckerAlloc; linarith
    · rintro rfl; ext j; simp [allocDev, kroneckerAlloc]
  have hmin_iff : cancellationTension a = (1 : ℝ) / (k : ℝ) ↔ a = kroneckerAlloc k := by
    rw [hpyth, add_eq_left, sqNorm_eq_zero_iff, hdev_eq]
  refine ⟨⟨hpyth, by linarith [sqNorm_nonneg (allocDev a)], hmin_iff⟩, ?_, ?_, ?_⟩
  · -- 2. 1-step plain-SGD invariance iff a = a^K
    constructor
    · intro hinv
      have hconst : ∀ j l : Fin k, a j = a l := by
        intro j l
        have heq := hinv j l
        have hsmul : (η * (a j - a l)) • g_w = 0 := by
          have h1 : (η * a j) • g_w = (η * a l) • g_w := by
            have := congrArg (fun z => w - z) heq
            simpa [sub_sub_cancel] using this
          rw [mul_sub, sub_smul, h1, sub_self]
        have hzero : η * (a j - a l) = 0 := (smul_eq_zero.mp hsmul).resolve_right hgw
        have hsub : a j - a l = 0 := (mul_eq_zero.mp hzero).resolve_left hη
        linarith
      ext j
      have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
      have hsum_eq : (k : ℝ) * a j = 1 := by
        calc (k : ℝ) * a j = ∑ _l : Fin k, a j := by
              simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          _ = ∑ l : Fin k, a l := Finset.sum_congr rfl fun l _ => hconst j l
          _ = 1 := ha
      unfold kroneckerAlloc
      field_simp [hkR]; linarith
    · rintro rfl j l
      simp [kroneckerAlloc]
  · -- 3. Unique EoS pinch survivor
    have hball := (theorem_1_5_eos_compactification_and_generic_bounds.2.2.1 hk ha hηp hlam)
    rw [hball, hpinch, sub_self]
    constructor
    · intro hle
      exact hdev_eq.mp ((sqNorm_eq_zero_iff _).mp (le_antisymm hle (sqNorm_nonneg _)))
    · rintro rfl
      rw [hdev_eq.mpr rfl, sqNorm_zero]
  · -- 4. Simultaneous dynamical energy scaling
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp_rw [sqNorm_smul, ← Finset.sum_mul]; rfl
    · simp_rw [sqNorm_smul, ← Finset.sum_mul]; rfl
    · simp_rw [frobSq_smul, ← Finset.sum_mul]; rfl
    · simp_rw [sqNorm_smul, ← Finset.sum_mul]; rfl

/-! ## Section 7: Genuine Arbitrary-Depth Backpropagation and Stage-Lifted SGD Rates (Theorem 1.4 Upgrade) -/

/-- Alias for arbitrary-depth `L` sequential neural network parameter tuples `Params n`. -/
abbrev ArbitraryDepthNet {L : ℕ} (n : Fin (L + 2) → ℕ) := Params n

@[ext]
private lemma Layer.ext {d_in d_out : ℕ} {L₁ L₂ : Layer d_in d_out}
    (hW : L₁.W = L₂.W) (hb : L₁.b = L₂.b) : L₁ = L₂ := by
  cases L₁; cases L₂; subst hW; subst hb; rfl

/-- Layer-`i` affine pre-activation `z_i(x) = W_i h_i(x) + b_i` of an arbitrary-depth MLP. -/
def preactivations {L : ℕ} {m : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params m)
    (x : Fin (m 0) → ℝ) (i : Fin (L + 1)) : Fin (m i.succ) → ℝ :=
  fun r => ((θ i).W r ⬝ᵥ activations σ θ x i.castSucc) + (θ i).b r

/-- Explicit reverse-mode backpropagated pre-activation sensitivities `δ_i = ∂L / ∂z_i`
across all layers `i : Fin (L + 1)` of an arbitrary-depth network (`δ_L = δ_out`, and
`δ_i = σ'(z_i) ⊙ (W_{i+1}ᵀ δ_{i+1})` for `i < L`). -/
def backpropSensitivities {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) :
    (i : Fin (L + 1)) → Fin (m i.succ) → ℝ :=
  Fin.reverseInduction δ_out fun i δ_next r =>
    σ' (preactivations σ θ x i.castSucc r) * (((θ i.succ).Wᵀ *ᵥ δ_next) r)

private lemma backpropSensitivities_last {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) :
    backpropSensitivities σ σ' θ x δ_out (Fin.last L) = δ_out := by
  unfold backpropSensitivities; exact Fin.reverseInduction_last

private lemma backpropSensitivities_castSucc {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) (i : Fin L) (r : Fin (m i.castSucc.succ)) :
    backpropSensitivities σ σ' θ x δ_out i.castSucc r =
      σ' (preactivations σ θ x i.castSucc r) *
        (((θ i.succ).Wᵀ *ᵥ backpropSensitivities σ σ' θ x δ_out i.succ) r) := by
  unfold backpropSensitivities; rw [Fin.reverseInduction_castSucc]

/-- Explicit reverse-mode parameter gradients `(∇_{W_i} L, ∇_{b_i} L)` at every layer
`i : Fin (L + 1)` of an arbitrary-depth network (`∇_{W_i} L = δ_i h_iᵀ`, `∇_{b_i} L = δ_i`). -/
def backpropGrad {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) : Params m :=
  let δ := backpropSensitivities σ σ' θ x δ_out
  let h := activations σ θ x
  fun i =>
    { W := fun r col => δ i r * h i.castSucc col
      b := fun r => δ i r }

/-- One finite-`η` plain SGD step on an arbitrary-depth network using `backpropGrad`. -/
def mlpSgdStep {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) (η : ℝ) : Params m :=
  let g := backpropGrad σ σ' θ x δ_out
  fun i =>
    { W := (θ i).W - η • (g i).W
      b := (θ i).b - η • (g i).b }

/-- One finite-`η` layerwise rate-scaled SGD step on an arbitrary-depth network. -/
def mlpRateSgdStep {L : ℕ} {m : Fin (L + 2) → ℕ}
    (rateW rateB : Fin (L + 1) → ℝ)
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) (η : ℝ) : Params m :=
  let g := backpropGrad σ σ' θ x δ_out
  fun i =>
    { W := (θ i).W - (rateW i * η) • (g i).W
      b := (θ i).b - (rateB i * η) • (g i).b }

/-- Multi-step finite-`η` plain SGD trajectory on an arbitrary-depth network. -/
def mlpSgdTraj {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (x_seq : ℕ → Fin (m 0) → ℝ)
    (δ_seq : ℕ → Fin (m (Fin.last (L + 1))) → ℝ) (η_seq : ℕ → ℝ)
    (θ₀ : Params m) : ℕ → Params m
  | 0 => θ₀
  | t + 1 => mlpSgdStep σ σ' (mlpSgdTraj σ σ' x_seq δ_seq η_seq θ₀ t)
      (x_seq t) (δ_seq t) (η_seq t)

/-- Multi-step finite-`η` layerwise rate-scaled SGD trajectory on an arbitrary-depth network. -/
def mlpRateSgdTraj {L : ℕ} {m : Fin (L + 2) → ℕ}
    (rateW rateB : Fin (L + 1) → ℝ)
    (σ σ' : ℝ → ℝ) (x_seq : ℕ → Fin (m 0) → ℝ)
    (δ_seq : ℕ → Fin (m (Fin.last (L + 1))) → ℝ) (η_seq : ℕ → ℝ)
    (θ₀ : Params m) : ℕ → Params m
  | 0 => θ₀
  | t + 1 => mlpRateSgdStep rateW rateB σ σ'
      (mlpRateSgdTraj rateW rateB σ σ' x_seq δ_seq η_seq θ₀ t)
      (x_seq t) (δ_seq t) (η_seq t)

/-- General arbitrary-depth mixed-allocation copy embedding with multiplicities `c`
and per-stage mixing vectors `a t : Fin (c t) → ℝ`. -/
def mixedKroneckerEmbed {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (θ : Params n) : Params (fun t => c t * n t) :=
  fun i =>
    { W := fun r col =>
        a i.castSucc ⟨col.val % c i.castSucc, Nat.mod_lt col.val (hc i.castSucc)⟩ *
          (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩
      b := fun r => (θ i).b ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ }

/-- Multiplicities for lifting a single internal hidden stage `ℓ : Fin L` by `k` copies
(hidden activation `ℓ.castSucc.succ` has multiplicity `k`; all other layers have multiplicity `1`). -/
def stageMult {L : ℕ} (ℓ : Fin L) (k : ℕ) : Fin (L + 2) → ℕ :=
  fun t => if t = ℓ.castSucc.succ then k else 1

/-- Width profile obtained by lifting internal hidden stage `ℓ : Fin L` by `k` copies. -/
def stageWidths {L : ℕ} (n : Fin (L + 2) → ℕ) (ℓ : Fin L) (k : ℕ) : Fin (L + 2) → ℕ :=
  fun t => stageMult ℓ k t * n t

/-- Per-layer mixing profile placing `a : Fin k → ℝ` at internal stage `ℓ` and `1` elsewhere. -/
def stageAlloc {L : ℕ} (ℓ : Fin L) {k : ℕ} (a : Fin k → ℝ)
    (t : Fin (L + 2)) (q : Fin (stageMult ℓ k t)) : ℝ :=
  if h : t = ℓ.castSucc.succ then
    a ⟨q.val, by simpa [stageMult, h] using q.isLt⟩
  else 1

/-- Lift internal hidden stage `ℓ : Fin L` of an arbitrary-depth network `θ : Params n` into
`k` synchronized incoming copies (`W̃_ℓ^{(j)} = W_ℓ`, `b̃_ℓ^{(j)} = b_ℓ`) and `a`-mixed outgoing
columns (`W̃_{ℓ+1}^{(:, j)} = a_j W_{ℓ+1}`, `b̃_{ℓ+1} = b_{ℓ+1}`). -/
def liftStage {L : ℕ} {n : Fin (L + 2) → ℕ}
    (θ : Params n) (ℓ : Fin L) {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) :
    Params (stageWidths n ℓ k) :=
  mixedKroneckerEmbed (stageMult ℓ k)
    (fun t => by unfold stageMult; split_ifs; exact hk; exact Nat.zero_lt_one)
    (stageAlloc ℓ a) θ

/-- Canonical coordinate index `u : Fin (n t)` at any unlifted layer `t ≠ ℓ.castSucc.succ`. -/
def unliftedIdx {L : ℕ} {n : Fin (L + 2) → ℕ} {ℓ : Fin L} {k : ℕ}
    {t : Fin (L + 2)} (ht : t ≠ ℓ.castSucc.succ) (u : Fin (n t)) :
    Fin (stageWidths n ℓ k t) :=
  ⟨u.val, by simp [stageWidths, stageMult, ht, u.isLt]⟩

/-- Canonical `(u, j)` coordinate index at the lifted hidden stage `ℓ.castSucc.succ`
for base neuron `u : Fin (n ℓ.castSucc.succ)` and copy `j : Fin k`. -/
def liftedCopyIdx {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) {k : ℕ}
    (u : Fin (n ℓ.castSucc.succ)) (j : Fin k) :
    Fin (stageWidths n ℓ k ℓ.castSucc.succ) :=
  ⟨k * u.val + j.val, by
    have hu : u.val + 1 ≤ n ℓ.castSucc.succ := u.isLt
    have hj : j.val < k := j.isLt
    show k * u.val + j.val < stageMult ℓ k ℓ.castSucc.succ * n ℓ.castSucc.succ
    simp only [stageMult, ↓reduceIte]
    nlinarith⟩

/-- Reindex an input vector `x : Fin (n 0) → ℝ` onto `stageWidths n ℓ k 0 = 1 * n 0`. -/
def stageInputLift {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) (k : ℕ)
    (x : Fin (n 0) → ℝ) : Fin (stageWidths n ℓ k 0) → ℝ :=
  fun j => x ⟨j.val, by
    have hj := j.isLt
    have h0 : (0 : Fin (L + 2)) ≠ ℓ.castSucc.succ := (Fin.succ_ne_zero _).symm
    simpa [stageWidths, stageMult, h0] using hj⟩

/-- Reindex an output vector `δ : Fin (n (Fin.last (L + 1))) → ℝ` onto
`stageWidths n ℓ k (Fin.last (L + 1)) = 1 * n (Fin.last (L + 1))`. -/
def stageOutputLift {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) (k : ℕ)
    (δ : Fin (n (Fin.last (L + 1))) → ℝ) :
    Fin (stageWidths n ℓ k (Fin.last (L + 1))) → ℝ :=
  fun o => δ ⟨o.val, by
    have ho := o.isLt
    have hL : Fin.last (L + 1) ≠ ℓ.castSucc.succ := by
      intro h
      have hval := congrArg Fin.val h
      simp [Fin.last] at hval
      omega
    simpa [stageWidths, stageMult, hL] using ho⟩

private lemma mixedKroneckerEmbed_activations {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ) :
    ∀ (t : Fin (L + 2)) (r : Fin (c t * n t)),
      activations σ (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) t r =
      activations σ θ x t ⟨r.val / c t, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  intro t
  induction t using Fin.induction with
  | zero =>
    intro r
    change x ⟨r.val, _⟩ = x ⟨r.val / c 0, _⟩
    congr 1; ext; simp [hc0]
  | succ i ih =>
    intro r
    rw [activations_succ, activations_succ]
    have hdot : (mixedKroneckerEmbed c hc a θ i).W r ⬝ᵥ
          activations σ (mixedKroneckerEmbed c hc a θ)
            (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc =
        (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ ⬝ᵥ
          activations σ θ x i.castSucc := by
      unfold dotProduct
      rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
        Fintype.sum_prod_type]
      calc ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
              (mixedKroneckerEmbed c hc a θ i).W r
                (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)) *
                activations σ (mixedKroneckerEmbed c hc a θ)
                  (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc
                  (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q))
          = ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
              (a i.castSucc q *
                ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
                  activations σ θ x i.castSucc u)) := by
            refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun q _ => ?_
            rw [ih]
            have hdiv : (c i.castSucc * u.val + q.val) / c i.castSucc = u.val := by
              rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt q.isLt, add_zero]
            have hmod : (c i.castSucc * u.val + q.val) % c i.castSucc = q.val := by
              rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
            simp only [mixedKroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
            have hidx : (⟨(c i.castSucc * u.val + q.val) / c i.castSucc,
                Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)).isLt⟩ :
                Fin (n i.castSucc)) = u := Fin.ext hdiv
            have hq : (⟨(c i.castSucc * u.val + q.val) % c i.castSucc,
                Nat.mod_lt _ (hc i.castSucc)⟩ : Fin (c i.castSucc)) = q := Fin.ext hmod
            rw [hidx, hq]; ring
        _ = ∑ u : Fin (n i.castSucc),
              (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
                activations σ θ x i.castSucc u := by
            refine Finset.sum_congr rfl fun u _ => ?_
            rw [← Finset.sum_mul, ha i.castSucc, one_mul]
    rw [hdot]; rfl

private lemma mixedKroneckerEmbed_preactivations {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (i : Fin (L + 1)) (r : Fin (c i.succ * n i.succ)) :
    preactivations σ (mixedKroneckerEmbed c hc a θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i r =
    preactivations σ θ x i ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  unfold preactivations
  have hdot : (mixedKroneckerEmbed c hc a θ i).W r ⬝ᵥ
        activations σ (mixedKroneckerEmbed c hc a θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc =
      (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ ⬝ᵥ
        activations σ θ x i.castSucc := by
    unfold dotProduct
    rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
      Fintype.sum_prod_type]
    calc ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
            (mixedKroneckerEmbed c hc a θ i).W r
              (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)) *
              activations σ (mixedKroneckerEmbed c hc a θ)
                (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc
                (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q))
        = ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
            (a i.castSucc q *
              ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
                activations σ θ x i.castSucc u)) := by
          refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun q _ => ?_
          rw [mixedKroneckerEmbed_activations c hc hc0 a ha σ θ x i.castSucc]
          have hdiv : (c i.castSucc * u.val + q.val) / c i.castSucc = u.val := by
            rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt q.isLt, add_zero]
          have hmod : (c i.castSucc * u.val + q.val) % c i.castSucc = q.val := by
            rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
          simp only [mixedKroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
          have hidx : (⟨(c i.castSucc * u.val + q.val) / c i.castSucc,
              Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)).isLt⟩ :
              Fin (n i.castSucc)) = u := Fin.ext hdiv
          have hq : (⟨(c i.castSucc * u.val + q.val) % c i.castSucc,
              Nat.mod_lt _ (hc i.castSucc)⟩ : Fin (c i.castSucc)) = q := Fin.ext hmod
          rw [hidx, hq]; ring
      _ = ∑ u : Fin (n i.castSucc),
            (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
              activations σ θ x i.castSucc u := by
          refine Finset.sum_congr rfl fun u _ => ?_
          rw [← Finset.sum_mul, ha i.castSucc, one_mul]
  rw [hdot]; rfl

private lemma mixedKroneckerEmbed_sensitivities {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) :
    ∀ (i : Fin (L + 1)) (r : Fin (c i.succ * n i.succ)),
      backpropSensitivities σ σ' (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
        (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i r =
      a i.succ ⟨r.val % c i.succ, Nat.mod_lt r.val (hc i.succ)⟩ *
        backpropSensitivities σ σ' θ x δ_out i ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  intro i
  induction i using Fin.reverseInduction with
  | last =>
    intro r
    rw [backpropSensitivities_last, backpropSensitivities_last]
    have hsucc : (Fin.last L).succ = Fin.last (L + 1) := rfl
    have ha1 : a (Fin.last L).succ
        ⟨r.val % c (Fin.last L).succ, Nat.mod_lt r.val (hc (Fin.last L).succ)⟩ = 1 := by
      have hsum := ha (Fin.last L).succ
      let q0 : Fin (c (Fin.last L).succ) :=
        ⟨r.val % c (Fin.last L).succ, Nat.mod_lt r.val (hc (Fin.last L).succ)⟩
      rw [Finset.sum_eq_single q0] at hsum
      · exact hsum
      · intro q _ hq
        exfalso; apply hq; ext
        have hq1 : q.val < 1 := by simpa [hsucc, hcL] using q.isLt
        have hq0 : q0.val < 1 := by simpa [hsucc, hcL] using q0.isLt
        omega
      · intro h; exact absurd (Finset.mem_univ q0) h
    have hdiv : ∀ m : ℕ, m / c (Fin.last L).succ = m := fun m => by
      change m / c (Fin.last (L + 1)) = m
      simp [hcL]
    have hidx : (⟨r.val, by simpa [hcL] using r.isLt⟩ : Fin (n (Fin.last (L + 1)))) =
        ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ :=
      Fin.ext (hdiv r.val).symm
    calc δ_out ⟨r.val, by simpa [hcL] using r.isLt⟩
        = δ_out ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ := congrArg δ_out hidx
      _ = 1 * δ_out ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ := (one_mul _).symm
      _ = a (Fin.last L).succ ⟨r.val % c (Fin.last L).succ, Nat.mod_lt r.val (hc (Fin.last L).succ)⟩ *
            δ_out ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ := by rw [ha1]
  | cast i ih =>
    intro r
    rw [backpropSensitivities_castSucc, backpropSensitivities_castSucc]
    rw [mixedKroneckerEmbed_preactivations c hc hc0 a ha σ θ x i.castSucc r]
    have hback : (((mixedKroneckerEmbed c hc a θ i.succ).Wᵀ *ᵥ
          backpropSensitivities σ σ' (mixedKroneckerEmbed c hc a θ)
            (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
            (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i.succ) r) =
        a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
          (((θ i.succ).Wᵀ *ᵥ backpropSensitivities σ σ' θ x δ_out i.succ)
            ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩) := by
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      rw [← (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ)).sum_comp,
        Fintype.sum_prod_type]
      calc ∑ v : Fin (n i.succ.succ), ∑ q : Fin (c i.succ.succ),
              (mixedKroneckerEmbed c hc a θ i.succ).W
                (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ) (v, q)) r *
              backpropSensitivities σ σ' (mixedKroneckerEmbed c hc a θ)
                (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
                (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i.succ
                (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ) (v, q))
          = ∑ v : Fin (n i.succ.succ), ∑ q : Fin (c i.succ.succ),
              (a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
                (θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                (a i.succ.succ q * backpropSensitivities σ σ' θ x δ_out i.succ v)) := by
            refine Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun q _ => ?_
            rw [ih]
            have hdiv : (c i.succ.succ * v.val + q.val) / c i.succ.succ = v.val := by
              rw [Nat.mul_add_div (hc i.succ.succ), Nat.div_eq_of_lt q.isLt, add_zero]
            have hmod : (c i.succ.succ * v.val + q.val) % c i.succ.succ = q.val := by
              rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
            simp only [mixedKroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
            have hv : (⟨(c i.succ.succ * v.val + q.val) / c i.succ.succ,
                Nat.div_lt_of_lt_mul (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ) (v, q)).isLt⟩ :
                Fin (n i.succ.succ)) = v := Fin.ext hdiv
            have hq : (⟨(c i.succ.succ * v.val + q.val) % c i.succ.succ,
                Nat.mod_lt _ (hc i.succ.succ)⟩ : Fin (c i.succ.succ)) = q := Fin.ext hmod
            rw [hv, hq]; rfl
        _ = a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
              ∑ v : Fin (n i.succ.succ),
                (θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                  backpropSensitivities σ σ' θ x δ_out i.succ v := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun v _ => ?_
            have hpull : ∑ q : Fin (c i.succ.succ),
                a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
                  (θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                  (a i.succ.succ q * backpropSensitivities σ σ' θ x δ_out i.succ v) =
                (∑ q : Fin (c i.succ.succ), a i.succ.succ q) *
                  (a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
                    ((θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                      backpropSensitivities σ σ' θ x δ_out i.succ v)) := by
              rw [Finset.sum_mul]
              exact Finset.sum_congr rfl fun q _ => by ring
            rw [hpull, ha i.succ.succ, one_mul]
    rw [hback]; ring

private lemma mixedKroneckerEmbed_grad {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (i : Fin (L + 1)) :
    (∀ (r : Fin (c i.succ * n i.succ)) (col : Fin (c i.castSucc * n i.castSucc)),
      (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
        (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W r col =
      a i.succ ⟨r.val % c i.succ, Nat.mod_lt r.val (hc i.succ)⟩ *
        (backpropGrad σ σ' θ x δ_out i).W
          ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
          ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩) ∧
    (∀ (r : Fin (c i.succ * n i.succ)),
      (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
        (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b r =
      a i.succ ⟨r.val % c i.succ, Nat.mod_lt r.val (hc i.succ)⟩ *
        (backpropGrad σ σ' θ x δ_out i).b
          ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩) := by
  constructor
  · intro r col
    simp only [backpropGrad]
    rw [mixedKroneckerEmbed_sensitivities c hc hc0 hcL a ha σ σ' θ x δ_out i r,
      mixedKroneckerEmbed_activations c hc hc0 a ha σ θ x i.castSucc col]
    ring
  · intro r
    simp only [backpropGrad]
    exact mixedKroneckerEmbed_sensitivities c hc hc0 hcL a ha σ σ' θ x δ_out i r

private lemma mixedKroneckerEmbed_grad_norms {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (i : Fin (L + 1)) :
    frobSq (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W =
      (c i.castSucc : ℝ) * sqNorm (a i.succ) * frobSq (backpropGrad σ σ' θ x δ_out i).W ∧
    sqNorm (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b =
      sqNorm (a i.succ) * sqNorm (backpropGrad σ σ' θ x δ_out i).b := by
  obtain ⟨hW, hb⟩ := mixedKroneckerEmbed_grad c hc hc0 hcL a ha σ σ' θ x δ_out i
  constructor
  · unfold frobSq frobNormSq sqNorm
    rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
    simp_rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
      Fintype.sum_prod_type]
    have hterm : ∀ (u : Fin (n i.succ)) (qr : Fin (c i.succ))
        (v : Fin (n i.castSucc)) (qc : Fin (c i.castSucc)),
        ((backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
          (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W
          (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr))
          (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (v, qc))) ^ 2 =
        (a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
      intro u qr v qc
      rw [hW]
      have hdr : (c i.succ * u.val + qr.val) / c i.succ = u.val := by
        rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
      have hmr : (c i.succ * u.val + qr.val) % c i.succ = qr.val := by
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt qr.isLt]
      have hdc : (c i.castSucc * v.val + qc.val) / c i.castSucc = v.val := by
        rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt qc.isLt, add_zero]
      have hu : (⟨(c i.succ * u.val + qr.val) / c i.succ,
          Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr)).isLt⟩ :
          Fin (n i.succ)) = u := Fin.ext hdr
      have hqr : (⟨(c i.succ * u.val + qr.val) % c i.succ,
          Nat.mod_lt (c i.succ * u.val + qr.val) (hc i.succ)⟩ : Fin (c i.succ)) = qr := Fin.ext hmr
      have hv : (⟨(c i.castSucc * v.val + qc.val) / c i.castSucc,
          Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (v, qc)).isLt⟩ :
          Fin (n i.castSucc)) = v := Fin.ext hdc
      simp only [kronEquiv, Equiv.coe_fn_mk]
      rw [hu, hqr, hv, mul_pow]
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    calc ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            ∑ v : Fin (n i.castSucc), (c i.castSucc : ℝ) *
              ((a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2)
        = ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            (c i.castSucc : ℝ) * (a i.succ qr) ^ 2 *
              ∑ v : Fin (n i.castSucc), ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
          refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun qr _ => ?_
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun v _ => by ring
      _ = ∑ u : Fin (n i.succ),
            ((c i.castSucc : ℝ) * (∑ qr : Fin (c i.succ), (a i.succ qr) ^ 2)) *
              ∑ v : Fin (n i.castSucc), ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
          refine Finset.sum_congr rfl fun u _ => ?_
          rw [← Finset.sum_mul, ← Finset.mul_sum]
      _ = (c i.castSucc : ℝ) * (∑ qr : Fin (c i.succ), (a i.succ qr) ^ 2) *
            ∑ u : Fin (n i.succ), ∑ v : Fin (n i.castSucc),
              ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
          rw [← Finset.mul_sum]
  · unfold sqNorm
    rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
    have hterm : ∀ (u : Fin (n i.succ)) (qr : Fin (c i.succ)),
        ((backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
          (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b
          (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr))) ^ 2 =
        (a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).b u) ^ 2 := by
      intro u qr
      rw [hb]
      have hdr : (c i.succ * u.val + qr.val) / c i.succ = u.val := by
        rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
      have hmr : (c i.succ * u.val + qr.val) % c i.succ = qr.val := by
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt qr.isLt]
      have hu : (⟨(c i.succ * u.val + qr.val) / c i.succ,
          Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr)).isLt⟩ :
          Fin (n i.succ)) = u := Fin.ext hdr
      have hqr : (⟨(c i.succ * u.val + qr.val) % c i.succ,
          Nat.mod_lt (c i.succ * u.val + qr.val) (hc i.succ)⟩ : Fin (c i.succ)) = qr := Fin.ext hmr
      simp only [kronEquiv, Equiv.coe_fn_mk]
      rw [hu, hqr, mul_pow]
    calc ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            ((backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
              (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
              (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b
              (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr))) ^ 2
        = ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            (a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).b u) ^ 2 := by
          simp_rw [hterm]
      _ = (∑ qr : Fin (c i.succ), (a i.succ qr) ^ 2) *
            ∑ u : Fin (n i.succ), ((backpropGrad σ σ' θ x δ_out i).b u) ^ 2 := by
          simp_rw [← Finset.sum_mul, ← Finset.mul_sum]

private lemma stageAlloc_sum {L : ℕ} (ℓ : Fin L) {k : ℕ} (_hk : 0 < k)
    {a : Fin k → ℝ} (ha : IsCCAlloc a) (t : Fin (L + 2)) :
    ∑ q : Fin (stageMult ℓ k t), stageAlloc ℓ a t q = 1 := by
  by_cases ht : t = ℓ.castSucc.succ
  · subst ht
    let e : Fin (stageMult ℓ k ℓ.castSucc.succ) ≃ Fin k :=
      { toFun := fun q => ⟨q.val, by have hq := q.isLt; simp [stageMult] at hq; exact hq⟩
        invFun := fun j => ⟨j.val, by simp [stageMult, j.isLt]⟩
        left_inv := fun _ => by ext; rfl
        right_inv := fun _ => by ext; rfl }
    rw [← e.symm.sum_comp]
    have hsum : ∑ j : Fin k, stageAlloc ℓ a ℓ.castSucc.succ (e.symm j) = ∑ j : Fin k, a j := by
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [stageAlloc, e]
    rw [hsum]
    exact ha
  · have hcard : stageMult ℓ k t = 1 := by simp [stageMult, ht]
    let q0 : Fin (stageMult ℓ k t) := ⟨0, by rw [hcard]; exact Nat.zero_lt_one⟩
    rw [Finset.sum_eq_single q0]
    · simp [stageAlloc, ht]
    · intro q _ hq
      exfalso; apply hq; ext
      have hq1 : q.val < 1 := by simpa [hcard] using q.isLt
      change q.val = 0; omega
    · intro h; exact absurd (Finset.mem_univ q0) h

private lemma stageAlloc_sqNorm_eq {L : ℕ} (ℓ : Fin L) {k : ℕ}
    (a : Fin k → ℝ) :
    sqNorm (stageAlloc ℓ a ℓ.castSucc.succ) = cancellationTension a := by
  unfold sqNorm cancellationTension
  let e : Fin (stageMult ℓ k ℓ.castSucc.succ) ≃ Fin k :=
    { toFun := fun q => ⟨q.val, by have hq := q.isLt; simp [stageMult] at hq; exact hq⟩
      invFun := fun j => ⟨j.val, by simp [stageMult, j.isLt]⟩
      left_inv := fun _ => by ext; rfl
      right_inv := fun _ => by ext; rfl }
  rw [← e.symm.sum_comp]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp [stageAlloc, e]

private lemma stageAlloc_sqNorm_ne {L : ℕ} (ℓ : Fin L) {k : ℕ}
    (a : Fin k → ℝ) {t : Fin (L + 2)} (ht : t ≠ ℓ.castSucc.succ) :
    sqNorm (stageAlloc ℓ a t) = 1 := by
  unfold sqNorm
  have hcard : stageMult ℓ k t = 1 := by simp [stageMult, ht]
  let q0 : Fin (stageMult ℓ k t) := ⟨0, by rw [hcard]; exact Nat.zero_lt_one⟩
  rw [Finset.sum_eq_single q0]
  · simp [stageAlloc, ht]
  · intro q _ hq
    exfalso; apply hq; ext
    have hq1 : q.val < 1 := by simpa [hcard] using q.isLt
    change q.val = 0; omega
  · intro h; exact absurd (Finset.mem_univ q0) h

private lemma kroneckerEmbed_eq_mixed {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (θ : Params n) :
    kroneckerEmbed c hc θ =
      mixedKroneckerEmbed c hc (fun t _ => (c t : ℝ)⁻¹) θ := rfl

private lemma liftStage_kroneckerAlloc_eq {L : ℕ} {n : Fin (L + 2) → ℕ}
    (θ : Params n) (ℓ : Fin L) {k : ℕ} (hk : 0 < k) :
    liftStage θ ℓ hk (kroneckerAlloc k) =
      kroneckerEmbed (stageMult ℓ k)
        (fun t => by unfold stageMult; split_ifs; exact hk; exact Nat.zero_lt_one) θ := by
  funext i; apply Layer.ext
  · ext r col
    simp only [liftStage, mixedKroneckerEmbed, kroneckerEmbed, stageAlloc, kroneckerAlloc, one_div]
    by_cases h : i.castSucc = ℓ.castSucc.succ
    · simp [stageMult, h]
    · simp [stageMult, h]
  · rfl

private lemma kroneckerEmbed_mlpSgdStep {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ) :
    mlpSgdStep σ σ' (kroneckerEmbed c hc θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) η =
    kroneckerEmbed c hc
      (mlpRateSgdStep (kroneckerWeightRate c) (kroneckerBiasRate c) σ σ' θ x δ_out η) := by
  have ha : ∀ t, ∑ _q : Fin (c t), (c t : ℝ)⁻¹ = 1 := by
    intro t
    have hne : (c t : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc t).ne'
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hne]
  funext i; apply Layer.ext
  · ext r col
    have hW := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha
      σ σ' θ x δ_out i).1 r col
    rw [← kroneckerEmbed_eq_mixed] at hW
    have hci : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
    have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
    change (c i.castSucc : ℝ)⁻¹ *
          (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩ -
        η * (backpropGrad σ σ' (kroneckerEmbed c hc θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
          (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W r col =
      (c i.castSucc : ℝ)⁻¹ *
        ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩ -
          ((c i.castSucc : ℝ) / (c i.succ : ℝ) * η) *
            (backpropGrad σ σ' θ x δ_out i).W
              ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
              ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩)
    rw [hW]
    field_simp [hci, hcs]
  · ext r
    have hb := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha
      σ σ' θ x δ_out i).2 r
    rw [← kroneckerEmbed_eq_mixed] at hb
    have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
    simp only [mlpSgdStep, mlpRateSgdStep, kroneckerEmbed, kroneckerBiasRate,
      Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [hb]
    field_simp [hcs]

private lemma kroneckerEmbed_mlpSgdTraj {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (σ σ' : ℝ → ℝ) (x_seq : ℕ → Fin (n 0) → ℝ)
    (δ_seq : ℕ → Fin (n (Fin.last (L + 1))) → ℝ) (η_seq : ℕ → ℝ)
    (θ₀ : Params n) (t : ℕ) :
    mlpSgdTraj σ σ'
      (fun s j => x_seq s ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun s o => δ_seq s ⟨o.val, by simpa [hcL] using o.isLt⟩)
      η_seq (kroneckerEmbed c hc θ₀) t =
    kroneckerEmbed c hc
      (mlpRateSgdTraj (kroneckerWeightRate c) (kroneckerBiasRate c)
        σ σ' x_seq δ_seq η_seq θ₀ t) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [mlpSgdTraj, mlpRateSgdTraj, ih]
    exact kroneckerEmbed_mlpSgdStep c hc hc0 hcL σ σ' _ (x_seq t) (δ_seq t) (η_seq t)

/-- **Theorem 1.4 Upgrade (`theorem_1_4_arbitrary_depth_backprop_and_sgd_rates`)**:
Genuine reverse-mode backpropagation and induced finite-step SGD effective-rate scaling across an
arbitrary-depth network `θ : ArbitraryDepthNet n` (`Params n`) lifted at any internal stage
`ℓ : Fin L` by `k` copies with mixing vector `a ∈ 𝒜_k` (`IsCCAlloc a`, `∑ j, a j = 1`,
`τ_k(a) = cancellationTension a = ∑ j, (a j)²`):
1. **Exact forward evaluation preservation** for every activation `σ` and input `x`.
2. **Prefix layers `m < ℓ` (`m.val < ℓ.val`)**: identical forward activations, identical backward
   sensitivities, and identical parameter gradients `(∇_{W̃_m} L, ∇_{b̃_m} L) = (∇_{W_m} L, ∇_{b_m} L)`
   with `‖∇_{W̃_m} L‖_F² = ‖∇_{W_m} L‖_F²` and `‖∇_{b̃_m} L‖₂² = ‖∇_{b_m} L‖₂²`.
3. **Stage `ℓ` incoming block (`m = ℓ.castSucc`)**: scaled gradients
   `∇_{W̃_ℓ^{(j)}} L = a_j ∇_{W_ℓ} L` and `∇_{b̃_ℓ^{(j)}} L = a_j ∇_{b_ℓ} L`, yielding squared
   gradient norms `τ_k(a) ‖∇_{W_ℓ} L‖_F²` and `τ_k(a) ‖∇_{b_ℓ} L‖₂²` (equal to `(1/k) ‖·‖²` at
   uniform `a = a^K`).
4. **Stage `ℓ + 1` outgoing block (`m = ℓ.succ`)**: replicated column gradients
   `∇_{W̃_{ℓ+1}^{(:, j)}} L = ∇_{W_{ℓ+1}} L` and identical bias gradient `∇_{b̃_{ℓ+1}} L = ∇_{b_{ℓ+1}} L`,
   yielding `‖∇_{W̃_{ℓ+1}} L‖_F² = k ‖∇_{W_{ℓ+1}} L‖_F²` and `‖∇_{b̃_{ℓ+1}} L‖₂² = ‖∇_{b_{ℓ+1}} L‖₂²`.
5. **Suffix layers `m > ℓ + 1` (`ℓ.val + 1 < m.val`)**: identical forward activations, identical
   backward sensitivities, and identical parameter gradients.
6. **Induced effective SGD step-size multipliers & multi-step uniform Kronecker invariance**:
   `η_eff(W_ℓ) = τ_k(a) η` (`= (1/k) η` at `a = a^K`), `η_eff(W_{ℓ+1, cols}) = k η`,
   `η_eff(Θ_m) = η` for all `m ∉ {ℓ, ℓ+1}`, and exact all-step (`∀ t : ℕ`) preservation of the
   uniform Kronecker fiber (`a_j = 1/k ⇒` replicated rows stay identically equal at every step). -/
theorem theorem_1_4_arbitrary_depth_backprop_and_sgd_rates
    {L : ℕ} {n : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : ArbitraryDepthNet n) (ℓ : Fin L)
    {k : ℕ} (hk : 0 < k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (x : Fin (n 0) → ℝ) (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ) :
    let θ_lift := liftStage θ ℓ hk a
    let x_lift := stageInputLift ℓ k x
    let δ_lift := stageOutputLift ℓ k δ_out
    let g_base := backpropGrad σ σ' θ x δ_out
    let g_lift := backpropGrad σ σ' θ_lift x_lift δ_lift
    let θ'_lift := mlpSgdStep σ σ' θ_lift x_lift δ_lift η
    have hL_ne : Fin.last (L + 1) ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp [Fin.last] at hv; omega
    have hℓ_in_ne : ℓ.castSucc.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    have hℓ_out_ne : ℓ.succ.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    -- 1. Forward output preservation
    (∀ o : Fin (n (Fin.last (L + 1))),
      eval σ θ_lift x_lift (unliftedIdx hL_ne o) = eval σ θ x o) ∧
    -- 2. Every layer m < ℓ: identical forward activations, sensitivities, and parameter gradients
    (∀ (m : Fin (L + 1)) (hm : m.val < ℓ.val),
      have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hm_out : m.succ ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      (∀ v, activations σ θ_lift x_lift m.castSucc (unliftedIdx hm_in v) =
          activations σ θ x m.castSucc v) ∧
      (∀ u, activations σ θ_lift x_lift m.succ (unliftedIdx hm_out u) =
          activations σ θ x m.succ u) ∧
      (∀ u, backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
          backpropSensitivities σ σ' θ x δ_out m u) ∧
      (∀ u v, (g_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (g_base m).W u v) ∧
      (∀ u, (g_lift m).b (unliftedIdx hm_out u) = (g_base m).b u) ∧
      frobSq (g_lift m).W = frobSq (g_base m).W ∧
      sqNorm (g_lift m).b = sqNorm (g_base m).b) ∧
    -- 3. Stage ℓ incoming weights and biases: a_j-scaled gradients and τ_k(a) norm scaling
    ((∀ (u : Fin (n ℓ.castSucc.succ)) (j : Fin k) (v : Fin (n ℓ.castSucc.castSucc)),
        (g_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
          a j * (g_base ℓ.castSucc).W u v) ∧
     (∀ (u : Fin (n ℓ.castSucc.succ)) (j : Fin k),
        (g_lift ℓ.castSucc).b (liftedCopyIdx ℓ u j) = a j * (g_base ℓ.castSucc).b u) ∧
     frobSq (g_lift ℓ.castSucc).W = cancellationTension a * frobSq (g_base ℓ.castSucc).W ∧
     sqNorm (g_lift ℓ.castSucc).b = cancellationTension a * sqNorm (g_base ℓ.castSucc).b) ∧
    -- 4. Stage ℓ + 1 outgoing weights and biases: replicated column gradients and k norm scaling
    ((∀ (u : Fin (n ℓ.succ.succ)) (v : Fin (n ℓ.castSucc.succ)) (j : Fin k),
        (g_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
          (g_base ℓ.succ).W u v) ∧
     (∀ (u : Fin (n ℓ.succ.succ)),
        (g_lift ℓ.succ).b (unliftedIdx hℓ_out_ne u) = (g_base ℓ.succ).b u) ∧
     frobSq (g_lift ℓ.succ).W = (k : ℝ) * frobSq (g_base ℓ.succ).W ∧
     sqNorm (g_lift ℓ.succ).b = sqNorm (g_base ℓ.succ).b) ∧
    -- 5. Every layer m > ℓ + 1: identical forward activations, sensitivities, and parameter gradients
    (∀ (m : Fin (L + 1)) (hm : ℓ.val + 1 < m.val),
      have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hm_out : m.succ ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      (∀ v, activations σ θ_lift x_lift m.castSucc (unliftedIdx hm_in v) =
          activations σ θ x m.castSucc v) ∧
      (∀ u, activations σ θ_lift x_lift m.succ (unliftedIdx hm_out u) =
          activations σ θ x m.succ u) ∧
      (∀ u, backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
          backpropSensitivities σ σ' θ x δ_out m u) ∧
      (∀ u v, (g_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (g_base m).W u v) ∧
      (∀ u, (g_lift m).b (unliftedIdx hm_out u) = (g_base m).b u) ∧
      frobSq (g_lift m).W = frobSq (g_base m).W ∧
      sqNorm (g_lift m).b = sqNorm (g_base m).b) ∧
    -- 6. Induced effective SGD step-size multipliers & all-step uniform Kronecker fiber invariance
    ((∀ (u : Fin (n ℓ.castSucc.succ)) (v : Fin (n ℓ.castSucc.castSucc)),
        ∑ j : Fin k, a j * (θ'_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
          (θ ℓ.castSucc).W u v - (cancellationTension a * η) * (g_base ℓ.castSucc).W u v) ∧
     (∀ (u : Fin (n ℓ.succ.succ)) (v : Fin (n ℓ.castSucc.succ)),
        ∑ j : Fin k, (θ'_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
          (θ ℓ.succ).W u v - ((k : ℝ) * η) * (g_base ℓ.succ).W u v) ∧
     (∀ (m : Fin (L + 1)) (hm : m.val < ℓ.val ∨ ℓ.val + 1 < m.val),
        have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
          intro h; have hv := congrArg Fin.val h; simp at hv; omega
        have hm_out : m.succ ≠ ℓ.castSucc.succ := by
          intro h; have hv := congrArg Fin.val h; simp at hv; omega
        (∀ u v, (θ'_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) =
            (θ m).W u v - η * (g_base m).W u v) ∧
        (∀ u, (θ'_lift m).b (unliftedIdx hm_out u) = (θ m).b u - η * (g_base m).b u)) ∧
     (∀ (x_seq : ℕ → Fin (n 0) → ℝ) (δ_seq : ℕ → Fin (n (Fin.last (L + 1))) → ℝ)
        (η_seq : ℕ → ℝ) (t : ℕ),
        let traj := mlpSgdTraj σ σ' (fun s => stageInputLift ℓ k (x_seq s))
          (fun s => stageOutputLift ℓ k (δ_seq s)) η_seq
          (liftStage θ ℓ hk (kroneckerAlloc k)) t
        traj = liftStage (mlpRateSgdTraj (kroneckerWeightRate (stageMult ℓ k))
            (kroneckerBiasRate (stageMult ℓ k)) σ σ' x_seq δ_seq η_seq θ t)
          ℓ hk (kroneckerAlloc k) ∧
        ∀ (u : Fin (n ℓ.castSucc.succ)) (j₁ j₂ : Fin k) (v : Fin (n ℓ.castSucc.castSucc)),
          (traj ℓ.castSucc).W (liftedCopyIdx ℓ u j₁) (unliftedIdx hℓ_in_ne v) =
            (traj ℓ.castSucc).W (liftedCopyIdx ℓ u j₂) (unliftedIdx hℓ_in_ne v) ∧
          (traj ℓ.castSucc).b (liftedCopyIdx ℓ u j₁) =
            (traj ℓ.castSucc).b (liftedCopyIdx ℓ u j₂))) := by
  intro θ_lift x_lift δ_lift g_base g_lift θ'_lift hL_ne hℓ_in_ne hℓ_out_ne
  let c := stageMult ℓ k
  have hc : ∀ t, 0 < c t := fun t => by unfold c stageMult; split_ifs; exact hk; exact Nat.zero_lt_one
  have hc0 : c 0 = 1 := by
    have h0 : (0 : Fin (L + 2)) ≠ ℓ.castSucc.succ := (Fin.succ_ne_zero _).symm
    simp [c, stageMult, h0]
  have hcL : c (Fin.last (L + 1)) = 1 := by simp [c, stageMult, hL_ne]
  have ha_all : ∀ t, ∑ q : Fin (c t), stageAlloc ℓ a t q = 1 := stageAlloc_sum ℓ hk ha
  have hθ_def : mixedKroneckerEmbed c hc (stageAlloc ℓ a) θ = θ_lift := rfl
  have hx_def : (fun j : Fin (c 0 * n 0) => x ⟨j.val, by simpa [hc0] using j.isLt⟩) = x_lift := rfl
  have hδ_def : (fun o : Fin (c (Fin.last (L + 1)) * n (Fin.last (L + 1))) =>
      δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) = δ_lift := rfl
  have hact := mixedKroneckerEmbed_activations c hc hc0 (stageAlloc ℓ a) ha_all σ θ x
  rw [hθ_def, hx_def] at hact
  have hsens := mixedKroneckerEmbed_sensitivities c hc hc0 hcL (stageAlloc ℓ a) ha_all σ σ' θ x δ_out
  rw [hθ_def, hx_def, hδ_def] at hsens
  have hgrad := mixedKroneckerEmbed_grad c hc hc0 hcL (stageAlloc ℓ a) ha_all σ σ' θ x δ_out
  have hnorms := mixedKroneckerEmbed_grad_norms c hc hc0 hcL (stageAlloc ℓ a) ha_all σ σ' θ x δ_out
  have hunlifted_act : ∀ {t : Fin (L + 2)} (ht : t ≠ ℓ.castSucc.succ) (u : Fin (n t)),
      activations σ θ_lift x_lift t (unliftedIdx ht u) = activations σ θ x t u := by
    intro t ht u
    have h1 := hact t (unliftedIdx ht u)
    have hct : c t = 1 := by simp [c, stageMult, ht]
    have hidx : (⟨(unliftedIdx (n := n) (k := k) ht u).val / c t,
        Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) ht u).isLt⟩ : Fin (n t)) = u := by
      ext; simp [unliftedIdx, hct]
    rw [hidx] at h1
    exact h1
  have hunlifted_sens : ∀ {m : Fin (L + 1)} (hm_out : m.succ ≠ ℓ.castSucc.succ)
      (u : Fin (n m.succ)),
      backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
        backpropSensitivities σ σ' θ x δ_out m u := by
    intro m hm_out u
    have h1 := hsens m (unliftedIdx hm_out u)
    have hcm : c m.succ = 1 := by simp [c, stageMult, hm_out]
    have hidx : (⟨(unliftedIdx (n := n) (k := k) hm_out u).val / c m.succ,
        Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_out u).isLt⟩ : Fin (n m.succ)) = u := by
      ext; simp [unliftedIdx, hcm]
    have ha1 : stageAlloc ℓ a m.succ ⟨(unliftedIdx (n := n) (k := k) hm_out u).val % c m.succ,
        Nat.mod_lt _ (hc m.succ)⟩ = 1 := by simp [stageAlloc, hm_out]
    rw [hidx, ha1, one_mul] at h1
    exact h1
  have hunlifted_layer : ∀ (m : Fin (L + 1))
      (hm_in : m.castSucc ≠ ℓ.castSucc.succ) (hm_out : m.succ ≠ ℓ.castSucc.succ),
      (∀ v, activations σ θ_lift x_lift m.castSucc (unliftedIdx hm_in v) =
          activations σ θ x m.castSucc v) ∧
      (∀ u, activations σ θ_lift x_lift m.succ (unliftedIdx hm_out u) =
          activations σ θ x m.succ u) ∧
      (∀ u, backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
          backpropSensitivities σ σ' θ x δ_out m u) ∧
      (∀ u v, (g_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (g_base m).W u v) ∧
      (∀ u, (g_lift m).b (unliftedIdx hm_out u) = (g_base m).b u) ∧
      frobSq (g_lift m).W = frobSq (g_base m).W ∧
      sqNorm (g_lift m).b = sqNorm (g_base m).b := by
    intro m hm_in hm_out
    refine ⟨hunlifted_act hm_in, hunlifted_act hm_out, hunlifted_sens hm_out, ?_, ?_, ?_, ?_⟩
    · intro u v
      dsimp only [g_lift, g_base, backpropGrad]
      rw [hunlifted_sens hm_out u, hunlifted_act hm_in v]
    · intro u
      dsimp only [g_lift, g_base, backpropGrad]
      exact hunlifted_sens hm_out u
    · have hnW := (hnorms m).1
      have hcin : c m.castSucc = 1 := by simp [c, stageMult, hm_in]
      have hsq1 : sqNorm (stageAlloc ℓ a m.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hm_out
      exact hnW.trans (by rw [hcin, Nat.cast_one, one_mul, hsq1, one_mul])
    · have hnb := (hnorms m).2
      have hsq1 : sqNorm (stageAlloc ℓ a m.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hm_out
      exact hnb.trans (by rw [hsq1, one_mul])
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- 1. Forward eval preservation
    intro o
    exact hunlifted_act hL_ne o
  · -- 2. Prefix layers m < ℓ
    intro m hm
    have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    have hm_out : m.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    exact hunlifted_layer m hm_in hm_out
  · -- 3. Stage ℓ incoming block
    have hck : c ℓ.castSucc.succ = k := by simp [c, stageMult]
    have hcin : c ℓ.castSucc.castSucc = 1 := by simp [c, stageMult, hℓ_in_ne]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro u j v
      have hW := (hgrad ℓ.castSucc).1 (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v)
      rw [hθ_def, hx_def, hδ_def] at hW
      have hdr : (liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
      have hmr : (liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ = j.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
      have hu' : (⟨(liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hdr
      have hv' : (⟨(unliftedIdx (n := n) (k := k) hℓ_in_ne v).val / c ℓ.castSucc.castSucc, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_in_ne v).isLt⟩ :
          Fin (n ℓ.castSucc.castSucc)) = v := by ext; simp [unliftedIdx, hcin]
      have ha_j : stageAlloc ℓ a ℓ.castSucc.succ
          ⟨(liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ, Nat.mod_lt _ (hc _)⟩ = a j := by
        simp only [stageAlloc, ↓reduceDIte]
        exact congrArg a (Fin.ext hmr)
      rw [hu', hv', ha_j] at hW
      exact hW
    · intro u j
      have hb := (hgrad ℓ.castSucc).2 (liftedCopyIdx ℓ u j)
      rw [hθ_def, hx_def, hδ_def] at hb
      have hdr : (liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
      have hmr : (liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ = j.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
      have hu' : (⟨(liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hdr
      have ha_j : stageAlloc ℓ a ℓ.castSucc.succ
          ⟨(liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ, Nat.mod_lt _ (hc _)⟩ = a j := by
        simp only [stageAlloc, ↓reduceDIte]
        exact congrArg a (Fin.ext hmr)
      rw [hu', ha_j] at hb
      exact hb
    · have hnW := (hnorms ℓ.castSucc).1
      have hsq : sqNorm (stageAlloc ℓ a ℓ.castSucc.succ) = cancellationTension a :=
        stageAlloc_sqNorm_eq ℓ a
      exact hnW.trans (by rw [hcin, Nat.cast_one, one_mul, hsq])
    · have hnb := (hnorms ℓ.castSucc).2
      have hsq : sqNorm (stageAlloc ℓ a ℓ.castSucc.succ) = cancellationTension a :=
        stageAlloc_sqNorm_eq ℓ a
      exact hnb.trans (by rw [hsq])
  · -- 4. Stage ℓ + 1 outgoing block
    have hck : c ℓ.succ.castSucc = k := by
      change c ℓ.castSucc.succ = k; simp [c, stageMult]
    have hcout : c ℓ.succ.succ = 1 := by simp [c, stageMult, hℓ_out_ne]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro u v j
      have hW := (hgrad ℓ.succ).1 (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j)
      rw [hθ_def, hx_def, hδ_def] at hW
      have hu' : (⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val / c ℓ.succ.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_out_ne u).isLt⟩ :
          Fin (n ℓ.succ.succ)) = u := by ext; simp [unliftedIdx, hcout]
      have hdc : (liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc = v.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
      have hv' : (⟨(liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ v j).isLt⟩ :
          Fin (n ℓ.succ.castSucc)) = v := Fin.ext hdc
      have ha1 : stageAlloc ℓ a ℓ.succ.succ
          ⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val % c ℓ.succ.succ, Nat.mod_lt _ (hc _)⟩ = 1 := by
        simp [stageAlloc, hℓ_out_ne]
      rw [hu', hv', ha1, one_mul] at hW
      exact hW
    · intro u
      dsimp only [g_lift, g_base, backpropGrad]
      exact hunlifted_sens hℓ_out_ne u
    · have hnW := (hnorms ℓ.succ).1
      have hsq1 : sqNorm (stageAlloc ℓ a ℓ.succ.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hℓ_out_ne
      exact hnW.trans (by rw [hck, hsq1, mul_one])
    · have hnb := (hnorms ℓ.succ).2
      have hsq1 : sqNorm (stageAlloc ℓ a ℓ.succ.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hℓ_out_ne
      exact hnb.trans (by rw [hsq1, one_mul])
  · -- 5. Suffix layers m > ℓ + 1
    intro m hm
    have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    have hm_out : m.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    exact hunlifted_layer m hm_in hm_out
  · -- 6. Effective SGD step-size multipliers & all-step uniform Kronecker invariance
    have hck : c ℓ.castSucc.succ = k := by simp [c, stageMult]
    have hcin : c ℓ.castSucc.castSucc = 1 := by simp [c, stageMult, hℓ_in_ne]
    have hcout : c ℓ.succ.succ = 1 := by simp [c, stageMult, hℓ_out_ne]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro u v
      have hterm : ∀ j : Fin k,
          a j * (θ'_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
            a j * (θ ℓ.castSucc).W u v -
              (a j) ^ 2 * (η * (g_base ℓ.castSucc).W u v) := by
        intro j
        have hW_grad := (hgrad ℓ.castSucc).1 (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v)
        rw [hθ_def, hx_def, hδ_def] at hW_grad
        have hdr : (liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ = u.val := by
          simp only [liftedCopyIdx, hck]
          rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
        have hmr : (liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ = j.val := by
          simp only [liftedCopyIdx, hck]
          rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
        have hu' : (⟨(liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j).isLt⟩ :
            Fin (n ℓ.castSucc.succ)) = u := Fin.ext hdr
        have hv' : (⟨(unliftedIdx (n := n) (k := k) hℓ_in_ne v).val / c ℓ.castSucc.castSucc, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_in_ne v).isLt⟩ :
            Fin (n ℓ.castSucc.castSucc)) = v := by ext; simp [unliftedIdx, hcin]
        have ha_j : stageAlloc ℓ a ℓ.castSucc.succ
            ⟨(liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ, Nat.mod_lt _ (hc _)⟩ = a j := by
          simp only [stageAlloc, ↓reduceDIte]; exact congrArg a (Fin.ext hmr)
        have ha_in : stageAlloc ℓ a ℓ.castSucc.castSucc
            ⟨(unliftedIdx (n := n) (k := k) hℓ_in_ne v).val % c ℓ.castSucc.castSucc,
              Nat.mod_lt _ (hc _)⟩ = 1 := by simp [stageAlloc, hℓ_in_ne]
        have hg_eq : (g_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
            a j * (g_base ℓ.castSucc).W u v := by
          rw [hu', hv', ha_j] at hW_grad
          exact hW_grad
        have hθ_eq : (θ_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
            (θ ℓ.castSucc).W u v := by
          simp [θ_lift, liftStage, mixedKroneckerEmbed, c, hu', hv', ha_in]
        dsimp only [θ'_lift, mlpSgdStep]
        change a j * ((θ_lift ℓ.castSucc).W _ _ - η * (g_lift ℓ.castSucc).W _ _) = _
        rw [hθ_eq, hg_eq]; ring
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul]
      have ha1 : ∑ j : Fin k, a j = 1 := ha
      rw [ha1, one_mul]; unfold cancellationTension sqNorm; ring
    · intro u v
      have hck' : c ℓ.succ.castSucc = k := hck
      have hterm : ∀ j : Fin k,
          (θ'_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
            a j * (θ ℓ.succ).W u v - η * (g_base ℓ.succ).W u v := by
        intro j
        have hW_grad := (hgrad ℓ.succ).1 (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j)
        rw [hθ_def, hx_def, hδ_def] at hW_grad
        have hu' : (⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val / c ℓ.succ.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_out_ne u).isLt⟩ :
            Fin (n ℓ.succ.succ)) = u := by ext; simp [unliftedIdx, hcout]
        have hdc : (liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc = v.val := by
          simp only [liftedCopyIdx, hck']
          rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
        have hmc : (liftedCopyIdx (n := n) ℓ v j).val % c ℓ.succ.castSucc = j.val := by
          simp only [liftedCopyIdx, hck']
          rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
        have hv' : (⟨(liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ v j).isLt⟩ :
            Fin (n ℓ.succ.castSucc)) = v := Fin.ext hdc
        have ha1 : stageAlloc ℓ a ℓ.succ.succ
            ⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val % c ℓ.succ.succ, Nat.mod_lt _ (hc _)⟩ = 1 := by
          simp [stageAlloc, hℓ_out_ne]
        have ha_j : stageAlloc ℓ a ℓ.succ.castSucc
            ⟨(liftedCopyIdx (n := n) ℓ v j).val % c ℓ.succ.castSucc, Nat.mod_lt _ (hc _)⟩ = a j := by
          change stageAlloc ℓ a ℓ.castSucc.succ _ = a j
          simp only [stageAlloc, ↓reduceDIte]; exact congrArg a (Fin.ext hmc)
        have hg_eq : (g_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
            (g_base ℓ.succ).W u v := by
          rw [hu', hv', ha1, one_mul] at hW_grad
          exact hW_grad
        have hθ_eq : (θ_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
            a j * (θ ℓ.succ).W u v := by
          change stageAlloc ℓ a ℓ.succ.castSucc
              ⟨(liftedCopyIdx (n := n) ℓ v j).val % c ℓ.succ.castSucc, Nat.mod_lt _ (hc _)⟩ *
            (θ ℓ.succ).W
              ⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val / c ℓ.succ.succ,
                Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_out_ne u).isLt⟩
              ⟨(liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc,
                Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ v j).isLt⟩ = _
          rw [ha_j, hu', hv']
        dsimp only [θ'_lift, mlpSgdStep]
        change (θ_lift ℓ.succ).W _ _ - η * (g_lift ℓ.succ).W _ _ = _
        rw [hθ_eq, hg_eq]
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have ha1 : ∑ j : Fin k, a j = 1 := ha
      rw [ha1, one_mul]
    · intro m hm
      have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hm_out : m.succ ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hlay := hunlifted_layer m hm_in hm_out
      have hcm_in : c m.castSucc = 1 := by simp [c, stageMult, hm_in]
      have hcm_out : c m.succ = 1 := by simp [c, stageMult, hm_out]
      constructor
      · intro u v
        have hu' : (⟨(unliftedIdx (n := n) (k := k) hm_out u).val / c m.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_out u).isLt⟩ :
            Fin (n m.succ)) = u := by ext; simp [unliftedIdx, hcm_out]
        have hv' : (⟨(unliftedIdx (n := n) (k := k) hm_in v).val / c m.castSucc, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_in v).isLt⟩ :
            Fin (n m.castSucc)) = v := by ext; simp [unliftedIdx, hcm_in]
        have ha_in : stageAlloc ℓ a m.castSucc
            ⟨(unliftedIdx (n := n) (k := k) hm_in v).val % c m.castSucc, Nat.mod_lt _ (hc _)⟩ = 1 := by
          simp [stageAlloc, hm_in]
        have hθ_eq : (θ_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (θ m).W u v := by
          simp [θ_lift, liftStage, mixedKroneckerEmbed, c, hu', hv', ha_in]
        change (θ_lift m).W _ _ - η * (g_lift m).W _ _ = _
        rw [hθ_eq, hlay.2.2.2.1 u v]
      · intro u
        have hu' : (⟨(unliftedIdx (n := n) (k := k) hm_out u).val / c m.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_out u).isLt⟩ :
            Fin (n m.succ)) = u := by ext; simp [unliftedIdx, hcm_out]
        have hθ_eq : (θ_lift m).b (unliftedIdx hm_out u) = (θ m).b u := by
          simp [θ_lift, liftStage, mixedKroneckerEmbed, c, hu']
        change (θ_lift m).b _ - η * (g_lift m).b _ = _
        rw [hθ_eq, hlay.2.2.2.2.1 u]
    · intro x_seq δ_seq η_seq t
      have htraj : mlpSgdTraj σ σ' (fun s => stageInputLift ℓ k (x_seq s))
            (fun s => stageOutputLift ℓ k (δ_seq s)) η_seq
            (liftStage θ ℓ hk (kroneckerAlloc k)) t =
          liftStage (mlpRateSgdTraj (kroneckerWeightRate c) (kroneckerBiasRate c)
              σ σ' x_seq δ_seq η_seq θ t) ℓ hk (kroneckerAlloc k) := by
        rw [liftStage_kroneckerAlloc_eq, liftStage_kroneckerAlloc_eq]
        exact kroneckerEmbed_mlpSgdTraj c hc hc0 hcL σ σ' x_seq δ_seq η_seq θ t
      refine ⟨htraj, ?_⟩
      intro u j₁ j₂ v
      rw [htraj]
      have hd1 : (liftedCopyIdx (n := n) ℓ u j₁).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]; rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j₁.isLt, add_zero]
      have hd2 : (liftedCopyIdx (n := n) ℓ u j₂).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]; rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j₂.isLt, add_zero]
      have hu1 : (⟨(liftedCopyIdx (n := n) ℓ u j₁).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j₁).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hd1
      have hu2 : (⟨(liftedCopyIdx (n := n) ℓ u j₂).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j₂).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hd2
      constructor
      · simp only [liftStage, mixedKroneckerEmbed]; rw [hu1, hu2]
      · simp only [liftStage, mixedKroneckerEmbed]; rw [hu1, hu2]

/-! ## Section 8: Stage Rate Duality and Exact Rescaled-SGD Step Commutativity (Corollary A.1(2)) -/

/-- Single-active-copy corner allocation `e_m ∈ 𝒜_k` (`a_m = 1`, `a_j = 0` for `j ≠ m`). -/
def cornerAlloc {k : ℕ} (m : Fin k) : Fin k → ℝ :=
  fun j => if j = m then 1 else 0

/-- Effective outgoing learning rate `η_eff(V) = k η` of a `k`-copy lifted stage. -/
def stageOutgoingEffRate (k : ℕ) (η : ℝ) : ℝ := (k : ℝ) * η

/-- Effective incoming learning rate `η_eff(W) = τ_k(a) η` of a `k`-copy lifted stage. -/
def stageIncomingEffRate {k : ℕ} (a : Fin k → ℝ) (η : ℝ) : ℝ :=
  cancellationTension a * η

/-- Layerwise learning-rate rescaled 1-step finite-`η` SGD update on a `k`-copy stage-lifted
network (`η_V = η / k` on stage-`(ℓ+1)` outgoing weights, `η_W = (1 / τ_k(a^K)) η = k η` on
stage-`ℓ` incoming weights & biases, and `η` on all remaining layers/biases). -/
def stageRescaledSgdStep {L : ℕ} {n : Fin (L + 2) → ℕ}
    (ℓ : Fin L) {k : ℕ} (_hk : 0 < k)
    (σ σ' : ℝ → ℝ) (θ_lift : Params (stageWidths n ℓ k))
    (x_lift : Fin (stageWidths n ℓ k 0) → ℝ)
    (δ_lift : Fin (stageWidths n ℓ k (Fin.last (L + 1))) → ℝ) (η : ℝ) :
    Params (stageWidths n ℓ k) :=
  mlpRateSgdStep
    (fun i => (kroneckerWeightRate (stageMult ℓ k) i)⁻¹)
    (fun i => (kroneckerBiasRate (stageMult ℓ k) i)⁻¹)
    σ σ' θ_lift x_lift δ_lift η

/-- Right-derivative gate `1_{z > 0}` of `relu`. -/
def reluRightDeriv (z : ℝ) : ℝ := if 0 < z then 1 else 0

/-- Positive-homogeneity `(α, 1/α)` rescaling `(W₀, b₀, W₁, b₁) ↦ (α W₀, α b₀, α⁻¹ W₁, b₁)`
on a 1-hidden-layer (`L = 1`) MLP. -/
def reluAlphaRescale {n : Fin 3 → ℕ} (α : ℝ) (θ : Params n) : Params n :=
  Fin.cases
    { W := α • (θ 0).W, b := α • (θ 0).b }
    (fun j => Fin.cases
      { W := α⁻¹ • (θ 1).W, b := (θ 1).b }
      (fun k => Fin.elim0 k) j)

private lemma relu_pos_homog {α : ℝ} (hα : 0 < α) (z : ℝ) :
    relu (α * z) = α * relu z := by
  unfold relu
  rcases le_total z 0 with hz | hz
  · rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos hα.le hz), max_eq_right hz, mul_zero]
  · rw [max_eq_left (mul_nonneg hα.le hz), max_eq_left hz]

private lemma reluRightDeriv_pos_homog {α : ℝ} (hα : 0 < α) (z : ℝ) :
    reluRightDeriv (α * z) = reluRightDeriv z := by
  unfold reluRightDeriv
  have hiff : 0 < α * z ↔ 0 < z := mul_pos_iff_of_pos_left hα
  by_cases hz : 0 < z
  · rw [ite_eq_left (hiff.mpr hz), ite_eq_left hz]
  · rw [ite_eq_right (mt hiff.mp hz), ite_eq_right hz]

private lemma reluAlphaRescale_eval {n : Fin 3 → ℕ} {α : ℝ} (hα : 0 < α)
    (θ : Params n) (x : Fin (n 0) → ℝ) :
    eval relu (reluAlphaRescale α θ) x = eval relu θ x := by
  have hact1 : ∀ r : Fin (n 1),
      activations relu (reluAlphaRescale α θ) x 1 r = α * activations relu θ x 1 r := by
    intro r
    change activations relu (reluAlphaRescale α θ) x (0 : Fin 2).succ r =
      α * activations relu θ x (0 : Fin 2).succ r
    rw [activations_succ, activations_succ]
    simp only [show (0 : Fin 2).val < 1 by decide, ↓reduceIte]
    have haff : ((reluAlphaRescale α θ 0).W r ⬝ᵥ x) + (reluAlphaRescale α θ 0).b r =
        α * (((θ 0).W r ⬝ᵥ x) + (θ 0).b r) := by
      unfold dotProduct
      change (∑ j : Fin (n 0), (α * (θ 0).W r j) * x j) + α * (θ 0).b r =
        α * ((∑ j : Fin (n 0), (θ 0).W r j * x j) + (θ 0).b r)
      rw [mul_add, Finset.mul_sum]
      congr 1; exact Finset.sum_congr rfl fun _ _ => by ring
    change relu (((reluAlphaRescale α θ 0).W r ⬝ᵥ x) + (reluAlphaRescale α θ 0).b r) =
      α * relu (((θ 0).W r ⬝ᵥ x) + (θ 0).b r)
    rw [haff, relu_pos_homog hα]
  ext o
  change activations relu (reluAlphaRescale α θ) x (1 : Fin 2).succ o =
    activations relu θ x (1 : Fin 2).succ o
  rw [activations_succ, activations_succ]
  simp only [show ¬ ((1 : Fin 2).val < 1) by decide, ↓reduceIte]
  change ((α⁻¹ • (θ 1).W) o ⬝ᵥ activations relu (reluAlphaRescale α θ) x 1) + (θ 1).b o =
    ((θ 1).W o ⬝ᵥ activations relu θ x 1) + (θ 1).b o
  congr 1
  unfold dotProduct
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [hact1 r]
  simp only [Matrix.smul_apply, smul_eq_mul]
  field_simp [hα.ne']

private lemma reluAlphaRescale_mlpSgdStep {n : Fin 3 → ℕ} {k : ℕ} (hk : 0 < k)
    (θ : Params n) (x : Fin (n 0) → ℝ) (δ_out : Fin (n (Fin.last 2)) → ℝ) (η : ℝ) :
    let α := Real.sqrt (k : ℝ)
    mlpSgdStep relu reluRightDeriv (reluAlphaRescale α θ) x δ_out η =
      reluAlphaRescale α
        (mlpRateSgdStep (kroneckerWeightRate ![1, k, 1]) (kroneckerBiasRate ![1, k, 1])
          relu reluRightDeriv θ x δ_out η) := by
  intro α
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hα : 0 < α := Real.sqrt_pos.mpr hk_pos
  have hα_sq : α ^ 2 = (k : ℝ) := Real.sq_sqrt hk_pos.le
  have hpre0 : ∀ r : Fin (n 1),
      preactivations relu (reluAlphaRescale α θ) x 0 r = α * preactivations relu θ x 0 r := by
    intro r
    unfold preactivations dotProduct
    change (∑ j : Fin (n 0), (α * (θ 0).W r j) * x j) + α * (θ 0).b r =
      α * ((∑ j : Fin (n 0), (θ 0).W r j * x j) + (θ 0).b r)
    rw [mul_add, Finset.mul_sum]
    congr 1; exact Finset.sum_congr rfl fun _ _ => by ring
  have hact1 : ∀ r : Fin (n 1),
      activations relu (reluAlphaRescale α θ) x 1 r = α * activations relu θ x 1 r := by
    intro r
    change activations relu (reluAlphaRescale α θ) x (0 : Fin 2).succ r =
      α * activations relu θ x (0 : Fin 2).succ r
    rw [activations_succ, activations_succ]
    simp only [show (0 : Fin 2).val < 1 by decide, ↓reduceIte]
    exact (congrArg relu (hpre0 r)).trans (relu_pos_homog hα _)
  have hsens0 : ∀ r : Fin (n 1),
      backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out 0 r =
        α⁻¹ * backpropSensitivities relu reluRightDeriv θ x δ_out 0 r := by
    intro r
    change backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out
      (0 : Fin 1).castSucc r =
      α⁻¹ * backpropSensitivities relu reluRightDeriv θ x δ_out (0 : Fin 1).castSucc r
    rw [backpropSensitivities_castSucc, backpropSensitivities_castSucc]
    have hlast1 : backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out
        (0 : Fin 1).succ = δ_out := backpropSensitivities_last _ _ _ _ _
    have hlast2 : backpropSensitivities relu reluRightDeriv θ x δ_out (0 : Fin 1).succ = δ_out :=
      backpropSensitivities_last _ _ _ _ _
    rw [hlast1, hlast2]
    have hpre_eq : preactivations relu (reluAlphaRescale α θ) x (0 : Fin 1).castSucc r =
        α * preactivations relu θ x (0 : Fin 1).castSucc r := hpre0 r
    rw [hpre_eq, reluRightDeriv_pos_homog hα]
    have hW1 : (((reluAlphaRescale α θ (0 : Fin 1).succ).Wᵀ *ᵥ δ_out) r) =
        α⁻¹ * (((θ (0 : Fin 1).succ).Wᵀ *ᵥ δ_out) r) := by
      unfold Matrix.mulVec dotProduct
      change ∑ o : Fin (n 2), (α⁻¹ * (θ 1).W o r) * δ_out o =
        α⁻¹ * ∑ o : Fin (n 2), (θ 1).W o r * δ_out o
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hW1]; ring
  funext i; apply Layer.ext
  · ext r col
    fin_cases i
    · have hr0 : kroneckerWeightRate ![1, k, 1] 0 = (1 : ℝ) / (k : ℝ) := by
        simp [kroneckerWeightRate]
      change (α * (θ 0).W r col) -
          η * (backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out 0 r * x col) =
        α * ((θ 0).W r col - (kroneckerWeightRate ![1, k, 1] 0 * η) *
          (backpropSensitivities relu reluRightDeriv θ x δ_out 0 r * x col))
      rw [hsens0 r, hr0, ← hα_sq]
      field_simp [hα.ne']
    · have hr1 : kroneckerWeightRate ![1, k, 1] 1 = (k : ℝ) / (1 : ℝ) := by
        simp [kroneckerWeightRate]
      change (α⁻¹ * (θ 1).W r col) -
          η * (δ_out r * activations relu (reluAlphaRescale α θ) x 1 col) =
        α⁻¹ * ((θ 1).W r col - (kroneckerWeightRate ![1, k, 1] 1 * η) *
          (δ_out r * activations relu θ x 1 col))
      rw [hact1 col, hr1, ← hα_sq]
      field_simp [hα.ne']
  · ext r
    fin_cases i
    · have hb0 : kroneckerBiasRate ![1, k, 1] 0 = (1 : ℝ) / (k : ℝ) := by
        simp [kroneckerBiasRate]
      change (α * (θ 0).b r) -
          η * backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out 0 r =
        α * ((θ 0).b r - (kroneckerBiasRate ![1, k, 1] 0 * η) *
          backpropSensitivities relu reluRightDeriv θ x δ_out 0 r)
      rw [hsens0 r, hb0, ← hα_sq]
      field_simp [hα.ne']
    · change (θ 1).b r - η * δ_out r =
        (θ 1).b r - (kroneckerBiasRate ![1, k, 1] 1 * η) * δ_out r
      simp [kroneckerBiasRate]

/-- **Corollary A.1(2) (`corollary_A_1_2_stage_rate_duality_and_exact_step_preservation`)**:
1. **Effective learning-rate anisotropy ratio**: At any `k`-copy lifted stage with `a ∈ 𝒜_k`
   (`τ_k(a) = cancellationTension a = ∑ j, (a j)²`), the outgoing-to-incoming effective
   learning-rate ratio satisfies `η_eff(V) / η_eff(W) = k / τ_k(a)` (equivalently
   `k² / (k τ_k(a))` in normalized tension `k τ_k(a) ∈ [1, ∞)`), attaining its unique global
   maximum `k²` on `𝒜_k` at the uniform Kronecker point `a = a^K` (`τ_k(a^K) = 1/k`) and
   reducing to `k` at every single-active-copy corner `a = e_m` (`τ_k(e_m) = 1`).
2. **Exact 1-step rescaled-SGD commutativity with `k`-copy stage lifting**: Rescaling layerwise
   learning rates by `(η_V, η_W) = (η / k, (1 / τ_k(a^K)) η) = (η / k, k η)` at uniform
   `a_j = 1/k` makes finite-`η` SGD commute **identically** with `liftStage` (both at the
   parameter level and in `eval σ` for all inputs `x`, all activations `σ`, and all `η ∈ ℝ`),
   and for `relu` at `L = 1` matches `α = √k` positive-homogeneity rescaling across all `t : ℕ`. -/
theorem corollary_A_1_2_stage_rate_duality_and_exact_step_preservation
    {k : ℕ} (hk : 0 < k) :
    -- (1) Effective learning-rate anisotropy ratio on 𝒜_k: maximum k² at a^K, value k at corners
    ((∀ {a : Fin k → ℝ}, IsCCAlloc a → ∀ {η : ℝ}, η ≠ 0 →
        stageOutgoingEffRate k η / stageIncomingEffRate a η =
          (k : ℝ) / cancellationTension a ∧
        (k : ℝ) / cancellationTension a ≤ (k : ℝ) ^ 2 ∧
        ((k : ℝ) / cancellationTension a = (k : ℝ) ^ 2 ↔ a = kroneckerAlloc k)) ∧
     cancellationTension (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) ∧
     (k : ℝ) / cancellationTension (kroneckerAlloc k) = (k : ℝ) ^ 2 ∧
     (∀ m : Fin k,
        IsCCAlloc (cornerAlloc m) ∧
        cancellationTension (cornerAlloc m) = 1 ∧
        (k : ℝ) / cancellationTension (cornerAlloc m) = (k : ℝ))) ∧
    -- (2a) Layerwise LR rescaling (η_V, η_W) = (η / k, k η) makes 1-step finite-η SGD commute
    --      identically with arbitrary-depth k-copy stage lifting for ALL inputs x and ALL η ∈ ℝ
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) (σ σ' : ℝ → ℝ)
      (θ : ArbitraryDepthNet n) (x_grad x_eval : Fin (n 0) → ℝ)
      (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ),
      have hL_ne : Fin.last (L + 1) ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp [Fin.last] at hv; omega
      (kroneckerWeightRate (stageMult ℓ k) ℓ.succ)⁻¹ * η = η / (k : ℝ) ∧
      (kroneckerWeightRate (stageMult ℓ k) ℓ.castSucc)⁻¹ * η =
        (1 / cancellationTension (kroneckerAlloc k)) * η ∧
      (1 / cancellationTension (kroneckerAlloc k)) * η = (k : ℝ) * η ∧
      stageRescaledSgdStep ℓ hk σ σ'
        (liftStage θ ℓ hk (kroneckerAlloc k))
        (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) η =
        liftStage (mlpSgdStep σ σ' θ x_grad δ_out η) ℓ hk (kroneckerAlloc k) ∧
      ∀ o : Fin (n (Fin.last (L + 1))),
        eval σ (stageRescaledSgdStep ℓ hk σ σ'
            (liftStage θ ℓ hk (kroneckerAlloc k))
            (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) η)
          (stageInputLift ℓ k x_eval) (unliftedIdx hL_ne o) =
          eval σ (mlpSgdStep σ σ' θ x_grad δ_out η) x_eval o) ∧
    -- (2b) All-step (∀ t ∈ ℕ) equivalence between k-fold Kronecker copying and ReLU α = √k rescaling
    (∀ {n : Fin 3 → ℕ} (θ₀ : Params n) (x_seq : ℕ → Fin (n 0) → ℝ)
      (δ_seq : ℕ → Fin (n (Fin.last 2)) → ℝ) (η_seq : ℕ → ℝ) (t : ℕ)
      (x_eval : Fin (n 0) → ℝ) (o : Fin (n (Fin.last 2))),
      have hc1 : ∀ i : Fin 3, 0 < (![1, k, 1] : Fin 3 → ℕ) i := by
        intro i; fin_cases i <;> simp [hk]
      let φ_t := mlpRateSgdTraj (kroneckerWeightRate ![1, k, 1]) (kroneckerBiasRate ![1, k, 1])
        relu reluRightDeriv x_seq δ_seq η_seq θ₀ t
      mlpSgdTraj relu reluRightDeriv x_seq δ_seq η_seq
        (reluAlphaRescale (Real.sqrt (k : ℝ)) θ₀) t =
        reluAlphaRescale (Real.sqrt (k : ℝ)) φ_t ∧
      eval relu (mlpSgdTraj relu reluRightDeriv x_seq δ_seq η_seq
          (reluAlphaRescale (Real.sqrt (k : ℝ)) θ₀) t) x_eval o =
        eval relu (mlpSgdTraj (m := fun i => (![1, k, 1] : Fin 3 → ℕ) i * n i) relu reluRightDeriv
          (fun s j => x_seq s ⟨j.val, by have hj := j.isLt; simp at hj; exact hj⟩)
          (fun s r => δ_seq s ⟨r.val, by have hr := r.isLt; simp [Fin.last] at hr; exact hr⟩)
          η_seq (kroneckerEmbed ![1, k, 1] hc1 θ₀) t)
          (fun j => x_eval ⟨j.val, by have hj := j.isLt; simp at hj; exact hj⟩)
          ⟨o.val, by have ho := o.isLt; simp [Fin.last] at ho ⊢⟩) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hk_ne : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hK_alloc : IsCCAlloc (kroneckerAlloc k) := by
    unfold IsCCAlloc kroneckerAlloc
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_ne]
  have hτK : cancellationTension (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := by
    rw [cc_pythagorean hk hK_alloc]
    have h0 : allocDev (kroneckerAlloc k) = 0 := by ext j; simp [allocDev, kroneckerAlloc]
    rw [h0, sqNorm_zero, add_zero]
  refine ⟨⟨?_, hτK, by rw [hτK]; field_simp [hk_ne], ?_⟩, ?_, ?_⟩
  · -- (1a) Ratio identity, upper bound k², and equality iff a = a^K
    intro a ha η hη
    have hpyth := cc_pythagorean hk ha
    have hτ_ge : (1 : ℝ) / (k : ℝ) ≤ cancellationTension a := by
      rw [hpyth]; linarith [sqNorm_nonneg (allocDev a)]
    have hτ_pos : 0 < cancellationTension a :=
      lt_of_lt_of_le (div_pos zero_lt_one hk_pos) hτ_ge
    refine ⟨?_, ?_, ?_⟩
    · unfold stageOutgoingEffRate stageIncomingEffRate
      field_simp [hη, hτ_pos.ne']
    · rw [div_le_iff₀ hτ_pos]
      have hmul := mul_le_mul_of_nonneg_left hτ_ge (sq_nonneg (k : ℝ))
      have hsimp : (k : ℝ) ^ 2 * ((1 : ℝ) / (k : ℝ)) = (k : ℝ) := by field_simp [hk_ne]
      linarith
    · constructor
      · intro heq
        have hτ_eq : cancellationTension a = (1 : ℝ) / (k : ℝ) := by
          have h1 : (k : ℝ) = (k : ℝ) ^ 2 * cancellationTension a :=
            (div_eq_iff hτ_pos.ne').mp heq
          field_simp [hk_ne] at h1 ⊢
          nlinarith
        have hdev0 : sqNorm (allocDev a) = 0 := by linarith
        have ha0 : allocDev a = 0 := (sqNorm_eq_zero_iff _).mp hdev0
        ext j
        have hj := congrFun ha0 j
        simp only [allocDev, kroneckerAlloc, Pi.zero_apply] at hj ⊢
        linarith
      · rintro rfl
        rw [hτK]; field_simp [hk_ne]
  · -- (1b) Single-active-copy corner e_m
    intro m
    have hcc : IsCCAlloc (cornerAlloc m) := by
      unfold IsCCAlloc cornerAlloc; simp
    have hτ1 : cancellationTension (cornerAlloc m) = 1 := by
      unfold cancellationTension sqNorm cornerAlloc
      rw [Finset.sum_eq_single m]
      · simp
      · intro j _ hjm; simp [hjm]
      · intro hm; exact absurd (Finset.mem_univ m) hm
    exact ⟨hcc, hτ1, by rw [hτ1, div_one]⟩
  · -- (2a) Layerwise LR rescaling commutes identically with liftStage and eval
    intro L n ℓ σ σ' θ x_grad x_eval δ_out η hL_ne
    let c := stageMult ℓ k
    have hc : ∀ t, 0 < c t := fun t => by unfold c stageMult; split_ifs; exact hk; exact Nat.zero_lt_one
    have hc0 : c 0 = 1 := by
      have h0 : (0 : Fin (L + 2)) ≠ ℓ.castSucc.succ := (Fin.succ_ne_zero _).symm
      simp [c, stageMult, h0]
    have hcL : c (Fin.last (L + 1)) = 1 := by simp [c, stageMult, hL_ne]
    have hℓ_in_ne : ℓ.castSucc.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    have hℓ_out_ne : ℓ.succ.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    have hrate_V : (kroneckerWeightRate c ℓ.succ)⁻¹ * η = η / (k : ℝ) := by
      unfold kroneckerWeightRate
      have h1 : c ℓ.succ.castSucc = k := by change c ℓ.castSucc.succ = k; simp [c, stageMult]
      have h2 : c ℓ.succ.succ = 1 := by simp [c, stageMult, hℓ_out_ne]
      rw [h1, h2]; simp [div_eq_inv_mul]
    have hrate_W : (kroneckerWeightRate c ℓ.castSucc)⁻¹ * η =
        (1 / cancellationTension (kroneckerAlloc k)) * η := by
      unfold kroneckerWeightRate
      have h1 : c ℓ.castSucc.castSucc = 1 := by simp [c, stageMult, hℓ_in_ne]
      have h2 : c ℓ.castSucc.succ = k := by simp [c, stageMult]
      rw [h1, h2, hτK]; simp
    have hτK_inv : (1 / cancellationTension (kroneckerAlloc k)) * η = (k : ℝ) * η := by
      rw [hτK]; field_simp [hk_ne]
    have hcomm : stageRescaledSgdStep ℓ hk σ σ'
        (liftStage θ ℓ hk (kroneckerAlloc k))
        (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) η =
        liftStage (mlpSgdStep σ σ' θ x_grad δ_out η) ℓ hk (kroneckerAlloc k) := by
      rw [liftStage_kroneckerAlloc_eq, liftStage_kroneckerAlloc_eq]
      have ha_inv : ∀ t, ∑ _q : Fin (c t), (c t : ℝ)⁻¹ = 1 := by
        intro t
        have hne : (c t : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc t).ne'
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hne]
      funext i; apply Layer.ext
      · ext r col
        have hW := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha_inv
          σ σ' θ x_grad δ_out i).1 r col
        rw [← kroneckerEmbed_eq_mixed] at hW
        have hci : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
        have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
        simp only [stageRescaledSgdStep, mlpRateSgdStep, mlpSgdStep, kroneckerEmbed,
          kroneckerWeightRate, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
        have hW' : (backpropGrad σ σ' (kroneckerEmbed c hc θ)
            (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).W r col =
            (c i.succ : ℝ)⁻¹ * (backpropGrad σ σ' θ x_grad δ_out i).W
              ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
              ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩ := hW
        change (c i.castSucc : ℝ)⁻¹ * (θ i).W _ _ -
            (((c i.castSucc : ℝ) / (c i.succ : ℝ))⁻¹ * η) *
              (backpropGrad σ σ' (kroneckerEmbed c hc θ)
                (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).W r col =
          (c i.castSucc : ℝ)⁻¹ * ((θ i).W _ _ - η * (backpropGrad σ σ' θ x_grad δ_out i).W _ _)
        rw [hW']
        dsimp only [c] at hci hcs ⊢
        field_simp [hci, hcs]
      · ext r
        have hb := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha_inv
          σ σ' θ x_grad δ_out i).2 r
        rw [← kroneckerEmbed_eq_mixed] at hb
        have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
        simp only [stageRescaledSgdStep, mlpRateSgdStep, mlpSgdStep, kroneckerEmbed,
          kroneckerBiasRate, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        have hb' : (backpropGrad σ σ' (kroneckerEmbed c hc θ)
            (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).b r =
            (c i.succ : ℝ)⁻¹ * (backpropGrad σ σ' θ x_grad δ_out i).b
              ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ := hb
        change (θ i).b _ - (((1 : ℝ) / (c i.succ : ℝ))⁻¹ * η) *
            (backpropGrad σ σ' (kroneckerEmbed c hc θ)
              (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).b r =
          (θ i).b _ - η * (backpropGrad σ σ' θ x_grad δ_out i).b _
        rw [hb']
        dsimp only [c] at hcs ⊢
        field_simp [hcs]
    refine ⟨hrate_V, hrate_W, hτK_inv, hcomm, ?_⟩
    intro o
    rw [hcomm]
    exact (theorem_1_4_arbitrary_depth_backprop_and_sgd_rates σ σ'
      (mlpSgdStep σ σ' θ x_grad δ_out η) ℓ hk hK_alloc x_eval δ_out η).1 o
  · -- (2b) All-step ReLU α = √k equivalence
    intro n θ₀ x_seq δ_seq η_seq t x_eval o hc1 φ_t
    have hα_pos : 0 < Real.sqrt (k : ℝ) := Real.sqrt_pos.mpr hk_pos
    have htraj_α : mlpSgdTraj relu reluRightDeriv x_seq δ_seq η_seq
        (reluAlphaRescale (Real.sqrt (k : ℝ)) θ₀) t =
        reluAlphaRescale (Real.sqrt (k : ℝ)) φ_t := by
      dsimp only [φ_t]
      induction t with
      | zero => rfl
      | succ s ih =>
        simp only [mlpSgdTraj, mlpRateSgdTraj, ih]
        exact reluAlphaRescale_mlpSgdStep hk _ (x_seq s) (δ_seq s) (η_seq s)
    refine ⟨htraj_α, ?_⟩
    rw [htraj_α, congrFun (reluAlphaRescale_eval hα_pos φ_t x_eval) o]
    have htraj_k := kroneckerEmbed_mlpSgdTraj (![1, k, 1] : Fin 3 → ℕ) hc1 rfl rfl
      relu reluRightDeriv x_seq δ_seq η_seq θ₀ t
    rw [htraj_k]
    exact (theorem_1_4_rational_effective_rate_law.1 (![1, k, 1] : Fin 3 → ℕ) hc1 rfl rfl
      relu φ_t x_eval ⟨o.val, by have ho := o.isLt; simp [Fin.last] at ho ⊢⟩).symm

/-! ## Section 9: Multi-Stage K-FAC Invariance and Isotropic Damping Converse (Proposition 1.10) -/

/-- Kronecker product `A ⊗ B` of two real matrices indexed by product types. -/
def kronMat {m₁ n₁ m₂ n₂ : Type*}
    (A : Matrix m₁ n₁ ℝ) (B : Matrix m₂ n₂ ℝ) :
    Matrix (m₁ × m₂) (n₁ × n₂) ℝ :=
  fun p q => A p.1 q.1 * B p.2 q.2

/-- All-ones `k × k` rank-1 matrix `J_k = 1_k 1_kᵀ`. -/
def onesMat (k : ℕ) : Matrix (Fin k) (Fin k) ℝ :=
  fun _ _ => 1

/-- Exact Moore–Penrose pseudoinverse `J_k⁺ = k⁻² J_k` of `J_k = 1_k 1_kᵀ` (`k ≥ 1`). -/
def onesMatPseudoinv (k : ℕ) : Matrix (Fin k) (Fin k) ℝ :=
  (((k : ℝ) ^ 2)⁻¹) • onesMat k

/-- Rank-1 mixing outer-product matrix `a aᵀ ∈ ℝ^{k × k}`. -/
def outerAllocMat {k : ℕ} (a : Fin k → ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  fun j l => a j * a l

/-- Exact Moore–Penrose pseudoinverse `(a aᵀ)⁺ = ‖a‖₂⁻⁴ (a aᵀ)` (`a ≠ 0`). -/
def outerAllocPseudoinv {k : ℕ} (a : Fin k → ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  ((sqNorm a ^ 2)⁻¹) • outerAllocMat a

/-- Closed-form Sherman–Morrison inverse `(a aᵀ + γ I_k)⁻¹ = γ⁻¹ I_k - (γ (‖a‖₂² + γ))⁻¹ a aᵀ`. -/
def dampedAllocInv {k : ℕ} (a : Fin k → ℝ) (γ : ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) - (γ * (sqNorm a + γ))⁻¹ • outerAllocMat a

/-- Closed-form Sherman–Morrison inverse `(J_k + γ I_k)⁻¹ = γ⁻¹ I_k - (γ (k + γ))⁻¹ J_k`. -/
def dampedOnesInv (k : ℕ) (γ : ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  dampedAllocInv (fun _ : Fin k => (1 : ℝ)) γ

/-- The four Moore–Penrose pseudoinverse axioms for a square real matrix `A`. -/
structure IsMoorePenroseMat {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A A_pinv : Matrix ι ι ℝ) : Prop where
  apa : A * A_pinv * A = A
  pap : A_pinv * A * A_pinv = A_pinv
  sym_aa : (A * A_pinv)ᵀ = A * A_pinv
  sym_pa : (A_pinv * A)ᵀ = A_pinv * A

/-- `k`-copy synchronized incoming weight matrix `W̃_{(j, r), i} = W_{r, i}`. -/
def kfacLiftW (k : ℕ) {d_h d_in : ℕ} (W : Matrix (Fin d_h) (Fin d_in) ℝ) :
    Matrix (Fin k × Fin d_h) (Fin d_in) ℝ :=
  fun p i => W p.2 i

/-- `k`-copy `a`-mixed outgoing weight matrix `Ṽ_{o, (j, r)} = a_j V_{o, r}`. -/
def kfacLiftV {k d_out d_h : ℕ} (a : Fin k → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) :
    Matrix (Fin d_out) (Fin k × Fin d_h) ℝ :=
  fun o p => a p.1 * V o p.2

/-- Hidden activation vector `h(x)_r = σ((W x)_r)` of a 2-layer block `(V, W)`. -/
def layerAct {ι : Type*} {d_in : ℕ} (σ : ℝ → ℝ)
    (W : Matrix ι (Fin d_in) ℝ) (x : Fin d_in → ℝ) : ι → ℝ :=
  fun r => σ ((W *ᵥ x) r)

/-- Forward evaluation `f_{(V, W)}(x) = V σ(W x)` of a 2-layer block `(V, W)`. -/
def twoLayerEval {ι : Type*} [Fintype ι] {d_out d_in : ℕ} (σ : ℝ → ℝ)
    (V : Matrix (Fin d_out) ι ℝ) (W : Matrix ι (Fin d_in) ℝ)
    (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  V *ᵥ layerAct σ W x

/-- Backpropagated pre-activation sensitivity `δ(x)_r = σ'((W x)_r) (Vᵀ δ_out)_r`. -/
def layerSens {ι : Type*} [Fintype ι] {d_out d_in : ℕ} (σ' : ℝ → ℝ)
    (V : Matrix (Fin d_out) ι ℝ) (W : Matrix ι (Fin d_in) ℝ)
    (x : Fin d_in → ℝ) (δ_out : Fin d_out → ℝ) : ι → ℝ :=
  fun r => σ' ((W *ᵥ x) r) * ((Vᵀ *ᵥ δ_out) r)

/-- Weighted empirical/expected incoming gradient `∇_W L = ∑_s p_s δ_s x_sᵀ`. -/
def batchGradW {m d_in : ℕ} {ι : Type*}
    (p : Fin m → ℝ) (δ : Fin m → ι → ℝ) (X : Fin m → Fin d_in → ℝ) :
    Matrix ι (Fin d_in) ℝ :=
  fun r i => ∑ s : Fin m, p s * δ s r * X s i

/-- Weighted empirical/expected outgoing gradient `∇_V L = ∑_s p_s δ_{out, s} h_sᵀ`. -/
def batchGradV {m d_out : ℕ} {ι : Type*}
    (p : Fin m → ℝ) (δ_out : Fin m → Fin d_out → ℝ) (h : Fin m → ι → ℝ) :
    Matrix (Fin d_out) ι ℝ :=
  fun o r => ∑ s : Fin m, p s * δ_out s o * h s r

/-- Weighted empirical/expected second-moment (K-FAC factor) matrix `∑_s p_s u_s u_sᵀ`. -/
def batchCov {m : ℕ} {ι : Type*} (p : Fin m → ℝ) (u : Fin m → ι → ℝ) :
    Matrix ι ι ℝ :=
  fun r₁ r₂ => ∑ s : Fin m, p s * u s r₁ * u s r₂

/-- 1-step K-FAC preconditioned incoming weight update `W - η (G_W⁻¹ ∇_W L A_in⁻¹)`. -/
def kfacStepW {ι : Type*} [Fintype ι] {d_in : ℕ}
    (W : Matrix ι (Fin d_in) ℝ) (G_inv : Matrix ι ι ℝ)
    (gradW : Matrix ι (Fin d_in) ℝ) (A_in_inv : Matrix (Fin d_in) (Fin d_in) ℝ)
    (η : ℝ) : Matrix ι (Fin d_in) ℝ :=
  W - η • (G_inv * gradW * A_in_inv)

/-- 1-step K-FAC preconditioned outgoing weight update `V - η (G_out⁻¹ ∇_V L A_V⁻¹)`. -/
def kfacStepV {ι : Type*} [Fintype ι] {d_out : ℕ}
    (V : Matrix (Fin d_out) ι ℝ) (G_out_inv : Matrix (Fin d_out) (Fin d_out) ℝ)
    (gradV : Matrix (Fin d_out) ι ℝ) (A_V_inv : Matrix ι ι ℝ)
    (η : ℝ) : Matrix (Fin d_out) ι ℝ :=
  V - η • (G_out_inv * gradV * A_V_inv)

private lemma kronMat_mul {m₁ n₁ p₁ m₂ n₂ p₂ : Type*}
    [Fintype n₁] [Fintype n₂]
    (A : Matrix m₁ n₁ ℝ) (B : Matrix m₂ n₂ ℝ)
    (C : Matrix n₁ p₁ ℝ) (D : Matrix n₂ p₂ ℝ) :
    kronMat A B * kronMat C D = kronMat (A * C) (B * D) := by
  ext ⟨i₁, i₂⟩ ⟨k₁, k₂⟩
  simp only [Matrix.mul_apply, kronMat]
  rw [Fintype.sum_prod_type]
  calc ∑ j₁ : n₁, ∑ j₂ : n₂, A i₁ j₁ * B i₂ j₂ * (C j₁ k₁ * D j₂ k₂)
      = ∑ j₁ : n₁, (A i₁ j₁ * C j₁ k₁) * ∑ j₂ : n₂, (B i₂ j₂ * D j₂ k₂) := by
        refine Finset.sum_congr rfl fun j₁ _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j₂ _ => by ring
    _ = (∑ j₁ : n₁, A i₁ j₁ * C j₁ k₁) * (∑ j₂ : n₂, B i₂ j₂ * D j₂ k₂) := by
        rw [← Finset.sum_mul]

private lemma kronMat_transpose {m₁ n₁ m₂ n₂ : Type*}
    (A : Matrix m₁ n₁ ℝ) (B : Matrix m₂ n₂ ℝ) :
    (kronMat A B)ᵀ = kronMat Aᵀ Bᵀ := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩; rfl

private lemma outerAllocMat_mul_self {k : ℕ} (a : Fin k → ℝ) :
    outerAllocMat a * outerAllocMat a = sqNorm a • outerAllocMat a := by
  ext j l
  simp only [Matrix.mul_apply, outerAllocMat, Matrix.smul_apply, smul_eq_mul, sqNorm]
  calc ∑ r : Fin k, a j * a r * (a r * a l)
      = (∑ r : Fin k, (a r) ^ 2) * (a j * a l) := by
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun r _ => by ring
    _ = _ := rfl

private lemma outerAllocMat_transpose {k : ℕ} (a : Fin k → ℝ) :
    (outerAllocMat a)ᵀ = outerAllocMat a := by
  ext j l; simp [outerAllocMat, mul_comm]

private lemma outerAllocMat_moorePenrose {k : ℕ} {a : Fin k → ℝ} (ha : a ≠ 0) :
    IsMoorePenroseMat (outerAllocMat a) (outerAllocPseudoinv a) := by
  have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha
  have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold outerAllocPseudoinv
    rw [Matrix.mul_smul, outerAllocMat_mul_self, Matrix.smul_mul, Matrix.smul_mul,
      outerAllocMat_mul_self, smul_smul, smul_smul]
    have hc : (sqNorm a ^ 2)⁻¹ * sqNorm a * sqNorm a = 1 := by field_simp [hs_ne]
    rw [hc, one_smul]
  · unfold outerAllocPseudoinv
    rw [Matrix.smul_mul, Matrix.mul_smul, outerAllocMat_mul_self, Matrix.smul_mul,
      Matrix.smul_mul, outerAllocMat_mul_self, smul_smul, smul_smul, smul_smul]
    have hc : (sqNorm a ^ 2)⁻¹ * (sqNorm a ^ 2)⁻¹ * sqNorm a * sqNorm a =
        (sqNorm a ^ 2)⁻¹ := by field_simp [hs_ne]
    rw [hc]
  · unfold outerAllocPseudoinv
    rw [Matrix.mul_smul, outerAllocMat_mul_self, Matrix.transpose_smul, Matrix.transpose_smul,
      outerAllocMat_transpose]
  · unfold outerAllocPseudoinv
    rw [Matrix.smul_mul, outerAllocMat_mul_self, Matrix.transpose_smul, Matrix.transpose_smul,
      outerAllocMat_transpose]

private lemma onesMat_eq_outer {k : ℕ} :
    onesMat k = outerAllocMat (fun _ : Fin k => (1 : ℝ)) := by
  ext _ _; simp [onesMat, outerAllocMat]

private lemma sqNorm_ones (k : ℕ) :
    sqNorm (fun _ : Fin k => (1 : ℝ)) = (k : ℝ) := by
  unfold sqNorm; simp

private lemma onesMat_moorePenrose {k : ℕ} (hk : 0 < k) :
    IsMoorePenroseMat (onesMat k) (onesMatPseudoinv k) := by
  have hne : (fun _ : Fin k => (1 : ℝ)) ≠ 0 := by
    intro h
    have h0 : (1 : ℝ) = 0 := congrFun h ⟨0, hk⟩
    norm_num at h0
  have hmp := outerAllocMat_moorePenrose hne
  have heq : outerAllocPseudoinv (fun _ : Fin k => (1 : ℝ)) = onesMatPseudoinv k := by
    unfold outerAllocPseudoinv onesMatPseudoinv
    rw [sqNorm_ones, onesMat_eq_outer]
  rwa [← onesMat_eq_outer, heq] at hmp

private lemma kronMat_moorePenrose {ι₁ ι₂ : Type*}
    [Fintype ι₁] [DecidableEq ι₁] [Fintype ι₂] [DecidableEq ι₂]
    {A A_pinv : Matrix ι₁ ι₁ ℝ} {B B_pinv : Matrix ι₂ ι₂ ℝ}
    (hA : IsMoorePenroseMat A A_pinv) (hB : IsMoorePenroseMat B B_pinv) :
    IsMoorePenroseMat (kronMat A B) (kronMat A_pinv B_pinv) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [kronMat_mul, kronMat_mul, hA.apa, hB.apa]
  · rw [kronMat_mul, kronMat_mul, hA.pap, hB.pap]
  · rw [kronMat_mul, kronMat_transpose, hA.sym_aa, hB.sym_aa]
  · rw [kronMat_mul, kronMat_transpose, hA.sym_pa, hB.sym_pa]

private lemma dampedAllocInv_mul {k : ℕ} (a : Fin k → ℝ) {γ : ℝ} (hγ : 0 < γ) :
    (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) * dampedAllocInv a γ = 1 ∧
    dampedAllocInv a γ * (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) = 1 ∧
    dampedAllocInv a γ *ᵥ a = (sqNorm a + γ)⁻¹ • a := by
  have hγ_ne : γ ≠ 0 := hγ.ne'
  have hsγ_pos : 0 < sqNorm a + γ := add_pos_of_nonneg_of_pos (sqNorm_nonneg a) hγ
  have hsγ_ne : sqNorm a + γ ≠ 0 := hsγ_pos.ne'
  have hleft : (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) * dampedAllocInv a γ = 1 := by
    unfold dampedAllocInv
    rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one,
      Matrix.mul_smul, outerAllocMat_mul_self, Matrix.smul_mul, Matrix.one_mul,
      Matrix.smul_mul, Matrix.one_mul, smul_smul, smul_smul, smul_smul,
      mul_inv_cancel₀ hγ_ne, one_smul]
    ext j l
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    have hcoeff : γ⁻¹ - (γ * (sqNorm a + γ))⁻¹ * sqNorm a - γ * (γ * (sqNorm a + γ))⁻¹ = 0 := by
      field_simp [hγ_ne, hsγ_ne]; ring
    have hrew : γ⁻¹ * outerAllocMat a j l -
        (γ * (sqNorm a + γ))⁻¹ * sqNorm a * outerAllocMat a j l +
        ((1 : Matrix (Fin k) (Fin k) ℝ) j l - γ * (γ * (sqNorm a + γ))⁻¹ * outerAllocMat a j l) =
      (1 : Matrix (Fin k) (Fin k) ℝ) j l +
        (γ⁻¹ - (γ * (sqNorm a + γ))⁻¹ * sqNorm a - γ * (γ * (sqNorm a + γ))⁻¹) *
          outerAllocMat a j l := by ring
    rw [hrew, hcoeff, zero_mul, add_zero]
  have hright : dampedAllocInv a γ *
      (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) = 1 := by
    have hsym1 : (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ))ᵀ =
        outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ) := by
      rw [Matrix.transpose_add, outerAllocMat_transpose, Matrix.transpose_smul, Matrix.transpose_one]
    have hsym2 : (dampedAllocInv a γ)ᵀ = dampedAllocInv a γ := by
      unfold dampedAllocInv
      rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one,
        Matrix.transpose_smul, outerAllocMat_transpose]
    calc dampedAllocInv a γ * (outerAllocMat a + γ • 1)
        = ((outerAllocMat a + γ • 1)ᵀ * (dampedAllocInv a γ)ᵀ)ᵀ := by
          rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_transpose]
      _ = ((outerAllocMat a + γ • 1) * dampedAllocInv a γ)ᵀ := by rw [hsym1, hsym2]
      _ = 1 := by rw [hleft, Matrix.transpose_one]
  have hvec : dampedAllocInv a γ *ᵥ a = (sqNorm a + γ)⁻¹ • a := by
    have h1 : (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *ᵥ
        ((sqNorm a + γ)⁻¹ • a) = a := by
      rw [Matrix.mulVec_smul, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
      have hPa : outerAllocMat a *ᵥ a = sqNorm a • a := by
        ext j
        simp only [Matrix.mulVec, dotProduct, outerAllocMat, Pi.smul_apply, smul_eq_mul, sqNorm]
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun l _ => by ring
      rw [hPa, ← add_smul, smul_smul, inv_mul_cancel₀ hsγ_ne, one_smul]
    calc dampedAllocInv a γ *ᵥ a
        = dampedAllocInv a γ *ᵥ
            ((outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *ᵥ ((sqNorm a + γ)⁻¹ • a)) := by
          rw [h1]
      _ = (dampedAllocInv a γ * (outerAllocMat a + γ • 1)) *ᵥ ((sqNorm a + γ)⁻¹ • a) := by
          rw [Matrix.mulVec_mulVec]
      _ = (sqNorm a + γ)⁻¹ • a := by rw [hright, Matrix.one_mulVec]
  exact ⟨hleft, hright, hvec⟩

private lemma twoLayerEval_lift_eq {k d_out d_h d_in : ℕ}
    {a : Fin k → ℝ} (ha : IsCCAlloc a) (σ : ℝ → ℝ)
    (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
    (x : Fin d_in → ℝ) :
    twoLayerEval σ (kfacLiftV a V) (kfacLiftW k W) x = twoLayerEval σ V W x := by
  ext o
  simp only [twoLayerEval, Matrix.mulVec, dotProduct, kfacLiftV, layerAct, kfacLiftW]
  rw [Fintype.sum_prod_type]
  have hact_eq : ∀ j : Fin k, ∀ r : Fin d_h,
      σ ((∑ i : Fin d_in, W r i * x i)) = (layerAct σ W x) r := fun _ _ => rfl
  calc ∑ j : Fin k, ∑ r : Fin d_h, a j * V o r * σ (∑ i : Fin d_in, W r i * x i)
      = (∑ j : Fin k, a j) * ∑ r : Fin d_h, V o r * σ (∑ i : Fin d_in, W r i * x i) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun r _ => by ring
    _ = ∑ r : Fin d_h, V o r * σ (∑ i : Fin d_in, W r i * x i) := by
        have ha1 : ∑ j : Fin k, a j = 1 := ha
        rw [ha1, one_mul]

/-- **Proposition 1.10 (`proposition_1_10_multistage_kfac_invariance` — Multi-Stage K-FAC Invariance)**:
Consider a `k`-copy Kronecker-lifted 2-layer block `(Ṽ(a), W̃(a)) = (kfacLiftV a V, kfacLiftW k W)`
with mixing vector `a ∈ 𝒜_k` (`IsCCAlloc a`, `∑ j, a j = 1`, `τ_k(a) = cancellationTension a = ‖a‖₂²`):
- **(a) Exact Kronecker Block Factorization & Copy-Factor Pseudoinverses**:
  - Replicated activations `h^{(k)}_s(j, r) = h_s(r)`, scaled sensitivities `δ^{(k)}_s(j, r) = a_j δ_s(r)`,
    and lifted batch gradients `∇_{W̃_j} L = a_j ∇_W L`, `∇_{Ṽ_j} L = ∇_V L`.
  - Unchanged `A_in` and `G_out`, while `A_V^{(k)} = J_k ⊗ A_h` (`J_k 1_k = k 1_k`) and
    `G_W^{(k)} = (a aᵀ) ⊗ G_δ` (`(a aᵀ) a = ‖a‖₂² a`), with exact 4-axiom Moore–Penrose
    pseudoinverses `J_k⁺ = k⁻² J_k`, `(a aᵀ)⁺ = ‖a‖₂⁻⁴ (a aᵀ)`, `(A_V^{(k)})⁺ = J_k⁺ ⊗ A_h⁺`,
    and `(G_W^{(k)})⁺ = (a aᵀ)⁺ ⊗ G_δ⁺`.
- **(b) Exact K-FAC Preconditioned Step Invariance (Pseudoinverse & Stage-Covariant Damping)**:
  - Undamped block-pseudoinverse K-FAC updates `W̃_j` by `ΔW̃_j = -η (a_j / ‖a‖₂²) (G_δ⁺ ∇_W L A_in⁺)`
    and `Ṽ_j` by `ΔṼ_j = -η (1 / k) (G_out⁺ ∇_V L A_h⁺)`. At uniform `a = a^K` (`a_j = 1/k`,
    `a_j / ‖a‖₂² = 1`), `ΔW̃_j = -η (G_δ⁺ ∇_W L A_in⁺)` identically for all `j`, preserving exact
    row synchronization `W̃'_j = W̃'_l = W'` and exact 1-step functional evaluation equality
    `f_{(Ṽ', W̃')}(x) = f_{(V', W')}(x)` for all `x` and `η`.
  - Stage-covariantly damped K-FAC (`γ_G^{(k)} = ‖a‖₂² γ_G`, `γ_A^{(k)} = k γ_A`) likewise preserves
    exact row synchronization and exact 1-step functional evaluation equality at `a = a^K` for all
    `x` and `η`.
- **(c) Honest Converse (Non-Uniform Allocation & Unscaled Isotropic Euclidean Damping Escape)**:
  - Whenever `k ≥ 2` and `a_{j₁} ≠ a_{j₂}` (`a ≠ 0`, `η ≠ 0`, nonzero base update), K-FAC breaks
    copy row synchronization on step 1 (`W̃'_{j₁} ≠ W̃'_{j₂}`).
  - Whenever `k ≥ 2`, `γ > 0` is unscaled isotropic Euclidean damping, and `η ≠ 0`,
    `(a^K (a^K)ᵀ + γ I_k)⁻¹ a^K ≠ (1 + γ)⁻¹ a^K`, `(J_k + γ I_k)⁻¹ 1_k ≠ (k (1 + γ))⁻¹ 1_k`,
    and 1-step unscaled isotropically damped K-FAC on the uniform `k`-copy lift strictly breaks
    functional evaluation equality for every `σ` with `σ 1 ≠ 0` (including both `Real.tanh` and `relu`). -/
theorem proposition_1_10_multistage_kfac_invariance
    {k m d_out d_h d_in : ℕ} (hk : 0 < k) :
    -- (a) Exact forward/backward lifting, Kronecker Fisher factorization, and MP pseudoinverses
    ((∀ {a : Fin k → ℝ}, IsCCAlloc a → ∀ (σ σ' : ℝ → ℝ)
        (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
        (p : Fin m → ℝ) (X : Fin m → Fin d_in → ℝ) (δ_out : Fin m → Fin d_out → ℝ),
        let W_lift := kfacLiftW k W
        let V_lift := kfacLiftV a V
        let h_base := fun s => layerAct σ W (X s)
        let h_lift := fun s => layerAct σ W_lift (X s)
        let δ_base := fun s => layerSens σ' V W (X s) (δ_out s)
        let δ_lift := fun s => layerSens σ' V_lift W_lift (X s) (δ_out s)
        (∀ x, twoLayerEval σ V_lift W_lift x = twoLayerEval σ V W x) ∧
        (∀ s j r, h_lift s (j, r) = h_base s r) ∧
        (∀ s j r, δ_lift s (j, r) = a j * δ_base s r) ∧
        (∀ j r i, batchGradW p δ_lift X (j, r) i = a j * batchGradW p δ_base X r i) ∧
        (∀ o j r, batchGradV p δ_out h_lift o (j, r) = batchGradV p δ_out h_base o r) ∧
        batchCov p h_lift = kronMat (onesMat k) (batchCov p h_base) ∧
        batchCov p δ_lift = kronMat (outerAllocMat a) (batchCov p δ_base)) ∧
     onesMat k *ᵥ (fun _ : Fin k => (1 : ℝ)) = (k : ℝ) • (fun _ : Fin k => (1 : ℝ)) ∧
     IsMoorePenroseMat (onesMat k) (onesMatPseudoinv k) ∧
     (∀ {a : Fin k → ℝ}, a ≠ 0 →
        outerAllocMat a *ᵥ a = cancellationTension a • a ∧
        IsMoorePenroseMat (outerAllocMat a) (outerAllocPseudoinv a)) ∧
     (∀ {a : Fin k → ℝ} (_ha : a ≠ 0)
        {A_h A_h_pinv G_δ G_δ_pinv : Matrix (Fin d_h) (Fin d_h) ℝ},
        IsMoorePenroseMat A_h A_h_pinv → IsMoorePenroseMat G_δ G_δ_pinv →
        IsMoorePenroseMat (kronMat (onesMat k) A_h) (kronMat (onesMatPseudoinv k) A_h_pinv) ∧
        IsMoorePenroseMat (kronMat (outerAllocMat a) G_δ)
          (kronMat (outerAllocPseudoinv a) G_δ_pinv))) ∧
    -- (b1) Undamped block-pseudoinverse K-FAC step formula & exact invariance at uniform a = a^K
    (∀ {a : Fin k → ℝ} (_ha_cc : IsCCAlloc a) (_ha_ne : a ≠ 0)
      (σ : ℝ → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
      (gradV : Matrix (Fin d_out) (Fin d_h) ℝ) (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
      (G_δ_pinv A_h_pinv : Matrix (Fin d_h) (Fin d_h) ℝ)
      (A_in_pinv : Matrix (Fin d_in) (Fin d_in) ℝ)
      (G_out_pinv : Matrix (Fin d_out) (Fin d_out) ℝ) (η : ℝ),
      let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => a p.1 * gradW p.2 i
      let gradV_lift : Matrix (Fin d_out) (Fin k × Fin d_h) ℝ := fun o p => gradV o p.2
      let W'_lift := kfacStepW (kfacLiftW k W)
        (kronMat (outerAllocPseudoinv a) G_δ_pinv) gradW_lift A_in_pinv η
      let V'_lift := kfacStepV (kfacLiftV a V)
        G_out_pinv gradV_lift (kronMat (onesMatPseudoinv k) A_h_pinv) η
      let W'_base := kfacStepW W G_δ_pinv gradW A_in_pinv η
      let V'_base := kfacStepV V G_out_pinv gradV A_h_pinv η
      (∀ j r i, W'_lift (j, r) i - W r i =
          -(η * (a j / cancellationTension a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) ∧
      (∀ o j r, V'_lift o (j, r) - a j * V o r =
          -(η / (k : ℝ)) * ((G_out_pinv * gradV * A_h_pinv) o r)) ∧
      (a = kroneckerAlloc k →
        (∀ j l r i, W'_lift (j, r) i = W'_lift (l, r) i ∧ W'_lift (j, r) i = W'_base r i) ∧
        V'_lift = kfacLiftV (kroneckerAlloc k) V'_base ∧
        ∀ x, twoLayerEval σ V'_lift W'_lift x = twoLayerEval σ V'_base W'_base x)) ∧
    -- (b2) Stage-covariant damped K-FAC (γ_G^(k) = ‖a‖₂² γ_G, γ_A^(k) = k γ_A) exact step invariance
    (∀ (σ : ℝ → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
      (gradV : Matrix (Fin d_out) (Fin d_h) ℝ) (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
      (G_δ A_h G_δ_inv A_h_inv : Matrix (Fin d_h) (Fin d_h) ℝ)
      (A_in_inv : Matrix (Fin d_in) (Fin d_in) ℝ)
      (G_out_inv : Matrix (Fin d_out) (Fin d_out) ℝ)
      (G_W_lift_inv A_V_lift_inv : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)
      {γ_G γ_A : ℝ} (_hγG : 0 < γ_G) (_hγA : 0 < γ_A) (η : ℝ),
      let aK := kroneckerAlloc k
      (G_δ + γ_G • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) * G_δ_inv = 1 →
      A_h_inv * (A_h + γ_A • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) = 1 →
      G_W_lift_inv * (kronMat (outerAllocMat aK) G_δ +
        (cancellationTension aK * γ_G) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) = 1 →
      (kronMat (onesMat k) A_h +
        ((k : ℝ) * γ_A) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) * A_V_lift_inv = 1 →
      let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => aK p.1 * gradW p.2 i
      let gradV_lift : Matrix (Fin d_out) (Fin k × Fin d_h) ℝ := fun o p => gradV o p.2
      let W'_lift := kfacStepW (kfacLiftW k W) G_W_lift_inv gradW_lift A_in_inv η
      let V'_lift := kfacStepV (kfacLiftV aK V) G_out_inv gradV_lift A_V_lift_inv η
      let W'_base := kfacStepW W G_δ_inv gradW A_in_inv η
      let V'_base := kfacStepV V G_out_inv gradV A_h_inv η
      (∀ j l r i, W'_lift (j, r) i = W'_lift (l, r) i ∧ W'_lift (j, r) i = W'_base r i) ∧
      V'_lift = kfacLiftV aK V'_base ∧
      ∀ x, twoLayerEval σ V'_lift W'_lift x = twoLayerEval σ V'_base W'_base x) ∧
    -- (c) Honest Converses: non-uniform allocation escape & unscaled isotropic damping escape
    ((∀ {a : Fin k → ℝ} (_ha : a ≠ 0) {j₁ j₂ : Fin k} (_hne : a j₁ ≠ a j₂)
        (W : Matrix (Fin d_h) (Fin d_in) ℝ)
        (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
        (G_δ_pinv : Matrix (Fin d_h) (Fin d_h) ℝ)
        (A_in_pinv : Matrix (Fin d_in) (Fin d_in) ℝ) {η : ℝ} (_hη : η ≠ 0),
        G_δ_pinv * gradW * A_in_pinv ≠ 0 →
        let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => a p.1 * gradW p.2 i
        let W'_lift := kfacStepW (kfacLiftW k W)
          (kronMat (outerAllocPseudoinv a) G_δ_pinv) gradW_lift A_in_pinv η
        (fun r i => W'_lift (j₁, r) i) ≠ (fun r i => W'_lift (j₂, r) i)) ∧
     (2 ≤ k → ∀ {γ : ℝ} (_hγ : 0 < γ),
        (outerAllocMat (kroneckerAlloc k) + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *
          dampedAllocInv (kroneckerAlloc k) γ = 1 ∧
        (onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) * dampedOnesInv k γ = 1 ∧
        dampedAllocInv (kroneckerAlloc k) γ *ᵥ kroneckerAlloc k ≠
          (1 + γ)⁻¹ • kroneckerAlloc k ∧
        dampedOnesInv k γ *ᵥ (fun _ : Fin k => (1 : ℝ)) ≠
          ((k : ℝ) * (1 + γ))⁻¹ • (fun _ : Fin k => (1 : ℝ)) ∧
        Real.tanh 1 ≠ 0 ∧ relu 1 ≠ 0 ∧
        ∀ (σ : ℝ → ℝ), σ 1 ≠ 0 → ∀ {η : ℝ}, η ≠ 0 →
          let W1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
          let V0 : Matrix (Fin 1) (Fin 1) ℝ := 0
          let x1 : Fin 1 → ℝ := fun _ => 1
          let δ1 : Fin 1 → ℝ := fun _ => 1
          let h1 := layerAct σ W1 x1
          let h1_lift := layerAct σ (kfacLiftW k W1) x1
          let gradV_b := batchGradV (fun _ : Fin 1 => (1 : ℝ)) (fun _ => δ1) (fun _ => h1)
          let gradV_l := batchGradV (fun _ : Fin 1 => (1 : ℝ)) (fun _ => δ1) (fun _ => h1_lift)
          let G_out_inv : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => (1 + γ)⁻¹
          let A_b_inv : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => ((σ 1) ^ 2 + γ)⁻¹
          let A_l_iso_inv : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ :=
            kronMat (γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) • onesMat k)
              (1 : Matrix (Fin 1) (Fin 1) ℝ)
          (batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ)) * A_l_iso_inv = 1 ∧
          twoLayerEval σ (kfacStepV (kfacLiftV (kroneckerAlloc k) V0)
              G_out_inv gradV_l A_l_iso_inv η) (kfacLiftW k W1) x1 ≠
            twoLayerEval σ (kfacStepV V0 G_out_inv gradV_b A_b_inv η) W1 x1)) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hk_ne : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hK_alloc : IsCCAlloc (kroneckerAlloc k) := by
    unfold IsCCAlloc kroneckerAlloc
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_ne]
  have hτK : cancellationTension (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := by
    rw [cc_pythagorean hk hK_alloc]
    have h0 : allocDev (kroneckerAlloc k) = 0 := by ext j; simp [allocDev, kroneckerAlloc]
    rw [h0, sqNorm_zero, add_zero]
  refine ⟨⟨?_, ?_, onesMat_moorePenrose hk, ?_, ?_⟩, ?_, ?_, ⟨?_, ?_⟩⟩
  · -- (a1) Forward, activation, sensitivity, gradient, and Kronecker Fisher block identities
    intro a ha σ σ' V W p X δ_out W_lift V_lift h_base h_lift δ_base δ_lift
    have hh : ∀ s j r, h_lift s (j, r) = h_base s r := fun _ _ _ => rfl
    have hδ : ∀ s j r, δ_lift s (j, r) = a j * δ_base s r := by
      intro s j r
      dsimp only [δ_lift, δ_base, layerSens, W_lift, V_lift, kfacLiftW, kfacLiftV,
        Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      have hpull : ∑ o : Fin d_out, a j * V o r * δ_out s o =
          a j * ∑ o : Fin d_out, V o r * δ_out s o := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun o _ => by ring
      rw [hpull]; ring
    refine ⟨fun x => twoLayerEval_lift_eq ha σ V W x, hh, hδ, ?_, ?_, ?_, ?_⟩
    · intro j r i
      simp only [batchGradW, hδ]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
    · intro o j r
      simp only [batchGradV, hh]
    · ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
      simp [batchCov, kronMat, onesMat, hh]
    · ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
      simp only [batchCov, kronMat, outerAllocMat, hδ]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
  · -- (a2) J_k * 1_k = k * 1_k
    ext j
    simp [Matrix.mulVec, dotProduct, onesMat]
  · -- (a3) (a aᵀ) a = τ_k(a) a & Moore–Penrose of a aᵀ
    intro a ha
    refine ⟨?_, outerAllocMat_moorePenrose ha⟩
    ext j
    simp only [Matrix.mulVec, dotProduct, outerAllocMat, Pi.smul_apply, smul_eq_mul,
      cancellationTension, sqNorm]
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun l _ => by ring
  · -- (a4) Kronecker block Moore–Penrose pseudoinverses
    intro a ha A_h A_h_pinv G_δ G_δ_pinv hAh hGδ
    exact ⟨kronMat_moorePenrose (onesMat_moorePenrose hk) hAh,
      kronMat_moorePenrose (outerAllocMat_moorePenrose ha) hGδ⟩
  · -- (b1) Undamped block-pseudoinverse K-FAC step & invariance at a = a^K
    intro a ha_cc ha_ne σ V W gradV gradW G_δ_pinv A_h_pinv A_in_pinv G_out_pinv η
      gradW_lift gradV_lift W'_lift V'_lift W'_base V'_base
    have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha_ne
    have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
    have hGW_prod : ∀ j r i,
        ((kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i) =
          (a j / cancellationTension a) * ((G_δ_pinv * gradW * A_in_pinv) r i) := by
      intro j r i
      let gP : Fin d_h → Fin d_h → ℝ := G_δ_pinv
      let gW : Fin d_h → Fin d_in → ℝ := gradW
      let aP : Fin d_in → Fin d_in → ℝ := A_in_pinv
      have h1 : ∀ j' r' m',
          (kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift) (j', r') m' =
            (a j' / cancellationTension a) * ((G_δ_pinv * gradW) r' m') := by
        intro j' r' m'
        change (∑ p : Fin k × Fin d_h,
            ((sqNorm a ^ 2)⁻¹ * (a j' * a p.1) * gP r' p.2) * (a p.1 * gW p.2 m')) =
          (a j' / sqNorm a) * ∑ q : Fin d_h, gP r' q * gW q m'
        rw [Fintype.sum_prod_type]
        calc ∑ l : Fin k, ∑ q : Fin d_h,
                ((sqNorm a ^ 2)⁻¹ * (a j' * a l) * gP r' q) * (a l * gW q m')
            = (∑ l : Fin k, ((sqNorm a ^ 2)⁻¹ * a j' * (a l) ^ 2)) *
                ∑ q : Fin d_h, gP r' q * gW q m' := by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun l _ => ?_
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl fun q _ => by ring
          _ = ((sqNorm a ^ 2)⁻¹ * a j' * ∑ l : Fin k, (a l) ^ 2) *
                ∑ q : Fin d_h, gP r' q * gW q m' := by
              rw [← Finset.mul_sum]
          _ = (a j' / sqNorm a) * ∑ q : Fin d_h, gP r' q * gW q m' := by
              change ((sqNorm a ^ 2)⁻¹ * a j' * sqNorm a) * _ = _
              congr 1; field_simp [hs_ne]
      let m1 : Fin k × Fin d_h → Fin d_in → ℝ :=
        kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift
      let m2 : Fin d_h → Fin d_in → ℝ := G_δ_pinv * gradW
      change (∑ m' : Fin d_in, m1 (j, r) m' * aP m' i) =
        (a j / cancellationTension a) * ∑ m' : Fin d_in, m2 r m' * aP m' i
      calc ∑ m' : Fin d_in, m1 (j, r) m' * aP m' i
          = ∑ m' : Fin d_in,
              (a j / cancellationTension a) * m2 r m' * aP m' i :=
            Finset.sum_congr rfl fun m' _ => by
              have hm' : m1 (j, r) m' = (a j / cancellationTension a) * m2 r m' := h1 j r m'
              rw [hm']
        _ = (a j / cancellationTension a) *
              ∑ m' : Fin d_in, m2 r m' * aP m' i := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun m' _ => by ring
    have hAV_prod : ∀ o j r,
        ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r)) =
          (1 / (k : ℝ)) * ((G_out_pinv * gradV * A_h_pinv) o r) := by
      intro o j r
      let N1 := G_out_pinv * gradV_lift
      let N2 := G_out_pinv * gradV
      have h1 : ∀ l q, N1 o (l, q) = N2 o q := fun _ _ => rfl
      change (∑ p : Fin k × Fin d_h, N1 o p * ((((k : ℝ) ^ 2)⁻¹ * 1) * A_h_pinv p.2 r)) =
        (1 / (k : ℝ)) * ∑ q : Fin d_h, N2 o q * A_h_pinv q r
      rw [Fintype.sum_prod_type]
      calc ∑ l : Fin k, ∑ q : Fin d_h,
              N1 o (l, q) * ((((k : ℝ) ^ 2)⁻¹ * 1) * A_h_pinv q r)
          = ∑ _l : Fin k, (((k : ℝ) ^ 2)⁻¹ * ∑ q : Fin d_h, N2 o q * A_h_pinv q r) := by
            refine Finset.sum_congr rfl fun l _ => ?_
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun q _ => by rw [h1 l q]; ring
        _ = (1 / (k : ℝ)) * ∑ q : Fin d_h, N2 o q * A_h_pinv q r := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [hk_ne]
    refine ⟨?_, ?_, ?_⟩
    · intro j r i
      change (W r i - η * ((kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i)) -
          W r i = _
      rw [hGW_prod j r i]; ring
    · intro o j r
      change (a j * V o r - η * ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r))) -
          a j * V o r = _
      rw [hAV_prod o j r]; ring
    · intro haK
      subst haK
      have hratio : ∀ j : Fin k, kroneckerAlloc k j / cancellationTension (kroneckerAlloc k) = 1 := by
        intro j; rw [hτK]; unfold kroneckerAlloc; exact div_self (div_ne_zero one_ne_zero hk_ne)
      have hW_eq : W'_lift = kfacLiftW k W'_base := by
        ext ⟨j, r⟩ i
        change W r i - η * ((kronMat (outerAllocPseudoinv (kroneckerAlloc k)) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i) =
          W r i - η * ((G_δ_pinv * gradW * A_in_pinv) r i)
        rw [hGW_prod j r i, hratio j, one_mul]
      have hV_eq : V'_lift = kfacLiftV (kroneckerAlloc k) V'_base := by
        ext o ⟨j, r⟩
        change kroneckerAlloc k j * V o r -
            η * ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r)) =
          kroneckerAlloc k j * (V o r - η * ((G_out_pinv * gradV * A_h_pinv) o r))
        rw [hAV_prod o j r]; unfold kroneckerAlloc; ring
      refine ⟨?_, hV_eq, ?_⟩
      · intro j l r i
        rw [hW_eq]; exact ⟨rfl, rfl⟩
      · intro x
        rw [hW_eq, hV_eq]
        exact twoLayerEval_lift_eq hK_alloc σ V'_base W'_base x
  · -- (b2) Stage-covariant damped K-FAC exact step invariance
    intro σ V W gradV gradW G_δ A_h G_δ_inv A_h_inv A_in_inv G_out_inv
      G_W_lift_inv A_V_lift_inv γ_G γ_A _ _ η aK hGδ_inv hAh_inv hGW_inv hAV_inv
      gradW_lift gradV_lift W'_lift V'_lift W'_base V'_base
    have hGW_solve : G_W_lift_inv * gradW_lift = kfacLiftW k (G_δ_inv * gradW) := by
      have hfwd : (kronMat (outerAllocMat aK) G_δ +
            (cancellationTension aK * γ_G) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) *
          kfacLiftW k (G_δ_inv * gradW) = gradW_lift := by
        ext ⟨j, r⟩ i
        let U_G := G_δ_inv * gradW
        change (∑ p : Fin k × Fin d_h,
            (aK j * aK p.1 * G_δ r p.2 +
              cancellationTension aK * γ_G *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) p) *
              U_G p.2 i) = aK j * gradW r i
        rw [Fintype.sum_prod_type]
        have h1 : ∑ l : Fin k, ∑ q : Fin d_h,
            (aK j * aK l * G_δ r q +
              cancellationTension aK * γ_G *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) (l, q)) *
              U_G q i =
            (∑ l : Fin k, aK j * aK l) * (∑ q : Fin d_h, G_δ r q * U_G q i) +
              cancellationTension aK * γ_G * U_G r i := by
          have hsplit : ∀ l : Fin k, ∀ q : Fin d_h,
              (aK j * aK l * G_δ r q +
                cancellationTension aK * γ_G *
                  (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) (l, q)) *
                U_G q i =
              (aK j * aK l) * (G_δ r q * U_G q i) +
                (if j = l ∧ r = q then cancellationTension aK * γ_G * U_G r i else 0) := by
            intro l q
            by_cases hl : j = l <;> by_cases hq : r = q
            · subst hl; subst hq; simp; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
          simp_rw [hsplit, Finset.sum_add_distrib]
          congr 1
          · rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun l _ => (Finset.mul_sum _ _ _).symm
          · rw [Finset.sum_eq_single j]
            · rw [Finset.sum_eq_single r]
              · simp
              · intro q _ hqr; simp [Ne.symm hqr]
              · intro hr; exact absurd (Finset.mem_univ r) hr
            · intro l _ hlj
              exact Finset.sum_eq_zero fun q _ => by simp [Ne.symm hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
        rw [h1]
        have hsum_aK : ∑ l : Fin k, aK j * aK l = aK j := by
          rw [← Finset.mul_sum]; change aK j * ∑ l, kroneckerAlloc k l = _
          have ha1 : ∑ l : Fin k, kroneckerAlloc k l = 1 := hK_alloc
          rw [ha1, mul_one]
        have hτ_aK : cancellationTension aK = aK j := by
          change cancellationTension (kroneckerAlloc k) = kroneckerAlloc k j
          rw [hτK]; rfl
        rw [hsum_aK, hτ_aK]
        have hbase_row : (∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i) +
            γ_G * (G_δ_inv * gradW) r i = gradW r i := by
          have hmul : ((G_δ + γ_G • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) * (G_δ_inv * gradW)) r i =
              gradW r i := by
            rw [← Matrix.mul_assoc, hGδ_inv, Matrix.one_mul]
          rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul] at hmul
          simpa [Matrix.add_apply, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul] using hmul
        calc aK j * ∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i +
              aK j * γ_G * (G_δ_inv * gradW) r i
            = aK j * ((∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i) +
                γ_G * (G_δ_inv * gradW) r i) := by ring
          _ = aK j * gradW r i := by rw [hbase_row]
      calc G_W_lift_inv * gradW_lift
          = G_W_lift_inv * ((kronMat (outerAllocMat aK) G_δ +
              (cancellationTension aK * γ_G) • 1) * kfacLiftW k (G_δ_inv * gradW)) := by
            rw [hfwd]
        _ = (G_W_lift_inv * (kronMat (outerAllocMat aK) G_δ +
              (cancellationTension aK * γ_G) • 1)) * kfacLiftW k (G_δ_inv * gradW) := by
            rw [Matrix.mul_assoc]
        _ = kfacLiftW k (G_δ_inv * gradW) := by rw [hGW_inv, Matrix.one_mul]
    have hAV_solve : gradV_lift * A_V_lift_inv = kfacLiftV aK (gradV * A_h_inv) := by
      have hfwd : kfacLiftV aK (gradV * A_h_inv) *
          (kronMat (onesMat k) A_h +
            ((k : ℝ) * γ_A) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) =
          gradV_lift := by
        ext o ⟨j, r⟩
        let U_A := gradV * A_h_inv
        change (∑ p : Fin k × Fin d_h,
            (aK p.1 * U_A o p.2) *
              (1 * A_h p.2 r + (k : ℝ) * γ_A *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) p (j, r))) = gradV o r
        rw [Fintype.sum_prod_type]
        have h1 : ∑ l : Fin k, ∑ q : Fin d_h,
            (aK l * U_A o q) *
              (1 * A_h q r + (k : ℝ) * γ_A *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (l, q) (j, r)) =
            (∑ l : Fin k, aK l) * (∑ q : Fin d_h, U_A o q * A_h q r) +
              aK j * (k : ℝ) * γ_A * U_A o r := by
          have hsplit : ∀ l : Fin k, ∀ q : Fin d_h,
              (aK l * U_A o q) *
                (1 * A_h q r + (k : ℝ) * γ_A *
                  (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (l, q) (j, r)) =
              aK l * (U_A o q * A_h q r) +
                (if l = j ∧ q = r then aK j * (k : ℝ) * γ_A * U_A o r else 0) := by
            intro l q
            by_cases hl : l = j <;> by_cases hq : q = r
            · subst hl; subst hq; simp; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
          simp_rw [hsplit, Finset.sum_add_distrib]
          congr 1
          · rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun l _ => (Finset.mul_sum _ _ _).symm
          · rw [Finset.sum_eq_single j]
            · rw [Finset.sum_eq_single r]
              · simp
              · intro q _ hqr; simp [hqr]
              · intro hr; exact absurd (Finset.mem_univ r) hr
            · intro l _ hlj
              exact Finset.sum_eq_zero fun q _ => by simp [hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
        rw [h1]
        have ha1 : ∑ l : Fin k, aK l = 1 := hK_alloc
        have haK_k : aK j * (k : ℝ) = 1 := by
          change ((1 : ℝ) / (k : ℝ)) * (k : ℝ) = 1; exact div_mul_cancel₀ 1 hk_ne
        rw [ha1, one_mul, haK_k, one_mul]
        have hbase_col : (∑ q : Fin d_h, (gradV * A_h_inv) o q * A_h q r) +
            γ_A * (gradV * A_h_inv) o r = gradV o r := by
          have hmul : ((gradV * A_h_inv) * (A_h + γ_A • (1 : Matrix (Fin d_h) (Fin d_h) ℝ))) o r =
              gradV o r := by
            rw [Matrix.mul_assoc, hAh_inv, Matrix.mul_one]
          rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one] at hmul
          simpa [Matrix.add_apply, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul] using hmul
        exact hbase_col
      calc gradV_lift * A_V_lift_inv
          = (kfacLiftV aK (gradV * A_h_inv) *
              (kronMat (onesMat k) A_h + ((k : ℝ) * γ_A) • 1)) * A_V_lift_inv := by
            rw [hfwd]
        _ = kfacLiftV aK (gradV * A_h_inv) *
              ((kronMat (onesMat k) A_h + ((k : ℝ) * γ_A) • 1) * A_V_lift_inv) := by
            rw [Matrix.mul_assoc]
        _ = kfacLiftV aK (gradV * A_h_inv) := by rw [hAV_inv, Matrix.mul_one]
    have hW_eq : W'_lift = kfacLiftW k W'_base := by
      ext ⟨j, r⟩ i
      dsimp only [W'_lift, W'_base, kfacStepW]
      rw [hGW_solve]
      simp [kfacLiftW, Matrix.mul_apply]
    have hV_eq : V'_lift = kfacLiftV aK V'_base := by
      ext o ⟨j, r⟩
      dsimp only [V'_lift, V'_base, kfacStepV]
      have hassoc1 : G_out_inv * gradV_lift * A_V_lift_inv =
          G_out_inv * (gradV_lift * A_V_lift_inv) := Matrix.mul_assoc _ _ _
      have hassoc2 : G_out_inv * gradV * A_h_inv =
          G_out_inv * (gradV * A_h_inv) := Matrix.mul_assoc _ _ _
      rw [hassoc1, hAV_solve, hassoc2]
      let U_A := gradV * A_h_inv
      change aK j * V o r - η * (∑ o' : Fin d_out, G_out_inv o o' * (aK j * U_A o' r)) =
        aK j * (V o r - η * (∑ o' : Fin d_out, G_out_inv o o' * U_A o' r))
      have hpull : ∑ o' : Fin d_out, G_out_inv o o' * (aK j * U_A o' r) =
          aK j * ∑ o' : Fin d_out, G_out_inv o o' * U_A o' r := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun o' _ => by ring
      rw [hpull]; ring
    refine ⟨?_, hV_eq, ?_⟩
    · intro j l r i; rw [hW_eq]; exact ⟨rfl, rfl⟩
    · intro x; rw [hW_eq, hV_eq]; exact twoLayerEval_lift_eq hK_alloc σ V'_base W'_base x
  · -- (c1) Honest converse 1: non-uniform a breaks copy row synchronization on step 1
    intro a ha j₁ j₂ hne W gradW G_δ_pinv A_in_pinv η hη hU_ne gradW_lift W'_lift heq
    have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha
    have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
    apply hU_ne
    ext r i
    have hrow : W'_lift (j₁, r) i = W'_lift (j₂, r) i := congrFun (congrFun heq r) i
    let gP : Fin d_h → Fin d_h → ℝ := G_δ_pinv
    let gW : Fin d_h → Fin d_in → ℝ := gradW
    let aP : Fin d_in → Fin d_in → ℝ := A_in_pinv
    have hstep : ∀ j : Fin k,
        W'_lift (j, r) i = W r i -
          (η * (a j / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) := by
      intro j
      change W r i - η * (∑ m' : Fin d_in,
          (∑ p : Fin k × Fin d_h,
            ((sqNorm a ^ 2)⁻¹ * (a j * a p.1) * gP r p.2) * (a p.1 * gW p.2 m')) *
          aP m' i) =
        W r i - (η * (a j / sqNorm a)) *
          (∑ m' : Fin d_in, (∑ q : Fin d_h, gP r q * gW q m') * aP m' i)
      congr 1
      calc η * ∑ m' : Fin d_in,
              (∑ p : Fin k × Fin d_h,
                ((sqNorm a ^ 2)⁻¹ * (a j * a p.1) * gP r p.2) * (a p.1 * gW p.2 m')) *
              aP m' i
          = η * ∑ m' : Fin d_in,
              ((a j / sqNorm a) * ∑ q : Fin d_h, gP r q * gW q m') * aP m' i := by
            congr 1; refine Finset.sum_congr rfl fun m' _ => ?_
            congr 1
            rw [Fintype.sum_prod_type]
            calc ∑ l : Fin k, ∑ q : Fin d_h,
                    ((sqNorm a ^ 2)⁻¹ * (a j * a l) * gP r q) * (a l * gW q m')
                = (∑ l : Fin k, ((sqNorm a ^ 2)⁻¹ * a j * (a l) ^ 2)) *
                    ∑ q : Fin d_h, gP r q * gW q m' := by
                  rw [Finset.sum_mul]
                  refine Finset.sum_congr rfl fun l _ => ?_
                  rw [Finset.mul_sum]
                  exact Finset.sum_congr rfl fun q _ => by ring
              _ = ((sqNorm a ^ 2)⁻¹ * a j * sqNorm a) *
                    ∑ q : Fin d_h, gP r q * gW q m' := by
                  unfold sqNorm
                  rw [← Finset.mul_sum]
              _ = (a j / sqNorm a) * ∑ q : Fin d_h, gP r q * gW q m' := by
                  congr 1; field_simp [hs_ne]
        _ = (η * (a j / sqNorm a)) * ∑ m' : Fin d_in,
              (∑ q : Fin d_h, gP r q * gW q m') * aP m' i := by
            rw [Finset.mul_sum, Finset.mul_sum]
            exact Finset.sum_congr rfl fun m' _ => by ring
    rw [hstep j₁, hstep j₂] at hrow
    have hcoeff_ne : η * ((a j₁ - a j₂) / sqNorm a) ≠ 0 :=
      mul_ne_zero hη (div_ne_zero (sub_ne_zero.mpr hne) hs_ne)
    have hprod0 : (η * ((a j₁ - a j₂) / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) = 0 := by
      have hring : (η * ((a j₁ - a j₂) / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) =
          (W r i - (η * (a j₂ / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) -
          (W r i - (η * (a j₁ / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) := by ring
      rw [hring, hrow, sub_self]
    exact (mul_eq_zero.mp hprod0).resolve_left hcoeff_ne
  · -- (c2) Honest converse 2: unscaled isotropic Euclidean damping escape (k ≥ 2, γ > 0)
    intro hk2 γ hγ
    have hk_gt1 : (1 : ℝ) < (k : ℝ) := by exact_mod_cast (show 1 < k by omega)
    have hd1 := dampedAllocInv_mul (kroneckerAlloc k) hγ
    have hd2 := dampedAllocInv_mul (fun _ : Fin k => (1 : ℝ)) hγ
    have htanh1 : Real.tanh 1 ≠ 0 := by
      rw [Real.tanh_eq_sinh_div_cosh]
      have hs : 0 < Real.sinh 1 := by
        rw [Real.sinh_eq]
        have : Real.exp (-1) < Real.exp 1 := Real.exp_lt_exp.mpr (by norm_num)
        linarith
      exact (div_pos hs (Real.cosh_pos 1)).ne'
    have hrelu1 : relu 1 ≠ 0 := by simp [relu]
    refine ⟨hd1.1, ?_, ?_, ?_, htanh1, hrelu1, ?_⟩
    · simpa only [dampedOnesInv, onesMat_eq_outer] using hd2.1
    · intro heq
      rw [hd1.2.2] at heq
      have h0 := congrFun heq ⟨0, hk⟩
      simp only [Pi.smul_apply, smul_eq_mul, kroneckerAlloc] at h0
      have hsK : sqNorm (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := hτK
      rw [hsK] at h0
      have h1k_ne : (1 : ℝ) / (k : ℝ) ≠ 0 := div_ne_zero one_ne_zero hk_ne
      have hinv_eq : ((1 : ℝ) / (k : ℝ) + γ)⁻¹ = (1 + γ)⁻¹ := mul_right_cancel₀ h1k_ne h0
      have hdenom_eq : (1 : ℝ) / (k : ℝ) + γ = 1 + γ := inv_injective hinv_eq
      have h1k_eq1 : (1 : ℝ) / (k : ℝ) = 1 := by linarith
      have hk_eq1 : (k : ℝ) = 1 := by field_simp [hk_ne] at h1k_eq1; linarith
      linarith
    · intro heq
      change dampedAllocInv (fun _ : Fin k => (1 : ℝ)) γ *ᵥ (fun _ : Fin k => (1 : ℝ)) = _ at heq
      rw [hd2.2.2, sqNorm_ones] at heq
      have h0 := congrFun heq ⟨0, hk⟩
      simp only [Pi.smul_apply, smul_eq_mul, mul_one] at h0
      have hdenom_eq : (k : ℝ) + γ = (k : ℝ) * (1 + γ) := inv_injective h0
      have hmul0 : ((k : ℝ) - 1) * γ = 0 := by linarith
      have : (k : ℝ) - 1 = 0 := (mul_eq_zero.mp hmul0).resolve_right hγ.ne'
      linarith
    · intro σ hσ1 η hη W1 V0 x1 δ1 h1 h1_lift gradV_b gradV_l G_out_inv A_b_inv A_l_iso_inv
      have hσ_sq_pos : 0 < (σ 1) ^ 2 := sq_pos_of_ne_zero hσ1
      have hγ_ne : γ ≠ 0 := hγ.ne'
      have hden1_pos : 0 < (σ 1) ^ 2 + γ := add_pos hσ_sq_pos hγ
      have hdenk_pos : 0 < (k : ℝ) * (σ 1) ^ 2 + γ :=
        add_pos (mul_pos hk_pos hσ_sq_pos) hγ
      have hG_pos : 0 < 1 + γ := by linarith
      have hh1_val : ∀ r : Fin 1, h1 r = σ 1 := by
        intro r; fin_cases r; simp [h1, layerAct, W1, x1, Matrix.mulVec, dotProduct]
      have hh1_lift_val : ∀ p : Fin k × Fin 1, h1_lift p = σ 1 := by
        intro ⟨j, r⟩; fin_cases r; simp [h1_lift, layerAct, kfacLiftW, W1, x1, Matrix.mulVec, dotProduct]
      have hcov_eq : batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ) =
          kronMat ((σ 1) ^ 2 • onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ))
            (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
        ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
        fin_cases r₁; fin_cases r₂
        simp only [Matrix.add_apply, batchCov, Fin.sum_univ_one, one_mul, hh1_lift_val,
          Matrix.smul_apply, smul_eq_mul, kronMat, onesMat, mul_one]
        by_cases hj : j₁ = j₂
        · subst hj; simp [sq]
        · simp [Prod.ext_iff, hj, sq]
      have hinv_ok : (batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ)) * A_l_iso_inv = 1 := by
        dsimp only [A_l_iso_inv]
        rw [hcov_eq, kronMat_mul, Matrix.mul_one]
        have hJ2 : onesMat k * onesMat k = (k : ℝ) • onesMat k := by
          rw [onesMat_eq_outer, outerAllocMat_mul_self, sqNorm_ones]
        have hk_inv : ((σ 1) ^ 2 • onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *
            (γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) • onesMat k) = 1 := by
          rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one,
            Matrix.mul_smul, Matrix.smul_mul, hJ2, Matrix.smul_mul, Matrix.one_mul,
            Matrix.smul_mul, Matrix.one_mul, smul_smul, smul_smul, smul_smul, smul_smul,
            mul_inv_cancel₀ hγ_ne, one_smul]
          ext j₁ j₂
          let oM : Fin k → Fin k → ℝ := onesMat k
          let iM : Fin k → Fin k → ℝ := (1 : Matrix (Fin k) (Fin k) ℝ)
          change (γ⁻¹ * (σ 1) ^ 2) * oM j₁ j₂ -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) * oM j₁ j₂ +
              (iM j₁ j₂ -
                γ * (((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * oM j₁ j₂)) =
            iM j₁ j₂
          have hc0 : γ⁻¹ * (σ 1) ^ 2 -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) -
              γ * ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) = 0 := by
            field_simp [hγ_ne, hdenk_pos.ne']; ring
          have hid : (γ⁻¹ * (σ 1) ^ 2) * oM j₁ j₂ -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) * oM j₁ j₂ +
              (iM j₁ j₂ -
                γ * (((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * oM j₁ j₂)) =
            iM j₁ j₂ +
              (γ⁻¹ * (σ 1) ^ 2 -
                ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) -
                γ * ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹)) * oM j₁ j₂ := by ring
          rw [hid, hc0, zero_mul, add_zero]
        rw [hk_inv]
        ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
        fin_cases r₁; fin_cases r₂
        simp [kronMat, Matrix.one_apply, Prod.ext_iff]
      refine ⟨hinv_ok, ?_⟩
      intro heval
      have heval0 := congrFun heval 0
      have hbase_val : twoLayerEval σ (kfacStepV V0 G_out_inv gradV_b A_b_inv η) W1 x1 0 =
          -η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2 := by
        change ∑ r : Fin 1,
            (0 - η * (∑ u : Fin 1, (∑ v : Fin 1, G_out_inv 0 v * gradV_b v u) * A_b_inv u r)) *
              h1 r = _
        simp only [Fin.sum_univ_one, hh1_val 0, G_out_inv, A_b_inv, gradV_b, batchGradV, δ1]
        ring
      have hlift_entry : ∀ j : Fin k,
          (kfacStepV (kfacLiftV (kroneckerAlloc k) V0) G_out_inv gradV_l A_l_iso_inv η) 0 (j, 0) =
            -η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * σ 1 := by
        intro j
        have hgl : ∀ l : Fin k, (G_out_inv * gradV_l) 0 (l, 0) = (1 + γ)⁻¹ * σ 1 := by
          intro l
          change ∑ u : Fin 1, G_out_inv 0 u * gradV_l u (l, 0) = _
          simp only [Fin.sum_univ_one, G_out_inv, gradV_l, batchGradV, δ1]
          rw [hh1_lift_val (l, 0)]
          ring
        change kroneckerAlloc k j * 0 - η * (∑ p : Fin k × Fin 1,
            (G_out_inv * gradV_l) 0 p * A_l_iso_inv p (j, 0)) = _
        rw [Fintype.sum_prod_type]
        simp only [Fin.sum_univ_one]
        have hterm_l : ∀ l : Fin k,
            (G_out_inv * gradV_l) 0 (l, 0) * A_l_iso_inv (l, 0) (j, 0) =
              (1 + γ)⁻¹ * σ 1 *
                (γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                  (σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) := by
          intro l
          rw [hgl l]
          change (1 + γ)⁻¹ * σ 1 *
              ((γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * 1) * 1) = _
          ring
        simp_rw [hterm_l]
        have hsum_j : ∑ l : Fin k,
            (1 + γ)⁻¹ * σ 1 *
              (γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                (σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) =
            (1 + γ)⁻¹ * σ 1 * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ := by
          rw [← Finset.mul_sum, Finset.sum_sub_distrib]
          have h1s : ∑ l : Fin k, γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j = γ⁻¹ := by
            rw [Finset.sum_eq_single j]
            · simp
            · intro l _ hlj; simp [hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
          rw [h1s, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          congr 1
          field_simp [hγ_ne, hdenk_pos.ne']; ring
        rw [hsum_j]; ring
      have hlift_val : twoLayerEval σ (kfacStepV (kfacLiftV (kroneckerAlloc k) V0)
            G_out_inv gradV_l A_l_iso_inv η) (kfacLiftW k W1) x1 0 =
          -η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2) := by
        simp only [twoLayerEval, Matrix.mulVec, dotProduct]
        rw [Fintype.sum_prod_type]
        simp only [Fin.sum_univ_one]
        have hterm : ∀ j : Fin k,
            (kfacStepV (kfacLiftV (kroneckerAlloc k) V0) G_out_inv gradV_l A_l_iso_inv η) 0 (j, 0) *
              layerAct σ (kfacLiftW k W1) x1 (j, 0) =
            (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * σ 1) * σ 1 := by
          intro j; rw [hlift_entry j]; exact congrArg _ (hh1_lift_val (j, 0))
        simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      rw [hlift_val, hbase_val] at heval0
      have hdiff0 : (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2)) -
          (-η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2) = 0 := sub_eq_zero.mpr heval0
      have hfac : (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2)) -
          (-η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2) =
          -η * (1 + γ)⁻¹ * (σ 1) ^ 2 *
            (((k : ℝ) * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹) - ((σ 1) ^ 2 + γ)⁻¹) := by ring
      rw [hfac] at hdiff0
      have hpre_ne : -η * (1 + γ)⁻¹ * (σ 1) ^ 2 ≠ 0 :=
        mul_ne_zero (mul_ne_zero (neg_ne_zero.mpr hη) (inv_ne_zero hG_pos.ne')) hσ_sq_pos.ne'
      have hfrac0 : (k : ℝ) * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ - ((σ 1) ^ 2 + γ)⁻¹ = 0 :=
        (mul_eq_zero.mp hdiff0).resolve_left hpre_ne
      have hnum : (k : ℝ) * ((σ 1) ^ 2 + γ) = (k : ℝ) * (σ 1) ^ 2 + γ := by
        have h1 : (k : ℝ) / ((k : ℝ) * (σ 1) ^ 2 + γ) = 1 / ((σ 1) ^ 2 + γ) := by
          simpa [div_eq_mul_inv] using sub_eq_zero.mp hfrac0
        have := (div_eq_div_iff hdenk_pos.ne' hden1_pos.ne').mp h1
        linarith
      have hkm1 : ((k : ℝ) - 1) * γ = 0 := by linarith
      have : (k : ℝ) - 1 = 0 := (mul_eq_zero.mp hkm1).resolve_right hγ_ne
      linarith

end
end
end Paper.Ch1
