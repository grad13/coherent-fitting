module

public import Paper.Shared
public import Mathlib.Data.Matrix.Block
import Mathlib.Tactic

/-!
# Chapter 2 — Cross-Hessian `M`, Edge of Stability, and Subspace Lock-On

Standalone Lean 4 formalisation of the exact Chapter 2 statements:
1. `theorem_2_1_generalized_schur_complement_singular_valley`:
   Generalized Schur complement on singular valleys (`G_θ ⪰ 0` possibly singular,
   Moore–Penrose pseudoinverse `G_θ⁺`): the joint block matrix `[[G_θ, M], [Mᵀ, G_x]]`
   is positive semidefinite iff `ran(M) ⊆ ran(G_θ)` and `G_x - Mᵀ G_θ⁺ M ⪰ 0`;
   conversely, whenever `ran(M) ⊄ ran(G_θ)` (kernel leakage), the joint block matrix
   acquires a strictly negative quadratic form regardless of `G_x`.
2. `theorem_2_2_poincare_cross_hessian_double_suppression`:
   Poincaré–Cross-Hessian inequality `Var_p(g) ≤ λ₁⁻¹ * E_p[‖M‖_F²]` and
   multiplicative double suppression by `(λ₁ * m)⁻¹` in squared norm
   (and `(√λ₁ * √m)⁻¹` in norm) over a mini-batch of size `m`.
3. `proposition_2_3_gauss_newton_upper_bound_and_Jx_growth`:
   Gauss–Newton upper bounds on `σ₁(M_GN)` and `‖M_GN‖_F` for `H_GN = A_θᵀ A_θ`,
   `M_GN = A_θᵀ A_x`, and implied growth of `A_x = H_z^{1/2} J_x` or second-order
   residual `R_θx` when `λ_max(H_GN)` is pinned at the EoS ceiling `2 / η`.
-/

namespace Paper.Ch2

open Matrix Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Theorem 2.1 (Generalized Schur Complement on Singular Valleys) -/

/-- Positive semidefiniteness of a real square matrix via its quadratic form. -/
def IsPSD {ι : Type*} [Fintype ι] (A : Matrix ι ι ℝ) : Prop :=
  ∀ z : ι → ℝ, 0 ≤ z ⬝ᵥ (A *ᵥ z)

/-- The four Moore–Penrose pseudoinverse axioms for a square real matrix `A`. -/
structure IsMoorePenrose {p : ℕ} (A A_pinv : Matrix (Fin p) (Fin p) ℝ) : Prop where
  apa : A * A_pinv * A = A
  pap : A_pinv * A * A_pinv = A_pinv
  sym_aa : (A * A_pinv)ᵀ = A * A_pinv
  sym_pa : (A_pinv * A)ᵀ = A_pinv * A

/-- Joint data–parameter block matrix `[[G_θ, M], [Mᵀ, G_x]]`. -/
def jointBlockMatrix {p d : ℕ}
    (G_θ : Matrix (Fin p) (Fin p) ℝ)
    (M : Matrix (Fin p) (Fin d) ℝ)
    (G_x : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin p ⊕ Fin d) (Fin p ⊕ Fin d) ℝ :=
  Matrix.fromBlocks G_θ M Mᵀ G_x

/-- Generalized Schur complement `G_x - Mᵀ G_θ⁺ M`. -/
def generalizedSchurComplement {p d : ℕ}
    (G_pinv : Matrix (Fin p) (Fin p) ℝ)
    (M : Matrix (Fin p) (Fin d) ℝ)
    (G_x : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  G_x - Mᵀ * G_pinv * M

private lemma moorePenrose_unique {p : ℕ} {A X Y : Matrix (Fin p) (Fin p) ℝ}
    (hX : IsMoorePenrose A X) (hY : IsMoorePenrose A Y) : X = Y := by
  have hXY : X * A * Y = X := by
    calc X * A * Y
        = X * (A * X * A) * Y := by rw [hX.apa]
      _ = X * ((A * X)ᵀ * (A * Y)ᵀ) := by
          rw [hX.sym_aa, hY.sym_aa]; simp only [Matrix.mul_assoc]
      _ = X * (Xᵀ * Aᵀ * (Yᵀ * Aᵀ)) := by rw [Matrix.transpose_mul, Matrix.transpose_mul]
      _ = X * (Xᵀ * (A * Y * A)ᵀ) := by
          rw [Matrix.transpose_mul, Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
      _ = X * (Xᵀ * Aᵀ) := by rw [hY.apa]
      _ = X * (A * X)ᵀ := by rw [← Matrix.transpose_mul]
      _ = X * (A * X) := by rw [hX.sym_aa]
      _ = X * A * X := by rw [Matrix.mul_assoc]
      _ = X := hX.pap
  have hXY' : X * A * Y = Y := by
    calc X * A * Y
        = X * A * (Y * A * Y) := by rw [hY.pap]
      _ = (X * A) * (Y * A) * Y := by simp only [Matrix.mul_assoc]
      _ = (X * A)ᵀ * (Y * A)ᵀ * Y := by rw [hX.sym_pa, hY.sym_pa]
      _ = (Aᵀ * Xᵀ) * (Aᵀ * Yᵀ) * Y := by rw [Matrix.transpose_mul, Matrix.transpose_mul]
      _ = (A * X * A)ᵀ * Yᵀ * Y := by
          rw [Matrix.transpose_mul, Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
      _ = Aᵀ * Yᵀ * Y := by rw [hX.apa]
      _ = (Y * A)ᵀ * Y := by rw [← Matrix.transpose_mul]
      _ = (Y * A) * Y := by rw [hY.sym_pa]
      _ = Y * A * Y := rfl
      _ = Y := hY.pap
  exact hXY.symm.trans hXY'

private lemma moorePenrose_symm_comm {p : ℕ} {A A_pinv : Matrix (Fin p) (Fin p) ℝ}
    (hA : Aᵀ = A) (h : IsMoorePenrose A A_pinv) :
    A_pinvᵀ = A_pinv ∧ A * A_pinv = A_pinv * A := by
  have hT : IsMoorePenrose A A_pinvᵀ :=
    { apa := by
        calc A * A_pinvᵀ * A
            = Aᵀ * A_pinvᵀ * Aᵀ := by rw [hA]
          _ = (A * A_pinv * A)ᵀ := by
              rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc]
          _ = Aᵀ := by rw [h.apa]
          _ = A := hA
      pap := by
        calc A_pinvᵀ * A * A_pinvᵀ
            = A_pinvᵀ * Aᵀ * A_pinvᵀ := by rw [hA]
          _ = (A_pinv * A * A_pinv)ᵀ := by
              rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc]
          _ = A_pinvᵀ := by rw [h.pap]
      sym_aa := by
        calc (A * A_pinvᵀ)ᵀ
            = A_pinv * Aᵀ := by rw [Matrix.transpose_mul, Matrix.transpose_transpose]
          _ = A_pinv * A := by rw [hA]
          _ = (A_pinv * A)ᵀ := h.sym_pa.symm
          _ = Aᵀ * A_pinvᵀ := Matrix.transpose_mul _ _
          _ = A * A_pinvᵀ := by rw [hA]
      sym_pa := by
        calc (A_pinvᵀ * A)ᵀ
            = Aᵀ * A_pinv := by rw [Matrix.transpose_mul, Matrix.transpose_transpose]
          _ = A * A_pinv := by rw [hA]
          _ = (A * A_pinv)ᵀ := h.sym_aa.symm
          _ = A_pinvᵀ * Aᵀ := Matrix.transpose_mul _ _
          _ = A_pinvᵀ * A := by rw [hA] }
  have hsym : A_pinvᵀ = A_pinv := moorePenrose_unique hT h
  have hcomm : A * A_pinv = A_pinv * A := by
    calc A * A_pinv
        = (A * A_pinv)ᵀ := h.sym_aa.symm
      _ = A_pinvᵀ * Aᵀ := Matrix.transpose_mul _ _
      _ = A_pinv * A := by rw [hsym, hA]
  exact ⟨hsym, hcomm⟩

private lemma jointBlock_quadForm {p d : ℕ}
    (G_θ : Matrix (Fin p) (Fin p) ℝ)
    (M : Matrix (Fin p) (Fin d) ℝ)
    (G_x : Matrix (Fin d) (Fin d) ℝ)
    (u : Fin p → ℝ) (v : Fin d → ℝ) :
    Sum.elim u v ⬝ᵥ (jointBlockMatrix G_θ M G_x *ᵥ Sum.elim u v) =
      u ⬝ᵥ (G_θ *ᵥ u) + 2 * (u ⬝ᵥ (M *ᵥ v)) + v ⬝ᵥ (G_x *ᵥ v) := by
  unfold jointBlockMatrix
  rw [Matrix.fromBlocks_mulVec]
  have hsum : ∀ (a : Fin p → ℝ) (b : Fin d → ℝ),
      Sum.elim u v ⬝ᵥ Sum.elim a b = u ⬝ᵥ a + v ⬝ᵥ b := fun a b => by
    unfold dotProduct
    rw [Fintype.sum_sum_type]
    rfl
  rw [hsum, dotProduct_add, dotProduct_add]
  have hinl : Sum.elim u v ∘ Sum.inl = u := rfl
  have hinr : Sum.elim u v ∘ Sum.inr = v := rfl
  rw [hinl, hinr]
  have hcross : v ⬝ᵥ (Mᵀ *ᵥ u) = u ⬝ᵥ (M *ᵥ v) := by
    calc v ⬝ᵥ (Mᵀ *ᵥ u)
        = (v ᵥ* Mᵀ) ⬝ᵥ u := dotProduct_mulVec v Mᵀ u
      _ = (M *ᵥ v) ⬝ᵥ u := by rw [← mulVec_transpose, Matrix.transpose_transpose]
      _ = u ⬝ᵥ (M *ᵥ v) := dotProduct_comm _ _
  rw [hcross]
  ring

private lemma jointBlock_completion_of_square {p d : ℕ}
    (G_θ G_pinv : Matrix (Fin p) (Fin p) ℝ)
    (M : Matrix (Fin p) (Fin d) ℝ)
    (G_x : Matrix (Fin d) (Fin d) ℝ)
    (hGθ_sym : G_θᵀ = G_θ)
    (hrange : ∀ v : Fin d → ℝ, G_θ *ᵥ (G_pinv *ᵥ (M *ᵥ v)) = M *ᵥ v)
    (u : Fin p → ℝ) (v : Fin d → ℝ) :
    Sum.elim u v ⬝ᵥ (jointBlockMatrix G_θ M G_x *ᵥ Sum.elim u v) =
      (u + G_pinv *ᵥ (M *ᵥ v)) ⬝ᵥ (G_θ *ᵥ (u + G_pinv *ᵥ (M *ᵥ v))) +
        v ⬝ᵥ (generalizedSchurComplement G_pinv M G_x *ᵥ v) := by
  let w : Fin p → ℝ := G_pinv *ᵥ (M *ᵥ v)
  have hGw : G_θ *ᵥ w = M *ᵥ v := hrange v
  have hcross : w ⬝ᵥ (G_θ *ᵥ u) = u ⬝ᵥ (M *ᵥ v) := by
    calc w ⬝ᵥ (G_θ *ᵥ u)
        = (G_θ *ᵥ u) ⬝ᵥ w := dotProduct_comm _ _
      _ = (G_θᵀ *ᵥ u) ⬝ᵥ w := by rw [hGθ_sym]
      _ = (u ᵥ* G_θ) ⬝ᵥ w := by rw [← mulVec_transpose]
      _ = u ⬝ᵥ (G_θ *ᵥ w) := by rw [← dotProduct_mulVec]
      _ = u ⬝ᵥ (M *ᵥ v) := by rw [hGw]
  have hwMv : w ⬝ᵥ (M *ᵥ v) = v ⬝ᵥ ((Mᵀ * G_pinv * M) *ᵥ v) := by
    calc w ⬝ᵥ (M *ᵥ v)
        = (M *ᵥ v) ⬝ᵥ w := dotProduct_comm _ _
      _ = (v ᵥ* Mᵀ) ⬝ᵥ w := by rw [← mulVec_transpose, Matrix.transpose_transpose]
      _ = v ⬝ᵥ (Mᵀ *ᵥ w) := (dotProduct_mulVec v Mᵀ w).symm
      _ = v ⬝ᵥ ((Mᵀ * G_pinv * M) *ᵥ v) := by
          dsimp only [w]; simp only [mulVec_mulVec, Matrix.mul_assoc]
  have hquad_u : (u + w) ⬝ᵥ (G_θ *ᵥ (u + w)) =
      u ⬝ᵥ (G_θ *ᵥ u) + 2 * (u ⬝ᵥ (M *ᵥ v)) + v ⬝ᵥ ((Mᵀ * G_pinv * M) *ᵥ v) := by
    rw [mulVec_add, hGw, add_dotProduct, dotProduct_add, dotProduct_add, hcross, hwMv]
    ring
  have hschur : v ⬝ᵥ (generalizedSchurComplement G_pinv M G_x *ᵥ v) =
      v ⬝ᵥ (G_x *ᵥ v) - v ⬝ᵥ ((Mᵀ * G_pinv * M) *ᵥ v) := by
    unfold generalizedSchurComplement
    rw [sub_mulVec, dotProduct_sub]
  rw [jointBlock_quadForm, hquad_u, hschur]
  ring

/-- **Theorem 2.1 (Generalized Schur Complement on Singular Valleys)**:
For a symmetric positive semidefinite parameter curvature `G_θ ⪰ 0` (possibly singular,
with Moore–Penrose pseudoinverse `G_pinv`), the joint block matrix `[[G_θ, M], [Mᵀ, G_x]]`
is positive semidefinite iff:
1. `ran(M) ⊆ ran(G_θ)` (`∀ v, ∃ w, G_θ *ᵥ w = M *ᵥ v`), and
2. `G_x - Mᵀ G_θ⁺ M ⪰ 0`.
Conversely, whenever `ran(M) ⊄ ran(G_θ)` (kernel leakage), the joint block matrix acquires
a strictly negative quadratic form regardless of `G_x'`. -/
theorem theorem_2_1_generalized_schur_complement_singular_valley
    {p d : ℕ}
    (G_θ G_pinv : Matrix (Fin p) (Fin p) ℝ)
    (M : Matrix (Fin p) (Fin d) ℝ)
    (G_x : Matrix (Fin d) (Fin d) ℝ)
    (hGθ_sym : G_θᵀ = G_θ) (hGθ_psd : IsPSD G_θ)
    (hpinv : IsMoorePenrose G_θ G_pinv) :
    (IsPSD (jointBlockMatrix G_θ M G_x) ↔
      ((∀ v : Fin d → ℝ, ∃ w : Fin p → ℝ, G_θ *ᵥ w = M *ᵥ v) ∧
        IsPSD (generalizedSchurComplement G_pinv M G_x))) ∧
    ((¬ ∀ v : Fin d → ℝ, ∃ w : Fin p → ℝ, G_θ *ᵥ w = M *ᵥ v) →
      ∀ G_x' : Matrix (Fin d) (Fin d) ℝ,
        ∃ z : Fin p ⊕ Fin d → ℝ, z ⬝ᵥ (jointBlockMatrix G_θ M G_x' *ᵥ z) < 0) := by
  obtain ⟨hpinv_sym, hcomm⟩ := moorePenrose_symm_comm hGθ_sym hpinv
  have hleak : (¬ ∀ v : Fin d → ℝ, ∃ w : Fin p → ℝ, G_θ *ᵥ w = M *ᵥ v) →
      ∀ G_x' : Matrix (Fin d) (Fin d) ℝ,
        ∃ z : Fin p ⊕ Fin d → ℝ, z ⬝ᵥ (jointBlockMatrix G_θ M G_x' *ᵥ z) < 0 := by
    intro hnot G_x'
    push Not at hnot
    obtain ⟨v, hv⟩ := hnot
    let P : Matrix (Fin p) (Fin p) ℝ := 1 - G_θ * G_pinv
    let r : Fin p → ℝ := P *ᵥ (M *ᵥ v)
    have hr_ne : r ≠ 0 := by
      intro hr0
      have hsub : M *ᵥ v - G_θ *ᵥ (G_pinv *ᵥ (M *ᵥ v)) = 0 := by
        have h1 : P *ᵥ (M *ᵥ v) = M *ᵥ v - G_θ *ᵥ (G_pinv *ᵥ (M *ᵥ v)) := by
          dsimp only [P]
          rw [sub_mulVec, one_mulVec, ← mulVec_mulVec]
        exact h1.symm.trans hr0
      exact hv (G_pinv *ᵥ (M *ᵥ v)) (sub_eq_zero.mp hsub).symm
    have hGr : G_θ *ᵥ r = 0 := by
      have hGP : G_θ * P = 0 := by
        dsimp only [P]
        rw [Matrix.mul_sub, Matrix.mul_one, hcomm, ← Matrix.mul_assoc, hpinv.apa, sub_self]
      change G_θ *ᵥ (P *ᵥ (M *ᵥ v)) = 0
      rw [mulVec_mulVec, hGP, zero_mulVec]
    have hP_sym : Pᵀ = P := by
      dsimp only [P]
      rw [Matrix.transpose_sub, Matrix.transpose_one, hpinv.sym_aa]
    have hP_idem : P * P = P := by
      dsimp only [P]
      have hsq : (G_θ * G_pinv) * (G_θ * G_pinv) = G_θ * G_pinv := by
        rw [← Matrix.mul_assoc, hpinv.apa]
      rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
        Matrix.mul_one, hsq]
      abel
    have hrM : r ⬝ᵥ (M *ᵥ v) = r ⬝ᵥ r := by
      calc r ⬝ᵥ (M *ᵥ v)
          = (P *ᵥ (M *ᵥ v)) ⬝ᵥ (M *ᵥ v) := rfl
        _ = ((P * P) *ᵥ (M *ᵥ v)) ⬝ᵥ (M *ᵥ v) := by rw [hP_idem]
        _ = (Pᵀ *ᵥ r) ⬝ᵥ (M *ᵥ v) := by rw [hP_sym, ← mulVec_mulVec]
        _ = (r ᵥ* P) ⬝ᵥ (M *ᵥ v) := by rw [← mulVec_transpose]
        _ = r ⬝ᵥ r := by rw [← dotProduct_mulVec]
    have hrr_pos : 0 < r ⬝ᵥ r := by
      have hnn : 0 ≤ r ⬝ᵥ r := Finset.sum_nonneg fun i _ => mul_self_nonneg (r i)
      rcases eq_or_lt_of_le hnn with h0 | hpos
      · exfalso
        apply hr_ne
        funext i
        have hi : r i * r i = 0 := by
          have hsum := Finset.sum_eq_zero_iff_of_nonneg (s := Finset.univ)
            (f := fun k : Fin p => r k * r k) (fun k _ => mul_self_nonneg (r k))
          exact hsum.mp h0.symm i (Finset.mem_univ i)
        exact mul_self_eq_zero.mp hi
      · exact hpos
    let t : ℝ := -(v ⬝ᵥ (G_x' *ᵥ v) + 1) / (2 * (r ⬝ᵥ r))
    refine ⟨Sum.elim (t • r) v, ?_⟩
    rw [jointBlock_quadForm, mulVec_smul, hGr, smul_zero, dotProduct_zero, zero_add,
      smul_dotProduct, smul_eq_mul, hrM]
    have hden : 2 * (r ⬝ᵥ r) ≠ 0 := by linarith
    have hval : 2 * (t * (r ⬝ᵥ r)) + v ⬝ᵥ (G_x' *ᵥ v) = -1 := by
      dsimp only [t]
      field_simp [hden]
      ring
    linarith
  have hiff : IsPSD (jointBlockMatrix G_θ M G_x) ↔
      ((∀ v : Fin d → ℝ, ∃ w : Fin p → ℝ, G_θ *ᵥ w = M *ᵥ v) ∧
        IsPSD (generalizedSchurComplement G_pinv M G_x)) := by
    constructor
    · intro hB_psd
      have hrange_ex : ∀ v : Fin d → ℝ, ∃ w : Fin p → ℝ, G_θ *ᵥ w = M *ᵥ v := by
        by_contra hnot
        obtain ⟨z, hz⟩ := hleak hnot G_x
        linarith [hB_psd z]
      have hrange : ∀ v : Fin d → ℝ, G_θ *ᵥ (G_pinv *ᵥ (M *ᵥ v)) = M *ᵥ v := by
        intro v
        obtain ⟨w, hw⟩ := hrange_ex v
        rw [← hw, mulVec_mulVec, mulVec_mulVec, hpinv.apa]
      refine ⟨hrange_ex, fun v => ?_⟩
      let u : Fin p → ℝ := -(G_pinv *ᵥ (M *ᵥ v))
      have hq := jointBlock_completion_of_square G_θ G_pinv M G_x hGθ_sym hrange u v
      have hu0 : u + G_pinv *ᵥ (M *ᵥ v) = 0 := neg_add_cancel _
      rw [hu0, mulVec_zero, dotProduct_zero, zero_add] at hq
      linarith [hB_psd (Sum.elim u v)]
    · rintro ⟨hrange_ex, hS_psd⟩ z
      have hrange : ∀ v : Fin d → ℝ, G_θ *ᵥ (G_pinv *ᵥ (M *ᵥ v)) = M *ᵥ v := by
        intro v
        obtain ⟨w, hw⟩ := hrange_ex v
        rw [← hw, mulVec_mulVec, mulVec_mulVec, hpinv.apa]
      let u : Fin p → ℝ := z ∘ Sum.inl
      let v : Fin d → ℝ := z ∘ Sum.inr
      have hz : z = Sum.elim u v := by
        funext x
        cases x <;> rfl
      rw [hz, jointBlock_completion_of_square G_θ G_pinv M G_x hGθ_sym hrange u v]
      exact add_nonneg (hGθ_psd _) (hS_psd v)
  exact ⟨hiff, hleak⟩

/-! ## Section 2: Theorem 2.2 (Poincaré–Cross-Hessian Inequality & Double Suppression) -/

/-- **Theorem 2.2 (Poincaré–Cross-Hessian Inequality and Double Suppression)**:
For a class distribution `p` with positive spectral gap `λ₁ > 0` acting coordinatewise on
the parameter gradient `g` via its Cross-Hessian `M = D_x g`:
1. `Var_p(g) ≤ λ₁⁻¹ * E_p[‖M‖_F²]`.
2. Over a mini-batch of size `m > 0` with pairwise-orthogonal noise fluctuations `a` bounded
   in empirical mean-squared norm by `Var_p(g)`, data-space coherence (`λ₁^{-1/2}`) and
   sample averaging (`m^{-1/2}`) act multiplicatively:
   `‖m⁻¹ ∑ a_r‖² ≤ (λ₁ * m)⁻¹ * E_p[‖M‖_F²]` and
   `‖m⁻¹ ∑ a_r‖ ≤ (√λ₁ * √m)⁻¹ * √(E_p[‖M‖_F²])`. -/
theorem theorem_2_2_poincare_cross_hessian_double_suppression
    {n m P d : ℕ} {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (p : Fin n → ℝ) (_hp_nn : ∀ i : Fin n, 0 ≤ p i)
    {lam1 : ℝ} (hlam1 : 0 < lam1)
    (g : Fin n → EuclideanSpace ℝ (Fin P))
    (M : Fin n → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc : ∀ r : Fin P,
      lam1 * (∑ i : Fin n, p i * (g i r - expect p (fun k => g k r)) ^ 2) ≤
        expect p (fun i => ∑ j : Fin d, M i r j ^ 2))
    (hm : 0 < m)
    (a : Fin m → F)
    (horth_a : ∀ r s : Fin m, r ≠ s → inner ℝ (a r) (a s) = 0)
    (hvar_a : (m : ℝ)⁻¹ * (∑ r : Fin m, ‖a r‖ ^ 2) ≤ vecVar p g) :
    vecVar p g ≤ lam1⁻¹ * expect p (fun i => frobNormSq (M i)) ∧
    ‖(m : ℝ)⁻¹ • ∑ r : Fin m, a r‖ ^ 2 ≤
      (lam1 * (m : ℝ))⁻¹ * expect p (fun i => frobNormSq (M i)) ∧
    ‖(m : ℝ)⁻¹ • ∑ r : Fin m, a r‖ ≤
      (Real.sqrt lam1 * Real.sqrt (m : ℝ))⁻¹ *
        Real.sqrt (expect p (fun i => frobNormSq (M i))) :=
  poincare_cross_hessian_double_suppression p hlam1 g M hpoinc hm a horth_a hvar_a

/-! ## Section 3: Proposition 2.3 (Gauss–Newton Upper Bound and Implied `J_x` Growth) -/

private lemma dotProduct_self_nonneg {k : ℕ} (v : Fin k → ℝ) : 0 ≤ v ⬝ᵥ v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

private lemma cauchy_schwarz_dot {k : ℕ} (a b : Fin k → ℝ) :
    |a ⬝ᵥ b| ≤ Real.sqrt (a ⬝ᵥ a) * Real.sqrt (b ⬝ᵥ b) := by
  have hsq : (a ⬝ᵥ b) ^ 2 ≤ (a ⬝ᵥ a) * (b ⬝ᵥ b) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b
    simpa only [dotProduct, sq] using h
  have hrhs_nn : 0 ≤ Real.sqrt (a ⬝ᵥ a) * Real.sqrt (b ⬝ᵥ b) :=
    mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have hsq' : (a ⬝ᵥ b) ^ 2 ≤ (Real.sqrt (a ⬝ᵥ a) * Real.sqrt (b ⬝ᵥ b)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (dotProduct_self_nonneg a), Real.sq_sqrt (dotProduct_self_nonneg b)]
    exact hsq
  exact abs_le.mpr (abs_le_of_sq_le_sq' hsq' hrhs_nn)

private lemma transpose_gram_op_bound {c p : ℕ}
    (A : Matrix (Fin c) (Fin p) ℝ) {lam : ℝ} (hlam : 0 ≤ lam)
    (hA : ∀ u : Fin p → ℝ, (A *ᵥ u) ⬝ᵥ (A *ᵥ u) ≤ lam * (u ⬝ᵥ u))
    (y : Fin c → ℝ) :
    (Aᵀ *ᵥ y) ⬝ᵥ (Aᵀ *ᵥ y) ≤ lam * (y ⬝ᵥ y) := by
  let u : Fin p → ℝ := Aᵀ *ᵥ y
  have hu_eq : u ⬝ᵥ u = y ⬝ᵥ (A *ᵥ u) := by
    change (Aᵀ *ᵥ y) ⬝ᵥ u = y ⬝ᵥ (A *ᵥ u)
    rw [mulVec_transpose, ← dotProduct_mulVec]
  have hcs : u ⬝ᵥ u ≤ Real.sqrt (y ⬝ᵥ y) * Real.sqrt ((A *ᵥ u) ⬝ᵥ (A *ᵥ u)) := by
    rw [hu_eq]
    exact (le_abs_self _).trans (cauchy_schwarz_dot y (A *ᵥ u))
  have hAu : Real.sqrt ((A *ᵥ u) ⬝ᵥ (A *ᵥ u)) ≤ Real.sqrt lam * Real.sqrt (u ⬝ᵥ u) := by
    calc Real.sqrt ((A *ᵥ u) ⬝ᵥ (A *ᵥ u))
        ≤ Real.sqrt (lam * (u ⬝ᵥ u)) := Real.sqrt_le_sqrt (hA u)
      _ = Real.sqrt lam * Real.sqrt (u ⬝ᵥ u) := Real.sqrt_mul hlam _
  have h1 : Real.sqrt (u ⬝ᵥ u) * Real.sqrt (u ⬝ᵥ u) ≤
      (Real.sqrt lam * Real.sqrt (y ⬝ᵥ y)) * Real.sqrt (u ⬝ᵥ u) := by
    have hmul := mul_le_mul_of_nonneg_left hAu (Real.sqrt_nonneg (y ⬝ᵥ y))
    have hsq_u : Real.sqrt (u ⬝ᵥ u) * Real.sqrt (u ⬝ᵥ u) = u ⬝ᵥ u :=
      Real.mul_self_sqrt (dotProduct_self_nonneg u)
    linarith
  by_cases hu0 : Real.sqrt (u ⬝ᵥ u) = 0
  · have hu_zero : u ⬝ᵥ u = 0 := by
      have := congrArg (fun x => x * x) hu0
      simpa [Real.mul_self_sqrt (dotProduct_self_nonneg u)] using this
    rw [hu_zero]
    exact mul_nonneg hlam (dotProduct_self_nonneg y)
  · have hu_pos : 0 < Real.sqrt (u ⬝ᵥ u) :=
      lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hu0)
    have hroot : Real.sqrt (u ⬝ᵥ u) ≤ Real.sqrt lam * Real.sqrt (y ⬝ᵥ y) :=
      le_of_mul_le_mul_right h1 hu_pos
    have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hroot 2
    rw [Real.sq_sqrt (dotProduct_self_nonneg u), mul_pow,
      Real.sq_sqrt hlam, Real.sq_sqrt (dotProduct_self_nonneg y)] at hsq
    exact hsq

/-- **Proposition 2.3 (Gauss–Newton Upper Bound and Implied `J_x` Growth)**:
With `A_θ = H_z^{1/2} J_θ`, `A_x = H_z^{1/2} J_x`, `H_GN = A_θᵀ A_θ`, `M_GN = A_θᵀ A_x`,
and full Cross-Hessian `M = M_GN + R_θx`:
1. **Spectral upper bound**: if `H_GN ⪯ (2 / η) I` and `‖A_x‖₂ ≤ opAx`, then for all unit
   vectors `u, w`, `|uᵀ M_GN w| ≤ √(2 / η) * opAx` and
   `|uᵀ M w| ≤ √(2 / η) * opAx + opR` (whenever `‖R_θx‖₂ ≤ opR`).
2. **Frobenius upper bound**: `‖M_GN‖_F² ≤ (2 / η) * ‖A_x‖_F²` and
   `‖M_GN‖_F ≤ √(2 / η) * ‖A_x‖_F`.
3. **EoS rail implied `J_x` / residual growth**: for any unit singular-value witness
   `(u₁, w₁)` with `σ₁ ≤ |u₁ᵀ M w₁|`, we have `(σ₁ - opR) / √(2 / η) ≤ opAx`;
   consequently, if `σ₁` grows strictly above `√(2 / η) * opAx₀ + opR₀` while `λ_max(H_GN)`
   remains capped at `2 / η`, then necessarily `opAx₀ < opAx ∨ opR₀ < opR`. -/
theorem proposition_2_3_gauss_newton_upper_bound_and_Jx_growth
    {c p d : ℕ}
    (A_θ : Matrix (Fin c) (Fin p) ℝ)
    (A_x : Matrix (Fin c) (Fin d) ℝ)
    (R_θx : Matrix (Fin p) (Fin d) ℝ)
    {η opAx opR : ℝ} (hη : 0 < η) (hopAx : 0 ≤ opAx)
    (hEoS : ∀ u : Fin p → ℝ, u ⬝ᵥ ((A_θᵀ * A_θ) *ᵥ u) ≤ (2 / η) * (u ⬝ᵥ u))
    (hAx : ∀ w : Fin d → ℝ, (A_x *ᵥ w) ⬝ᵥ (A_x *ᵥ w) ≤ opAx ^ 2 * (w ⬝ᵥ w))
    (hR : ∀ (u : Fin p → ℝ) (w : Fin d → ℝ),
      u ⬝ᵥ u = 1 → w ⬝ᵥ w = 1 → |u ⬝ᵥ (R_θx *ᵥ w)| ≤ opR) :
    (∀ (u : Fin p → ℝ) (w : Fin d → ℝ), u ⬝ᵥ u = 1 → w ⬝ᵥ w = 1 →
      |u ⬝ᵥ ((A_θᵀ * A_x) *ᵥ w)| ≤ Real.sqrt (2 / η) * opAx ∧
      |u ⬝ᵥ ((A_θᵀ * A_x + R_θx) *ᵥ w)| ≤ Real.sqrt (2 / η) * opAx + opR) ∧
    (frobNormSq (A_θᵀ * A_x) ≤ (2 / η) * frobNormSq A_x ∧
      Real.sqrt (frobNormSq (A_θᵀ * A_x)) ≤ Real.sqrt (2 / η) * Real.sqrt (frobNormSq A_x)) ∧
    (∀ {σ₁ : ℝ} (u₁ : Fin p → ℝ) (w₁ : Fin d → ℝ),
      u₁ ⬝ᵥ u₁ = 1 → w₁ ⬝ᵥ w₁ = 1 →
      σ₁ ≤ |u₁ ⬝ᵥ ((A_θᵀ * A_x + R_θx) *ᵥ w₁)| →
      (σ₁ - opR) / Real.sqrt (2 / η) ≤ opAx ∧
      ∀ {opAx₀ opR₀ : ℝ}, Real.sqrt (2 / η) * opAx₀ + opR₀ < σ₁ →
        opAx₀ < opAx ∨ opR₀ < opR) := by
  have h2η_pos : 0 < 2 / η := div_pos (by norm_num) hη
  have hsqrt_pos : 0 < Real.sqrt (2 / η) := Real.sqrt_pos.mpr h2η_pos
  have hAθ_norm : ∀ u : Fin p → ℝ, (A_θ *ᵥ u) ⬝ᵥ (A_θ *ᵥ u) ≤ (2 / η) * (u ⬝ᵥ u) := by
    intro u
    have heq : (A_θ *ᵥ u) ⬝ᵥ (A_θ *ᵥ u) = u ⬝ᵥ ((A_θᵀ * A_θ) *ᵥ u) := by
      calc (A_θ *ᵥ u) ⬝ᵥ (A_θ *ᵥ u)
          = (u ᵥ* A_θᵀ) ⬝ᵥ (A_θ *ᵥ u) := by rw [← mulVec_transpose, Matrix.transpose_transpose]
        _ = u ⬝ᵥ (A_θᵀ *ᵥ (A_θ *ᵥ u)) := (dotProduct_mulVec u A_θᵀ (A_θ *ᵥ u)).symm
        _ = u ⬝ᵥ ((A_θᵀ * A_θ) *ᵥ u) := by rw [mulVec_mulVec]
    rw [heq]
    exact hEoS u
  have hspec : ∀ (u : Fin p → ℝ) (w : Fin d → ℝ), u ⬝ᵥ u = 1 → w ⬝ᵥ w = 1 →
      |u ⬝ᵥ ((A_θᵀ * A_x) *ᵥ w)| ≤ Real.sqrt (2 / η) * opAx ∧
      |u ⬝ᵥ ((A_θᵀ * A_x + R_θx) *ᵥ w)| ≤ Real.sqrt (2 / η) * opAx + opR := by
    intro u w hu hw
    have hgn_eq : u ⬝ᵥ ((A_θᵀ * A_x) *ᵥ w) = (A_θ *ᵥ u) ⬝ᵥ (A_x *ᵥ w) := by
      calc u ⬝ᵥ ((A_θᵀ * A_x) *ᵥ w)
          = u ⬝ᵥ (A_θᵀ *ᵥ (A_x *ᵥ w)) := by rw [mulVec_mulVec]
        _ = (u ᵥ* A_θᵀ) ⬝ᵥ (A_x *ᵥ w) := dotProduct_mulVec u A_θᵀ (A_x *ᵥ w)
        _ = (A_θ *ᵥ u) ⬝ᵥ (A_x *ᵥ w) := by rw [← mulVec_transpose, Matrix.transpose_transpose]
    have h1 : Real.sqrt ((A_θ *ᵥ u) ⬝ᵥ (A_θ *ᵥ u)) ≤ Real.sqrt (2 / η) := by
      have hle := hAθ_norm u
      rw [hu, mul_one] at hle
      exact Real.sqrt_le_sqrt hle
    have h2 : Real.sqrt ((A_x *ᵥ w) ⬝ᵥ (A_x *ᵥ w)) ≤ opAx := by
      have hle := hAx w
      rw [hw, mul_one] at hle
      calc Real.sqrt ((A_x *ᵥ w) ⬝ᵥ (A_x *ᵥ w))
          ≤ Real.sqrt (opAx ^ 2) := Real.sqrt_le_sqrt hle
        _ = opAx := Real.sqrt_sq hopAx
    have hgn : |u ⬝ᵥ ((A_θᵀ * A_x) *ᵥ w)| ≤ Real.sqrt (2 / η) * opAx := by
      rw [hgn_eq]
      exact (cauchy_schwarz_dot (A_θ *ᵥ u) (A_x *ᵥ w)).trans
        (mul_le_mul h1 h2 (Real.sqrt_nonneg _) hsqrt_pos.le)
    have htot : |u ⬝ᵥ ((A_θᵀ * A_x + R_θx) *ᵥ w)| ≤ Real.sqrt (2 / η) * opAx + opR := by
      rw [add_mulVec, dotProduct_add]
      exact (abs_add_le _ _).trans (add_le_add hgn (hR u w hu hw))
    exact ⟨hgn, htot⟩
  have hfrob_sq : frobNormSq (A_θᵀ * A_x) ≤ (2 / η) * frobNormSq A_x := by
    unfold frobNormSq
    rw [Finset.sum_comm]
    calc ∑ j : Fin d, ∑ r : Fin p, (A_θᵀ * A_x) r j ^ 2
        ≤ ∑ j : Fin d, (2 / η) * ∑ k : Fin c, A_x k j ^ 2 := by
          refine Finset.sum_le_sum fun j _ => ?_
          let y : Fin c → ℝ := fun k => A_x k j
          have hlhs : ∑ r : Fin p, (A_θᵀ * A_x) r j ^ 2 = (A_θᵀ *ᵥ y) ⬝ᵥ (A_θᵀ *ᵥ y) := by
            unfold dotProduct
            refine Finset.sum_congr rfl fun r _ => ?_
            have hcol : (A_θᵀ * A_x) r j = (A_θᵀ *ᵥ y) r := by
              simp only [Matrix.mul_apply, mulVec, dotProduct, y]
            rw [hcol, sq]
          have hrhs : ∑ k : Fin c, A_x k j ^ 2 = y ⬝ᵥ y := by
            unfold dotProduct
            refine Finset.sum_congr rfl fun k _ => by simp only [y, sq]
          rw [hlhs, hrhs]
          exact transpose_gram_op_bound A_θ h2η_pos.le hAθ_norm y
      _ = (2 / η) * ∑ j : Fin d, ∑ k : Fin c, A_x k j ^ 2 := (Finset.mul_sum _ _ _).symm
      _ = (2 / η) * ∑ k : Fin c, ∑ j : Fin d, A_x k j ^ 2 := by rw [Finset.sum_comm]
  have hfrob : Real.sqrt (frobNormSq (A_θᵀ * A_x)) ≤
      Real.sqrt (2 / η) * Real.sqrt (frobNormSq A_x) := by
    calc Real.sqrt (frobNormSq (A_θᵀ * A_x))
        ≤ Real.sqrt ((2 / η) * frobNormSq A_x) := Real.sqrt_le_sqrt hfrob_sq
      _ = Real.sqrt (2 / η) * Real.sqrt (frobNormSq A_x) := Real.sqrt_mul h2η_pos.le _
  refine ⟨hspec, ⟨hfrob_sq, hfrob⟩, ?_⟩
  intro σ₁ u₁ w₁ hu₁ hw₁ hσ₁
  have htot := (hspec u₁ w₁ hu₁ hw₁).2
  have hbound : σ₁ ≤ Real.sqrt (2 / η) * opAx + opR := hσ₁.trans htot
  refine ⟨(div_le_iff₀ hsqrt_pos).mpr (by linarith), ?_⟩
  intro opAx₀ opR₀ hgrow
  by_contra hnot
  push Not at hnot
  rcases hnot with ⟨hAx_le, hR_le⟩
  have hmul : Real.sqrt (2 / η) * opAx ≤ Real.sqrt (2 / η) * opAx₀ :=
    mul_le_mul_of_nonneg_left hAx_le hsqrt_pos.le
  linarith

end
end

end Paper.Ch2
