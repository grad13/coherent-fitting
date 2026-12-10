module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Constructions.Pi
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Tactic

/-!
# Chapter 4.1 — Graph Laplacian, Normalized Dirichlet Energy & Discrete Reversible Poincaré (Sections 1–2B)
-/

namespace Paper.Ch4

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Graph Laplacian and Normalized Dirichlet Energy (`0 ≤ E_hat(Y) ≤ 2`) -/

/-- Vertex degree `d_i = ∑_j W_{ij}` of an affinity matrix `W`. -/
def graphDegree {N : ℕ} (W : Matrix (Fin N) (Fin N) ℝ) (i : Fin N) : ℝ :=
  ∑ j : Fin N, W i j

/-- Diagonal degree matrix `D_U = diag(W_U 1)`. -/
def graphDegreeMatrix {N : ℕ} (W : Matrix (Fin N) (Fin N) ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.diagonal (graphDegree W)

/-- Unnormalized graph Laplacian `L_U = D_U - W_U`. -/
def graphLaplacian {N : ℕ} (W : Matrix (Fin N) (Fin N) ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  graphDegreeMatrix W - W

/-- Scale-free normalized Dirichlet energy `E_hat_U(Y) = tr(Yᵀ L_U Y) / tr(Yᵀ D_U Y)`. -/
def normalizedDirichletEnergy {N C : ℕ}
    (W : Matrix (Fin N) (Fin N) ℝ) (Y : Matrix (Fin N) (Fin C) ℝ) : ℝ :=
  Matrix.trace (Yᵀ * graphLaplacian W * Y) / Matrix.trace (Yᵀ * graphDegreeMatrix W * Y)

private lemma trace_degree_eq {N C : ℕ}
    (W : Matrix (Fin N) (Fin N) ℝ) (Y : Matrix (Fin N) (Fin C) ℝ) :
    Matrix.trace (Yᵀ * graphDegreeMatrix W * Y) =
      ∑ c : Fin C, ∑ i : Fin N, ∑ j : Fin N, W i j * Y i c ^ 2 := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply,
    graphDegreeMatrix, Matrix.diagonal_apply, graphDegree]
  refine Finset.sum_congr rfl fun c _ => ?_
  refine Finset.sum_congr rfl fun i _ => ?_
  have hinner : (∑ k : Fin N, Y k c * (if k = i then ∑ j : Fin N, W k j else 0)) =
      Y i c * ∑ j : Fin N, W i j := by
    have hpt : ∀ k : Fin N,
        Y k c * (if k = i then ∑ j : Fin N, W k j else 0) =
          if k = i then Y i c * ∑ j : Fin N, W i j else 0 := fun k => by
      split_ifs with h
      · subst h; rfl
      · simp
    simp only [hpt, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [hinner, Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => by ring

private lemma trace_laplacian_eq {N C : ℕ}
    (W : Matrix (Fin N) (Fin N) ℝ) (hW_sym : Wᵀ = W) (Y : Matrix (Fin N) (Fin C) ℝ) :
    Matrix.trace (Yᵀ * graphLaplacian W * Y) =
      (1 / 2 : ℝ) * ∑ c : Fin C, ∑ i : Fin N, ∑ j : Fin N, W i j * (Y i c - Y j c) ^ 2 := by
  have hsub : Matrix.trace (Yᵀ * graphLaplacian W * Y) =
      Matrix.trace (Yᵀ * graphDegreeMatrix W * Y) - Matrix.trace (Yᵀ * W * Y) := by
    unfold graphLaplacian
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.trace_sub]
  rw [hsub, trace_degree_eq]
  have hW_tr : Matrix.trace (Yᵀ * W * Y) =
      ∑ c : Fin C, ∑ i : Fin N, ∑ j : Fin N, W i j * (Y i c * Y j c) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
    refine Finset.sum_congr rfl fun c _ => ?_
    calc ∑ j : Fin N, (∑ i : Fin N, Y i c * W i j) * Y j c
        = ∑ j : Fin N, ∑ i : Fin N, W i j * (Y i c * Y j c) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ i : Fin N, ∑ j : Fin N, W i j * (Y i c * Y j c) := Finset.sum_comm
  rw [hW_tr, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  have hsym_sq : ∑ i : Fin N, ∑ j : Fin N, W i j * Y j c ^ 2 =
      ∑ i : Fin N, ∑ j : Fin N, W i j * Y i c ^ 2 := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have hji : W j i = W i j := by
      have := congrFun (congrFun hW_sym i) j
      simpa [Matrix.transpose_apply] using this
    rw [hji]
  have hexp : ∑ i : Fin N, ∑ j : Fin N, W i j * (Y i c - Y j c) ^ 2 =
      (∑ i : Fin N, ∑ j : Fin N, W i j * Y i c ^ 2) -
        2 * (∑ i : Fin N, ∑ j : Fin N, W i j * (Y i c * Y j c)) +
        (∑ i : Fin N, ∑ j : Fin N, W i j * Y j c ^ 2) := by
    have hpt : ∀ i j : Fin N,
        W i j * (Y i c - Y j c) ^ 2 =
          W i j * Y i c ^ 2 - 2 * (W i j * (Y i c * Y j c)) + W i j * Y j c ^ 2 := fun i j => by
      ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp, hsym_sq]
  ring

/-- **Normalized Dirichlet Energy Bounds (Chapter 4, Section 1.1)**:
For any symmetric non-negative affinity matrix `W` and label matrix `Y`,
`0 ≤ tr(Yᵀ L_U Y) ≤ 2 * tr(Yᵀ D_U Y)`, hence `0 ≤ E_hat_U(Y) ≤ 2` whenever `tr(Yᵀ D_U Y) > 0`. -/
theorem normalizedDirichletEnergy_bounds {N C : ℕ}
    (W : Matrix (Fin N) (Fin N) ℝ) (hW_sym : Wᵀ = W) (hW_nn : ∀ i j, 0 ≤ W i j)
    (Y : Matrix (Fin N) (Fin C) ℝ) :
    0 ≤ Matrix.trace (Yᵀ * graphLaplacian W * Y) ∧
      Matrix.trace (Yᵀ * graphLaplacian W * Y) ≤ 2 * Matrix.trace (Yᵀ * graphDegreeMatrix W * Y) ∧
      (0 < Matrix.trace (Yᵀ * graphDegreeMatrix W * Y) →
        0 ≤ normalizedDirichletEnergy W Y ∧ normalizedDirichletEnergy W Y ≤ 2) := by
  have hnn : 0 ≤ Matrix.trace (Yᵀ * graphLaplacian W * Y) := by
    rw [trace_laplacian_eq W hW_sym Y]
    exact mul_nonneg (by norm_num)
      (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ =>
        mul_nonneg (hW_nn i j) (sq_nonneg _))
  have hle : Matrix.trace (Yᵀ * graphLaplacian W * Y) ≤
      2 * Matrix.trace (Yᵀ * graphDegreeMatrix W * Y) := by
    rw [trace_laplacian_eq W hW_sym Y, trace_degree_eq]
    have hsym_sq : ∀ c : Fin C,
        ∑ i : Fin N, ∑ j : Fin N, W i j * Y j c ^ 2 =
          ∑ i : Fin N, ∑ j : Fin N, W i j * Y i c ^ 2 := fun c => by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hji : W j i = W i j := by
        have := congrFun (congrFun hW_sym i) j
        simpa [Matrix.transpose_apply] using this
      rw [hji]
    have hsum_le : ∑ c : Fin C, ∑ i : Fin N, ∑ j : Fin N, W i j * (Y i c - Y j c) ^ 2 ≤
        4 * ∑ c : Fin C, ∑ i : Fin N, ∑ j : Fin N, W i j * Y i c ^ 2 := by
      have h4 : 4 * ∑ c : Fin C, ∑ i : Fin N, ∑ j : Fin N, W i j * Y i c ^ 2 =
          ∑ c : Fin C, ∑ i : Fin N, ∑ j : Fin N, W i j * (2 * (Y i c ^ 2 + Y j c ^ 2)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun c _ => ?_
        have h2 : ∑ i : Fin N, ∑ j : Fin N, W i j * (2 * (Y i c ^ 2 + Y j c ^ 2)) =
            2 * (∑ i : Fin N, ∑ j : Fin N, W i j * Y i c ^ 2) +
              2 * (∑ i : Fin N, ∑ j : Fin N, W i j * Y j c ^ 2) := by
          have hpt : ∀ i j : Fin N,
              W i j * (2 * (Y i c ^ 2 + Y j c ^ 2)) =
                2 * (W i j * Y i c ^ 2) + 2 * (W i j * Y j c ^ 2) := fun i j => by ring
          simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
        rw [h2, hsym_sq c]
        ring
      rw [h4]
      refine Finset.sum_le_sum fun c _ => Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
      refine mul_le_mul_of_nonneg_left ?_ (hW_nn i j)
      nlinarith [sq_nonneg (Y i c + Y j c)]
    linarith
  refine ⟨hnn, hle, fun hpos => ?_⟩
  unfold normalizedDirichletEnergy
  exact ⟨div_nonneg hnn hpos.le, (div_le_iff₀ hpos).mpr hle⟩

/-! ## Section 2: Theorem 4.1 (Poincaré–Cross-Hessian Inequality) -/

/-- **Theorem 4.1 (Poincaré–Cross-Hessian Inequality)**:
If a connected valley with measure `p` has positive Neumann Poincaré spectral gap `λ₁ > 0`
acting coordinatewise on the per-example gradient `g` via its Cross-Hessian `M = D_x g`, then
`Var_p(g) ≤ λ₁⁻¹ * E_p[‖M‖_F²]`. -/
theorem theorem_4_1_poincare_cross_hessian {n P d : ℕ}
    (p : Fin n → ℝ) {lam1 : ℝ} (hlam1 : 0 < lam1)
    (g : Fin n → EuclideanSpace ℝ (Fin P))
    (M : Fin n → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc : ∀ r : Fin P,
      lam1 * (∑ i : Fin n, p i * (g i r - expect p (fun k => g k r)) ^ 2) ≤
        expect p (fun i => ∑ j : Fin d, M i r j ^ 2)) :
    vecVar p g ≤ lam1⁻¹ * expect p (fun i => frobNormSq (M i)) :=
  poincare_cross_hessian p hlam1 g M hpoinc

/-! ### Section 2B: Fréchet Cross-Hessian Chain Rule, Gauss–Newton Range Inclusion, Reversible Weighted Laplacian Vector Poincaré Inequality, and Continuum Witten Laplacian -/

/-- **Calculus Cross-Hessian Chain-Rule Factorization (`crossHessian_chain_rule_factorization`)**:
For a differentiable logit map `f : E_X → E_Θ → E_Z` and loss `φ : E_Z → ℝ` with logit gradient
`g_z` and logit Hessian `H_z` at `f(x₀, θ₀)`:
1. The per-example parameter loss `θ ↦ φ(f(x, θ))` has Fréchet gradient
   `g_θ(x) = J_θ*(x) (g_z(f(x, θ₀)))` at `θ₀`.
2. The Cross-Hessian `M = D_x g_θ(x₀) : E_X →L[ℝ] E_Θ` decomposes exactly into the Gauss–Newton
   factor `M_GN = J_θ*(x₀) ∘ H_z ∘ J_x` plus the second-order residual
   `R_res(δx) = (DJ_θ*(δx))(g_z(f(x₀, θ₀)))`.
3. Both at an interpolated point (`g_z(f(x₀, θ₀)) = 0`) and on locally affine/piecewise-linear
   regions where `DJ_θ* = 0`, the residual vanishes (`R_res = 0`) and `D_x g_θ(x₀) = J_θ* ∘ H_z ∘ J_x`. -/
theorem crossHessian_chain_rule_factorization
    {E_X E_Θ E_Z : Type*}
    [NormedAddCommGroup E_X] [NormedSpace ℝ E_X]
    [NormedAddCommGroup E_Θ] [InnerProductSpace ℝ E_Θ]
    [NormedAddCommGroup E_Z] [InnerProductSpace ℝ E_Z]
    (f : E_X → E_Θ → E_Z) (φ : E_Z → ℝ) (g_z : E_Z → E_Z)
    (H_z : E_Z →L[ℝ] E_Z)
    (J_θ : E_X → (E_Θ →L[ℝ] E_Z))
    (J_θ_adj : E_X → (E_Z →L[ℝ] E_Θ))
    (J_x : E_X →L[ℝ] E_Z)
    (DJ_θ_adj : E_X →L[ℝ] (E_Z →L[ℝ] E_Θ))
    (x₀ : E_X) (θ₀ : E_Θ)
    (hφ : ∀ z, HasFDerivAt φ (innerSL ℝ (g_z z)) z)
    (hHz : HasFDerivAt g_z H_z (f x₀ θ₀))
    (hf_θ : ∀ x, HasFDerivAt (f x) (J_θ x) θ₀)
    (hadj : ∀ x u w, inner ℝ (J_θ x u) w = inner ℝ u (J_θ_adj x w))
    (hf_x : HasFDerivAt (fun x => f x θ₀) J_x x₀)
    (hDJ : HasFDerivAt J_θ_adj DJ_θ_adj x₀) :
    let g_θ : E_X → E_Θ := fun x => J_θ_adj x (g_z (f x θ₀))
    let M_GN : E_X →L[ℝ] E_Θ := (J_θ_adj x₀).comp (H_z.comp J_x)
    let R_res : E_X →L[ℝ] E_Θ :=
      (ContinuousLinearMap.apply ℝ E_Θ (g_z (f x₀ θ₀))).comp DJ_θ_adj
    (∀ x, HasFDerivAt (fun θ => φ (f x θ)) (innerSL ℝ (g_θ x)) θ₀) ∧
    HasFDerivAt g_θ (M_GN + R_res) x₀ ∧
    (g_z (f x₀ θ₀) = 0 → R_res = 0 ∧ HasFDerivAt g_θ M_GN x₀) ∧
    (DJ_θ_adj = 0 → R_res = 0 ∧ HasFDerivAt g_θ M_GN x₀) := by
  intro g_θ M_GN R_res
  have hgrad : ∀ x, HasFDerivAt (fun θ => φ (f x θ)) (innerSL ℝ (g_θ x)) θ₀ := fun x => by
    refine ((hφ (f x θ₀)).comp θ₀ (hf_θ x)).congr_fderiv ?_
    ext u
    simp only [ContinuousLinearMap.comp_apply, innerSL_apply_apply, g_θ]
    rw [real_inner_comm (J_θ x u) (g_z (f x θ₀)), hadj x u (g_z (f x θ₀)),
      real_inner_comm (J_θ_adj x (g_z (f x θ₀))) u]
  let Bil : (E_Z →L[ℝ] E_Θ) →L[ℝ] (E_Z →L[ℝ] E_Θ) :=
    ContinuousLinearMap.id ℝ (E_Z →L[ℝ] E_Θ)
  have hgz_x : HasFDerivAt (fun x => g_z (f x θ₀)) (H_z.comp J_x) x₀ :=
    hHz.comp x₀ hf_x
  have hM : HasFDerivAt g_θ (M_GN + R_res) x₀ := by
    refine (Bil.hasFDerivAt_of_bilinear hDJ hgz_x).congr_fderiv ?_
    ext dx; rfl
  refine ⟨hgrad, hM, ?_, ?_⟩
  · intro hzero
    have hR0 : R_res = 0 := by
      ext dx; simp [R_res, hzero]
    exact ⟨hR0, by simpa [hR0] using hM⟩
  · intro hDJ0
    have hR0 : R_res = 0 := by
      ext dx; simp [R_res, hDJ0]
    exact ⟨hR0, by simpa [hR0] using hM⟩

/-- **Algebraic Gauss–Newton Range and Kernel Inclusion (`crossHessian_range_le_gaussNewton`)**:
For any parameter Jacobian `J_θ`, input Jacobian `J_x`, and symmetric positive semidefinite logit
Hessian `H_z = H_sqrtᵀ * H_sqrt` (including symmetric square root `H_sqrtᵀ = H_sqrt` where
`H_z = H_sqrt * H_sqrt`), the Gauss–Newton Cross-Hessian `M_GN = J_θᵀ * H_z * J_x` and Gauss–Newton
parameter curvature `G_θ = J_θᵀ * H_z * J_θ` satisfy `ker(G_θ) ⊆ ker(M_GNᵀ)` and
`ran(M_GN) ⊆ ran(G_θ)`. -/
theorem crossHessian_range_le_gaussNewton
    {C P d : ℕ}
    (J_θ : Matrix (Fin C) (Fin P) ℝ)
    (J_x : Matrix (Fin C) (Fin d) ℝ)
    (H_z H_sqrt : Matrix (Fin C) (Fin C) ℝ)
    (hHz : H_z = H_sqrtᵀ * H_sqrt) :
    let M_GN : Matrix (Fin P) (Fin d) ℝ := J_θᵀ * H_z * J_x
    let G_θ : Matrix (Fin P) (Fin P) ℝ := J_θᵀ * H_z * J_θ
    (∀ u : Fin P → ℝ, G_θ *ᵥ u = 0 → M_GNᵀ *ᵥ u = 0) ∧
    (∀ v : Fin d → ℝ, ∃ w : Fin P → ℝ, G_θ *ᵥ w = M_GN *ᵥ v) := by
  intro M_GN G_θ
  let A : Matrix (Fin C) (Fin P) ℝ := H_sqrt * J_θ
  let B : Matrix (Fin C) (Fin d) ℝ := H_sqrt * J_x
  have hG_eq : G_θ = Aᵀ * A := by
    dsimp only [G_θ, A]
    rw [hHz, Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  have hM_eq : M_GN = Aᵀ * B := by
    dsimp only [M_GN, A, B]
    rw [hHz, Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  have hkerA : ∀ u : Fin P → ℝ, (Aᵀ * A) *ᵥ u = 0 → A *ᵥ u = 0 := fun u hu => by
    have hdot : (A *ᵥ u) ⬝ᵥ (A *ᵥ u) = 0 := by
      calc (A *ᵥ u) ⬝ᵥ (A *ᵥ u)
          = (u ᵥ* Aᵀ) ⬝ᵥ (A *ᵥ u) := by rw [← mulVec_transpose, Matrix.transpose_transpose]
        _ = u ⬝ᵥ (Aᵀ *ᵥ (A *ᵥ u)) := (dotProduct_mulVec u Aᵀ (A *ᵥ u)).symm
        _ = u ⬝ᵥ ((Aᵀ * A) *ᵥ u) := by rw [mulVec_mulVec]
        _ = 0 := by rw [hu, dotProduct_zero]
    funext c
    have hsum := Finset.sum_eq_zero_iff_of_nonneg (s := Finset.univ)
      (f := fun k : Fin C => (A *ᵥ u) k * (A *ᵥ u) k) (fun k _ => mul_self_nonneg _)
    exact mul_self_eq_zero.mp (hsum.mp hdot c (Finset.mem_univ c))
  refine ⟨?_, ?_⟩
  · intro u hu
    rw [hG_eq] at hu
    have hAu := hkerA u hu
    rw [hM_eq, Matrix.transpose_mul, Matrix.transpose_transpose, ← mulVec_mulVec, hAu, mulVec_zero]
  · intro v
    let Ep := EuclideanSpace ℝ (Fin P)
    let toEp : (Fin P → ℝ) →ₗ[ℝ] Ep := (WithLp.linearEquiv 2 ℝ (Fin P → ℝ)).symm.toLinearMap
    let ofEp : Ep →ₗ[ℝ] (Fin P → ℝ) := (WithLp.linearEquiv 2 ℝ (Fin P → ℝ)).toLinearMap
    let T : Ep →ₗ[ℝ] Ep :=
      { toFun := fun u => toEp ((Aᵀ * A) *ᵥ ofEp u)
        map_add' := fun u₁ u₂ => by simp [mulVec_add]
        map_smul' := fun c u => by simp [mulVec_smul] }
    let R : Submodule ℝ Ep := LinearMap.range T
    let y : Ep := toEp ((Aᵀ * B) *ᵥ v)
    let py : Ep := R.starProjection y
    let r : Ep := y - py
    have hinner_eq : ∀ p q : Ep, inner ℝ p q = ofEp p ⬝ᵥ ofEp q := fun p q => by
      rw [PiLp.inner_apply]
      unfold dotProduct
      refine Finset.sum_congr rfl fun i _ => mul_comm _ _
    have hTr_orth : inner ℝ (T r) r = 0 := by
      have h1 := R.starProjection_inner_eq_zero y (T r) ⟨r, rfl⟩
      rwa [real_inner_comm] at h1
    have hAr0 : A *ᵥ ofEp r = 0 := by
      have hdot0 : ofEp r ⬝ᵥ ((Aᵀ * A) *ᵥ ofEp r) = 0 := by
        have h1 : inner ℝ (T r) r = ((Aᵀ * A) *ᵥ ofEp r) ⬝ᵥ ofEp r := hinner_eq (T r) r
        rw [dotProduct_comm] at h1
        exact h1.symm.trans hTr_orth
      have hAA : (A *ᵥ ofEp r) ⬝ᵥ (A *ᵥ ofEp r) = 0 := by
        calc (A *ᵥ ofEp r) ⬝ᵥ (A *ᵥ ofEp r)
            = (ofEp r ᵥ* Aᵀ) ⬝ᵥ (A *ᵥ ofEp r) := by
                rw [← mulVec_transpose, Matrix.transpose_transpose]
          _ = ofEp r ⬝ᵥ (Aᵀ *ᵥ (A *ᵥ ofEp r)) := (dotProduct_mulVec _ Aᵀ _).symm
          _ = ofEp r ⬝ᵥ ((Aᵀ * A) *ᵥ ofEp r) := by rw [mulVec_mulVec]
          _ = 0 := hdot0
      funext c
      have hsum := Finset.sum_eq_zero_iff_of_nonneg (s := Finset.univ)
        (f := fun k : Fin C => (A *ᵥ ofEp r) k * (A *ᵥ ofEp r) k) (fun k _ => mul_self_nonneg _)
      exact mul_self_eq_zero.mp (hsum.mp hAA c (Finset.mem_univ c))
    have hyr0 : inner ℝ y r = 0 := by
      rw [hinner_eq]
      change ((Aᵀ * B) *ᵥ v) ⬝ᵥ ofEp r = 0
      calc ((Aᵀ * B) *ᵥ v) ⬝ᵥ ofEp r
          = ofEp r ⬝ᵥ (Aᵀ *ᵥ (B *ᵥ v)) := by rw [dotProduct_comm, mulVec_mulVec]
        _ = (ofEp r ᵥ* Aᵀ) ⬝ᵥ (B *ᵥ v) := dotProduct_mulVec (ofEp r) Aᵀ (B *ᵥ v)
        _ = (A *ᵥ ofEp r) ⬝ᵥ (B *ᵥ v) := by rw [← mulVec_transpose, Matrix.transpose_transpose]
        _ = 0 := by rw [hAr0, zero_dotProduct]
    have hpyr0 : inner ℝ py r = 0 := by
      have h1 := R.starProjection_inner_eq_zero y py (R.starProjection_apply_mem y)
      rwa [real_inner_comm] at h1
    have hr_norm0 : ‖r‖ ^ 2 = 0 := by
      rw [← real_inner_self_eq_norm_sq]
      change inner ℝ (y - py) r = 0
      rw [inner_sub_left, hyr0, hpyr0, sub_zero]
    have hr0 : r = 0 := norm_eq_zero.mp (sq_eq_zero_iff.mp hr_norm0)
    have hy_mem : y ∈ R := by
      have hy_eq : y = py := sub_eq_zero.mp hr0
      rw [hy_eq]
      exact R.starProjection_apply_mem y
    obtain ⟨w, hw⟩ := hy_mem
    refine ⟨ofEp w, ?_⟩
    rw [hG_eq, hM_eq]
    exact congrArg ofEp hw

/-- Weighted `L²(p)` scalar inner product `⟨u, v⟩_{L²(p)} = ∑_i p_i u_i v_i`. -/
def l2Inner {n : ℕ} (p : Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, p i * u i * v i

/-- Weighted `L²(p)` squared norm `‖u‖_{L²(p)}² = ∑_i p_i u_i²`. -/
def l2NormSq {n : ℕ} (p : Fin n → ℝ) (u : Fin n → ℝ) : ℝ :=
  l2Inner p u u

/-- Scalar pairwise Dirichlet energy `(1/2) ∑_{i, j} W_{ij} (u_i - u_j)²`. -/
def weightedDirichletForm {n : ℕ} (W : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, W i j * (u i - u j) ^ 2

/-- Vector-valued pairwise Dirichlet energy `(1/2) ∑_{i, j} W_{ij} ‖g_i - g_j‖²`. -/
def weightedVecDirichlet {E : Type*} [NormedAddCommGroup E] {n : ℕ}
    (W : Matrix (Fin n) (Fin n) ℝ) (g : Fin n → E) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, W i j * ‖g i - g j‖ ^ 2

/-- Reversible weighted Markov / discrete Witten Laplacian
`(ℒ_U u)_i = p_i⁻¹ * ∑_j W_{ij} (u_i - u_j)` as an `ℝ`-linear operator. -/
def reversibleLaplacianLin {n : ℕ} (p : Fin n → ℝ) (W : Matrix (Fin n) (Fin n) ℝ) :
    (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun u i := (p i)⁻¹ * ∑ j : Fin n, W i j * (u i - u j)
  map_add' u v := by
    ext i
    simp only [Pi.add_apply]
    rw [← mul_add, ← Finset.sum_add_distrib]
    refine congrArg ((p i)⁻¹ * ·) (Finset.sum_congr rfl fun j _ => by ring)
  map_smul' c u := by
    ext i
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring

/-- **Discrete Integration-by-Parts & `L²(p)` Symmetry of the Reversible Weighted Laplacian**:
For any symmetric affinity matrix `W` (`Wᵀ = W`) and strictly positive measure `p` (`p_i > 0`):
1. `ℒ_U 1 = 0` (annihilation of constants).
2. `⟨u, ℒ_U v⟩_{L²(p)} = (1/2) ∑_{i, j} W_{ij} (u_i - u_j)(v_i - v_j)`.
3. `⟨u, ℒ_U v⟩_{L²(p)} = ⟨ℒ_U u, v⟩_{L²(p)}` (`L²(p)` self-adjointness).
4. `⟨u, ℒ_U u⟩_{L²(p)} = (1/2) ∑_{i, j} W_{ij} (u_i - u_j)² = weightedDirichletForm W u`. -/
theorem reversibleLaplacian_dirichlet_identity {n : ℕ}
    (p : Fin n → ℝ) (hp : ∀ i, 0 < p i)
    (W : Matrix (Fin n) (Fin n) ℝ) (hW_sym : Wᵀ = W) :
    let ℒ_U := reversibleLaplacianLin p W
    ℒ_U (fun _ => 1) = 0 ∧
    (∀ u v : Fin n → ℝ,
      l2Inner p u (ℒ_U v) =
        (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, W i j * (u i - u j) * (v i - v j)) ∧
    (∀ u v : Fin n → ℝ, l2Inner p u (ℒ_U v) = l2Inner p (ℒ_U u) v) ∧
    (∀ u : Fin n → ℝ, l2Inner p u (ℒ_U u) = weightedDirichletForm W u) := by
  intro ℒ_U
  have hconst : ℒ_U (fun _ => 1) = 0 := by
    ext i; simp [ℒ_U, reversibleLaplacianLin]
  have hibp : ∀ u v : Fin n → ℝ,
      l2Inner p u (ℒ_U v) =
        (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, W i j * (u i - u j) * (v i - v j) := by
    intro u v
    have hcancel : l2Inner p u (ℒ_U v) =
        ∑ i : Fin n, ∑ j : Fin n, W i j * u i * (v i - v j) := by
      unfold l2Inner
      refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [ℒ_U, reversibleLaplacianLin, LinearMap.coe_mk, AddHom.coe_mk]
      have hpi : p i ≠ 0 := (hp i).ne'
      calc p i * u i * ((p i)⁻¹ * ∑ j : Fin n, W i j * (v i - v j))
          = (p i * (p i)⁻¹) * (u i * ∑ j : Fin n, W i j * (v i - v j)) := by ring
        _ = u i * ∑ j : Fin n, W i j * (v i - v j) := by rw [mul_inv_cancel₀ hpi, one_mul]
        _ = ∑ j : Fin n, W i j * u i * (v i - v j) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
    have hswap : (∑ i : Fin n, ∑ j : Fin n, W i j * u i * (v i - v j)) =
        ∑ i : Fin n, ∑ j : Fin n, W i j * (-u j) * (v i - v j) := by
      conv_lhs => rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hji : W j i = W i j := by
        have := congrFun (congrFun hW_sym i) j
        simpa [Matrix.transpose_apply] using this
      rw [hji]; ring
    rw [hcancel]
    have h2 : 2 * (∑ i : Fin n, ∑ j : Fin n, W i j * u i * (v i - v j)) =
        ∑ i : Fin n, ∑ j : Fin n, W i j * (u i - u j) * (v i - v j) := by
      calc 2 * (∑ i : Fin n, ∑ j : Fin n, W i j * u i * (v i - v j))
          = (∑ i : Fin n, ∑ j : Fin n, W i j * u i * (v i - v j)) +
              (∑ i : Fin n, ∑ j : Fin n, W i j * (-u j) * (v i - v j)) := by
              rw [← hswap]; ring
        _ = ∑ i : Fin n, ∑ j : Fin n, W i j * (u i - u j) * (v i - v j) := by
              simp_rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    linarith
  have hsym : ∀ u v : Fin n → ℝ, l2Inner p u (ℒ_U v) = l2Inner p (ℒ_U u) v := fun u v => by
    have hcomm : l2Inner p (ℒ_U u) v = l2Inner p v (ℒ_U u) := by
      unfold l2Inner
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hcomm, hibp u v, hibp v u]
    refine congrArg ((1 / 2 : ℝ) * ·)
      (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring)
  have hquad : ∀ u : Fin n → ℝ, l2Inner p u (ℒ_U u) = weightedDirichletForm W u := fun u => by
    rw [hibp u u]
    unfold weightedDirichletForm
    refine congrArg ((1 / 2 : ℝ) * ·)
      (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring)
  exact ⟨hconst, hibp, hsym, hquad⟩

/-- Distributional regularity hypothesis on `(p, ℒ_U)`: positive scalar Poincaré spectral gap `λ₁`
on the mean-zero scalar subspace `{v | E_p[v] = 0}`. -/
def MeanZeroSpectralGap {n : ℕ}
    (p : Fin n → ℝ) (ℒ_U : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (lam1 : ℝ) : Prop :=
  ∀ v : Fin n → ℝ, expect p v = 0 → lam1 * l2NormSq p v ≤ l2Inner p v (ℒ_U v)

/-- **Theorem 4.1A (Weighted-Laplacian Vector Poincaré Inequality via Coordinate Centering)**:
For any probability measure `p` (`∑_i p_i = 1`), any `L²(p)`-symmetric linear Laplacian operator
`ℒ_U` annihilating constants (`ℒ_U 1 = 0`), and any positive scalar spectral gap `λ₁ > 0` on the
mean-zero subspace (`MeanZeroSpectralGap p ℒ_U λ₁`), subtracting the
coordinate mean `ḡ_r = E_p[g_r]` proves:
1. `E_p[g_r - ḡ_r] = 0` and `⟨g_r - ḡ_r, ℒ_U(g_r - ḡ_r)⟩_{L²(p)} = ⟨g_r, ℒ_U g_r⟩_{L²(p)}`,
2. `λ₁ * Var_p(g) ≤ ∑_r ⟨g_r, ℒ_U g_r⟩_{L²(p)}` and
   `Var_p(g) ≤ λ₁⁻¹ * ∑_r ⟨g_r, ℒ_U g_r⟩_{L²(p)}`. -/
theorem theorem_4_1_laplacian_poincare_vector
    {n P : ℕ} (p : Fin n → ℝ) (hp_sum : ∑ i : Fin n, p i = 1)
    (ℒ_U : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
    (hL_const : ℒ_U (fun _ => 1) = 0)
    (hL_sym : ∀ u v : Fin n → ℝ, l2Inner p u (ℒ_U v) = l2Inner p (ℒ_U u) v)
    {lam1 : ℝ} (hlam1 : 0 < lam1)
    (hgap : MeanZeroSpectralGap p ℒ_U lam1)
    (g : Fin n → EuclideanSpace ℝ (Fin P)) :
    (∀ r : Fin P,
      let gr : Fin n → ℝ := fun i => g i r
      let vr : Fin n → ℝ := fun i => gr i - expect p gr
      expect p vr = 0 ∧ l2Inner p vr (ℒ_U vr) = l2Inner p gr (ℒ_U gr)) ∧
    lam1 * vecVar p g ≤ ∑ r : Fin P, l2Inner p (fun i => g i r) (ℒ_U (fun i => g i r)) ∧
    vecVar p g ≤ lam1⁻¹ * ∑ r : Fin P, l2Inner p (fun i => g i r) (ℒ_U (fun i => g i r)) := by
  have hcenter : ∀ r : Fin P,
      let gr : Fin n → ℝ := fun i => g i r
      let vr : Fin n → ℝ := fun i => gr i - expect p gr
      expect p vr = 0 ∧ l2Inner p vr (ℒ_U vr) = l2Inner p gr (ℒ_U gr) := fun r => by
    intro gr vr
    let c : ℝ := expect p gr
    let one : Fin n → ℝ := fun _ => 1
    have hmean0 : expect p vr = 0 := by
      unfold expect
      have hpt : ∀ i : Fin n, p i * vr i = p i * gr i - p i * c := fun i => by
        dsimp only [vr, c]; ring
      simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
      unfold c expect; ring
    have hvr_eq : vr = gr - c • one := by
      ext i; simp [vr, gr, c, one]
    have hL_vr : ℒ_U vr = ℒ_U gr := by
      rw [hvr_eq, map_sub, map_smul, hL_const, smul_zero, sub_zero]
    have hone_orth : l2Inner p one (ℒ_U gr) = 0 := by
      rw [hL_sym one gr, hL_const]
      simp [l2Inner]
    have hquad_eq : l2Inner p vr (ℒ_U vr) = l2Inner p gr (ℒ_U gr) := by
      rw [hL_vr]
      have hsub_in : l2Inner p vr (ℒ_U gr) =
          l2Inner p gr (ℒ_U gr) - c * l2Inner p one (ℒ_U gr) := by
        unfold l2Inner
        have hpt : ∀ i : Fin n,
            p i * vr i * (ℒ_U gr) i =
              p i * gr i * (ℒ_U gr) i - c * (p i * one i * (ℒ_U gr) i) := fun i => by
          dsimp only [vr, c, one]; ring
        simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [hsub_in, hone_orth, mul_zero, sub_zero]
    exact ⟨hmean0, hquad_eq⟩
  have hmul : lam1 * vecVar p g ≤
      ∑ r : Fin P, l2Inner p (fun i => g i r) (ℒ_U (fun i => g i r)) := by
    rw [vecVar_eq_sum_coord, Finset.mul_sum]
    refine Finset.sum_le_sum fun r _ => ?_
    obtain ⟨hm0, hq⟩ := hcenter r
    have hpoinc := hgap (fun i => g i r - expect p (fun k => g k r)) hm0
    have hl2 : l2NormSq p (fun i => g i r - expect p (fun k => g k r)) =
        ∑ i : Fin n, p i * (g i r - expect p (fun k => g k r)) ^ 2 := by
      unfold l2NormSq l2Inner
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [← hl2, ← hq]
    exact hpoinc
  have hdiv : vecVar p g ≤
      lam1⁻¹ * ∑ r : Fin P, l2Inner p (fun i => g i r) (ℒ_U (fun i => g i r)) := by
    rw [inv_mul_eq_div, le_div_iff₀ hlam1]
    linarith
  exact ⟨hcenter, hmul, hdiv⟩

/-- **Theorem 4.1B (Fréchet Cross-Hessian Variance Bound via Mean-Value Theorem)**:
Given a differentiable per-example gradient `g : E_X → EuclideanSpace ℝ (Fin P)` whose actual
Fréchet derivative Cross-Hessian `M = D_x g : E_X → (E_X →L[ℝ] EuclideanSpace ℝ (Fin P))` satisfies
`‖M(z)‖ ≤ M_max` along active segments `[x_i, x_j]` (`W_{ij} > 0`), Mathlib's convex mean-value
theorem and `theorem_4_1_laplacian_poincare_vector` yield:
1. `‖g(x_i) - g(x_j)‖ ≤ M_max * ‖x_i - x_j‖` on every active edge,
2. `E_W(g ∘ x) ≤ M_max² * E_W(x)`,
3. `Var_p(g ∘ x) ≤ λ₁⁻¹ * E_W(g ∘ x) ≤ (M_max² / λ₁) * E_W(x)`. -/
theorem theorem_4_1_frechet_cross_hessian_variance_bound
    {E_X : Type*} [NormedAddCommGroup E_X] [NormedSpace ℝ E_X]
    {n P : ℕ}
    (p : Fin n → ℝ) (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i : Fin n, p i = 1)
    (W : Matrix (Fin n) (Fin n) ℝ) (hW_sym : Wᵀ = W) (hW_nn : ∀ i j, 0 ≤ W i j)
    {lam1 M_max : ℝ} (hlam1 : 0 < lam1) (_hM_nn : 0 ≤ M_max)
    (hgap : MeanZeroSpectralGap p (reversibleLaplacianLin p W) lam1)
    (g : E_X → EuclideanSpace ℝ (Fin P))
    (M : E_X → (E_X →L[ℝ] EuclideanSpace ℝ (Fin P)))
    (x : Fin n → E_X)
    (hderiv : ∀ i j, 0 < W i j →
      ∀ z ∈ segment ℝ (x i) (x j), HasFDerivWithinAt g (M z) (segment ℝ (x i) (x j)) z)
    (hbd : ∀ i j, 0 < W i j →
      ∀ z ∈ segment ℝ (x i) (x j), ‖M z‖ ≤ M_max) :
    (∀ i j, 0 < W i j → ‖g (x i) - g (x j)‖ ≤ M_max * ‖x i - x j‖) ∧
    weightedVecDirichlet W (g ∘ x) ≤ M_max ^ 2 * weightedVecDirichlet W x ∧
    vecVar p (g ∘ x) ≤ lam1⁻¹ * weightedVecDirichlet W (g ∘ x) ∧
    vecVar p (g ∘ x) ≤ (M_max ^ 2 / lam1) * weightedVecDirichlet W x := by
  have hedge : ∀ i j, 0 < W i j → ‖g (x i) - g (x j)‖ ≤ M_max * ‖x i - x j‖ := by
    intro i j hWij
    have hmvt := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le
      (hderiv i j hWij) (hbd i j hWij) (convex_segment (x i) (x j))
      (left_mem_segment ℝ (x i) (x j)) (right_mem_segment ℝ (x i) (x j))
    simpa [norm_sub_rev] using hmvt
  have hdir_le : weightedVecDirichlet W (g ∘ x) ≤ M_max ^ 2 * weightedVecDirichlet W x := by
    unfold weightedVecDirichlet
    have hsum : ∑ i : Fin n, ∑ j : Fin n, W i j * ‖g (x i) - g (x j)‖ ^ 2 ≤
        M_max ^ 2 * ∑ i : Fin n, ∑ j : Fin n, W i j * ‖x i - x j‖ ^ 2 := by
      simp_rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
      rcases eq_or_lt_of_le (hW_nn i j) with hw0 | hw_pos
      · simp [← hw0]
      · have hsq : ‖g (x i) - g (x j)‖ ^ 2 ≤ (M_max * ‖x i - x j‖) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) (hedge i j hw_pos) 2
        calc W i j * ‖g (x i) - g (x j)‖ ^ 2
            ≤ W i j * (M_max * ‖x i - x j‖) ^ 2 := mul_le_mul_of_nonneg_left hsq hw_pos.le
          _ = M_max ^ 2 * (W i j * ‖x i - x j‖ ^ 2) := by ring
    dsimp only [Function.comp_apply]
    linarith
  obtain ⟨hconst, _, hsym, hquad⟩ := reversibleLaplacian_dirichlet_identity p hp_pos W hW_sym
  obtain ⟨_, _, hvar_sum⟩ := theorem_4_1_laplacian_poincare_vector p hp_sum
    (reversibleLaplacianLin p W) hconst hsym hlam1 hgap (g ∘ x)
  have hsum_dir :
      (∑ r : Fin P, l2Inner p (fun i => g (x i) r)
        (reversibleLaplacianLin p W (fun i => g (x i) r))) =
      weightedVecDirichlet W (g ∘ x) := by
    simp_rw [hquad]
    unfold weightedDirichletForm weightedVecDirichlet
    rw [← Finset.mul_sum]
    refine congrArg ((1 / 2 : ℝ) * ·) ?_
    calc ∑ r : Fin P, ∑ i : Fin n, ∑ j : Fin n, W i j * (g (x i) r - g (x j) r) ^ 2
        = ∑ i : Fin n, ∑ r : Fin P, ∑ j : Fin n, W i j * (g (x i) r - g (x j) r) ^ 2 :=
            Finset.sum_comm
      _ = ∑ i : Fin n, ∑ j : Fin n, ∑ r : Fin P, W i j * (g (x i) r - g (x j) r) ^ 2 :=
            Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = ∑ i : Fin n, ∑ j : Fin n, W i j * ‖g (x i) - g (x j)‖ ^ 2 := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [← Finset.mul_sum, euclid_normSq_eq_sum_sq]
            rfl
  dsimp only [Function.comp_apply] at hvar_sum
  rw [hsum_dir] at hvar_sum
  have hfinal : vecVar p (g ∘ x) ≤ (M_max ^ 2 / lam1) * weightedVecDirichlet W x := by
    calc vecVar p (g ∘ x)
        ≤ lam1⁻¹ * weightedVecDirichlet W (g ∘ x) := hvar_sum
      _ ≤ lam1⁻¹ * (M_max ^ 2 * weightedVecDirichlet W x) :=
          mul_le_mul_of_nonneg_left hdir_le (inv_nonneg.mpr hlam1.le)
      _ = (M_max ^ 2 / lam1) * weightedVecDirichlet W x := by
          rw [div_eq_mul_inv]; ring
  exact ⟨hedge, hdir_le, hvar_sum, hfinal⟩

end
end

end Paper.Ch4
