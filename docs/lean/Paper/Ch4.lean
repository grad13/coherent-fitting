module

public import Paper.Shared
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# Chapter 4 — Data-Space Geometry: Weighted Data Laplacian, Label Bundling, and Kron Reduction

Standalone Lean 4 formalisation of the exact Chapter 4 statements:
1. `normalizedDirichletEnergy_bounds`: `0 ≤ E_hat_U(Y) ≤ 2` for symmetric non-negative `W_U`.
2. `theorem_4_1_poincare_cross_hessian`: Poincaré–Cross-Hessian inequality
   `Var_p(g) ≤ λ₁⁻¹ * E_p[‖M‖_F²]`.
3. `theorem_4_2_kron_pythagorean_and_double_suppression`:
   (a) Exact Schur-complement / Kron reduction (`L_eff = L_ΓΓ - L_ΓI L_II⁻¹ L_IΓ`) and
       harmonic-lift (`f_I* = -L_II⁻¹ L_IΓ f_Γ`) Dirichlet-energy Pythagorean split:
       `E_{L_fine}(f_Γ, f_I* + δf_I) = E_{L_eff}(f_Γ) + E_{L_II}(δf_I)`.
   (b) Orthogonal coarse-vs.-fine gradient decomposition (`g = g_coarse + g_fine`,
       `⟨g_coarse, g_fine⟩ = 0`) and double suppression by `(λ_in * m_k)⁻¹`
       (and `λ_in^{-1/2} m_k^{-1/2}` in norm).
-/

namespace Paper.Ch4

open Matrix Paper.Shared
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

/-! ## Section 3: Theorem 4.2 (Kron Pythagorean Split & Coarse-vs.-Fine Double Suppression) -/

/-- Block Dirichlet energy `E_{L_fine}(f_Γ, f_I) = f_Γᵀ L_ΓΓ f_Γ + 2 f_Γᵀ L_ΓI f_I + f_Iᵀ L_II f_I`. -/
def blockDirichletEnergy {b m : ℕ}
    (L_ΓΓ : Matrix (Fin b) (Fin b) ℝ)
    (L_ΓI : Matrix (Fin b) (Fin m) ℝ)
    (L_II : Matrix (Fin m) (Fin m) ℝ)
    (f_Γ : Fin b → ℝ) (f_I : Fin m → ℝ) : ℝ :=
  f_Γ ⬝ᵥ (L_ΓΓ *ᵥ f_Γ) + 2 * (f_Γ ⬝ᵥ (L_ΓI *ᵥ f_I)) + f_I ⬝ᵥ (L_II *ᵥ f_I)

/-- Kron-reduced effective Laplacian (Schur complement) `L_eff = L_ΓΓ - L_ΓI L_II⁻¹ L_ΓIᵀ`. -/
def kronEffectiveLaplacian {b m : ℕ}
    (L_ΓΓ : Matrix (Fin b) (Fin b) ℝ)
    (L_ΓI : Matrix (Fin b) (Fin m) ℝ)
    (L_II_inv : Matrix (Fin m) (Fin m) ℝ) : Matrix (Fin b) (Fin b) ℝ :=
  L_ΓΓ - L_ΓI * L_II_inv * L_ΓIᵀ

/-- Energy-minimizing harmonic lift `f_I* = -L_II⁻¹ L_ΓIᵀ f_Γ`. -/
def harmonicLift {b m : ℕ}
    (L_ΓI : Matrix (Fin b) (Fin m) ℝ)
    (L_II_inv : Matrix (Fin m) (Fin m) ℝ)
    (f_Γ : Fin b → ℝ) : Fin m → ℝ :=
  -(L_II_inv *ᵥ (L_ΓIᵀ *ᵥ f_Γ))

private lemma kron_pythagorean_split {b m : ℕ}
    (L_ΓΓ : Matrix (Fin b) (Fin b) ℝ)
    (L_ΓI : Matrix (Fin b) (Fin m) ℝ)
    (L_II L_II_inv : Matrix (Fin m) (Fin m) ℝ)
    (hL_II_sym : L_IIᵀ = L_II)
    (h_mul : L_II * L_II_inv = 1)
    (f_Γ : Fin b → ℝ) (δf_I : Fin m → ℝ) :
    blockDirichletEnergy L_ΓΓ L_ΓI L_II f_Γ (harmonicLift L_ΓI L_II_inv f_Γ + δf_I) =
      f_Γ ⬝ᵥ (kronEffectiveLaplacian L_ΓΓ L_ΓI L_II_inv *ᵥ f_Γ) +
        δf_I ⬝ᵥ (L_II *ᵥ δf_I) := by
  let w : Fin m → ℝ := L_ΓIᵀ *ᵥ f_Γ
  let f_star : Fin m → ℝ := harmonicLift L_ΓI L_II_inv f_Γ
  have hL_star : L_II *ᵥ f_star = -w := by
    change L_II *ᵥ (-(L_II_inv *ᵥ w)) = -w
    rw [mulVec_neg, mulVec_mulVec, h_mul, one_mulVec]
  have hdot_w : ∀ v : Fin m → ℝ, v ⬝ᵥ w = f_Γ ⬝ᵥ (L_ΓI *ᵥ v) := fun v => by
    rw [dotProduct_comm]
    change (L_ΓIᵀ *ᵥ f_Γ) ⬝ᵥ v = f_Γ ⬝ᵥ (L_ΓI *ᵥ v)
    rw [mulVec_transpose, ← dotProduct_mulVec]
  have hdot_star_w : -(f_star ⬝ᵥ w) = f_Γ ⬝ᵥ ((L_ΓI * L_II_inv * L_ΓIᵀ) *ᵥ f_Γ) := by
    change -((-(L_II_inv *ᵥ w)) ⬝ᵥ w) = _
    rw [neg_dotProduct, neg_neg, hdot_w]
    simp only [w, mulVec_mulVec, Matrix.mul_assoc]
  have hcross : δf_I ⬝ᵥ (L_II *ᵥ f_star) = f_star ⬝ᵥ (L_II *ᵥ δf_I) := by
    calc δf_I ⬝ᵥ (L_II *ᵥ f_star)
        = (L_II *ᵥ f_star) ⬝ᵥ δf_I := dotProduct_comm _ _
      _ = (L_IIᵀ *ᵥ f_star) ⬝ᵥ δf_I := by rw [hL_II_sym]
      _ = (f_star ᵥ* L_II) ⬝ᵥ δf_I := by rw [← mulVec_transpose]
      _ = f_star ⬝ᵥ (L_II *ᵥ δf_I) := by rw [← dotProduct_mulVec]
  have hI_quad : (f_star + δf_I) ⬝ᵥ (L_II *ᵥ (f_star + δf_I)) =
      -(f_star ⬝ᵥ w) - 2 * (f_Γ ⬝ᵥ (L_ΓI *ᵥ δf_I)) + δf_I ⬝ᵥ (L_II *ᵥ δf_I) := by
    rw [mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, ← hcross, hL_star,
      dotProduct_neg, dotProduct_neg, hdot_w δf_I]
    ring
  have hΓI_term : f_Γ ⬝ᵥ (L_ΓI *ᵥ (f_star + δf_I)) =
      f_star ⬝ᵥ w + f_Γ ⬝ᵥ (L_ΓI *ᵥ δf_I) := by
    rw [mulVec_add, dotProduct_add, ← hdot_w f_star]
  have h_eff : f_Γ ⬝ᵥ (kronEffectiveLaplacian L_ΓΓ L_ΓI L_II_inv *ᵥ f_Γ) =
      f_Γ ⬝ᵥ (L_ΓΓ *ᵥ f_Γ) + f_star ⬝ᵥ w := by
    unfold kronEffectiveLaplacian
    rw [sub_mulVec, dotProduct_sub, ← hdot_star_w]
    ring
  unfold blockDirichletEnergy
  change f_Γ ⬝ᵥ (L_ΓΓ *ᵥ f_Γ) + 2 * (f_Γ ⬝ᵥ (L_ΓI *ᵥ (f_star + δf_I))) +
      (f_star + δf_I) ⬝ᵥ (L_II *ᵥ (f_star + δf_I)) =
    f_Γ ⬝ᵥ (kronEffectiveLaplacian L_ΓΓ L_ΓI L_II_inv *ᵥ f_Γ) + δf_I ⬝ᵥ (L_II *ᵥ δf_I)
  rw [hΓI_term, hI_quad, h_eff]
  ring

/-- **Theorem 4.2 (Harmonic-Lift Pythagorean Split & Multiscale Double Suppression)**:
1. **Exact Schur-complement / Kron Pythagorean split**: for `L_eff = L_ΓΓ - L_ΓI L_II⁻¹ L_ΓIᵀ`
   and harmonic lift `f_I* = -L_II⁻¹ L_ΓIᵀ f_Γ`,
   `E_{L_fine}(f_Γ, f_I* + δf_I) = E_{L_eff}(f_Γ) + E_{L_II}(δf_I)`.
2. **Orthogonal coarse-vs.-fine decomposition & double suppression**:
   `g = g_coarse + g_fine` with `⟨g_coarse, g_fine⟩ = 0` and Pythagorean norm split;
   and for any `m_k` pairwise-orthogonal fine fluctuations `a` inside a block with intra-block
   Poincaré gap `λ_in > 0` and Cross-Hessian `M_b`, their mini-batch average is doubly suppressed
   by `(λ_in * m_k)⁻¹` in squared norm (and `(√λ_in * √m_k)⁻¹` in norm). -/
theorem theorem_4_2_kron_pythagorean_and_double_suppression
    {b m K m_k P d : ℕ} {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (L_ΓΓ : Matrix (Fin b) (Fin b) ℝ)
    (L_ΓI : Matrix (Fin b) (Fin m) ℝ)
    (L_II L_II_inv : Matrix (Fin m) (Fin m) ℝ)
    (hL_II_sym : L_IIᵀ = L_II)
    (h_mul : L_II * L_II_inv = 1)
    (f_Γ : Fin b → ℝ) (δf_I : Fin m → ℝ)
    (hm_k : 0 < m_k) (g : Fin K × Fin m_k → EuclideanSpace ℝ (Fin P))
    {lam_in : ℝ} (hlam_in : 0 < lam_in)
    (g_b : Fin m_k → EuclideanSpace ℝ (Fin P))
    (M_b : Fin m_k → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc_b : ∀ r : Fin P,
      lam_in * (∑ i : Fin m_k, (m_k : ℝ)⁻¹ *
          (g_b i r - expect (fun _ => (m_k : ℝ)⁻¹) (fun k => g_b k r)) ^ 2) ≤
        expect (fun _ => (m_k : ℝ)⁻¹) (fun i => ∑ j : Fin d, M_b i r j ^ 2))
    (a : Fin m_k → F)
    (horth_a : ∀ r s : Fin m_k, r ≠ s → inner ℝ (a r) (a s) = 0)
    (hvar_a : (m_k : ℝ)⁻¹ * (∑ r : Fin m_k, ‖a r‖ ^ 2) ≤
      vecVar (fun _ => (m_k : ℝ)⁻¹) g_b) :
    blockDirichletEnergy L_ΓΓ L_ΓI L_II f_Γ (harmonicLift L_ΓI L_II_inv f_Γ + δf_I) =
      f_Γ ⬝ᵥ (kronEffectiveLaplacian L_ΓΓ L_ΓI L_II_inv *ᵥ f_Γ) +
        δf_I ⬝ᵥ (L_II *ᵥ δf_I) ∧
    (∀ p, g p = coarseGrad g p + fineGrad g p) ∧
    (∑ p : Fin K × Fin m_k, inner ℝ (coarseGrad g p) (fineGrad g p)) = 0 ∧
    (∑ p : Fin K × Fin m_k, ‖g p‖ ^ 2) =
      (∑ p : Fin K × Fin m_k, ‖coarseGrad g p‖ ^ 2) +
        (∑ p : Fin K × Fin m_k, ‖fineGrad g p‖ ^ 2) ∧
    ‖(m_k : ℝ)⁻¹ • ∑ r : Fin m_k, a r‖ ^ 2 ≤
      (lam_in * (m_k : ℝ))⁻¹ * expect (fun _ => (m_k : ℝ)⁻¹) (fun i => frobNormSq (M_b i)) ∧
    ‖(m_k : ℝ)⁻¹ • ∑ r : Fin m_k, a r‖ ≤
      (Real.sqrt lam_in * Real.sqrt (m_k : ℝ))⁻¹ *
        Real.sqrt (expect (fun _ => (m_k : ℝ)⁻¹) (fun i => frobNormSq (M_b i))) := by
  have h1 := kron_pythagorean_split L_ΓΓ L_ΓI L_II L_II_inv hL_II_sym h_mul f_Γ δf_I
  obtain ⟨h2a, h2b, h2c⟩ := coarse_fine_orthogonal hm_k g
  obtain ⟨_, hsq, hnorm⟩ := poincare_cross_hessian_double_suppression
    (fun _ : Fin m_k => (m_k : ℝ)⁻¹) hlam_in g_b M_b hpoinc_b hm_k a horth_a hvar_a
  exact ⟨h1, h2a, h2b, h2c, hsq, hnorm⟩

end
end

end Paper.Ch4
