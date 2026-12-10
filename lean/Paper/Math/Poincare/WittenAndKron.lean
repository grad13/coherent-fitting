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
public import Paper.Math.Poincare.GraphDirichletPoincare
import Mathlib.Tactic

/-!
# Chapter 4.2 — Continuum Witten Differential Identities & Kron Pythagorean Split (Section 3)
-/

namespace Paper.Ch4

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ### Continuum Witten Laplacian `ℒ_U = -Δ + ⟨∇U, ∇·⟩` Differential & Integral Identities -/

/-- 1D continuum Witten Laplacian `(ℒ_U f)(x) = -f''(x) + U'(x) f'(x)` for Gibbs density `e^{-U}`. -/
def wittenLaplacian1D (U' f' f'' : ℝ → ℝ) (x : ℝ) : ℝ :=
  -f'' x + U' x * f' x

/-- **Exact 1D Continuum Witten Laplacian Differential Identity (`wittenLaplacian1D_ibp_hasDerivAt`)**:
`(d/dx)(e^{-U(x)} f'(x) g(x)) = e^{-U(x)} f'(x) g'(x) - e^{-U(x)} (ℒ_U f)(x) g(x)`,
and for `g = f`:
`(d/dx)(e^{-U(x)} f'(x) f(x)) = e^{-U(x)} (f'(x)² - f(x) (ℒ_U f)(x))`. -/
theorem wittenLaplacian1D_ibp_hasDerivAt
    (U U' f f' f'' g g' : ℝ → ℝ) (x : ℝ)
    (hU : HasDerivAt U (U' x) x)
    (hf : HasDerivAt f (f' x) x)
    (hf' : HasDerivAt f' (f'' x) x)
    (hg : HasDerivAt g (g' x) x) :
    HasDerivAt (fun y => Real.exp (-U y) * f' y * g y)
      (Real.exp (-U x) * f' x * g' x -
        Real.exp (-U x) * wittenLaplacian1D U' f' f'' x * g x) x ∧
    HasDerivAt (fun y => Real.exp (-U y) * f' y * f y)
      (Real.exp (-U x) * (f' x ^ 2 - f x * wittenLaplacian1D U' f' f'' x)) x := by
  have hexp0 := (Real.hasDerivAt_exp (-U x)).comp x hU.fun_neg
  have hexp : HasDerivAt (fun y => Real.exp (-U y)) (Real.exp (-U x) * (-U' x)) x := hexp0
  refine ⟨((hexp.fun_mul hf').fun_mul hg).congr_deriv (by unfold wittenLaplacian1D; ring),
    ((hexp.fun_mul hf').fun_mul hf).congr_deriv (by unfold wittenLaplacian1D; ring)⟩

/-- **Exact 1D Continuum Witten Laplacian Neumann Integral Integration-by-Parts**:
On `[a, b]` with Neumann boundary conditions `f'(a) = 0` and `f'(b) = 0`,
`∫_a^b e^{-U(x)} (ℒ_U f)(x) g(x) dx = ∫_a^b e^{-U(x)} f'(x) g'(x) dx`, and for `g = f`,
`∫_a^b e^{-U(x)} f(x) (ℒ_U f)(x) dx = ∫_a^b e^{-U(x)} f'(x)² dx`. -/
theorem wittenLaplacian1D_neumann_integral_ibp
    (U U' f f' f'' g g' : ℝ → ℝ) {a b : ℝ} (hab : a ≤ b)
    (hU : ∀ x ∈ Set.Icc a b, HasDerivAt U (U' x) x)
    (hf : ∀ x ∈ Set.Icc a b, HasDerivAt f (f' x) x)
    (hf' : ∀ x ∈ Set.Icc a b, HasDerivAt f' (f'' x) x)
    (hg : ∀ x ∈ Set.Icc a b, HasDerivAt g (g' x) x)
    (hcU : ContinuousOn U (Set.Icc a b))
    (hcU' : ContinuousOn U' (Set.Icc a b))
    (hcf : ContinuousOn f (Set.Icc a b))
    (hcf' : ContinuousOn f' (Set.Icc a b))
    (hcf'' : ContinuousOn f'' (Set.Icc a b))
    (hcg : ContinuousOn g (Set.Icc a b))
    (hcg' : ContinuousOn g' (Set.Icc a b))
    (hbc_a : f' a = 0) (hbc_b : f' b = 0) :
    (∫ x in a..b, Real.exp (-U x) * wittenLaplacian1D U' f' f'' x * g x) =
      (∫ x in a..b, Real.exp (-U x) * f' x * g' x) ∧
    (∫ x in a..b, Real.exp (-U x) * f x * wittenLaplacian1D U' f' f'' x) =
      (∫ x in a..b, Real.exp (-U x) * f' x ^ 2) := by
  have hexp_c : ContinuousOn (fun x => Real.exp (-U x)) (Set.Icc a b) :=
    Real.continuous_exp.comp_continuousOn hcU.neg
  have hL_c : ContinuousOn (wittenLaplacian1D U' f' f'') (Set.Icc a b) :=
    hcf''.neg.add (hcU'.mul hcf')
  have hd_g : ∀ x ∈ Set.uIcc a b,
      HasDerivAt (fun y => Real.exp (-U y) * f' y * g y)
        (Real.exp (-U x) * f' x * g' x -
          Real.exp (-U x) * wittenLaplacian1D U' f' f'' x * g x) x := by
    intro x hx
    rw [Set.uIcc_of_le hab] at hx
    exact (wittenLaplacian1D_ibp_hasDerivAt U U' f f' f'' g g' x
      (hU x hx) (hf x hx) (hf' x hx) (hg x hx)).1
  have hi1 : IntervalIntegrable (fun x => Real.exp (-U x) * f' x * g' x)
      MeasureTheory.volume a b :=
    ((hexp_c.mul hcf').mul hcg').intervalIntegrable_of_Icc hab
  have hi2 : IntervalIntegrable
      (fun x => Real.exp (-U x) * wittenLaplacian1D U' f' f'' x * g x)
      MeasureTheory.volume a b :=
    ((hexp_c.mul hL_c).mul hcg).intervalIntegrable_of_Icc hab
  have hftc_g := intervalIntegral.integral_eq_sub_of_hasDerivAt hd_g (hi1.sub hi2)
  rw [intervalIntegral.integral_sub hi1 hi2, hbc_a, hbc_b] at hftc_g
  simp only [mul_zero, zero_mul, sub_self] at hftc_g
  have h1 : (∫ x in a..b, Real.exp (-U x) * wittenLaplacian1D U' f' f'' x * g x) =
      (∫ x in a..b, Real.exp (-U x) * f' x * g' x) := by linarith
  have hd_f : ∀ x ∈ Set.uIcc a b,
      HasDerivAt (fun y => Real.exp (-U y) * f' y * f y)
        (Real.exp (-U x) * f' x ^ 2 -
          Real.exp (-U x) * f x * wittenLaplacian1D U' f' f'' x) x := by
    intro x hx
    rw [Set.uIcc_of_le hab] at hx
    exact ((wittenLaplacian1D_ibp_hasDerivAt U U' f f' f'' f f' x
      (hU x hx) (hf x hx) (hf' x hx) (hf x hx)).2).congr_deriv (by ring)
  have hi3 : IntervalIntegrable (fun x => Real.exp (-U x) * f' x ^ 2)
      MeasureTheory.volume a b :=
    (hexp_c.mul (hcf'.pow 2)).intervalIntegrable_of_Icc hab
  have hi4 : IntervalIntegrable
      (fun x => Real.exp (-U x) * f x * wittenLaplacian1D U' f' f'' x)
      MeasureTheory.volume a b :=
    ((hexp_c.mul hcf).mul hL_c).intervalIntegrable_of_Icc hab
  have hftc_f := intervalIntegral.integral_eq_sub_of_hasDerivAt hd_f (hi3.sub hi4)
  rw [intervalIntegral.integral_sub hi3 hi4, hbc_a, hbc_b] at hftc_f
  simp only [mul_zero, zero_mul, sub_self] at hftc_f
  exact ⟨h1, by linarith⟩

/-- Standard orthonormal basis vector `e_a` in `EuclideanSpace ℝ (Fin d)`. -/
def stdBasisEuclid (d : ℕ) (a : Fin d) : EuclideanSpace ℝ (Fin d) :=
  (WithLp.linearEquiv 2 ℝ (Fin d → ℝ)).symm (Pi.single a (1 : ℝ))

/-- `d`-dimensional continuum Witten Laplacian `(ℒ_U f)(x) = -∑_a ∂²_{x_a} f(x) + ∑_a ∂_{x_a} U(x) ∂_{x_a} f(x)`. -/
def wittenLaplacian {d : ℕ}
    (dU df d2f : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  -(∑ a : Fin d, d2f x a) + ∑ a : Fin d, dU x a * df x a

/-- Matrix representation `(M_{r, a}) = (T e_a)_r` of a Fréchet Cross-Hessian
`T : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin P)`. -/
def crossHessianToMatrix {P d : ℕ}
    (T : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin P)) :
    Matrix (Fin P) (Fin d) ℝ :=
  Matrix.of fun r a => T (stdBasisEuclid d a) r

/-- **Exact `d`-Dimensional Continuum Witten Laplacian Divergence Identity & Fréchet Cross-Hessian Frobenius Bridge**:
1. For any `U, f, g : ℝ^d → ℝ` with coordinate directional derivatives `dU, df, d2f, dg` at `x`,
   each coordinate flux `t ↦ e^{-U(x + t e_a)} (∂_a f)(x + t e_a) g(x + t e_a)` is differentiable
   at `t = 0`, and its divergence `∑_{a=1}^d ∂_a(e^{-U} (∂_a f) g)(x)` equals
   `e^{-U(x)} (∑_a ∂_a f(x) ∂_a g(x) - (ℒ_U f)(x) g(x))` (and for `g = f`,
   `e^{-U(x)} (‖∇f(x)‖² - f(x) (ℒ_U f)(x))`).
2. For any differentiable per-example gradient `g_θ : ℝ^d → ℝ^P` with Fréchet Cross-Hessian
   `HasFDerivAt g_θ (M x) x`, every partial derivative `∂_a (g_θ)_r(x)` equals
   `crossHessianToMatrix (M x) r a`, and `∑_r ∑_a (∂_a (g_θ)_r(x))² = frobNormSq (crossHessianToMatrix (M x))`. -/
theorem wittenLaplacian_divergence_and_frechet_frobNormSq
    {P d : ℕ}
    (U f g : EuclideanSpace ℝ (Fin d) → ℝ)
    (dU df d2f dg : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)
    (x : EuclideanSpace ℝ (Fin d))
    (hU : ∀ a : Fin d, HasDerivAt (fun t : ℝ => U (x + t • stdBasisEuclid d a)) (dU x a) 0)
    (hf : ∀ a : Fin d, HasDerivAt (fun t : ℝ => f (x + t • stdBasisEuclid d a)) (df x a) 0)
    (hf2 : ∀ a : Fin d, HasDerivAt (fun t : ℝ => df (x + t • stdBasisEuclid d a) a) (d2f x a) 0)
    (hg : ∀ a : Fin d, HasDerivAt (fun t : ℝ => g (x + t • stdBasisEuclid d a)) (dg x a) 0)
    (g_θ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin P))
    (M_x : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin P))
    (hg_θ : HasFDerivAt g_θ M_x x) :
    let fluxDeriv_g : Fin d → ℝ := fun a =>
      Real.exp (-U x) * (df x a * dg x a + (d2f x a - dU x a * df x a) * g x)
    let fluxDeriv_f : Fin d → ℝ := fun a =>
      Real.exp (-U x) * (df x a ^ 2 + (d2f x a - dU x a * df x a) * f x)
    (∀ a : Fin d,
      HasDerivAt
        (fun t : ℝ => Real.exp (-U (x + t • stdBasisEuclid d a)) *
          df (x + t • stdBasisEuclid d a) a * g (x + t • stdBasisEuclid d a))
        (fluxDeriv_g a) 0 ∧
      HasDerivAt
        (fun t : ℝ => Real.exp (-U (x + t • stdBasisEuclid d a)) *
          df (x + t • stdBasisEuclid d a) a * f (x + t • stdBasisEuclid d a))
        (fluxDeriv_f a) 0) ∧
    (∑ a : Fin d, fluxDeriv_g a) =
      Real.exp (-U x) *
        ((∑ a : Fin d, df x a * dg x a) - wittenLaplacian dU df d2f x * g x) ∧
    (∑ a : Fin d, fluxDeriv_f a) =
      Real.exp (-U x) *
        ((∑ a : Fin d, df x a ^ 2) - f x * wittenLaplacian dU df d2f x) ∧
    (∀ (r : Fin P) (a : Fin d),
      HasDerivAt (fun t : ℝ => g_θ (x + t • stdBasisEuclid d a) r)
        (crossHessianToMatrix M_x r a) 0) ∧
    (∑ r : Fin P, ∑ a : Fin d, crossHessianToMatrix M_x r a ^ 2) =
      frobNormSq (crossHessianToMatrix M_x) := by
  intro fluxDeriv_g fluxDeriv_f
  have h0_eq : ∀ a : Fin d, x + (0 : ℝ) • stdBasisEuclid d a = x := fun _ => by simp
  have hcoord : ∀ a : Fin d,
      HasDerivAt
        (fun t : ℝ => Real.exp (-U (x + t • stdBasisEuclid d a)) *
          df (x + t • stdBasisEuclid d a) a * g (x + t • stdBasisEuclid d a))
        (fluxDeriv_g a) 0 ∧
      HasDerivAt
        (fun t : ℝ => Real.exp (-U (x + t • stdBasisEuclid d a)) *
          df (x + t • stdBasisEuclid d a) a * f (x + t • stdBasisEuclid d a))
        (fluxDeriv_f a) 0 := fun a => by
    have hexp0 :=
      (Real.hasDerivAt_exp (-U (x + (0 : ℝ) • stdBasisEuclid d a))).comp 0 (hU a).fun_neg
    have hexp : HasDerivAt (fun t : ℝ => Real.exp (-U (x + t • stdBasisEuclid d a)))
        (Real.exp (-U x) * (-dU x a)) 0 :=
      hexp0.congr_deriv (by rw [h0_eq a])
    refine ⟨((hexp.fun_mul (hf2 a)).fun_mul (hg a)).congr_deriv
        (by dsimp only [fluxDeriv_g]; rw [h0_eq a]; ring),
      ((hexp.fun_mul (hf2 a)).fun_mul (hf a)).congr_deriv
        (by dsimp only [fluxDeriv_f]; rw [h0_eq a]; ring)⟩
  have hsum_g : (∑ a : Fin d, fluxDeriv_g a) =
      Real.exp (-U x) *
        ((∑ a : Fin d, df x a * dg x a) - wittenLaplacian dU df d2f x * g x) := by
    dsimp only [fluxDeriv_g]
    rw [← Finset.mul_sum]
    refine congrArg (Real.exp (-U x) * ·) ?_
    have hpt : ∀ a : Fin d,
        df x a * dg x a + (d2f x a - dU x a * df x a) * g x =
          df x a * dg x a + d2f x a * g x - (dU x a * df x a) * g x := fun a => by ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul]
    unfold wittenLaplacian; ring
  have hsum_f : (∑ a : Fin d, fluxDeriv_f a) =
      Real.exp (-U x) *
        ((∑ a : Fin d, df x a ^ 2) - f x * wittenLaplacian dU df d2f x) := by
    dsimp only [fluxDeriv_f]
    rw [← Finset.mul_sum]
    refine congrArg (Real.exp (-U x) * ·) ?_
    have hpt : ∀ a : Fin d,
        df x a ^ 2 + (d2f x a - dU x a * df x a) * f x =
          df x a ^ 2 + d2f x a * f x - (dU x a * df x a) * f x := fun a => by ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul]
    unfold wittenLaplacian; ring
  have hpartial : ∀ (r : Fin P) (a : Fin d),
      HasDerivAt (fun t : ℝ => g_θ (x + t • stdBasisEuclid d a) r)
        (crossHessianToMatrix M_x r a) 0 := fun r a => by
    let proj_r : EuclideanSpace ℝ (Fin P) →L[ℝ] ℝ := innerSL ℝ (stdBasisEuclid P r)
    have hproj_apply : ∀ v : EuclideanSpace ℝ (Fin P), proj_r v = v r := fun v => by
      change inner ℝ (stdBasisEuclid P r) v = v r
      rw [PiLp.inner_apply]
      have hterm : ∀ k : Fin P,
          inner ℝ (stdBasisEuclid P r k) (v k) = if k = r then v r else 0 := fun k => by
        have hk : stdBasisEuclid P r k = if k = r then 1 else 0 := by
          change (Pi.single r (1 : ℝ) : Fin P → ℝ) k = if k = r then 1 else 0
          simp [Pi.single_apply]
        rw [hk]; split_ifs with h <;> [subst h; skip] <;> simp
      simp_rw [hterm]; simp
    have hline : HasDerivAt (fun t : ℝ => x + t • stdBasisEuclid d a) (stdBasisEuclid d a) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (stdBasisEuclid d a)).const_add x
    have hgx : HasFDerivAt (fun y => g_θ y r) (proj_r.comp M_x)
        (x + (0 : ℝ) • stdBasisEuclid d a) := by
      have h1 : HasFDerivAt (proj_r ∘ g_θ) (proj_r.comp M_x) x :=
        proj_r.hasFDerivAt.comp x hg_θ
      have hfn : (proj_r ∘ g_θ) = fun y => g_θ y r := by
        ext y; exact hproj_apply (g_θ y)
      rw [hfn] at h1
      simpa [h0_eq a] using h1
    have hcomp := hgx.comp_hasDerivAt 0 hline
    refine hcomp.congr_deriv ?_
    simp [ContinuousLinearMap.comp_apply, hproj_apply, crossHessianToMatrix]
  exact ⟨hcoord, hsum_g, hsum_f, hpartial, rfl⟩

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

lemma kron_pythagorean_split {b m : ℕ}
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
