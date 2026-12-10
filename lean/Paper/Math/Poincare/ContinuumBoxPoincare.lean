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
public import Paper.Math.Poincare.PositiveDefiniteKron
public import Paper.Math.Poincare.BoxPoincareCore
import Mathlib.Tactic

/-!
# Chapter 4.4 — Boundary-Free Continuum Box Poincaré & ReLU Kink Obstruction
-/

namespace Paper.Ch4

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Variational Neumann Dirichlet-form spectral gap `λ₁` on the mean-zero subspace of a
`d`-dimensional box `∏_{a=1}^d [lo_a, hi_a]` with Gibbs weight `e^{-U}`:
for every `C¹` scalar test function `v` with zero Gibbs mean (`∫ e^{-U} v = 0`),
`λ₁ ∫ e^{-U} v² ≤ ∫ e^{-U} ∑_a (∂_a v)²` (no `C²` regularity or Neumann boundary condition needed). -/
def ContinuumBoxDirichletSpectralGap {d : ℕ}
    (lo hi : Fin d → ℝ)
    (U : EuclideanSpace ℝ (Fin d) → ℝ)
    (lam1 : ℝ) : Prop :=
  ∀ (v : EuclideanSpace ℝ (Fin d) → ℝ) (dv : EuclideanSpace ℝ (Fin d) → Fin d → ℝ),
    ContinuousOn v (euclidBox lo hi) →
    (∀ a : Fin d, ContinuousOn (fun z => dv z a) (euclidBox lo hi)) →
    (∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => v (z + t • stdBasisEuclid d a)) (dv z a) 0) →
    ∫ x, Real.exp (-U (toEuclidVec x)) * v (toEuclidVec x) ∂(boxMeasure lo hi) = 0 →
    lam1 * ∫ x, Real.exp (-U (toEuclidVec x)) * (v (toEuclidVec x)) ^ 2 ∂(boxMeasure lo hi) ≤
      ∫ x, Real.exp (-U (toEuclidVec x)) *
        (∑ a : Fin d, (dv (toEuclidVec x) a) ^ 2) ∂(boxMeasure lo hi)

/-- Compatibility lemma: the variational Dirichlet-form spectral gap implies the `C²` Neumann
Witten-Laplacian spectral gap `ContinuumBoxMeanZeroSpectralGap` via `wittenLaplacian_box_neumann_ibp`. -/
theorem continuumBoxMeanZeroSpectralGap_of_dirichlet {d : ℕ}
    (lo hi : Fin d → ℝ) (hlo_hi : ∀ a : Fin d, lo a ≤ hi a)
    (U : EuclideanSpace ℝ (Fin d) → ℝ)
    (dU : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)
    (hcU : ContinuousOn U (euclidBox lo hi))
    (hcdU : ∀ a : Fin d, ContinuousOn (fun z => dU z a) (euclidBox lo hi))
    (hU_deriv : ∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => U (z + t • stdBasisEuclid d a)) (dU z a) 0)
    {lam1 : ℝ}
    (hdir : ContinuumBoxDirichletSpectralGap lo hi U lam1) :
    ContinuumBoxMeanZeroSpectralGap lo hi U dU lam1 := by
  intro v dv d2v hcv hcdv hcd2v hv_deriv hv2_deriv hneumann hmean0
  rw [wittenLaplacian_box_neumann_ibp lo hi hlo_hi U dU hcU hcdU hU_deriv
    v dv d2v hcv hcdv hcd2v hv_deriv hv2_deriv hneumann]
  exact hdir v dv hcv hcdv hv_deriv hmean0

/-- **Unified `d`-Dimensional Continuum Box Poincaré–Cross-Hessian Theorem without Boundary
Conditions (`theorem_4_1_continuum_box_poincare_no_boundary_bc`)**:
Chains Fréchet differentiability `HasFDerivAt g_θ (M z) z` directly with the variational
Dirichlet-form spectral gap `ContinuumBoxDirichletSpectralGap` to obtain
`∫ e^{-U(x)} ‖g_θ(x) - μ‖² dx ≤ λ₁⁻¹ ∫ e^{-U(x)} ‖M(x)‖_F² dx`, requiring **no `d2g_θ`**,
**no `hd2g_θ`**, **no `hneumann`**, and **no `dU`**. -/
theorem theorem_4_1_continuum_box_poincare_no_boundary_bc
    {P d : ℕ}
    (lo hi : Fin d → ℝ) (hlo_hi : ∀ a : Fin d, lo a ≤ hi a)
    (U : EuclideanSpace ℝ (Fin d) → ℝ)
    (hcU : ContinuousOn U (euclidBox lo hi))
    (hprob : ∫ x, Real.exp (-U (toEuclidVec x)) ∂(boxMeasure lo hi) = 1)
    {lam1 : ℝ} (hlam1 : 0 < lam1)
    (hgap : ContinuumBoxDirichletSpectralGap lo hi U lam1)
    (g_θ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin P))
    (M : EuclideanSpace ℝ (Fin d) →
      (EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin P)))
    (hg_θ : ∀ z ∈ euclidBox lo hi, HasFDerivAt g_θ (M z) z)
    (hcg_θ : ContinuousOn g_θ (euclidBox lo hi))
    (hcM : ∀ (r : Fin P) (a : Fin d),
      ContinuousOn (fun z => crossHessianToMatrix (M z) r a) (euclidBox lo hi)) :
    let μ : EuclideanSpace ℝ (Fin P) :=
      (WithLp.linearEquiv 2 ℝ (Fin P → ℝ)).symm fun r =>
        ∫ x, Real.exp (-U (toEuclidVec x)) * g_θ (toEuclidVec x) r ∂(boxMeasure lo hi)
    (∀ r : Fin P,
      ∫ x, Real.exp (-U (toEuclidVec x)) * (g_θ (toEuclidVec x) r - μ r) ∂(boxMeasure lo hi) = 0) ∧
    lam1 * ∫ x, Real.exp (-U (toEuclidVec x)) * ‖g_θ (toEuclidVec x) - μ‖ ^ 2 ∂(boxMeasure lo hi) ≤
      ∫ x, Real.exp (-U (toEuclidVec x)) *
        frobNormSq (crossHessianToMatrix (M (toEuclidVec x))) ∂(boxMeasure lo hi) ∧
    ∫ x, Real.exp (-U (toEuclidVec x)) * ‖g_θ (toEuclidVec x) - μ‖ ^ 2 ∂(boxMeasure lo hi) ≤
      lam1⁻¹ * ∫ x, Real.exp (-U (toEuclidVec x)) *
        frobNormSq (crossHessianToMatrix (M (toEuclidVec x))) ∂(boxMeasure lo hi) := by
  intro μ
  have hmaps : Set.MapsTo toEuclidVec (boxSet lo hi) (euclidBox lo hi) :=
    fun _ hx => mem_euclidBox_toEuclidVec hx
  have hc_toE : ContinuousOn toEuclidVec (boxSet lo hi) := continuous_toEuclidVec.continuousOn
  have hc_exp : ContinuousOn (fun x => Real.exp (-U (toEuclidVec x))) (boxSet lo hi) :=
    Real.continuous_exp.comp_continuousOn (hcU.comp hc_toE hmaps).neg
  have hcg_coord : ∀ r : Fin P, ContinuousOn (fun z => g_θ z r) (euclidBox lo hi) := by
    intro r
    let proj_r : EuclideanSpace ℝ (Fin P) →L[ℝ] ℝ := innerSL ℝ (stdBasisEuclid P r)
    have hproj_eq : (fun z => g_θ z r) = proj_r ∘ g_θ := by
      ext z
      change g_θ z r = inner ℝ (stdBasisEuclid P r) (g_θ z)
      rw [PiLp.inner_apply]
      have hpt : ∀ k : Fin P,
          inner ℝ (stdBasisEuclid P r k) (g_θ z k) = if k = r then g_θ z r else 0 := fun k => by
        have hk : stdBasisEuclid P r k = if k = r then 1 else 0 := by
          change (Pi.single r (1 : ℝ) : Fin P → ℝ) k = if k = r then 1 else 0
          simp [Pi.single_apply]
        rw [hk]; split_ifs with h <;> [subst h; skip] <;> simp
      simp_rw [hpt]; simp
    rw [hproj_eq]
    exact proj_r.continuous.comp_continuousOn hcg_θ
  have hpartial : ∀ z ∈ euclidBox lo hi, ∀ (r : Fin P) (a : Fin d),
      HasDerivAt (fun t : ℝ => g_θ (z + t • stdBasisEuclid d a) r - μ r)
        (crossHessianToMatrix (M z) r a) 0 := by
    intro z hz r a
    let proj_r : EuclideanSpace ℝ (Fin P) →L[ℝ] ℝ := innerSL ℝ (stdBasisEuclid P r)
    have hproj_apply : ∀ w : EuclideanSpace ℝ (Fin P), proj_r w = w r := fun w => by
      change inner ℝ (stdBasisEuclid P r) w = w r
      rw [PiLp.inner_apply]
      have hpt : ∀ k : Fin P,
          inner ℝ (stdBasisEuclid P r k) (w k) = if k = r then w r else 0 := fun k => by
        have hk : stdBasisEuclid P r k = if k = r then 1 else 0 := by
          change (Pi.single r (1 : ℝ) : Fin P → ℝ) k = if k = r then 1 else 0
          simp [Pi.single_apply]
        rw [hk]; split_ifs with h <;> [subst h; skip] <;> simp
      simp_rw [hpt]; simp
    have hline : HasDerivAt (fun t : ℝ => z + t • stdBasisEuclid d a) (stdBasisEuclid d a) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (stdBasisEuclid d a)).const_add z
    have h1 : HasFDerivAt (proj_r ∘ g_θ) (proj_r.comp (M z)) z :=
      proj_r.hasFDerivAt.comp z (hg_θ z hz)
    have hfn : (proj_r ∘ g_θ) = fun y => g_θ y r := by
      ext y; exact hproj_apply (g_θ y)
    rw [hfn] at h1
    have h1' : HasFDerivAt (fun y => g_θ y r) (proj_r.comp (M z))
        (z + (0 : ℝ) • stdBasisEuclid d a) := by
      simpa using h1
    have hcomp := (h1'.comp_hasDerivAt 0 hline).sub_const (μ r)
    refine hcomp.congr_deriv ?_
    simp [ContinuousLinearMap.comp_apply, hproj_apply, crossHessianToMatrix]
  have hmean0 : ∀ r : Fin P,
      ∫ x, Real.exp (-U (toEuclidVec x)) * (g_θ (toEuclidVec x) r - μ r) ∂(boxMeasure lo hi) = 0 := by
    intro r
    have hsub :
        (fun x : Fin d → ℝ => Real.exp (-U (toEuclidVec x)) * (g_θ (toEuclidVec x) r - μ r)) =
          fun x => Real.exp (-U (toEuclidVec x)) * g_θ (toEuclidVec x) r -
            μ r * Real.exp (-U (toEuclidVec x)) := by
      ext x; ring
    have hi1 : MeasureTheory.Integrable
        (fun x => Real.exp (-U (toEuclidVec x)) * g_θ (toEuclidVec x) r) (boxMeasure lo hi) :=
      box_integrable_of_continuousOn lo hi hlo_hi (hc_exp.mul ((hcg_coord r).comp hc_toE hmaps))
    have hi2 : MeasureTheory.Integrable
        (fun x => μ r * Real.exp (-U (toEuclidVec x))) (boxMeasure lo hi) :=
      box_integrable_of_continuousOn lo hi hlo_hi (continuousOn_const.mul hc_exp)
    rw [hsub, MeasureTheory.integral_sub hi1 hi2, MeasureTheory.integral_const_mul, hprob, mul_one]
    change (∫ x, Real.exp (-U (toEuclidVec x)) * g_θ (toEuclidVec x) r ∂(boxMeasure lo hi)) -
        (∫ x, Real.exp (-U (toEuclidVec x)) * g_θ (toEuclidVec x) r ∂(boxMeasure lo hi)) = 0
    exact sub_self _
  have hcoord_poinc : ∀ r : Fin P,
      lam1 * ∫ x, Real.exp (-U (toEuclidVec x)) *
          (g_θ (toEuclidVec x) r - μ r) ^ 2 ∂(boxMeasure lo hi) ≤
        ∫ x, Real.exp (-U (toEuclidVec x)) *
          (∑ a : Fin d, crossHessianToMatrix (M (toEuclidVec x)) r a ^ 2) ∂(boxMeasure lo hi) := by
    intro r
    let vr : EuclideanSpace ℝ (Fin d) → ℝ := fun z => g_θ z r - μ r
    let dvr : EuclideanSpace ℝ (Fin d) → Fin d → ℝ := fun z a => crossHessianToMatrix (M z) r a
    have hcvr : ContinuousOn vr (euclidBox lo hi) := (hcg_coord r).sub continuousOn_const
    exact hgap vr dvr hcvr (fun a => hcM r a) (fun z hz a => hpartial z hz r a) (hmean0 r)
  have hi_var_r : ∀ r : Fin P,
      MeasureTheory.Integrable
        (fun x => Real.exp (-U (toEuclidVec x)) * (g_θ (toEuclidVec x) r - μ r) ^ 2)
        (boxMeasure lo hi) := fun r =>
    box_integrable_of_continuousOn lo hi hlo_hi
      (hc_exp.mul ((((hcg_coord r).comp hc_toE hmaps).sub continuousOn_const).pow 2))
  have hi_frob_r : ∀ r : Fin P,
      MeasureTheory.Integrable
        (fun x => Real.exp (-U (toEuclidVec x)) *
          (∑ a : Fin d, crossHessianToMatrix (M (toEuclidVec x)) r a ^ 2))
        (boxMeasure lo hi) := fun r =>
    box_integrable_of_continuousOn lo hi hlo_hi
      (hc_exp.mul (continuousOn_finsetSum Finset.univ fun a _ =>
        (((hcM r a).comp hc_toE hmaps).pow 2)))
  have hvar_sum_eq :
      ∫ x, Real.exp (-U (toEuclidVec x)) * ‖g_θ (toEuclidVec x) - μ‖ ^ 2 ∂(boxMeasure lo hi) =
        ∑ r : Fin P, ∫ x, Real.exp (-U (toEuclidVec x)) *
          (g_θ (toEuclidVec x) r - μ r) ^ 2 ∂(boxMeasure lo hi) := by
    have hpt : (fun x : Fin d → ℝ =>
        Real.exp (-U (toEuclidVec x)) * ‖g_θ (toEuclidVec x) - μ‖ ^ 2) =
        fun x => ∑ r : Fin P, Real.exp (-U (toEuclidVec x)) *
          (g_θ (toEuclidVec x) r - μ r) ^ 2 := by
      ext x
      rw [euclid_normSq_eq_sum_sq, Finset.mul_sum]
      rfl
    rw [hpt, MeasureTheory.integral_finsetSum Finset.univ (fun r _ => hi_var_r r)]
  have hfrob_sum_eq :
      ∫ x, Real.exp (-U (toEuclidVec x)) *
          frobNormSq (crossHessianToMatrix (M (toEuclidVec x))) ∂(boxMeasure lo hi) =
        ∑ r : Fin P, ∫ x, Real.exp (-U (toEuclidVec x)) *
          (∑ a : Fin d, crossHessianToMatrix (M (toEuclidVec x)) r a ^ 2) ∂(boxMeasure lo hi) := by
    have hpt : (fun x : Fin d → ℝ =>
        Real.exp (-U (toEuclidVec x)) *
          frobNormSq (crossHessianToMatrix (M (toEuclidVec x)))) =
        fun x => ∑ r : Fin P, Real.exp (-U (toEuclidVec x)) *
          (∑ a : Fin d, crossHessianToMatrix (M (toEuclidVec x)) r a ^ 2) := by
      ext x
      unfold frobNormSq
      exact Finset.mul_sum _ _ _
    rw [hpt, MeasureTheory.integral_finsetSum Finset.univ (fun r _ => hi_frob_r r)]
  have hmul_le :
      lam1 * ∫ x, Real.exp (-U (toEuclidVec x)) *
          ‖g_θ (toEuclidVec x) - μ‖ ^ 2 ∂(boxMeasure lo hi) ≤
        ∫ x, Real.exp (-U (toEuclidVec x)) *
          frobNormSq (crossHessianToMatrix (M (toEuclidVec x))) ∂(boxMeasure lo hi) := by
    rw [hvar_sum_eq, hfrob_sum_eq, Finset.mul_sum]
    exact Finset.sum_le_sum fun r _ => hcoord_poinc r
  have hdiv_le :
      ∫ x, Real.exp (-U (toEuclidVec x)) *
          ‖g_θ (toEuclidVec x) - μ‖ ^ 2 ∂(boxMeasure lo hi) ≤
        lam1⁻¹ * ∫ x, Real.exp (-U (toEuclidVec x)) *
          frobNormSq (crossHessianToMatrix (M (toEuclidVec x))) ∂(boxMeasure lo hi) := by
    rw [inv_mul_eq_div, le_div_iff₀ hlam1]
    linarith
  exact ⟨hmean0, hmul_le, hdiv_le⟩

private lemma piecewise_intervalIntegral_neg_one_one (f : ℝ → ℝ) (A B : ℝ)
    (hf_left : ∀ x ∈ Set.Ioc (-1 : ℝ) 0, f x = A)
    (hf_right : ∀ x ∈ Set.Ioc (0 : ℝ) 1, f x = B) :
    ∫ x in (-1 : ℝ)..1, f x = A + B := by
  have hi_left : IntervalIntegrable f MeasureTheory.volume (-1) 0 := by
    refine (intervalIntegrable_const (c := A)).congr fun x hx => ?_
    rw [Set.uIoc_of_le (by norm_num : (-1 : ℝ) ≤ 0)] at hx
    exact (hf_left x hx).symm
  have hi_right : IntervalIntegrable f MeasureTheory.volume 0 1 := by
    refine (intervalIntegrable_const (c := B)).congr fun x hx => ?_
    rw [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at hx
    exact (hf_right x hx).symm
  have hsplit := intervalIntegral.integral_add_adjacent_intervals hi_left hi_right
  have hI_left : ∫ x in (-1 : ℝ)..0, f x = A := by
    have heq : ∫ x in (-1 : ℝ)..0, f x = ∫ _ in (-1 : ℝ)..0, A := by
      refine intervalIntegral.integral_congr_ae (Filter.Eventually.of_forall fun x hx => ?_)
      rw [Set.uIoc_of_le (by norm_num : (-1 : ℝ) ≤ 0)] at hx
      exact hf_left x hx
    rw [heq, intervalIntegral.integral_const, smul_eq_mul]
    ring
  have hI_right : ∫ x in (0 : ℝ)..1, f x = B := by
    have heq : ∫ x in (0 : ℝ)..1, f x = ∫ _ in (0 : ℝ)..1, B := by
      refine intervalIntegral.integral_congr_ae (Filter.Eventually.of_forall fun x hx => ?_)
      rw [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at hx
      exact hf_right x hx
    rw [heq, intervalIntegral.integral_const, smul_eq_mul]
    ring
  linarith

/-- **ReLU-Gate Kink Obstruction to Naive Interior-Only Poincaré (`relu_kink_breaks_naive_interior_poincare_1d`)**:
On `[-1, 1]` with uniform density `1 / 2`, the piecewise-constant gate-jump function
`g_kink x := if 0 < x then c else 0` (`c ≠ 0`) is classically differentiable at every non-kink
point `x ≠ 0` with interior derivative `g_deriv_int x = 0`, so its naive interior-only
Dirichlet energy `(1 / 2) * ∫_{-1}^1 (g_deriv_int x)² dx` vanishes identically, while its mean
`μ = (1 / 2) * c` yields strictly positive variance `(1 / 2) * ∫_{-1}^1 (g_kink x - μ)² dx = c² / 4 > 0`.
Consequently, for every `λ₁ > 0`, `¬ (λ₁ * Var(g_kink) ≤ E[(g_deriv_int)²])`: the variational
`ContinuumBoxDirichletSpectralGap` requires `ContinuousOn` across the entire box and fails if
only interior piecewise-smooth derivatives (omitting the jump mass at `x = 0`) are retained. -/
theorem relu_kink_breaks_naive_interior_poincare_1d
    (c : ℝ) (hc : c ≠ 0) :
    let g_kink : ℝ → ℝ := fun x => if 0 < x then c else 0
    let g_deriv_int : ℝ → ℝ := fun _ => 0
    let μ : ℝ := (1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, g_kink x
    (∀ x : ℝ, x ≠ 0 → HasDerivAt g_kink (g_deriv_int x) x) ∧
    (1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_deriv_int x) ^ 2 = 0 ∧
    μ = (1 / 2 : ℝ) * c ∧
    (1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_kink x - μ) ^ 2 = c ^ 2 / 4 ∧
    0 < c ^ 2 / 4 ∧
    (∀ {lam1 : ℝ}, 0 < lam1 →
      ¬ (lam1 * ((1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_kink x - μ) ^ 2) ≤
        (1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_deriv_int x) ^ 2)) := by
  intro g_kink g_deriv_int μ
  have hderiv : ∀ x : ℝ, x ≠ 0 → HasDerivAt g_kink (g_deriv_int x) x := by
    intro x hx
    rcases lt_or_gt_of_ne hx with hx_neg | hx_pos
    · have hev : Filter.EventuallyEq (nhds x) g_kink (fun _ => (0 : ℝ)) := by
        filter_upwards [isOpen_Iio.mem_nhds hx_neg] with y (hy : y < 0)
        simp [g_kink, not_lt.mpr hy.le]
      exact (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev
    · have hev : Filter.EventuallyEq (nhds x) g_kink (fun _ => c) := by
        filter_upwards [isOpen_Ioi.mem_nhds hx_pos] with y (hy : 0 < y)
        simp [g_kink, hy]
      exact (hasDerivAt_const x c).congr_of_eventuallyEq hev
  have hderiv_int : ∫ x in (-1 : ℝ)..1, (g_deriv_int x) ^ 2 = 0 := by
    have h := piecewise_intervalIntegral_neg_one_one (fun x => (g_deriv_int x) ^ 2) 0 0
      (fun _ _ => by simp [g_deriv_int]) (fun _ _ => by simp [g_deriv_int])
    linarith
  have hdir_zero : (1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_deriv_int x) ^ 2 = 0 := by
    rw [hderiv_int, mul_zero]
  have hmean_int : ∫ x in (-1 : ℝ)..1, g_kink x = c := by
    have h := piecewise_intervalIntegral_neg_one_one g_kink 0 c
      (fun x hx => by simp [g_kink, not_lt.mpr hx.2])
      (fun x hx => by simp [g_kink, hx.1])
    linarith
  have hμ : μ = (1 / 2 : ℝ) * c := by
    dsimp [μ]
    rw [hmean_int]
  have hvar_int : ∫ x in (-1 : ℝ)..1, (g_kink x - μ) ^ 2 = c ^ 2 / 2 := by
    have h := piecewise_intervalIntegral_neg_one_one (fun x => (g_kink x - μ) ^ 2)
      ((0 - (1 / 2 : ℝ) * c) ^ 2) ((c - (1 / 2 : ℝ) * c) ^ 2)
      (fun x hx => by simp [g_kink, hμ, not_lt.mpr hx.2])
      (fun x hx => by simp [g_kink, hμ, hx.1])
    rw [h]
    ring
  have hvar : (1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_kink x - μ) ^ 2 = c ^ 2 / 4 := by
    rw [hvar_int]
    ring
  have hvar_pos : 0 < c ^ 2 / 4 := div_pos (sq_pos_of_ne_zero hc) (by norm_num)
  have hnot_le : ∀ {lam1 : ℝ}, 0 < lam1 →
      ¬ (lam1 * ((1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_kink x - μ) ^ 2) ≤
        (1 / 2 : ℝ) * ∫ x in (-1 : ℝ)..1, (g_deriv_int x) ^ 2) := by
    intro lam1 hlam1 hle
    rw [hvar, hdir_zero] at hle
    have hprod_pos : 0 < lam1 * (c ^ 2 / 4) := mul_pos hlam1 hvar_pos
    linarith
  exact ⟨hderiv, hdir_zero, hμ, hvar, hvar_pos, hnot_le⟩

end
end
end Paper.Ch4
