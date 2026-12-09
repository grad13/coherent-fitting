module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Constructions.Pi
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.MeasureTheory.Integral.Prod
public import Paper.Ch4.PositiveDefiniteKron
import Mathlib.Tactic

/-!
# Chapter 4.4 — Unified `d`-Dimensional Continuum Box Poincaré & ReLU Kink Obstruction
-/

namespace Paper.Ch4

open Matrix Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ### Unified `d`-Dimensional Continuum Box Poincaré–Cross-Hessian Theorem -/

/-- Canonical embedding `Fin d → ℝ` into `EuclideanSpace ℝ (Fin d)`. -/
def toEuclidVec {d : ℕ} (x : Fin d → ℝ) : EuclideanSpace ℝ (Fin d) :=
  (WithLp.linearEquiv 2 ℝ (Fin d → ℝ)).symm x

@[simp] lemma toEuclidVec_apply {d : ℕ} (x : Fin d → ℝ) (a : Fin d) :
    toEuclidVec x a = x a := rfl

private lemma continuous_toEuclidVec {d : ℕ} :
    Continuous (toEuclidVec : (Fin d → ℝ) → EuclideanSpace ℝ (Fin d)) := by
  have heq : (toEuclidVec : (Fin d → ℝ) → EuclideanSpace ℝ (Fin d)) =
      fun x => ∑ a : Fin d, x a • stdBasisEuclid d a := by
    ext x k
    have hk_sum : (∑ a : Fin d, x a • stdBasisEuclid d a) k =
        ∑ a : Fin d, x a * stdBasisEuclid d a k := by simp
    rw [toEuclidVec_apply, hk_sum]
    have hpt : ∀ a : Fin d, x a * stdBasisEuclid d a k = if k = a then x k else 0 := fun a => by
      have hk : stdBasisEuclid d a k = if k = a then 1 else 0 := by
        change (Pi.single a (1 : ℝ) : Fin d → ℝ) k = if k = a then 1 else 0
        simp [Pi.single_apply]
      rw [hk]
      split_ifs with h <;> [subst h; skip] <;> simp
    simp_rw [hpt]
    simp
  rw [heq]
  exact continuous_finsetSum _ fun a _ => (continuous_apply a).smul continuous_const

/-- Coordinate axis-aligned box `∏_{a=1}^d [lo_a, hi_a]` in `Fin d → ℝ`. -/
def boxSet {d : ℕ} (lo hi : Fin d → ℝ) : Set (Fin d → ℝ) :=
  Set.pi Set.univ fun a => Set.Icc (lo a) (hi a)

/-- Axis-aligned box `{z ∈ ℝ^d | ∀ a, lo_a ≤ z_a ≤ hi_a}` in `EuclideanSpace ℝ (Fin d)`. -/
def euclidBox {d : ℕ} (lo hi : Fin d → ℝ) : Set (EuclideanSpace ℝ (Fin d)) :=
  {z | ∀ a : Fin d, lo a ≤ z a ∧ z a ≤ hi a}

/-- Product Lebesgue measure on the `d`-dimensional box `∏_{a=1}^d [lo_a, hi_a]`. -/
def boxMeasure {d : ℕ} (lo hi : Fin d → ℝ) : MeasureTheory.Measure (Fin d → ℝ) :=
  MeasureTheory.Measure.pi fun a : Fin d =>
    MeasureTheory.volume.restrict (Set.Icc (lo a) (hi a))

private instance boxFactor_isFiniteMeasure {d : ℕ} (lo hi : Fin d → ℝ) (a : Fin d) :
    MeasureTheory.IsFiniteMeasure (MeasureTheory.volume.restrict (Set.Icc (lo a) (hi a))) :=
  ⟨by rw [MeasureTheory.Measure.restrict_apply_univ]; exact isCompact_Icc.measure_lt_top⟩

private instance boxMeasure_isFiniteMeasure {d : ℕ} (lo hi : Fin d → ℝ) :
    MeasureTheory.IsFiniteMeasure (boxMeasure lo hi) := by
  unfold boxMeasure
  infer_instance

private lemma mem_euclidBox_toEuclidVec {d : ℕ} {lo hi x : Fin d → ℝ}
    (hx : x ∈ boxSet lo hi) : toEuclidVec x ∈ euclidBox lo hi :=
  fun a => hx a trivial

private lemma box_ae_mem {d : ℕ} (lo hi : Fin d → ℝ) :
    ∀ᵐ x ∂(boxMeasure lo hi), x ∈ boxSet lo hi := by
  have hcoord : ∀ a : Fin d, ∀ᵐ x ∂(boxMeasure lo hi), x a ∈ Set.Icc (lo a) (hi a) := by
    intro a
    rw [MeasureTheory.ae_iff]
    let cyl : Set (Fin d → ℝ) :=
      Set.pi Set.univ fun b => if b = a then (Set.Icc (lo a) (hi a))ᶜ else Set.univ
    have hsub : {x : Fin d → ℝ | ¬ x a ∈ Set.Icc (lo a) (hi a)} ⊆ cyl := by
      intro x hx b _
      dsimp only
      split_ifs with hba
      · subst hba; exact hx
      · trivial
    refine MeasureTheory.measure_mono_null hsub ?_
    unfold boxMeasure
    rw [MeasureTheory.Measure.pi_pi]
    refine Finset.prod_eq_zero (Finset.mem_univ a) ?_
    simp [MeasureTheory.Measure.restrict_apply measurableSet_Icc.compl]
  have hall : ∀ᵐ x ∂(boxMeasure lo hi), ∀ a : Fin d, x a ∈ Set.Icc (lo a) (hi a) :=
    Filter.eventually_all.mpr hcoord
  filter_upwards [hall] with x hx a _
  exact hx a

private lemma box_integrable_of_continuousOn {d : ℕ} (lo hi : Fin d → ℝ)
    (hlo_hi : ∀ a : Fin d, lo a ≤ hi a)
    {Φ : (Fin d → ℝ) → ℝ} (hΦ : ContinuousOn Φ (boxSet lo hi)) :
    MeasureTheory.Integrable Φ (boxMeasure lo hi) := by
  let clamp : (Fin d → ℝ) → (Fin d → ℝ) :=
    fun x a => max (lo a) (min (hi a) (x a))
  have hclamp_cont : Continuous clamp :=
    continuous_pi fun a => continuous_const.max (continuous_const.min (continuous_apply a))
  have hclamp_mem : ∀ x : Fin d → ℝ, clamp x ∈ boxSet lo hi := by
    intro x a _
    refine ⟨le_max_left _ _, max_le (hlo_hi a) (min_le_left _ _)⟩
  have hclamp_eq : ∀ x ∈ boxSet lo hi, clamp x = x := by
    intro x hx
    ext a
    obtain ⟨h1, h2⟩ := hx a trivial
    dsimp only [clamp]
    rw [min_eq_right h2, max_eq_right h1]
  have hcomp_cont : Continuous (fun x => Φ (clamp x)) :=
    hΦ.comp_continuous hclamp_cont hclamp_mem
  have hne : (boxSet lo hi).Nonempty := ⟨lo, fun a _ => ⟨le_rfl, hlo_hi a⟩⟩
  have hcompact : IsCompact (boxSet lo hi) := isCompact_univ_pi fun _ => isCompact_Icc
  obtain ⟨C, hC⟩ := hcompact.exists_bound_of_continuousOn hΦ
  have hint_ext : MeasureTheory.Integrable (fun x => Φ (clamp x)) (boxMeasure lo hi) :=
    MeasureTheory.Integrable.of_bound hcomp_cont.aestronglyMeasurable C
      (Filter.Eventually.of_forall fun x => hC (clamp x) (hclamp_mem x))
  refine hint_ext.congr ?_
  filter_upwards [box_ae_mem lo hi] with x hx
  rw [hclamp_eq x hx]

private lemma box_fubini_slice {m : ℕ} (lo hi : Fin (m + 1) → ℝ)
    (hlo_hi : ∀ a, lo a ≤ hi a) (a : Fin (m + 1))
    {Φ : (Fin (m + 1) → ℝ) → ℝ} (hΦ : ContinuousOn Φ (boxSet lo hi)) :
    ∫ x, Φ x ∂(boxMeasure lo hi) =
      ∫ y : Fin m → ℝ, (∫ t in (lo a)..(hi a), Φ (a.insertNth t y))
        ∂(boxMeasure (fun j => lo (a.succAbove j)) (fun j => hi (a.succAbove j))) := by
  let μ : Fin (m + 1) → MeasureTheory.Measure ℝ :=
    fun b => MeasureTheory.volume.restrict (Set.Icc (lo b) (hi b))
  have hmp := (MeasureTheory.measurePreserving_piFinSuccAbove μ a).symm
  have hint : MeasureTheory.Integrable Φ (boxMeasure lo hi) :=
    box_integrable_of_continuousOn lo hi hlo_hi hΦ
  unfold boxMeasure
  rw [← hmp.integral_comp' Φ]
  have hint_prod : MeasureTheory.Integrable (fun p : ℝ × (Fin m → ℝ) =>
      Φ ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) a).symm p))
      ((μ a).prod (MeasureTheory.Measure.pi fun j => μ (a.succAbove j))) :=
    (hmp.integrable_comp_emb
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) a).symm.measurableEmbedding).mpr hint
  rw [MeasureTheory.integral_prod_symm _ hint_prod]
  refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
  dsimp only
  have h1 : (∫ t : ℝ, Φ ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) a).symm (t, y)) ∂(μ a)) =
      ∫ t in Set.Icc (lo a) (hi a), Φ (a.insertNth t y) := rfl
  rw [h1, MeasureTheory.integral_Icc_eq_integral_Ioc,
    ← intervalIntegral.integral_of_le (hlo_hi a)]

/-- **Exact `d`-Dimensional Continuum Box Witten-Laplacian Neumann Integration-by-Parts
(`wittenLaplacian_box_neumann_ibp`)**:
On any `d`-dimensional box `∏_{a=1}^d [lo_a, hi_a]` (`lo_a ≤ hi_a`), for a `C¹` potential `U`
and any `C²` test function `v` satisfying Neumann boundary conditions `∂_a v = 0` on the faces
`z_a = lo_a` and `z_a = hi_a`, Fubini slice decomposition and 1D Neumann integration by parts prove:
`∫_Box e^{-U(x)} v(x) (ℒ_U v)(x) dx = ∫_Box e^{-U(x)} (∑_a (∂_a v(x))²) dx`. -/
theorem wittenLaplacian_box_neumann_ibp {d : ℕ}
    (lo hi : Fin d → ℝ) (hlo_hi : ∀ a : Fin d, lo a ≤ hi a)
    (U : EuclideanSpace ℝ (Fin d) → ℝ)
    (dU : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)
    (hcU : ContinuousOn U (euclidBox lo hi))
    (hcdU : ∀ a : Fin d, ContinuousOn (fun z => dU z a) (euclidBox lo hi))
    (hU_deriv : ∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => U (z + t • stdBasisEuclid d a)) (dU z a) 0)
    (v : EuclideanSpace ℝ (Fin d) → ℝ)
    (dv d2v : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)
    (hcv : ContinuousOn v (euclidBox lo hi))
    (hcdv : ∀ a : Fin d, ContinuousOn (fun z => dv z a) (euclidBox lo hi))
    (hcd2v : ∀ a : Fin d, ContinuousOn (fun z => d2v z a) (euclidBox lo hi))
    (hv_deriv : ∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => v (z + t • stdBasisEuclid d a)) (dv z a) 0)
    (hv2_deriv : ∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => dv (z + t • stdBasisEuclid d a) a) (d2v z a) 0)
    (hneumann : ∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      (z a = lo a → dv z a = 0) ∧ (z a = hi a → dv z a = 0)) :
    ∫ x, Real.exp (-U (toEuclidVec x)) * v (toEuclidVec x) *
        wittenLaplacian dU dv d2v (toEuclidVec x) ∂(boxMeasure lo hi) =
      ∫ x, Real.exp (-U (toEuclidVec x)) *
        (∑ a : Fin d, (dv (toEuclidVec x) a) ^ 2) ∂(boxMeasure lo hi) := by
  have hmaps : Set.MapsTo toEuclidVec (boxSet lo hi) (euclidBox lo hi) :=
    fun _ hx => mem_euclidBox_toEuclidVec hx
  have hc_toE : ContinuousOn toEuclidVec (boxSet lo hi) := continuous_toEuclidVec.continuousOn
  have hc_exp : ContinuousOn (fun x => Real.exp (-U (toEuclidVec x))) (boxSet lo hi) :=
    Real.continuous_exp.comp_continuousOn (hcU.comp hc_toE hmaps).neg
  have hc_vx : ContinuousOn (fun x => v (toEuclidVec x)) (boxSet lo hi) :=
    hcv.comp hc_toE hmaps
  let termL : Fin d → (Fin d → ℝ) → ℝ := fun a x =>
    Real.exp (-U (toEuclidVec x)) * v (toEuclidVec x) *
      (-d2v (toEuclidVec x) a + dU (toEuclidVec x) a * dv (toEuclidVec x) a)
  let termR : Fin d → (Fin d → ℝ) → ℝ := fun a x =>
    Real.exp (-U (toEuclidVec x)) * (dv (toEuclidVec x) a) ^ 2
  have hc_termL : ∀ a : Fin d, ContinuousOn (termL a) (boxSet lo hi) := fun a =>
    (hc_exp.mul hc_vx).mul
      (((hcd2v a).comp hc_toE hmaps).neg.add
        (((hcdU a).comp hc_toE hmaps).mul ((hcdv a).comp hc_toE hmaps)))
  have hc_termR : ∀ a : Fin d, ContinuousOn (termR a) (boxSet lo hi) := fun a =>
    hc_exp.mul (((hcdv a).comp hc_toE hmaps).pow 2)
  have hlhs_expand :
      (fun x : Fin d → ℝ => Real.exp (-U (toEuclidVec x)) * v (toEuclidVec x) *
          wittenLaplacian dU dv d2v (toEuclidVec x)) =
        fun x => ∑ a : Fin d, termL a x := by
    ext x
    unfold wittenLaplacian
    dsimp only [termL]
    rw [← Finset.mul_sum]
    congr 1
    rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  have hrhs_expand :
      (fun x : Fin d → ℝ => Real.exp (-U (toEuclidVec x)) *
          (∑ a : Fin d, (dv (toEuclidVec x) a) ^ 2)) =
        fun x => ∑ a : Fin d, termR a x := by
    ext x
    dsimp only [termR]
    exact Finset.mul_sum _ _ _
  rw [hlhs_expand, hrhs_expand,
    MeasureTheory.integral_finsetSum Finset.univ
      (fun a _ => box_integrable_of_continuousOn lo hi hlo_hi (hc_termL a)),
    MeasureTheory.integral_finsetSum Finset.univ
      (fun a _ => box_integrable_of_continuousOn lo hi hlo_hi (hc_termR a))]
  refine Finset.sum_congr rfl fun a _ => ?_
  cases d with
  | zero => exact Fin.elim0 a
  | succ m =>
    rw [box_fubini_slice lo hi hlo_hi a (hc_termL a),
      box_fubini_slice lo hi hlo_hi a (hc_termR a)]
    let lo' : Fin m → ℝ := fun j => lo (a.succAbove j)
    let hi' : Fin m → ℝ := fun j => hi (a.succAbove j)
    refine MeasureTheory.integral_congr_ae ?_
    filter_upwards [box_ae_mem lo' hi'] with y hy
    let z : ℝ → EuclideanSpace ℝ (Fin (m + 1)) := fun t => toEuclidVec (a.insertNth t y)
    have hz_shift : ∀ t u : ℝ,
        z t + u • stdBasisEuclid (m + 1) a = z (t + u) := by
      intro t u
      ext k
      refine a.succAboveCases ?_ ?_ k
      · simp [z, toEuclidVec, stdBasisEuclid]
      · intro j
        have hne : a.succAbove j ≠ a := Fin.succAbove_ne a j
        simp [z, toEuclidVec, stdBasisEuclid, hne]
    have hz_mem : ∀ t ∈ Set.Icc (lo a) (hi a), z t ∈ euclidBox lo hi := by
      intro t ht k
      refine a.succAboveCases ?_ ?_ k
      · simpa [z] using ht
      · intro j
        simpa [z, lo', hi'] using hy j trivial
    have hz_cont : Continuous z := by
      have hz_eq : z = fun t : ℝ => z 0 + t • stdBasisEuclid (m + 1) a := by
        ext t k
        have h0t := hz_shift 0 t
        rw [zero_add] at h0t
        exact (congrArg (fun w : EuclideanSpace ℝ (Fin (m + 1)) => w k) h0t).symm
      rw [hz_eq]
      exact continuous_const.add (continuous_id.smul continuous_const)
    have hmaps_z : Set.MapsTo z (Set.Icc (lo a) (hi a)) (euclidBox lo hi) :=
      fun t ht => hz_mem t ht
    have hshift_deriv : ∀ (ψ : EuclideanSpace ℝ (Fin (m + 1)) → ℝ) {ψ' : ℝ} {t : ℝ},
        HasDerivAt (fun u : ℝ => ψ (z t + u • stdBasisEuclid (m + 1) a)) ψ' 0 →
        HasDerivAt (fun s : ℝ => ψ (z s)) ψ' t := by
      intro ψ ψ' t hd0
      let sub_t : ℝ → ℝ := fun s => s - t
      have hd1 : HasDerivAt (fun u : ℝ => ψ (z (t + u))) ψ' (sub_t t) := by
        dsimp only [sub_t]
        simpa only [hz_shift t, sub_self] using hd0
      have hsub : HasDerivAt sub_t 1 t :=
        ((hasDerivAt_id t).sub_const t).congr_deriv (by simp)
      have hcomp := HasDerivAt.comp t hd1 hsub
      have hfn : (fun u : ℝ => ψ (z (t + u))) ∘ sub_t = fun s => ψ (z s) := by
        ext s; simp [sub_t]
      rw [hfn, mul_one] at hcomp
      exact hcomp
    have hibp1d := (wittenLaplacian1D_neumann_integral_ibp
      (fun t => U (z t)) (fun t => dU (z t) a)
      (fun t => v (z t)) (fun t => dv (z t) a) (fun t => d2v (z t) a)
      (fun t => v (z t)) (fun t => dv (z t) a) (hlo_hi a)
      (fun t ht => hshift_deriv U (hU_deriv (z t) (hz_mem t ht) a))
      (fun t ht => hshift_deriv v (hv_deriv (z t) (hz_mem t ht) a))
      (fun t ht => hshift_deriv (fun w => dv w a) (hv2_deriv (z t) (hz_mem t ht) a))
      (fun t ht => hshift_deriv v (hv_deriv (z t) (hz_mem t ht) a))
      (hcU.comp hz_cont.continuousOn hmaps_z)
      ((hcdU a).comp hz_cont.continuousOn hmaps_z)
      (hcv.comp hz_cont.continuousOn hmaps_z)
      ((hcdv a).comp hz_cont.continuousOn hmaps_z)
      ((hcd2v a).comp hz_cont.continuousOn hmaps_z)
      (hcv.comp hz_cont.continuousOn hmaps_z)
      ((hcdv a).comp hz_cont.continuousOn hmaps_z)
      ((hneumann (z (lo a)) (hz_mem (lo a) ⟨le_rfl, hlo_hi a⟩) a).1 (by simp [z]))
      ((hneumann (z (hi a)) (hz_mem (hi a) ⟨hlo_hi a, le_rfl⟩) a).2 (by simp [z]))).2
    exact hibp1d

/-- Continuum scalar Witten-Laplacian Poincaré spectral gap `λ₁` on the mean-zero subspace of a
`d`-dimensional box `∏_{a=1}^d [lo_a, hi_a]` with Gibbs weight `e^{-U}`:
for every `C²` Neumann scalar test function `v` with zero Gibbs mean (`∫ e^{-U} v = 0`),
`λ₁ ∫ e^{-U} v² ≤ ∫ e^{-U} v (ℒ_U v)` (formulated directly in terms of the Witten differential
operator `wittenLaplacian dU dv d2v`, with zero pre-integrated Dirichlet / `hpoinc` assumption). -/
def ContinuumBoxMeanZeroSpectralGap {d : ℕ}
    (lo hi : Fin d → ℝ)
    (U : EuclideanSpace ℝ (Fin d) → ℝ)
    (dU : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)
    (lam1 : ℝ) : Prop :=
  ∀ (v : EuclideanSpace ℝ (Fin d) → ℝ) (dv d2v : EuclideanSpace ℝ (Fin d) → Fin d → ℝ),
    ContinuousOn v (euclidBox lo hi) →
    (∀ a : Fin d, ContinuousOn (fun z => dv z a) (euclidBox lo hi)) →
    (∀ a : Fin d, ContinuousOn (fun z => d2v z a) (euclidBox lo hi)) →
    (∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => v (z + t • stdBasisEuclid d a)) (dv z a) 0) →
    (∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => dv (z + t • stdBasisEuclid d a) a) (d2v z a) 0) →
    (∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      (z a = lo a → dv z a = 0) ∧ (z a = hi a → dv z a = 0)) →
    ∫ x, Real.exp (-U (toEuclidVec x)) * v (toEuclidVec x) ∂(boxMeasure lo hi) = 0 →
    lam1 * ∫ x, Real.exp (-U (toEuclidVec x)) * (v (toEuclidVec x)) ^ 2 ∂(boxMeasure lo hi) ≤
      ∫ x, Real.exp (-U (toEuclidVec x)) * v (toEuclidVec x) *
        wittenLaplacian dU dv d2v (toEuclidVec x) ∂(boxMeasure lo hi)

/-- **Unified `d`-Dimensional Continuum Box Poincaré–Cross-Hessian Theorem
(`theorem_4_1_continuum_box_poincare_cross_hessian`)**:
Chains Fréchet differentiability `HasFDerivAt g_θ (M z) z` + `d`-dimensional Neumann box
Witten-Laplacian integration by parts (`wittenLaplacian_box_neumann_ibp`) + continuum scalar
Witten-Laplacian spectral gap (`ContinuumBoxMeanZeroSpectralGap`) directly to the vector variance
bound `∫ e^{-U(x)} ‖g_θ(x) - μ‖² dx ≤ λ₁⁻¹ ∫ e^{-U(x)} ‖M(x)‖_F² dx`, with **zero `M_max`**
and **zero pre-integrated `hpoinc`**. -/
theorem theorem_4_1_continuum_box_poincare_cross_hessian
    {P d : ℕ}
    (lo hi : Fin d → ℝ) (hlo_hi : ∀ a : Fin d, lo a ≤ hi a)
    (U : EuclideanSpace ℝ (Fin d) → ℝ)
    (dU : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)
    (hcU : ContinuousOn U (euclidBox lo hi))
    (hcdU : ∀ a : Fin d, ContinuousOn (fun z => dU z a) (euclidBox lo hi))
    (hU_deriv : ∀ z ∈ euclidBox lo hi, ∀ a : Fin d,
      HasDerivAt (fun t : ℝ => U (z + t • stdBasisEuclid d a)) (dU z a) 0)
    (hprob : ∫ x, Real.exp (-U (toEuclidVec x)) ∂(boxMeasure lo hi) = 1)
    {lam1 : ℝ} (hlam1 : 0 < lam1)
    (hgap : ContinuumBoxMeanZeroSpectralGap lo hi U dU lam1)
    (g_θ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin P))
    (M : EuclideanSpace ℝ (Fin d) →
      (EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin P)))
    (d2g_θ : EuclideanSpace ℝ (Fin d) → Fin P → Fin d → ℝ)
    (hg_θ : ∀ z ∈ euclidBox lo hi, HasFDerivAt g_θ (M z) z)
    (hcg_θ : ContinuousOn g_θ (euclidBox lo hi))
    (hcM : ∀ (r : Fin P) (a : Fin d),
      ContinuousOn (fun z => crossHessianToMatrix (M z) r a) (euclidBox lo hi))
    (hcd2g_θ : ∀ (r : Fin P) (a : Fin d),
      ContinuousOn (fun z => d2g_θ z r a) (euclidBox lo hi))
    (hd2g_θ : ∀ z ∈ euclidBox lo hi, ∀ (r : Fin P) (a : Fin d),
      HasDerivAt
        (fun t : ℝ => crossHessianToMatrix (M (z + t • stdBasisEuclid d a)) r a)
        (d2g_θ z r a) 0)
    (hneumann : ∀ z ∈ euclidBox lo hi, ∀ (r : Fin P) (a : Fin d),
      (z a = lo a → crossHessianToMatrix (M z) r a = 0) ∧
      (z a = hi a → crossHessianToMatrix (M z) r a = 0)) :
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
  -- Coordinate projection continuity on EuclideanSpace ℝ (Fin P)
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
  -- Fréchet Cross-Hessian gives exact coordinate partials ∂_a (g_θ · r - μ r) = M_{r, a}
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
  -- 1. Zero Gibbs mean for every centered coordinate g_θ x r - μ r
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
  -- 2. Per-coordinate Witten-Laplacian spectral gap + d-dimensional Neumann box IBP
  have hcoord_poinc : ∀ r : Fin P,
      lam1 * ∫ x, Real.exp (-U (toEuclidVec x)) *
          (g_θ (toEuclidVec x) r - μ r) ^ 2 ∂(boxMeasure lo hi) ≤
        ∫ x, Real.exp (-U (toEuclidVec x)) *
          (∑ a : Fin d, crossHessianToMatrix (M (toEuclidVec x)) r a ^ 2) ∂(boxMeasure lo hi) := by
    intro r
    let vr : EuclideanSpace ℝ (Fin d) → ℝ := fun z => g_θ z r - μ r
    let dvr : EuclideanSpace ℝ (Fin d) → Fin d → ℝ := fun z a => crossHessianToMatrix (M z) r a
    let d2vr : EuclideanSpace ℝ (Fin d) → Fin d → ℝ := fun z a => d2g_θ z r a
    have hcvr : ContinuousOn vr (euclidBox lo hi) := (hcg_coord r).sub continuousOn_const
    have hspec := hgap vr dvr d2vr hcvr (fun a => hcM r a) (fun a => hcd2g_θ r a)
      (fun z hz a => hpartial z hz r a) (fun z hz a => hd2g_θ z hz r a)
      (fun z hz a => hneumann z hz r a) (hmean0 r)
    have hibp := wittenLaplacian_box_neumann_ibp lo hi hlo_hi U dU hcU hcdU hU_deriv
      vr dvr d2vr hcvr (fun a => hcM r a) (fun a => hcd2g_θ r a)
      (fun z hz a => hpartial z hz r a) (fun z hz a => hd2g_θ z hz r a)
      (fun z hz a => hneumann z hz r a)
    rwa [hibp] at hspec
  -- 3. Sum across r : Fin P to assemble vector L² variance and Frobenius Cross-Hessian norm squared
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
