module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.FDeriv.Symmetric
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic

/-!
# Chapter 3 — Discrete Holonomy, `fsHHd`, SGD Commutators, and Grokking Separation

Standalone Lean 4 formalisation of the exact Chapter 3 statements:
1. `theorem_3_1_exact_sgd_commutator_and_projection_hierarchy`:
   Exact finite-step SGD commutator identity `C = η (Δ_stale(B₂, θ, T_{B₁} θ) - Δ_stale(B₁, θ, T_{B₂} θ))`
   `= -η (Δ_{12} - Δ_{21})`, identical-batch cancellation `B₁ = B₂ ⇒ C = 0`, zero cross-staleness
   commutativity, and multistage orthogonal projection monotonicity `‖P_{U₀}(C)‖² ≤ ‖P_{U₁}(C)‖² ≤ ‖C‖²`.
2. `theorem_3_2_helmholtz_hodge_and_magnus_drift`:
   Finite-step SGD Helmholtz–Hodge decomposition (`fsHHd`) into conservative `SymZero` potential
   gradient plus divergence-free Frobenius-orthogonal non-conservative curl `(η / 2)[H₂, H₁]`,
   epoch-scale discrete Magnus drift identity, and concrete non-vanishing Binary CE witnesses for
   both `Real.tanh` and `relu`.
3. `theorem_3_3_commutativity_dichotomy_and_staircase`:
   Three-way finite-step Binary CE SGD commutativity dichotomy (Regimes 1–3) and two-stage
   commutator staircase (`U₀ ≤ U₁ ≤ E`) for both `Real.tanh` and `relu`.
4. `theorem_3_4_weight_decay_commutator_and_grokking_separation`:
   Exact weight-decayed commutator identity, zero-offset subspace invariance, and selective
   grokking separation (Regime 1 commutes for all `λ, η`; Regime 2 commutes at `λ = 0` and breaks
   commutativity for every `λ ≠ 0, η ≠ 0`) for both `Real.tanh` and `relu`.
-/

namespace Paper.Ch3

open Matrix
open Paper.Shared hiding sgdStep staleErr sgdComm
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

private lemma starProjection_eq_self_of_mem {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {U : Submodule ℝ E} {v : E} (hv : v ∈ U) :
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

private lemma norm_sq_proj_lt_of_not_mem {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {U : Submodule ℝ E} {v : E} (hv : v ∉ U) :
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

/-! ## Section 2: Helmholtz–Hodge Decomposition (`fsHHd`) & Discrete Magnus Drift (Theorem 3.2) -/

/-- Standard logistic sigmoid `σ_sig(z) = (1 + exp(-z))⁻¹`. -/
def sigmoid (z : ℝ) : ℝ := (1 + Real.exp (-z))⁻¹

/-- Derivative of `Real.tanh`: `1 - tanh(z)²`. -/
def tanhSlope (z : ℝ) : ℝ := 1 - Real.tanh z ^ 2

/-- Right-continuous subderivative of `relu`: `1` if `0 ≤ z` else `0`. -/
def reluRightSlope (z : ℝ) : ℝ := if 0 ≤ z then 1 else 0

private lemma sigmoid_eq_exp_div (z : ℝ) :
    sigmoid z = Real.exp z / (1 + Real.exp z) := by
  unfold sigmoid
  have hpos : (0 : ℝ) < Real.exp z := Real.exp_pos z
  have h1 : 1 + Real.exp (-z) = (1 + Real.exp z) / Real.exp z := by
    rw [Real.exp_neg, add_div, div_self hpos.ne', inv_eq_one_div, add_comm]
  rw [h1, inv_div]

private lemma sigmoid_zero : sigmoid 0 = 1 / 2 := by
  simp [sigmoid]
  norm_num

private lemma sigmoid_lt_one (z : ℝ) : sigmoid z < 1 := by
  rw [sigmoid_eq_exp_div, div_lt_one (by positivity)]
  linarith

private lemma sigmoid_gt_half_of_pos {z : ℝ} (hz : 0 < z) : 1 / 2 < sigmoid z := by
  rw [sigmoid_eq_exp_div]
  have h1 : 1 < Real.exp z := Real.one_lt_exp_iff.mpr hz
  rw [div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) (by positivity)]
  linarith

private lemma hasDerivAt_tanh (z : ℝ) : HasDerivAt Real.tanh (tanhSlope z) z := by
  have hdef : Real.tanh = fun t => Real.sinh t / Real.cosh t := by
    ext t; exact Real.tanh_eq_sinh_div_cosh t
  rw [hdef]
  have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
  have h := (Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hc
  refine h.congr_deriv ?_
  have hsq : Real.cosh z ^ 2 - Real.sinh z ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
  rw [tanhSlope, Real.tanh_eq_sinh_div_cosh]
  field_simp [hc]

private lemma tanh_pos_of_pos {z : ℝ} (hz : 0 < z) : 0 < Real.tanh z := by
  rw [Real.tanh_eq_sinh_div_cosh]
  have hsinh : 0 < Real.sinh z := by
    rw [Real.sinh_eq]
    have h1 : 1 < Real.exp z := Real.one_lt_exp_iff.mpr hz
    have h2 : Real.exp (-z) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    linarith
  exact div_pos hsinh (Real.cosh_pos z)

private lemma tanhSlope_pos (z : ℝ) : 0 < tanhSlope z := by
  rw [tanhSlope, Real.tanh_eq_sinh_div_cosh]
  have hc : 0 < Real.cosh z := Real.cosh_pos z
  have hsq : Real.cosh z ^ 2 - Real.sinh z ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
  rw [div_pow, sub_pos, div_lt_one (sq_pos_of_pos hc)]
  linarith

private lemma tanhSlope_lt_of_pos_lt {a b : ℝ} (ha : 0 < a) (hab : a < b) :
    tanhSlope b < tanhSlope a := by
  have hmono : StrictMono Real.tanh :=
    strictMono_of_deriv_pos fun x => by rw [(hasDerivAt_tanh x).deriv]; exact tanhSlope_pos x
  have hta : 0 < Real.tanh a := tanh_pos_of_pos ha
  have hlt : Real.tanh a < Real.tanh b := hmono hab
  unfold tanhSlope
  nlinarith

/-- Conservative BEA `SymZero` vector field `-(g₁ + g₂) - (η / 2)(H₁ g₁ + H₂ g₂)`. -/
def beaModFieldSymZero {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  -(g₁ θ + g₂ θ) - ((1 / 2 : ℝ) * η) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ))

/-- Non-conservative holonomy curl vector field `(η / 2)(H₂ g₁ - H₁ g₂)`. -/
def modFieldCurl {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  ((1 / 2 : ℝ) * η) • (H₂ θ (g₁ θ) - H₁ θ (g₂ θ))

/-- Two-batch BEA modified vector field `F_{21} = F_{SymZero} + F_{curl}`. -/
def beaModField21 {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  beaModFieldSymZero η g₁ g₂ H₁ H₂ θ + modFieldCurl η g₁ g₂ H₁ H₂ θ

/-- Exact conservative scalar potential `L̃_{SymZero}(θ) = L₁(θ) + L₂(θ) + (η / 4)(‖g₁‖² + ‖g₂‖²)`. -/
def beaSymZeroPotential {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) (L₁ L₂ : E → ℝ) (g₁ g₂ : E → E) (θ : E) : ℝ :=
  L₁ θ + L₂ θ + ((1 / 4 : ℝ) * η) * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)

/-- Frobenius inner product `⟨A, B⟩_F = tr(Aᵀ B)`. -/
def frobInner {p : ℕ} (A B : Matrix (Fin p) (Fin p) ℝ) : ℝ :=
  Matrix.trace (Aᵀ * B)

/-- Squared Frobenius norm `‖A‖_F² = tr(Aᵀ A)`. -/
def matFrobSq {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : ℝ :=
  frobInner A A

/-- Symmetric part `Sym(A) = (1/2)(A + Aᵀ)`. -/
def symPart {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : Matrix (Fin p) (Fin p) ℝ :=
  (1 / 2 : ℝ) • (A + Aᵀ)

/-- Skew-symmetric part `Skew(A) = (1/2)(A - Aᵀ)`. -/
def skewPart {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) : Matrix (Fin p) (Fin p) ℝ :=
  (1 / 2 : ℝ) • (A - Aᵀ)

/-- Standard basis vector `e_j` in `EuclideanSpace ℝ (Fin p)`. -/
def stdBasis (p : ℕ) (j : Fin p) : EuclideanSpace ℝ (Fin p) :=
  (WithLp.linearEquiv 2 ℝ (Fin p → ℝ)).symm (Pi.single j (1 : ℝ))

/-- Matrix representation of a CLM on `EuclideanSpace ℝ (Fin p)`. -/
def clmToMatrix {p : ℕ} (T : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)) :
    Matrix (Fin p) (Fin p) ℝ :=
  Matrix.of fun i j => T (stdBasis p j) i

def IsSymmCLM {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (T : E →L[ℝ] E) : Prop :=
  ∀ u v : E, inner ℝ (T u) v = inner ℝ u (T v)

def innerBilCLM (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] :
    E →L[ℝ] (E →L[ℝ] ℝ) where
  toFun z := innerSL ℝ z
  map_add' _ _ := by ext w; simp
  map_smul' _ _ := by ext w; simp
  cont := (innerSL ℝ : E →L⋆[ℝ] (E →L[ℝ] ℝ)).continuous

private lemma hasFDerivAt_norm_sq_comp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {g : E → E} {H : E →L[ℝ] E} {θ : E} (hg : HasFDerivAt g H θ) (hH : IsSymmCLM H) :
    HasFDerivAt (fun x => ‖g x‖ ^ 2) ((2 : ℝ) • innerSL ℝ (H (g θ))) θ := by
  have hin := HasFDerivAt.inner ℝ hg hg
  have hfn : (fun x => ‖g x‖ ^ 2) = fun x => inner ℝ (g x) (g x) := by
    ext x; exact (real_inner_self_eq_norm_sq _).symm
  rw [hfn]
  refine hin.congr_fderiv ?_
  ext w
  simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.prod_apply,
    fderivInnerCLM_apply, _root_.smul_apply, innerSL_apply_apply, smul_eq_mul]
  rw [hH (g θ) w, real_inner_comm (H w) (g θ)]
  ring

private lemma isSymmCLM_of_grad_on_open {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {L : E → ℝ} {g : E → E} {H : E → (E →L[ℝ] E)} {t : Set E} {θ : E}
    (ht : IsOpen t) (hθ : θ ∈ t)
    (hL : ∀ x ∈ t, HasFDerivAt L (innerSL ℝ (g x)) x) (hg : HasFDerivAt g (H θ) θ) :
    IsSymmCLM (H θ) := by
  intro u v
  have hev : ∀ᶠ x in 𝓝 θ, HasFDerivAt L (innerSL ℝ (g x)) x :=
    Filter.eventually_of_mem (ht.mem_nhds hθ) hL
  have hF' : HasFDerivAt (fun x => innerSL ℝ (g x)) ((innerBilCLM E).comp (H θ)) θ :=
    (innerBilCLM E).hasFDerivAt.comp θ hg
  have hsym := second_derivative_symmetric_of_eventually hev hF' u v
  simp only [ContinuousLinearMap.comp_apply, innerBilCLM, ContinuousLinearMap.coe_mk',
    LinearMap.coe_mk, AddHom.coe_mk, innerSL_apply_apply] at hsym
  rw [hsym, real_inner_comm]

private lemma third_deriv_symm_of_grad {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {g : E → E} {H : E → (E →L[ℝ] E)} {DH : E →L[ℝ] (E →L[ℝ] E)} {t : Set E} {θ₀ : E}
    (ht : IsOpen t) (hθ₀ : θ₀ ∈ t) (hg : ∀ θ ∈ t, HasFDerivAt g (H θ) θ)
    (hH_sym : ∀ θ ∈ t, IsSymmCLM (H θ)) (hH : HasFDerivAt H DH θ₀) (w u v : E) :
    inner ℝ (DH u w) v = inner ℝ (DH v w) u := by
  let ψ : E → ℝ := fun θ => inner ℝ (g θ) w
  let ψ' : E → (E →L[ℝ] ℝ) := fun θ => innerSL ℝ (H θ w)
  have hψ : ∀ᶠ θ in 𝓝 θ₀, HasFDerivAt ψ (ψ' θ) θ := by
    filter_upwards [ht.mem_nhds hθ₀] with θ hθ
    have hcomp := (innerSL ℝ w).hasFDerivAt.comp θ (hg θ hθ)
    convert hcomp using 1
    · ext x; simp only [ψ, Function.comp_def, innerSL_apply_apply, real_inner_comm]
    · ext x; simp only [ψ', ContinuousLinearMap.comp_apply, innerSL_apply_apply]
      rw [hH_sym θ hθ w x]
  let applyW : (E →L[ℝ] E) →L[ℝ] E := ContinuousLinearMap.apply ℝ E w
  have hψ' : HasFDerivAt ψ' ((innerBilCLM E).comp (applyW.comp DH)) θ₀ :=
    (innerBilCLM E).hasFDerivAt.comp θ₀ (applyW.hasFDerivAt.comp θ₀ hH)
  have hsym := second_derivative_symmetric_of_eventually hψ hψ' u v
  simpa [ContinuousLinearMap.comp_apply, applyW, innerBilCLM] using hsym

private lemma stdBasis_apply {p : ℕ} (j i : Fin p) :
    stdBasis p j i = if i = j then 1 else 0 := by
  change (Pi.single j (1 : ℝ) : Fin p → ℝ) i = if i = j then 1 else 0
  simp [Pi.single_apply]

private lemma stdBasis_inner_left {p : ℕ} (u : EuclideanSpace ℝ (Fin p)) (i : Fin p) :
    inner ℝ u (stdBasis p i) = u i := by
  rw [PiLp.inner_apply]
  have hterm : ∀ k : Fin p, inner ℝ (u k) (stdBasis p i k) = if k = i then u i else 0 := fun k => by
    rw [stdBasis_apply]; split_ifs with h <;> [subst h; skip] <;> simp
  simp_rw [hterm]; simp

private lemma euclid_eq_sum_stdBasis {p : ℕ} (v : EuclideanSpace ℝ (Fin p)) :
    v = ∑ k : Fin p, v k • stdBasis p k := by
  ext i; simp [stdBasis_apply]

private lemma clmToMatrix_comp {p : ℕ}
    (T₂ T₁ : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)) :
    clmToMatrix (T₂.comp T₁) = clmToMatrix T₂ * clmToMatrix T₁ := by
  ext i j
  simp only [clmToMatrix, Matrix.of_apply, ContinuousLinearMap.comp_apply, Matrix.mul_apply,
    ← stdBasis_inner_left]
  conv_lhs => rw [euclid_eq_sum_stdBasis (T₁ (stdBasis p j))]
  simp only [map_sum, map_smul, sum_inner, real_inner_smul_left]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← stdBasis_inner_left (T₁ (stdBasis p j)) k, mul_comm]

private lemma clmToMatrix_transpose_of_isSymm {p : ℕ}
    {T : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)} (hT : IsSymmCLM T) :
    (clmToMatrix T)ᵀ = clmToMatrix T := by
  ext i j
  simp only [clmToMatrix, Matrix.transpose_apply, Matrix.of_apply, ← stdBasis_inner_left]
  rw [hT (stdBasis p i) (stdBasis p j), real_inner_comm]

private lemma skew_trace_eq_zero {p : ℕ} {K : Matrix (Fin p) (Fin p) ℝ} (hK : Kᵀ = -K) :
    Matrix.trace K = 0 := by
  have h1 : Matrix.trace Kᵀ = Matrix.trace (-K) := congrArg Matrix.trace hK
  have htr : Matrix.trace Kᵀ = Matrix.trace K := by
    simp only [Matrix.trace, Matrix.diag, Matrix.transpose_apply]
  have hneg : Matrix.trace (-K) = -Matrix.trace K := by
    simp only [Matrix.trace, Matrix.diag, Matrix.neg_apply, Finset.sum_neg_distrib]
  linarith

private lemma frobInner_sym_skew_eq_zero {p : ℕ} {S K : Matrix (Fin p) (Fin p) ℝ}
    (hS : Sᵀ = S) (hK : Kᵀ = -K) : frobInner S K = 0 := by
  have htr : Matrix.trace (S * K) = Matrix.trace (K * S) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_comm _ _
  have hneg : Matrix.trace (S * K) = -Matrix.trace (K * S) := by
    have h1 : Matrix.trace ((S * K)ᵀ) = Matrix.trace (S * K) := by
      simp only [Matrix.trace, Matrix.diag, Matrix.transpose_apply]
    have h2 : (S * K)ᵀ = -(K * S) := by
      rw [Matrix.transpose_mul, hS, hK, Matrix.neg_mul]
    have h3 : Matrix.trace (-(K * S)) = -Matrix.trace (K * S) := by
      simp only [Matrix.trace, Matrix.diag, Matrix.neg_apply, Finset.sum_neg_distrib]
    rw [← h1, h2, h3]
  unfold frobInner; rw [hS]; linarith

private lemma matFrobSq_symPart_add_skewPart {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
    frobInner (symPart A) (skewPart A) = 0 ∧
    Matrix.trace (skewPart A) = 0 ∧
    matFrobSq A = matFrobSq (symPart A) + matFrobSq (skewPart A) := by
  have hS : (symPart A)ᵀ = symPart A := by
    ext i j; simp [symPart]; ring
  have hK : (skewPart A)ᵀ = -skewPart A := by
    ext i j; simp [skewPart]; ring
  have hadd : symPart A + skewPart A = A := by
    ext i j; simp [symPart, skewPart]; ring
  have hSK : frobInner (symPart A) (skewPart A) = 0 := frobInner_sym_skew_eq_zero hS hK
  have hKS : frobInner (skewPart A) (symPart A) = 0 := by
    have hcomm : frobInner (skewPart A) (symPart A) = frobInner (symPart A) (skewPart A) := by
      unfold frobInner Matrix.trace Matrix.diag
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_comm _ _
    rw [hcomm, hSK]
  refine ⟨hSK, skew_trace_eq_zero hK, ?_⟩
  unfold matFrobSq
  conv_lhs => rw [← hadd]
  unfold frobInner
  rw [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
    Matrix.trace_add, Matrix.trace_add, Matrix.trace_add]
  change frobInner (symPart A) (symPart A) + frobInner (symPart A) (skewPart A) +
      (frobInner (skewPart A) (symPart A) + frobInner (skewPart A) (skewPart A)) =
    frobInner (symPart A) (symPart A) + frobInner (skewPart A) (skewPart A)
  rw [hSK, hKS]; ring

/-- Reversal of a finite index sequence `f : Fin N → ι`. -/
def revSeq {N : ℕ} {ι : Type*} (f : Fin N → ι) : Fin N → ι := fun k => f (Fin.rev k)

/-- Recursive order-2 sequential Taylor truncation `Q_N(η, f, g, H, θ)`. -/
def order2SeqTrunc {E ι : Type*} [AddCommGroup E] [Module ℝ E] :
    ∀ {N : ℕ}, ℝ → (Fin N → ι) → (ι → E) → (ι → (E →ₗ[ℝ] E)) → E → E
  | 0, _, _, _, _, θ => θ
  | n + 1, η, f, g, H, θ =>
      order2SeqTrunc η (fun k : Fin n => f k.castSucc) g H θ
        - η • g (f (Fin.last n))
        + η ^ 2 • H (f (Fin.last n)) (∑ k : Fin n, g (f k.castSucc))

/-- Pairwise discrete Magnus Lie-bracket curl `C_{i, j} = H_j g_i - H_i g_j`. -/
def magnusPairCurl {E ι : Type*} [AddCommGroup E] [Module ℝ E]
    (g : ι → E) (H : ι → (E →ₗ[ℝ] E)) (i j : ι) : E :=
  H j (g i) - H i (g j)

/-- Epoch-scale antisymmetric discrete Magnus sum `∑_{a < b} (H_{f(b)} g_{f(a)} - H_{f(a)} g_{f(b)})`. -/
def magnusEpochCurl {E ι : Type*} [AddCommGroup E] [Module ℝ E] {N : ℕ}
    (f : Fin N → ι) (g : ι → E) (H : ι → (E →ₗ[ℝ] E)) : E :=
  ∑ a : Fin N, ∑ b : Fin N, if a < b then magnusPairCurl g H (f a) (f b) else 0

private lemma double_sum_lt_succ {E : Type*} [AddCommGroup E] [Module ℝ E]
    {n : ℕ} (F : Fin (n + 1) → Fin (n + 1) → E) :
    (∑ a : Fin (n + 1), ∑ b : Fin (n + 1), if a < b then F a b else 0) =
      (∑ a : Fin n, ∑ b : Fin n, if a < b then F a.castSucc b.castSucc else 0) +
        ∑ a : Fin n, F a.castSucc (Fin.last n) := by
  rw [Finset.sum_comm, Fin.sum_univ_castSucc]
  have hcast : ∀ b : Fin n,
      (∑ a : Fin (n + 1), if a < b.castSucc then F a b.castSucc else 0) =
        ∑ a : Fin n, if a < b then F a.castSucc b.castSucc else 0 := fun b => by
    rw [Fin.sum_univ_castSucc]
    have hnot : ¬ (Fin.last n < b.castSucc) := by
      rw [Fin.lt_def]; have := b.isLt; simp only [Fin.val_last, Fin.val_castSucc]; omega
    simp only [hnot, ↓reduceIte, add_zero]
    refine Finset.sum_congr rfl fun a _ => ?_
    have hiff : a.castSucc < b.castSucc ↔ a < b := by
      rw [Fin.lt_def, Fin.lt_def, Fin.val_castSucc, Fin.val_castSucc]
    simp only [hiff]
  have hlast :
      (∑ a : Fin (n + 1), if a < Fin.last n then F a (Fin.last n) else 0) =
        ∑ a : Fin n, F a.castSucc (Fin.last n) := by
    rw [Fin.sum_univ_castSucc]
    have hlt : ∀ a : Fin n, a.castSucc < Fin.last n := fun a => by rw [Fin.lt_def]; simp [a.isLt]
    simp [hlt]
  rw [Finset.sum_congr rfl (fun b _ => hcast b), hlast, Finset.sum_comm]

private lemma order2SeqTrunc_eq_double_sum {E ι : Type*} [AddCommGroup E] [Module ℝ E] :
    ∀ {N : ℕ} (η : ℝ) (f : Fin N → ι) (g : ι → E) (H : ι → (E →ₗ[ℝ] E)) (θ : E),
      order2SeqTrunc η f g H θ =
        θ - η • (∑ a : Fin N, g (f a))
          + η ^ 2 • (∑ a : Fin N, ∑ b : Fin N, if a < b then H (f b) (g (f a)) else 0)
  | 0, _, _, _, _, _ => by simp [order2SeqTrunc]
  | n + 1, η, f, g, H, θ => by
      rw [order2SeqTrunc, order2SeqTrunc_eq_double_sum η (fun k : Fin n => f k.castSucc) g H θ,
        double_sum_lt_succ (fun a b => H (f b) (g (f a))),
        Fin.sum_univ_castSucc (fun a => g (f a)), map_sum]
      module

private lemma order2SeqTrunc_sub_rev_eq_magnus {E ι : Type*} [AddCommGroup E] [Module ℝ E]
    {N : ℕ} (η : ℝ) (f : Fin N → ι) (g : ι → E) (H : ι → (E →ₗ[ℝ] E)) (θ : E) :
    order2SeqTrunc η f g H θ - order2SeqTrunc η (revSeq f) g H θ =
      η ^ 2 • magnusEpochCurl f g H := by
  rw [order2SeqTrunc_eq_double_sum, order2SeqTrunc_eq_double_sum]
  have hsum1 : (∑ a : Fin N, g (revSeq f a)) = ∑ a : Fin N, g (f a) := by
    simpa [revSeq] using Equiv.sum_comp Fin.revPerm (fun a => g (f a))
  have hsum2 :
      (∑ a : Fin N, ∑ b : Fin N, if a < b then H (revSeq f b) (g (revSeq f a)) else 0) =
        ∑ a : Fin N, ∑ b : Fin N, if a < b then H (f a) (g (f b)) else 0 := by
    rw [← Equiv.sum_comp Fin.revPerm]
    have hinner : ∀ a : Fin N,
        (∑ b : Fin N,
          if Fin.revPerm a < b then H (revSeq f b) (g (revSeq f (Fin.revPerm a))) else 0) =
          ∑ b : Fin N, if b < a then H (f b) (g (f a)) else 0 := fun a => by
      rw [← Equiv.sum_comp Fin.revPerm]
      refine Finset.sum_congr rfl fun b _ => ?_
      simp [revSeq, Fin.rev_lt_rev]
    simp_rw [hinner]
    rw [Finset.sum_comm]
  rw [hsum1, hsum2]
  have hdiff :
      (∑ a : Fin N, ∑ b : Fin N, if a < b then H (f b) (g (f a)) else 0) -
        (∑ a : Fin N, ∑ b : Fin N, if a < b then H (f a) (g (f b)) else 0) =
      magnusEpochCurl f g H := by
    unfold magnusEpochCurl magnusPairCurl
    simp_rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    split_ifs <;> simp
  calc (θ - η • (∑ a : Fin N, g (f a)) +
          η ^ 2 • (∑ a : Fin N, ∑ b : Fin N, if a < b then H (f b) (g (f a)) else 0)) -
        (θ - η • (∑ a : Fin N, g (f a)) +
          η ^ 2 • (∑ a : Fin N, ∑ b : Fin N, if a < b then H (f a) (g (f b)) else 0))
      = η ^ 2 • ((∑ a : Fin N, ∑ b : Fin N, if a < b then H (f b) (g (f a)) else 0) -
          (∑ a : Fin N, ∑ b : Fin N, if a < b then H (f a) (g (f b)) else 0)) := by module
    _ = η ^ 2 • magnusEpochCurl f g H := by rw [hdiff]

/-- Exact gradient of the 2D Binary CE `Real.tanh` loss `log(1 + exp(a * tanh(w * x)))` at `(0, 1)`. -/
def tanh2dGrad0 (x : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![x / 2, 0]

/-- Exact Hessian of the 2D Binary CE `Real.tanh` loss at `(0, 1)`. -/
def tanh2dHess0 (x : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![x ^ 2 / 4, x / 2; x / 2, 0]

/-- Exact gradient of the 2D Binary CE `relu` loss `log(1 + exp(a * relu(w * x)))` at `(1, 0)` (`x > 0`). -/
def relu2dGrad0 (x : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, x / 2]

/-- Exact Hessian of the 2D Binary CE `relu` loss at `(1, 0)` (`x > 0`). -/
def relu2dHess0 (x : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![0, x / 2; x / 2, x ^ 2 / 4]

private lemma sum_pairs_diff_fin (N : ℕ) :
    (∑ a : Fin N, ∑ b : Fin N, if a < b then ((b : ℝ) - (a : ℝ)) else 0) =
      (N : ℝ) * ((N : ℝ) ^ 2 - 1) / 6 := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [double_sum_lt_succ (fun a b : Fin (n + 1) => (b : ℝ) - (a : ℝ))]
    have h1 : (∑ a : Fin n, ∑ b : Fin n, if a < b then ((b.castSucc : ℝ) - (a.castSucc : ℝ)) else 0) =
        (n : ℝ) * ((n : ℝ) ^ 2 - 1) / 6 := by
      simpa using ih
    have h2 : (∑ a : Fin n, ((Fin.last n : ℝ) - (a.castSucc : ℝ))) = (n : ℝ) * ((n : ℝ) + 1) / 2 := by
      have hsum_nat : (∑ a : Fin n, (a : ℝ)) = (n : ℝ) * ((n : ℝ) - 1) / 2 := by
        clear ih h1
        induction n with
        | zero => simp
        | succ k ihk =>
          rw [Fin.sum_univ_castSucc]
          simp only [Fin.val_castSucc, Fin.val_last, Nat.cast_add, Nat.cast_one]
          rw [ihk]; ring
      simp only [Fin.val_last, Fin.val_castSucc, Finset.sum_sub_distrib, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hsum_nat]
      ring
    rw [h1, h2]
    push_cast
    ring

def matToLin2 (M : Matrix (Fin 2) (Fin 2) ℝ) :
    EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] EuclideanSpace ℝ (Fin 2) where
  toFun v := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm (M *ᵥ v.ofLp)
  map_add' u v := by ext i; simp [Matrix.mulVec_add]
  map_smul' c v := by ext i; simp [Matrix.mulVec_smul]

/-- **Theorem 3.2 (Finite-Step SGD Helmholtz–Hodge Decomposition `fsHHd` & Epoch Magnus Drift)**:
1. For any `C³` losses `L₁, L₂` on `EuclideanSpace ℝ (Fin p)` near `θ₀` and any `η : ℝ`,
   `beaModField21 = beaModFieldSymZero + modFieldCurl`, where `beaModFieldSymZero` is the exact
   negative gradient of `beaSymZeroPotential`, the Jacobian `J_21 = J_sym + J_curl` splits
   Frobenius-orthogonally (`frobInner (symPart J) (skewPart J) = 0`,
   `matFrobSq J = matFrobSq (symPart J) + matFrobSq (skewPart J)`), and `skewPart J` equals
   `(η / 2)[H₂, H₁]` (all 3rd derivatives cancel by Schwarz) and is trace-free / divergence-free.
2. Over an epoch of `N` batches, `order2SeqTrunc η f - order2SeqTrunc η (revSeq f) = η² • magnusEpochCurl f`.
3. For BOTH `Real.tanh` and `relu` under exact Binary Cross-Entropy loss with `η > 0` and `N ≥ 2`
   ordered batches `x_k = 1 + k`, the Lie bracket `[H₂, H₁]` is strictly non-zero and the epoch
   Magnus drift is strictly non-zero with coherent `≥ (1/8) N(N² - 1)/6` lower bound. -/
theorem theorem_3_2_helmholtz_hodge_and_magnus_drift
    {p : ℕ} (η : ℝ)
    {L₁ L₂ : EuclideanSpace ℝ (Fin p) → ℝ}
    {g₁ g₂ : EuclideanSpace ℝ (Fin p) → EuclideanSpace ℝ (Fin p)}
    {H₁ H₂ : EuclideanSpace ℝ (Fin p) →
      (EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))}
    {DH₁ DH₂ : EuclideanSpace ℝ (Fin p) →L[ℝ]
      (EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))}
    {s : Set (EuclideanSpace ℝ (Fin p))} {θ₀ : EuclideanSpace ℝ (Fin p)}
    (hs : s ∈ 𝓝 θ₀)
    (hL₁ : ∀ θ ∈ s, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ)
    (hL₂ : ∀ θ ∈ s, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ)
    (hg₁ : ∀ θ ∈ s, HasFDerivAt g₁ (H₁ θ) θ)
    (hg₂ : ∀ θ ∈ s, HasFDerivAt g₂ (H₂ θ) θ)
    (hH₁ : HasFDerivAt H₁ DH₁ θ₀) (hH₂ : HasFDerivAt H₂ DH₂ θ₀)
    {E ι : Type*} [AddCommGroup E] [Module ℝ E] {N : ℕ}
    (f : Fin N → ι) (ge : ι → E) (He : ι → (E →ₗ[ℝ] E)) (θe : E) :
    -- Part 1: fsHHd conservative potential + Frobenius-orthogonal Jacobian with Schwarz cancellation
    (HasFDerivAt (beaSymZeroPotential η L₁ L₂ g₁ g₂)
        (-innerSL ℝ (beaModFieldSymZero η g₁ g₂
          (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap) θ₀)) θ₀ ∧
      ∃ J_sym J_curl : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p),
        HasFDerivAt
          (beaModFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
          J_sym θ₀ ∧
        HasFDerivAt
          (modFieldCurl η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
          J_curl θ₀ ∧
        HasFDerivAt
          (beaModField21 η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
          (J_sym + J_curl) θ₀ ∧
        (clmToMatrix J_sym)ᵀ = clmToMatrix J_sym ∧
        skewPart (clmToMatrix (J_sym + J_curl)) =
          ((1 / 2 : ℝ) * η) •
            (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) -
              clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) ∧
        frobInner (symPart (clmToMatrix (J_sym + J_curl)))
          (skewPart (clmToMatrix (J_sym + J_curl))) = 0 ∧
        Matrix.trace (skewPart (clmToMatrix (J_sym + J_curl))) = 0 ∧
        matFrobSq (clmToMatrix (J_sym + J_curl)) =
          matFrobSq (symPart (clmToMatrix (J_sym + J_curl))) +
          matFrobSq (skewPart (clmToMatrix (J_sym + J_curl)))) ∧
    -- Part 2: Exact epoch-scale discrete Magnus drift identity
    (order2SeqTrunc η f ge He θe - order2SeqTrunc η (revSeq f) ge He θe =
      η ^ 2 • magnusEpochCurl f ge He) ∧
    -- Part 3: Concrete non-vanishing curl & Θ(N²) Magnus drift for both tanh and relu
    (0 < η → 2 ≤ N →
      let x : Fin N → ℝ := fun k => 1 + (k : ℝ)
      let M_tanh := magnusEpochCurl x tanh2dGrad0 (fun t => matToLin2 (tanh2dHess0 t))
      let M_relu := magnusEpochCurl x relu2dGrad0 (fun t => matToLin2 (relu2dHess0 t))
      (((1 / 2 : ℝ) * η) • (tanh2dHess0 2 * tanh2dHess0 1 - tanh2dHess0 1 * tanh2dHess0 2) ≠ 0 ∧
        (1 / 8 : ℝ) * ((N : ℝ) * ((N : ℝ) ^ 2 - 1) / 6) ≤ M_tanh 0 ∧ M_tanh ≠ 0) ∧
      (((1 / 2 : ℝ) * η) • (relu2dHess0 2 * relu2dHess0 1 - relu2dHess0 1 * relu2dHess0 2) ≠ 0 ∧
        (1 / 8 : ℝ) * ((N : ℝ) * ((N : ℝ) ^ 2 - 1) / 6) ≤ M_relu 1 ∧ M_relu ≠ 0)) := by
  -- Part 1 proof
  let Ep := EuclideanSpace ℝ (Fin p)
  let t : Set Ep := interior s
  have ht_open : IsOpen t := isOpen_interior
  have hθ₀_t : θ₀ ∈ t := mem_interior_iff_mem_nhds.mpr hs
  have hL₁_t : ∀ θ ∈ t, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ := fun θ hθ => hL₁ θ (interior_subset hθ)
  have hL₂_t : ∀ θ ∈ t, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ := fun θ hθ => hL₂ θ (interior_subset hθ)
  have hg₁_t : ∀ θ ∈ t, HasFDerivAt g₁ (H₁ θ) θ := fun θ hθ => hg₁ θ (interior_subset hθ)
  have hg₂_t : ∀ θ ∈ t, HasFDerivAt g₂ (H₂ θ) θ := fun θ hθ => hg₂ θ (interior_subset hθ)
  have hSym₁ : ∀ θ ∈ t, IsSymmCLM (H₁ θ) := fun θ hθ => isSymmCLM_of_grad_on_open ht_open hθ hL₁_t (hg₁_t θ hθ)
  have hSym₂ : ∀ θ ∈ t, IsSymmCLM (H₂ θ) := fun θ hθ => isSymmCLM_of_grad_on_open ht_open hθ hL₂_t (hg₂_t θ hθ)
  have hSym₁₀ : IsSymmCLM (H₁ θ₀) := hSym₁ θ₀ hθ₀_t
  have hSym₂₀ : IsSymmCLM (H₂ θ₀) := hSym₂ θ₀ hθ₀_t
  have hD3₁ : ∀ w u v : Ep, inner ℝ (DH₁ u w) v = inner ℝ (DH₁ v w) u :=
    third_deriv_symm_of_grad ht_open hθ₀_t hg₁_t hSym₁ hH₁
  have hD3₂ : ∀ w u v : Ep, inner ℝ (DH₂ u w) v = inner ℝ (DH₂ v w) u :=
    third_deriv_symm_of_grad ht_open hθ₀_t hg₂_t hSym₂ hH₂
  have hpot : HasFDerivAt (beaSymZeroPotential η L₁ L₂ g₁ g₂)
      (-innerSL ℝ (beaModFieldSymZero η g₁ g₂
        (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap) θ₀)) θ₀ := by
    have h1 := hasFDerivAt_norm_sq_comp (hg₁_t θ₀ hθ₀_t) hSym₁₀
    have h2 := hasFDerivAt_norm_sq_comp (hg₂_t θ₀ hθ₀_t) hSym₂₀
    have hfull := ((hL₁_t θ₀ hθ₀_t).fun_add (hL₂_t θ₀ hθ₀_t)).fun_add
      ((h1.fun_add h2).const_mul ((1 / 4 : ℝ) * η))
    refine hfull.congr_fderiv ?_
    ext w
    simp only [_root_.neg_apply, _root_.add_apply,
      _root_.smul_apply, innerSL_apply_apply, smul_eq_mul, beaModFieldSymZero,
      ContinuousLinearMap.coe_coe, inner_sub_left, inner_neg_left, inner_add_left,
      real_inner_smul_left]
    ring
  let Bil : (Ep →L[ℝ] Ep) →L[ℝ] Ep →L[ℝ] Ep := ContinuousLinearMap.id ℝ (Ep →L[ℝ] Ep)
  have hg₁₀ := hg₁_t θ₀ hθ₀_t
  have hg₂₀ := hg₂_t θ₀ hθ₀_t
  have d11 := Bil.hasFDerivAt_of_bilinear hH₁ hg₁₀
  have d22 := Bil.hasFDerivAt_of_bilinear hH₂ hg₂₀
  have d21 := Bil.hasFDerivAt_of_bilinear hH₂ hg₁₀
  have d12 := Bil.hasFDerivAt_of_bilinear hH₁ hg₂₀
  let J11 := Bil.precompR Ep (H₁ θ₀) (H₁ θ₀) + Bil.precompL Ep DH₁ (g₁ θ₀)
  let J22 := Bil.precompR Ep (H₂ θ₀) (H₂ θ₀) + Bil.precompL Ep DH₂ (g₂ θ₀)
  let J21 := Bil.precompR Ep (H₂ θ₀) (H₁ θ₀) + Bil.precompL Ep DH₂ (g₁ θ₀)
  let J12 := Bil.precompR Ep (H₁ θ₀) (H₂ θ₀) + Bil.precompL Ep DH₁ (g₂ θ₀)
  let J_sym : Ep →L[ℝ] Ep := -(H₁ θ₀ + H₂ θ₀) - ((1 / 2 : ℝ) * η) • (J11 + J22)
  let J_curl : Ep →L[ℝ] Ep := ((1 / 2 : ℝ) * η) • (J21 - J12)
  have hFsym : HasFDerivAt
      (beaModFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      J_sym θ₀ := by
    refine (((hg₁₀.fun_add hg₂₀).fun_neg).fun_sub
      ((d11.fun_add d22).const_smul ((1 / 2 : ℝ) * η))).congr_fderiv ?_
    ext u; rfl
  have hFcurl : HasFDerivAt
      (modFieldCurl η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      J_curl θ₀ := by
    refine ((d21.fun_sub d12).const_smul ((1 / 2 : ℝ) * η)).congr_fderiv ?_
    ext u; rfl
  have hJsym_isSymm : IsSymmCLM J_sym := by
    intro u v
    have h11 : inner ℝ (J11 u) v = inner ℝ u (J11 v) := by
      change inner ℝ (H₁ θ₀ (H₁ θ₀ u) + DH₁ u (g₁ θ₀)) v =
        inner ℝ u (H₁ θ₀ (H₁ θ₀ v) + DH₁ v (g₁ θ₀))
      rw [inner_add_left, inner_add_right,
        hSym₁₀ (H₁ θ₀ u) v, hSym₁₀ u (H₁ θ₀ v), hD3₁ (g₁ θ₀) u v, real_inner_comm (DH₁ v (g₁ θ₀)) u]
    have h22 : inner ℝ (J22 u) v = inner ℝ u (J22 v) := by
      change inner ℝ (H₂ θ₀ (H₂ θ₀ u) + DH₂ u (g₂ θ₀)) v =
        inner ℝ u (H₂ θ₀ (H₂ θ₀ v) + DH₂ v (g₂ θ₀))
      rw [inner_add_left, inner_add_right,
        hSym₂₀ (H₂ θ₀ u) v, hSym₂₀ u (H₂ θ₀ v), hD3₂ (g₂ θ₀) u v, real_inner_comm (DH₂ v (g₂ θ₀)) u]
    simp only [J_sym, _root_.sub_apply, _root_.neg_apply,
      _root_.add_apply, _root_.smul_apply, inner_sub_left, inner_sub_right,
      inner_neg_left, inner_neg_right, inner_add_left, inner_add_right, real_inner_smul_left,
      real_inner_smul_right]
    rw [hSym₁₀ u v, hSym₂₀ u v, h11, h22]
  have hJsym_T : (clmToMatrix J_sym)ᵀ = clmToMatrix J_sym := clmToMatrix_transpose_of_isSymm hJsym_isSymm
  have hskew_eq : skewPart (clmToMatrix (J_sym + J_curl)) =
      ((1 / 2 : ℝ) * η) •
        (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) - clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) := by
    have hD3_sym : IsSymmCLM (Bil.precompL Ep DH₂ (g₁ θ₀) - Bil.precompL Ep DH₁ (g₂ θ₀)) := by
      intro u v
      change inner ℝ (DH₂ u (g₁ θ₀) - DH₁ u (g₂ θ₀)) v =
        inner ℝ u (DH₂ v (g₁ θ₀) - DH₁ v (g₂ θ₀))
      rw [inner_sub_left, inner_sub_right,
        hD3₂ (g₁ θ₀) u v, real_inner_comm (DH₂ v (g₁ θ₀)) u,
        hD3₁ (g₂ θ₀) u v, real_inner_comm (DH₁ v (g₂ θ₀)) u]
    have hM1T : (clmToMatrix (H₁ θ₀))ᵀ = clmToMatrix (H₁ θ₀) := clmToMatrix_transpose_of_isSymm hSym₁₀
    have hM2T : (clmToMatrix (H₂ θ₀))ᵀ = clmToMatrix (H₂ θ₀) := clmToMatrix_transpose_of_isSymm hSym₂₀
    have hD3T := clmToMatrix_transpose_of_isSymm hD3_sym
    have hdecomp : clmToMatrix (J_sym + J_curl) =
        (clmToMatrix J_sym + ((1 / 2 : ℝ) * η) •
          clmToMatrix (Bil.precompL Ep DH₂ (g₁ θ₀) - Bil.precompL Ep DH₁ (g₂ θ₀))) +
        ((1 / 2 : ℝ) * η) •
          (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) - clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) := by
      rw [← clmToMatrix_comp (H₂ θ₀) (H₁ θ₀), ← clmToMatrix_comp (H₁ θ₀) (H₂ θ₀)]
      ext i j
      change (J_sym (stdBasis p j) i + ((1 / 2 : ℝ) * η) *
          ((H₂ θ₀ (H₁ θ₀ (stdBasis p j)) i + DH₂ (stdBasis p j) (g₁ θ₀) i) -
           (H₁ θ₀ (H₂ θ₀ (stdBasis p j)) i + DH₁ (stdBasis p j) (g₂ θ₀) i))) =
        (J_sym (stdBasis p j) i + ((1 / 2 : ℝ) * η) *
          (DH₂ (stdBasis p j) (g₁ θ₀) i - DH₁ (stdBasis p j) (g₂ θ₀) i)) +
        ((1 / 2 : ℝ) * η) *
          (H₂ θ₀ (H₁ θ₀ (stdBasis p j)) i - H₁ θ₀ (H₂ θ₀ (stdBasis p j)) i)
      ring
    rw [hdecomp]
    ext i j
    have h1 := congrArg (fun M => M i j) hJsym_T
    have h2 := congrArg (fun M => M i j) hD3T
    have h3 : (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀)) j i =
        (clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) i j := by
      have hT : (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀))ᵀ =
          clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀) := by
        rw [Matrix.transpose_mul, hM1T, hM2T]
      exact congrArg (fun M => M i j) hT
    have h4 : (clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) j i =
        (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀)) i j := by
      have hT : (clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀))ᵀ =
          clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) := by
        rw [Matrix.transpose_mul, hM1T, hM2T]
      exact congrArg (fun M => M i j) hT
    simp only [skewPart, Matrix.smul_apply, Matrix.sub_apply, Matrix.add_apply,
      Matrix.transpose_apply, smul_eq_mul] at h1 h2 ⊢
    rw [h1, h2, h3, h4]
    ring
  have hpyth := matFrobSq_symPart_add_skewPart (clmToMatrix (J_sym + J_curl))
  refine ⟨⟨hpot, J_sym, J_curl, hFsym, hFcurl, hFsym.fun_add hFcurl,
      hJsym_T, hskew_eq, hpyth.1, hpyth.2.1, hpyth.2.2⟩,
    order2SeqTrunc_sub_rev_eq_magnus η f ge He θe, ?_⟩
  -- Part 3 proof: concrete tanh & relu witnesses
  intro hη hN
  have hNpos : (0 : ℝ) < (N : ℝ) * ((N : ℝ) ^ 2 - 1) / 6 := by
    have hN2 : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    nlinarith
  have hcomm_tanh_ne :
      ((1 / 2 : ℝ) * η) • (tanh2dHess0 2 * tanh2dHess0 1 - tanh2dHess0 1 * tanh2dHess0 2) ≠ 0 := by
    intro h0
    have h01 := congrArg (fun M => M 0 1) h0
    simp only [Matrix.smul_apply, Matrix.sub_apply, Matrix.zero_apply, Matrix.mul_apply,
      Fin.sum_univ_two, tanh2dHess0, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val_fin_one, smul_eq_mul] at h01
    linarith
  have hcomm_relu_ne :
      ((1 / 2 : ℝ) * η) • (relu2dHess0 2 * relu2dHess0 1 - relu2dHess0 1 * relu2dHess0 2) ≠ 0 := by
    intro h0
    have h01 := congrArg (fun M => M 0 1) h0
    simp only [Matrix.smul_apply, Matrix.sub_apply, Matrix.zero_apply, Matrix.mul_apply,
      Fin.sum_univ_two, relu2dHess0, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val_fin_one, smul_eq_mul] at h01
    linarith
  let x : Fin N → ℝ := fun k => 1 + (k : ℝ)
  have hsum_apply : ∀ (v : Fin N → EuclideanSpace ℝ (Fin 2)) (i : Fin 2),
      (∑ k : Fin N, v k) i = ∑ k : Fin N, v k i := by
    intro v i
    change WithLp.ofLp (∑ k : Fin N, v k) i = _
    rw [WithLp.ofLp_sum, Finset.sum_apply]
  have htanh_coord :
      (magnusEpochCurl x tanh2dGrad0 (fun t => matToLin2 (tanh2dHess0 t))) 0 =
        ∑ a : Fin N, ∑ b : Fin N, if a < b then (1 / 8 : ℝ) * x a * x b * (x b - x a) else 0 := by
    unfold magnusEpochCurl magnusPairCurl
    rw [hsum_apply]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hsum_apply]
    refine Finset.sum_congr rfl fun b _ => ?_
    split_ifs with hlt
    · change (tanh2dHess0 (x b) *ᵥ (tanh2dGrad0 (x a)).ofLp) 0 -
        (tanh2dHess0 (x a) *ᵥ (tanh2dGrad0 (x b)).ofLp) 0 = _
      simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_two, tanh2dHess0, tanh2dGrad0,
        Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]
      change ((x b ^ 2 / 4) * (x a / 2) + (x b / 2) * 0) -
        ((x a ^ 2 / 4) * (x b / 2) + (x a / 2) * 0) = _
      ring
    · rfl
  have hrelu_coord :
      (magnusEpochCurl x relu2dGrad0 (fun t => matToLin2 (relu2dHess0 t))) 1 =
        ∑ a : Fin N, ∑ b : Fin N, if a < b then (1 / 8 : ℝ) * x a * x b * (x b - x a) else 0 := by
    unfold magnusEpochCurl magnusPairCurl
    rw [hsum_apply]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hsum_apply]
    refine Finset.sum_congr rfl fun b _ => ?_
    split_ifs with hlt
    · change (relu2dHess0 (x b) *ᵥ (relu2dGrad0 (x a)).ofLp) 1 -
        (relu2dHess0 (x a) *ᵥ (relu2dGrad0 (x b)).ofLp) 1 = _
      simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_two, relu2dHess0, relu2dGrad0,
        Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]
      change ((x b / 2) * 0 + (x b ^ 2 / 4) * (x a / 2)) -
        ((x a / 2) * 0 + (x a ^ 2 / 4) * (x b / 2)) = _
      ring
    · rfl
  have hlb : (1 / 8 : ℝ) * ((N : ℝ) * ((N : ℝ) ^ 2 - 1) / 6) ≤
      ∑ a : Fin N, ∑ b : Fin N, if a < b then (1 / 8 : ℝ) * x a * x b * (x b - x a) else 0 := by
    rw [← sum_pairs_diff_fin N, Finset.mul_sum]
    refine Finset.sum_le_sum fun a _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun b _ => ?_
    split_ifs with hlt
    · have hxa : 1 ≤ x a := by simp only [x]; linarith [Nat.cast_nonneg (α := ℝ) a.val]
      have hxb : 1 ≤ x b := by simp only [x]; linarith [Nat.cast_nonneg (α := ℝ) b.val]
      have hdiff : x b - x a = (b : ℝ) - (a : ℝ) := by simp only [x]; ring
      have hdiff_pos : 0 < (b : ℝ) - (a : ℝ) := by
        have : (a : ℝ) < (b : ℝ) := Nat.cast_lt.mpr hlt
        linarith
      have hprod : 1 ≤ x a * x b := by nlinarith
      rw [hdiff]
      nlinarith
    · simp
  refine ⟨⟨hcomm_tanh_ne, htanh_coord ▸ hlb, ?_⟩, ⟨hcomm_relu_ne, hrelu_coord ▸ hlb, ?_⟩⟩
  · intro h0
    have hval : (magnusEpochCurl x tanh2dGrad0 (fun t => matToLin2 (tanh2dHess0 t))) 0 = 0 := by
      rw [h0]; rfl
    linarith [htanh_coord ▸ hlb]
  · intro h0
    have hval : (magnusEpochCurl x relu2dGrad0 (fun t => matToLin2 (relu2dHess0 t))) 1 = 0 := by
      rw [h0]; rfl
    linarith [hrelu_coord ▸ hlb]

/-! ### Section 2B: Finite-Step `sgdStep` BEA Link, Non-Existence of Scalar Potential, Closed-Loop Circulation, and Differentiated BCE `tanh`/`relu` Witnesses -/

/-- Reversed-order two-batch BEA modified vector field `F_{12}^{BEA} = F_{SymZero}^{BEA} - F_{curl}`. -/
def beaModField12 {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  beaModFieldSymZero η g₁ g₂ H₁ H₂ θ - modFieldCurl η g₁ g₂ H₁ H₂ θ

/-- Conservative Euler `SymZero` modified vector field
`-(g₁ + g₂) + (η / 2)(H₁ g₁ + H₂ g₂ + H₂ g₁ + H₁ g₂)`. -/
def modFieldSymZero {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  -(g₁ θ + g₂ θ) + ((1 / 2 : ℝ) * η) •
    (H₁ θ (g₁ θ) + H₂ θ (g₂ θ) + H₂ θ (g₁ θ) + H₁ θ (g₂ θ))

/-- Forward-order (`b₁` then `b₂`) Euler modified vector field
`-(g₁ + g₂) + (η / 2)(H₁ g₁ + H₂ g₂ + 2 H₂ g₁) = modFieldSymZero + modFieldCurl`. -/
def modField21 {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  -(g₁ θ + g₂ θ) + ((1 / 2 : ℝ) * η) •
    (H₁ θ (g₁ θ) + H₂ θ (g₂ θ) + (2 : ℝ) • H₂ θ (g₁ θ))

/-- Reversed-order (`b₂` then `b₁`) Euler modified vector field
`-(g₁ + g₂) + (η / 2)(H₁ g₁ + H₂ g₂ + 2 H₁ g₂) = modFieldSymZero - modFieldCurl`. -/
def modField12 {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E → E) (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E) : E :=
  -(g₁ θ + g₂ θ) + ((1 / 2 : ℝ) * η) •
    (H₁ θ (g₁ θ) + H₂ θ (g₂ θ) + (2 : ℝ) • H₁ θ (g₂ θ))

/-- Exact conservative scalar potential for `modFieldSymZero`:
`L̃_{SymZero}(θ) = L₁(θ) + L₂(θ) - (η / 4) ‖g₁(θ) + g₂(θ)‖²`. -/
def symZeroPotential {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) (L₁ L₂ : E → ℝ) (g₁ g₂ : E → E) (θ : E) : ℝ :=
  L₁ θ + L₂ θ - ((1 / 4 : ℝ) * η) * ‖g₁ θ + g₂ θ‖ ^ 2

/-- Predicate stating that `F` is the negative Fréchet gradient of `Φ` on `s`. -/
def IsNegGradOn {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (Φ : E → ℝ) (s : Set E) : Prop :=
  ∀ θ ∈ s, HasFDerivAt Φ (-innerSL ℝ (F θ)) θ

/-- **Exact 2-Step `sgdStep` to Modified Vector Field & BEA Link on Quadratic Losses**:
For quadratic batch gradients `g(b₁, θ) = g₁⁰ + H₁ θ` and `g(b₂, θ) = g₂⁰ + H₂ θ`:
1. `modField21 = modFieldSymZero + modFieldCurl`, `modField12 = modFieldSymZero - modFieldCurl`,
   and `beaModField21 - beaModField12 = modField21 - modField12 = 2 • modFieldCurl`.
2. The exact two-step finite-`η` SGD displacement `T_{b₂}(T_{b₁} θ) - θ` equals
   `-(η • (g₁ θ + g₂ θ)) + η² • H₂ (g₁ θ)`
   `= η • beaModField21 θ + (η² / 2) • (H₁ + H₂)(g₁ θ + g₂ θ)`
   `= η • modField21 θ - (η² / 2) • (H₁ (g₁ θ) + H₂ (g₂ θ))`,
   and the 2nd-order BEA ODE flow step `η F_{BEA} - (η² / 2)(H₁ + H₂) F_{BEA}` matches
   `T_{b₂}(T_{b₁} θ) - θ` up to the explicit `O(η³)` term
   `(η³ / 4) • (H₁ + H₂)(H₁ (g₁ θ) + H₂ (g₂ θ) - H₂ (g₁ θ) + H₁ (g₂ θ))`.
3. The exact finite-step commutator `sgdComm g η b₁ b₂ θ` equals `(2 * η) • modFieldCurl θ`. -/
theorem sgdTwoStep_quadratic_bea_exact
    {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η : ℝ) (b₁ b₂ : B)
    (g1_0 g2_0 : E) (H₁ H₂ : E →ₗ[ℝ] E)
    (hg₁ : ∀ θ, g b₁ θ = g1_0 + H₁ θ)
    (hg₂ : ∀ θ, g b₂ θ = g2_0 + H₂ θ)
    (θ : E) :
    let g₁ := g b₁
    let g₂ := g b₂
    let Hc₁ : E → (E →ₗ[ℝ] E) := fun _ => H₁
    let Hc₂ : E → (E →ₗ[ℝ] E) := fun _ => H₂
    (modField21 η g₁ g₂ Hc₁ Hc₂ θ =
        modFieldSymZero η g₁ g₂ Hc₁ Hc₂ θ + modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ ∧
      modField12 η g₁ g₂ Hc₁ Hc₂ θ =
        modFieldSymZero η g₁ g₂ Hc₁ Hc₂ θ - modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ ∧
      beaModField21 η g₁ g₂ Hc₁ Hc₂ θ - beaModField12 η g₁ g₂ Hc₁ Hc₂ θ =
        (2 : ℝ) • modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ ∧
      modField21 η g₁ g₂ Hc₁ Hc₂ θ - modField12 η g₁ g₂ Hc₁ Hc₂ θ =
        (2 : ℝ) • modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ) ∧
    (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
        -(η • (g₁ θ + g₂ θ)) + η ^ 2 • H₂ (g₁ θ) ∧
      sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
        η • beaModField21 η g₁ g₂ Hc₁ Hc₂ θ +
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ + H₂) (g₁ θ + g₂ θ)) ∧
      sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
        η • modField21 η g₁ g₂ Hc₁ Hc₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • (H₁ (g₁ θ) + H₂ (g₂ θ)) ∧
      (η • beaModField21 η g₁ g₂ Hc₁ Hc₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ + H₂) (beaModField21 η g₁ g₂ Hc₁ Hc₂ θ))) -
        (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) =
        ((1 / 4 : ℝ) * η ^ 3) •
          ((H₁ + H₂) (H₁ (g₁ θ) + H₂ (g₂ θ) - H₂ (g₁ θ) + H₁ (g₂ θ)))) ∧
    sgdComm g η b₁ b₂ θ = (2 * η) • modFieldCurl η g₁ g₂ Hc₁ Hc₂ θ := by
  intro g₁ g₂ Hc₁ Hc₂
  have hstep12 : sgdStep g η b₂ (sgdStep g η b₁ θ) - θ =
      -(η • (g₁ θ + g₂ θ)) + η ^ 2 • H₂ (g₁ θ) := by
    dsimp only [g₁, g₂]
    rw [sgdStep, sgdStep, hg₂ (θ - η • g b₁ θ), hg₂ θ]
    simp only [map_sub, map_smul, smul_add, smul_sub, smul_smul]
    have hpow : η * η = η ^ 2 := (sq η).symm
    rw [hpow]
    module
  have hstep21 : sgdStep g η b₁ (sgdStep g η b₂ θ) - θ =
      -(η • (g₁ θ + g₂ θ)) + η ^ 2 • H₁ (g₂ θ) := by
    dsimp only [g₁, g₂]
    rw [sgdStep, sgdStep, hg₁ (θ - η • g b₂ θ), hg₁ θ]
    simp only [map_sub, map_smul, smul_add, smul_sub, smul_smul]
    have hpow : η * η = η ^ 2 := (sq η).symm
    rw [hpow]
    module
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨hstep12, ?_, ?_, ?_⟩, ?_⟩
  · unfold modField21 modFieldSymZero modFieldCurl; module
  · unfold modField12 modFieldSymZero modFieldCurl; module
  · unfold beaModField21 beaModField12; module
  · unfold modField21 modField12 modFieldCurl; module
  · rw [hstep12]
    unfold beaModField21 beaModFieldSymZero modFieldCurl
    dsimp only [Hc₁, Hc₂]
    simp only [LinearMap.add_apply, map_add]
    module
  · rw [hstep12]
    unfold modField21
    dsimp only [Hc₁, Hc₂]
    module
  · rw [hstep12]
    unfold beaModField21 beaModFieldSymZero modFieldCurl
    dsimp only [Hc₁, Hc₂]
    simp only [LinearMap.add_apply, map_add, map_sub, map_neg, map_smul]
    module
  · have hcomm : sgdComm g η b₁ b₂ θ =
        (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
          (sgdStep g η b₁ (sgdStep g η b₂ θ) - θ) := by
      unfold sgdComm; abel
    rw [hcomm, hstep12, hstep21]
    unfold modFieldCurl
    dsimp only [Hc₁, Hc₂]
    module

/-- **General `C²` / Lipschitz-Hessian 2-Step `sgdStep` BEA Taylor Remainder Bound**:
Whenever `‖g₂(θ - η g₁(θ)) - g₂(θ) + η H₂(θ) g₁(θ)‖ ≤ (L_H / 2) * η² * ‖g₁(θ)‖²`,
the 2-step `sgdStep` displacement differs from the 2nd-order BEA flow step (and from the
self-step-corrected `modField21` Euler step) by at most `(L_H / 2) * |η|³ * ‖g₁(θ)‖²`,
from the raw `modField21` Euler step by at most
`(η² / 2) * ‖H₁(θ) g₁(θ) + H₂(θ) g₂(θ)‖ + (L_H / 2) * |η|³ * ‖g₁(θ)‖²`,
and (when the symmetric bound holds for `g₁`) the commutator `sgdComm` differs from
`(2 * η) • modFieldCurl` by at most `(L_H / 2) * |η|³ * (‖g₁(θ)‖² + ‖g₂(θ)‖²)`. -/
theorem sgdTwoStep_c2_bea_remainder_bound
    {E B : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (g : B → E → E) (η L_H : ℝ) (b₁ b₂ : B)
    (H₁ H₂ : E → (E →ₗ[ℝ] E)) (θ : E)
    (hTay₁₂ : ‖g b₂ (sgdStep g η b₁ θ) - g b₂ θ + η • H₂ θ (g b₁ θ)‖ ≤
      (L_H / 2) * η ^ 2 * ‖g b₁ θ‖ ^ 2) :
    let g₁ := g b₁
    let g₂ := g b₂
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • beaModField21 η g₁ g₂ H₁ H₂ θ +
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ θ + H₂ θ) (g₁ θ + g₂ θ)))‖ ≤
      (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • modField21 η g₁ g₂ H₁ H₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ)))‖ ≤
      (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        η • modField21 η g₁ g₂ H₁ H₂ θ‖ ≤
      (1 / 2 : ℝ) * η ^ 2 * ‖H₁ θ (g₁ θ) + H₂ θ (g₂ θ)‖ +
        (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    (‖g b₁ (sgdStep g η b₂ θ) - g b₁ θ + η • H₁ θ (g b₂ θ)‖ ≤
        (L_H / 2) * η ^ 2 * ‖g b₂ θ‖ ^ 2 →
      ‖sgdComm g η b₁ b₂ θ - (2 * η) • modFieldCurl η g₁ g₂ H₁ H₂ θ‖ ≤
        (L_H / 2) * |η| ^ 3 * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)) := by
  intro g₁ g₂
  let R₁₂ : E := g₂ (sgdStep g η b₁ θ) - g₂ θ + η • H₂ θ (g₁ θ)
  have hR₁₂_bound : ‖(-η) • R₁₂‖ ≤ (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_neg]
    calc |η| * ‖R₁₂‖
        ≤ |η| * ((L_H / 2) * η ^ 2 * ‖g₁ θ‖ ^ 2) :=
          mul_le_mul_of_nonneg_left hTay₁₂ (abs_nonneg η)
      _ = (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
          have hsq : η ^ 2 = |η| ^ 2 := (sq_abs η).symm
          rw [hsq]; ring
  have hid_bea :
      (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • beaModField21 η g₁ g₂ H₁ H₂ θ +
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁ θ + H₂ θ) (g₁ θ + g₂ θ))) = (-η) • R₁₂ := by
    dsimp only [R₁₂, g₁, g₂]
    unfold sgdStep beaModField21 beaModFieldSymZero modFieldCurl
    simp only [LinearMap.add_apply, map_add]
    module
  have hid_mod :
      (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • modField21 η g₁ g₂ H₁ H₂ θ -
          ((1 / 2 : ℝ) * η ^ 2) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ))) = (-η) • R₁₂ := by
    dsimp only [R₁₂, g₁, g₂]
    unfold sgdStep modField21
    module
  have heuler :
      ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) - η • modField21 η g₁ g₂ H₁ H₂ θ‖ ≤
        (1 / 2 : ℝ) * η ^ 2 * ‖H₁ θ (g₁ θ) + H₂ θ (g₂ θ)‖ +
          (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
    have hsplit :
        (sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) - η • modField21 η g₁ g₂ H₁ H₂ θ =
          (-((1 / 2 : ℝ) * η ^ 2)) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ)) + (-η) • R₁₂ := by
      rw [← hid_mod]; module
    rw [hsplit]
    calc ‖(-((1 / 2 : ℝ) * η ^ 2)) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ)) + (-η) • R₁₂‖
        ≤ ‖(-((1 / 2 : ℝ) * η ^ 2)) • (H₁ θ (g₁ θ) + H₂ θ (g₂ θ))‖ + ‖(-η) • R₁₂‖ :=
          norm_add_le _ _
      _ ≤ (1 / 2 : ℝ) * η ^ 2 * ‖H₁ θ (g₁ θ) + H₂ θ (g₂ θ)‖ +
          (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 := by
          refine add_le_add ?_ hR₁₂_bound
          rw [norm_smul, Real.norm_eq_abs, abs_neg,
            abs_of_nonneg (mul_nonneg (by norm_num) (sq_nonneg η))]
  refine ⟨hid_bea ▸ hR₁₂_bound, hid_mod ▸ hR₁₂_bound, heuler, fun hTay₂₁ => ?_⟩
  let R₂₁ : E := g₁ (sgdStep g η b₂ θ) - g₁ θ + η • H₁ θ (g₂ θ)
  have hR₂₁_bound : ‖η • R₂₁‖ ≤ (L_H / 2) * |η| ^ 3 * ‖g₂ θ‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs]
    calc |η| * ‖R₂₁‖
        ≤ |η| * ((L_H / 2) * η ^ 2 * ‖g₂ θ‖ ^ 2) :=
          mul_le_mul_of_nonneg_left hTay₂₁ (abs_nonneg η)
      _ = (L_H / 2) * |η| ^ 3 * ‖g₂ θ‖ ^ 2 := by
          have hsq : η ^ 2 = |η| ^ 2 := (sq_abs η).symm
          rw [hsq]; ring
  have hid_comm :
      sgdComm g η b₁ b₂ θ - (2 * η) • modFieldCurl η g₁ g₂ H₁ H₂ θ =
        (-η) • R₁₂ + η • R₂₁ := by
    dsimp only [R₁₂, R₂₁, g₁, g₂]
    unfold sgdComm sgdStep modFieldCurl
    module
  rw [hid_comm]
  calc ‖(-η) • R₁₂ + η • R₂₁‖
      ≤ ‖(-η) • R₁₂‖ + ‖η • R₂₁‖ := norm_add_le _ _
    _ ≤ (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 + (L_H / 2) * |η| ^ 3 * ‖g₂ θ‖ ^ 2 :=
        add_le_add hR₁₂_bound hR₂₁_bound
    _ = (L_H / 2) * |η| ^ 3 * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) := by ring

/-- **Conservative `SymZero` Potential Theorem (`hasFDerivAt_symZeroPotential`)**:
For any `C²` losses `L₁, L₂` on `s` with gradients `g₁, g₂` and symmetric Hessians `H₁, H₂`,
`modFieldSymZero` is the exact negative Fréchet gradient of `symZeroPotential`, and
`beaModFieldSymZero` is the exact negative Fréchet gradient of `beaSymZeroPotential`. -/
theorem hasFDerivAt_symZeroPotential
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) {L₁ L₂ : E → ℝ} {g₁ g₂ : E → E} {H₁ H₂ : E → (E →L[ℝ] E)} {s : Set E}
    (hL₁ : ∀ θ ∈ s, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ)
    (hL₂ : ∀ θ ∈ s, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ)
    (hg₁ : ∀ θ ∈ s, HasFDerivAt g₁ (H₁ θ) θ)
    (hg₂ : ∀ θ ∈ s, HasFDerivAt g₂ (H₂ θ) θ)
    (hSym₁ : ∀ θ ∈ s, IsSymmCLM (H₁ θ))
    (hSym₂ : ∀ θ ∈ s, IsSymmCLM (H₂ θ)) :
    IsNegGradOn
      (modFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      (symZeroPotential η L₁ L₂ g₁ g₂) s ∧
    IsNegGradOn
      (beaModFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      (beaSymZeroPotential η L₁ L₂ g₁ g₂) s := by
  constructor
  · intro θ hθ
    have hgsum : HasFDerivAt (fun x => g₁ x + g₂ x) (H₁ θ + H₂ θ) θ :=
      (hg₁ θ hθ).fun_add (hg₂ θ hθ)
    have hSymsum : IsSymmCLM (H₁ θ + H₂ θ) := fun u v => by
      simp only [_root_.add_apply, inner_add_left, inner_add_right]
      rw [hSym₁ θ hθ u v, hSym₂ θ hθ u v]
    have hnsq := (hasFDerivAt_norm_sq_comp hgsum hSymsum).const_mul ((1 / 4 : ℝ) * η)
    have hfull := ((hL₁ θ hθ).fun_add (hL₂ θ hθ)).fun_sub hnsq
    refine hfull.congr_fderiv ?_
    ext w
    simp only [_root_.neg_apply, _root_.sub_apply, _root_.add_apply, _root_.smul_apply,
      innerSL_apply_apply, smul_eq_mul, modFieldSymZero, ContinuousLinearMap.coe_coe,
      map_add, inner_neg_left, inner_add_left, real_inner_smul_left]
    ring
  · intro θ hθ
    have h1 := hasFDerivAt_norm_sq_comp (hg₁ θ hθ) (hSym₁ θ hθ)
    have h2 := hasFDerivAt_norm_sq_comp (hg₂ θ hθ) (hSym₂ θ hθ)
    have hfull := ((hL₁ θ hθ).fun_add (hL₂ θ hθ)).fun_add
      ((h1.fun_add h2).const_mul ((1 / 4 : ℝ) * η))
    refine hfull.congr_fderiv ?_
    ext w
    simp only [_root_.neg_apply, _root_.add_apply, _root_.smul_apply,
      innerSL_apply_apply, smul_eq_mul, beaModFieldSymZero, ContinuousLinearMap.coe_coe,
      inner_sub_left, inner_neg_left, inner_add_left, real_inner_smul_left]
    ring

private lemma clm_eq_of_clmToMatrix_eq {p : ℕ}
    {T₁ T₂ : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)}
    (h : clmToMatrix T₁ = clmToMatrix T₂) : T₁ = T₂ :=
  ContinuousLinearMap.ext fun v => by
    rw [euclid_eq_sum_stdBasis v, map_sum, map_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hk : T₁ (stdBasis p k) = T₂ (stdBasis p k) := by
      ext j
      exact congrArg (fun M => M j k) h
    rw [map_smul, map_smul, hk]

private lemma skewPart_eq_zero_of_isSymmCLM {p : ℕ}
    {J : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)} (hJ : IsSymmCLM J) :
    skewPart (clmToMatrix J) = 0 := by
  have hT := clmToMatrix_transpose_of_isSymm hJ
  ext i j
  have hij := congrArg (fun M => M i j) hT
  simp only [skewPart, Matrix.smul_apply, Matrix.sub_apply, Matrix.transpose_apply,
    Matrix.zero_apply, smul_eq_mul] at hij ⊢
  linarith

/-- **General `C³` Non-Existence of Any Scalar Potential When `[H₂(θ₀), H₁(θ₀)] ≠ 0`**:
For any `C³` batch losses `L₁, L₂` on a neighborhood `s ∈ 𝓝 θ₀` with `η ≠ 0` and
`H₂(θ₀) ∘ H₁(θ₀) ≠ H₁(θ₀) ∘ H₂(θ₀)`, Schwarz symmetry of second Fréchet derivatives rules out
the existence of ANY scalar potential `Φ` on `s` whose negative (or positive) Fréchet gradient
equals `beaModField21`, `modField21`, or `modFieldCurl`. -/
theorem no_scalar_potential_of_noncommuting_hessians_c3
    {p : ℕ} {η : ℝ} (hη : η ≠ 0)
    {L₁ L₂ : EuclideanSpace ℝ (Fin p) → ℝ}
    {g₁ g₂ : EuclideanSpace ℝ (Fin p) → EuclideanSpace ℝ (Fin p)}
    {H₁ H₂ : EuclideanSpace ℝ (Fin p) →
      (EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))}
    {DH₁ DH₂ : EuclideanSpace ℝ (Fin p) →L[ℝ]
      (EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))}
    {s : Set (EuclideanSpace ℝ (Fin p))} {θ₀ : EuclideanSpace ℝ (Fin p)}
    (hs : s ∈ 𝓝 θ₀)
    (hL₁ : ∀ θ ∈ s, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ)
    (hL₂ : ∀ θ ∈ s, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ)
    (hg₁ : ∀ θ ∈ s, HasFDerivAt g₁ (H₁ θ) θ)
    (hg₂ : ∀ θ ∈ s, HasFDerivAt g₂ (H₂ θ) θ)
    (hH₁ : HasFDerivAt H₁ DH₁ θ₀) (hH₂ : HasFDerivAt H₂ DH₂ θ₀)
    (hnoncomm : (H₂ θ₀).comp (H₁ θ₀) ≠ (H₁ θ₀).comp (H₂ θ₀)) :
    let Hlin₁ := fun θ => (H₁ θ).toLinearMap
    let Hlin₂ := fun θ => (H₂ θ).toLinearMap
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ ∈ s, HasFDerivAt Φ (-innerSL ℝ (beaModField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ ∈ s, HasFDerivAt Φ (-innerSL ℝ (modField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ ∈ s, HasFDerivAt Φ (innerSL ℝ (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) := by
  intro Hlin₁ Hlin₂
  let Ep := EuclideanSpace ℝ (Fin p)
  let t : Set Ep := interior s
  have ht_open : IsOpen t := isOpen_interior
  have hθ₀_t : θ₀ ∈ t := mem_interior_iff_mem_nhds.mpr hs
  obtain ⟨⟨_, J_sym, J_curl, hFsym, hFcurl, hFbea, hJsym_T, hskew_bea, _, _, _⟩, _, _⟩ :=
    theorem_3_2_helmholtz_hodge_and_magnus_drift η hs hL₁ hL₂ hg₁ hg₂ hH₁ hH₂
      (fun _ : Fin 0 => (0 : Fin 1)) (fun _ : Fin 1 => (0 : ℝ))
      (fun _ : Fin 1 => (0 : ℝ →ₗ[ℝ] ℝ)) (0 : ℝ)
  have hskew_ne :
      ((1 / 2 : ℝ) * η) •
        (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) -
          clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) ≠ 0 := by
    intro hzero
    have hc : (1 / 2 : ℝ) * η ≠ 0 := mul_ne_zero (by norm_num) hη
    rcases smul_eq_zero.mp hzero with hsc | hmat
    · exact hc hsc
    · have hmul_eq : clmToMatrix ((H₂ θ₀).comp (H₁ θ₀)) = clmToMatrix ((H₁ θ₀).comp (H₂ θ₀)) := by
        rw [clmToMatrix_comp, clmToMatrix_comp]
        exact sub_eq_zero.mp hmat
      exact hnoncomm (clm_eq_of_clmToMatrix_eq hmul_eq)
  have hskew_curl :
      skewPart (clmToMatrix J_curl) =
        ((1 / 2 : ℝ) * η) •
          (clmToMatrix (H₂ θ₀) * clmToMatrix (H₁ θ₀) -
            clmToMatrix (H₁ θ₀) * clmToMatrix (H₂ θ₀)) := by
    have hlin : skewPart (clmToMatrix (J_sym + J_curl)) =
        skewPart (clmToMatrix J_sym) + skewPart (clmToMatrix J_curl) := by
      ext i j; simp [skewPart, clmToMatrix]; ring
    have hsym0 : skewPart (clmToMatrix J_sym) = 0 := by
      ext i j
      have hij := congrArg (fun M => M i j) hJsym_T
      simp only [skewPart, Matrix.smul_apply, Matrix.sub_apply, Matrix.transpose_apply,
        Matrix.zero_apply, smul_eq_mul] at hij ⊢
      linarith
    rw [hlin, hsym0, zero_add] at hskew_bea
    exact hskew_bea
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨Φ, hΦ⟩
    have hΨ : ∀ θ ∈ t, HasFDerivAt (fun x => -Φ x)
        (innerSL ℝ (beaModField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ := fun θ hθ => by
      refine ((hΦ θ (interior_subset hθ)).fun_neg).congr_fderiv ?_
      ext w; simp
    have hsym := isSymmCLM_of_grad_on_open ht_open hθ₀_t hΨ
      (H := fun _ => J_sym + J_curl) hFbea
    exact hskew_ne (hskew_bea.symm.trans (skewPart_eq_zero_of_isSymmCLM hsym))
  · rintro ⟨Φ, hΦ⟩
    have hg₁_t : ∀ θ ∈ t, HasFDerivAt g₁ (H₁ θ) θ := fun θ hθ => hg₁ θ (interior_subset hθ)
    have hg₂_t : ∀ θ ∈ t, HasFDerivAt g₂ (H₂ θ) θ := fun θ hθ => hg₂ θ (interior_subset hθ)
    have hL₁_t : ∀ θ ∈ t, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ :=
      fun θ hθ => hL₁ θ (interior_subset hθ)
    have hL₂_t : ∀ θ ∈ t, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ :=
      fun θ hθ => hL₂ θ (interior_subset hθ)
    have hSym₁ : ∀ θ ∈ t, IsSymmCLM (H₁ θ) :=
      fun θ hθ => isSymmCLM_of_grad_on_open ht_open hθ hL₁_t (hg₁_t θ hθ)
    have hSym₂ : ∀ θ ∈ t, IsSymmCLM (H₂ θ) :=
      fun θ hθ => isSymmCLM_of_grad_on_open ht_open hθ hL₂_t (hg₂_t θ hθ)
    have hpot_diff : ∀ θ ∈ t, HasFDerivAt
        (fun x => symZeroPotential η L₁ L₂ g₁ g₂ x - beaSymZeroPotential η L₁ L₂ g₁ g₂ x)
        (innerSL ℝ (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ -
          modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ)) θ := by
      have hp := hasFDerivAt_symZeroPotential η hL₁_t hL₂_t hg₁_t hg₂_t hSym₁ hSym₂
      intro θ hθ
      refine ((hp.1 θ hθ).fun_sub (hp.2 θ hθ)).congr_fderiv ?_
      ext w
      dsimp only [Hlin₁, Hlin₂]
      simp only [_root_.sub_apply, _root_.neg_apply, innerSL_apply_apply, inner_sub_left]
      ring
    let Bil : (Ep →L[ℝ] Ep) →L[ℝ] Ep →L[ℝ] Ep := ContinuousLinearMap.id ℝ (Ep →L[ℝ] Ep)
    have d11 := Bil.hasFDerivAt_of_bilinear hH₁ (hg₁_t θ₀ hθ₀_t)
    have d22 := Bil.hasFDerivAt_of_bilinear hH₂ (hg₂_t θ₀ hθ₀_t)
    have d21 := Bil.hasFDerivAt_of_bilinear hH₂ (hg₁_t θ₀ hθ₀_t)
    have d12 := Bil.hasFDerivAt_of_bilinear hH₁ (hg₂_t θ₀ hθ₀_t)
    let J_modSym : Ep →L[ℝ] Ep := -(H₁ θ₀ + H₂ θ₀) + ((1 / 2 : ℝ) * η) •
      ((Bil.precompR Ep (H₁ θ₀) (H₁ θ₀) + Bil.precompL Ep DH₁ (g₁ θ₀)) +
       (Bil.precompR Ep (H₂ θ₀) (H₂ θ₀) + Bil.precompL Ep DH₂ (g₂ θ₀)) +
       (Bil.precompR Ep (H₂ θ₀) (H₁ θ₀) + Bil.precompL Ep DH₂ (g₁ θ₀)) +
       (Bil.precompR Ep (H₁ θ₀) (H₂ θ₀) + Bil.precompL Ep DH₁ (g₂ θ₀)))
    have hFmodSym : HasFDerivAt (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) J_modSym θ₀ := by
      refine ((((hg₁_t θ₀ hθ₀_t).fun_add (hg₂_t θ₀ hθ₀_t)).fun_neg).fun_add
        ((((d11.fun_add d22).fun_add d21).fun_add d12).const_smul
          ((1 / 2 : ℝ) * η))).congr_fderiv ?_
      ext u; rfl
    have hJdiff_sym : IsSymmCLM (J_sym - J_modSym) :=
      isSymmCLM_of_grad_on_open ht_open hθ₀_t hpot_diff
        (H := fun _ => J_sym - J_modSym) (hFsym.fun_sub hFmodSym)
    have hFmod21 : HasFDerivAt (modField21 η g₁ g₂ Hlin₁ Hlin₂) (J_modSym + J_curl) θ₀ := by
      have heq : modField21 η g₁ g₂ Hlin₁ Hlin₂ =
          fun θ => modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := by
        ext θ i
        have h : modField21 η g₁ g₂ Hlin₁ Hlin₂ θ =
            modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := by
          unfold modField21 modFieldSymZero modFieldCurl; module
        rw [h]
      rw [heq]
      exact hFmodSym.fun_add hFcurl
    have hΨ : ∀ θ ∈ t, HasFDerivAt (fun x => -Φ x)
        (innerSL ℝ (modField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ := fun θ hθ => by
      refine ((hΦ θ (interior_subset hθ)).fun_neg).congr_fderiv ?_
      ext w; simp
    have hsym21 := isSymmCLM_of_grad_on_open ht_open hθ₀_t hΨ
      (H := fun _ => J_modSym + J_curl) hFmod21
    have hsum_sym : IsSymmCLM ((J_sym - J_modSym) + (J_modSym + J_curl)) := fun u v => by
      have h1 := hJdiff_sym u v
      have h2 := hsym21 u v
      change inner ℝ ((J_sym - J_modSym) u + (J_modSym + J_curl) u) v =
        inner ℝ u ((J_sym - J_modSym) v + (J_modSym + J_curl) v)
      rw [inner_add_left, inner_add_right, h1, h2]
    have hsum_eq : (J_sym - J_modSym) + (J_modSym + J_curl) = J_sym + J_curl := by
      ext u; simp; abel
    rw [hsum_eq] at hsum_sym
    exact hskew_ne (hskew_bea.symm.trans (skewPart_eq_zero_of_isSymmCLM hsum_sym))
  · rintro ⟨Φ, hΦ⟩
    have hΦ_t : ∀ θ ∈ t, HasFDerivAt Φ
        (innerSL ℝ (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ)) θ :=
      fun θ hθ => hΦ θ (interior_subset hθ)
    have hsym := isSymmCLM_of_grad_on_open ht_open hθ₀_t hΦ_t
      (H := fun _ => J_curl) hFcurl
    exact hskew_ne (hskew_curl.symm.trans (skewPart_eq_zero_of_isSymmCLM hsym))

private lemma hasFDerivAt_quadratic_loss {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g₀ : E) (H : E →L[ℝ] E) (hH : IsSymmCLM H) (θ : E) :
    HasFDerivAt (fun x => inner ℝ g₀ x + (1 / 2 : ℝ) * inner ℝ (H x) x)
      (innerSL ℝ (g₀ + H θ)) θ := by
  have h1 : HasFDerivAt (fun x => inner ℝ g₀ x) (innerSL ℝ g₀) θ :=
    (innerSL ℝ g₀).hasFDerivAt
  have h2 := (HasFDerivAt.inner ℝ H.hasFDerivAt (hasFDerivAt_id θ)).const_mul (1 / 2 : ℝ)
  refine (h1.fun_add h2).congr_fderiv ?_
  ext w
  simp only [_root_.add_apply, _root_.smul_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.prod_apply, fderivInnerCLM_apply, ContinuousLinearMap.id_apply,
    innerSL_apply_apply, smul_eq_mul, inner_add_left, id_eq]
  rw [hH w θ, real_inner_comm w (H θ)]
  ring

/-- **Non-Existence of Any Scalar Potential for Quadratic Losses with Non-Commuting Hessians**:
For quadratic losses `g₁(θ) = g₁⁰ + H₁ θ` and `g₂(θ) = g₂⁰ + H₂ θ` on `EuclideanSpace ℝ (Fin p)`
with symmetric Hessians `H₁, H₂`, `η ≠ 0`, and `H₂ ∘ H₁ ≠ H₁ ∘ H₂`, there exists NO scalar
potential `Φ` satisfying `∀ θ, ∇Φ(θ) = -beaModField21(θ)`, `∀ θ, ∇Φ(θ) = -modField21(θ)`, or
`∀ θ, ∇Φ(θ) = modFieldCurl(θ)`. -/
theorem no_scalar_potential_of_noncommuting_hessians
    {p : ℕ} {η : ℝ} (hη : η ≠ 0)
    (g1_0 g2_0 : EuclideanSpace ℝ (Fin p))
    (H₁ H₂ : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p))
    (hSym₁ : IsSymmCLM H₁) (hSym₂ : IsSymmCLM H₂)
    (hnoncomm : H₂.comp H₁ ≠ H₁.comp H₂) :
    let g₁ := fun θ => g1_0 + H₁ θ
    let g₂ := fun θ => g2_0 + H₂ θ
    let Hlin₁ := fun _ : EuclideanSpace ℝ (Fin p) => H₁.toLinearMap
    let Hlin₂ := fun _ : EuclideanSpace ℝ (Fin p) => H₂.toLinearMap
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ, HasFDerivAt Φ (-innerSL ℝ (beaModField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ, HasFDerivAt Φ (-innerSL ℝ (modField21 η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) ∧
    (¬ ∃ Φ : EuclideanSpace ℝ (Fin p) → ℝ,
        ∀ θ, HasFDerivAt Φ (innerSL ℝ (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ)) θ) := by
  intro g₁ g₂ Hlin₁ Hlin₂
  let L₁ : EuclideanSpace ℝ (Fin p) → ℝ := fun x => inner ℝ g1_0 x + (1 / 2 : ℝ) * inner ℝ (H₁ x) x
  let L₂ : EuclideanSpace ℝ (Fin p) → ℝ := fun x => inner ℝ g2_0 x + (1 / 2 : ℝ) * inner ℝ (H₂ x) x
  have hc3 := no_scalar_potential_of_noncommuting_hessians_c3 (p := p) hη
    (L₁ := L₁) (L₂ := L₂) (g₁ := g₁) (g₂ := g₂)
    (H₁ := fun _ => H₁) (H₂ := fun _ => H₂)
    (DH₁ := 0) (DH₂ := 0) (s := Set.univ) (θ₀ := 0)
    Filter.univ_mem
    (fun θ _ => hasFDerivAt_quadratic_loss g1_0 H₁ hSym₁ θ)
    (fun θ _ => hasFDerivAt_quadratic_loss g2_0 H₂ hSym₂ θ)
    (fun θ _ => (H₁.hasFDerivAt (x := θ)).const_add g1_0)
    (fun θ _ => (H₂.hasFDerivAt (x := θ)).const_add g2_0)
    (hasFDerivAt_const H₁ 0) (hasFDerivAt_const H₂ 0)
    hnoncomm
  exact ⟨fun ⟨Φ, hΦ⟩ => hc3.1 ⟨Φ, fun θ _ => hΦ θ⟩,
    fun ⟨Φ, hΦ⟩ => hc3.2.1 ⟨Φ, fun θ _ => hΦ θ⟩,
    fun ⟨Φ, hΦ⟩ => hc3.2.2 ⟨Φ, fun θ _ => hΦ θ⟩⟩

/-- Oriented line-integral work of vector field `F` along straight segment `[a, b]`. -/
def segWork {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (a b : E) : ℝ :=
  ∫ t in (0 : ℝ)..1, inner ℝ (F (a + t • (b - a))) (b - a)

/-- Closed-loop circulation around rectangle `θ₀ → θ₀ + u → θ₀ + u + v → θ₀ + v → θ₀`. -/
def rectLoopWork {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (θ₀ u v : E) : ℝ :=
  segWork F θ₀ (θ₀ + u) +
    segWork F (θ₀ + u) (θ₀ + u + v) +
    segWork F (θ₀ + u + v) (θ₀ + v) +
    segWork F (θ₀ + v) θ₀

private lemma segWork_eq_sub_of_isNegGradOn {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {F : E → E} {Φ : E → ℝ} {U : Set E} {a b : E}
    (hpot : IsNegGradOn F Φ U)
    (hseg : ∀ t ∈ Set.Icc (0 : ℝ) 1, a + t • (b - a) ∈ U)
    (hcont : ContinuousOn (fun t : ℝ => inner ℝ (F (a + t • (b - a))) (b - a)) (Set.Icc 0 1)) :
    segWork F a b = Φ a - Φ b := by
  have hderiv : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => -Φ (a + s • (b - a)))
        (inner ℝ (F (a + t • (b - a))) (b - a)) t := by
    intro t ht
    rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
    have hγ : HasDerivAt (fun s : ℝ => a + s • (b - a)) (b - a) t := by
      simpa using ((hasDerivAt_id t).smul_const (b - a)).const_add a
    have hΦ := hpot (a + t • (b - a)) (hseg t ht)
    exact ((hΦ.comp_hasDerivAt t hγ).fun_neg).congr_deriv (by simp [innerSL_apply_apply])
  have hint := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
    (hcont.intervalIntegrable_of_Icc (by norm_num))
  simpa [segWork, sub_eq_add_neg, add_comm] using hint

private lemma rectLoopWork_eq_zero_of_global_negGrad {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {F : E → E} {Φ : E → ℝ}
    (hpot : IsNegGradOn F Φ Set.univ) (hcont : Continuous F) (θ₀ u v : E) :
    rectLoopWork F θ₀ u v = 0 := by
  have hseg : ∀ a b : E, segWork F a b = Φ a - Φ b := fun a b =>
    segWork_eq_sub_of_isNegGradOn hpot (fun _ _ => trivial)
      (((hcont.comp (continuous_const.add (continuous_id.smul continuous_const))).inner
        continuous_const).continuousOn)
  unfold rectLoopWork
  rw [hseg, hseg, hseg, hseg]
  ring

private lemma segWork_affine {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (c₀ : E) (A : E →L[ℝ] E) (a b : E) :
    segWork (fun θ => c₀ + A θ) a b =
      inner ℝ (c₀ + A a) (b - a) + (1 / 2 : ℝ) * inner ℝ (A (b - a)) (b - a) := by
  let α : ℝ := inner ℝ (c₀ + A a) (b - a)
  let β : ℝ := inner ℝ (A (b - a)) (b - a)
  have hfn : (fun t : ℝ => inner ℝ ((c₀ + A (a + t • (b - a)))) (b - a)) =
      fun t : ℝ => α + β * t := by
    ext t
    dsimp only [α, β]
    rw [map_add, map_smul, ← add_assoc, inner_add_left, real_inner_smul_left]
    ring
  unfold segWork
  rw [hfn]
  have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => α * s + (1 / 2 : ℝ) * β * s ^ 2) (α + β * t) t := fun t _ => by
    refine (((hasDerivAt_id t).const_mul α).add
      ((hasDerivAt_pow 2 t).const_mul ((1 / 2 : ℝ) * β))).congr_deriv ?_
    ring
  have hc : Continuous (fun t : ℝ => α + β * t) :=
    continuous_const.add (continuous_const.mul continuous_id)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hc.intervalIntegrable 0 1)]
  ring

/-- **Exact Closed-Rectangle Loop Circulation (`SymZero = 0` vs. Non-Zero Curl)**:
For quadratic batch gradients `g₁(θ) = g₁⁰ + H₁ θ` and `g₂(θ) = g₂⁰ + H₂ θ` with symmetric
Hessians `H₁, H₂`:
1. Both conservative `SymZero` vector fields (`modFieldSymZero` and `beaModFieldSymZero`) have
   **exact zero circulation** around EVERY closed rectangle `(θ₀, u, v)`.
2. The full modified vector fields `beaModField21` and `modField21` (and `modFieldCurl`) have
   exact closed-rectangle circulation `η * ⟪v, (H₂ H₁ - H₁ H₂) u⟫`.
3. Whenever `η ≠ 0` and `H₂ ∘ H₁ ≠ H₁ ∘ H₂`, there exist directions `(u, v)` with strictly
   non-zero closed-loop circulation around every basepoint `θ₀`. -/
theorem rectLoopWork_symZero_zero_and_curl_nonzero
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) (g1_0 g2_0 : E) (H₁ H₂ : E →L[ℝ] E)
    (hSym₁ : IsSymmCLM H₁) (hSym₂ : IsSymmCLM H₂) :
    let g₁ := fun θ => g1_0 + H₁ θ
    let g₂ := fun θ => g2_0 + H₂ θ
    let Hlin₁ := fun _ : E => H₁.toLinearMap
    let Hlin₂ := fun _ : E => H₂.toLinearMap
    (∀ θ₀ u v : E,
      rectLoopWork (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u))) ∧
    (η ≠ 0 → H₂.comp H₁ ≠ H₁.comp H₂ →
      ∀ θ₀ : E, ∃ u v : E,
        rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v ≠ 0 ∧
        rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v ≠ 0) := by
  intro g₁ g₂ Hlin₁ Hlin₂
  let L₁ : E → ℝ := fun x => inner ℝ g1_0 x + (1 / 2 : ℝ) * inner ℝ (H₁ x) x
  let L₂ : E → ℝ := fun x => inner ℝ g2_0 x + (1 / 2 : ℝ) * inner ℝ (H₂ x) x
  have hpot := hasFDerivAt_symZeroPotential η (s := Set.univ)
    (fun θ _ => hasFDerivAt_quadratic_loss g1_0 H₁ hSym₁ θ)
    (fun θ _ => hasFDerivAt_quadratic_loss g2_0 H₂ hSym₂ θ)
    (fun θ _ => (H₁.hasFDerivAt (x := θ)).const_add g1_0)
    (fun θ _ => (H₂.hasFDerivAt (x := θ)).const_add g2_0)
    (fun _ _ => hSym₁) (fun _ _ => hSym₂)
  have hg₁_cont : Continuous g₁ := continuous_const.add H₁.continuous
  have hg₂_cont : Continuous g₂ := continuous_const.add H₂.continuous
  have hmodSym_cont : Continuous (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) := by
    unfold modFieldSymZero
    exact (hg₁_cont.add hg₂_cont).neg.add
      (((((H₁.continuous.comp hg₁_cont).add (H₂.continuous.comp hg₂_cont)).add
        (H₂.continuous.comp hg₁_cont)).add (H₁.continuous.comp hg₂_cont)).const_smul _)
  have hbeaSym_cont : Continuous (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) := by
    unfold beaModFieldSymZero
    exact (hg₁_cont.add hg₂_cont).neg.sub
      (((H₁.continuous.comp hg₁_cont).add (H₂.continuous.comp hg₂_cont)).const_smul _)
  let c₀ : E := ((1 / 2 : ℝ) * η) • (H₂ g1_0 - H₁ g2_0)
  let A : E →L[ℝ] E := ((1 / 2 : ℝ) * η) • (H₂.comp H₁ - H₁.comp H₂)
  have hcurl_aff : modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ = fun θ => c₀ + A θ := by
    ext θ
    dsimp only [modFieldCurl, g₁, g₂, Hlin₁, Hlin₂, c₀, A]
    simp only [ContinuousLinearMap.coe_coe, _root_.smul_apply, _root_.sub_apply,
      ContinuousLinearMap.comp_apply, map_add]
    module
  have hcurl_cont : Continuous (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) := by
    rw [hcurl_aff]; exact continuous_const.add A.continuous
  have hloop_all : ∀ θ₀ u v : E,
      rectLoopWork (modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v = 0 ∧
      rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ∧
      rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
    intro θ₀ u v
    have hs0 := rectLoopWork_eq_zero_of_global_negGrad hpot.1 hmodSym_cont θ₀ u v
    have hb0 := rectLoopWork_eq_zero_of_global_negGrad hpot.2 hbeaSym_cont θ₀ u v
    have hcurl_val : rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
      rw [hcurl_aff]
      unfold rectLoopWork
      rw [segWork_affine, segWork_affine, segWork_affine, segWork_affine]
      have hd1 : (θ₀ + u) - θ₀ = u := by abel
      have hd2 : (θ₀ + u + v) - (θ₀ + u) = v := by abel
      have hd3 : (θ₀ + v) - (θ₀ + u + v) = -u := by abel
      have hd4 : θ₀ - (θ₀ + v) = -v := by abel
      rw [hd1, hd2, hd3, hd4]
      simp only [map_add, map_neg, inner_add_left, inner_neg_left, inner_neg_right]
      have hskew : inner ℝ (A u) v - inner ℝ (A v) u =
          η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
        dsimp only [A]
        simp only [_root_.smul_apply, _root_.sub_apply, ContinuousLinearMap.comp_apply,
          real_inner_smul_left, inner_sub_left]
        rw [hSym₂ (H₁ v) u, hSym₁ v (H₂ u), hSym₁ (H₂ v) u, hSym₂ v (H₁ u),
          inner_sub_right, real_inner_comm v (H₂ (H₁ u)), real_inner_comm v (H₁ (H₂ u))]
        ring
      linarith
    have hadd_loop : ∀ (Fs : E → E), Continuous Fs →
        rectLoopWork (fun θ => Fs θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ) θ₀ u v =
          rectLoopWork Fs θ₀ u v + rectLoopWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v := by
      intro Fs hFs
      have hseg_add : ∀ a b : E,
          segWork (fun θ => Fs θ + modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ) a b =
            segWork Fs a b + segWork (modFieldCurl η g₁ g₂ Hlin₁ Hlin₂) a b := fun a b => by
        unfold segWork
        simp_rw [inner_add_left]
        exact intervalIntegral.integral_add
          (((hFs.comp (continuous_const.add (continuous_id.smul continuous_const))).inner
            continuous_const).intervalIntegrable 0 1)
          (((hcurl_cont.comp (continuous_const.add (continuous_id.smul continuous_const))).inner
            continuous_const).intervalIntegrable 0 1)
      unfold rectLoopWork
      rw [hseg_add, hseg_add, hseg_add, hseg_add]
      ring
    have hbea_eq : beaModField21 η g₁ g₂ Hlin₁ Hlin₂ =
        fun θ => beaModFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ +
          modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := rfl
    have hmod_eq : modField21 η g₁ g₂ Hlin₁ Hlin₂ =
        fun θ => modFieldSymZero η g₁ g₂ Hlin₁ Hlin₂ θ +
          modFieldCurl η g₁ g₂ Hlin₁ Hlin₂ θ := by
      ext θ; unfold modField21 modFieldSymZero modFieldCurl; module
    have hbea_val : rectLoopWork (beaModField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
      rw [hbea_eq, hadd_loop _ hbeaSym_cont, hb0, zero_add, hcurl_val]
    have hmod_val : rectLoopWork (modField21 η g₁ g₂ Hlin₁ Hlin₂) θ₀ u v =
        η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
      rw [hmod_eq, hadd_loop _ hmodSym_cont, hs0, zero_add, hcurl_val]
    exact ⟨hs0, hb0, hcurl_val, hbea_val, hmod_val⟩
  refine ⟨hloop_all, fun hη hnoncomm θ₀ => ?_⟩
  have hex : ∃ u : E, H₂ (H₁ u) - H₁ (H₂ u) ≠ 0 := by
    by_contra hnot
    push Not at hnot
    apply hnoncomm
    ext u
    exact sub_eq_zero.mp (hnot u)
  obtain ⟨u, hu⟩ := hex
  let v : E := H₂ (H₁ u) - H₁ (H₂ u)
  have hpos : 0 < inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) := by
    change 0 < inner ℝ v v
    rw [real_inner_self_eq_norm_sq]
    exact sq_pos_of_pos (norm_pos_iff.mpr hu)
  have hprod_ne : η * inner ℝ v (H₂ (H₁ u) - H₁ (H₂ u)) ≠ 0 :=
    mul_ne_zero hη hpos.ne'
  refine ⟨u, v, ?_, ?_⟩
  · rw [(hloop_all θ₀ u v).2.2.2.1]; exact hprod_ne
  · rw [(hloop_all θ₀ u v).2.2.2.2]; exact hprod_ne

/-! ### Differentiated Binary Cross-Entropy `Real.tanh` and `relu` 2D Calculus Witnesses -/

/-- Exact Binary Cross-Entropy loss `ℓ_BCE(z, y) = log(1 + exp(z)) - y * z`. -/
def bceLoss (z y : ℝ) : ℝ := Real.log (1 + Real.exp z) - y * z

/-- First derivative of Binary Cross-Entropy loss: `(d/dz) ℓ_BCE(z, y) = sigmoid(z) - y`. -/
lemma hasDerivAt_bceLoss (z y : ℝ) :
    HasDerivAt (fun t => bceLoss t y) (sigmoid z - y) z := by
  have h1 : HasDerivAt (fun t => 1 + Real.exp t) (Real.exp z) z := by
    simpa using (Real.hasDerivAt_exp z).const_add 1
  have hlog : HasDerivAt (fun t => Real.log (1 + Real.exp t))
      (Real.exp z / (1 + Real.exp z)) z :=
    h1.log (by positivity)
  have hlin : HasDerivAt (fun t => y * t) y z := by
    simpa using (hasDerivAt_id z).const_mul y
  refine (hlog.sub hlin).congr_deriv ?_
  rw [sigmoid_eq_exp_div]

/-- First derivative of `sigmoid`: `sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))`. -/
lemma hasDerivAt_sigmoid (z : ℝ) :
    HasDerivAt sigmoid (sigmoid z * (1 - sigmoid z)) z := by
  unfold sigmoid
  have h1 : HasDerivAt (fun t => 1 + Real.exp (-t)) (-Real.exp (-z)) z := by
    simpa using ((Real.hasDerivAt_exp (-z)).comp z (hasDerivAt_neg z)).const_add 1
  have hne : 1 + Real.exp (-z) ≠ 0 := by positivity
  refine (h1.inv hne).congr_deriv ?_
  field_simp [hne]
  ring

/-- Second derivative of Binary Cross-Entropy loss:
`(d/dz)(sigmoid(z) - y) = sigmoid(z) * (1 - sigmoid(z))`. -/
lemma hasDerivAt_bceDeriv1 (z y : ℝ) :
    HasDerivAt (fun t => sigmoid t - y) (sigmoid z * (1 - sigmoid z)) z := by
  simpa using (hasDerivAt_sigmoid z).sub_const y

/-- Exact derivative of `relu` on the open active half-line `z > 0`. -/
lemma hasDerivAt_relu_of_pos {z : ℝ} (hz : 0 < z) : HasDerivAt relu 1 z := by
  have hev : relu =ᶠ[𝓝 z] id := by
    filter_upwards [isOpen_Ioi.mem_nhds hz] with t (ht : 0 < t)
    exact max_eq_left ht.le
  exact (hasDerivAt_id z).congr_of_eventuallyEq hev

/-- 2D Binary Cross-Entropy `Real.tanh` loss `ℓ_BCE(θ₁ * tanh(θ₀ * x), 0)` on `(θ₀, θ₁)`. -/
def tanh2dBceLoss (x : ℝ) (θ : EuclideanSpace ℝ (Fin 2)) : ℝ :=
  bceLoss (θ 1 * Real.tanh (θ 0 * x)) 0

/-- 2D Binary Cross-Entropy `relu` loss `ℓ_BCE(θ₁ * relu(θ₀ * x), 0)` on `(θ₀, θ₁)`. -/
def relu2dBceLoss (x : ℝ) (θ : EuclideanSpace ℝ (Fin 2)) : ℝ :=
  bceLoss (θ 1 * relu (θ 0 * x)) 0

/-- Open active half-space `{θ ∈ ℝ² | 0 < θ₀}` for the 2D `relu` witness (`x > 0`). -/
def activeHalfSpace2d : Set (EuclideanSpace ℝ (Fin 2)) := {θ | 0 < θ 0}

private def coordCLM2 (i : Fin 2) : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ :=
  innerSL ℝ (stdBasis 2 i)

@[simp] private lemma coordCLM2_apply (i : Fin 2) (θ : EuclideanSpace ℝ (Fin 2)) :
    coordCLM2 i θ = θ i := by
  simp [coordCLM2, real_inner_comm, stdBasis_inner_left]

private lemma coord_eq_coordCLM2 (i : Fin 2) :
    (fun θ : EuclideanSpace ℝ (Fin 2) => θ i) = ⇑(coordCLM2 i) := by
  ext θ; exact (coordCLM2_apply i θ).symm

private lemma hasFDerivAt_coord2 (i : Fin 2) (θ : EuclideanSpace ℝ (Fin 2)) :
    HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v i) (coordCLM2 i) θ := by
  rw [coord_eq_coordCLM2 i]
  exact (coordCLM2 i).hasFDerivAt

private lemma differentiable_coord2 (i : Fin 2) :
    Differentiable ℝ (fun v : EuclideanSpace ℝ (Fin 2) => v i) :=
  fun θ => (hasFDerivAt_coord2 i θ).differentiableAt

private lemma continuous_coord2 (i : Fin 2) :
    Continuous (fun v : EuclideanSpace ℝ (Fin 2) => v i) := by
  rw [coord_eq_coordCLM2 i]
  exact (coordCLM2 i).continuous

private lemma hasDerivAt_tanhSlope (z : ℝ) :
    HasDerivAt tanhSlope (-2 * Real.tanh z * tanhSlope z) z := by
  have hfn : tanhSlope = fun t => 1 - Real.tanh t * Real.tanh t := by
    ext t; unfold tanhSlope; ring
  have ht := hasDerivAt_tanh z
  have hd : HasDerivAt (fun t => 1 - Real.tanh t * Real.tanh t)
      (-2 * Real.tanh z * tanhSlope z) z :=
    ((ht.mul ht).const_sub 1).congr_deriv (by ring)
  rwa [← hfn] at hd

private lemma differentiable_tanh : Differentiable ℝ Real.tanh :=
  fun z => (hasDerivAt_tanh z).differentiableAt

private lemma differentiable_tanhSlope : Differentiable ℝ tanhSlope :=
  fun z => (hasDerivAt_tanhSlope z).differentiableAt

private lemma differentiable_sigmoid : Differentiable ℝ sigmoid :=
  fun z => (hasDerivAt_sigmoid z).differentiableAt

private lemma hasFDerivAt_bce0_comp_logit
    {z : EuclideanSpace ℝ (Fin 2) → ℝ}
    {gz : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2)}
    {Hz : EuclideanSpace ℝ (Fin 2) →
      (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))}
    {U : Set (EuclideanSpace ℝ (Fin 2))}
    (hz : ∀ θ ∈ U, HasFDerivAt z (innerSL ℝ (gz θ)) θ)
    (hgz : ∀ θ ∈ U, HasFDerivAt gz (Hz θ) θ) :
    let gL : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => sigmoid (z θ) • gz θ
    let HL : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ => (sigmoid (z θ) * (1 - sigmoid (z θ))) •
        (innerSL ℝ (gz θ)).smulRight (gz θ) + sigmoid (z θ) • Hz θ
    (∀ θ ∈ U, HasFDerivAt (fun v => bceLoss (z v) 0) (innerSL ℝ (gL θ)) θ) ∧
    (∀ θ ∈ U, HasFDerivAt gL (HL θ) θ) := by
  intro gL HL
  constructor
  · intro θ hθ
    have hcomp := (hasDerivAt_bceLoss (z θ) 0).comp_hasFDerivAt θ (hz θ hθ)
    refine hcomp.congr_fderiv ?_
    ext w
    simp [gL, sub_zero, innerSL_apply_apply]
  · intro θ hθ
    have hsig : HasFDerivAt (sigmoid ∘ z)
        ((sigmoid (z θ) * (1 - sigmoid (z θ))) • innerSL ℝ (gz θ)) θ :=
      (hasDerivAt_sigmoid (z θ)).comp_hasFDerivAt θ (hz θ hθ)
    have hsig' : HasFDerivAt (fun v => sigmoid (z v))
        ((sigmoid (z θ) * (1 - sigmoid (z θ))) • innerSL ℝ (gz θ)) θ := hsig
    refine (hsig'.smul (hgz θ hθ)).congr_fderiv ?_
    ext w i
    simp only [HL, ContinuousLinearMap.smulRight_apply, _root_.add_apply, _root_.smul_apply,
      innerSL_apply_apply, smul_smul, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    ring

/-- **Genuine Differentiated Binary Cross-Entropy `Real.tanh` and `relu` Witnesses**:
1. For `Real.tanh` at `θ_* = (0, 1)`, `tanh2dBceLoss x` is globally `C³` with exact Fréchet
   gradient `tanh2dGrad0 x` and exact Fréchet Hessian matrix `tanh2dHess0 x`; for two inputs
   `x = 1, 2` and any `η ≠ 0`, `[H₂(θ_*), H₁(θ_*)] ≠ 0` and **no scalar potential `Φ`** exists
   on any neighborhood of `θ_*`.
2. For `relu` with `x > 0` on the open active half-space `activeHalfSpace2d = {θ | 0 < θ₀}`
   containing `θ_+ = (1, 0)`, `relu2dBceLoss x` is `C³` on `activeHalfSpace2d` with exact
   Fréchet gradient `relu2dGrad0 x` and exact Fréchet Hessian matrix `relu2dHess0 x` at `θ_+`;
   for `x = 1, 2` and any `η ≠ 0`, `[H₂(θ_+), H₁(θ_+)] ≠ 0` and **no scalar potential `Φ`**
   exists on any neighborhood of `θ_+`. -/
theorem bce_tanh_and_relu_calculus_witnesses :
    let θ_tanh : EuclideanSpace ℝ (Fin 2) :=
      (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, 1]
    let θ_relu : EuclideanSpace ℝ (Fin 2) :=
      (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![1, 0]
    (∀ x : ℝ, ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
      (∀ θ, HasFDerivAt (tanh2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
      (∀ θ, HasFDerivAt g (H θ) θ) ∧
      HasFDerivAt H DH θ_tanh ∧
      g θ_tanh = tanh2dGrad0 x ∧
      clmToMatrix (H θ_tanh) = tanh2dHess0 x) ∧
    (IsOpen activeHalfSpace2d ∧ θ_relu ∈ activeHalfSpace2d ∧
      ∀ {x : ℝ}, 0 < x →
        ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
          (H : EuclideanSpace ℝ (Fin 2) →
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
          (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g (H θ) θ) ∧
        HasFDerivAt H DH θ_relu ∧
        g θ_relu = relu2dGrad0 x ∧
        clmToMatrix (H θ_relu) = relu2dHess0 x) ∧
    (∀ {η : ℝ}, η ≠ 0 →
      (∃ (g₁ g₂ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
          (H₁ H₂ : EuclideanSpace ℝ (Fin 2) →
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
        (∀ θ, HasFDerivAt (tanh2dBceLoss 1) (innerSL ℝ (g₁ θ)) θ) ∧
        (∀ θ, HasFDerivAt (tanh2dBceLoss 2) (innerSL ℝ (g₂ θ)) θ) ∧
        (∀ θ, HasFDerivAt g₁ (H₁ θ) θ) ∧
        (∀ θ, HasFDerivAt g₂ (H₂ θ) θ) ∧
        (H₂ θ_tanh).comp (H₁ θ_tanh) ≠ (H₁ θ_tanh).comp (H₂ θ_tanh) ∧
        ∀ s ∈ 𝓝 θ_tanh, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
          ∀ θ ∈ s, HasFDerivAt Φ
            (-innerSL ℝ (beaModField21 η g₁ g₂
              (fun v => (H₁ v).toLinearMap) (fun v => (H₂ v).toLinearMap) θ)) θ) ∧
      (∃ (g₁ g₂ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
          (H₁ H₂ : EuclideanSpace ℝ (Fin 2) →
            (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss 1) (innerSL ℝ (g₁ θ)) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss 2) (innerSL ℝ (g₂ θ)) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g₁ (H₁ θ) θ) ∧
        (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g₂ (H₂ θ) θ) ∧
        (H₂ θ_relu).comp (H₁ θ_relu) ≠ (H₁ θ_relu).comp (H₂ θ_relu) ∧
        ∀ s ∈ 𝓝 θ_relu, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
          ∀ θ ∈ (s ∩ activeHalfSpace2d), HasFDerivAt Φ
            (-innerSL ℝ (beaModField21 η g₁ g₂
              (fun v => (H₁ v).toLinearMap) (fun v => (H₂ v).toLinearMap) θ)) θ)) := by
  intro θ_tanh θ_relu
  let e0 : EuclideanSpace ℝ (Fin 2) := stdBasis 2 0
  let e1 : EuclideanSpace ℝ (Fin 2) := stdBasis 2 1
  -- 1. Real.tanh 2D BCE calculus witness
  have htanh_wit : ∀ x : ℝ,
      ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
      (∀ θ, HasFDerivAt (tanh2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
      (∀ θ, HasFDerivAt g (H θ) θ) ∧
      HasFDerivAt H DH θ_tanh ∧
      g θ_tanh = tanh2dGrad0 x ∧
      clmToMatrix (H θ_tanh) = tanh2dHess0 x := by
    intro x
    let z : EuclideanSpace ℝ (Fin 2) → ℝ := fun θ => θ 1 * Real.tanh (θ 0 * x)
    let gz : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => (θ 1 * x * tanhSlope (θ 0 * x)) • e0 + Real.tanh (θ 0 * x) • e1
    let Hz : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ =>
        (θ 1 * x ^ 2 * (-2 * Real.tanh (θ 0 * x) * tanhSlope (θ 0 * x))) •
          (coordCLM2 0).smulRight e0 +
        (x * tanhSlope (θ 0 * x)) • (coordCLM2 1).smulRight e0 +
        (x * tanhSlope (θ 0 * x)) • (coordCLM2 0).smulRight e1
    have hθ0x : ∀ θ, HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 0 * x)
        (x • coordCLM2 0) θ := fun θ => by
      refine ((hasFDerivAt_coord2 0 θ).mul_const x).congr_fderiv ?_
      ext w; simp
    have hz : ∀ θ ∈ (Set.univ : Set (EuclideanSpace ℝ (Fin 2))),
        HasFDerivAt z (innerSL ℝ (gz θ)) θ := fun θ _ => by
      have ht0 := (hasDerivAt_tanh (θ 0 * x)).comp_hasFDerivAt θ (hθ0x θ)
      have ht : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => Real.tanh (v 0 * x))
          (tanhSlope (θ 0 * x) • (x • coordCLM2 0)) θ := ht0
      have hc1 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 1) (coordCLM2 1) θ :=
        hasFDerivAt_coord2 1 θ
      refine (hc1.mul ht).congr_fderiv ?_
      ext w
      simp only [_root_.add_apply, _root_.smul_apply, coordCLM2_apply, smul_eq_mul,
        innerSL_apply_apply, gz, inner_add_left, real_inner_smul_left]
      have hw0 : inner ℝ e0 w = w 0 := by rw [real_inner_comm, stdBasis_inner_left]
      have hw1 : inner ℝ e1 w = w 1 := by rw [real_inner_comm, stdBasis_inner_left]
      rw [hw0, hw1]; ring
    have hgz : ∀ θ ∈ (Set.univ : Set (EuclideanSpace ℝ (Fin 2))),
        HasFDerivAt gz (Hz θ) θ := fun θ _ => by
      have hts0 := (hasDerivAt_tanhSlope (θ 0 * x)).comp_hasFDerivAt θ (hθ0x θ)
      have hts : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => tanhSlope (v 0 * x))
          ((-2 * Real.tanh (θ 0 * x) * tanhSlope (θ 0 * x)) • (x • coordCLM2 0)) θ := hts0
      have ht0 := (hasDerivAt_tanh (θ 0 * x)).comp_hasFDerivAt θ (hθ0x θ)
      have ht : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => Real.tanh (v 0 * x))
          (tanhSlope (θ 0 * x) • (x • coordCLM2 0)) θ := ht0
      have hc1x : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 1 * x)
          (x • coordCLM2 1) θ := by
        refine ((hasFDerivAt_coord2 1 θ).mul_const x).congr_fderiv ?_
        ext w; simp
      have hterm0 := (hc1x.mul hts).smul_const e0
      have hterm1 := ht.smul_const e1
      refine (hterm0.fun_add hterm1).congr_fderiv ?_
      ext w i
      simp only [Hz, _root_.add_apply, _root_.smul_apply, ContinuousLinearMap.smulRight_apply,
        coordCLM2_apply, smul_smul, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
      ring
    obtain ⟨hL, hgL⟩ := hasFDerivAt_bce0_comp_logit hz hgz
    let gL : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => sigmoid (z θ) • gz θ
    let HL : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ => (sigmoid (z θ) * (1 - sigmoid (z θ))) •
        (innerSL ℝ (gz θ)).smulRight (gz θ) + sigmoid (z θ) • Hz θ
    have hHL_diff : Differentiable ℝ HL := by
      have hc0 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 0) :=
        differentiable_coord2 0
      have hc1 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 1) :=
        differentiable_coord2 1
      have harg : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 0 * x) :=
        hc0.mul_const x
      have hdt : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => Real.tanh (θ 0 * x)) :=
        differentiable_tanh.comp harg
      have hdts : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => tanhSlope (θ 0 * x)) :=
        differentiable_tanhSlope.comp harg
      have hdz : Differentiable ℝ z := hc1.mul hdt
      have hdsig : Differentiable ℝ (fun θ => sigmoid (z θ)) :=
        differentiable_sigmoid.comp hdz
      have hdgz : Differentiable ℝ gz :=
        (((hc1.mul_const x).mul hdts).smul_const e0).add (hdt.smul_const e1)
      have hdHz : Differentiable ℝ Hz := by
        refine ((((hc1.mul_const (x ^ 2)).mul (((hdt.const_mul (-2)).mul hdts))).smul_const
          ((coordCLM2 0).smulRight e0)).add
          ((hdts.const_mul x).smul_const ((coordCLM2 1).smulRight e0))).add
          ((hdts.const_mul x).smul_const ((coordCLM2 0).smulRight e1))
      let smulR : (EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ) →L[ℝ]
          EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
        ContinuousLinearMap.smulRightL ℝ (EuclideanSpace ℝ (Fin 2)) (EuclideanSpace ℝ (Fin 2))
      have hrank1 : Differentiable ℝ
          (fun θ => (innerSL ℝ (gz θ)).smulRight (gz θ)) := fun θ =>
        (smulR.hasFDerivAt_of_bilinear
          (((innerBilCLM (EuclideanSpace ℝ (Fin 2))).differentiable.comp hdgz) θ).hasFDerivAt
          (hdgz θ).hasFDerivAt).differentiableAt
      exact ((hdsig.mul (hdsig.const_sub 1)).smul hrank1).add (hdsig.smul hdHz)
    refine ⟨gL, HL, fderiv ℝ HL θ_tanh, fun θ => hL θ trivial, fun θ => hgL θ trivial,
      (hHL_diff θ_tanh).hasFDerivAt, ?_, ?_⟩
    · have ht0 : θ_tanh 0 = 0 := rfl
      have ht1 : θ_tanh 1 = 1 := rfl
      ext i
      (fin_cases i <;>
        simp [gL, z, gz, ht0, ht1, Real.tanh_zero, tanhSlope, sigmoid_zero,
          e0, e1, stdBasis_apply, tanh2dGrad0]); ring
    · have ht0 : θ_tanh 0 = 0 := rfl
      have ht1 : θ_tanh 1 = 1 := rfl
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [clmToMatrix, HL, z, gz, Hz, ht0, ht1, Real.tanh_zero, tanhSlope, sigmoid_zero,
          e0, e1, stdBasis_apply, tanh2dHess0, PiLp.inner_apply] <;> ring
  -- 2. relu 2D BCE calculus witness on activeHalfSpace2d
  have hopen_relu : IsOpen activeHalfSpace2d :=
    isOpen_lt continuous_const (continuous_coord2 0)
  have hmem_relu : θ_relu ∈ activeHalfSpace2d := by
    change (0 : ℝ) < (1 : ℝ); norm_num
  have hrelu_wit : ∀ {x : ℝ}, 0 < x →
      ∃ (g : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (DH : EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2))),
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss x) (innerSL ℝ (g θ)) θ) ∧
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g (H θ) θ) ∧
      HasFDerivAt H DH θ_relu ∧
      g θ_relu = relu2dGrad0 x ∧
      clmToMatrix (H θ_relu) = relu2dHess0 x := by
    intro x hx
    let z : EuclideanSpace ℝ (Fin 2) → ℝ := fun θ => θ 1 * (θ 0 * x)
    let gz : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => (θ 1 * x) • e0 + (θ 0 * x) • e1
    let Hz_const : EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2) :=
      x • (coordCLM2 1).smulRight e0 + x • (coordCLM2 0).smulRight e1
    let Hz : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun _ => Hz_const
    have hz : ∀ θ ∈ activeHalfSpace2d, HasFDerivAt z (innerSL ℝ (gz θ)) θ := fun θ _ => by
      have hc0x : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 0 * x)
          (x • coordCLM2 0) θ := by
        refine ((hasFDerivAt_coord2 0 θ).mul_const x).congr_fderiv ?_
        ext w; simp
      have hc1 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => v 1) (coordCLM2 1) θ :=
        hasFDerivAt_coord2 1 θ
      refine (hc1.mul hc0x).congr_fderiv ?_
      ext w
      simp only [_root_.add_apply, _root_.smul_apply, coordCLM2_apply, smul_eq_mul,
        innerSL_apply_apply, gz, inner_add_left, real_inner_smul_left]
      have hw0 : inner ℝ e0 w = w 0 := by rw [real_inner_comm, stdBasis_inner_left]
      have hw1 : inner ℝ e1 w = w 1 := by rw [real_inner_comm, stdBasis_inner_left]
      rw [hw0, hw1]; ring
    have hgz : ∀ θ ∈ activeHalfSpace2d, HasFDerivAt gz (Hz θ) θ := fun θ _ => by
      have h0 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => (v 1 * x) • e0)
          (x • (coordCLM2 1).smulRight e0) θ := by
        refine (((hasFDerivAt_coord2 1 θ).mul_const x).smul_const e0).congr_fderiv ?_
        ext w; simp [ContinuousLinearMap.smulRight_apply, smul_smul]
      have h1 : HasFDerivAt (fun v : EuclideanSpace ℝ (Fin 2) => (v 0 * x) • e1)
          (x • (coordCLM2 0).smulRight e1) θ := by
        refine (((hasFDerivAt_coord2 0 θ).mul_const x).smul_const e1).congr_fderiv ?_
        ext w; simp [ContinuousLinearMap.smulRight_apply, smul_smul]
      exact h0.fun_add h1
    obtain ⟨hL_lin, hgL⟩ := hasFDerivAt_bce0_comp_logit hz hgz
    let gL : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun θ => sigmoid (z θ) • gz θ
    let HL : EuclideanSpace ℝ (Fin 2) →
        (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
      fun θ => (sigmoid (z θ) * (1 - sigmoid (z θ))) •
        (innerSL ℝ (gz θ)).smulRight (gz θ) + sigmoid (z θ) • Hz θ
    have hL_relu : ∀ θ ∈ activeHalfSpace2d,
        HasFDerivAt (relu2dBceLoss x) (innerSL ℝ (gL θ)) θ := fun θ hθ => by
      have hev : relu2dBceLoss x =ᶠ[𝓝 θ] (fun v => bceLoss (z v) 0) := by
        filter_upwards [hopen_relu.mem_nhds hθ] with v (hv : 0 < v 0)
        simp only [relu2dBceLoss, relu, z]
        rw [max_eq_left (mul_pos hv hx).le]
      exact (hL_lin θ hθ).congr_of_eventuallyEq hev
    have hHL_diff : Differentiable ℝ HL := by
      have hc0 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 0) :=
        differentiable_coord2 0
      have hc1 : Differentiable ℝ (fun θ : EuclideanSpace ℝ (Fin 2) => θ 1) :=
        differentiable_coord2 1
      have hdz : Differentiable ℝ z := hc1.mul (hc0.mul_const x)
      have hdsig : Differentiable ℝ (fun θ => sigmoid (z θ)) :=
        differentiable_sigmoid.comp hdz
      have hdgz : Differentiable ℝ gz :=
        ((hc1.mul_const x).smul_const e0).add ((hc0.mul_const x).smul_const e1)
      let smulR : (EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ) →L[ℝ]
          EuclideanSpace ℝ (Fin 2) →L[ℝ]
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)) :=
        ContinuousLinearMap.smulRightL ℝ (EuclideanSpace ℝ (Fin 2)) (EuclideanSpace ℝ (Fin 2))
      have hrank1 : Differentiable ℝ
          (fun θ => (innerSL ℝ (gz θ)).smulRight (gz θ)) := fun θ =>
        (smulR.hasFDerivAt_of_bilinear
          (((innerBilCLM (EuclideanSpace ℝ (Fin 2))).differentiable.comp hdgz) θ).hasFDerivAt
          (hdgz θ).hasFDerivAt).differentiableAt
      exact ((hdsig.mul (hdsig.const_sub 1)).smul hrank1).add (hdsig.smul_const Hz_const)
    refine ⟨gL, HL, fderiv ℝ HL θ_relu, hL_relu, hgL, (hHL_diff θ_relu).hasFDerivAt, ?_, ?_⟩
    · have hr0 : θ_relu 0 = 1 := rfl
      have hr1 : θ_relu 1 = 0 := rfl
      ext i
      (fin_cases i <;>
        simp [gL, z, gz, hr0, hr1, sigmoid_zero, e0, e1, stdBasis_apply, relu2dGrad0]); ring
    · have hr0 : θ_relu 0 = 1 := rfl
      have hr1 : θ_relu 1 = 0 := rfl
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [clmToMatrix, HL, z, gz, Hz, Hz_const, hr0, hr1, sigmoid_zero,
          e0, e1, stdBasis_apply, relu2dHess0, PiLp.inner_apply] <;> ring
  refine ⟨htanh_wit, ⟨hopen_relu, hmem_relu, fun hx => hrelu_wit hx⟩, fun {η} hη => ⟨?_, ?_⟩⟩
  · obtain ⟨g₁, H₁, DH₁, hL₁, hg₁, hH₁, _, hM₁⟩ := htanh_wit 1
    obtain ⟨g₂, H₂, DH₂, hL₂, hg₂, hH₂, _, hM₂⟩ := htanh_wit 2
    have hnoncomm : (H₂ θ_tanh).comp (H₁ θ_tanh) ≠ (H₁ θ_tanh).comp (H₂ θ_tanh) := by
      intro heq
      have hmat := congrArg clmToMatrix heq
      rw [clmToMatrix_comp, clmToMatrix_comp, hM₁, hM₂] at hmat
      have h01 := congrArg (fun M => M 0 1) hmat
      simp [Matrix.mul_apply, Fin.sum_univ_two, tanh2dHess0] at h01
      norm_num at h01
    refine ⟨g₁, g₂, H₁, H₂, hL₁, hL₂, hg₁, hg₂, hnoncomm, fun s hs => ?_⟩
    exact (no_scalar_potential_of_noncommuting_hessians_c3 hη hs
      (fun θ _ => hL₁ θ) (fun θ _ => hL₂ θ) (fun θ _ => hg₁ θ) (fun θ _ => hg₂ θ)
      hH₁ hH₂ hnoncomm).1
  · obtain ⟨g₁, H₁, DH₁, hL₁, hg₁, hH₁, _, hM₁⟩ := hrelu_wit (by norm_num : (0 : ℝ) < 1)
    obtain ⟨g₂, H₂, DH₂, hL₂, hg₂, hH₂, _, hM₂⟩ := hrelu_wit (by norm_num : (0 : ℝ) < 2)
    have hnoncomm : (H₂ θ_relu).comp (H₁ θ_relu) ≠ (H₁ θ_relu).comp (H₂ θ_relu) := by
      intro heq
      have hmat := congrArg clmToMatrix heq
      rw [clmToMatrix_comp, clmToMatrix_comp, hM₁, hM₂] at hmat
      have h01 := congrArg (fun M => M 0 1) hmat
      simp [Matrix.mul_apply, Fin.sum_univ_two, relu2dHess0] at h01
      norm_num at h01
    refine ⟨g₁, g₂, H₁, H₂, hL₁, hL₂, hg₁, hg₂, hnoncomm, fun s hs => ?_⟩
    have hs_inter : s ∩ activeHalfSpace2d ∈ 𝓝 θ_relu :=
      Filter.inter_mem hs (hopen_relu.mem_nhds hmem_relu)
    exact (no_scalar_potential_of_noncommuting_hessians_c3 hη hs_inter
      (fun θ hθ => hL₁ θ hθ.2) (fun θ hθ => hL₂ θ hθ.2)
      (fun θ hθ => hg₁ θ hθ.2) (fun θ hθ => hg₂ θ hθ.2)
      hH₁ hH₂ hnoncomm).1

/-! ## Section 3: 2-Layer Binary CE MLP, Three-Way Dichotomy & Commutator Staircase (Theorem 3.3) -/

/-- Flat parameter index for a 2-layer MLP `(W0, b0, W1, b1)` of widths `d → m → c`. -/
abbrev MLP2Idx (d m c : ℕ) := (Fin m × Fin d) ⊕ Fin m ⊕ (Fin c × Fin m) ⊕ Fin c

/-- Parameter space of a 2-layer MLP of widths `d → m → c` as a Euclidean space. -/
abbrev MLP2 (d m c : ℕ) := EuclideanSpace ℝ (MLP2Idx d m c)

/-- Accessor for input-to-hidden weight `W0 j k`. -/
def mlpW0 {d m c : ℕ} (θ : MLP2 d m c) (j : Fin m) (k : Fin d) : ℝ :=
  θ (Sum.inl (j, k))

/-- Accessor for hidden bias `b0 j`. -/
def mlpb0 {d m c : ℕ} (θ : MLP2 d m c) (j : Fin m) : ℝ :=
  θ (Sum.inr (Sum.inl j))

/-- Accessor for hidden-to-output weight `W1 o j`. -/
def mlpW1 {d m c : ℕ} (θ : MLP2 d m c) (o : Fin c) (j : Fin m) : ℝ :=
  θ (Sum.inr (Sum.inr (Sum.inl (o, j))))

/-- Accessor for output bias `b1 o`. -/
def mlpb1 {d m c : ℕ} (θ : MLP2 d m c) (o : Fin c) : ℝ :=
  θ (Sum.inr (Sum.inr (Sum.inr o)))

/-- Constructor for `MLP2 d m c` from `(W0, b0, W1, b1)`. -/
def mkMLP2 {d m c : ℕ}
    (W0 : Fin m → Fin d → ℝ) (b0 : Fin m → ℝ)
    (W1 : Fin c → Fin m → ℝ) (b1 : Fin c → ℝ) : MLP2 d m c :=
  (WithLp.linearEquiv 2 ℝ (MLP2Idx d m c → ℝ)).symm fun
    | Sum.inl (j, k) => W0 j k
    | Sum.inr (Sum.inl j) => b0 j
    | Sum.inr (Sum.inr (Sum.inl (o, j))) => W1 o j
    | Sum.inr (Sum.inr (Sum.inr o)) => b1 o

@[simp] private lemma mlpW0_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (j : Fin m) (k : Fin d) :
    mlpW0 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) j k = W0 j k := rfl
@[simp] private lemma mlpb0_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (j : Fin m) :
    mlpb0 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) j = b0 j := rfl
@[simp] private lemma mlpW1_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (o : Fin c) (j : Fin m) :
    mlpW1 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) o j = W1 o j := rfl
@[simp] private lemma mlpb1_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (o : Fin c) :
    mlpb1 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) o = b1 o := rfl

@[simp] private lemma mlpW0_add {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) (k : Fin d) :
    mlpW0 (u + v) j k = mlpW0 u j k + mlpW0 v j k := rfl
@[simp] private lemma mlpb0_add {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) :
    mlpb0 (u + v) j = mlpb0 u j + mlpb0 v j := rfl
@[simp] private lemma mlpW1_add {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) (j : Fin m) :
    mlpW1 (u + v) o j = mlpW1 u o j + mlpW1 v o j := rfl
@[simp] private lemma mlpb1_add {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) :
    mlpb1 (u + v) o = mlpb1 u o + mlpb1 v o := rfl

@[simp] private lemma mlpW0_sub {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) (k : Fin d) :
    mlpW0 (u - v) j k = mlpW0 u j k - mlpW0 v j k := rfl
@[simp] private lemma mlpb0_sub {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) :
    mlpb0 (u - v) j = mlpb0 u j - mlpb0 v j := rfl
@[simp] private lemma mlpW1_sub {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) (j : Fin m) :
    mlpW1 (u - v) o j = mlpW1 u o j - mlpW1 v o j := rfl
@[simp] private lemma mlpb1_sub {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) :
    mlpb1 (u - v) o = mlpb1 u o - mlpb1 v o := rfl

@[simp] private lemma mlpW0_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (j : Fin m) (k : Fin d) :
    mlpW0 (r • u) j k = r * mlpW0 u j k := rfl
@[simp] private lemma mlpb0_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (j : Fin m) :
    mlpb0 (r • u) j = r * mlpb0 u j := rfl
@[simp] private lemma mlpW1_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (o : Fin c) (j : Fin m) :
    mlpW1 (r • u) o j = r * mlpW1 u o j := rfl
@[simp] private lemma mlpb1_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (o : Fin c) :
    mlpb1 (r • u) o = r * mlpb1 u o := rfl

@[simp] private lemma mlpW0_zero {d m c : ℕ} (j : Fin m) (k : Fin d) :
    mlpW0 (0 : MLP2 d m c) j k = 0 := rfl
@[simp] private lemma mlpb0_zero {d m c : ℕ} (j : Fin m) :
    mlpb0 (0 : MLP2 d m c) j = 0 := rfl
@[simp] private lemma mlpW1_zero {d m c : ℕ} (o : Fin c) (j : Fin m) :
    mlpW1 (0 : MLP2 d m c) o j = 0 := rfl
@[simp] private lemma mlpb1_zero {d m c : ℕ} (o : Fin c) :
    mlpb1 (0 : MLP2 d m c) o = 0 := rfl

/-- A Binary Cross-Entropy sample `(x, y, mask)` for `MLP2 d m c`, where `mask o = 1` selects
active output heads (e.g. `mask = fun _ => 1` for full BCE, or `Pi.single b 1` for per-branch BCE). -/
structure BCESample (d c : ℕ) where
  x : Fin d → ℝ
  y : Fin c → ℝ
  mask : Fin c → ℝ

/-- Exact single-sample Binary Cross-Entropy backprop gradient on `MLP2 d m c`. -/
def sampleGrad {d m c : ℕ} (σ slope : ℝ → ℝ) (s : BCESample d c) (θ : MLP2 d m c) :
    MLP2 d m c :=
  let hpre : Fin m → ℝ := fun j => (∑ k : Fin d, mlpW0 θ j k * s.x k) + mlpb0 θ j
  let hact : Fin m → ℝ := fun j => σ (hpre j)
  let logit : Fin c → ℝ := fun o => (∑ j : Fin m, mlpW1 θ o j * hact j) + mlpb1 θ o
  let δ1 : Fin c → ℝ := fun o => s.mask o * (sigmoid (logit o) - s.y o)
  let δ0 : Fin m → ℝ := fun j => (∑ o : Fin c, mlpW1 θ o j * δ1 o) * slope (hpre j)
  mkMLP2 (fun j k => δ0 j * s.x k) (fun j => δ0 j) (fun o j => δ1 o * hact j) (fun o => δ1 o)

/-- Mini-batch average Binary Cross-Entropy gradient for a non-empty batch `B`. -/
def batchGrad {d m c : ℕ} (σ slope : ℝ → ℝ) (B : List (BCESample d c)) (θ : MLP2 d m c) :
    MLP2 d m c :=
  ((B.length : ℝ)⁻¹) • (B.map (fun s => sampleGrad σ slope s θ)).sum

@[simp] private lemma batchGrad_singleton {d m c : ℕ} (σ slope : ℝ → ℝ)
    (s : BCESample d c) (θ : MLP2 d m c) :
    batchGrad σ slope [s] θ = sampleGrad σ slope s θ := by
  simp [batchGrad]

@[simp] private lemma batchGrad_pair {d m c : ℕ} (σ slope : ℝ → ℝ)
    (s₁ s₂ : BCESample d c) (θ : MLP2 d m c) :
    batchGrad σ slope [s₁, s₂] θ =
      (2 : ℝ)⁻¹ • (sampleGrad σ slope s₁ θ + sampleGrad σ slope s₂ θ) := by
  simp [batchGrad]

private lemma mlp2_ext {d m c : ℕ} {u v : MLP2 d m c}
    (hW0 : ∀ j k, mlpW0 u j k = mlpW0 v j k)
    (hb0 : ∀ j, mlpb0 u j = mlpb0 v j)
    (hW1 : ∀ o j, mlpW1 u o j = mlpW1 v o j)
    (hb1 : ∀ o, mlpb1 u o = mlpb1 v o) : u = v := by
  ext idx
  rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
  · exact hW0 j k
  · exact hb0 j
  · exact hW1 o j
  · exact hb1 o

/-- Coherent initialization for `MLP2 2 1 1`: `W0 = 0, b0 = 0, W1 = [[a]], b1 = 0`. -/
def symZeroInit (a : ℝ) : MLP2 2 1 1 :=
  mkMLP2 (fun _ _ => 0) (fun _ => 0) (fun _ _ => a) (fun _ => 0)

/-- 2-sample coherent batch `[([x₀, x₁], y), ([x₀, -x₁], y)]`. -/
def coherentBatch (x₀ x₁ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, x₁], fun _ => y, fun _ => 1⟩, ⟨![x₀, -x₁], fun _ => y, fun _ => 1⟩]

/-- 1-sample pure coherent batch `[([x₀, 0], y)]`. -/
def pureCoherentBatch (x₀ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, 0], fun _ => y, fun _ => 1⟩]

/-- Transverse micro-batch `B₁ = [([x₀, x₁], y)]`. -/
def microBatch₁ (x₀ x₁ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, x₁], fun _ => y, fun _ => 1⟩]

/-- Transverse micro-batch `B₂ = [([x₀, -x₁], y)]`. -/
def microBatch₂ (x₀ x₁ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, -x₁], fun _ => y, fun _ => 1⟩]

/-- Decoupled 2-branch initialization for `MLP2 2 2 2`: `W0 = diag(w₀, w₁), b0 = 0, W1 = 0, b1 = 0`. -/
def decoupledInit (w₀ w₁ : ℝ) : MLP2 2 2 2 :=
  mkMLP2 (fun j k => if j = k then (if j = 0 then w₀ else w₁) else 0)
    (fun _ => 0) (fun _ _ => 0) (fun _ => 0)

/-- Single-branch Binary CE batch on branch `b : Fin 2`. -/
def branchBatch (b : Fin 2) (x y : ℝ) : List (BCESample 2 2) :=
  [⟨fun k => if k = b then x else 0, fun _ => y, fun o => if o = b then 1 else 0⟩]

/-- Stage-0 subspace `U₀` in `MLP2 3 4 1`: all 4 hidden units share identical parameters. -/
def stage0Subspace : Submodule ℝ (MLP2 3 4 1) where
  carrier := {θ | ∀ j : Fin 4, (∀ k : Fin 3, mlpW0 θ j k = mlpW0 θ 0 k) ∧
    mlpb0 θ j = mlpb0 θ 0 ∧ mlpW1 θ 0 j = mlpW1 θ 0 0}
  add_mem' ha hb j := ⟨fun k => by simp [(ha j).1 k, (hb j).1 k],
    by simp [(ha j).2.1, (hb j).2.1],
    by simp [(ha j).2.2, (hb j).2.2]⟩
  zero_mem' j := ⟨fun _ => rfl, rfl, rfl⟩
  smul_mem' c _ ha j := ⟨fun k => by simp [(ha j).1 k],
    by simp [(ha j).2.1], by simp [(ha j).2.2]⟩

/-- Stage-1 subspace `U₁` in `MLP2 3 4 1`: pair-symmetric hidden units (`0 = 1` and `2 = 3`). -/
def stage1Subspace : Submodule ℝ (MLP2 3 4 1) where
  carrier := {θ | (∀ k : Fin 3, mlpW0 θ 0 k = mlpW0 θ 1 k ∧ mlpW0 θ 2 k = mlpW0 θ 3 k) ∧
    mlpb0 θ 0 = mlpb0 θ 1 ∧ mlpb0 θ 2 = mlpb0 θ 3 ∧
    mlpW1 θ 0 0 = mlpW1 θ 0 1 ∧ mlpW1 θ 0 2 = mlpW1 θ 0 3}
  add_mem' ha hb := ⟨fun k => ⟨by simp [(ha.1 k).1, (hb.1 k).1],
      by simp [(ha.1 k).2, (hb.1 k).2]⟩,
    by simp [ha.2.1, hb.2.1], by simp [ha.2.2.1, hb.2.2.1],
    by simp [ha.2.2.2.1, hb.2.2.2.1], by simp [ha.2.2.2.2, hb.2.2.2.2]⟩
  zero_mem' := ⟨fun _ => ⟨rfl, rfl⟩, rfl, rfl, rfl, rfl⟩
  smul_mem' c _ ha := ⟨fun k => ⟨by simp [(ha.1 k).1], by simp [(ha.1 k).2]⟩,
    by simp [ha.2.1], by simp [ha.2.2.1],
    by simp [ha.2.2.2.1], by simp [ha.2.2.2.2]⟩

private lemma stage0_le_stage1 : stage0Subspace ≤ stage1Subspace := by
  intro θ hθ
  refine ⟨fun k => ⟨((hθ 1).1 k).symm, (hθ 2).1 k |>.trans ((hθ 3).1 k).symm⟩,
    (hθ 1).2.1.symm, (hθ 2).2.1.trans (hθ 3).2.1.symm,
    (hθ 1).2.2.symm, (hθ 2).2.2.trans (hθ 3).2.2.symm⟩

/-- 4-hidden-unit initialization `W0 = 0, b0 = 0, W1 = [[a 0, a 1, a 2, a 3]], b1 = 0`. -/
def stairInit (a : Fin 4 → ℝ) : MLP2 3 4 1 :=
  mkMLP2 (fun _ _ => 0) (fun _ => 0) (fun _ j => a j) (fun _ => 0)

/-- Staircase probe micro-batches on `MLP2 3 4 1`: `([1, ±1, 0], y = 1)`. -/
def stairBatch₁ : List (BCESample 3 1) := [⟨![1, 1, 0], fun _ => 1, fun _ => 1⟩]
def stairBatch₂ : List (BCESample 3 1) := [⟨![1, -1, 0], fun _ => 1, fun _ => 1⟩]

private lemma coherent_grad_eq (σ slope : ℝ → ℝ) (x₀ x₁ y : ℝ) (θ : MLP2 2 1 1)
    (h01 : mlpW0 θ 0 1 = 0) :
    batchGrad σ slope (coherentBatch x₀ x₁ y) θ =
      batchGrad σ slope (pureCoherentBatch x₀ y) θ ∧
    mlpW0 (batchGrad σ slope (coherentBatch x₀ x₁ y) θ) 0 1 = 0 := by
  have hEq : batchGrad σ slope (coherentBatch x₀ x₁ y) θ =
      batchGrad σ slope (pureCoherentBatch x₀ y) θ := by
    refine mlp2_ext (fun j k => ?_) (fun j => ?_) (fun o j => ?_) (fun o => ?_)
    · fin_cases j; fin_cases k
      · simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
      · simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]
    · fin_cases j
      simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
    · fin_cases o; fin_cases j
      simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
    · fin_cases o
      simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
  refine ⟨hEq, ?_⟩
  rw [hEq]
  simp [pureCoherentBatch, sampleGrad]

private lemma regime1_shared_coherent (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1)
    (η a x₀ x₁ : ℝ) (ha : 0 < a) (hx₀ : x₀ ≠ 0) :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let θ := symZeroInit a
    0 < inner ℝ (batchGrad σ slope Bc θ) (batchGrad σ slope Bs θ) ∧
    sgdComm (batchGrad σ slope) η Bc Bs θ = 0 := by
  intro Bc Bs θ
  have h0 : mlpW0 θ 0 1 = 0 := rfl
  obtain ⟨hg0, hg01⟩ := coherent_grad_eq σ slope x₀ x₁ 1 θ h0
  have hpos : 0 < inner ℝ (batchGrad σ slope Bc θ) (batchGrad σ slope Bs θ) := by
    rw [← hg0, real_inner_self_eq_norm_sq]
    have hne : batchGrad σ slope Bc θ ≠ 0 := by
      intro hzero
      have hcoord : mlpW0 (batchGrad σ slope Bc θ) 0 0 = 0 := by rw [hzero]; rfl
      rw [hg0] at hcoord
      simp only [θ, symZeroInit, pureCoherentBatch, batchGrad_singleton, sampleGrad,
        mlpW0_mkMLP2, mlpb0_mkMLP2, mlpW1_mkMLP2, mlpb1_mkMLP2, Fin.sum_univ_two, Fin.sum_univ_one,
        Matrix.cons_val_zero, zero_mul, add_zero, hσ0, mul_zero,
        sigmoid_zero, one_mul, hs0] at hcoord
      have hax : a * x₀ = 0 := by linarith
      rcases mul_eq_zero.mp hax with ha0 | hx0
      · linarith
      · exact hx₀ hx0
    exact sq_pos_of_pos (norm_pos_iff.mpr hne)
  have hstep_eq : sgdStep (batchGrad σ slope) η Bc θ = sgdStep (batchGrad σ slope) η Bs θ := by
    change θ - η • batchGrad σ slope Bc θ = θ - η • batchGrad σ slope Bs θ
    rw [hg0]
  have h1_01 : mlpW0 (sgdStep (batchGrad σ slope) η Bc θ) 0 1 = 0 := by
    change mlpW0 θ 0 1 - η * mlpW0 (batchGrad σ slope Bc θ) 0 1 = 0
    rw [h0, hg01]; ring
  have hg1 := (coherent_grad_eq σ slope x₀ x₁ 1 (sgdStep (batchGrad σ slope) η Bc θ) h1_01).1
  have hcomm : sgdComm (batchGrad σ slope) η Bc Bs θ = 0 := by
    rw [sgdComm, ← hstep_eq, sgdStep, sgdStep]
    change (sgdStep (batchGrad σ slope) η Bc θ - η • batchGrad σ slope Bs (sgdStep (batchGrad σ slope) η Bc θ)) -
      (sgdStep (batchGrad σ slope) η Bc θ - η • batchGrad σ slope Bc (sgdStep (batchGrad σ slope) η Bc θ)) = 0
    rw [hg1, sub_self]
  exact ⟨hpos, hcomm⟩

private lemma branch_grad_eval (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0)
    (w₀ w₁ : ℝ) (b : Fin 2) (x y : ℝ) (θ : MLP2 2 2 2)
    (hW0 : ∀ j k, mlpW0 θ j k = if j = k then (if j = 0 then w₀ else w₁) else 0)
    (hb0 : ∀ j, mlpb0 θ j = 0)
    (hW1 : ∀ o j, o = b → mlpW1 θ o j = 0)
    (hb1 : mlpb1 θ b = 0) :
    let g := batchGrad σ slope (branchBatch b x y) θ
    (∀ j k, mlpW0 g j k = 0) ∧
    (∀ j, mlpb0 g j = 0) ∧
    (∀ o j, mlpW1 g o j = if o = b ∧ j = b then (1 / 2 - y) * σ ((if b = 0 then w₀ else w₁) * x) else 0) ∧
    (∀ o, mlpb1 g o = if o = b then 1 / 2 - y else 0) := by
  intro g
  have hlogit : (∑ j : Fin 2, mlpW1 θ b j *
      σ ((∑ k : Fin 2, mlpW0 θ j k * (if k = b then x else 0)) + mlpb0 θ j)) + mlpb1 θ b = 0 := by
    simp [hW1 b _ rfl, hb1]
  have hact : ∀ j : Fin 2,
      σ ((∑ k : Fin 2, mlpW0 θ j k * (if k = b then x else 0)) + mlpb0 θ j) =
        if j = b then σ ((if b = 0 then w₀ else w₁) * x) else 0 := fun j => by
    fin_cases b <;> fin_cases j <;>
      simp [hW0, hb0, hσ0]
  have hsum_zero : ∀ j : Fin 2,
      (∑ o : Fin 2, mlpW1 θ o j * ((if o = b then (1 : ℝ) else 0) *
        (sigmoid ((∑ j' : Fin 2, mlpW1 θ o j' *
          σ ((∑ k' : Fin 2, mlpW0 θ j' k' * (if k' = b then x else 0)) + mlpb0 θ j')) +
          mlpb1 θ o) - y))) = 0 := fun j => by
    refine Finset.sum_eq_zero fun o _ => ?_
    by_cases hob : o = b
    · subst hob; simp [hW1 o j rfl]
    · simp [hob]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j k
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hsum_zero j, zero_mul]
  · intro j
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpb0_mkMLP2, hsum_zero j, zero_mul]
  · intro o j
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpW1_mkMLP2]
    by_cases hob : o = b
    · subst hob
      simp only [↓reduceIte, one_mul, true_and, hlogit, sigmoid_zero, hact j]
      by_cases hjb : j = o <;> simp [hjb]
    · simp [hob]
  · intro o
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpb1_mkMLP2]
    by_cases hob : o = b
    · subst hob; simp only [↓reduceIte, one_mul, hlogit, sigmoid_zero]
    · simp [hob]

private lemma regime2_decoupled (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0)
    (w₀ w₁ x₀ x₁ : ℝ) (hact₀ : 0 < σ (w₀ * x₀)) (hact₁ : 0 < σ (w₁ * x₁)) :
    let P₁ := branchBatch 0 x₀ 1
    let P₂ := branchBatch 1 x₁ 1
    let θ := decoupledInit w₀ w₁
    batchGrad σ slope P₁ θ ≠ 0 ∧
    batchGrad σ slope P₂ θ ≠ 0 ∧
    inner ℝ (batchGrad σ slope P₁ θ) (batchGrad σ slope P₂ θ) = 0 ∧
    (∀ η : ℝ,
      staleErr (batchGrad σ slope) P₂ θ (sgdStep (batchGrad σ slope) η P₁ θ) = 0 ∧
      staleErr (batchGrad σ slope) P₁ θ (sgdStep (batchGrad σ slope) η P₂ θ) = 0 ∧
      sgdComm (batchGrad σ slope) η P₁ P₂ θ = 0) := by
  intro P₁ P₂ θ
  have h1 := branch_grad_eval σ slope hσ0 w₀ w₁ 0 x₀ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  have h2 := branch_grad_eval σ slope hσ0 w₀ w₁ 1 x₁ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  have hne1 : batchGrad σ slope P₁ θ ≠ 0 := by
    intro h0
    have hw : mlpW1 (batchGrad σ slope P₁ θ) 0 0 = 0 := by rw [h0]; rfl
    have hval := h1.2.2.1 0 0; simp at hval; nlinarith
  have hne2 : batchGrad σ slope P₂ θ ≠ 0 := by
    intro h0
    have hw : mlpW1 (batchGrad σ slope P₂ θ) 1 1 = 0 := by rw [h0]; rfl
    have hval := h2.2.2.1 1 1; simp at hval; nlinarith
  have horth : inner ℝ (batchGrad σ slope P₁ θ) (batchGrad σ slope P₂ θ) = 0 := by
    rw [PiLp.inner_apply]
    refine Finset.sum_eq_zero fun idx _ => ?_
    rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
    · change mlpW0 (batchGrad σ slope P₂ θ) j k * mlpW0 (batchGrad σ slope P₁ θ) j k = 0
      rw [h1.1 j k, mul_zero]
    · change mlpb0 (batchGrad σ slope P₂ θ) j * mlpb0 (batchGrad σ slope P₁ θ) j = 0
      rw [h1.2.1 j, mul_zero]
    · change mlpW1 (batchGrad σ slope P₂ θ) o j * mlpW1 (batchGrad σ slope P₁ θ) o j = 0
      rw [h1.2.2.1 o j, h2.2.2.1 o j]
      fin_cases o <;> simp
    · change mlpb1 (batchGrad σ slope P₂ θ) o * mlpb1 (batchGrad σ slope P₁ θ) o = 0
      rw [h1.2.2.2 o, h2.2.2.2 o]
      fin_cases o <;> simp
  refine ⟨hne1, hne2, horth, fun η => ?_⟩
  have h2_after1 := branch_grad_eval σ slope hσ0 w₀ w₁ 1 x₁ 1 (sgdStep (batchGrad σ slope) η P₁ θ)
    (fun j k => by
      change mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₁ θ) j k = _
      rw [h1.1 j k]; simp [θ, decoupledInit])
    (fun j => by
      change mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₁ θ) j = 0
      rw [h1.2.1 j]; simp [θ, decoupledInit])
    (fun o j ho => by
      subst ho
      change mlpW1 θ 1 j - η * mlpW1 (batchGrad σ slope P₁ θ) 1 j = 0
      rw [h1.2.2.1 1 j]; simp [θ, decoupledInit])
    (by
      change mlpb1 θ 1 - η * mlpb1 (batchGrad σ slope P₁ θ) 1 = 0
      rw [h1.2.2.2 1]; simp [θ, decoupledInit])
  have h1_after2 := branch_grad_eval σ slope hσ0 w₀ w₁ 0 x₀ 1 (sgdStep (batchGrad σ slope) η P₂ θ)
    (fun j k => by
      change mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₂ θ) j k = _
      rw [h2.1 j k]; simp [θ, decoupledInit])
    (fun j => by
      change mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₂ θ) j = 0
      rw [h2.2.1 j]; simp [θ, decoupledInit])
    (fun o j ho => by
      subst ho
      change mlpW1 θ 0 j - η * mlpW1 (batchGrad σ slope P₂ θ) 0 j = 0
      rw [h2.2.2.1 0 j]; simp [θ, decoupledInit])
    (by
      change mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₂ θ) 0 = 0
      rw [h2.2.2.2 0]; simp [θ, decoupledInit])
  have hs2 : staleErr (batchGrad σ slope) P₂ θ (sgdStep (batchGrad σ slope) η P₁ θ) = 0 := by
    rw [staleErr, sub_eq_zero]
    ext idx
    rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
    · exact (h2.1 j k).trans (h2_after1.1 j k).symm
    · exact (h2.2.1 j).trans (h2_after1.2.1 j).symm
    · exact (h2.2.2.1 o j).trans (h2_after1.2.2.1 o j).symm
    · exact (h2.2.2.2 o).trans (h2_after1.2.2.2 o).symm
  have hs1 : staleErr (batchGrad σ slope) P₁ θ (sgdStep (batchGrad σ slope) η P₂ θ) = 0 := by
    rw [staleErr, sub_eq_zero]
    ext idx
    rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
    · exact (h1.1 j k).trans (h1_after2.1 j k).symm
    · exact (h1.2.1 j).trans (h1_after2.2.1 j).symm
    · exact (h1.2.2.1 o j).trans (h1_after2.2.2.1 o j).symm
    · exact (h1.2.2.2 o).trans (h1_after2.2.2.2 o).symm
  have hcomm : sgdComm (batchGrad σ slope) η P₁ P₂ θ = 0 := by
    have h := (theorem_3_1_exact_sgd_commutator_and_projection_hierarchy
      (batchGrad σ slope) η P₁ P₂ θ (le_refl (⊥ : Submodule ℝ (MLP2 2 2 2)))).1
    rw [h, hs2, hs1, sub_self, smul_zero]
  exact ⟨hs2, hs1, hcomm⟩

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

/-! ## Section 4: Weight-Decayed Commutator Identity & Grokking Separation (Theorem 3.4) -/

/-- Weight-decayed finite-step SGD update `T_b^λ(θ) = (1 - λ η) θ - η g(b, θ)`. -/
def sgdStepDecay {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η lam : ℝ) (b : B) (θ : E) : E :=
  (1 - lam * η) • θ - η • g b θ

/-- Exact two-step weight-decayed SGD commutator `T_{b₂}^λ(T_{b₁}^λ θ) - T_{b₁}^λ(T_{b₂}^λ θ)`. -/
def sgdCommDecay {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η lam : ℝ) (b₁ b₂ : B) (θ : E) : E :=
  sgdStepDecay g η lam b₂ (sgdStepDecay g η lam b₁ θ) -
    sgdStepDecay g η lam b₁ (sgdStepDecay g η lam b₂ θ)

private lemma regime1_decay_comm (σ slope : ℝ → ℝ) (a x₀ x₁ : ℝ) (η lam : ℝ) :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let θ := symZeroInit a
    sgdCommDecay (batchGrad σ slope) η lam Bc Bs θ = 0 := by
  intro Bc Bs θ
  have h0 : mlpW0 θ 0 1 = 0 := rfl
  obtain ⟨hg0, hg01⟩ := coherent_grad_eq σ slope x₀ x₁ 1 θ h0
  have hstep_eq : sgdStepDecay (batchGrad σ slope) η lam Bc θ =
      sgdStepDecay (batchGrad σ slope) η lam Bs θ := by
    change (1 - lam * η) • θ - η • batchGrad σ slope Bc θ =
      (1 - lam * η) • θ - η • batchGrad σ slope Bs θ
    rw [hg0]
  have h1_01 : mlpW0 (sgdStepDecay (batchGrad σ slope) η lam Bc θ) 0 1 = 0 := by
    change (1 - lam * η) * mlpW0 θ 0 1 - η * mlpW0 (batchGrad σ slope Bc θ) 0 1 = 0
    rw [h0, hg01]; ring
  have hg1 := (coherent_grad_eq σ slope x₀ x₁ 1
    (sgdStepDecay (batchGrad σ slope) η lam Bc θ) h1_01).1
  rw [sgdCommDecay, ← hstep_eq, sgdStepDecay, sgdStepDecay]
  change ((1 - lam * η) • sgdStepDecay (batchGrad σ slope) η lam Bc θ -
      η • batchGrad σ slope Bs (sgdStepDecay (batchGrad σ slope) η lam Bc θ)) -
    ((1 - lam * η) • sgdStepDecay (batchGrad σ slope) η lam Bc θ -
      η • batchGrad σ slope Bc (sgdStepDecay (batchGrad σ slope) η lam Bc θ)) = 0
  rw [hg1, sub_self]

private lemma regime2_decay_separation (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0)
    (w₀ w₁ x₀ x₁ : ℝ) (hact₀ : 0 < σ (w₀ * x₀)) (hact₁ : 0 < σ (w₁ * x₁)) :
    let P₁ := branchBatch 0 x₀ 1
    let P₂ := branchBatch 1 x₁ 1
    let θ := decoupledInit w₀ w₁
    (∀ η : ℝ, sgdCommDecay (batchGrad σ slope) η 0 P₁ P₂ θ = 0) ∧
    (∀ η lam : ℝ, lam ≠ 0 → η ≠ 0 →
      mlpb1 (sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ) 0 = -(1 / 2) * lam * η ^ 2 ∧
      sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ ≠ 0) := by
  intro P₁ P₂ θ
  have hreg2 := regime2_decoupled σ slope hσ0 w₀ w₁ x₀ x₁ hact₀ hact₁
  have h1 := branch_grad_eval σ slope hσ0 w₀ w₁ 0 x₀ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  have h2 := branch_grad_eval σ slope hσ0 w₀ w₁ 1 x₁ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  constructor
  · intro η
    have hstep0 : ∀ (b : List (BCESample 2 2)) (θ' : MLP2 2 2 2),
        sgdStepDecay (batchGrad σ slope) η 0 b θ' =
        sgdStep (batchGrad σ slope) η b θ' := fun b θ' => by
      simp [sgdStepDecay, sgdStep]
    simp only [sgdCommDecay, hstep0]
    exact (hreg2.2.2.2 η).2.2
  · intro η lam hlam hη
    have h2_after1 := branch_grad_eval σ slope hσ0 ((1 - lam * η) * w₀) ((1 - lam * η) * w₁)
      1 x₁ 1 (sgdStepDecay (batchGrad σ slope) η lam P₁ θ)
      (fun j k => by
        change (1 - lam * η) * mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₁ θ) j k = _
        rw [h1.1 j k]; fin_cases j <;> fin_cases k <;> simp [θ, decoupledInit])
      (fun j => by
        change (1 - lam * η) * mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₁ θ) j = 0
        rw [h1.2.1 j]; simp [θ, decoupledInit])
      (fun o j ho => by
        subst ho
        change (1 - lam * η) * mlpW1 θ 1 j - η * mlpW1 (batchGrad σ slope P₁ θ) 1 j = 0
        rw [h1.2.2.1 1 j]; simp [θ, decoupledInit])
      (by
        change (1 - lam * η) * mlpb1 θ 1 - η * mlpb1 (batchGrad σ slope P₁ θ) 1 = 0
        rw [h1.2.2.2 1]; simp [θ, decoupledInit])
    have h1_after2 := branch_grad_eval σ slope hσ0 ((1 - lam * η) * w₀) ((1 - lam * η) * w₁)
      0 x₀ 1 (sgdStepDecay (batchGrad σ slope) η lam P₂ θ)
      (fun j k => by
        change (1 - lam * η) * mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₂ θ) j k = _
        rw [h2.1 j k]; fin_cases j <;> fin_cases k <;> simp [θ, decoupledInit])
      (fun j => by
        change (1 - lam * η) * mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₂ θ) j = 0
        rw [h2.2.1 j]; simp [θ, decoupledInit])
      (fun o j ho => by
        subst ho
        change (1 - lam * η) * mlpW1 θ 0 j - η * mlpW1 (batchGrad σ slope P₂ θ) 0 j = 0
        rw [h2.2.2.1 0 j]; simp [θ, decoupledInit])
      (by
        change (1 - lam * η) * mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₂ θ) 0 = 0
        rw [h2.2.2.2 0]; simp [θ, decoupledInit])
    have hb1_0 : mlpb1 (sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ) 0 =
        -(1 / 2) * lam * η ^ 2 := by
      change ((1 - lam * η) * ((1 - lam * η) * mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₁ θ) 0) -
          η * mlpb1 (batchGrad σ slope P₂ (sgdStepDecay (batchGrad σ slope) η lam P₁ θ)) 0) -
        ((1 - lam * η) * ((1 - lam * η) * mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₂ θ) 0) -
          η * mlpb1 (batchGrad σ slope P₁ (sgdStepDecay (batchGrad σ slope) η lam P₂ θ)) 0) = _
      have hθb : mlpb1 θ 0 = 0 := rfl
      rw [hθb, h1.2.2.2 0, h2.2.2.2 0, h2_after1.2.2.2 0, h1_after2.2.2.2 0]
      simp only [↓reduceIte, zero_ne_one]
      ring
    refine ⟨hb1_0, fun h0 => ?_⟩
    have hval : mlpb1 (sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ) 0 = 0 := by rw [h0]; rfl
    rw [hb1_0] at hval
    have hne : -(1 / 2 : ℝ) * lam * η ^ 2 ≠ 0 :=
      mul_ne_zero (mul_ne_zero (by norm_num) hlam) (pow_ne_zero 2 hη)
    exact hne hval

/-- **Theorem 3.4 (Weight-Decayed Commutator Identity & Grokking Separation; ReLU & `tanh`)**:
1. Activation-independent exact identity:
   `[T_{b₁}^λ, T_{b₂}^λ](θ) = η (Δ_stale(b₂, θ, T_{b₁}^λ θ) - Δ_stale(b₁, θ, T_{b₂}^λ θ)) + (λ η²) (g(b₁, θ) - g(b₂, θ))`,
   and zero-offset linear subspaces `U` closed under `g` remain invariant under `T_b^λ` and `[T_{b₁}^λ, T_{b₂}^λ]`.
2. For BOTH `Real.tanh` and `relu` under exact finite-step Binary Cross-Entropy SGD:
   - Regime 1 (Shared coherent features) remains identically commutative (`= 0`) for ALL `η, λ : ℝ`.
   - Regime 2 (Decoupled parallel-branch memorization) commutes at `λ = 0` (`= 0`) yet strictly
     breaks commutativity (`≠ 0`) for EVERY `λ ≠ 0, η ≠ 0`. -/
theorem theorem_3_4_weight_decay_commutator_and_grokking_separation
    {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η lam : ℝ) (b₁ b₂ : B) (θ : E)
    (U : Submodule ℝ E) (hU : ∀ b x, x ∈ U → g b x ∈ U)
    {a x₀ x₁ w₀ w₁ x₀' x₁' : ℝ}
    (hwx₀ : 0 < w₀ * x₀') (hwx₁ : 0 < w₁ * x₁') :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let θc := symZeroInit a
    let P₁ := branchBatch 0 x₀' 1
    let P₂ := branchBatch 1 x₁' 1
    let θb := decoupledInit w₀ w₁
    -- Part 1: Exact weight-decayed commutator identity & zero-offset subspace invariance
    (sgdCommDecay g η lam b₁ b₂ θ =
        η • (staleErr g b₂ θ (sgdStepDecay g η lam b₁ θ) -
              staleErr g b₁ θ (sgdStepDecay g η lam b₂ θ)) +
          (lam * η ^ 2) • (g b₁ θ - g b₂ θ)) ∧
    (θ ∈ U →
      sgdStepDecay g η lam b₁ θ ∈ U ∧
      sgdCommDecay g η lam b₁ b₂ θ ∈ U) ∧
    -- Part 2: Grokking separation for Real.tanh
    ((∀ η' lam' : ℝ, sgdCommDecay (batchGrad Real.tanh tanhSlope) η' lam' Bc Bs θc = 0) ∧
      (∀ η' : ℝ, sgdCommDecay (batchGrad Real.tanh tanhSlope) η' 0 P₁ P₂ θb = 0) ∧
      (∀ η' lam' : ℝ, lam' ≠ 0 → η' ≠ 0 →
        sgdCommDecay (batchGrad Real.tanh tanhSlope) η' lam' P₁ P₂ θb ≠ 0)) ∧
    -- Part 3: Grokking separation for relu
    ((∀ η' lam' : ℝ, sgdCommDecay (batchGrad relu reluRightSlope) η' lam' Bc Bs θc = 0) ∧
      (∀ η' : ℝ, sgdCommDecay (batchGrad relu reluRightSlope) η' 0 P₁ P₂ θb = 0) ∧
      (∀ η' lam' : ℝ, lam' ≠ 0 → η' ≠ 0 →
        sgdCommDecay (batchGrad relu reluRightSlope) η' lam' P₁ P₂ θb ≠ 0)) := by
  have hid : sgdCommDecay g η lam b₁ b₂ θ =
      η • (staleErr g b₂ θ (sgdStepDecay g η lam b₁ θ) -
            staleErr g b₁ θ (sgdStepDecay g η lam b₂ θ)) +
        (lam * η ^ 2) • (g b₁ θ - g b₂ θ) := by
    simp only [sgdCommDecay, sgdStepDecay, staleErr]
    module
  have hinv : θ ∈ U → sgdStepDecay g η lam b₁ θ ∈ U ∧ sgdCommDecay g η lam b₁ b₂ θ ∈ U := by
    intro hθ
    have hs : ∀ b x, x ∈ U → sgdStepDecay g η lam b x ∈ U := fun b x hx =>
      U.sub_mem (U.smul_mem _ hx) (U.smul_mem _ (hU b x hx))
    have h1 := hs b₁ θ hθ
    have h2 := hs b₂ θ hθ
    exact ⟨h1, U.sub_mem (hs b₂ _ h1) (hs b₁ _ h2)⟩
  have hrelu_0 : relu 0 = 0 := by simp [relu]
  have hrelu_pos : ∀ z, 0 < z → 0 < relu z := fun z hz => by simp [relu, max_eq_left hz.le, hz]
  have htanh2 := regime2_decay_separation Real.tanh tanhSlope Real.tanh_zero w₀ w₁ x₀' x₁'
    (tanh_pos_of_pos hwx₀) (tanh_pos_of_pos hwx₁)
  have hrelu2 := regime2_decay_separation relu reluRightSlope hrelu_0 w₀ w₁ x₀' x₁'
    (hrelu_pos _ hwx₀) (hrelu_pos _ hwx₁)
  exact ⟨hid, hinv,
    ⟨fun η' lam' => regime1_decay_comm Real.tanh tanhSlope a x₀ x₁ η' lam',
      htanh2.1, fun η' lam' hl hη' => (htanh2.2 η' lam' hl hη').2⟩,
    ⟨fun η' lam' => regime1_decay_comm relu reluRightSlope a x₀ x₁ η' lam',
      hrelu2.1, fun η' lam' hl hη' => (hrelu2.2 η' lam' hl hη').2⟩⟩

end
end
end Paper.Ch3
