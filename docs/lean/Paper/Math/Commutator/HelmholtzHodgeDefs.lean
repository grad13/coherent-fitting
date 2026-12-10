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
public import Paper.Math.Commutator.ExactCommutator
import Mathlib.Tactic

/-!
# Chapter 3.2a — Helmholtz–Hodge Matrix/CLM Primitives & Symmetry Helpers (Section 2)
-/

namespace Paper.Ch3

open Matrix
open Paper.Vanilla hiding sgdStep staleErr sgdComm
open scoped BigOperators InnerProductSpace Topology

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 2: Helmholtz–Hodge Decomposition (`fsHHd`) & Discrete Magnus Drift (Theorem 3.2) -/

/-- Standard logistic sigmoid `σ_sig(z) = (1 + exp(-z))⁻¹`. -/
def sigmoid (z : ℝ) : ℝ := (1 + Real.exp (-z))⁻¹

/-- Derivative of `Real.tanh`: `1 - tanh(z)²`. -/
def tanhSlope (z : ℝ) : ℝ := 1 - Real.tanh z ^ 2

/-- Right-continuous subderivative of `relu`: `1` if `0 ≤ z` else `0`. -/
def reluRightSlope (z : ℝ) : ℝ := if 0 ≤ z then 1 else 0

lemma sigmoid_eq_exp_div (z : ℝ) :
    sigmoid z = Real.exp z / (1 + Real.exp z) := by
  unfold sigmoid
  have hpos : (0 : ℝ) < Real.exp z := Real.exp_pos z
  have h1 : 1 + Real.exp (-z) = (1 + Real.exp z) / Real.exp z := by
    rw [Real.exp_neg, add_div, div_self hpos.ne', inv_eq_one_div, add_comm]
  rw [h1, inv_div]

lemma sigmoid_zero : sigmoid 0 = 1 / 2 := by
  simp [sigmoid]
  norm_num

lemma sigmoid_lt_one (z : ℝ) : sigmoid z < 1 := by
  rw [sigmoid_eq_exp_div, div_lt_one (by positivity)]
  linarith

lemma sigmoid_gt_half_of_pos {z : ℝ} (hz : 0 < z) : 1 / 2 < sigmoid z := by
  rw [sigmoid_eq_exp_div]
  have h1 : 1 < Real.exp z := Real.one_lt_exp_iff.mpr hz
  rw [div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) (by positivity)]
  linarith

lemma hasDerivAt_tanh (z : ℝ) : HasDerivAt Real.tanh (tanhSlope z) z := by
  have hdef : Real.tanh = fun t => Real.sinh t / Real.cosh t := by
    ext t; exact Real.tanh_eq_sinh_div_cosh t
  rw [hdef]
  have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
  have h := (Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hc
  refine h.congr_deriv ?_
  have hsq : Real.cosh z ^ 2 - Real.sinh z ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
  rw [tanhSlope, Real.tanh_eq_sinh_div_cosh]
  field_simp [hc]

lemma tanh_pos_of_pos {z : ℝ} (hz : 0 < z) : 0 < Real.tanh z := by
  rw [Real.tanh_eq_sinh_div_cosh]
  have hsinh : 0 < Real.sinh z := by
    rw [Real.sinh_eq]
    have h1 : 1 < Real.exp z := Real.one_lt_exp_iff.mpr hz
    have h2 : Real.exp (-z) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    linarith
  exact div_pos hsinh (Real.cosh_pos z)

lemma tanhSlope_pos (z : ℝ) : 0 < tanhSlope z := by
  rw [tanhSlope, Real.tanh_eq_sinh_div_cosh]
  have hc : 0 < Real.cosh z := Real.cosh_pos z
  have hsq : Real.cosh z ^ 2 - Real.sinh z ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
  rw [div_pow, sub_pos, div_lt_one (sq_pos_of_pos hc)]
  linarith

lemma tanhSlope_lt_of_pos_lt {a b : ℝ} (ha : 0 < a) (hab : a < b) :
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

lemma hasFDerivAt_norm_sq_comp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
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

lemma isSymmCLM_of_grad_on_open {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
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

lemma third_deriv_symm_of_grad {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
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

lemma stdBasis_apply {p : ℕ} (j i : Fin p) :
    stdBasis p j i = if i = j then 1 else 0 := by
  change (Pi.single j (1 : ℝ) : Fin p → ℝ) i = if i = j then 1 else 0
  simp [Pi.single_apply]

lemma stdBasis_inner_left {p : ℕ} (u : EuclideanSpace ℝ (Fin p)) (i : Fin p) :
    inner ℝ u (stdBasis p i) = u i := by
  rw [PiLp.inner_apply]
  have hterm : ∀ k : Fin p, inner ℝ (u k) (stdBasis p i k) = if k = i then u i else 0 := fun k => by
    rw [stdBasis_apply]; split_ifs with h <;> [subst h; skip] <;> simp
  simp_rw [hterm]; simp

lemma euclid_eq_sum_stdBasis {p : ℕ} (v : EuclideanSpace ℝ (Fin p)) :
    v = ∑ k : Fin p, v k • stdBasis p k := by
  ext i; simp [stdBasis_apply]

lemma clmToMatrix_comp {p : ℕ}
    (T₂ T₁ : EuclideanSpace ℝ (Fin p) →L[ℝ] EuclideanSpace ℝ (Fin p)) :
    clmToMatrix (T₂.comp T₁) = clmToMatrix T₂ * clmToMatrix T₁ := by
  ext i j
  simp only [clmToMatrix, Matrix.of_apply, ContinuousLinearMap.comp_apply, Matrix.mul_apply,
    ← stdBasis_inner_left]
  conv_lhs => rw [euclid_eq_sum_stdBasis (T₁ (stdBasis p j))]
  simp only [map_sum, map_smul, sum_inner, real_inner_smul_left]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← stdBasis_inner_left (T₁ (stdBasis p j)) k, mul_comm]

lemma clmToMatrix_transpose_of_isSymm {p : ℕ}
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

lemma matFrobSq_symPart_add_skewPart {p : ℕ} (A : Matrix (Fin p) (Fin p) ℝ) :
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

end
end
end Paper.Ch3
