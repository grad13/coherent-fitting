module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.FDeriv.Symmetric
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Module.HahnBanach
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Paper.Ch3.ExactCommutator
import Mathlib.Tactic

/-!
# Chapter 3.2 — Helmholtz–Hodge Decomposition (`fsHHd`) & Discrete Magnus Drift (Section 2)
-/

namespace Paper.Ch3

open Matrix
open Paper.Shared hiding sgdStep staleErr sgdComm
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

end
end
end Paper.Ch3
