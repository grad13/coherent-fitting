module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Math.Kronecker.KFAC
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 10: Constructive & Hypothesis-Free Upgrades (Compatible Pullback Gradient, Internal Orthogonal-Projection Truncation, and Full Variational `k`-Equivalence) -/

/-- Continuous linear functional `δ ↦ g ⬝ᵥ δ` representing a Euclidean gradient on `Fin n → ℝ`. -/
def dotCLM {n : ℕ} (g : Fin n → ℝ) : (Fin n → ℝ) →L[ℝ] ℝ :=
  ∑ i : Fin n, g i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i

@[simp] lemma dotCLM_apply {n : ℕ} (g δ : Fin n → ℝ) :
    dotCLM g δ = g ⬝ᵥ δ := by
  unfold dotCLM dotProduct
  simp

/-- Continuous linear map `δ ↦ J *ᵥ δ` associated with a matrix `J : Matrix (Fin P) (Fin q) ℝ`. -/
def mulVecCLM {P q : ℕ} (J : Matrix (Fin P) (Fin q) ℝ) : (Fin q → ℝ) →L[ℝ] (Fin P → ℝ) :=
  ContinuousLinearMap.pi fun r : Fin P =>
    ∑ c : Fin q, J r c • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin q => ℝ) c

@[simp] lemma mulVecCLM_apply {P q : ℕ} (J : Matrix (Fin P) (Fin q) ℝ) (v : Fin q → ℝ) :
    mulVecCLM J v = J *ᵥ v := by
  ext r
  simp [mulVecCLM, Matrix.mulVec, dotProduct]

/-- **First-Principles Compatible Loss Pullback Gradient Intertwining (`compatible_loss_pullback_grad`)**:
Derives the gradient intertwining condition `g_wide(J z + e₀) = J (rate ⊙ g_narrow(z))` used in
Theorem 1.1 directly from loss pullback `∀ z, L_wide(J z + e₀) = L_narrow(z)`, Fréchet
differentiability (`HasFDerivAt`), metric pullback `Jᵀ J = diag(rate⁻¹)` (`rate c ≠ 0`), and
range invariance:
1. Unconditionally (even without range invariance), chain-rule differentiation proves
   `Jᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_narrow z`.
2. Full intertwining `g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c)` holds iff
   `g_wide (J *ᵥ z + e₀) ∈ range (J *ᵥ ·)` (`∃ u, g_wide (J *ᵥ z + e₀) = J *ᵥ u`), and also iff
   `g_wide (J *ᵥ z + e₀) ⊥ ker(Jᵀ)` (`∀ w, Jᵀ *ᵥ w = 0 → w ⬝ᵥ g_wide (J *ᵥ z + e₀) = 0`). -/
theorem compatible_loss_pullback_grad
    {q P : ℕ}
    (J : Matrix (Fin P) (Fin q) ℝ) (e₀ : Fin P → ℝ) (rate : Fin q → ℝ)
    (hrate : ∀ c : Fin q, rate c ≠ 0)
    (hmetric : Jᵀ * J = Matrix.diagonal (fun c => (rate c)⁻¹))
    (L_wide : (Fin P → ℝ) → ℝ) (L_narrow : (Fin q → ℝ) → ℝ)
    (g_wide : (Fin P → ℝ) → (Fin P → ℝ)) (g_narrow : (Fin q → ℝ) → (Fin q → ℝ))
    (hL_eq : ∀ z : Fin q → ℝ, L_wide (J *ᵥ z + e₀) = L_narrow z)
    (hd_wide : ∀ z : Fin q → ℝ,
      HasFDerivAt L_wide (dotCLM (g_wide (J *ᵥ z + e₀))) (J *ᵥ z + e₀))
    (hd_narrow : ∀ z : Fin q → ℝ, HasFDerivAt L_narrow (dotCLM (g_narrow z)) z) :
    (∀ z : Fin q → ℝ, Jᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_narrow z) ∧
    (∀ z : Fin q → ℝ,
      ((∃ u : Fin q → ℝ, g_wide (J *ᵥ z + e₀) = J *ᵥ u) ↔
        g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c)) ∧
      ((∀ w : Fin P → ℝ, Jᵀ *ᵥ w = 0 → w ⬝ᵥ g_wide (J *ᵥ z + e₀) = 0) ↔
        g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c))) ∧
    ((∀ z : Fin q → ℝ, ∃ u : Fin q → ℝ, g_wide (J *ᵥ z + e₀) = J *ᵥ u) →
      ∀ z : Fin q → ℝ, g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c)) := by
  have hpull : ∀ z : Fin q → ℝ, Jᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_narrow z := by
    intro z
    have haff : HasFDerivAt (fun z' : Fin q → ℝ => J *ᵥ z' + e₀) (mulVecCLM J) z := by
      have h1 : HasFDerivAt (fun z' : Fin q → ℝ => mulVecCLM J z' + e₀) (mulVecCLM J) z :=
        (mulVecCLM J).hasFDerivAt.add_const e₀
      simpa [mulVecCLM_apply] using h1
    have hcomp : HasFDerivAt (fun z' : Fin q → ℝ => L_wide (J *ᵥ z' + e₀))
        ((dotCLM (g_wide (J *ᵥ z + e₀))).comp (mulVecCLM J)) z :=
      (hd_wide z).comp z haff
    have hfn_eq : (fun z' : Fin q → ℝ => L_wide (J *ᵥ z' + e₀)) = L_narrow := by
      ext z'; exact hL_eq z'
    rw [hfn_eq] at hcomp
    have huniq := hcomp.unique (hd_narrow z)
    ext c
    have hc := congrArg (fun φ : (Fin q → ℝ) →L[ℝ] ℝ => φ (Pi.single c 1)) huniq
    simp only [ContinuousLinearMap.comp_apply, mulVecCLM_apply, dotCLM_apply] at hc
    have hlhs : g_wide (J *ᵥ z + e₀) ⬝ᵥ (J *ᵥ Pi.single c 1) =
        (Jᵀ *ᵥ g_wide (J *ᵥ z + e₀)) c := by
      calc g_wide (J *ᵥ z + e₀) ⬝ᵥ (J *ᵥ Pi.single c 1)
          = (g_wide (J *ᵥ z + e₀) ᵥ* J) ⬝ᵥ Pi.single c 1 := dotProduct_mulVec _ _ _
        _ = (Jᵀ *ᵥ g_wide (J *ᵥ z + e₀)) ⬝ᵥ Pi.single c 1 := by rw [← Matrix.mulVec_transpose]
        _ = (Jᵀ *ᵥ g_wide (J *ᵥ z + e₀)) c := by simp
    have hrhs : g_narrow z ⬝ᵥ Pi.single c 1 = g_narrow z c := by simp
    rwa [hlhs, hrhs] at hc
  have hJTJ_scaled : ∀ z : Fin q → ℝ,
      Jᵀ *ᵥ (J *ᵥ (fun c => rate c * g_narrow z c)) = g_narrow z := by
    intro z
    rw [Matrix.mulVec_mulVec, hmetric]
    ext c
    simp [Matrix.mulVec_diagonal, ← mul_assoc, inv_mul_cancel₀ (hrate c)]
  have hiff : ∀ z : Fin q → ℝ,
      ((∃ u : Fin q → ℝ, g_wide (J *ᵥ z + e₀) = J *ᵥ u) ↔
        g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c)) ∧
      ((∀ w : Fin P → ℝ, Jᵀ *ᵥ w = 0 → w ⬝ᵥ g_wide (J *ᵥ z + e₀) = 0) ↔
        g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c)) := by
    intro z
    refine ⟨⟨?_, fun h => ⟨_, h⟩⟩, ⟨?_, ?_⟩⟩
    · rintro ⟨u, hu⟩
      have hJu : Jᵀ *ᵥ (J *ᵥ u) = g_narrow z := by rw [← hu, hpull z]
      rw [Matrix.mulVec_mulVec, hmetric] at hJu
      have hu_eq : u = fun c => rate c * g_narrow z c := by
        ext c
        have hc := congrFun hJu c
        simp only [Matrix.mulVec_diagonal] at hc
        calc u c = rate c * ((rate c)⁻¹ * u c) := by
              rw [← mul_assoc, mul_inv_cancel₀ (hrate c), one_mul]
          _ = rate c * g_narrow z c := by rw [hc]
      rw [hu, hu_eq]
    · intro horth
      let v : Fin q → ℝ := fun c => rate c * g_narrow z c
      let d : Fin P → ℝ := g_wide (J *ᵥ z + e₀) - J *ᵥ v
      have hJTd : Jᵀ *ᵥ d = 0 := by
        dsimp only [d, v]
        rw [Matrix.mulVec_sub, hpull z, hJTJ_scaled z, sub_self]
      have hd1 : d ⬝ᵥ g_wide (J *ᵥ z + e₀) = 0 := horth d hJTd
      have hd2 : d ⬝ᵥ (J *ᵥ v) = 0 := by
        calc d ⬝ᵥ (J *ᵥ v) = (d ᵥ* J) ⬝ᵥ v := dotProduct_mulVec d J v
          _ = (Jᵀ *ᵥ d) ⬝ᵥ v := by rw [← Matrix.mulVec_transpose]
          _ = 0 := by rw [hJTd, zero_dotProduct]
      have hdd : sqNorm d = 0 := by
        have hdot : d ⬝ᵥ d = 0 := by
          change d ⬝ᵥ (g_wide (J *ᵥ z + e₀) - J *ᵥ v) = 0
          rw [dotProduct_sub, hd1, hd2, sub_zero]
        simpa only [sqNorm, dotProduct, sq] using hdot
      exact sub_eq_zero.mp ((sqNorm_eq_zero_iff d).mp hdd)
    · intro h w hw
      rw [h]
      calc w ⬝ᵥ (J *ᵥ (fun c => rate c * g_narrow z c))
          = (w ᵥ* J) ⬝ᵥ (fun c => rate c * g_narrow z c) := dotProduct_mulVec w J _
        _ = (Jᵀ *ᵥ w) ⬝ᵥ (fun c => rate c * g_narrow z c) := by rw [← Matrix.mulVec_transpose]
        _ = 0 := by rw [hw, zero_dotProduct]
  exact ⟨hpull, hiff, fun h z => (hiff z).1.mp (h z)⟩

/-- Flat coordinate index type for an arbitrary-depth parameter tuple `Params n`, equipping
`Params n` with a canonical `EuclideanSpace` inner-product-space structure. -/
abbrev ParamIdx {L : ℕ} (n : Fin (L + 2) → ℕ) : Type :=
  Σ i : Fin (L + 1), (Fin (n i.succ) × Fin (n i.castSucc)) ⊕ Fin (n i.succ)

/-- Canonical isometric embedding of `Params n` into `EuclideanSpace ℝ (ParamIdx n)`. -/
def paramsToEuclid {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) :
    EuclideanSpace ℝ (ParamIdx n) :=
  (WithLp.linearEquiv 2 ℝ (ParamIdx n → ℝ)).symm fun idx =>
    match idx with
    | ⟨i, Sum.inl (r, c)⟩ => (θ i).W r c
    | ⟨i, Sum.inr r⟩ => (θ i).b r

/-- Canonical inverse map from `EuclideanSpace ℝ (ParamIdx n)` back to `Params n`. -/
def euclidToParams {L : ℕ} {n : Fin (L + 2) → ℕ} (v : EuclideanSpace ℝ (ParamIdx n)) :
    Params n :=
  fun i =>
    { W := Matrix.of fun r c => v ⟨i, Sum.inl (r, c)⟩
      b := fun r => v ⟨i, Sum.inr r⟩ }

/-- Internal orthogonal projection of a network parameter tuple `θ : Params n` onto a linear
subspace `S` of parameter space. -/
def orthProjParams {L : ℕ} {n : Fin (L + 2) → ℕ}
    (S : Submodule ℝ (EuclideanSpace ℝ (ParamIdx n))) (θ : Params n) : Params n :=
  euclidToParams (S.starProjection (paramsToEuclid θ))

private lemma paramsToEuclid_euclidToParams {L : ℕ} {n : Fin (L + 2) → ℕ}
    (v : EuclideanSpace ℝ (ParamIdx n)) :
    paramsToEuclid (euclidToParams v) = v := by
  ext ⟨i, s⟩
  cases s with
  | inl rc => rfl
  | inr r => rfl

private lemma paramsToEuclid_paramSub {L : ℕ} {n : Fin (L + 2) → ℕ}
    (θ θ' : Params n) :
    paramsToEuclid (paramSub θ θ') = paramsToEuclid θ - paramsToEuclid θ' := by
  ext ⟨i, s⟩
  cases s with
  | inl rc => rfl
  | inr r => rfl

private lemma norm_sq_paramsToEuclid {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) :
    ‖paramsToEuclid θ‖ ^ 2 = paramSqNorm θ := by
  rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
  have hsq : ∀ idx : ParamIdx n,
      inner ℝ (paramsToEuclid θ idx) (paramsToEuclid θ idx) = (paramsToEuclid θ idx) ^ 2 :=
    fun idx => by change paramsToEuclid θ idx * paramsToEuclid θ idx = _; exact (sq _).symm
  simp_rw [hsq]
  rw [Fintype.sum_sigma]
  unfold paramSqNorm layerParamSq frobSq frobNormSq sqNorm
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
  rfl

/-- **Theorem 1.3 Upgrade (`theorem_1_3_orthogonal_projection_truncation`)**:
Constructs the stage-`m` truncated network `θ_m = orthProjParams (U m) θ` **internally** as the
exact orthogonal projection onto `U m` in parameter space (requiring zero external `θ'` and zero
external `paramSqNorm θ' ≤ paramSqNorm θ` hypothesis), and proves:
1. Exact Pythagorean parameter energy split `paramSqNorm θ = paramSqNorm θ_m + paramSqNorm (paramSub θ θ_m)`
   (so `paramSqNorm θ_m ≤ paramSqNorm θ` automatically) and exact Parseval tail identity
   `paramSqNorm (paramSub θ θ_m) = ∑_{j > m} ‖bandProj U j (paramsToEuclid θ)‖²`;
2. Arbitrary-depth `L` function-space spectral truncation bound directly in terms of the
   Parseval tail energy `∑_{j > m} ‖bandProj U j (paramsToEuclid θ)‖²`. -/
theorem theorem_1_3_orthogonal_projection_truncation
    {L K : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ}
    (hLip : ∀ a b : ℝ, |σ a - σ b| ≤ |a - b|) (hZero : σ 0 = 0)
    (U : Fin (K + 1) → Submodule ℝ (EuclideanSpace ℝ (ParamIdx n)))
    (hmono : Monotone U) (htop : U (Fin.last K) = ⊤)
    (θ : Params n) (m : Fin (K + 1)) :
    let θ_m : Params n := orthProjParams (U m) θ
    let tailEnergy : ℝ :=
      ∑ j : Fin (K + 1), if m < j then ‖bandProj U j (paramsToEuclid θ)‖ ^ 2 else 0
    paramsToEuclid θ_m ∈ U m ∧
    paramSqNorm θ = paramSqNorm θ_m + paramSqNorm (paramSub θ θ_m) ∧
    paramSqNorm θ_m ≤ paramSqNorm θ ∧
    paramSqNorm (paramSub θ θ_m) = tailEnergy ∧
    (∀ (x : Fin (n 0) → ℝ),
      sqNorm (eval σ θ x - eval σ θ_m x) ≤
        ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
          (sqNorm x + 1) * tailEnergy) ∧
    (∀ (x : Fin (n 0) → ℝ) (o : Fin (n (Fin.last (L + 1)))),
      (eval σ θ x o - eval σ θ_m x o) ^ 2 ≤
        ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
          (sqNorm x + 1) * tailEnergy) := by
  intro θ_m tailEnergy
  have hθm_euclid : paramsToEuclid θ_m = (U m).starProjection (paramsToEuclid θ) :=
    paramsToEuclid_euclidToParams _
  have hmem : paramsToEuclid θ_m ∈ U m := by
    rw [hθm_euclid]
    exact (U m).starProjection_apply_mem (paramsToEuclid θ)
  have hpyth_euclid := subspace_pythagoras (U m) (paramsToEuclid θ)
  have hnorm_θ : ‖paramsToEuclid θ‖ ^ 2 = paramSqNorm θ := norm_sq_paramsToEuclid θ
  have hnorm_θm : ‖(U m).starProjection (paramsToEuclid θ)‖ ^ 2 = paramSqNorm θ_m := by
    rw [← hθm_euclid, norm_sq_paramsToEuclid]
  have hnorm_sub : ‖paramsToEuclid θ - (U m).starProjection (paramsToEuclid θ)‖ ^ 2 =
      paramSqNorm (paramSub θ θ_m) := by
    rw [← hθm_euclid, ← paramsToEuclid_paramSub, norm_sq_paramsToEuclid]
  have hpyth : paramSqNorm θ = paramSqNorm θ_m + paramSqNorm (paramSub θ θ_m) := by
    linarith
  have hle : paramSqNorm θ_m ≤ paramSqNorm θ := by
    linarith [paramSqNorm_nonneg (paramSub θ θ_m)]
  have htail : paramSqNorm (paramSub θ θ_m) = tailEnergy := by
    rw [← hnorm_sub]
    exact norm_sq_sub_starProjection_eq_tail U hmono htop m (paramsToEuclid θ)
  have hvec_bd : ∀ x : Fin (n 0) → ℝ,
      sqNorm (eval σ θ x - eval σ θ_m x) ≤
        ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
          (sqNorm x + 1) * tailEnergy := by
    intro x
    have h1 := activations_diff_sqNorm_bound hLip hZero θ θ_m hle x (Fin.last (L + 1))
    have hpref : prefixParamSq (paramSub θ θ_m) (Fin.last (L + 1)).val ≤ tailEnergy := by
      rw [← htail]
      exact prefixParamSq_le_paramSqNorm _ _
    have hcoeff_nn :
        0 ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) * (sqNorm x + 1) :=
      mul_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ (paramSqNorm_nonneg θ) (by linarith) _))
        (add_nonneg (sqNorm_nonneg x) zero_le_one)
    calc sqNorm (eval σ θ x - eval σ θ_m x)
        ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * prefixParamSq (paramSub θ θ_m) (L + 1) := h1
      _ ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * tailEnergy :=
          mul_le_mul_of_nonneg_left hpref hcoeff_nn
  have hcoord_bd : ∀ (x : Fin (n 0) → ℝ) (o : Fin (n (Fin.last (L + 1)))),
      (eval σ θ x o - eval σ θ_m x o) ^ 2 ≤
        ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
          (sqNorm x + 1) * tailEnergy := by
    intro x o
    rw [← htail]
    exact theorem_1_3_spectral_truncation_and_converse.2.1 hLip hZero θ θ_m hle x o
  exact ⟨hmem, hpyth, hle, htail, hvec_bd, hcoord_bd⟩

/-- **Theorem 1.6 Upgrade (`theorem_1_6_deriving_k_full_equivalence`)**:
Eliminates the external `η_pinch` parameter (`let η_pinch := 2 * (k : ℝ) / lam_w` constructed
internally) and upgrades Part 4 from mere scaling identities to full variational uniqueness
equivalences `(∀ b, IsCCAlloc b → energy(a) ≤ energy(b)) ↔ a = kroneckerAlloc k` on `𝒜_k`. -/
theorem theorem_1_6_deriving_k_full_equivalence
    {k d_out d_in : ℕ} (hk : 0 < k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (w g_w Δ_w : Fin d_in → ℝ) (v : Fin d_out → ℝ)
    (M_w : Matrix (Fin d_in) (Fin d_in) ℝ)
    {η lam_w : ℝ} (hη : η ≠ 0) (hgw : g_w ≠ 0) (hlam : 0 < lam_w) :
    let η_pinch : ℝ := 2 * (k : ℝ) / lam_w
    (0 < η_pinch ∧ 2 / (η_pinch * lam_w) = (1 : ℝ) / (k : ℝ)) ∧
    (cancellationTension a = (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) ∧
      (1 : ℝ) / (k : ℝ) ≤ cancellationTension a ∧
      (cancellationTension a = (1 : ℝ) / (k : ℝ) ↔ a = kroneckerAlloc k)) ∧
    ((∀ j l : Fin k, w - (η * a j) • g_w = w - (η * a l) • g_w) ↔ a = kroneckerAlloc k) ∧
    (cancellationTension a * lam_w ≤ 2 / η_pinch ↔ a = kroneckerAlloc k) ∧
    (0 < sqNorm v →
      ((∀ b : Fin k → ℝ, IsCCAlloc b →
          ∑ j : Fin k, sqNorm (a j • v) ≤ ∑ j : Fin k, sqNorm (b j • v)) ↔
        a = kroneckerAlloc k)) ∧
    ((∀ b : Fin k → ℝ, IsCCAlloc b →
        ∑ j : Fin k, sqNorm (a j • g_w) ≤ ∑ j : Fin k, sqNorm (b j • g_w)) ↔
      a = kroneckerAlloc k) ∧
    (0 < frobSq M_w →
      ((∀ b : Fin k → ℝ, IsCCAlloc b →
          ∑ j : Fin k, frobSq (a j • M_w) ≤ ∑ j : Fin k, frobSq (b j • M_w)) ↔
        a = kroneckerAlloc k)) ∧
    (0 < sqNorm Δ_w →
      ((∀ b : Fin k → ℝ, IsCCAlloc b →
          ∑ j : Fin k, sqNorm (a j • Δ_w) ≤ ∑ j : Fin k, sqNorm (b j • Δ_w)) ↔
        a = kroneckerAlloc k)) := by
  intro η_pinch
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hηp_pos : 0 < η_pinch := div_pos (mul_pos (by norm_num) hk_pos) hlam
  have hpinch : 2 / (η_pinch * lam_w) = (1 : ℝ) / (k : ℝ) := by
    dsimp only [η_pinch]
    field_simp [hlam.ne', hk_pos.ne']
  obtain ⟨h1, h2, h3, _⟩ :=
    theorem_1_6_deriving_k_from_cancellation_tension
      hk ha w g_w Δ_w v M_w hη hgw hηp_pos hlam hpinch
  have haK_cc : IsCCAlloc (kroneckerAlloc k) := by
    unfold IsCCAlloc kroneckerAlloc
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_pos.ne']
  have hτK : cancellationTension (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := by
    have hK := cc_pythagorean hk haK_cc
    have hdev0 : allocDev (kroneckerAlloc k) = 0 := by
      ext j; simp [allocDev, kroneckerAlloc]
    rw [hdev0, sqNorm_zero, add_zero] at hK
    exact hK
  -- Generic helper: for any positive scalar C > 0, (∀ b ∈ 𝒜_k, τ(a)*C ≤ τ(b)*C) ↔ a = a^K
  have hvar_iff : ∀ {C : ℝ}, 0 < C →
      ((∀ b : Fin k → ℝ, IsCCAlloc b → cancellationTension a * C ≤ cancellationTension b * C) ↔
        a = kroneckerAlloc k) := by
    intro C hC
    constructor
    · intro hmin
      have hleK := le_of_mul_le_mul_right (hmin (kroneckerAlloc k) haK_cc) hC
      rw [hτK] at hleK
      exact h1.2.2.mp (le_antisymm hleK h1.2.1)
    · rintro rfl b hb
      have hb_ge : (1 : ℝ) / (k : ℝ) ≤ cancellationTension b := by
        rw [cc_pythagorean hk hb]
        linarith [sqNorm_nonneg (allocDev b)]
      rw [hτK]
      exact mul_le_mul_of_nonneg_right hb_ge hC.le
  have hscale_vec : ∀ {m : ℕ} (c : Fin k → ℝ) (u : Fin m → ℝ),
      ∑ j : Fin k, sqNorm (c j • u) = cancellationTension c * sqNorm u := by
    intro m c u
    simp_rw [sqNorm_smul, ← Finset.sum_mul]
    rfl
  have hscale_mat : ∀ (c : Fin k → ℝ) (A : Matrix (Fin d_in) (Fin d_in) ℝ),
      ∑ j : Fin k, frobSq (c j • A) = cancellationTension c * frobSq A := by
    intro c A
    simp_rw [frobSq_smul, ← Finset.sum_mul]
    rfl
  have hgw_pos : 0 < sqNorm g_w := (sqNorm_pos_iff g_w).mpr hgw
  refine ⟨⟨hηp_pos, hpinch⟩, h1, h2, h3, ?_, ?_, ?_, ?_⟩
  · intro hv
    simp_rw [hscale_vec _ v]
    exact hvar_iff hv
  · simp_rw [hscale_vec _ g_w]
    exact hvar_iff hgw_pos
  · intro hM
    simp_rw [hscale_mat _ M_w]
    exact hvar_iff hM
  · intro hΔ
    simp_rw [hscale_vec _ Δ_w]
    exact hvar_iff hΔ

/-- Dual Reynolds symmetry-averaging matrix `P_sym = (1 / M) • ∑ s, (S s)ᵀ` associated with a
finite family of linear parameter symmetries `S : Fin M → Matrix (Fin P) (Fin P) ℝ`. Whenever
`{S s}` is closed under transpose (in particular for every finite group of orthogonal or
hidden-unit permutation matrices), `reynoldsProj S = (1 / M) • ∑ s, S s` is symmetric. -/
def reynoldsProj {M P : ℕ} (S : Fin M → Matrix (Fin P) (Fin P) ℝ) : Matrix (Fin P) (Fin P) ℝ :=
  (1 / (M : ℝ)) • ∑ s : Fin M, (S s)ᵀ

/-- Equivalent linear-algebraic characterizations of the Reynolds projection condition onto
`range(J)` under a pullback metric `Jᵀ J = diag(rate⁻¹)` with `rate c ≠ 0`:
1. `reynoldsProj S` projects every cotangent vector into `range(J *ᵥ ·)`;
2. `reynoldsProj S` maps every cotangent vector into `ker(Jᵀ)⊥`;
3. The primal symmetry average `(reynoldsProj S)ᵀ = (1 / M) • ∑ s, S s` annihilates `ker(Jᵀ)`
   (and when `(reynoldsProj S)ᵀ = reynoldsProj S`, `reynoldsProj S` itself annihilates `ker(Jᵀ)`). -/
theorem reynoldsProj_characterizations
    {M q P : ℕ}
    (J : Matrix (Fin P) (Fin q) ℝ) (rate : Fin q → ℝ)
    (hrate : ∀ c : Fin q, rate c ≠ 0)
    (hmetric : Jᵀ * J = Matrix.diagonal (fun c => (rate c)⁻¹))
    (S : Fin M → Matrix (Fin P) (Fin P) ℝ) :
    ((reynoldsProj S)ᵀ = (1 / (M : ℝ)) • ∑ s : Fin M, S s) ∧
    ((∀ v : Fin P → ℝ, ∃ u : Fin q → ℝ, reynoldsProj S *ᵥ v = J *ᵥ u) ↔
      (∀ (v w : Fin P → ℝ), Jᵀ *ᵥ w = 0 → w ⬝ᵥ (reynoldsProj S *ᵥ v) = 0)) ∧
    ((∀ (v w : Fin P → ℝ), Jᵀ *ᵥ w = 0 → w ⬝ᵥ (reynoldsProj S *ᵥ v) = 0) ↔
      (∀ w : Fin P → ℝ, Jᵀ *ᵥ w = 0 → ((1 / (M : ℝ)) • ∑ s : Fin M, S s) *ᵥ w = 0)) ∧
    ((reynoldsProj S)ᵀ = reynoldsProj S →
      ((∀ (v w : Fin P → ℝ), Jᵀ *ᵥ w = 0 → w ⬝ᵥ (reynoldsProj S *ᵥ v) = 0) ↔
        (∀ w : Fin P → ℝ, Jᵀ *ᵥ w = 0 → reynoldsProj S *ᵥ w = 0))) := by
  have htrans : (reynoldsProj S)ᵀ = (1 / (M : ℝ)) • ∑ s : Fin M, S s := by
    ext r c
    simp [reynoldsProj, Matrix.sum_apply]
  have hrange_iff :
      (∀ v : Fin P → ℝ, ∃ u : Fin q → ℝ, reynoldsProj S *ᵥ v = J *ᵥ u) ↔
        (∀ (v w : Fin P → ℝ), Jᵀ *ᵥ w = 0 → w ⬝ᵥ (reynoldsProj S *ᵥ v) = 0) := by
    constructor
    · intro hrange v w hw
      rcases hrange v with ⟨u, hu⟩
      rw [hu]
      calc w ⬝ᵥ (J *ᵥ u) = (w ᵥ* J) ⬝ᵥ u := dotProduct_mulVec w J u
        _ = (Jᵀ *ᵥ w) ⬝ᵥ u := by rw [← Matrix.mulVec_transpose]
        _ = 0 := by rw [hw, zero_dotProduct]
    · intro horth v
      let y : Fin P → ℝ := reynoldsProj S *ᵥ v
      let u : Fin q → ℝ := fun c => rate c * (Jᵀ *ᵥ y) c
      refine ⟨u, ?_⟩
      let d : Fin P → ℝ := y - J *ᵥ u
      have hJTu : Jᵀ *ᵥ (J *ᵥ u) = Jᵀ *ᵥ y := by
        rw [Matrix.mulVec_mulVec, hmetric]
        ext c
        simp [u, Matrix.mulVec_diagonal, ← mul_assoc, inv_mul_cancel₀ (hrate c)]
      have hJTd : Jᵀ *ᵥ d = 0 := by
        dsimp only [d]
        rw [Matrix.mulVec_sub, hJTu, sub_self]
      have hd1 : d ⬝ᵥ y = 0 := horth v d hJTd
      have hd2 : d ⬝ᵥ (J *ᵥ u) = 0 := by
        calc d ⬝ᵥ (J *ᵥ u) = (d ᵥ* J) ⬝ᵥ u := dotProduct_mulVec d J u
          _ = (Jᵀ *ᵥ d) ⬝ᵥ u := by rw [← Matrix.mulVec_transpose]
          _ = 0 := by rw [hJTd, zero_dotProduct]
      have hdd : sqNorm d = 0 := by
        have hdot : d ⬝ᵥ d = 0 := by
          change d ⬝ᵥ (y - J *ᵥ u) = 0
          rw [dotProduct_sub, hd1, hd2, sub_zero]
        simpa only [sqNorm, dotProduct, sq] using hdot
      exact sub_eq_zero.mp ((sqNorm_eq_zero_iff d).mp hdd)
  have hpair : ∀ (v w : Fin P → ℝ),
      w ⬝ᵥ (reynoldsProj S *ᵥ v) = ((reynoldsProj S)ᵀ *ᵥ w) ⬝ᵥ v := by
    intro v w
    calc w ⬝ᵥ (reynoldsProj S *ᵥ v)
        = (w ᵥ* reynoldsProj S) ⬝ᵥ v := dotProduct_mulVec w (reynoldsProj S) v
      _ = ((reynoldsProj S)ᵀ *ᵥ w) ⬝ᵥ v := by rw [← Matrix.mulVec_transpose]
  have hker_iff :
      (∀ (v w : Fin P → ℝ), Jᵀ *ᵥ w = 0 → w ⬝ᵥ (reynoldsProj S *ᵥ v) = 0) ↔
        (∀ w : Fin P → ℝ, Jᵀ *ᵥ w = 0 → ((1 / (M : ℝ)) • ∑ s : Fin M, S s) *ᵥ w = 0) := by
    constructor
    · intro horth w hw
      rw [← htrans]
      ext r
      have hr := horth (Pi.single r 1) w hw
      rw [hpair] at hr
      simpa using hr
    · intro hker v w hw
      rw [hpair, htrans, hker w hw, zero_dotProduct]
  refine ⟨htrans, hrange_iff, hker_iff, ?_⟩
  intro hsym
  have hker_iff' := hker_iff
  rw [← htrans, hsym] at hker_iff'
  exact hker_iff'

/-- **Equivariant Loss Range-Invariance Discharge and Compatible Gradient Pullback
(`equivariant_loss_discharges_range_invariance_and_pullback`)**:
Discharges the range-invariance hypothesis of `compatible_loss_pullback_grad` from first principles
whenever the wide loss `L_wide` is invariant under a finite symmetry family
`S : Fin M → Matrix (Fin P) (Fin P) ℝ` (`0 < M`) fixing the affine embedding `J *ᵥ z + e₀`
(which holds identically for every hidden-unit-permutation-symmetric MLP or channel-symmetric CNN):
1. Chain-rule differentiation of `L_wide (S s *ᵥ θ) = L_wide θ` at `θ = J *ᵥ z + e₀` proves
   cotangent fixation `(S s)ᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_wide (J *ᵥ z + e₀)` for all `s : Fin M`;
2. Averaging over `s : Fin M` proves `reynoldsProj S *ᵥ g_wide (J *ᵥ z + e₀) = g_wide (J *ᵥ z + e₀)`,
   so whenever `reynoldsProj S` projects onto `ker(Jᵀ)⊥ = range(J)` (see
   `reynoldsProj_characterizations` for the equivalent range and `ker(Jᵀ)`-annihilation forms),
   both `g_wide (J *ᵥ z + e₀) ⊥ ker(Jᵀ)` and `∃ u, g_wide (J *ᵥ z + e₀) = J *ᵥ u` are
   discharged from equivariance (`hL_sym`, `hfix`) together with the Reynolds-projector orthogonality hypothesis `hreynolds`;
3. Chaining into `compatible_loss_pullback_grad`, both `Jᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_narrow z`
   and full compatible gradient intertwining
   `g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c)` follow under those equivariance and Reynolds-projector hypotheses. -/
theorem equivariant_loss_discharges_range_invariance_and_pullback
    {M q P : ℕ} (hM : 0 < M)
    (J : Matrix (Fin P) (Fin q) ℝ) (e₀ : Fin P → ℝ) (rate : Fin q → ℝ)
    (hrate : ∀ c : Fin q, rate c ≠ 0)
    (hmetric : Jᵀ * J = Matrix.diagonal (fun c => (rate c)⁻¹))
    (S : Fin M → Matrix (Fin P) (Fin P) ℝ)
    (L_wide : (Fin P → ℝ) → ℝ) (L_narrow : (Fin q → ℝ) → ℝ)
    (g_wide : (Fin P → ℝ) → (Fin P → ℝ)) (g_narrow : (Fin q → ℝ) → (Fin q → ℝ))
    (hL_sym : ∀ (s : Fin M) (θ : Fin P → ℝ), L_wide (S s *ᵥ θ) = L_wide θ)
    (hfix : ∀ (s : Fin M) (z : Fin q → ℝ), S s *ᵥ (J *ᵥ z + e₀) = J *ᵥ z + e₀)
    (hreynolds : ∀ (v w : Fin P → ℝ), Jᵀ *ᵥ w = 0 → w ⬝ᵥ (reynoldsProj S *ᵥ v) = 0)
    (hL_eq : ∀ z : Fin q → ℝ, L_wide (J *ᵥ z + e₀) = L_narrow z)
    (hd_wide : ∀ z : Fin q → ℝ,
      HasFDerivAt L_wide (dotCLM (g_wide (J *ᵥ z + e₀))) (J *ᵥ z + e₀))
    (hd_narrow : ∀ z : Fin q → ℝ, HasFDerivAt L_narrow (dotCLM (g_narrow z)) z) :
    (∀ (z : Fin q → ℝ) (s : Fin M),
      (S s)ᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_wide (J *ᵥ z + e₀)) ∧
    (∀ z : Fin q → ℝ,
      reynoldsProj S *ᵥ g_wide (J *ᵥ z + e₀) = g_wide (J *ᵥ z + e₀)) ∧
    (∀ (z : Fin q → ℝ) (w : Fin P → ℝ),
      Jᵀ *ᵥ w = 0 → w ⬝ᵥ g_wide (J *ᵥ z + e₀) = 0) ∧
    (∀ z : Fin q → ℝ,
      ∃ u : Fin q → ℝ, g_wide (J *ᵥ z + e₀) = J *ᵥ u) ∧
    (∀ z : Fin q → ℝ,
      Jᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_narrow z) ∧
    (∀ z : Fin q → ℝ,
      g_wide (J *ᵥ z + e₀) = J *ᵥ (fun c => rate c * g_narrow z c)) := by
  have hM_ne : (M : ℝ) ≠ 0 := (Nat.cast_pos.mpr hM).ne'
  -- 1. Chain-rule cotangent fixation: (S s)ᵀ *ᵥ g_wide (J z + e₀) = g_wide (J z + e₀)
  have hgrad_sym : ∀ (z : Fin q → ℝ) (s : Fin M),
      (S s)ᵀ *ᵥ g_wide (J *ᵥ z + e₀) = g_wide (J *ᵥ z + e₀) := by
    intro z s
    let θ₀ : Fin P → ℝ := J *ᵥ z + e₀
    have hlin : HasFDerivAt (fun θ : Fin P → ℝ => S s *ᵥ θ) (mulVecCLM (S s)) θ₀ := by
      simpa [mulVecCLM_apply] using (mulVecCLM (S s)).hasFDerivAt (x := θ₀)
    have hd_at_Sθ : HasFDerivAt L_wide (dotCLM (g_wide (S s *ᵥ θ₀))) (S s *ᵥ θ₀) := by
      rw [hfix s z]
      exact hd_wide z
    have hcomp : HasFDerivAt (fun θ : Fin P → ℝ => L_wide (S s *ᵥ θ))
        ((dotCLM (g_wide (S s *ᵥ θ₀))).comp (mulVecCLM (S s))) θ₀ :=
      hd_at_Sθ.comp θ₀ hlin
    have hfn_eq : (fun θ : Fin P → ℝ => L_wide (S s *ᵥ θ)) = L_wide := by
      ext θ
      exact hL_sym s θ
    rw [hfn_eq, hfix s z] at hcomp
    have huniq := hcomp.unique (hd_wide z)
    ext r
    have hr := congrArg (fun φ : (Fin P → ℝ) →L[ℝ] ℝ => φ (Pi.single r 1)) huniq
    simp only [ContinuousLinearMap.comp_apply, mulVecCLM_apply, dotCLM_apply] at hr
    have hlhs : g_wide θ₀ ⬝ᵥ (S s *ᵥ Pi.single r 1) = ((S s)ᵀ *ᵥ g_wide θ₀) r := by
      calc g_wide θ₀ ⬝ᵥ (S s *ᵥ Pi.single r 1)
          = (g_wide θ₀ ᵥ* S s) ⬝ᵥ Pi.single r 1 := dotProduct_mulVec _ _ _
        _ = ((S s)ᵀ *ᵥ g_wide θ₀) ⬝ᵥ Pi.single r 1 := by rw [← Matrix.mulVec_transpose]
        _ = ((S s)ᵀ *ᵥ g_wide θ₀) r := by simp
    have hrhs : g_wide θ₀ ⬝ᵥ Pi.single r 1 = g_wide θ₀ r := by simp
    rwa [hlhs, hrhs] at hr
  -- 2. Reynolds average fixation: P_sym *ᵥ g_wide (J z + e₀) = g_wide (J z + e₀)
  have hreynolds_fix : ∀ z : Fin q → ℝ,
      reynoldsProj S *ᵥ g_wide (J *ᵥ z + e₀) = g_wide (J *ᵥ z + e₀) := by
    intro z
    let g₀ : Fin P → ℝ := g_wide (J *ᵥ z + e₀)
    have hsum_mulVec :
        reynoldsProj S *ᵥ g₀ = (1 / (M : ℝ)) • ∑ s : Fin M, ((S s)ᵀ *ᵥ g₀) := by
      ext r
      have hlhs : (reynoldsProj S *ᵥ g₀) r =
          ∑ j : Fin P, ((1 / (M : ℝ)) * ∑ s : Fin M, (S s)ᵀ r j) * g₀ j := by
        simp only [reynoldsProj, Matrix.mulVec, dotProduct, Matrix.smul_apply,
          Matrix.sum_apply, smul_eq_mul]
      have hrhs : (((1 / (M : ℝ)) • ∑ s : Fin M, ((S s)ᵀ *ᵥ g₀)) r) =
          (1 / (M : ℝ)) * ∑ s : Fin M, ∑ j : Fin P, (S s)ᵀ r j * g₀ j := by
        simp only [Pi.smul_apply, Finset.sum_apply, Matrix.mulVec, dotProduct, smul_eq_mul]
      rw [hlhs, hrhs]
      calc ∑ j : Fin P, ((1 / (M : ℝ)) * ∑ s : Fin M, (S s)ᵀ r j) * g₀ j
          = (1 / (M : ℝ)) * ∑ j : Fin P, ∑ s : Fin M, (S s)ᵀ r j * g₀ j := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [mul_assoc, Finset.sum_mul]
        _ = (1 / (M : ℝ)) * ∑ s : Fin M, ∑ j : Fin P, (S s)ᵀ r j * g₀ j := by
            rw [Finset.sum_comm]
    rw [hsum_mulVec]
    dsimp only [g₀]
    simp_rw [hgrad_sym z]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
      smul_smul, one_div, inv_mul_cancel₀ hM_ne, one_smul]
  -- Automatic ker(Jᵀ)-orthogonality and range-invariance discharge from Reynolds projection
  have horth_ker : ∀ (z : Fin q → ℝ) (w : Fin P → ℝ),
      Jᵀ *ᵥ w = 0 → w ⬝ᵥ g_wide (J *ᵥ z + e₀) = 0 := by
    intro z w hw
    rw [← hreynolds_fix z]
    exact hreynolds (g_wide (J *ᵥ z + e₀)) w hw
  have hrange : ∀ z : Fin q → ℝ,
      ∃ u : Fin q → ℝ, g_wide (J *ᵥ z + e₀) = J *ᵥ u := by
    intro z
    rw [← hreynolds_fix z]
    exact (reynoldsProj_characterizations J rate hrate hmetric S).2.1.mpr hreynolds
      (g_wide (J *ᵥ z + e₀))
  -- 3. Chain into compatible_loss_pullback_grad using hrange discharged from equivariance and hreynolds
  obtain ⟨hpull, _, hlift⟩ :=
    compatible_loss_pullback_grad J e₀ rate hrate hmetric L_wide L_narrow g_wide g_narrow
      hL_eq hd_wide hd_narrow
  exact ⟨hgrad_sym, hreynolds_fix, horth_ker, hrange, hpull, hlift hrange⟩

end
end
end Paper.Ch1
