module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Data.Matrix.Block
public import Paper.Math.Spectral.SchurSingularValley
import Mathlib.Tactic

/-!
# Chapter 2.2a — Spectral Moore–Penrose Pseudoinverse & Stochastic Minibatch Suppression
-/

namespace Paper.Ch2

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 4: First-Principles Upgrades — Spectral Moore–Penrose Pseudoinverse, Stochastic Mini-Batch Double Suppression, and Softmax Fisher `1/√2` Bound -/

/-- For a real square matrix `G`, transpose symmetry `Gᵀ = G` is equivalent to `G.IsHermitian`. -/
lemma isHermitian_of_transpose_eq {p : ℕ} {G : Matrix (Fin p) (Fin p) ℝ}
    (hSym : Gᵀ = G) : G.IsHermitian := by
  simpa [Matrix.IsHermitian] using hSym

/-- Constructive Moore–Penrose pseudoinverse of a real symmetric (`IsHermitian`) matrix `G`
via the spectral theorem `G = U * diag(λ) * Uᵀ`:
`G⁺ = U * diag(λ⁻¹) * Uᵀ` (using Lean's division-by-zero convention `0⁻¹ = 0`). -/
def symmMoorePenrose {p : ℕ} (G : Matrix (Fin p) (Fin p) ℝ)
    (hSym : G.IsHermitian) : Matrix (Fin p) (Fin p) ℝ :=
  let U : Matrix (Fin p) (Fin p) ℝ := hSym.eigenvectorUnitary
  U * Matrix.diagonal (fun i => (hSym.eigenvalues i)⁻¹) * Uᵀ

lemma unitary_real_mul_transpose {p : ℕ}
    (U_u : Matrix.unitaryGroup (Fin p) ℝ) :
    let U : Matrix (Fin p) (Fin p) ℝ := U_u
    Uᵀ * U = 1 ∧ U * Uᵀ = 1 := by
  intro U
  have h1 : star U * U = 1 := Unitary.coe_star_mul_self U_u
  have h2 : U * star U = 1 := Unitary.coe_mul_star_self U_u
  have hstar : star U = Uᵀ := by
    rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]
  rw [hstar] at h1 h2
  exact ⟨h1, h2⟩

lemma conj_orthogonal_mul {p : ℕ}
    {U A B : Matrix (Fin p) (Fin p) ℝ} (hUTU : Uᵀ * U = 1) :
    (U * A * Uᵀ) * (U * B * Uᵀ) = U * (A * B) * Uᵀ := by
  calc (U * A * Uᵀ) * (U * B * Uᵀ)
      = U * (A * (Uᵀ * U) * B) * Uᵀ := by simp only [Matrix.mul_assoc]
    _ = U * (A * B) * Uᵀ := by rw [hUTU, Matrix.mul_one]

lemma spectral_decomp_real {p : ℕ}
    (G : Matrix (Fin p) (Fin p) ℝ) (hSym : G.IsHermitian) :
    let U : Matrix (Fin p) (Fin p) ℝ := hSym.eigenvectorUnitary
    G = U * Matrix.diagonal hSym.eigenvalues * Uᵀ := by
  intro U
  have hspec := hSym.spectral_theorem
  rw [Unitary.conjStarAlgAut_apply] at hspec
  have hstar : star U = Uᵀ := by
    rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]
  have hdiag : (RCLike.ofReal ∘ hSym.eigenvalues : Fin p → ℝ) = hSym.eigenvalues := rfl
  simpa [U, hstar, hdiag] using hspec

/-- **Constructive Moore–Penrose Pseudoinverse Theorem (`isMoorePenrose_symmMoorePenrose`)**:
For every real symmetric (`IsHermitian`) matrix `G`, `symmMoorePenrose G hSym` satisfies all
four Moore–Penrose axioms `IsMoorePenrose G (symmMoorePenrose G hSym)`. -/
theorem isMoorePenrose_symmMoorePenrose {p : ℕ}
    (G : Matrix (Fin p) (Fin p) ℝ) (hSym : G.IsHermitian) :
    IsMoorePenrose G (symmMoorePenrose G hSym) := by
  let U : Matrix (Fin p) (Fin p) ℝ := hSym.eigenvectorUnitary
  let d : Fin p → ℝ := hSym.eigenvalues
  let D : Matrix (Fin p) (Fin p) ℝ := Matrix.diagonal d
  let D_inv : Matrix (Fin p) (Fin p) ℝ := Matrix.diagonal (fun i => (d i)⁻¹)
  obtain ⟨hUTU, _⟩ := unitary_real_mul_transpose hSym.eigenvectorUnitary
  have hG : G = U * D * Uᵀ := spectral_decomp_real G hSym
  have hP : symmMoorePenrose G hSym = U * D_inv * Uᵀ := rfl
  have hDDiD : D * D_inv * D = D := by
    dsimp only [D, D_inv]
    rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
    congr 1; ext i
    by_cases h0 : d i = 0
    · simp [h0]
    · rw [mul_inv_cancel₀ h0, one_mul]
  have hDiDDi : D_inv * D * D_inv = D_inv := by
    dsimp only [D, D_inv]
    rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
    congr 1; ext i
    by_cases h0 : d i = 0
    · simp [h0]
    · rw [inv_mul_cancel₀ h0, one_mul]
  refine
    { apa := ?_
      pap := ?_
      sym_aa := ?_
      sym_pa := ?_ }
  · calc G * symmMoorePenrose G hSym * G
        = ((U * D * Uᵀ) * (U * D_inv * Uᵀ)) * (U * D * Uᵀ) := by rw [hP, hG]
      _ = (U * (D * D_inv) * Uᵀ) * (U * D * Uᵀ) := by rw [conj_orthogonal_mul hUTU]
      _ = U * (D * D_inv * D) * Uᵀ := by rw [conj_orthogonal_mul hUTU]
      _ = G := by rw [hDDiD, ← hG]
  · calc symmMoorePenrose G hSym * G * symmMoorePenrose G hSym
        = ((U * D_inv * Uᵀ) * (U * D * Uᵀ)) * (U * D_inv * Uᵀ) := by rw [hP, hG]
      _ = (U * (D_inv * D) * Uᵀ) * (U * D_inv * Uᵀ) := by rw [conj_orthogonal_mul hUTU]
      _ = U * (D_inv * D * D_inv) * Uᵀ := by rw [conj_orthogonal_mul hUTU]
      _ = symmMoorePenrose G hSym := by rw [hDiDDi, ← hP]
  · have hprod : G * symmMoorePenrose G hSym = U * (D * D_inv) * Uᵀ := by
      rw [hP, hG, conj_orthogonal_mul hUTU]
    have hdiagT : (D * D_inv)ᵀ = D * D_inv := by
      dsimp only [D, D_inv]
      rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_transpose]
    rw [hprod, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hdiagT]
    simp only [Matrix.mul_assoc]
  · have hprod : symmMoorePenrose G hSym * G = U * (D_inv * D) * Uᵀ := by
      rw [hP, hG, conj_orthogonal_mul hUTU]
    have hdiagT : (D_inv * D)ᵀ = D_inv * D := by
      dsimp only [D, D_inv]
      rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_transpose]
    rw [hprod, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hdiagT]
    simp only [Matrix.mul_assoc]

/-- **Theorem 2.1 (Constructive Pseudoinverse Upgrade — Zero External `G_pinv` / `hpinv`)**:
Generalized Schur complement on singular valleys using the internally constructed spectral
Moore–Penrose pseudoinverse `symmMoorePenrose G_θ (isHermitian_of_transpose_eq hGθ_sym)`. -/
theorem theorem_2_1_generalized_schur_complement_constructed_pinv
    {p d : ℕ}
    (G_θ : Matrix (Fin p) (Fin p) ℝ)
    (M : Matrix (Fin p) (Fin d) ℝ)
    (G_x : Matrix (Fin d) (Fin d) ℝ)
    (hGθ_sym : G_θᵀ = G_θ) (hGθ_psd : IsPSD G_θ) :
    let G_pinv := symmMoorePenrose G_θ (isHermitian_of_transpose_eq hGθ_sym)
    IsMoorePenrose G_θ G_pinv ∧
    (IsPSD (jointBlockMatrix G_θ M G_x) ↔
      ((∀ v : Fin d → ℝ, ∃ w : Fin p → ℝ, G_θ *ᵥ w = M *ᵥ v) ∧
        IsPSD (generalizedSchurComplement G_pinv M G_x))) ∧
    ((¬ ∀ v : Fin d → ℝ, ∃ w : Fin p → ℝ, G_θ *ᵥ w = M *ᵥ v) →
      ∀ G_x' : Matrix (Fin d) (Fin d) ℝ,
        ∃ z : Fin p ⊕ Fin d → ℝ, z ⬝ᵥ (jointBlockMatrix G_θ M G_x' *ᵥ z) < 0) := by
  intro G_pinv
  have hmp : IsMoorePenrose G_θ G_pinv :=
    isMoorePenrose_symmMoorePenrose G_θ (isHermitian_of_transpose_eq hGθ_sym)
  exact ⟨hmp, theorem_2_1_generalized_schur_complement_singular_valley
    G_θ G_pinv M G_x hGθ_sym hGθ_psd hmp⟩

/-- Product probability weight `∏_{r=1}^m p(ω_r)` on the `m`-sample i.i.d. mini-batch space
`Ω = Fin m → Fin n`. -/
def minibatchProb {n : ℕ} (p : Fin n → ℝ) (m : ℕ) (ω : Fin m → Fin n) : ℝ :=
  ∏ r : Fin m, p (ω r)

/-- Empirical mini-batch gradient `(1 / m) ∑_{r=1}^m g(ω_r)` for draw `ω : Fin m → Fin n`. -/
def minibatchMeanGrad {n P m : ℕ} (g : Fin n → EuclideanSpace ℝ (Fin P))
    (ω : Fin m → Fin n) : EuclideanSpace ℝ (Fin P) :=
  (m : ℝ)⁻¹ • ∑ r : Fin m, g (ω r)

/-- **Theorem 2.2 (Stochastic Mini-Batch Double Suppression — Zero Deterministic `horth_a` / `hvar_a`)**:
Over the finite product sample space `Ω = Fin m → Fin n` of `m > 0` i.i.d. draws from any
discrete probability distribution `p : Fin n → ℝ` (`∀ i, 0 ≤ p i`, `∑ i, p i = 1`):
1. `minibatchProb p m` is a valid probability distribution on `Fin m → Fin n` and
   `minibatchMeanGrad g` is an unbiased estimator of `vecMean p g`;
2. Pairwise independence of centered draws gives the exact variance identity
   `E_Ω[‖ḡ_B - E_p[g]‖²] = m⁻¹ * vecVar p g` (requiring no orthogonality in `ℝ^P`, valid for all `m, P`);
3. Combining with the coordinatewise Poincaré–Cross-Hessian inequality yields
   `E_Ω[‖ḡ_B - E_p[g]‖²] ≤ (m * λ₁)⁻¹ * E_p[‖M‖_F²]` and
   `E_Ω[‖ḡ_B - E_p[g]‖] ≤ (√m * √λ₁)⁻¹ * √(E_p[‖M‖_F²])`. -/
theorem theorem_2_2_stochastic_minibatch_double_suppression
    {n m P d : ℕ}
    (p : Fin n → ℝ) (hp_nn : ∀ i : Fin n, 0 ≤ p i) (hp_sum : ∑ i : Fin n, p i = 1)
    {lam1 : ℝ} (hlam1 : 0 < lam1) (hm : 0 < m)
    (g : Fin n → EuclideanSpace ℝ (Fin P))
    (M : Fin n → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc : ∀ r : Fin P,
      lam1 * (∑ i : Fin n, p i * (g i r - expect p (fun k => g k r)) ^ 2) ≤
        expect p (fun i => ∑ j : Fin d, M i r j ^ 2)) :
    ((∀ ω : Fin m → Fin n, 0 ≤ minibatchProb p m ω) ∧
      ∑ ω : Fin m → Fin n, minibatchProb p m ω = 1) ∧
    (∑ ω : Fin m → Fin n, minibatchProb p m ω • minibatchMeanGrad g ω = vecMean p g) ∧
    (∑ ω : Fin m → Fin n, minibatchProb p m ω * ‖minibatchMeanGrad g ω - vecMean p g‖ ^ 2 =
      (m : ℝ)⁻¹ * vecVar p g) ∧
    vecVar p g ≤ lam1⁻¹ * expect p (fun i => frobNormSq (M i)) ∧
    (∑ ω : Fin m → Fin n, minibatchProb p m ω * ‖minibatchMeanGrad g ω - vecMean p g‖ ^ 2 ≤
      ((m : ℝ) * lam1)⁻¹ * expect p (fun i => frobNormSq (M i))) ∧
    (∑ ω : Fin m → Fin n, minibatchProb p m ω * ‖minibatchMeanGrad g ω - vecMean p g‖ ≤
      (Real.sqrt (m : ℝ) * Real.sqrt lam1)⁻¹ *
        Real.sqrt (expect p (fun i => frobNormSq (M i)))) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hm_ne : (m : ℝ) ≠ 0 := hm_pos.ne'
  have hprob_nn : ∀ ω : Fin m → Fin n, 0 ≤ minibatchProb p m ω := fun ω =>
    Finset.prod_nonneg fun r _ => hp_nn (ω r)
  have hprob_sum : ∑ ω : Fin m → Fin n, minibatchProb p m ω = 1 := by
    unfold minibatchProb
    rw [← Fintype.prod_sum]
    simp [hp_sum]
  -- Marginal expectation helper: ∑_ω prob(ω) * φ(ω r) = ∑_i p_i * φ(i)
  have hmarg_real : ∀ (r : Fin m) (φ : Fin n → ℝ),
      ∑ ω : Fin m → Fin n, minibatchProb p m ω * φ (ω r) = ∑ i : Fin n, p i * φ i := by
    intro r φ
    let F : Fin m → Fin n → ℝ := fun k i => if k = r then p i * φ i else p i
    have hfac : ∀ ω : Fin m → Fin n,
        minibatchProb p m ω * φ (ω r) = ∏ k : Fin m, F k (ω k) := by
      intro ω
      unfold minibatchProb
      dsimp only [F]
      rw [← Finset.mul_prod_erase Finset.univ
        (fun k => if k = r then p (ω k) * φ (ω k) else p (ω k)) (Finset.mem_univ r)]
      have hrest : ∏ k ∈ Finset.univ.erase r,
          (if k = r then p (ω k) * φ (ω k) else p (ω k)) =
          ∏ k ∈ Finset.univ.erase r, p (ω k) := by
        refine Finset.prod_congr rfl fun k hk => ?_
        simp [(Finset.mem_erase.mp hk).1]
      rw [hrest]
      simp only [↓reduceIte]
      have hp_sp : (∏ k : Fin m, p (ω k)) = p (ω r) * ∏ k ∈ Finset.univ.erase r, p (ω k) := by
        rw [← Finset.mul_prod_erase Finset.univ (fun k => p (ω k)) (Finset.mem_univ r)]
      rw [hp_sp]
      ring
    simp_rw [hfac]
    rw [← Fintype.prod_sum,
      ← Finset.mul_prod_erase Finset.univ (fun k => ∑ i : Fin n, F k i) (Finset.mem_univ r)]
    have hrest1 : ∏ k ∈ Finset.univ.erase r, (∑ i : Fin n, F k i) = 1 := by
      refine Finset.prod_eq_one fun k hk => ?_
      have hkr : k ≠ r := (Finset.mem_erase.mp hk).1
      simpa [F, hkr] using hp_sum
    rw [hrest1, mul_one]
    simp [F]
  -- Unbiasedness of minibatchMeanGrad
  have hunbiased :
      ∑ ω : Fin m → Fin n, minibatchProb p m ω • minibatchMeanGrad g ω = vecMean p g := by
    ext q
    rw [vecMean_coord]
    have hlhs_coord : (∑ ω : Fin m → Fin n, minibatchProb p m ω • minibatchMeanGrad g ω) q =
        ∑ ω : Fin m → Fin n, minibatchProb p m ω * ((m : ℝ)⁻¹ * ∑ r : Fin m, g (ω r) q) := by
      simp [minibatchMeanGrad]
    rw [hlhs_coord]
    have hpt : ∀ ω : Fin m → Fin n,
        minibatchProb p m ω * ((m : ℝ)⁻¹ * ∑ r : Fin m, g (ω r) q) =
          (m : ℝ)⁻¹ * ∑ r : Fin m, minibatchProb p m ω * g (ω r) q := fun ω => by
      calc minibatchProb p m ω * ((m : ℝ)⁻¹ * ∑ r : Fin m, g (ω r) q)
          = (m : ℝ)⁻¹ * (minibatchProb p m ω * ∑ r : Fin m, g (ω r) q) := by ring
        _ = (m : ℝ)⁻¹ * ∑ r : Fin m, minibatchProb p m ω * g (ω r) q := by rw [Finset.mul_sum]
    simp_rw [hpt]
    rw [← Finset.mul_sum, Finset.sum_comm]
    simp_rw [hmarg_real _ (fun i => g i q)]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    unfold expect
    field_simp [hm_ne]
  -- Centered fluctuation ξ i = g i - vecMean p g
  let ξ : Fin n → EuclideanSpace ℝ (Fin P) := fun i => g i - vecMean p g
  have hξ_coord_zero : ∀ q : Fin P, ∑ i : Fin n, p i * ξ i q = 0 := by
    intro q
    have hpt : ∀ i : Fin n, p i * ξ i q = p i * g i q - p i * expect p (fun k => g k q) := by
      intro i
      change p i * (g i q - vecMean p g q) = _
      rw [vecMean_coord]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
    unfold expect; ring
  have hdev_eq : ∀ ω : Fin m → Fin n,
      minibatchMeanGrad g ω - vecMean p g = (m : ℝ)⁻¹ • ∑ r : Fin m, ξ (ω r) := by
    intro ω
    dsimp only [minibatchMeanGrad, ξ]
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_sub, smul_smul, inv_mul_cancel₀ hm_ne, one_smul]
  -- Off-diagonal centered draws have zero expected inner product
  have huncorr : ∀ r s : Fin m, r ≠ s →
      ∑ ω : Fin m → Fin n, minibatchProb p m ω * inner ℝ (ξ (ω r)) (ξ (ω s)) = 0 := by
    intro r s hrs
    have hexp_in : ∀ ω : Fin m → Fin n,
        minibatchProb p m ω * inner ℝ (ξ (ω r)) (ξ (ω s)) =
          ∑ q : Fin P, minibatchProb p m ω * (ξ (ω r) q * ξ (ω s) q) := by
      intro ω
      rw [PiLp.inner_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      change minibatchProb p m ω * (ξ (ω s) q * ξ (ω r) q) = _
      ring
    simp_rw [hexp_in]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun q _ => ?_
    let F : Fin m → Fin n → ℝ := fun k i =>
      if k = r then p i * ξ i q else if k = s then p i * ξ i q else p i
    have hfac : ∀ ω : Fin m → Fin n,
        minibatchProb p m ω * (ξ (ω r) q * ξ (ω s) q) = ∏ k : Fin m, F k (ω k) := by
      intro ω
      unfold minibatchProb
      dsimp only [F]
      rw [← Finset.mul_prod_erase Finset.univ (fun k =>
        if k = r then p (ω k) * ξ (ω k) q
        else if k = s then p (ω k) * ξ (ω k) q else p (ω k)) (Finset.mem_univ r)]
      have hs_mem : s ∈ Finset.univ.erase r := Finset.mem_erase.mpr ⟨hrs.symm, Finset.mem_univ s⟩
      rw [← Finset.mul_prod_erase (Finset.univ.erase r) _ hs_mem]
      have hrest : ∏ k ∈ (Finset.univ.erase r).erase s,
          (if k = r then p (ω k) * ξ (ω k) q
           else if k = s then p (ω k) * ξ (ω k) q else p (ω k)) =
          ∏ k ∈ (Finset.univ.erase r).erase s, p (ω k) := by
        refine Finset.prod_congr rfl fun k hk => ?_
        have hks : k ≠ s := (Finset.mem_erase.mp hk).1
        have hkr : k ≠ r := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
        simp [hkr, hks]
      rw [hrest]
      simp only [↓reduceIte, hrs.symm]
      have hp_sp : (∏ k : Fin m, p (ω k)) =
          p (ω r) * (p (ω s) * ∏ k ∈ (Finset.univ.erase r).erase s, p (ω k)) := by
        rw [← Finset.mul_prod_erase Finset.univ (fun k => p (ω k)) (Finset.mem_univ r),
          ← Finset.mul_prod_erase (Finset.univ.erase r) (fun k => p (ω k)) hs_mem]
      rw [hp_sp]; ring
    simp_rw [hfac]
    rw [← Fintype.prod_sum]
    refine Finset.prod_eq_zero (Finset.mem_univ r) ?_
    simpa [F] using hξ_coord_zero q
  -- Exact variance identity: E[‖ḡ_B - μ‖²] = m⁻¹ * vecVar p g
  have hvar_id :
      ∑ ω : Fin m → Fin n, minibatchProb p m ω * ‖minibatchMeanGrad g ω - vecMean p g‖ ^ 2 =
        (m : ℝ)⁻¹ * vecVar p g := by
    have hpt : ∀ ω : Fin m → Fin n,
        minibatchProb p m ω * ‖minibatchMeanGrad g ω - vecMean p g‖ ^ 2 =
          ((m : ℝ)⁻¹) ^ 2 *
            ∑ r : Fin m, ∑ s : Fin m, minibatchProb p m ω * inner ℝ (ξ (ω r)) (ξ (ω s)) := by
      intro ω
      rw [hdev_eq ω, norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hm_pos.le),
        mul_pow, ← real_inner_self_eq_norm_sq, sum_inner]
      have h1 : ∑ r : Fin m, inner ℝ (ξ (ω r)) (∑ s : Fin m, ξ (ω s)) =
          ∑ r : Fin m, ∑ s : Fin m, inner ℝ (ξ (ω r)) (ξ (ω s)) :=
        Finset.sum_congr rfl fun r _ => inner_sum _ _ _
      rw [h1]
      have h2 : minibatchProb p m ω * (((m : ℝ)⁻¹) ^ 2 *
          ∑ r : Fin m, ∑ s : Fin m, inner ℝ (ξ (ω r)) (ξ (ω s))) =
          ((m : ℝ)⁻¹) ^ 2 *
            (minibatchProb p m ω * ∑ r : Fin m, ∑ s : Fin m, inner ℝ (ξ (ω r)) (ξ (ω s))) := by
        ring
      rw [h2, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun r _ => Finset.mul_sum _ _ _
    simp_rw [hpt]
    rw [← Finset.mul_sum, Finset.sum_comm]
    have hdiag_sum :
        (∑ r : Fin m, ∑ ω : Fin m → Fin n, ∑ s : Fin m,
          minibatchProb p m ω * inner ℝ (ξ (ω r)) (ξ (ω s))) =
        (m : ℝ) * vecVar p g := by
      have hper_r : ∀ r : Fin m,
          (∑ ω : Fin m → Fin n, ∑ s : Fin m,
            minibatchProb p m ω * inner ℝ (ξ (ω r)) (ξ (ω s))) = vecVar p g := by
        intro r
        rw [Finset.sum_comm, Finset.sum_eq_single r]
        · simp_rw [real_inner_self_eq_norm_sq]
          exact hmarg_real r (fun i => ‖ξ i‖ ^ 2)
        · intro s _ hsr
          exact huncorr r s hsr.symm
        · intro hr; exact absurd (Finset.mem_univ r) hr
      simp_rw [hper_r]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hdiag_sum]
    field_simp [hm_ne]
  -- Single-draw Poincaré–Cross-Hessian inequality
  have hpoinc_single : vecVar p g ≤ lam1⁻¹ * expect p (fun i => frobNormSq (M i)) :=
    poincare_cross_hessian p hlam1 g M hpoinc
  -- Double suppression in L²
  have hvar_le :
      ∑ ω : Fin m → Fin n, minibatchProb p m ω * ‖minibatchMeanGrad g ω - vecMean p g‖ ^ 2 ≤
        ((m : ℝ) * lam1)⁻¹ * expect p (fun i => frobNormSq (M i)) := by
    rw [hvar_id]
    calc (m : ℝ)⁻¹ * vecVar p g
        ≤ (m : ℝ)⁻¹ * (lam1⁻¹ * expect p (fun i => frobNormSq (M i))) :=
          mul_le_mul_of_nonneg_left hpoinc_single (inv_nonneg.mpr hm_pos.le)
      _ = ((m : ℝ) * lam1)⁻¹ * expect p (fun i => frobNormSq (M i)) := by
          rw [_root_.mul_inv_rev]; ring
  -- Double suppression in L¹ via Cauchy–Schwarz on (Ω, minibatchProb p m)
  have hl1_le :
      ∑ ω : Fin m → Fin n, minibatchProb p m ω * ‖minibatchMeanGrad g ω - vecMean p g‖ ≤
        (Real.sqrt (m : ℝ) * Real.sqrt lam1)⁻¹ *
          Real.sqrt (expect p (fun i => frobNormSq (M i))) := by
    let X : (Fin m → Fin n) → ℝ := fun ω => ‖minibatchMeanGrad g ω - vecMean p g‖
    have hsplit : ∀ ω : Fin m → Fin n,
        minibatchProb p m ω * X ω =
          Real.sqrt (minibatchProb p m ω) * (Real.sqrt (minibatchProb p m ω) * X ω) := by
      intro ω
      rw [← mul_assoc, Real.mul_self_sqrt (hprob_nn ω)]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin m → Fin n))
      (fun ω => Real.sqrt (minibatchProb p m ω))
      (fun ω => Real.sqrt (minibatchProb p m ω) * X ω)
    have hsum1 : ∑ ω : Fin m → Fin n, (Real.sqrt (minibatchProb p m ω)) ^ 2 = 1 := by
      rw [← hprob_sum]
      exact Finset.sum_congr rfl fun ω _ => Real.sq_sqrt (hprob_nn ω)
    have hsum2 : ∑ ω : Fin m → Fin n, (Real.sqrt (minibatchProb p m ω) * X ω) ^ 2 =
        ∑ ω : Fin m → Fin n, minibatchProb p m ω * (X ω) ^ 2 := by
      refine Finset.sum_congr rfl fun ω _ => ?_
      rw [mul_pow, Real.sq_sqrt (hprob_nn ω)]
    rw [hsum1, one_mul, hsum2] at hcs
    have hl1_sq : (∑ ω : Fin m → Fin n, minibatchProb p m ω * X ω) ^ 2 ≤
        ((m : ℝ) * lam1)⁻¹ * expect p (fun i => frobNormSq (M i)) := by
      have hlhs_eq : ∑ ω : Fin m → Fin n, minibatchProb p m ω * X ω =
          ∑ ω : Fin m → Fin n,
            Real.sqrt (minibatchProb p m ω) * (Real.sqrt (minibatchProb p m ω) * X ω) :=
        Finset.sum_congr rfl fun ω _ => hsplit ω
      rw [hlhs_eq]
      exact hcs.trans hvar_le
    have hl1_nn : 0 ≤ ∑ ω : Fin m → Fin n, minibatchProb p m ω * X ω :=
      Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_nn ω) (norm_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt hl1_sq
    rw [Real.sqrt_sq hl1_nn,
      Real.sqrt_mul (inv_nonneg.mpr (mul_pos hm_pos hlam1).le),
      Real.sqrt_inv, Real.sqrt_mul hm_pos.le] at hsqrt
    exact hsqrt
  exact ⟨⟨hprob_nn, hprob_sum⟩, hunbiased, hvar_id, hpoinc_single, hvar_le, hl1_le⟩

end
end
end Paper.Ch2
