module

public import Paper.Shared
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Data.Matrix.Block
public import Paper.Ch2.SchurSingularValley
import Mathlib.Tactic

/-!
# Chapter 2.2 — Spectral Moore–Penrose Pseudoinverse and Softmax Fisher Bounds (Section 4)
-/

namespace Paper.Ch2

open Matrix Paper.Shared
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

private lemma unitary_real_mul_transpose {p : ℕ}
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

private lemma conj_orthogonal_mul {p : ℕ}
    {U A B : Matrix (Fin p) (Fin p) ℝ} (hUTU : Uᵀ * U = 1) :
    (U * A * Uᵀ) * (U * B * Uᵀ) = U * (A * B) * Uᵀ := by
  calc (U * A * Uᵀ) * (U * B * Uᵀ)
      = U * (A * (Uᵀ * U) * B) * Uᵀ := by simp only [Matrix.mul_assoc]
    _ = U * (A * B) * Uᵀ := by rw [hUTU, Matrix.mul_one]

private lemma spectral_decomp_real {p : ℕ}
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

/-- Softmax cross-entropy logit Hessian / Fisher matrix `H_z(p) = diag(p) - p pᵀ`. -/
def softmaxHessian {c : ℕ} (p : Fin c → ℝ) : Matrix (Fin c) (Fin c) ℝ :=
  Matrix.diagonal p - Matrix.of (fun i j => p i * p j)

/-- **First-Principles Softmax Fisher Spectral Bound (`softmaxHessian_quad_bounds`)**:
For any probability vector `p : Fin c → ℝ` on the simplex (`∀ k, 0 ≤ p k`, `∑ k, p k = 1`),
`softmaxHessian p = diag(p) - p pᵀ` is symmetric, positive semidefinite, and has top eigenvalue
at most `1 / 2`: `0 ≤ u ⬝ᵥ (softmaxHessian p *ᵥ u) ≤ (1 / 2) * (u ⬝ᵥ u)` for all `u ∈ ℝ^c`. -/
theorem softmaxHessian_quad_bounds {c : ℕ} (p : Fin c → ℝ)
    (hp_nn : ∀ k : Fin c, 0 ≤ p k) (hp_sum : ∑ k : Fin c, p k = 1) :
    (softmaxHessian p)ᵀ = softmaxHessian p ∧
    (∀ u : Fin c → ℝ,
      u ⬝ᵥ (softmaxHessian p *ᵥ u) =
        ∑ k : Fin c, p k * (u k) ^ 2 - (∑ k : Fin c, p k * u k) ^ 2) ∧
    IsPSD (softmaxHessian p) ∧
    (∀ u : Fin c → ℝ, u ⬝ᵥ (softmaxHessian p *ᵥ u) ≤ (1 / 2 : ℝ) * (u ⬝ᵥ u)) := by
  have hsym : (softmaxHessian p)ᵀ = softmaxHessian p := by
    unfold softmaxHessian
    rw [Matrix.transpose_sub, Matrix.diagonal_transpose]
    ext i j
    simp [mul_comm]
  have hquad : ∀ u : Fin c → ℝ,
      u ⬝ᵥ (softmaxHessian p *ᵥ u) =
        ∑ k : Fin c, p k * (u k) ^ 2 - (∑ k : Fin c, p k * u k) ^ 2 := by
    intro u
    unfold softmaxHessian
    rw [sub_mulVec, dotProduct_sub]
    have h1 : u ⬝ᵥ (Matrix.diagonal p *ᵥ u) = ∑ k : Fin c, p k * (u k) ^ 2 := by
      unfold dotProduct
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [mulVec_diagonal]; ring
    have h2 : u ⬝ᵥ (Matrix.of (fun i j => p i * p j) *ᵥ u) = (∑ k : Fin c, p k * u k) ^ 2 := by
      simp only [dotProduct, mulVec, Matrix.of_apply]
      have hsum_eq : (∑ i : Fin c, u i * ∑ j : Fin c, p i * p j * u j) =
          ∑ i : Fin c, (p i * u i) * (∑ j : Fin c, p j * u j) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => by ring
      rw [hsum_eq, ← Finset.sum_mul, sq]
    rw [h1, h2]
  have hpsd : IsPSD (softmaxHessian p) := by
    intro u
    rw [hquad u]
    let μ : ℝ := ∑ k : Fin c, p k * u k
    have hid : ∑ k : Fin c, p k * (u k) ^ 2 - μ ^ 2 =
        ∑ k : Fin c, p k * (u k - μ) ^ 2 := by
      have hpt : ∀ k : Fin c,
          p k * (u k - μ) ^ 2 = p k * (u k) ^ 2 - 2 * μ * (p k * u k) + μ ^ 2 * p k :=
        fun k => by ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp_sum]
      dsimp only [μ]; ring
    rw [hid]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (hp_nn k) (sq_nonneg _)
  have hhalf : ∀ u : Fin c → ℝ, u ⬝ᵥ (softmaxHessian p *ᵥ u) ≤ (1 / 2 : ℝ) * (u ⬝ᵥ u) := by
    intro u
    rw [hquad u]
    have huu : u ⬝ᵥ u = ∑ i : Fin c, (u i) ^ 2 := by
      unfold dotProduct; exact Finset.sum_congr rfl fun i _ => (sq (u i)).symm
    rw [huu]
    by_cases hle : ∀ i : Fin c, p i ≤ (1 / 2 : ℝ)
    · have h1 : ∑ i : Fin c, p i * (u i) ^ 2 ≤ ∑ i : Fin c, (1 / 2 : ℝ) * (u i) ^ 2 :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hle i) (sq_nonneg (u i))
      rw [← Finset.mul_sum] at h1
      nlinarith [sq_nonneg (∑ i : Fin c, p i * u i)]
    · push Not at hle
      rcases hle with ⟨k, hk⟩
      set q : ℝ := 1 - p k with hq_def
      have hpk_le1 : p k ≤ 1 := by
        have hsub : p k ≤ ∑ i : Fin c, p i :=
          Finset.single_le_sum (f := p) (fun i _ => hp_nn i) (Finset.mem_univ k)
        linarith
      have hq_sum : ∑ i ∈ Finset.univ.erase k, p i = q := by
        have hadd := Finset.add_sum_erase Finset.univ p (Finset.mem_univ k)
        linarith
      have hq_nn : 0 ≤ q := by linarith
      by_cases hq0 : q = 0
      · have hzero : ∀ i ∈ Finset.univ.erase k, p i = 0 := by
          intro i hi
          have hle_q : p i ≤ ∑ j ∈ Finset.univ.erase k, p j :=
            Finset.single_le_sum (f := p) (fun j _ => hp_nn j) hi
          linarith [hp_nn i]
        have hpk1 : p k = 1 := by linarith
        have hsum_sq : ∑ i : Fin c, p i * (u i) ^ 2 = (u k) ^ 2 := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hpk1, one_mul]
          have h0 : ∑ i ∈ Finset.univ.erase k, p i * (u i) ^ 2 = 0 :=
            Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
          linarith
        have hsum_lin : ∑ i : Fin c, p i * u i = u k := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hpk1, one_mul]
          have h0 : ∑ i ∈ Finset.univ.erase k, p i * u i = 0 :=
            Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
          linarith
        rw [hsum_sq, hsum_lin, sub_self]
        exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ => sq_nonneg (u i))
      · have hq_pos : 0 < q := lt_of_le_of_ne hq_nn (Ne.symm hq0)
        set S_lin : ℝ := ∑ i ∈ Finset.univ.erase k, p i * u i
        set S_sq : ℝ := ∑ i ∈ Finset.univ.erase k, p i * (u i) ^ 2
        set ubar : ℝ := S_lin / q
        have hSlin : S_lin = q * ubar := by dsimp [ubar]; field_simp [hq_pos.ne']
        have hsplit_sq : ∑ i : Fin c, p i * (u i) ^ 2 = p k * (u k) ^ 2 + S_sq :=
          (Finset.add_sum_erase Finset.univ (fun i => p i * (u i) ^ 2) (Finset.mem_univ k)).symm
        have hsplit_lin : ∑ i : Fin c, p i * u i = p k * u k + S_lin :=
          (Finset.add_sum_erase Finset.univ (fun i => p i * u i) (Finset.mem_univ k)).symm
        have hid : ∑ i : Fin c, p i * (u i) ^ 2 - (∑ i : Fin c, p i * u i) ^ 2 =
            p k * q * (u k - ubar) ^ 2 + S_sq - q * ubar ^ 2 := by
          rw [hsplit_sq, hsplit_lin, hSlin, hq_def]; ring
        have hcs : q * ubar ^ 2 ≤ S_sq := by
          have hnn : 0 ≤ ∑ i ∈ Finset.univ.erase k, p i * (u i - ubar) ^ 2 :=
            Finset.sum_nonneg fun i _ => mul_nonneg (hp_nn i) (sq_nonneg _)
          have hexp : ∑ i ∈ Finset.univ.erase k, p i * (u i - ubar) ^ 2 =
              S_sq - 2 * ubar * S_lin + ubar ^ 2 * ∑ i ∈ Finset.univ.erase k, p i := by
            have hpt : ∀ i : Fin c, p i * (u i - ubar) ^ 2 =
                p i * (u i) ^ 2 - 2 * ubar * (p i * u i) + ubar ^ 2 * p i := fun i => by ring
            simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
            rfl
          rw [hexp, hq_sum, hSlin] at hnn
          nlinarith
        have hSsq_le : S_sq ≤ q * ∑ i ∈ Finset.univ.erase k, (u i) ^ 2 := by
          rw [Finset.mul_sum]
          refine Finset.sum_le_sum fun i hi => ?_
          have hpi_le : p i ≤ q := by
            rw [← hq_sum]
            exact Finset.single_le_sum (f := p) (fun j _ => hp_nn j) hi
          exact mul_le_mul_of_nonneg_right hpi_le (sq_nonneg (u i))
        have hpk_q : 2 * p k * q ≤ (1 / 2 : ℝ) := by
          rw [hq_def]; nlinarith [sq_nonneg (p k - 1 / 2)]
        have hstep1 : p k * q * (u k - ubar) ^ 2 + S_sq - q * ubar ^ 2 ≤
            2 * p k * q * (u k) ^ 2 + (2 * p k - 1) * (q * ubar ^ 2) + S_sq := by
          have h2 : (u k - ubar) ^ 2 ≤ 2 * (u k) ^ 2 + 2 * ubar ^ 2 := by
            nlinarith [sq_nonneg (u k + ubar)]
          have hpkq_nn : 0 ≤ p k * q := mul_nonneg (hp_nn k) hq_nn
          nlinarith [mul_le_mul_of_nonneg_left h2 hpkq_nn]
        have hstep2 : 2 * p k * q * (u k) ^ 2 + (2 * p k - 1) * (q * ubar ^ 2) + S_sq ≤
            2 * p k * q * (u k) ^ 2 + 2 * p k * S_sq := by
          nlinarith [mul_le_mul_of_nonneg_left hcs (show 0 ≤ 2 * p k - 1 by linarith)]
        have hstep3 : 2 * p k * q * (u k) ^ 2 + 2 * p k * S_sq ≤
            2 * p k * q * ∑ i : Fin c, (u i) ^ 2 := by
          rw [← Finset.add_sum_erase Finset.univ (fun i => (u i) ^ 2) (Finset.mem_univ k)]
          nlinarith [mul_le_mul_of_nonneg_left hSsq_le (show 0 ≤ 2 * p k by linarith [hp_nn k])]
        have hstep4 : 2 * p k * q * ∑ i : Fin c, (u i) ^ 2 ≤
            (1 / 2 : ℝ) * ∑ i : Fin c, (u i) ^ 2 :=
          mul_le_mul_of_nonneg_right hpk_q (Finset.sum_nonneg fun i _ => sq_nonneg (u i))
        linarith
  exact ⟨hsym, hquad, hpsd, hhalf⟩

/-- Constructive symmetric square root `H_z(p)^{1/2}` of `softmaxHessian p` via spectral
decomposition `U * diag(√λ_i) * Uᵀ`. -/
def softmaxFisherSqrt {c : ℕ} (p : Fin c → ℝ) : Matrix (Fin c) (Fin c) ℝ :=
  let hSym : (softmaxHessian p).IsHermitian :=
    isHermitian_of_transpose_eq (by
      unfold softmaxHessian
      rw [Matrix.transpose_sub, Matrix.diagonal_transpose]
      ext i j; simp [mul_comm])
  let U : Matrix (Fin c) (Fin c) ℝ := hSym.eigenvectorUnitary
  U * Matrix.diagonal (fun i => Real.sqrt (hSym.eigenvalues i)) * Uᵀ

/-- The constructive spectral square root `softmaxFisherSqrt p` is symmetric and satisfies
`(softmaxFisherSqrt p)ᵀ * softmaxFisherSqrt p = softmaxHessian p` for every `p` on the simplex. -/
lemma softmaxFisherSqrt_transpose_mul_self {c : ℕ} (p : Fin c → ℝ)
    (hp_nn : ∀ k : Fin c, 0 ≤ p k) (hp_sum : ∑ k : Fin c, p k = 1) :
    (softmaxFisherSqrt p)ᵀ = softmaxFisherSqrt p ∧
    (softmaxFisherSqrt p)ᵀ * softmaxFisherSqrt p = softmaxHessian p := by
  let hSym : (softmaxHessian p).IsHermitian :=
    isHermitian_of_transpose_eq (softmaxHessian_quad_bounds p hp_nn hp_sum).1
  let U : Matrix (Fin c) (Fin c) ℝ := hSym.eigenvectorUnitary
  let d : Fin c → ℝ := hSym.eigenvalues
  let S : Matrix (Fin c) (Fin c) ℝ := Matrix.diagonal (fun i => Real.sqrt (d i))
  obtain ⟨hUTU, _⟩ := unitary_real_mul_transpose hSym.eigenvectorUnitary
  have hH : softmaxHessian p = U * Matrix.diagonal d * Uᵀ :=
    spectral_decomp_real (softmaxHessian p) hSym
  have hpsd := (softmaxHessian_quad_bounds p hp_nn hp_sum).2.2.1
  have hd_nn : ∀ i : Fin c, 0 ≤ d i := by
    intro i
    let z : Fin c → ℝ := U *ᵥ Pi.single i 1
    have hUTz : Uᵀ *ᵥ z = Pi.single i 1 := by
      dsimp only [z]
      rw [mulVec_mulVec, hUTU, one_mulVec]
    have hqz : z ⬝ᵥ (softmaxHessian p *ᵥ z) = d i := by
      rw [hH, ← mulVec_mulVec, ← mulVec_mulVec, hUTz]
      calc (U *ᵥ Pi.single i (1 : ℝ)) ⬝ᵥ (U *ᵥ (Matrix.diagonal d *ᵥ Pi.single i 1))
          = (Pi.single i (1 : ℝ) ᵥ* Uᵀ) ⬝ᵥ (U *ᵥ (Matrix.diagonal d *ᵥ Pi.single i 1)) := by
              rw [← mulVec_transpose, Matrix.transpose_transpose]
        _ = Pi.single i (1 : ℝ) ⬝ᵥ ((Uᵀ * U) *ᵥ (Matrix.diagonal d *ᵥ Pi.single i 1)) := by
              rw [← dotProduct_mulVec, mulVec_mulVec]
        _ = Pi.single i (1 : ℝ) ⬝ᵥ (Matrix.diagonal d *ᵥ Pi.single i 1) := by
              rw [hUTU, one_mulVec]
        _ = d i := by simp
    rw [← hqz]
    exact hpsd z
  have hsqrt_eq : softmaxFisherSqrt p = U * S * Uᵀ := rfl
  have hsym_sqrt : (softmaxFisherSqrt p)ᵀ = softmaxFisherSqrt p := by
    rw [hsqrt_eq, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.diagonal_transpose]
    simp only [Matrix.mul_assoc]
    rfl
  refine ⟨hsym_sqrt, ?_⟩
  rw [hsym_sqrt, hsqrt_eq, conj_orthogonal_mul hUTU]
  have hSS : S * S = Matrix.diagonal d := by
    dsimp only [S]
    rw [Matrix.diagonal_mul_diagonal]
    congr 1; ext i
    exact Real.mul_self_sqrt (hd_nn i)
  rw [hSS, ← hH]

/-- **Proposition 2.3 Companion (`proposition_2_3_softmax_fisher_Jx_bound`)**:
First-principles derivation of `‖A_x‖₂ ≤ (1 / √2) ‖J_x‖₂` and the resulting EoS Gauss–Newton
Cross-Hessian bounds directly in terms of `J_x` (eliminating external `opAx`):
when `H_sqrtᵀ * H_sqrt = softmaxHessian p` for a softmax probability vector `p` (`p ≥ 0`,
`∑ p = 1`) and `A_x = H_sqrt * J_x` with `‖J_x w‖₂ ≤ opJx * ‖w‖₂`:
1. `‖H_sqrt v‖₂² ≤ (1 / 2) ‖v‖₂²` for all `v ∈ ℝ^c`;
2. `‖A_x w‖₂² ≤ ((1 / √2) * opJx)² ‖w‖₂²` and `‖A_x‖_F² ≤ (1 / 2) ‖J_x‖_F²`;
3. Under `A_θᵀ A_θ ⪯ (2 / η) I` (`η > 0`), `(√(2 / η)) * (1 / √2) = 1 / √η`, giving
   `|uᵀ (A_θᵀ A_x) w| ≤ (1 / √η) * opJx`, `‖A_θᵀ A_x‖_F² ≤ (1 / η) * ‖J_x‖_F²`, and the
   implied input-Jacobian growth bound `√η * (σ₁ - opR) ≤ opJx`. -/
theorem proposition_2_3_softmax_fisher_Jx_bound
    {c p d : ℕ}
    (prob : Fin c → ℝ) (hprob_nn : ∀ k : Fin c, 0 ≤ prob k) (hprob_sum : ∑ k : Fin c, prob k = 1)
    (H_sqrt : Matrix (Fin c) (Fin c) ℝ)
    (hH_sqrt : H_sqrtᵀ * H_sqrt = softmaxHessian prob)
    (A_θ : Matrix (Fin c) (Fin p) ℝ)
    (J_x : Matrix (Fin c) (Fin d) ℝ)
    (R_θx : Matrix (Fin p) (Fin d) ℝ)
    {η opJx opR : ℝ} (hη : 0 < η) (hopJx : 0 ≤ opJx)
    (hEoS : ∀ u : Fin p → ℝ, u ⬝ᵥ ((A_θᵀ * A_θ) *ᵥ u) ≤ (2 / η) * (u ⬝ᵥ u))
    (hJx : ∀ w : Fin d → ℝ, (J_x *ᵥ w) ⬝ᵥ (J_x *ᵥ w) ≤ opJx ^ 2 * (w ⬝ᵥ w))
    (hR : ∀ (u : Fin p → ℝ) (w : Fin d → ℝ),
      u ⬝ᵥ u = 1 → w ⬝ᵥ w = 1 → |u ⬝ᵥ (R_θx *ᵥ w)| ≤ opR) :
    let A_x : Matrix (Fin c) (Fin d) ℝ := H_sqrt * J_x
    (∀ v : Fin c → ℝ, (H_sqrt *ᵥ v) ⬝ᵥ (H_sqrt *ᵥ v) ≤ (1 / 2 : ℝ) * (v ⬝ᵥ v)) ∧
    ((∀ w : Fin d → ℝ,
        (A_x *ᵥ w) ⬝ᵥ (A_x *ᵥ w) ≤ ((1 / Real.sqrt 2) * opJx) ^ 2 * (w ⬝ᵥ w)) ∧
      frobNormSq A_x ≤ (1 / 2 : ℝ) * frobNormSq J_x) ∧
    (∀ (u : Fin p → ℝ) (w : Fin d → ℝ), u ⬝ᵥ u = 1 → w ⬝ᵥ w = 1 →
      |u ⬝ᵥ ((A_θᵀ * A_x) *ᵥ w)| ≤ (Real.sqrt η)⁻¹ * opJx ∧
      |u ⬝ᵥ ((A_θᵀ * A_x + R_θx) *ᵥ w)| ≤ (Real.sqrt η)⁻¹ * opJx + opR) ∧
    (frobNormSq (A_θᵀ * A_x) ≤ η⁻¹ * frobNormSq J_x ∧
      Real.sqrt (frobNormSq (A_θᵀ * A_x)) ≤ (Real.sqrt η)⁻¹ * Real.sqrt (frobNormSq J_x)) ∧
    (∀ {σ₁ : ℝ} (u₁ : Fin p → ℝ) (w₁ : Fin d → ℝ),
      u₁ ⬝ᵥ u₁ = 1 → w₁ ⬝ᵥ w₁ = 1 →
      σ₁ ≤ |u₁ ⬝ᵥ ((A_θᵀ * A_x + R_θx) *ᵥ w₁)| →
      Real.sqrt η * (σ₁ - opR) ≤ opJx ∧
      ∀ {opJx₀ opR₀ : ℝ}, (Real.sqrt η)⁻¹ * opJx₀ + opR₀ < σ₁ →
        opJx₀ < opJx ∨ opR₀ < opR) := by
  intro A_x
  have hhalf := (softmaxHessian_quad_bounds prob hprob_nn hprob_sum).2.2.2
  have hH_op : ∀ v : Fin c → ℝ, (H_sqrt *ᵥ v) ⬝ᵥ (H_sqrt *ᵥ v) ≤ (1 / 2 : ℝ) * (v ⬝ᵥ v) := by
    intro v
    have heq : (H_sqrt *ᵥ v) ⬝ᵥ (H_sqrt *ᵥ v) = v ⬝ᵥ (softmaxHessian prob *ᵥ v) := by
      calc (H_sqrt *ᵥ v) ⬝ᵥ (H_sqrt *ᵥ v)
          = (v ᵥ* H_sqrtᵀ) ⬝ᵥ (H_sqrt *ᵥ v) := by
              rw [← mulVec_transpose, Matrix.transpose_transpose]
        _ = v ⬝ᵥ (H_sqrtᵀ *ᵥ (H_sqrt *ᵥ v)) := (dotProduct_mulVec v H_sqrtᵀ (H_sqrt *ᵥ v)).symm
        _ = v ⬝ᵥ ((H_sqrtᵀ * H_sqrt) *ᵥ v) := by rw [mulVec_mulVec]
        _ = v ⬝ᵥ (softmaxHessian prob *ᵥ v) := by rw [hH_sqrt]
    rw [heq]
    exact hhalf v
  have hopAx_nn : 0 ≤ (1 / Real.sqrt 2) * opJx := by positivity
  have hsq2 : ((1 / Real.sqrt 2) * opJx) ^ 2 = (1 / 2 : ℝ) * opJx ^ 2 := by
    rw [mul_pow, div_pow, one_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have hAx_op : ∀ w : Fin d → ℝ,
      (A_x *ᵥ w) ⬝ᵥ (A_x *ᵥ w) ≤ ((1 / Real.sqrt 2) * opJx) ^ 2 * (w ⬝ᵥ w) := by
    intro w
    dsimp only [A_x]
    rw [← mulVec_mulVec]
    calc (H_sqrt *ᵥ (J_x *ᵥ w)) ⬝ᵥ (H_sqrt *ᵥ (J_x *ᵥ w))
        ≤ (1 / 2 : ℝ) * ((J_x *ᵥ w) ⬝ᵥ (J_x *ᵥ w)) := hH_op (J_x *ᵥ w)
      _ ≤ (1 / 2 : ℝ) * (opJx ^ 2 * (w ⬝ᵥ w)) :=
          mul_le_mul_of_nonneg_left (hJx w) (by norm_num)
      _ = ((1 / Real.sqrt 2) * opJx) ^ 2 * (w ⬝ᵥ w) := by rw [hsq2]; ring
  have hAx_frob : frobNormSq A_x ≤ (1 / 2 : ℝ) * frobNormSq J_x := by
    unfold frobNormSq
    rw [Finset.sum_comm]
    calc ∑ j : Fin d, ∑ k : Fin c, A_x k j ^ 2
        ≤ ∑ j : Fin d, (1 / 2 : ℝ) * ∑ k : Fin c, J_x k j ^ 2 := by
          refine Finset.sum_le_sum fun j _ => ?_
          let y : Fin c → ℝ := fun k => J_x k j
          have hlhs : ∑ k : Fin c, A_x k j ^ 2 = (H_sqrt *ᵥ y) ⬝ᵥ (H_sqrt *ᵥ y) := by
            unfold dotProduct
            refine Finset.sum_congr rfl fun k _ => ?_
            have hcol : A_x k j = (H_sqrt *ᵥ y) k := by
              simp only [A_x, Matrix.mul_apply, mulVec, dotProduct, y]
            rw [hcol, sq]
          have hrhs : ∑ k : Fin c, J_x k j ^ 2 = y ⬝ᵥ y := by
            unfold dotProduct
            refine Finset.sum_congr rfl fun k _ => by simp only [y, sq]
          rw [hlhs, hrhs]
          exact hH_op y
      _ = (1 / 2 : ℝ) * ∑ j : Fin d, ∑ k : Fin c, J_x k j ^ 2 := (Finset.mul_sum _ _ _).symm
      _ = (1 / 2 : ℝ) * ∑ k : Fin c, ∑ j : Fin d, J_x k j ^ 2 := by rw [Finset.sum_comm]
  obtain ⟨hspec0, ⟨hfrob_sq0, _⟩, hgrow0⟩ :=
    proposition_2_3_gauss_newton_upper_bound_and_Jx_growth
      A_θ A_x R_θx hη hopAx_nn hEoS hAx_op hR
  have hsqrt_cancel : Real.sqrt (2 / η) * ((1 / Real.sqrt 2) * opJx) =
      (Real.sqrt η)⁻¹ * opJx := by
    have hsqrt2_ne : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 2)).ne'
    rw [Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 2)]
    field_simp [hsqrt2_ne, (Real.sqrt_pos.mpr hη).ne']
  have hspec : ∀ (u : Fin p → ℝ) (w : Fin d → ℝ), u ⬝ᵥ u = 1 → w ⬝ᵥ w = 1 →
      |u ⬝ᵥ ((A_θᵀ * A_x) *ᵥ w)| ≤ (Real.sqrt η)⁻¹ * opJx ∧
      |u ⬝ᵥ ((A_θᵀ * A_x + R_θx) *ᵥ w)| ≤ (Real.sqrt η)⁻¹ * opJx + opR := by
    intro u w hu hw
    obtain ⟨h1, h2⟩ := hspec0 u w hu hw
    rw [hsqrt_cancel] at h1 h2
    exact ⟨h1, h2⟩
  have hfrob_sq : frobNormSq (A_θᵀ * A_x) ≤ η⁻¹ * frobNormSq J_x := by
    calc frobNormSq (A_θᵀ * A_x)
        ≤ (2 / η) * frobNormSq A_x := hfrob_sq0
      _ ≤ (2 / η) * ((1 / 2 : ℝ) * frobNormSq J_x) :=
          mul_le_mul_of_nonneg_left hAx_frob (div_pos (by norm_num) hη).le
      _ = η⁻¹ * frobNormSq J_x := by field_simp [hη.ne']
  have hfrob : Real.sqrt (frobNormSq (A_θᵀ * A_x)) ≤
      (Real.sqrt η)⁻¹ * Real.sqrt (frobNormSq J_x) := by
    calc Real.sqrt (frobNormSq (A_θᵀ * A_x))
        ≤ Real.sqrt (η⁻¹ * frobNormSq J_x) := Real.sqrt_le_sqrt hfrob_sq
      _ = (Real.sqrt η)⁻¹ * Real.sqrt (frobNormSq J_x) := by
          rw [Real.sqrt_mul (inv_nonneg.mpr hη.le), Real.sqrt_inv]
  refine ⟨hH_op, ⟨hAx_op, hAx_frob⟩, hspec, ⟨hfrob_sq, hfrob⟩, ?_⟩
  intro σ₁ u₁ w₁ hu₁ hw₁ hσ₁
  have htot := (hspec u₁ w₁ hu₁ hw₁).2
  have hbound : σ₁ ≤ (Real.sqrt η)⁻¹ * opJx + opR := hσ₁.trans htot
  have hsqrtη_pos : 0 < Real.sqrt η := Real.sqrt_pos.mpr hη
  have hlow : Real.sqrt η * (σ₁ - opR) ≤ opJx := by
    have h1 : σ₁ - opR ≤ (Real.sqrt η)⁻¹ * opJx := by linarith
    have hmul := mul_le_mul_of_nonneg_left h1 hsqrtη_pos.le
    rwa [← mul_assoc, mul_inv_cancel₀ hsqrtη_pos.ne', one_mul] at hmul
  refine ⟨hlow, ?_⟩
  intro opJx₀ opR₀ hgrow
  by_contra hnot
  push Not at hnot
  rcases hnot with ⟨hJx_le, hR_le⟩
  have hmul : (Real.sqrt η)⁻¹ * opJx ≤ (Real.sqrt η)⁻¹ * opJx₀ :=
    mul_le_mul_of_nonneg_left hJx_le (inv_nonneg.mpr hsqrtη_pos.le)
  linarith

end
end

end Paper.Ch2
