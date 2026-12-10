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
public import Paper.Math.Poincare.WittenAndKron
import Mathlib.Tactic

/-!
# Chapter 4.3 — Positive-Definite Matrix Invertibility & Stochastic Intra-Valley Bounds (Section 4)
-/

namespace Paper.Ch4

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 4: First-Principles Upgrades — Positive-Definite Matrix Invertibility, Stochastic Intra-Block Double Suppression, and Unified `d`-Dimensional Continuum Box Poincaré–Cross-Hessian Theorem -/

/-- **Positive-Definite Matrix Invertibility (`posDef_isUnit_and_mul_inv`)**:
Every real symmetric strictly positive-definite matrix `L_II : Matrix (Fin m) (Fin m) ℝ`
(`L_IIᵀ = L_II`, `∀ v ≠ 0, 0 < v ⬝ᵥ (L_II *ᵥ v)`) is invertible (`IsUnit L_II`) and its
nonsingular inverse `L_II⁻¹` satisfies `L_II * L_II⁻¹ = 1`, `L_II⁻¹ * L_II = 1`, and
`(L_II⁻¹)ᵀ = L_II⁻¹`. -/
theorem posDef_isUnit_and_mul_inv {m : ℕ}
    (L_II : Matrix (Fin m) (Fin m) ℝ)
    (hL_II_sym : L_IIᵀ = L_II)
    (hL_II_pos : ∀ v : Fin m → ℝ, v ≠ 0 → 0 < v ⬝ᵥ (L_II *ᵥ v)) :
    IsUnit L_II ∧ L_II * L_II⁻¹ = 1 ∧ L_II⁻¹ * L_II = 1 ∧ (L_II⁻¹)ᵀ = L_II⁻¹ := by
  let Ep := EuclideanSpace ℝ (Fin m)
  let toEp : (Fin m → ℝ) →ₗ[ℝ] Ep := (WithLp.linearEquiv 2 ℝ (Fin m → ℝ)).symm.toLinearMap
  let ofEp : Ep →ₗ[ℝ] (Fin m → ℝ) := (WithLp.linearEquiv 2 ℝ (Fin m → ℝ)).toLinearMap
  let T : Ep →ₗ[ℝ] Ep :=
    { toFun := fun u => toEp (L_II *ᵥ ofEp u)
      map_add' := fun u₁ u₂ => by simp [mulVec_add]
      map_smul' := fun c u => by simp [mulVec_smul] }
  let R : Submodule ℝ Ep := LinearMap.range T
  have hinner_eq : ∀ p q : Ep, inner ℝ p q = ofEp p ⬝ᵥ ofEp q := fun p q => by
    rw [PiLp.inner_apply]
    unfold dotProduct
    refine Finset.sum_congr rfl fun i _ => mul_comm _ _
  have hsurj : ∀ y_vec : Fin m → ℝ, ∃ w : Fin m → ℝ, L_II *ᵥ w = y_vec := by
    intro y_vec
    let y : Ep := toEp y_vec
    let r : Ep := y - R.starProjection y
    have hTr_orth : inner ℝ (T r) r = 0 := by
      have h1 := R.starProjection_inner_eq_zero y (T r) ⟨r, rfl⟩
      rwa [real_inner_comm] at h1
    have hr_vec0 : ofEp r = 0 := by
      by_contra hne
      have hpos := hL_II_pos (ofEp r) hne
      have h0 : ofEp r ⬝ᵥ (L_II *ᵥ ofEp r) = 0 := by
        have h1 : inner ℝ (T r) r = (L_II *ᵥ ofEp r) ⬝ᵥ ofEp r := hinner_eq (T r) r
        rw [dotProduct_comm] at h1
        exact h1.symm.trans hTr_orth
      linarith
    have hr0 : r = 0 := by
      ext i
      exact congrFun hr_vec0 i
    have hy_mem : y ∈ R := by
      have hy_eq : y = R.starProjection y := sub_eq_zero.mp hr0
      rw [hy_eq]
      exact R.starProjection_apply_mem y
    obtain ⟨w, hw⟩ := hy_mem
    exact ⟨ofEp w, congrArg ofEp hw⟩
  let B : Matrix (Fin m) (Fin m) ℝ :=
    Matrix.of fun k j => Classical.choose (hsurj (Pi.single j 1)) k
  have hLB : L_II * B = 1 := by
    ext i j
    have hj := Classical.choose_spec (hsurj (Pi.single j 1))
    have hcol : (L_II * B) i j = (L_II *ᵥ Classical.choose (hsurj (Pi.single j 1))) i := by
      simp [B, Matrix.mul_apply, mulVec, dotProduct]
    rw [hcol, hj]
    simp [Matrix.one_apply, Pi.single_apply]
  have hdet_mul : L_II.det * B.det = 1 := by
    have hd := congrArg Matrix.det hLB
    rwa [Matrix.det_mul, Matrix.det_one] at hd
  have hdet_ne : L_II.det ≠ 0 := by
    intro h0
    rw [h0, zero_mul] at hdet_mul
    exact zero_ne_one hdet_mul
  have hdet : IsUnit L_II.det := IsUnit.mk0 L_II.det hdet_ne
  have hunit : IsUnit L_II := (Matrix.isUnit_iff_isUnit_det L_II).mpr hdet
  have hmul1 : L_II * L_II⁻¹ = 1 := Matrix.mul_nonsing_inv L_II hdet
  have hmul2 : L_II⁻¹ * L_II = 1 := Matrix.nonsing_inv_mul L_II hdet
  have hinv_sym : (L_II⁻¹)ᵀ = L_II⁻¹ := by
    calc (L_II⁻¹)ᵀ
        = (L_II⁻¹)ᵀ * (L_II * L_II⁻¹) := by rw [hmul1, Matrix.mul_one]
      _ = ((L_II⁻¹)ᵀ * L_IIᵀ) * L_II⁻¹ := by rw [hL_II_sym, Matrix.mul_assoc]
      _ = (L_II * L_II⁻¹)ᵀ * L_II⁻¹ := by rw [← Matrix.transpose_mul]
      _ = L_II⁻¹ := by rw [hmul1, Matrix.transpose_one, Matrix.one_mul]
  exact ⟨hunit, hmul1, hmul2, hinv_sym⟩

/-- Product probability weight `∏_{r=1}^{m_k} p_b(ω_r)` on the intra-block mini-batch sample space
`Ω = Fin m_k → Fin n_b`. -/
def blockMinibatchProb {n_b : ℕ} (p_b : Fin n_b → ℝ) (m_k : ℕ)
    (ω : Fin m_k → Fin n_b) : ℝ :=
  ∏ r : Fin m_k, p_b (ω r)

/-- Averaged centered intra-block fine gradient fluctuation
`(1 / m_k) ∑_{r=1}^{m_k} (g_b(ω_r) - E_{p_b}[g_b])` for draw `ω : Fin m_k → Fin n_b`. -/
def blockFineFluctuation {n_b m_k P : ℕ}
    (p_b : Fin n_b → ℝ) (g_b : Fin n_b → EuclideanSpace ℝ (Fin P))
    (ω : Fin m_k → Fin n_b) : EuclideanSpace ℝ (Fin P) :=
  (m_k : ℝ)⁻¹ • ∑ r : Fin m_k, (g_b (ω r) - vecMean p_b g_b)

/-- **Theorem 4.2 Upgrade (`theorem_4_2_posDef_stochastic_double_suppression`)**:
Eliminates both the external inverse matrix `L_II_inv` / `h_mul` assumption (deriving `L_II * L_II⁻¹ = 1`
from positive-definiteness of `L_II`) AND the deterministic pairwise-orthogonality assumption `horth_a`
(replacing deterministic `a : Fin m_k → F` with genuine finite-pool i.i.d. expectation over
`Ω = Fin m_k → Fin n_b`). -/
theorem theorem_4_2_posDef_stochastic_double_suppression
    {b m K m_k n_b P d : ℕ}
    (L_ΓΓ : Matrix (Fin b) (Fin b) ℝ)
    (L_ΓI : Matrix (Fin b) (Fin m) ℝ)
    (L_II : Matrix (Fin m) (Fin m) ℝ)
    (hL_II_sym : L_IIᵀ = L_II)
    (hL_II_pos : ∀ v : Fin m → ℝ, v ≠ 0 → 0 < v ⬝ᵥ (L_II *ᵥ v))
    (f_Γ : Fin b → ℝ) (δf_I : Fin m → ℝ)
    (hm_k : 0 < m_k) (g : Fin K × Fin m_k → EuclideanSpace ℝ (Fin P))
    (p_b : Fin n_b → ℝ) (hp_nn : ∀ i : Fin n_b, 0 ≤ p_b i) (hp_sum : ∑ i : Fin n_b, p_b i = 1)
    {lam_in : ℝ} (hlam_in : 0 < lam_in)
    (g_b : Fin n_b → EuclideanSpace ℝ (Fin P))
    (M_b : Fin n_b → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc_b : ∀ r : Fin P,
      lam_in * (∑ i : Fin n_b, p_b i * (g_b i r - expect p_b (fun k => g_b k r)) ^ 2) ≤
        expect p_b (fun i => ∑ j : Fin d, M_b i r j ^ 2)) :
    IsUnit L_II ∧
    L_II * L_II⁻¹ = 1 ∧
    blockDirichletEnergy L_ΓΓ L_ΓI L_II f_Γ (harmonicLift L_ΓI L_II⁻¹ f_Γ + δf_I) =
      f_Γ ⬝ᵥ (kronEffectiveLaplacian L_ΓΓ L_ΓI L_II⁻¹ *ᵥ f_Γ) +
        δf_I ⬝ᵥ (L_II *ᵥ δf_I) ∧
    (∀ q, g q = coarseGrad g q + fineGrad g q) ∧
    (∑ q : Fin K × Fin m_k, inner ℝ (coarseGrad g q) (fineGrad g q)) = 0 ∧
    (∑ q : Fin K × Fin m_k, ‖g q‖ ^ 2) =
      (∑ q : Fin K × Fin m_k, ‖coarseGrad g q‖ ^ 2) +
        (∑ q : Fin K × Fin m_k, ‖fineGrad g q‖ ^ 2) ∧
    ((∀ ω : Fin m_k → Fin n_b, 0 ≤ blockMinibatchProb p_b m_k ω) ∧
      ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω = 1) ∧
    (∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * ‖blockFineFluctuation p_b g_b ω‖ ^ 2 =
      (m_k : ℝ)⁻¹ * vecVar p_b g_b) ∧
    (∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * ‖blockFineFluctuation p_b g_b ω‖ ^ 2 ≤
      (lam_in * (m_k : ℝ))⁻¹ * expect p_b (fun i => frobNormSq (M_b i))) ∧
    (∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * ‖blockFineFluctuation p_b g_b ω‖ ≤
      (Real.sqrt lam_in * Real.sqrt (m_k : ℝ))⁻¹ *
        Real.sqrt (expect p_b (fun i => frobNormSq (M_b i)))) := by
  obtain ⟨hunit, hmul, _, _⟩ := posDef_isUnit_and_mul_inv L_II hL_II_sym hL_II_pos
  have hkron := kron_pythagorean_split L_ΓΓ L_ΓI L_II L_II⁻¹ hL_II_sym hmul f_Γ δf_I
  obtain ⟨hcf1, hcf2, hcf3⟩ := coarse_fine_orthogonal hm_k g
  have hm_pos : (0 : ℝ) < (m_k : ℝ) := Nat.cast_pos.mpr hm_k
  have hm_ne : (m_k : ℝ) ≠ 0 := hm_pos.ne'
  have hprob_nn : ∀ ω : Fin m_k → Fin n_b, 0 ≤ blockMinibatchProb p_b m_k ω := fun ω =>
    Finset.prod_nonneg fun r _ => hp_nn (ω r)
  have hprob_sum : ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω = 1 := by
    unfold blockMinibatchProb
    rw [← Fintype.prod_sum]
    simp [hp_sum]
  let ξ : Fin n_b → EuclideanSpace ℝ (Fin P) := fun i => g_b i - vecMean p_b g_b
  have hξ_zero : ∀ q : Fin P, ∑ i : Fin n_b, p_b i * ξ i q = 0 := by
    intro q
    have hpt : ∀ i : Fin n_b,
        p_b i * ξ i q = p_b i * g_b i q - p_b i * expect p_b (fun k => g_b k q) := by
      intro i
      change p_b i * (g_b i q - vecMean p_b g_b q) = _
      rw [vecMean_coord]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
    unfold expect; ring
  have hmarg : ∀ (r : Fin m_k) (φ : Fin n_b → ℝ),
      ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * φ (ω r) =
        ∑ i : Fin n_b, p_b i * φ i := by
    intro r φ
    let F : Fin m_k → Fin n_b → ℝ := fun k i => if k = r then p_b i * φ i else p_b i
    have hfac : ∀ ω : Fin m_k → Fin n_b,
        blockMinibatchProb p_b m_k ω * φ (ω r) = ∏ k : Fin m_k, F k (ω k) := by
      intro ω
      unfold blockMinibatchProb
      dsimp only [F]
      rw [← Finset.mul_prod_erase Finset.univ
        (fun k => if k = r then p_b (ω k) * φ (ω k) else p_b (ω k)) (Finset.mem_univ r)]
      have hrest : ∏ k ∈ Finset.univ.erase r,
          (if k = r then p_b (ω k) * φ (ω k) else p_b (ω k)) =
          ∏ k ∈ Finset.univ.erase r, p_b (ω k) := by
        refine Finset.prod_congr rfl fun k hk => ?_
        simp [(Finset.mem_erase.mp hk).1]
      rw [hrest]
      simp only [↓reduceIte]
      have hp_sp : (∏ k : Fin m_k, p_b (ω k)) =
          p_b (ω r) * ∏ k ∈ Finset.univ.erase r, p_b (ω k) := by
        rw [← Finset.mul_prod_erase Finset.univ (fun k => p_b (ω k)) (Finset.mem_univ r)]
      rw [hp_sp]; ring
    simp_rw [hfac]
    rw [← Fintype.prod_sum,
      ← Finset.mul_prod_erase Finset.univ (fun k => ∑ i : Fin n_b, F k i) (Finset.mem_univ r)]
    have hrest1 : ∏ k ∈ Finset.univ.erase r, (∑ i : Fin n_b, F k i) = 1 := by
      refine Finset.prod_eq_one fun k hk => ?_
      have hkr : k ≠ r := (Finset.mem_erase.mp hk).1
      simpa [F, hkr] using hp_sum
    rw [hrest1, mul_one]
    simp [F]
  have huncorr : ∀ r s : Fin m_k, r ≠ s →
      ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * inner ℝ (ξ (ω r)) (ξ (ω s)) = 0 := by
    intro r s hrs
    have hexp_in : ∀ ω : Fin m_k → Fin n_b,
        blockMinibatchProb p_b m_k ω * inner ℝ (ξ (ω r)) (ξ (ω s)) =
          ∑ q : Fin P, blockMinibatchProb p_b m_k ω * (ξ (ω r) q * ξ (ω s) q) := by
      intro ω
      rw [PiLp.inner_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      change blockMinibatchProb p_b m_k ω * (ξ (ω s) q * ξ (ω r) q) = _
      ring
    simp_rw [hexp_in]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun q _ => ?_
    let F : Fin m_k → Fin n_b → ℝ := fun k i =>
      if k = r then p_b i * ξ i q else if k = s then p_b i * ξ i q else p_b i
    have hfac : ∀ ω : Fin m_k → Fin n_b,
        blockMinibatchProb p_b m_k ω * (ξ (ω r) q * ξ (ω s) q) = ∏ k : Fin m_k, F k (ω k) := by
      intro ω
      unfold blockMinibatchProb
      dsimp only [F]
      rw [← Finset.mul_prod_erase Finset.univ (fun k =>
        if k = r then p_b (ω k) * ξ (ω k) q
        else if k = s then p_b (ω k) * ξ (ω k) q else p_b (ω k)) (Finset.mem_univ r)]
      have hs_mem : s ∈ Finset.univ.erase r := Finset.mem_erase.mpr ⟨hrs.symm, Finset.mem_univ s⟩
      rw [← Finset.mul_prod_erase (Finset.univ.erase r) _ hs_mem]
      have hrest : ∏ k ∈ (Finset.univ.erase r).erase s,
          (if k = r then p_b (ω k) * ξ (ω k) q
           else if k = s then p_b (ω k) * ξ (ω k) q else p_b (ω k)) =
          ∏ k ∈ (Finset.univ.erase r).erase s, p_b (ω k) := by
        refine Finset.prod_congr rfl fun k hk => ?_
        have hks : k ≠ s := (Finset.mem_erase.mp hk).1
        have hkr : k ≠ r := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
        simp [hkr, hks]
      rw [hrest]
      simp only [↓reduceIte, hrs.symm]
      have hp_sp : (∏ k : Fin m_k, p_b (ω k)) =
          p_b (ω r) * (p_b (ω s) * ∏ k ∈ (Finset.univ.erase r).erase s, p_b (ω k)) := by
        rw [← Finset.mul_prod_erase Finset.univ (fun k => p_b (ω k)) (Finset.mem_univ r),
          ← Finset.mul_prod_erase (Finset.univ.erase r) (fun k => p_b (ω k)) hs_mem]
      rw [hp_sp]; ring
    simp_rw [hfac]
    rw [← Fintype.prod_sum]
    refine Finset.prod_eq_zero (Finset.mem_univ r) ?_
    simpa [F] using hξ_zero q
  have hvar_id :
      ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * ‖blockFineFluctuation p_b g_b ω‖ ^ 2 =
        (m_k : ℝ)⁻¹ * vecVar p_b g_b := by
    have hpt : ∀ ω : Fin m_k → Fin n_b,
        blockMinibatchProb p_b m_k ω * ‖blockFineFluctuation p_b g_b ω‖ ^ 2 =
          ((m_k : ℝ)⁻¹) ^ 2 *
            ∑ r : Fin m_k, ∑ s : Fin m_k,
              blockMinibatchProb p_b m_k ω * inner ℝ (ξ (ω r)) (ξ (ω s)) := by
      intro ω
      unfold blockFineFluctuation
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hm_pos.le),
        mul_pow, ← real_inner_self_eq_norm_sq, sum_inner]
      have h1 : ∑ r : Fin m_k, inner ℝ (ξ (ω r)) (∑ s : Fin m_k, ξ (ω s)) =
          ∑ r : Fin m_k, ∑ s : Fin m_k, inner ℝ (ξ (ω r)) (ξ (ω s)) :=
        Finset.sum_congr rfl fun r _ => inner_sum _ _ _
      change blockMinibatchProb p_b m_k ω *
          (((m_k : ℝ)⁻¹) ^ 2 * ∑ r : Fin m_k, inner ℝ (ξ (ω r)) (∑ s : Fin m_k, ξ (ω s))) = _
      rw [h1]
      have h2 : blockMinibatchProb p_b m_k ω * (((m_k : ℝ)⁻¹) ^ 2 *
          ∑ r : Fin m_k, ∑ s : Fin m_k, inner ℝ (ξ (ω r)) (ξ (ω s))) =
          ((m_k : ℝ)⁻¹) ^ 2 * (blockMinibatchProb p_b m_k ω *
            ∑ r : Fin m_k, ∑ s : Fin m_k, inner ℝ (ξ (ω r)) (ξ (ω s))) := by ring
      rw [h2, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun r _ => Finset.mul_sum _ _ _
    simp_rw [hpt]
    rw [← Finset.mul_sum, Finset.sum_comm]
    have hdiag_sum :
        (∑ r : Fin m_k, ∑ ω : Fin m_k → Fin n_b, ∑ s : Fin m_k,
          blockMinibatchProb p_b m_k ω * inner ℝ (ξ (ω r)) (ξ (ω s))) =
        (m_k : ℝ) * vecVar p_b g_b := by
      have hper_r : ∀ r : Fin m_k,
          (∑ ω : Fin m_k → Fin n_b, ∑ s : Fin m_k,
            blockMinibatchProb p_b m_k ω * inner ℝ (ξ (ω r)) (ξ (ω s))) = vecVar p_b g_b := by
        intro r
        rw [Finset.sum_comm, Finset.sum_eq_single r]
        · simp_rw [real_inner_self_eq_norm_sq]
          exact hmarg r (fun i => ‖ξ i‖ ^ 2)
        · intro s _ hsr; exact huncorr r s hsr.symm
        · intro hr; exact absurd (Finset.mem_univ r) hr
      simp_rw [hper_r]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hdiag_sum]
    field_simp [hm_ne]
  have hpoinc_single : vecVar p_b g_b ≤ lam_in⁻¹ * expect p_b (fun i => frobNormSq (M_b i)) :=
    poincare_cross_hessian p_b hlam_in g_b M_b hpoinc_b
  have hvar_le :
      ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * ‖blockFineFluctuation p_b g_b ω‖ ^ 2 ≤
        (lam_in * (m_k : ℝ))⁻¹ * expect p_b (fun i => frobNormSq (M_b i)) := by
    rw [hvar_id]
    calc (m_k : ℝ)⁻¹ * vecVar p_b g_b
        ≤ (m_k : ℝ)⁻¹ * (lam_in⁻¹ * expect p_b (fun i => frobNormSq (M_b i))) :=
          mul_le_mul_of_nonneg_left hpoinc_single (inv_nonneg.mpr hm_pos.le)
      _ = (lam_in * (m_k : ℝ))⁻¹ * expect p_b (fun i => frobNormSq (M_b i)) := by
          rw [_root_.mul_inv_rev]; ring
  have hl1_le :
      ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * ‖blockFineFluctuation p_b g_b ω‖ ≤
        (Real.sqrt lam_in * Real.sqrt (m_k : ℝ))⁻¹ *
          Real.sqrt (expect p_b (fun i => frobNormSq (M_b i))) := by
    let X : (Fin m_k → Fin n_b) → ℝ := fun ω => ‖blockFineFluctuation p_b g_b ω‖
    have hsplit : ∀ ω : Fin m_k → Fin n_b,
        blockMinibatchProb p_b m_k ω * X ω =
          Real.sqrt (blockMinibatchProb p_b m_k ω) *
            (Real.sqrt (blockMinibatchProb p_b m_k ω) * X ω) := by
      intro ω
      rw [← mul_assoc, Real.mul_self_sqrt (hprob_nn ω)]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin m_k → Fin n_b))
      (fun ω => Real.sqrt (blockMinibatchProb p_b m_k ω))
      (fun ω => Real.sqrt (blockMinibatchProb p_b m_k ω) * X ω)
    have hsum1 : ∑ ω : Fin m_k → Fin n_b, (Real.sqrt (blockMinibatchProb p_b m_k ω)) ^ 2 = 1 := by
      rw [← hprob_sum]
      exact Finset.sum_congr rfl fun ω _ => Real.sq_sqrt (hprob_nn ω)
    have hsum2 : ∑ ω : Fin m_k → Fin n_b,
        (Real.sqrt (blockMinibatchProb p_b m_k ω) * X ω) ^ 2 =
        ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * (X ω) ^ 2 := by
      refine Finset.sum_congr rfl fun ω _ => ?_
      rw [mul_pow, Real.sq_sqrt (hprob_nn ω)]
    rw [hsum1, one_mul, hsum2] at hcs
    have hl1_sq : (∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * X ω) ^ 2 ≤
        (lam_in * (m_k : ℝ))⁻¹ * expect p_b (fun i => frobNormSq (M_b i)) := by
      have hlhs_eq : ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * X ω =
          ∑ ω : Fin m_k → Fin n_b,
            Real.sqrt (blockMinibatchProb p_b m_k ω) *
              (Real.sqrt (blockMinibatchProb p_b m_k ω) * X ω) :=
        Finset.sum_congr rfl fun ω _ => hsplit ω
      rw [hlhs_eq]
      exact hcs.trans hvar_le
    have hl1_nn : 0 ≤ ∑ ω : Fin m_k → Fin n_b, blockMinibatchProb p_b m_k ω * X ω :=
      Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_nn ω) (norm_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt hl1_sq
    rw [Real.sqrt_sq hl1_nn,
      Real.sqrt_mul (inv_nonneg.mpr (mul_pos hlam_in hm_pos).le),
      Real.sqrt_inv, Real.sqrt_mul hlam_in.le] at hsqrt
    exact hsqrt
  exact ⟨hunit, hmul, hkron, hcf1, hcf2, hcf3,
    ⟨hprob_nn, hprob_sum⟩, hvar_id, hvar_le, hl1_le⟩

end
end

end Paper.Ch4
