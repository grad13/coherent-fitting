module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.InnerProductSpace.Projection.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

/-! # Paper.Vanilla.Primitives — Minimal Shared Primitives Across Chapters 1–6 (Mathlib-only) -/

namespace Paper.Vanilla

open Matrix
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

def relu (x : ℝ) : ℝ := max x 0

def frobNormSq {p q : ℕ} (A : Matrix (Fin p) (Fin q) ℝ) : ℝ :=
  ∑ i : Fin p, ∑ j : Fin q, A i j ^ 2

def expect {n : ℕ} (p : Fin n → ℝ) (f : Fin n → ℝ) : ℝ := ∑ i : Fin n, p i * f i

def vecMean {n P : ℕ} (p : Fin n → ℝ) (g : Fin n → EuclideanSpace ℝ (Fin P)) :
    EuclideanSpace ℝ (Fin P) := ∑ i : Fin n, p i • g i

def vecVar {n P : ℕ} (p : Fin n → ℝ) (g : Fin n → EuclideanSpace ℝ (Fin P)) : ℝ :=
  ∑ i : Fin n, p i * ‖g i - vecMean p g‖ ^ 2

lemma euclid_normSq_eq_sum_sq {P : ℕ} (u : EuclideanSpace ℝ (Fin P)) :
    ‖u‖ ^ 2 = ∑ r : Fin P, u r ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
  refine Finset.sum_congr rfl fun r _ => ?_
  change u r * u r = u r ^ 2; exact (sq (u r)).symm

lemma vecMean_coord {n P : ℕ} (p : Fin n → ℝ)
    (g : Fin n → EuclideanSpace ℝ (Fin P)) (r : Fin P) :
    vecMean p g r = expect p (fun i => g i r) := by
  unfold vecMean expect; simp [Finset.sum_apply]

lemma vecVar_eq_sum_coord {n P : ℕ} (p : Fin n → ℝ)
    (g : Fin n → EuclideanSpace ℝ (Fin P)) :
    vecVar p g = ∑ r : Fin P, ∑ i : Fin n, p i * (g i r - expect p (fun k => g k r)) ^ 2 := by
  unfold vecVar
  have hpt : ∀ i : Fin n, p i * ‖g i - vecMean p g‖ ^ 2 =
      ∑ r : Fin P, p i * (g i r - expect p (fun k => g k r)) ^ 2 := fun i => by
    rw [euclid_normSq_eq_sum_sq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    change p i * (g i r - vecMean p g r) ^ 2 = _; rw [vecMean_coord]
  simp_rw [hpt]; exact Finset.sum_comm

lemma norm_sum_sq_of_orthogonal {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    {m : ℕ} (a : Fin m → F) (horth : ∀ r s : Fin m, r ≠ s → inner ℝ (a r) (a s) = 0) :
    ‖∑ r : Fin m, a r‖ ^ 2 = ∑ r : Fin m, ‖a r‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [inner_sum, Finset.sum_eq_single r]
  · exact real_inner_self_eq_norm_sq (a r)
  · intro s _ hsr; exact horth r s hsr.symm
  · intro hr; exact absurd (Finset.mem_univ r) hr

lemma poincare_cross_hessian {n P d : ℕ}
    (p : Fin n → ℝ) {lam1 : ℝ} (hlam1 : 0 < lam1)
    (g : Fin n → EuclideanSpace ℝ (Fin P)) (M : Fin n → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc : ∀ r : Fin P,
      lam1 * (∑ i : Fin n, p i * (g i r - expect p (fun k => g k r)) ^ 2) ≤
        expect p (fun i => ∑ j : Fin d, M i r j ^ 2)) :
    vecVar p g ≤ lam1⁻¹ * expect p (fun i => frobNormSq (M i)) := by
  have hfrob : expect p (fun i => frobNormSq (M i)) =
      ∑ r : Fin P, expect p (fun i => ∑ j : Fin d, M i r j ^ 2) := by
    unfold expect frobNormSq; simp_rw [Finset.mul_sum]; exact Finset.sum_comm
  have hmul : lam1 * vecVar p g ≤ expect p (fun i => frobNormSq (M i)) := by
    rw [vecVar_eq_sum_coord, hfrob, Finset.mul_sum]
    exact Finset.sum_le_sum fun r _ => hpoinc r
  rw [inv_mul_eq_div, le_div_iff₀ hlam1]; linarith

lemma poincare_cross_hessian_double_suppression
    {n m P d : ℕ} {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (p : Fin n → ℝ) {lam1 : ℝ} (hlam1 : 0 < lam1)
    (g : Fin n → EuclideanSpace ℝ (Fin P)) (M : Fin n → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc : ∀ r : Fin P,
      lam1 * (∑ i : Fin n, p i * (g i r - expect p (fun k => g k r)) ^ 2) ≤
        expect p (fun i => ∑ j : Fin d, M i r j ^ 2))
    (hm : 0 < m) (a : Fin m → F)
    (horth_a : ∀ r s : Fin m, r ≠ s → inner ℝ (a r) (a s) = 0)
    (hvar_a : (m : ℝ)⁻¹ * (∑ r : Fin m, ‖a r‖ ^ 2) ≤ vecVar p g) :
    vecVar p g ≤ lam1⁻¹ * expect p (fun i => frobNormSq (M i)) ∧
    ‖(m : ℝ)⁻¹ • ∑ r : Fin m, a r‖ ^ 2 ≤
      (lam1 * (m : ℝ))⁻¹ * expect p (fun i => frobNormSq (M i)) ∧
    ‖(m : ℝ)⁻¹ • ∑ r : Fin m, a r‖ ≤
      (Real.sqrt lam1 * Real.sqrt (m : ℝ))⁻¹ *
        Real.sqrt (expect p (fun i => frobNormSq (M i))) := by
  have hvar_le := poincare_cross_hessian p hlam1 g M hpoinc
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have havg_sq : ‖(m : ℝ)⁻¹ • ∑ r : Fin m, a r‖ ^ 2 =
      (m : ℝ)⁻¹ * ((m : ℝ)⁻¹ * ∑ r : Fin m, ‖a r‖ ^ 2) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hm_pos.le), mul_pow,
      norm_sum_sq_of_orthogonal a horth_a]; ring
  have hsq : ‖(m : ℝ)⁻¹ • ∑ r : Fin m, a r‖ ^ 2 ≤
      (lam1 * (m : ℝ))⁻¹ * expect p (fun i => frobNormSq (M i)) := by
    rw [havg_sq]
    calc (m : ℝ)⁻¹ * ((m : ℝ)⁻¹ * ∑ r : Fin m, ‖a r‖ ^ 2)
        ≤ (m : ℝ)⁻¹ * vecVar p g := mul_le_mul_of_nonneg_left hvar_a (inv_nonneg.mpr hm_pos.le)
      _ ≤ (m : ℝ)⁻¹ * (lam1⁻¹ * expect p (fun i => frobNormSq (M i))) :=
          mul_le_mul_of_nonneg_left hvar_le (inv_nonneg.mpr hm_pos.le)
      _ = (lam1 * (m : ℝ))⁻¹ * expect p (fun i => frobNormSq (M i)) := by
          rw [_root_.mul_inv_rev]; ring
  have hnorm := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_mul (inv_nonneg.mpr (mul_pos hlam1 hm_pos).le),
    Real.sqrt_inv, Real.sqrt_mul hlam1.le] at hnorm
  exact ⟨hvar_le, hsq, hnorm⟩

def coarseGrad {K m_k P : ℕ} (g : Fin K × Fin m_k → EuclideanSpace ℝ (Fin P)) :
    Fin K × Fin m_k → EuclideanSpace ℝ (Fin P) := fun p => (m_k : ℝ)⁻¹ • ∑ s : Fin m_k, g (p.1, s)

def fineGrad {K m_k P : ℕ} (g : Fin K × Fin m_k → EuclideanSpace ℝ (Fin P)) :
    Fin K × Fin m_k → EuclideanSpace ℝ (Fin P) := fun p => g p - coarseGrad g p

lemma sum_fineGrad_eq_zero {K m_k P : ℕ} (hm : 0 < m_k)
    (g : Fin K × Fin m_k → EuclideanSpace ℝ (Fin P)) (b : Fin K) :
    ∑ r : Fin m_k, fineGrad g (b, r) = 0 := by
  have hm_ne : (m_k : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm).ne'
  unfold fineGrad coarseGrad; dsimp only
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, mul_inv_cancel₀ hm_ne, one_smul, sub_self]

lemma coarse_fine_orthogonal {K m_k P : ℕ} (hm : 0 < m_k)
    (g : Fin K × Fin m_k → EuclideanSpace ℝ (Fin P)) :
    (∀ p, g p = coarseGrad g p + fineGrad g p) ∧
      (∑ p : Fin K × Fin m_k, inner ℝ (coarseGrad g p) (fineGrad g p)) = 0 ∧
      (∑ p : Fin K × Fin m_k, ‖g p‖ ^ 2) =
        (∑ p : Fin K × Fin m_k, ‖coarseGrad g p‖ ^ 2) +
          (∑ p : Fin K × Fin m_k, ‖fineGrad g p‖ ^ 2) := by
  have hsplit : ∀ p, g p = coarseGrad g p + fineGrad g p := fun p => by unfold fineGrad; abel
  have horth : (∑ p : Fin K × Fin m_k, inner ℝ (coarseGrad g p) (fineGrad g p)) = 0 := by
    rw [Fintype.sum_prod_type]
    refine Finset.sum_eq_zero fun b _ => ?_
    let μ : EuclideanSpace ℝ (Fin P) := (m_k : ℝ)⁻¹ • ∑ s : Fin m_k, g (b, s)
    have hinner : ∑ r : Fin m_k, inner ℝ (coarseGrad g (b, r)) (fineGrad g (b, r)) =
        inner ℝ μ (∑ r : Fin m_k, fineGrad g (b, r)) := by rw [inner_sum]; rfl
    rw [hinner, sum_fineGrad_eq_zero hm g b, inner_zero_right]
  have hpyth : (∑ p : Fin K × Fin m_k, ‖g p‖ ^ 2) =
      (∑ p : Fin K × Fin m_k, ‖coarseGrad g p‖ ^ 2) +
        (∑ p : Fin K × Fin m_k, ‖fineGrad g p‖ ^ 2) := by
    have hpt : ∀ p, ‖g p‖ ^ 2 = ‖coarseGrad g p‖ ^ 2 +
        2 * inner ℝ (coarseGrad g p) (fineGrad g p) + ‖fineGrad g p‖ ^ 2 := fun p => by
      conv_lhs => rw [hsplit p, norm_add_sq_real]
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]; rw [horth, mul_zero, add_zero]
  exact ⟨hsplit, horth, hpyth⟩

def sgdStep {V : Type*} [AddCommGroup V] [Module ℝ V] (g : V → V) (η : ℝ) (θ : V) : V := θ - η • g θ
def sgdComm {V : Type*} [AddCommGroup V] [Module ℝ V] (g₁ g₂ : V → V) (η : ℝ) (θ : V) : V :=
  sgdStep g₂ η (sgdStep g₁ η θ) - sgdStep g₁ η (sgdStep g₂ η θ)
def staleErr {V : Type*} [AddCommGroup V] (g : V → V) (θ_stale θ_curr : V) : V := g θ_stale - g θ_curr
def asyncTraj {V : Type*} [AddCommGroup V] [Module ℝ V]
    (g : ℕ → V → V) (η : ℕ → ℝ) (s : ℕ → ℕ) (θ₀ : V) : ℕ → V
  | 0 => θ₀
  | t + 1 => asyncTraj g η s θ₀ t - η t • g t (asyncTraj g η s θ₀ (min (s t) t))

lemma subspace_pythagoras {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] (U : Submodule ℝ E) (v : E) :
    ‖v‖ ^ 2 = ‖U.starProjection v‖ ^ 2 + ‖v - U.starProjection v‖ ^ 2 := by
  have horth1 := U.starProjection_inner_eq_zero v (U.starProjection v) (U.starProjection_apply_mem v)
  have horth2 : inner ℝ (U.starProjection v) (v - U.starProjection v) = 0 := by
    rwa [real_inner_comm] at horth1
  conv_lhs => rw [show v = U.starProjection v + (v - U.starProjection v) by abel]
  rw [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
    horth1, horth2, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]; ring

def bandProj {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (k : Fin (K + 1)) (v : E) : E :=
  Fin.cases ((U 0).starProjection v)
    (fun j => (U j.succ).starProjection v - (U j.castSucc).starProjection v) k

lemma bandProj_sum_eq_last {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (v : E) :
    ∑ k : Fin (K + 1), bandProj U k v = (U (Fin.last K)).starProjection v := by
  induction K with
  | zero => simp [bandProj]
  | succ K ih =>
    rw [Fin.sum_univ_castSucc]
    have hcast : ∑ i : Fin (K + 1), bandProj U i.castSucc v =
        ∑ i : Fin (K + 1), bandProj (fun j => U j.castSucc) i v :=
      Finset.sum_congr rfl fun i _ => by cases i using Fin.cases <;> rfl
    rw [hcast, ih (fun j => U j.castSucc)]
    change (U (Fin.last K).castSucc).starProjection v +
      ((U (Fin.last K).succ).starProjection v - (U (Fin.last K).castSucc).starProjection v) = _; abel

lemma bandProj_mem {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E)
    (hmono : Monotone U) (k : Fin (K + 1)) (v : E) : bandProj U k v ∈ U k := by
  cases k using Fin.cases with
  | zero => exact (U 0).starProjection_apply_mem v
  | succ j =>
    have hle : j.castSucc ≤ j.succ := by change j.val ≤ j.val + 1; omega
    exact (U j.succ).sub_mem ((U j.succ).starProjection_apply_mem v)
      (hmono hle ((U j.castSucc).starProjection_apply_mem v))

def stratumSubmodule {ι V : Type*} [AddCommGroup V] [Module ℝ V] (π : Setoid ι) :
    Submodule ℝ (ι → V) where
  carrier := {θ | ∀ i j, π.r i j → θ i = θ j}
  zero_mem' _ _ _ := rfl
  add_mem' ha hb i j hij := by simp [ha i j hij, hb i j hij]
  smul_mem' _ _ ha i j hij := by simp [ha i j hij]

def crossingTime (M₀ η g : ℝ) : ℕ := Nat.ceil (M₀ / (η * g))

end
end
end Paper.Vanilla
