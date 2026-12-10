module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Paper.Math.Splitting.TubularClosure
import Mathlib.Tactic

/-!
# Chapter 5 (Core.4) — First-Principles Microscopic Discharges

Section 6 of Chapter 5: finite-pool stochastic mini-batch double suppression, near-zero
softmax Lipschitz discharge `hb_small`, and microscopic multi-unit normal-distance Grönwall.
-/

namespace Paper.Ch5

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 6: Microscopic Discharges of Macroscopic Hypotheses
    (Stochastic Finite-Pool Double Suppression, Near-Zero Softmax Lipschitz `hb_small`,
     and Microscopic Multi-Unit Normal-Distance Recursion) -/

/-- Uniform probability distribution `1 / n^m` on `m`-sample i.i.d. mini-batch draws
`Ω = Fin m → Fin n` from a finite `n`-point pool. -/
def finitePoolBatchProb (n m : ℕ) : (Fin m → Fin n) → ℝ :=
  fun _ => ((n : ℝ) ^ m)⁻¹

/-- **Stochastic Finite-Pool Mini-Batch Double Suppression
(`stochastic_finite_pool_minibatch_double_suppression`)**:
Discharges the deterministic pairwise orthogonality premise `horth_a` of
`theorem_5_1_kron_double_suppression_and_ce_margin_notch` on the finite product probability space
`Ω = Fin m → Fin n` (`prob ω = 1 / n^m`, holding even when batch size `m` exceeds ambient
dimension `P` or pool size `n`):
1. Any zero-sum `n`-point transverse residual pool `a_pool : Fin n → F` (`∑ u, a_pool u = 0`) is
   automatically pairwise orthogonal **in expectation** for all `i ≠ j` in `Fin m`;
2. The expected squared norm of the mini-batch average `(1 / m) • ∑ i, a_pool (ω i)` equals
   `(1 / m) * ((1 / n) * ∑ u, ‖a_pool u‖²)`;
3. Combining with the intra-valley Poincaré–Cross-Hessian inequality yields both `L²` and `L¹`
   stochastic double-suppression bounds:
   `E[‖Ā‖²] ≤ (λ_in * m)⁻¹ * E_pool[‖M_b‖_F²]` and
   `E[‖Ā‖] ≤ (√λ_in * √m)⁻¹ * √E_pool[‖M_b‖_F²]`. -/
theorem stochastic_finite_pool_minibatch_double_suppression
    {n m P d : ℕ} (hn : 0 < n) (hm : 0 < m)
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (a_pool : Fin n → F) (ha_zero : ∑ u : Fin n, a_pool u = 0)
    {lam_in : ℝ} (hlam_in : 0 < lam_in)
    (g_b : Fin n → EuclideanSpace ℝ (Fin P))
    (M_b : Fin n → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc_b : ∀ r : Fin P,
      lam_in * (∑ u : Fin n, (n : ℝ)⁻¹ *
          (g_b u r - expect (fun _ => (n : ℝ)⁻¹) (fun k => g_b k r)) ^ 2) ≤
        expect (fun _ => (n : ℝ)⁻¹) (fun u => ∑ j : Fin d, M_b u r j ^ 2))
    (hvar_a : (n : ℝ)⁻¹ * (∑ u : Fin n, ‖a_pool u‖ ^ 2) ≤
      vecVar (fun _ => (n : ℝ)⁻¹) g_b) :
    let prob := finitePoolBatchProb n m
    let A_bar : (Fin m → Fin n) → F := fun ω => (m : ℝ)⁻¹ • ∑ i : Fin m, a_pool (ω i)
    -- (1) Normalized probability & automatic pairwise expectation orthogonality
    ((∀ ω : Fin m → Fin n, 0 < prob ω) ∧
      (∑ ω : Fin m → Fin n, prob ω = 1) ∧
      (∀ i j : Fin m, i ≠ j →
        ∑ ω : Fin m → Fin n, prob ω * @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j)) = 0)) ∧
    -- (2) Exact 1/m mini-batch variance reduction identity
    (∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ^ 2 =
      (m : ℝ)⁻¹ * ((n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2)) ∧
    -- (3) Stochastic L² and L¹ double-suppression bounds
    ((∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ^ 2 ≤
        (lam_in * (m : ℝ))⁻¹ * expect (fun _ => (n : ℝ)⁻¹) (fun u => matFrobNormSq (M_b u))) ∧
      (∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ≤
        (Real.sqrt lam_in * Real.sqrt (m : ℝ))⁻¹ *
          Real.sqrt (expect (fun _ => (n : ℝ)⁻¹) (fun u => matFrobNormSq (M_b u))))) := by
  intro prob A_bar
  have : NeZero n := ⟨hn.ne'⟩
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hnm_pos : (0 : ℝ) < (n : ℝ) ^ m := pow_pos hn_pos m
  have hprob_pos : ∀ ω : Fin m → Fin n, 0 < prob ω := fun _ => inv_pos.mpr hnm_pos
  have hprob_sum : ∑ ω : Fin m → Fin n, prob ω = 1 := by
    dsimp [prob, finitePoolBatchProb]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  -- Coordinate shift bijection ω ↦ (k = i ? ω k + u : ω k) on Fin m → Fin n
  let shiftCoord (i : Fin m) (u : Fin n) : Equiv.Perm (Fin m → Fin n) :=
    { toFun := fun ω k => if k = i then ω k + u else ω k
      invFun := fun ω k => if k = i then ω k - u else ω k
      left_inv := fun ω => by funext k; by_cases hk : k = i <;> simp [hk]
      right_inv := fun ω => by funext k; by_cases hk : k = i <;> simp [hk] }
  -- Off-diagonal expectation orthogonality
  have huncorr : ∀ i j : Fin m, i ≠ j →
      ∑ ω : Fin m → Fin n, prob ω * @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j)) = 0 := by
    intro i j hij
    have hji : j ≠ i := hij.symm
    set S := ∑ ω : Fin m → Fin n, @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j))
    have hshift : ∀ u : Fin n,
        S = ∑ ω : Fin m → Fin n, @inner ℝ F _ (a_pool (ω i + u)) (a_pool (ω j)) := by
      intro u
      dsimp [S]
      rw [← Equiv.sum_comp (shiftCoord i u)]
      refine Finset.sum_congr rfl fun ω _ => ?_
      simp [shiftCoord, hji]
    have hnS : (n : ℝ) * S = 0 := by
      calc (n : ℝ) * S
          = ∑ _u : Fin n, S := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ = ∑ u : Fin n, ∑ ω : Fin m → Fin n,
              @inner ℝ F _ (a_pool (ω i + u)) (a_pool (ω j)) :=
              Finset.sum_congr rfl fun u _ => hshift u
        _ = ∑ ω : Fin m → Fin n, ∑ u : Fin n,
              @inner ℝ F _ (a_pool (ω i + u)) (a_pool (ω j)) := Finset.sum_comm
        _ = ∑ ω : Fin m → Fin n,
              @inner ℝ F _ (∑ u : Fin n, a_pool (ω i + u)) (a_pool (ω j)) := by
              refine Finset.sum_congr rfl fun ω _ => (sum_inner _ _ _).symm
        _ = 0 := by
              refine Finset.sum_eq_zero fun ω _ => ?_
              have hsum_tr : ∑ u : Fin n, a_pool (ω i + u) = ∑ u : Fin n, a_pool u :=
                Equiv.sum_comp (Equiv.addLeft (ω i)) a_pool
              rw [hsum_tr, ha_zero, inner_zero_left]
    have hS0 : S = 0 := (mul_eq_zero.mp hnS).resolve_left hn_pos.ne'
    dsimp [prob, finitePoolBatchProb]
    rw [← Finset.mul_sum]
    change ((n : ℝ) ^ m)⁻¹ * S = 0
    rw [hS0, mul_zero]
  -- Marginal single-coordinate second moment
  have hmarg : ∀ i : Fin m,
      ∑ ω : Fin m → Fin n, prob ω * ‖a_pool (ω i)‖ ^ 2 =
        (n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2 := by
    intro i
    set T_i := ∑ ω : Fin m → Fin n, ‖a_pool (ω i)‖ ^ 2
    have hshift : ∀ u : Fin n, T_i = ∑ ω : Fin m → Fin n, ‖a_pool (ω i + u)‖ ^ 2 := by
      intro u
      dsimp [T_i]
      rw [← Equiv.sum_comp (shiftCoord i u)]
      refine Finset.sum_congr rfl fun ω _ => by simp [shiftCoord]
    have hnT : (n : ℝ) * T_i = ((n : ℝ) ^ m) * ∑ u : Fin n, ‖a_pool u‖ ^ 2 := by
      calc (n : ℝ) * T_i
          = ∑ _u : Fin n, T_i := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ = ∑ u : Fin n, ∑ ω : Fin m → Fin n, ‖a_pool (ω i + u)‖ ^ 2 :=
              Finset.sum_congr rfl fun u _ => hshift u
        _ = ∑ ω : Fin m → Fin n, ∑ u : Fin n, ‖a_pool (ω i + u)‖ ^ 2 := Finset.sum_comm
        _ = ∑ _ω : Fin m → Fin n, ∑ u : Fin n, ‖a_pool u‖ ^ 2 := by
              refine Finset.sum_congr rfl fun ω _ =>
                Equiv.sum_comp (Equiv.addLeft (ω i)) (fun v => ‖a_pool v‖ ^ 2)
        _ = ((n : ℝ) ^ m) * ∑ u : Fin n, ‖a_pool u‖ ^ 2 := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
                Finset.card_univ, Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow]
    dsimp [prob, finitePoolBatchProb]
    rw [← Finset.mul_sum]
    have hTi_eq : T_i = ((n : ℝ) ^ m) * ((n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2) := by
      apply mul_left_cancel₀ hn_pos.ne'
      rw [hnT]
      symm
      calc (n : ℝ) * (((n : ℝ) ^ m) * ((n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2))
          = ((n : ℝ) * (n : ℝ)⁻¹) * (((n : ℝ) ^ m) * ∑ u : Fin n, ‖a_pool u‖ ^ 2) := by ring
        _ = ((n : ℝ) ^ m) * ∑ u : Fin n, ‖a_pool u‖ ^ 2 := by
            rw [mul_inv_cancel₀ hn_pos.ne', one_mul]
    change ((n : ℝ) ^ m)⁻¹ * T_i = _
    rw [hTi_eq, inv_mul_cancel_left₀ hnm_pos.ne']
  -- Exact 1/m variance identity
  have hvar_red :
      ∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ^ 2 =
        (m : ℝ)⁻¹ * ((n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2) := by
    have hpt : ∀ ω : Fin m → Fin n,
        prob ω * ‖A_bar ω‖ ^ 2 =
          ((m : ℝ)⁻¹) ^ 2 *
            ∑ i : Fin m, ∑ j : Fin m,
              prob ω * @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j)) := by
      intro ω
      dsimp [A_bar]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hm_pos), mul_pow]
      have hinner : ‖∑ i : Fin m, a_pool (ω i)‖ ^ 2 =
          ∑ i : Fin m, ∑ j : Fin m, @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j)) := by
        rw [← real_inner_self_eq_norm_sq, sum_inner]
        exact Finset.sum_congr rfl fun i _ => inner_sum _ _ _
      rw [hinner]
      calc prob ω * (((m : ℝ)⁻¹) ^ 2 *
              ∑ i : Fin m, ∑ j : Fin m, @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j)))
          = ((m : ℝ)⁻¹) ^ 2 *
              (prob ω * ∑ i : Fin m, ∑ j : Fin m, @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j))) := by
            ring
        _ = ((m : ℝ)⁻¹) ^ 2 *
              ∑ i : Fin m, ∑ j : Fin m, prob ω * @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j)) := by
            congr 1
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
    simp_rw [hpt]
    rw [← Finset.mul_sum, Finset.sum_comm]
    have hdiag :
        (∑ i : Fin m, ∑ ω : Fin m → Fin n, ∑ j : Fin m,
            prob ω * @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j))) =
          (m : ℝ) * ((n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2) := by
      have hrow : ∀ i : Fin m,
          (∑ ω : Fin m → Fin n, ∑ j : Fin m,
              prob ω * @inner ℝ F _ (a_pool (ω i)) (a_pool (ω j))) =
            (n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2 := by
        intro i
        rw [Finset.sum_comm, Finset.sum_eq_single i]
        · simpa [real_inner_self_eq_norm_sq] using hmarg i
        · intro j _ hji
          exact huncorr i j hji.symm
        · intro hi
          exact absurd (Finset.mem_univ i) hi
      simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hdiag]
    field_simp [hm_pos.ne']
  -- Poincaré–Cross-Hessian L² and L¹ double suppression
  have hpoinc := poincare_cross_hessian (fun _ : Fin n => (n : ℝ)⁻¹) hlam_in g_b M_b hpoinc_b
  have hds_sq :
      ∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ^ 2 ≤
        (lam_in * (m : ℝ))⁻¹ * expect (fun _ => (n : ℝ)⁻¹) (fun u => matFrobNormSq (M_b u)) := by
    rw [hvar_red]
    calc (m : ℝ)⁻¹ * ((n : ℝ)⁻¹ * ∑ u : Fin n, ‖a_pool u‖ ^ 2)
        ≤ (m : ℝ)⁻¹ * vecVar (fun _ => (n : ℝ)⁻¹) g_b :=
          mul_le_mul_of_nonneg_left hvar_a (inv_nonneg.mpr hm_pos.le)
      _ ≤ (m : ℝ)⁻¹ * (lam_in⁻¹ * expect (fun _ => (n : ℝ)⁻¹) (fun u => frobNormSq (M_b u))) :=
          mul_le_mul_of_nonneg_left hpoinc (inv_nonneg.mpr hm_pos.le)
      _ = (lam_in * (m : ℝ))⁻¹ * expect (fun _ => (n : ℝ)⁻¹) (fun u => matFrobNormSq (M_b u)) := by
          rw [_root_.mul_inv_rev]; unfold matFrobNormSq; ring
  have hl1_sq :
      (∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖) ^ 2 ≤
        ∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ^ 2 := by
    have hsplit : ∀ ω : Fin m → Fin n,
        prob ω * ‖A_bar ω‖ = Real.sqrt (prob ω) * (Real.sqrt (prob ω) * ‖A_bar ω‖) := fun ω => by
      rw [← mul_assoc, Real.mul_self_sqrt (hprob_pos ω).le]
    simp_rw [hsplit]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin m → Fin n))
      (fun ω => Real.sqrt (prob ω)) (fun ω => Real.sqrt (prob ω) * ‖A_bar ω‖)
    have hs1 : ∑ ω : Fin m → Fin n, (Real.sqrt (prob ω)) ^ 2 = 1 := by
      rw [← hprob_sum]
      exact Finset.sum_congr rfl fun ω _ => Real.sq_sqrt (hprob_pos ω).le
    have hs2 : ∑ ω : Fin m → Fin n, (Real.sqrt (prob ω) * ‖A_bar ω‖) ^ 2 =
        ∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ^ 2 := by
      refine Finset.sum_congr rfl fun ω _ => ?_
      rw [mul_pow, Real.sq_sqrt (hprob_pos ω).le]
    rw [hs1, one_mul, hs2] at hcs
    exact hcs
  have hds_l1 :
      ∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ ≤
        (Real.sqrt lam_in * Real.sqrt (m : ℝ))⁻¹ *
          Real.sqrt (expect (fun _ => (n : ℝ)⁻¹) (fun u => matFrobNormSq (M_b u))) := by
    have hl1_nn : 0 ≤ ∑ ω : Fin m → Fin n, prob ω * ‖A_bar ω‖ :=
      Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_pos ω).le (norm_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt (hl1_sq.trans hds_sq)
    rw [Real.sqrt_sq hl1_nn, Real.sqrt_mul (inv_nonneg.mpr (mul_pos hlam_in hm_pos).le),
      Real.sqrt_inv, Real.sqrt_mul hlam_in.le] at hsqrt
    exact hsqrt
  exact ⟨⟨hprob_pos, hprob_sum, huncorr⟩, hvar_red, ⟨hds_sq, hds_l1⟩⟩

/-- Exact operator-norm bound `‖(Diag(p) - p p^⊤) z‖₂² ≤ (1/4) ‖z‖₂²` for any probability
vector `p : Fin C → ℝ` (`p_c ≥ 0`, `∑ p_c = 1`). -/
lemma softmax_jacobian_vec_norm_sq_le_quarter
    {C : ℕ} (p z : Fin C → ℝ)
    (hp_nn : ∀ c : Fin C, 0 ≤ p c) (hp_sum : ∑ c : Fin C, p c = 1) :
    ∑ c : Fin C, (p c * (z c - ∑ k : Fin C, p k * z k)) ^ 2 ≤
      (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
  set μ : ℝ := ∑ k : Fin C, p k * z k
  by_cases hhalf : ∀ c : Fin C, p c ≤ (1 / 2 : ℝ)
  · have hstep1 :
        ∑ c : Fin C, (p c * (z c - μ)) ^ 2 ≤
          (1 / 2 : ℝ) * ∑ c : Fin C, p c * (z c - μ) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun c _ => ?_
      have hpc2 : (p c) ^ 2 ≤ (1 / 2 : ℝ) * p c := by
        have := mul_le_mul_of_nonneg_right (hhalf c) (hp_nn c)
        nlinarith
      calc (p c * (z c - μ)) ^ 2 = (p c) ^ 2 * (z c - μ) ^ 2 := by ring
        _ ≤ ((1 / 2 : ℝ) * p c) * (z c - μ) ^ 2 :=
            mul_le_mul_of_nonneg_right hpc2 (sq_nonneg _)
        _ = (1 / 2 : ℝ) * (p c * (z c - μ) ^ 2) := by ring
    have hvar :
        ∑ c : Fin C, p c * (z c - μ) ^ 2 =
          (∑ c : Fin C, p c * (z c) ^ 2) - μ ^ 2 := by
      have hpt : ∀ c : Fin C,
          p c * (z c - μ) ^ 2 = p c * (z c) ^ 2 - 2 * μ * (p c * z c) + μ ^ 2 * p c :=
        fun c => by ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp_sum]
      dsimp [μ]; ring
    have hstep2 :
        ∑ c : Fin C, p c * (z c - μ) ^ 2 ≤ (1 / 2 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
      rw [hvar]
      have hle : ∑ c : Fin C, p c * (z c) ^ 2 ≤ (1 / 2 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun c _ =>
          mul_le_mul_of_nonneg_right (hhalf c) (sq_nonneg _)
      linarith [sq_nonneg μ]
    linarith
  · push Not at hhalf
    rcases hhalf with ⟨k, hk⟩
    set q : ℝ := 1 - p k
    have hpk_le1 : p k ≤ 1 := by
      have := Finset.single_le_sum (f := p) (fun c _ => hp_nn c) (Finset.mem_univ k)
      linarith
    have hq_sum : ∑ i ∈ Finset.univ.erase k, p i = q := by
      have hadd := Finset.add_sum_erase Finset.univ p (Finset.mem_univ k)
      dsimp [q]; linarith
    have hq_nn : 0 ≤ q := by dsimp [q]; linarith
    by_cases hq0 : q = 0
    · have hzero : ∀ i ∈ Finset.univ.erase k, p i = 0 := by
        intro i hi
        have hle := Finset.single_le_sum (f := p) (fun j _ => hp_nn j) hi
        linarith [hp_nn i]
      have hpk1 : p k = 1 := by dsimp [q] at hq0; linarith
      have hμ_eq : μ = z k := by
        dsimp [μ]
        rw [← Finset.add_sum_erase Finset.univ (fun c => p c * z c) (Finset.mem_univ k),
          hpk1, one_mul]
        have h0 : ∑ i ∈ Finset.univ.erase k, p i * z i = 0 :=
          Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
        linarith
      have hlhs0 : ∑ c : Fin C, (p c * (z c - μ)) ^ 2 = 0 := by
        rw [← Finset.add_sum_erase Finset.univ
          (fun c => (p c * (z c - μ)) ^ 2) (Finset.mem_univ k)]
        have hk0 : (p k * (z k - μ)) ^ 2 = 0 := by rw [hμ_eq, sub_self, mul_zero, sq, mul_zero]
        have hr0 : ∑ i ∈ Finset.univ.erase k, (p i * (z i - μ)) ^ 2 = 0 :=
          Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul, sq, mul_zero]
        linarith
      rw [hlhs0]
      exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun c _ => sq_nonneg (z c))
    · have hq_pos : 0 < q := lt_of_le_of_ne hq_nn (Ne.symm hq0)
      set S_lin : ℝ := ∑ i ∈ Finset.univ.erase k, p i * z i
      set S_sq : ℝ := ∑ i ∈ Finset.univ.erase k, p i * (z i) ^ 2
      set zbar : ℝ := S_lin / q
      have hSlin : S_lin = q * zbar := by dsimp [zbar]; field_simp [hq_pos.ne']
      have hμ_split : μ = p k * z k + q * zbar := by
        dsimp [μ]
        rw [← Finset.add_sum_erase Finset.univ (fun c => p c * z c) (Finset.mem_univ k)]
        dsimp [S_lin] at hSlin
        linarith
      have hwk : p k * (z k - μ) = p k * q * (z k - zbar) := by
        rw [hμ_split]; dsimp [q]; ring
      have hpi_le_q : ∀ i ∈ Finset.univ.erase k, p i ≤ q := by
        intro i hi
        rw [← hq_sum]
        exact Finset.single_le_sum (f := p) (fun j _ => hp_nn j) hi
      have hrest_le :
          ∑ i ∈ Finset.univ.erase k, (p i * (z i - μ)) ^ 2 ≤
            q * ∑ i ∈ Finset.univ.erase k, p i * (z i - μ) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun i hi => ?_
        have hmul := mul_le_mul_of_nonneg_right (hpi_le_q i hi) (hp_nn i)
        calc (p i * (z i - μ)) ^ 2 = (p i * p i) * (z i - μ) ^ 2 := by ring
          _ ≤ (q * p i) * (z i - μ) ^ 2 := mul_le_mul_of_nonneg_right hmul (sq_nonneg _)
          _ = q * (p i * (z i - μ) ^ 2) := by ring
      have hrest_id :
          ∑ i ∈ Finset.univ.erase k, p i * (z i - μ) ^ 2 =
            S_sq - q * zbar ^ 2 + q * (p k) ^ 2 * (z k - zbar) ^ 2 := by
        have hwi : ∀ i : Fin C, z i - μ = (z i - zbar) - p k * (z k - zbar) := fun i => by
          rw [hμ_split]; dsimp [q]; ring
        have hpt : ∀ i : Fin C,
            p i * (z i - μ) ^ 2 =
              p i * (z i) ^ 2 - 2 * (zbar + p k * (z k - zbar)) * (p i * z i) +
                (zbar + p k * (z k - zbar)) ^ 2 * p i := fun i => by
          rw [hwi i]; ring
        simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hq_sum]
        change S_sq - 2 * (zbar + p k * (z k - zbar)) * S_lin +
          (zbar + p k * (z k - zbar)) ^ 2 * q = _
        rw [hSlin]
        ring
      have hcs : q * zbar ^ 2 ≤ S_sq := by
        have hnn : 0 ≤ ∑ i ∈ Finset.univ.erase k, p i * (z i - zbar) ^ 2 :=
          Finset.sum_nonneg fun i _ => mul_nonneg (hp_nn i) (sq_nonneg _)
        have hexp :
            ∑ i ∈ Finset.univ.erase k, p i * (z i - zbar) ^ 2 =
              S_sq - 2 * zbar * S_lin + zbar ^ 2 * q := by
          have hpt : ∀ i : Fin C,
              p i * (z i - zbar) ^ 2 = p i * (z i) ^ 2 - 2 * zbar * (p i * z i) + zbar ^ 2 * p i :=
            fun i => by ring
          simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hq_sum]
          rfl
        rw [hexp, hSlin] at hnn
        nlinarith
      have hSsq_le : S_sq ≤ q * ∑ i ∈ Finset.univ.erase k, (z i) ^ 2 := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun i hi =>
          mul_le_mul_of_nonneg_right (hpi_le_q i hi) (sq_nonneg _)
      have htot_split :
          ∑ c : Fin C, (p c * (z c - μ)) ^ 2 =
            (p k * (z k - μ)) ^ 2 + ∑ i ∈ Finset.univ.erase k, (p i * (z i - μ)) ^ 2 :=
        (Finset.add_sum_erase Finset.univ
          (fun c => (p c * (z c - μ)) ^ 2) (Finset.mem_univ k)).symm
      have hstep1 :
          ∑ c : Fin C, (p c * (z c - μ)) ^ 2 ≤
            2 * (p k) ^ 2 * q ^ 2 * (z k - zbar) ^ 2 + q * S_sq - q ^ 2 * zbar ^ 2 := by
        rw [htot_split, hwk]
        have h1 : (p k * q * (z k - zbar)) ^ 2 + q * (S_sq - q * zbar ^ 2 +
            q * (p k) ^ 2 * (z k - zbar) ^ 2) =
            2 * (p k) ^ 2 * q ^ 2 * (z k - zbar) ^ 2 + q * S_sq - q ^ 2 * zbar ^ 2 := by ring
        rw [← hrest_id] at h1
        linarith
      have hstep2 :
          2 * (p k) ^ 2 * q ^ 2 * (z k - zbar) ^ 2 + q * S_sq - q ^ 2 * zbar ^ 2 ≤
            4 * (p k) ^ 2 * q ^ 2 * (z k) ^ 2 + (4 * (p k) ^ 2 - 1) * (q ^ 2 * zbar ^ 2) +
              q * S_sq := by
        have h2sq : (z k - zbar) ^ 2 ≤ 2 * (z k) ^ 2 + 2 * zbar ^ 2 := by
          nlinarith [sq_nonneg (z k + zbar)]
        have hfac_nn : 0 ≤ 2 * (p k) ^ 2 * q ^ 2 := by positivity
        nlinarith [mul_le_mul_of_nonneg_left h2sq hfac_nn]
      have h4pk_pos : 0 ≤ 4 * (p k) ^ 2 - 1 := by nlinarith
      have hq2_cs : q ^ 2 * zbar ^ 2 ≤ q * S_sq := by
        calc q ^ 2 * zbar ^ 2 = q * (q * zbar ^ 2) := by ring
          _ ≤ q * S_sq := mul_le_mul_of_nonneg_left hcs hq_nn
      have hstep3 :
          4 * (p k) ^ 2 * q ^ 2 * (z k) ^ 2 + (4 * (p k) ^ 2 - 1) * (q ^ 2 * zbar ^ 2) + q * S_sq ≤
            4 * (p k) ^ 2 * q ^ 2 * ∑ c : Fin C, (z c) ^ 2 := by
        have hcs_mul := mul_le_mul_of_nonneg_left hq2_cs h4pk_pos
        have hS_mul := mul_le_mul_of_nonneg_left hSsq_le (show 0 ≤ 4 * (p k) ^ 2 * q by positivity)
        have hsum_z := Finset.add_sum_erase Finset.univ (fun c => (z c) ^ 2) (Finset.mem_univ k)
        rw [← hsum_z]
        linarith
      have h4pkq_le : 4 * (p k) ^ 2 * q ^ 2 ≤ (1 / 4 : ℝ) := by
        have h2pkq : 2 * p k * q ≤ (1 / 2 : ℝ) := by
          dsimp [q]; nlinarith [sq_nonneg (p k - 1 / 2)]
        have h2pkq_nn : 0 ≤ 2 * p k * q := mul_nonneg (by linarith [hp_nn k]) hq_nn
        have hsq := pow_le_pow_left₀ h2pkq_nn h2pkq 2
        nlinarith
      have hstep4 :
          4 * (p k) ^ 2 * q ^ 2 * ∑ c : Fin C, (z c) ^ 2 ≤
            (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2 :=
        mul_le_mul_of_nonneg_right h4pkq_le (Finset.sum_nonneg fun c _ => sq_nonneg (z c))
      exact hstep1.trans (hstep2.trans (hstep3.trans hstep4))

end
end
end Paper.Ch5
