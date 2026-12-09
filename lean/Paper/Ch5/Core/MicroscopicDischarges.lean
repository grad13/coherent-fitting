module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Paper.Ch5.Core.TubularClosure
import Mathlib.Tactic

/-!
# Chapter 5 (Core.4) — First-Principles Microscopic Discharges

Section 6 of Chapter 5: finite-pool stochastic mini-batch double suppression, near-zero
softmax Lipschitz discharge `hb_small`, and microscopic multi-unit normal-distance Grönwall.
-/

namespace Paper.Ch5

open Matrix Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 6: First-Principles Discharge of Macroscopic Shortcuts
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
private lemma softmax_jacobian_vec_norm_sq_le_quarter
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

/-- **Near-Zero Multiclass Softmax `1/2`-Lipschitz Bound (`softmax_near_zero_lipschitz_bound`)**:
For `0 < C` and any logit vector `z : Fin C → ℝ` with softmax probabilities
`p c = exp (z c) / ∑ k, exp (z k)`:
1. `|∑ c, u c * (p c - 1 / C)| ≤ (1 / 2) * √(∑ c, (u c)²) * √(∑ c, (z c)²)` for all `u : Fin C → ℝ`;
2. `∑ c, (p c - 1 / C)² ≤ (1 / 4) * ∑ c, (z c)²` and
   `√(∑ c, (p c - 1 / C)²) ≤ (1 / 2) * √(∑ c, (z c)²)`;
3. Whenever `∀ c, |z c| ≤ B_z` (`0 ≤ B_z`), every class probability satisfies
   `|p c - 1 / C| ≤ (1 / 2) * √C * B_z`. -/
theorem softmax_near_zero_lipschitz_bound
    {C : ℕ} (hC : 0 < C) (z : Fin C → ℝ) :
    let p : Fin C → ℝ := fun c => Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)
    (∀ u : Fin C → ℝ,
      |∑ c : Fin C, u c * (p c - 1 / (C : ℝ))| ≤
        (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ∧
    (∑ c : Fin C, (p c - 1 / (C : ℝ)) ^ 2 ≤ (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2) ∧
    (Real.sqrt (∑ c : Fin C, (p c - 1 / (C : ℝ)) ^ 2) ≤
      (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ∧
    (∀ {B_z : ℝ}, 0 ≤ B_z → (∀ c : Fin C, |z c| ≤ B_z) →
      ∀ c : Fin C, |p c - 1 / (C : ℝ)| ≤ (1 / 2 : ℝ) * Real.sqrt (C : ℝ) * B_z) := by
  intro p
  let c0 : Fin C := ⟨0, hC⟩
  have hZ_pos : ∀ t : ℝ, 0 < ∑ k : Fin C, Real.exp (t * z k) := fun t => by
    have hle := Finset.single_le_sum (f := fun k : Fin C => Real.exp (t * z k))
      (fun k _ => (Real.exp_pos _).le) (Finset.mem_univ c0)
    exact lt_of_lt_of_le (Real.exp_pos _) hle
  -- Directional Mean-Value bound along t ∈ [0, 1]
  have hdir : ∀ u : Fin C → ℝ,
      |∑ c : Fin C, u c * (p c - 1 / (C : ℝ))| ≤
        (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
    intro u
    let Z_fn : ℝ → ℝ := fun t => ∑ k : Fin C, Real.exp (t * z k)
    let p_t : ℝ → Fin C → ℝ := fun t c => Real.exp (t * z c) / Z_fn t
    let f : ℝ → ℝ := fun t => ∑ c : Fin C, u c * p_t t c
    let f' : ℝ → ℝ := fun t =>
      ∑ c : Fin C, u c * (p_t t c * (z c - ∑ k : Fin C, p_t t k * z k))
    have hf_deriv : ∀ t ∈ (Set.univ : Set ℝ), HasDerivWithinAt f (f' t) Set.univ t := by
      intro t _
      have hZt_pos : 0 < Z_fn t := hZ_pos t
      have hexp_d : ∀ k : Fin C,
          HasDerivAt (fun τ : ℝ => Real.exp (τ * z k)) (Real.exp (t * z k) * z k) t := by
        intro k
        have hlin : HasDerivAt (fun τ : ℝ => τ * z k) (1 * z k) t :=
          (hasDerivAt_id t).mul_const (z k)
        simpa [one_mul] using hlin.exp
      have hZ_d : HasDerivAt Z_fn (∑ k : Fin C, Real.exp (t * z k) * z k) t := by
        have hZ_eq : Z_fn = ∑ k : Fin C, fun τ : ℝ => Real.exp (τ * z k) := by
          funext τ; simp [Z_fn, Finset.sum_apply]
        rw [hZ_eq]
        exact HasDerivAt.sum fun k _ => hexp_d k
      have hp_d : ∀ c : Fin C,
          HasDerivAt (fun τ : ℝ => p_t τ c)
            (p_t t c * (z c - ∑ k : Fin C, p_t t k * z k)) t := by
        intro c
        have hdiv := HasDerivAt.div (hexp_d c) hZ_d hZt_pos.ne'
        convert hdiv using 1
        dsimp [p_t]
        have hsum_div :
            (∑ k : Fin C, (Real.exp (t * z k) / Z_fn t) * z k) =
              (∑ k : Fin C, Real.exp (t * z k) * z k) / Z_fn t := by
          rw [Finset.sum_div]
          exact Finset.sum_congr rfl fun k _ => div_mul_eq_mul_div _ _ _
        rw [hsum_div]
        field_simp [hZt_pos.ne']
      have hf_d : HasDerivAt f (f' t) t := by
        have hf_eq : f = ∑ c : Fin C, fun τ : ℝ => u c * p_t τ c := by
          funext τ; simp [f, Finset.sum_apply]
        rw [hf_eq]
        exact HasDerivAt.sum fun c _ => (hp_d c).const_mul (u c)
      exact hf_d.hasDerivWithinAt
    have hf'_bound : ∀ t ∈ (Set.univ : Set ℝ),
        ‖f' t‖ ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
      intro t _
      have hZt_pos : 0 < Z_fn t := hZ_pos t
      have hpt_nn : ∀ c : Fin C, 0 ≤ p_t t c :=
        fun c => div_nonneg (Real.exp_pos _).le hZt_pos.le
      have hpt_sum : ∑ c : Fin C, p_t t c = 1 := by
        dsimp [p_t]
        rw [← Finset.sum_div]
        exact div_self hZt_pos.ne'
      have hjac := softmax_jacobian_vec_norm_sq_le_quarter (p_t t) z hpt_nn hpt_sum
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin C))
        u (fun c => p_t t c * (z c - ∑ k : Fin C, p_t t k * z k))
      have hsq_le :
          (f' t) ^ 2 ≤
            ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 := by
        have hu_nn : 0 ≤ ∑ c : Fin C, (u c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
        have hz_nn : 0 ≤ ∑ c : Fin C, (z c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
        have hrhs :
            ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 =
              (∑ c : Fin C, (u c) ^ 2) * ((1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2) := by
          rw [mul_pow, mul_pow, Real.sq_sqrt hu_nn, Real.sq_sqrt hz_nn]
          ring
        rw [hrhs]
        exact hcs.trans (mul_le_mul_of_nonneg_left hjac hu_nn)
      rw [Real.norm_eq_abs]
      have habs_sq : |f' t| ^ 2 ≤
          ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
            Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 := by
        simpa [sq_abs] using hsq_le
      have hrhs_nn : 0 ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by positivity
      nlinarith [abs_nonneg (f' t)]
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      hf_deriv hf'_bound convex_univ (Set.mem_univ (0 : ℝ)) (Set.mem_univ (1 : ℝ))
    have hf1_sub_f0 : f 1 - f 0 = ∑ c : Fin C, u c * (p c - 1 / (C : ℝ)) := by
      dsimp [f, p_t, Z_fn, p]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      simp only [one_mul, zero_mul, Real.exp_zero, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_one]
      ring
    rw [hf1_sub_f0, Real.norm_eq_abs, sub_zero, Real.norm_eq_abs, abs_one, mul_one] at hmvt
    exact hmvt
  -- L² bound by testing u c := p c - 1 / C
  set D : ℝ := ∑ c : Fin C, (p c - 1 / (C : ℝ)) ^ 2
  have hD_nn : 0 ≤ D := Finset.sum_nonneg fun c _ => sq_nonneg _
  have hself := hdir (fun c => p c - 1 / (C : ℝ))
  have hself_eq :
      ∑ c : Fin C, (p c - 1 / (C : ℝ)) * (p c - 1 / (C : ℝ)) = D := by
    dsimp [D]
    exact Finset.sum_congr rfl fun c _ => (sq _).symm
  rw [hself_eq, abs_of_nonneg hD_nn] at hself
  have hsqrt_le : Real.sqrt D ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
    rcases eq_or_lt_of_le (Real.sqrt_nonneg D) with h0 | hpos
    · rw [← h0]; positivity
    · have hD_sq : D = Real.sqrt D * Real.sqrt D := (Real.mul_self_sqrt hD_nn).symm
      rw [hD_sq] at hself
      nlinarith
  have hsq_le : D ≤ (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
    have hz_nn : 0 ≤ ∑ c : Fin C, (z c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
    have hp2 := pow_le_pow_left₀ (Real.sqrt_nonneg D) hsqrt_le 2
    rw [Real.sq_sqrt hD_nn, mul_pow, Real.sq_sqrt hz_nn] at hp2
    linarith
  refine ⟨hdir, hsq_le, hsqrt_le, ?_⟩
  intro B_z hBz_nn hz_bd c
  have hpc_sq : (p c - 1 / (C : ℝ)) ^ 2 ≤ D :=
    Finset.single_le_sum (f := fun k : Fin C => (p k - 1 / (C : ℝ)) ^ 2)
      (fun k _ => sq_nonneg _) (Finset.mem_univ c)
  have hz_sum : ∑ k : Fin C, (z k) ^ 2 ≤ (C : ℝ) * B_z ^ 2 := by
    calc ∑ k : Fin C, (z k) ^ 2
        ≤ ∑ _k : Fin C, B_z ^ 2 := Finset.sum_le_sum fun k _ => by
            have := pow_le_pow_left₀ (abs_nonneg (z k)) (hz_bd k) 2
            simpa [sq_abs] using this
      _ = (C : ℝ) * B_z ^ 2 := by
          simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  have hsqrt_z : Real.sqrt (∑ k : Fin C, (z k) ^ 2) ≤ Real.sqrt (C : ℝ) * B_z := by
    calc Real.sqrt (∑ k : Fin C, (z k) ^ 2)
        ≤ Real.sqrt ((C : ℝ) * B_z ^ 2) := Real.sqrt_le_sqrt hz_sum
      _ = Real.sqrt (C : ℝ) * Real.sqrt (B_z ^ 2) := Real.sqrt_mul (Nat.cast_nonneg C) _
      _ = Real.sqrt (C : ℝ) * B_z := by rw [Real.sqrt_sq hBz_nn]
  calc |p c - 1 / (C : ℝ)|
      = Real.sqrt ((p c - 1 / (C : ℝ)) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt D := Real.sqrt_le_sqrt hpc_sq
    _ ≤ (1 / 2 : ℝ) * Real.sqrt (∑ k : Fin C, (z k) ^ 2) := hsqrt_le
    _ ≤ (1 / 2 : ℝ) * (Real.sqrt (C : ℝ) * B_z) :=
        mul_le_mul_of_nonneg_left hsqrt_z (by norm_num)
    _ = (1 / 2 : ℝ) * Real.sqrt (C : ℝ) * B_z := by ring

/-- **First-Principles Small-Scale Case-3 `b_small` Bound from Layer Operator Norms
(`small_scale_coherent_signal_bound_from_softmax_lipschitz`)**:
Discharges the external `hb_small` hypothesis of
`bridge5_theorem_AL_alignment_and_case3_converse` and `theorem_5_5_tubular_e2e_coherent_fitting`
directly from `softmax_near_zero_lipschitz_bound` and the layer operator norms `ρ_V`, `ρ : Fin L → ℝ`,
and input radius `R`. -/
theorem small_scale_coherent_signal_bound_from_softmax_lipschitz
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {C n L : ℕ} (hC : 0 < C) (l : Fin L)
    (μ : Fin n → ℝ) (z v_eff : Fin n → Fin C → ℝ)
    (σ'_val : Fin n → ℝ) (h_feat : Fin n → E)
    {ρ_V R : ℝ} (ρ : Fin L → ℝ)
    (hρV_nn : 0 ≤ ρ_V) (hR_nn : 0 ≤ R) (hρ_nn : ∀ s : Fin L, 0 ≤ ρ s)
    (hμ_nn : ∀ i : Fin n, 0 ≤ μ i) (hμ_sum : ∑ i : Fin n, μ i = 1)
    (hz_norm : ∀ i : Fin n,
      Real.sqrt (∑ c : Fin C, (z i c) ^ 2) ≤ ρ_V * (∏ s : Fin L, ρ s) * R)
    (hv_norm : ∀ i : Fin n,
      Real.sqrt (∑ c : Fin C, (v_eff i c) ^ 2) ≤
        ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s)
    (hσ'_bd : ∀ i : Fin n, |σ'_val i| ≤ 1)
    (hh_norm : ∀ i : Fin n,
      ‖h_feat i‖ ≤ (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R) :
    let p : Fin n → Fin C → ℝ :=
      fun i c => Real.exp (z i c) / ∑ k : Fin C, Real.exp (z i k)
    let b_small : E :=
      - ∑ i : Fin n, μ i •
          ((1 / (C : ℝ)) • ∑ y : Fin C,
            layerIncomingGrad (ceDeltaVec (p i) y) (v_eff i) (σ'_val i) (h_feat i))
    (‖b_small‖ ≤ ∑ i : Fin n, μ i *
      (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R))) ∧
    (‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
      (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) := by
  intro p b_small
  have hC_ne : (C : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hC.ne'
  have havg_sample : ∀ i : Fin n,
      (1 / (C : ℝ)) • ∑ y : Fin C,
          layerIncomingGrad (ceDeltaVec (p i) y) (v_eff i) (σ'_val i) (h_feat i) =
        ((∑ c : Fin C, (p i c - 1 / (C : ℝ)) * v_eff i c) * σ'_val i) • h_feat i := by
    intro i
    unfold layerIncomingGrad
    rw [← Finset.sum_smul, smul_smul, ← Finset.sum_mul]
    congr 1
    have hsum_y :
        (1 / (C : ℝ)) * (∑ y : Fin C, ∑ c : Fin C, ceDeltaVec (p i) y c * v_eff i c) =
          ∑ c : Fin C, (p i c - 1 / (C : ℝ)) * v_eff i c := by
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [← Finset.sum_mul]
      have hy : (1 / (C : ℝ)) * (∑ y : Fin C, ceDeltaVec (p i) y c) = p i c - 1 / (C : ℝ) := by
        unfold ceDeltaVec
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, Finset.sum_ite_eq Finset.univ c (fun _ => (1 : ℝ))]
        simp only [Finset.mem_univ, ↓reduceIte]
        field_simp [hC_ne]
      rw [← mul_assoc, hy]
    rw [← mul_assoc, hsum_y]
  have hb_small_ineq :
      ‖b_small‖ ≤ ∑ i : Fin n, μ i *
        (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
          (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
          ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)) := by
    dsimp [b_small]
    rw [norm_neg]
    refine (norm_sum_le _ _).trans ?_
    refine Finset.sum_le_sum fun i _ => ?_
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hμ_nn i), havg_sample i,
      norm_smul, Real.norm_eq_abs, abs_mul]
    apply mul_le_mul_of_nonneg_left _ (hμ_nn i)
    have hdir := (softmax_near_zero_lipschitz_bound hC (z i)).1 (v_eff i)
    have hcomm_sum :
        ∑ c : Fin C, (p i c - 1 / (C : ℝ)) * v_eff i c =
          ∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ)) :=
      Finset.sum_congr rfl fun c _ => mul_comm _ _
    rw [hcomm_sum]
    have hfac1 :
        |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))| ≤
          ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
            (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := by
      have hm1 :
          (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (v_eff i c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z i c) ^ 2) ≤
            (1 / 2 : ℝ) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              (ρ_V * (∏ s : Fin L, ρ s) * R) := by
        have hv_i := hv_norm i
        have hz_i := hz_norm i
        have h1 := mul_le_mul hv_i hz_i (Real.sqrt_nonneg _)
          (mul_nonneg hρV_nn (Finset.prod_nonneg fun s _ => hρ_nn s))
        nlinarith
      calc |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))|
          ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (v_eff i c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z i c) ^ 2) := hdir
        _ ≤ (1 / 2 : ℝ) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              (ρ_V * (∏ s : Fin L, ρ s) * R) := hm1
        _ = ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := by ring
    have hfac1_rhs_nn :
        0 ≤ ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
          (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) :=
      mul_nonneg
        (mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) hρV_nn)
          (Finset.prod_nonneg fun s _ => hρ_nn s)) hR_nn)
        (mul_nonneg hρV_nn (Finset.prod_nonneg fun s _ => hρ_nn s))
    have hfac12 :
        |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))| * |σ'_val i| ≤
          ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
            (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := by
      calc |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))| * |σ'_val i|
          ≤ (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s)) * 1 :=
            mul_le_mul hfac1 (hσ'_bd i) (abs_nonneg _) hfac1_rhs_nn
        _ = ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := mul_one _
    exact mul_le_mul hfac12 (hh_norm i) (norm_nonneg _) hfac1_rhs_nn
  -- Collapse the upstream/downstream product factors
  have hdisj : Disjoint (Finset.univ.filter (fun s : Fin L => s.1 < l.1))
      (Finset.univ.filter (fun s : Fin L => l.1 < s.1)) := by
    rw [Finset.disjoint_filter]; intro s _ h1 h2; omega
  have hunion : Finset.univ.filter (fun s : Fin L => s.1 < l.1) ∪
      Finset.univ.filter (fun s : Fin L => l.1 < s.1) = Finset.univ.erase l := by
    ext s
    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_erase, and_true]
    constructor
    · rintro (h | h) <;> exact fun heq => by subst heq; omega
    · intro hne
      have hne' : s.1 ≠ l.1 := fun h => hne (Fin.ext h)
      omega
  have hprod_split : (∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
      (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) =
      ∏ s ∈ Finset.univ.erase l, ρ s := by
    rw [mul_comm, ← Finset.prod_union hdisj, hunion]
  have hprod_all : (∏ s : Fin L, ρ s) = ρ l * ∏ s ∈ Finset.univ.erase l, ρ s := by
    rw [← Finset.mul_prod_erase Finset.univ ρ (Finset.mem_univ l)]
  have hprod_sq : (∏ s ∈ Finset.univ.erase l, ρ s) * (∏ s ∈ Finset.univ.erase l, ρ s) =
      ∏ s ∈ Finset.univ.erase l, ρ s ^ 2 := by
    rw [← Finset.prod_mul_distrib]
    exact Finset.prod_congr rfl fun s _ => (sq (ρ s)).symm
  have hconst_eq :
      ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R) =
      (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
    calc ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
          (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
          ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)
        = (1 / 2 : ℝ) * ρ_V ^ 2 * (∏ s : Fin L, ρ s) *
          ((∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
            (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s)) * R ^ 2 := by ring
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * (ρ l * ∏ s ∈ Finset.univ.erase l, ρ s) *
          (∏ s ∈ Finset.univ.erase l, ρ s) * R ^ 2 := by rw [hprod_split, hprod_all]
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
          ((∏ s ∈ Finset.univ.erase l, ρ s) * (∏ s ∈ Finset.univ.erase l, ρ s)) * R ^ 2 := by ring
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
          rw [hprod_sq]
  have hb_closed :
      ‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
        (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
    calc ‖b_small‖
        ≤ ∑ i : Fin n, μ i *
            (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)) := hb_small_ineq
      _ = (∑ i : Fin n, μ i) *
            ((1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) := by
            rw [hconst_eq, ← Finset.sum_mul]
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
            rw [hμ_sum, one_mul]
  exact ⟨hb_small_ineq, hb_closed⟩

private lemma l2_tuple_triangle
    {k : ℕ} {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (x y : Fin k → W) :
    Real.sqrt (∑ j : Fin k, ‖x j + y j‖ ^ 2) ≤
      Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2) + Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2) := by
  have hx_nn : 0 ≤ ∑ j : Fin k, ‖x j‖ ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hy_nn : 0 ≤ ∑ j : Fin k, ‖y j‖ ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
  have hexp_lhs :
      ∑ j : Fin k, ‖x j + y j‖ ^ 2 =
        (∑ j : Fin k, ‖x j‖ ^ 2) + 2 * (∑ j : Fin k, @inner ℝ W _ (x j) (y j)) +
          (∑ j : Fin k, ‖y j‖ ^ 2) := by
    have hpt : ∀ j : Fin k,
        ‖x j + y j‖ ^ 2 = ‖x j‖ ^ 2 + 2 * @inner ℝ W _ (x j) (y j) + ‖y j‖ ^ 2 :=
      fun j => norm_add_sq_real (x j) (y j)
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hexp_rhs :
      (Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2) + Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2)) ^ 2 =
        (∑ j : Fin k, ‖x j‖ ^ 2) +
          2 * (Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2) * Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2)) +
          (∑ j : Fin k, ‖y j‖ ^ 2) := by
    have h1 : (Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2) + Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2)) ^ 2 =
        (Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2)) ^ 2 +
          2 * (Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2) * Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2)) +
          (Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2)) ^ 2 := by ring
    rw [h1, Real.sq_sqrt hx_nn, Real.sq_sqrt hy_nn]
  have hinner_le :
      ∑ j : Fin k, @inner ℝ W _ (x j) (y j) ≤
        Real.sqrt (∑ j : Fin k, ‖x j‖ ^ 2) * Real.sqrt (∑ j : Fin k, ‖y j‖ ^ 2) := by
    have h1 : ∑ j : Fin k, @inner ℝ W _ (x j) (y j) ≤ ∑ j : Fin k, ‖x j‖ * ‖y j‖ :=
      Finset.sum_le_sum fun j _ => real_inner_le_norm (x j) (y j)
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin k))
      (fun j => ‖x j‖) (fun j => ‖y j‖)
    have hnn : 0 ≤ ∑ j : Fin k, ‖x j‖ * ‖y j‖ :=
      Finset.sum_nonneg fun j _ => mul_nonneg (norm_nonneg _) (norm_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq hnn, Real.sqrt_mul hx_nn] at hsqrt
    exact h1.trans hsqrt
  rw [hexp_lhs, hexp_rhs]
  linarith

private lemma centered_tuple_norm_sq_le
    {k : ℕ} (hk : 0 < k) {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (e : Fin k → W) :
    ∑ j : Fin k, ‖e j - (1 / (k : ℝ)) • ∑ i : Fin k, e i‖ ^ 2 ≤
      ∑ j : Fin k, ‖e j‖ ^ 2 := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  set e_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, e i
  have hsum_e : ∑ i : Fin k, e i = (k : ℝ) • e_bar := by
    dsimp [e_bar]
    rw [smul_smul, mul_one_div_cancel hk_pos.ne', one_smul]
  have hexp :
      ∑ j : Fin k, ‖e j - e_bar‖ ^ 2 =
        (∑ j : Fin k, ‖e j‖ ^ 2) - (k : ℝ) * ‖e_bar‖ ^ 2 := by
    have hpt : ∀ j : Fin k,
        ‖e j - e_bar‖ ^ 2 = ‖e j‖ ^ 2 - 2 * @inner ℝ W _ (e j) e_bar + ‖e_bar‖ ^ 2 :=
      fun j => norm_sub_sq_real (e j) e_bar
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hinner : ∑ j : Fin k, @inner ℝ W _ (e j) e_bar = (k : ℝ) * ‖e_bar‖ ^ 2 := by
      rw [← sum_inner, hsum_e, real_inner_smul_left, real_inner_self_eq_norm_sq]
    have hconst : ∑ _j : Fin k, ‖e_bar‖ ^ 2 = (k : ℝ) * ‖e_bar‖ ^ 2 := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hinner, hconst]
    ring
  rw [hexp]
  have hsub_nn : 0 ≤ (k : ℝ) * ‖e_bar‖ ^ 2 := mul_nonneg hk_pos.le (sq_nonneg _)
  linarith

/-- **Microscopic Multi-Unit 1-Step Normal-Distance Recursion
(`microscopic_multi_unit_normal_distance_step`)**:
For `k` units `w : Fin k → W` in any real inner-product space `W` (`0 < k`) updated by one plain
SGD step `w_next j = w j - η • g_w j` where `g_w j = a j • g_bar + e j` (`∑ j, a j = 1`,
`‖e j‖ ≤ L_lip * ‖w j - w_bar‖`), the root normal distance `d(w) = √(normalDistSq w)` obeys:
1. Smooth (`tanh`, `L_lip ≥ 0`):
   `√(normalDistSq w_next) ≤ (1 + η * L_lip) * √(normalDistSq w) + η * √(ccTension a - 1 / k) * ‖g_bar‖`;
2. Active-cone `ReLU` (`L_lip = 0`, so `e j = 0`):
   `√(normalDistSq w_next) ≤ √(normalDistSq w) + η * √(ccTension a - 1 / k) * ‖g_bar‖`,
discharging the abstract 1D sequences `d_tanh` and `d_relu` in
`bridge5_lemma2_normal_departure_and_residence`. -/
theorem microscopic_multi_unit_normal_distance_step
    {k : ℕ} (hk : 0 < k)
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (w g_w e : Fin k → W) (g_bar : W) (a : Fin k → ℝ)
    (hsum : ∑ j : Fin k, a j = 1)
    {η L_lip : ℝ} (hη : 0 ≤ η) (hL : 0 ≤ L_lip)
    (hg_w : ∀ j : Fin k, g_w j = a j • g_bar + e j)
    (he_lip : ∀ j : Fin k, ‖e j‖ ≤ L_lip * ‖w j - (1 / (k : ℝ)) • ∑ i : Fin k, w i‖) :
    let w_next : Fin k → W := fun j => w j - η • g_w j
    Real.sqrt (normalDistSq w_next) ≤
      (1 + η * L_lip) * Real.sqrt (normalDistSq w) +
        η * Real.sqrt (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖ ∧
    (L_lip = 0 →
      Real.sqrt (normalDistSq w_next) ≤
        Real.sqrt (normalDistSq w) +
          η * Real.sqrt (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖) := by
  intro w_next
  set w_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, w i
  set e_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, e i
  have hmean_next :
      (1 / (k : ℝ)) • ∑ i : Fin k, w_next i =
        w_bar - η • ((1 / (k : ℝ)) • g_bar + e_bar) := by
    have hrew : ∀ i : Fin k, w_next i = w i - η • (a i • g_bar + e i) := fun i => by
      dsimp [w_next]; rw [hg_w i]
    simp_rw [hrew, Finset.sum_sub_distrib, ← Finset.smul_sum, Finset.sum_add_distrib,
      ← Finset.sum_smul, hsum, one_smul, smul_sub, smul_comm (1 / (k : ℝ)) η, smul_add]
    rfl
  let u : Fin k → W := fun j => w j - w_bar
  let v : Fin k → W := fun j => -(η • (e j - e_bar))
  let q : Fin k → W := fun j => -((η * (a j - 1 / (k : ℝ))) • g_bar)
  have hdiff_j : ∀ j : Fin k,
      w_next j - (1 / (k : ℝ)) • ∑ i : Fin k, w_next i = (u j + v j) + q j := by
    intro j
    rw [hmean_next]
    dsimp [w_next, u, v, q]
    rw [hg_w j]
    module
  have htri1 := l2_tuple_triangle (fun j => u j + v j) q
  have htri2 := l2_tuple_triangle u v
  have hlhs_eq :
      Real.sqrt (normalDistSq w_next) =
        Real.sqrt (∑ j : Fin k, ‖(u j + v j) + q j‖ ^ 2) := by
    unfold normalDistSq
    simp_rw [hdiff_j]
  have hu_eq : Real.sqrt (∑ j : Fin k, ‖u j‖ ^ 2) = Real.sqrt (normalDistSq w) := rfl
  have hv_le : Real.sqrt (∑ j : Fin k, ‖v j‖ ^ 2) ≤ η * L_lip * Real.sqrt (normalDistSq w) := by
    have hv_sq : ∑ j : Fin k, ‖v j‖ ^ 2 ≤ (η * L_lip) ^ 2 * normalDistSq w := by
      have hpt : ∀ j : Fin k, ‖v j‖ ^ 2 = η ^ 2 * ‖e j - e_bar‖ ^ 2 := fun j => by
        dsimp [v]
        rw [norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
      simp_rw [hpt, ← Finset.mul_sum]
      have hcent := centered_tuple_norm_sq_le hk e
      have he_sum : ∑ j : Fin k, ‖e j‖ ^ 2 ≤ L_lip ^ 2 * normalDistSq w := by
        unfold normalDistSq
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun j _ => ?_
        have hsq := pow_le_pow_left₀ (norm_nonneg (e j)) (he_lip j) 2
        simpa [w_bar, mul_pow] using hsq
      calc η ^ 2 * ∑ j : Fin k, ‖e j - e_bar‖ ^ 2
          ≤ η ^ 2 * ∑ j : Fin k, ‖e j‖ ^ 2 := mul_le_mul_of_nonneg_left hcent (sq_nonneg η)
        _ ≤ η ^ 2 * (L_lip ^ 2 * normalDistSq w) :=
            mul_le_mul_of_nonneg_left he_sum (sq_nonneg η)
        _ = (η * L_lip) ^ 2 * normalDistSq w := by ring
    have hw_nn : 0 ≤ normalDistSq w := Finset.sum_nonneg fun j _ => sq_nonneg _
    calc Real.sqrt (∑ j : Fin k, ‖v j‖ ^ 2)
        ≤ Real.sqrt ((η * L_lip) ^ 2 * normalDistSq w) := Real.sqrt_le_sqrt hv_sq
      _ = Real.sqrt ((η * L_lip) ^ 2) * Real.sqrt (normalDistSq w) :=
          Real.sqrt_mul (sq_nonneg _) _
      _ = η * L_lip * Real.sqrt (normalDistSq w) := by
          rw [Real.sqrt_sq (mul_nonneg hη hL)]
  have hpyth := ccTension_pythagorean hk a hsum
  have hdev_eq : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ccTension a - 1 / (k : ℝ) := by
    linarith
  have hdev_nn : 0 ≤ ccTension a - 1 / (k : ℝ) := by
    rw [← hdev_eq]
    exact Finset.sum_nonneg fun j _ => sq_nonneg _
  have hq_eq :
      Real.sqrt (∑ j : Fin k, ‖q j‖ ^ 2) =
        η * Real.sqrt (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖ := by
    have hpt : ∀ j : Fin k,
        ‖q j‖ ^ 2 = η ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 * ‖g_bar‖ ^ 2 := fun j => by
      dsimp [q]
      rw [norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
      ring
    simp_rw [hpt, ← Finset.sum_mul, ← Finset.mul_sum, hdev_eq]
    have hrew : η ^ 2 * (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖ ^ 2 =
        (η * Real.sqrt (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖) ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt hdev_nn]
    rw [hrew, Real.sqrt_sq (mul_nonneg (mul_nonneg hη (Real.sqrt_nonneg _)) (norm_nonneg _))]
  have hmain :
      Real.sqrt (normalDistSq w_next) ≤
        (1 + η * L_lip) * Real.sqrt (normalDistSq w) +
          η * Real.sqrt (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖ := by
    rw [hlhs_eq]
    calc Real.sqrt (∑ j : Fin k, ‖(u j + v j) + q j‖ ^ 2)
        ≤ Real.sqrt (∑ j : Fin k, ‖u j + v j‖ ^ 2) + Real.sqrt (∑ j : Fin k, ‖q j‖ ^ 2) := htri1
      _ ≤ (Real.sqrt (∑ j : Fin k, ‖u j‖ ^ 2) + Real.sqrt (∑ j : Fin k, ‖v j‖ ^ 2)) +
            Real.sqrt (∑ j : Fin k, ‖q j‖ ^ 2) := add_le_add htri2 le_rfl
      _ ≤ (Real.sqrt (normalDistSq w) + η * L_lip * Real.sqrt (normalDistSq w)) +
            η * Real.sqrt (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖ := by
            rw [hu_eq, hq_eq]
            linarith
      _ = (1 + η * L_lip) * Real.sqrt (normalDistSq w) +
            η * Real.sqrt (ccTension a - 1 / (k : ℝ)) * ‖g_bar‖ := by ring
  refine ⟨hmain, fun hL0 => ?_⟩
  simpa [hL0] using hmain

/-- **Microscopic Multi-Step Tubular Residence Corollary
(`microscopic_multi_unit_tubular_residence`)**:
Iterates `microscopic_multi_unit_normal_distance_step` along an actual `k`-unit SGD trajectory
`w : ℕ → Fin k → W` (`w (t + 1) j = w t j - η • (a t j • g_bar t + e t j)` for `t ≥ t0`) to
obtain both the general `tanh` Grönwall tubular residence bound (`L_lip ≥ 0`) and the active-cone
`ReLU` linear tubular residence bound (`L_lip = 0`) on `d t := √(normalDistSq (w t))`. -/
theorem microscopic_multi_unit_tubular_residence
    {k : ℕ} (hk : 0 < k)
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (w e : ℕ → Fin k → W) (g_bar : ℕ → W) (a : ℕ → Fin k → ℝ)
    {t0 : ℕ} {η L_lip Δ_τ G_bar : ℝ}
    (hη : 0 ≤ η) (hL : 0 ≤ L_lip) (hΔ_nn : 0 ≤ Δ_τ) (hG_nn : 0 ≤ G_bar)
    (hsum : ∀ t : ℕ, t0 ≤ t → ∑ j : Fin k, a t j = 1)
    (hpinch : ∀ t : ℕ, t0 ≤ t → ccTension (a t) - 1 / (k : ℝ) ≤ Δ_τ)
    (hG_bd : ∀ t : ℕ, t0 ≤ t → ‖g_bar t‖ ≤ G_bar)
    (he_lip : ∀ t : ℕ, t0 ≤ t → ∀ j : Fin k,
      ‖e t j‖ ≤ L_lip * ‖w t j - (1 / (k : ℝ)) • ∑ i : Fin k, w t i‖)
    (hstep : ∀ t : ℕ, t0 ≤ t → ∀ j : Fin k,
      w (t + 1) j = w t j - η • (a t j • g_bar t + e t j)) :
    let d : ℕ → ℝ := fun t => Real.sqrt (normalDistSq (w t))
    let β : ℝ := η * Real.sqrt Δ_τ * G_bar
    (∀ r : ℕ, d (t0 + r) ≤ Real.exp ((r : ℝ) * (η * L_lip)) * (d t0 + (r : ℝ) * β)) ∧
    (L_lip = 0 → ∀ r : ℕ, d (t0 + r) ≤ d t0 + (r : ℝ) * β) := by
  intro d β
  have _ := hΔ_nn; have _ := hG_nn
  have h1step : ∀ t : ℕ, t0 ≤ t → d (t + 1) ≤ (1 + η * L_lip) * d t + β := by
    intro t ht
    have hst := (microscopic_multi_unit_normal_distance_step hk (w t)
      (fun j => a t j • g_bar t + e t j) (e t) (g_bar t) (a t) (hsum t ht) hη hL
      (fun _ => rfl) (he_lip t ht)).1
    have hw_eq : (fun j : Fin k => w t j - η • (a t j • g_bar t + e t j)) = w (t + 1) :=
      funext fun j => (hstep t ht j).symm
    rw [hw_eq] at hst
    have hsqrt_le : Real.sqrt (ccTension (a t) - 1 / (k : ℝ)) ≤ Real.sqrt Δ_τ :=
      Real.sqrt_le_sqrt (hpinch t ht)
    have hmul_le :
        η * Real.sqrt (ccTension (a t) - 1 / (k : ℝ)) * ‖g_bar t‖ ≤ β := by
      dsimp [β]
      have h1 := mul_le_mul hsqrt_le (hG_bd t ht) (norm_nonneg _) (Real.sqrt_nonneg _)
      have h2 := mul_le_mul_of_nonneg_left h1 hη
      linarith
    dsimp [d]
    linarith
  have hβ_nn : 0 ≤ β := by dsimp [β]; positivity
  have hα_nn : 0 ≤ η * L_lip := mul_nonneg hη hL
  have hd_nn : 0 ≤ d t0 := Real.sqrt_nonneg _
  -- Instantiate Lemma 2's residence recursions with concrete d
  have hconst_a : Fin k → ℝ := fun _ => 1 / (k : ℝ)
  have hconst_sum : ∑ _j : Fin k, (1 / (k : ℝ)) = 1 := by
    have hk_ne : (k : ℝ) ≠ 0 := (Nat.cast_pos.mpr hk).ne'
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_ne]
  have hconst_pinch : ccTension (fun _ : Fin k => 1 / (k : ℝ)) - 1 / (k : ℝ) ≤ 0 := by
    have hpyth := ccTension_pythagorean hk (fun _ : Fin k => 1 / (k : ℝ)) hconst_sum
    simp only [sub_self, zero_pow (by norm_num : 2 ≠ 0), Finset.sum_const_zero, add_zero] at hpyth
    linarith
  have hgron : ∀ r : ℕ, d (t0 + r) ≤ Real.exp ((r : ℝ) * (η * L_lip)) * (d t0 + (r : ℝ) * β) := by
    have hlem2 := bridge5_lemma2_normal_departure_and_residence hk
      (fun _ : Fin k => 1 / (k : ℝ)) hconst_sum (0 : W) (0 : W) (0 : W) (η := η)
      hconst_pinch (t0 := t0) (d_relu := fun _ => 0) (d_tanh := d)
      hα_nn hβ_nn hd_nn (fun _ _ => by simp [hβ_nn]) h1step
    exact hlem2.2.2.2.2
  refine ⟨hgron, fun hL0 r => ?_⟩
  have hr := hgron r
  simpa [hL0] using hr

end
end

end Paper.Ch5
