module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Math.Kronecker.AsyncTransport
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 2: K-Stage Parseval Conservation and Unbalanced Exit (Theorem 1.2) -/

section ParsevalBands

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

private lemma bandProj_zero {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (v : E) :
    bandProj U 0 v = (U 0).starProjection v := rfl

private lemma bandProj_succ {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (j : Fin K) (v : E) :
    bandProj U j.succ v = (U j.succ).starProjection v - (U j.castSucc).starProjection v := rfl

private lemma bandProj_succ_inner_eq_zero {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E)
    (hmono : Monotone U) (j : Fin K) (v : E) {w : E} (hw : w ∈ U j.castSucc) :
    @inner ℝ E _ (bandProj U j.succ v) w = 0 := by
  rw [bandProj_succ]
  have hle : j.castSucc ≤ j.succ := by change j.val ≤ j.val + 1; omega
  have h1 : @inner ℝ E _ (v - (U j.castSucc).starProjection v) w = 0 :=
    (U j.castSucc).starProjection_inner_eq_zero v w hw
  have h2 : @inner ℝ E _ (v - (U j.succ).starProjection v) w = 0 :=
    (U j.succ).starProjection_inner_eq_zero v w (hmono hle hw)
  have hdiff : (U j.succ).starProjection v - (U j.castSucc).starProjection v =
      (v - (U j.castSucc).starProjection v) - (v - (U j.succ).starProjection v) := by abel
  rw [hdiff, inner_sub_left, h1, h2, sub_zero]

private lemma bandProj_inner_eq_zero_of_lt {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E)
    (hmono : Monotone U) (v : E) {a b : Fin (K + 1)} (hab : a < b) :
    @inner ℝ E _ (bandProj U a v) (bandProj U b v) = 0 := by
  cases b using Fin.cases with
  | zero => exact absurd hab (Fin.not_lt_zero a)
  | succ j =>
    have ha_le : a ≤ j.castSucc := by
      change a.val ≤ j.val
      have : a.val < j.val + 1 := hab
      omega
    have hmem : bandProj U a v ∈ U j.castSucc := hmono ha_le (bandProj_mem U hmono a v)
    rw [real_inner_comm]
    exact bandProj_succ_inner_eq_zero U hmono j v hmem

private lemma bandProj_inner_eq_zero {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E)
    (hmono : Monotone U) (v : E) {a b : Fin (K + 1)} (hab : a ≠ b) :
    @inner ℝ E _ (bandProj U a v) (bandProj U b v) = 0 := by
  rcases lt_or_gt_of_ne hab with hlt | hgt
  · exact bandProj_inner_eq_zero_of_lt U hmono v hlt
  · rw [real_inner_comm]
    exact bandProj_inner_eq_zero_of_lt U hmono v hgt

omit [FiniteDimensional ℝ E] in
private lemma norm_sq_sum_orthogonal {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (f : ι → E)
    (horth : ∀ j ∈ s, ∀ k ∈ s, j ≠ k → @inner ℝ E _ (f j) (f k) = 0) :
    ‖∑ k ∈ s, f k‖ ^ 2 = ∑ k ∈ s, ‖f k‖ ^ 2 := by
  induction s using Finset.induction with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    have hinner : @inner ℝ E _ (f a) (∑ k ∈ s, f k) = 0 := by
      rw [inner_sum]
      exact Finset.sum_eq_zero fun k hk =>
        horth a (Finset.mem_insert_self _ _) k (Finset.mem_insert_of_mem hk)
          (fun h => ha (h ▸ hk))
    have hpyth := norm_add_sq_eq_norm_sq_add_norm_sq_real hinner
    simp only [← sq] at hpyth
    rw [hpyth, ih (fun j hj k hk hne =>
      horth j (Finset.mem_insert_of_mem hj) k (Finset.mem_insert_of_mem hk) hne)]

private lemma starProjection_eq_sum_bandProj_le {K : ℕ}
    (U : Fin (K + 1) → Submodule ℝ E) (m : Fin (K + 1)) (v : E) :
    (U m).starProjection v = ∑ j : Fin (K + 1), if j ≤ m then bandProj U j v else 0 := by
  induction m using Fin.induction with
  | zero =>
    rw [Finset.sum_eq_single 0]
    · simp [bandProj_zero]
    · intro j _ hj
      have hnot : ¬ j ≤ 0 := fun h => hj (Fin.le_zero_iff.mp h)
      rw [ite_eq_right hnot]
    · intro h; exact absurd (Finset.mem_univ 0) h
  | succ k ih =>
    have hsplit : ∀ j : Fin (K + 1),
        (if j ≤ k.succ then bandProj U j v else 0) =
          (if j ≤ k.castSucc then bandProj U j v else 0) +
            (if j = k.succ then bandProj U j v else 0) := by
      intro j
      by_cases h1 : j ≤ k.castSucc
      · have hle : j ≤ k.succ := le_trans h1 (by change k.val ≤ k.val + 1; omega)
        have hne : j ≠ k.succ := by
          intro he; subst he
          have : k.val + 1 ≤ k.val := h1
          omega
        rw [ite_eq_left hle, ite_eq_left h1, ite_eq_right hne, add_zero]
      · by_cases h2 : j = k.succ
        · subst h2; rw [ite_eq_left le_rfl, ite_eq_right h1, ite_eq_left rfl, zero_add]
        · have hnot : ¬ j ≤ k.succ := by
            intro hle
            have h1' : k.val < j.val := not_le.mp h1
            have hle' : j.val ≤ k.val + 1 := hle
            have heq : j.val = k.val + 1 := by omega
            exact h2 (Fin.ext heq)
          rw [ite_eq_right hnot, ite_eq_right h1, ite_eq_right h2, add_zero]
    simp_rw [hsplit, Finset.sum_add_distrib]
    rw [← ih, Finset.sum_ite_eq' Finset.univ k.succ (fun j => bandProj U j v),
      ite_eq_left (Finset.mem_univ _), bandProj_succ]
    abel

lemma norm_sq_sub_starProjection_eq_tail {K : ℕ}
    (U : Fin (K + 1) → Submodule ℝ E) (hmono : Monotone U)
    (htop : U (Fin.last K) = ⊤) (m : Fin (K + 1)) (v : E) :
    ‖v - (U m).starProjection v‖ ^ 2 =
      ∑ j : Fin (K + 1), if m < j then ‖bandProj U j v‖ ^ 2 else 0 := by
  have hsum : ∑ j : Fin (K + 1), bandProj U j v = v := by
    rw [bandProj_sum_eq_last, htop]
    exact Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top
  have hsub : v - (U m).starProjection v =
      ∑ j : Fin (K + 1), if m < j then bandProj U j v else 0 := by
    calc v - (U m).starProjection v
        = (∑ j : Fin (K + 1), bandProj U j v) -
            (∑ j : Fin (K + 1), if j ≤ m then bandProj U j v else 0) := by
          rw [hsum, starProjection_eq_sum_bandProj_le]
      _ = ∑ j : Fin (K + 1), (bandProj U j v - if j ≤ m then bandProj U j v else 0) := by
          rw [← Finset.sum_sub_distrib]
      _ = ∑ j : Fin (K + 1), if m < j then bandProj U j v else 0 := by
          refine Finset.sum_congr rfl fun j _ => ?_
          by_cases hj : j ≤ m
          · rw [ite_eq_left hj, ite_eq_right (not_lt.mpr hj), sub_self]
          · rw [ite_eq_right hj, ite_eq_left (lt_of_not_ge hj), sub_zero]
  rw [hsub]
  have horth : ∀ a ∈ (Finset.univ : Finset (Fin (K + 1))),
      ∀ b ∈ (Finset.univ : Finset (Fin (K + 1))), a ≠ b →
        @inner ℝ E _ (if m < a then bandProj U a v else 0)
          (if m < b then bandProj U b v else 0) = 0 := by
    intro a _ b _ hab
    split_ifs
    · exact bandProj_inner_eq_zero U hmono v hab
    · simp
    · simp
    · simp
  rw [norm_sq_sum_orthogonal Finset.univ _ horth]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> simp

private lemma starProjection_map_isometry (S : Submodule ℝ E) (π : E ≃ₗᵢ[ℝ] E) (v : E) :
    (S.map π.toLinearMap).starProjection (π v) = π (S.starProjection v) := by
  apply (S.map π.toLinearMap).eq_starProjection_of_mem_of_inner_eq_zero
  · exact Submodule.mem_map_of_mem (S.starProjection_apply_mem v)
  · intro w hw
    rcases Submodule.mem_map.mp hw with ⟨u, hu, rfl⟩
    change @inner ℝ E _ (π v - π (S.starProjection v)) (π u) = 0
    rw [← map_sub, π.inner_map_map]
    exact S.starProjection_inner_eq_zero v u hu

end ParsevalBands

/-- Unbalanced `1 → 2 → 3` readout allocation `(1/4, 1/4, 1/2)`: preserves the represented
function (`1/4 + 1/4 + 1/2 = 1`) yet assigns unequal effective rates `1/4 ≠ 1/2`. -/
def unbalancedAlloc123 : Fin 3 → ℝ := ![1 / 4, 1 / 4, 1 / 2]

/-- **Theorem 1.2 (K-Stage Parseval Conservation, Unbalanced Exit Obstruction, and Permutation Equivariance)**:
1. For any monotone subspace filtration `U₀ ≤ ⋯ ≤ U_K = ⊤` on a finite-dimensional real inner
   product space `E`, the orthogonal band projections `Π_m` satisfy exact inversion, pairwise
   orthogonality, Parseval energy conservation `‖v‖² = ∑ m, ‖Π_m v‖²`, and exact tail energy.
2. Any linear isometry (in particular any hidden-unit permutation) `π : E ≃ₗᵢ[ℝ] E` preserves
   every Parseval band norm isometrically.
3. The unbalanced two-stage composition `1 → 2 → 3` (`unbalancedAlloc123 = ![1/4, 1/4, 1/2]`)
   sums to `1` (exact function preservation for both `tanh` and `relu`), yet under 1 step of plain
   finite-step SGD (`w'_j = w - η (a_j • g_w)`) with `η ≠ 0` and `g_w ≠ 0`, exits the uniform
   subspace `{w₀ = w₁ = w₂}` strictly on step 1 (`w'₂ ≠ w'₀`). -/
theorem theorem_1_2_parseval_and_unbalanced_exit
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (hmono : Monotone U) (htop : U (Fin.last K) = ⊤)
    (π : E ≃ₗᵢ[ℝ] E) {d_in : ℕ} :
    -- 1. Reconstruction, pairwise orthogonality, Parseval conservation, and tail identity
    (∀ v : E, ∑ m : Fin (K + 1), bandProj U m v = v) ∧
    (∀ (v : E) (j m : Fin (K + 1)), j ≠ m →
      @inner ℝ E _ (bandProj U j v) (bandProj U m v) = 0) ∧
    (∀ v : E, ‖v‖ ^ 2 = ∑ m : Fin (K + 1), ‖bandProj U m v‖ ^ 2) ∧
    (∀ (v : E) (m : Fin (K + 1)),
      ‖v - (U m).starProjection v‖ ^ 2 =
        ∑ j : Fin (K + 1), if m < j then ‖bandProj U j v‖ ^ 2 else 0) ∧
    -- 2. Permutation-orbit band isometry
    (∀ (v : E) (m : Fin (K + 1)),
      ‖bandProj (fun k => (U k).map π.toLinearMap) m (π v)‖ ^ 2 = ‖bandProj U m v‖ ^ 2) ∧
    -- 3. Unbalanced 1 → 2 → 3 strict step-1 exit for every η ≠ 0 and g_w ≠ 0
    ((∑ j : Fin 3, unbalancedAlloc123 j = 1) ∧
      ∀ (w g_w : Fin d_in → ℝ) (η : ℝ), η ≠ 0 → g_w ≠ 0 →
        w - (η * unbalancedAlloc123 2) • g_w ≠ w - (η * unbalancedAlloc123 0) • g_w) := by
  have hsum : ∀ v : E, ∑ m : Fin (K + 1), bandProj U m v = v := by
    intro v
    rw [bandProj_sum_eq_last, htop]
    exact Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top
  refine ⟨hsum, fun v j m hne => bandProj_inner_eq_zero U hmono v hne, ?_,
    fun v m => norm_sq_sub_starProjection_eq_tail U hmono htop m v, ?_, ?_⟩
  · intro v
    have horth : ∀ j ∈ (Finset.univ : Finset (Fin (K + 1))),
        ∀ m ∈ (Finset.univ : Finset (Fin (K + 1))), j ≠ m →
          @inner ℝ E _ (bandProj U j v) (bandProj U m v) = 0 :=
      fun j _ m _ hne => bandProj_inner_eq_zero U hmono v hne
    rw [← norm_sq_sum_orthogonal Finset.univ _ horth, hsum v]
  · intro v m
    have hmap : bandProj (fun k => (U k).map π.toLinearMap) m (π v) = π (bandProj U m v) := by
      cases m using Fin.cases with
      | zero =>
        rw [bandProj_zero, bandProj_zero]
        exact starProjection_map_isometry (U 0) π v
      | succ j =>
        rw [bandProj_succ, bandProj_succ, starProjection_map_isometry,
          starProjection_map_isometry, ← map_sub]
    rw [hmap, π.norm_map]
  · refine ⟨by simp [unbalancedAlloc123, Fin.sum_univ_three]; norm_num, ?_⟩
    intro w g_w η hη hgw heq
    have hdiff : (η * (unbalancedAlloc123 2 - unbalancedAlloc123 0)) • g_w = 0 := by
      have h1 : (η * unbalancedAlloc123 2) • g_w = (η * unbalancedAlloc123 0) • g_w := by
        have := congrArg (fun z => w - z) heq
        simpa [sub_sub_cancel] using this
      rw [mul_sub, sub_smul, h1, sub_self]
    have hcoeff : η * (unbalancedAlloc123 2 - unbalancedAlloc123 0) ≠ 0 := by
      have hrate : unbalancedAlloc123 2 - unbalancedAlloc123 0 = 1 / 4 := by
        simp [unbalancedAlloc123]; norm_num
      rw [hrate]
      exact mul_ne_zero hη (by norm_num)
    exact hgw ((smul_eq_zero.mp hdiff).resolve_left hcoeff)

end
end
end Paper.Ch1
