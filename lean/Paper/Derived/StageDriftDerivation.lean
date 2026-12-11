module

public import Paper.Math.Core.Base
public import Paper.Math.Ratchet.MinibatchBarrierRetention
public import Paper.Derived.PoolMeanExpectation
public import Paper.Derived.NoisyDilution
import Mathlib.Tactic

/-!
# Paper.Derived.StageDriftDerivation — Lemmas II.2, II.3, II.4

Self-contained Layer-2 formalization of **Lemmas II.2, II.3, II.4** (Layer-0 / pure Layer-2 imports only):
1. **Lemma II.2(a)**: General `C ≥ 3` multiclass CE coarse saturation tail (`((C - |S|) / |S|) * exp(-γ₀)`
   and single-anchor `(C - |S|) * exp(-γ₀)`), cross-superclass logit-Hessian block mass, `O(1)` unsplit
   sibling residual retention `1 / (1 + exp γ₁) ≤ 1 - p_y`, `|S| = 2` sibling probability bound, and the
   `C = 3, S = {1, 2}, γ₀ = γ₁ = 1` specialization.
2. **Lemma II.2(b)**: Explicit MSE failure counterexample (`mseLoss`, `mseLogitGrad`, constant second
   derivative `ℓ_sq'' ≡ 1`, and concrete contrast at `f^(A) = (0, 4, 4)`, `f^(B) = (-4, 0, 0)`,
   `f^(C) = (0, 1/2, 1/2)`).
3. **Lemma II.3**: Two-regime AM-GM / capped-tilting exponent (`am_gm_capped_tilting_exponent`) and
   wrapper `stage_am_gm_barrier_retention` around `minibatch_barrier_retention_lemma`.
4. **Lemma II.4**: `m_b`-independent `O(ρ) = O(|S_noisy|/n)` expected idiosyncratic drift cap via
   `expect_finitePool_batch_avg`, batch-hit dilution re-export via `noisy_exp_dilution_of_nonresonance`,
   1-Lipschitz ReLU bound, and deterministic non-memorization criterion (`m_noisy < 0`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Lemma II.2(a) — General `C ≥ 3` CE Coarse Saturation Release -/

private lemma exp_one_bounds : (2718 / 1000 : ℝ) ≤ Real.exp 1 ∧ Real.exp 1 < 3 := by
  have hge : (2718 / 1000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 7
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs; linarith
  have hlt : Real.exp 1 < 3 := by
    have h1 : (5 / 6 : ℝ) ≤ Real.exp (-(1 / 6 : ℝ)) := by linarith [Real.add_one_le_exp (-(1 / 6 : ℝ))]
    have hmul : Real.exp (1 / 6 : ℝ) * (5 / 6 : ℝ) ≤ 1 :=
      (mul_le_mul_of_nonneg_left h1 (Real.exp_pos _).le).trans_eq
        (by rw [← Real.exp_add]; norm_num)
    have hpow := pow_le_pow_left₀ (mul_nonneg (Real.exp_pos _).le (by norm_num)) hmul 6
    rw [mul_pow, one_pow, ← Real.exp_nat_mul, show ((6 : ℕ) : ℝ) * (1 / 6 : ℝ) = 1 by norm_num] at hpow
    linarith [show (5 / 6 : ℝ) ^ 6 = 15625 / 46656 by norm_num]
  exact ⟨hge, hlt⟩

private lemma exp_four_gt_54 : (54 : ℝ) < Real.exp 4 := by
  have h4 : Real.exp 4 = (Real.exp 1) ^ 4 := by
    rw [show (4 : ℝ) = ((4 : ℕ) : ℝ) * 1 by norm_num, Real.exp_nat_mul]
  rw [h4]
  have hpow := pow_le_pow_left₀ (by norm_num) exp_one_bounds.1 4
  have hnum : (54 : ℝ) < (2718 / 1000 : ℝ) ^ 4 := by norm_num
  linarith

private lemma finset_card_compl_eq {C : ℕ} (S : Finset (Fin C)) : Sᶜ.card = C - S.card := by
  have hdisj : Disjoint S Sᶜ := Finset.disjoint_left.mpr fun _ hx hxc => (Finset.mem_compl.mp hxc) hx
  have hunion : S ∪ Sᶜ = Finset.univ := by ext x; simp
  have hcard : S.card + Sᶜ.card = C := by
    rw [← Finset.card_union_of_disjoint hdisj, hunion, Finset.card_univ, Fintype.card_fin]
  omega

private lemma sum_univ_eq_sum_add_sum_compl {C : ℕ} (S : Finset (Fin C)) (f : Fin C → ℝ) :
    ∑ k : Fin C, f k = ∑ c ∈ S, f c + ∑ k ∈ Sᶜ, f k := by
  have hdisj : Disjoint S Sᶜ := Finset.disjoint_left.mpr fun _ hx hxc => (Finset.mem_compl.mp hxc) hx
  have hunion : S ∪ Sᶜ = Finset.univ := by ext x; simp
  rw [← hunion, Finset.sum_union hdisj]

/-- **Lemma II.2(a) (Exact Coarse Saturation Tail, `((C - |S|) / |S|) * exp (-γ₀)`)**:
If `S : Finset (Fin C)` is nonempty and `∀ c ∈ S, ∀ k ∉ S, γ₀ ≤ z c - z k`, then
`∑ k ∈ Sᶜ, vanillaSoftmax z k ≤ ((C - |S|) / |S|) * Real.exp (-γ₀)`. -/
theorem ce_coarse_saturation_tail_superclass {C : ℕ} (S : Finset (Fin C)) (z : Fin C → ℝ)
    {γ₀ : ℝ} (hS_ne : S.Nonempty) (hmargin : ∀ c ∈ S, ∀ k ∉ S, γ₀ ≤ z c - z k) :
    ∑ k ∈ Sᶜ, vanillaSoftmax z k ≤ (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ₀) := by
  have hS_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr hS_ne.card_pos
  have hZ_split := sum_univ_eq_sum_add_sum_compl S (fun k => Real.exp (z k))
  have hS_sum_pos : 0 < ∑ c ∈ S, Real.exp (z c) := Finset.sum_pos (fun c _ => Real.exp_pos (z c)) hS_ne
  have hSc_sum_nn : 0 ≤ ∑ k ∈ Sᶜ, Real.exp (z k) := Finset.sum_nonneg fun k _ => (Real.exp_pos (z k)).le
  have hpair : ∀ c ∈ S, ∀ k ∈ Sᶜ, Real.exp (z k) ≤ Real.exp (z c) * Real.exp (-γ₀) := fun c hc k hk => by
    have hm := hmargin c hc k (Finset.mem_compl.mp hk)
    exact (Real.exp_le_exp.mpr (by linarith)).trans_eq (Real.exp_add (z c) (-γ₀))
  have hcross : (S.card : ℝ) * ∑ k ∈ Sᶜ, Real.exp (z k) ≤
      ((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) * ∑ c ∈ S, Real.exp (z c) :=
    calc (S.card : ℝ) * ∑ k ∈ Sᶜ, Real.exp (z k)
        = ∑ _c ∈ S, ∑ k ∈ Sᶜ, Real.exp (z k) := by rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ c ∈ S, ∑ _k ∈ Sᶜ, (Real.exp (z c) * Real.exp (-γ₀)) :=
          Finset.sum_le_sum fun c hc => Finset.sum_le_sum fun k hk => hpair c hc k hk
      _ = ∑ c ∈ S, ((Sᶜ.card : ℝ) * (Real.exp (z c) * Real.exp (-γ₀))) :=
          Finset.sum_congr rfl fun _ _ => by rw [Finset.sum_const, nsmul_eq_mul]
      _ = ((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) * ∑ c ∈ S, Real.exp (z c) := by
          rw [finset_card_compl_eq S, Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
  have hratio : (∑ k ∈ Sᶜ, Real.exp (z k)) / (∑ c ∈ S, Real.exp (z c)) ≤
      (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ₀) := by
    rw [div_le_iff₀ hS_sum_pos]
    have h1 := (le_div_iff₀ hS_pos).mpr (by linarith :
      (∑ k ∈ Sᶜ, Real.exp (z k)) * (S.card : ℝ) ≤
        ((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) * ∑ c ∈ S, Real.exp (z c))
    linarith [show ((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) * (∑ c ∈ S, Real.exp (z c)) / (S.card : ℝ) =
      (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ₀) * ∑ c ∈ S, Real.exp (z c) by ring]
  calc ∑ k ∈ Sᶜ, vanillaSoftmax z k
      = (∑ k ∈ Sᶜ, Real.exp (z k)) / ∑ k : Fin C, Real.exp (z k) := by unfold vanillaSoftmax; rw [← Finset.sum_div]
    _ ≤ (∑ k ∈ Sᶜ, Real.exp (z k)) / ∑ c ∈ S, Real.exp (z c) :=
        div_le_div_of_nonneg_left hSc_sum_nn hS_sum_pos (by linarith)
    _ ≤ (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ₀) := hratio

/-- **Lemma II.2(a) (Single-Anchor Coarse Saturation Tail, `(C - |S|) * exp (-γ₀)`)**:
If `y ∈ S` and `∀ k ∉ S, γ₀ ≤ z y - z k`, then
`∑ k ∈ Sᶜ, vanillaSoftmax z k ≤ (C - |S|) * Real.exp (-γ₀)`. -/
theorem ce_coarse_saturation_tail_anchor {C : ℕ} (S : Finset (Fin C)) (z : Fin C → ℝ)
    (y : Fin C) (_hy : y ∈ S) {γ₀ : ℝ} (hmargin : ∀ k ∉ S, γ₀ ≤ z y - z k) :
    ∑ k ∈ Sᶜ, vanillaSoftmax z k ≤ ((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) := by
  have hZ_ge : Real.exp (z y) ≤ ∑ k : Fin C, Real.exp (z k) :=
    Finset.single_le_sum (fun k _ => (Real.exp_pos (z k)).le) (Finset.mem_univ y)
  have hSc_le : ∑ k ∈ Sᶜ, Real.exp (z k) ≤ ((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) * Real.exp (z y) :=
    (Finset.sum_le_sum fun k hk =>
      (Real.exp_le_exp.mpr (by linarith [hmargin k (Finset.mem_compl.mp hk)])).trans_eq
        (Real.exp_add (-γ₀) (z y))).trans_eq
      (by rw [Finset.sum_const, nsmul_eq_mul, finset_card_compl_eq S]; ring)
  have hSc_nn : 0 ≤ ∑ k ∈ Sᶜ, Real.exp (z k) := Finset.sum_nonneg fun k _ => (Real.exp_pos (z k)).le
  calc ∑ k ∈ Sᶜ, vanillaSoftmax z k
      = (∑ k ∈ Sᶜ, Real.exp (z k)) / ∑ k : Fin C, Real.exp (z k) := by unfold vanillaSoftmax; rw [← Finset.sum_div]
    _ ≤ (∑ k ∈ Sᶜ, Real.exp (z k)) / Real.exp (z y) := div_le_div_of_nonneg_left hSc_nn (Real.exp_pos (z y)) hZ_ge
    _ ≤ (((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) * Real.exp (z y)) / Real.exp (z y) :=
        div_le_div_of_nonneg_right hSc_le (Real.exp_pos (z y)).le
    _ = ((C - S.card : ℕ) : ℝ) * Real.exp (-γ₀) := by field_simp [(Real.exp_pos (z y)).ne']

/-- **Lemma II.2(a) (Cross-Superclass Logit-Hessian Block Mass)**:
`∑ c ∈ S, ∑ k ∈ Sᶜ, |-(p_c * p_k)| = p_S * p_{Sᶜ} ≤ ((C - |S|) / |S|) * exp (-γ₀)`. -/
theorem ce_cross_superclass_hessian_mass_le {C : ℕ} (S : Finset (Fin C)) (z : Fin C → ℝ)
    {γ₀ : ℝ} (hS_ne : S.Nonempty) (hmargin : ∀ c ∈ S, ∀ k ∉ S, γ₀ ≤ z c - z k) :
    (∑ c ∈ S, ∑ k ∈ Sᶜ, |-(vanillaSoftmax z c * vanillaSoftmax z k)| =
      (∑ c ∈ S, vanillaSoftmax z c) * (∑ k ∈ Sᶜ, vanillaSoftmax z k)) ∧
    ∑ c ∈ S, ∑ k ∈ Sᶜ, |-(vanillaSoftmax z c * vanillaSoftmax z k)| ≤
      (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ₀) := by
  have ⟨y, _⟩ := hS_ne
  have ⟨hpos, hsum1⟩ := (vanillaCELoss_properties z y).2.1
  have heq : ∑ c ∈ S, ∑ k ∈ Sᶜ, |-(vanillaSoftmax z c * vanillaSoftmax z k)| =
      (∑ c ∈ S, vanillaSoftmax z c) * (∑ k ∈ Sᶜ, vanillaSoftmax z k) := by
    calc ∑ c ∈ S, ∑ k ∈ Sᶜ, |-(vanillaSoftmax z c * vanillaSoftmax z k)|
        = ∑ c ∈ S, ∑ k ∈ Sᶜ, (vanillaSoftmax z c * vanillaSoftmax z k) :=
          Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun k _ => by
            rw [abs_neg, abs_of_pos (mul_pos (hpos c) (hpos k))]
      _ = ∑ c ∈ S, vanillaSoftmax z c * ∑ k ∈ Sᶜ, vanillaSoftmax z k :=
          Finset.sum_congr rfl fun _ _ => (Finset.mul_sum _ _ _).symm
      _ = (∑ c ∈ S, vanillaSoftmax z c) * ∑ k ∈ Sᶜ, vanillaSoftmax z k := (Finset.sum_mul _ _ _).symm
  have hpSc_nn : 0 ≤ ∑ k ∈ Sᶜ, vanillaSoftmax z k := Finset.sum_nonneg fun k _ => (hpos k).le
  have hpS_le : ∑ c ∈ S, vanillaSoftmax z c ≤ 1 := by
    linarith [sum_univ_eq_sum_add_sum_compl S (vanillaSoftmax z)]
  refine ⟨heq, heq.symm ▸ ?_⟩
  exact ((mul_le_mul_of_nonneg_right hpS_le hpSc_nn).trans_eq (one_mul _)).trans
    (ce_coarse_saturation_tail_superclass S z hS_ne hmargin)

/-- **Lemma II.2(a) (`O(1)` Unsplit Sibling Residual Retention)**:
For any unsplit sibling class `y' ≠ y` with `z y - z y' ≤ γ₁` (in particular `|z y - z y'| ≤ γ₁`),
`1 / (1 + Real.exp γ₁) ≤ 1 - vanillaSoftmax z y`. -/
theorem ce_unsplit_sibling_residual_ge {C : ℕ} (z : Fin C → ℝ)
    {y y' : Fin C} (hne : y' ≠ y) {γ₁ : ℝ} (hfine : z y - z y' ≤ γ₁) :
    1 / (1 + Real.exp γ₁) ≤ 1 - vanillaSoftmax z y := by
  set U : ℝ := ∑ k ∈ Finset.univ.erase y, Real.exp (z k)
  have hZ : Real.exp (z y) + U = ∑ k : Fin C, Real.exp (z k) :=
    Finset.add_sum_erase Finset.univ (fun k => Real.exp (z k)) (Finset.mem_univ y)
  have hU_ge : Real.exp (z y') ≤ U :=
    Finset.single_le_sum (fun k _ => (Real.exp_pos (z k)).le)
      (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ y'⟩)
  have hU_pos : 0 < U := lt_of_lt_of_le (Real.exp_pos (z y')) hU_ge
  have hZ_pos : 0 < Real.exp (z y) + U := add_pos (Real.exp_pos (z y)) hU_pos
  have h1sub : 1 - vanillaSoftmax z y = U / (Real.exp (z y) + U) := by
    unfold vanillaSoftmax; rw [← hZ]; field_simp [hZ_pos.ne']; ring
  have hmono : Real.exp (z y') / (Real.exp (z y) + Real.exp (z y')) ≤ U / (Real.exp (z y) + U) := by
    rw [div_le_div_iff₀ (add_pos (Real.exp_pos (z y)) (Real.exp_pos (z y'))) hZ_pos]
    nlinarith [Real.exp_pos (z y)]
  have hratio : 1 / (1 + Real.exp γ₁) ≤ Real.exp (z y') / (Real.exp (z y) + Real.exp (z y')) := by
    have heq : Real.exp (z y') / (Real.exp (z y) + Real.exp (z y')) = 1 / (1 + Real.exp (z y - z y')) := by
      rw [Real.exp_sub]
      field_simp [(Real.exp_pos (z y')).ne', (add_pos (Real.exp_pos (z y)) (Real.exp_pos (z y'))).ne']
      ring
    rw [heq]
    exact one_div_le_one_div_of_le (add_pos zero_lt_one (Real.exp_pos _))
      (add_le_add_right (Real.exp_le_exp.mpr hfine) 1)
  rw [h1sub]; exact le_trans hratio hmono

/-- Sibling probability lower bound when `S = {y, y'}` (`|S| = 2`):
`(1 - ((C - 2) / 2) * exp (-γ₀)) * (1 / (1 + exp γ₁)) ≤ vanillaSoftmax z y'`. -/
theorem ce_two_sibling_prob_ge {C : ℕ} (z : Fin C → ℝ)
    {y y' : Fin C} (hne : y' ≠ y) {γ₀ γ₁ : ℝ}
    (hcoarse : ∀ c ∈ ({y, y'} : Finset (Fin C)), ∀ k ∉ ({y, y'} : Finset (Fin C)), γ₀ ≤ z c - z k)
    (hfine : z y - z y' ≤ γ₁) :
    (1 - (((C - 2 : ℕ) : ℝ) / 2) * Real.exp (-γ₀)) * (1 / (1 + Real.exp γ₁)) ≤
      vanillaSoftmax z y' := by
  let S : Finset (Fin C) := {y, y'}
  have htail := ce_coarse_saturation_tail_superclass S z ⟨y, Finset.mem_insert_self y {y'}⟩ hcoarse
  rw [Finset.card_pair hne.symm] at htail
  have hsum1 : ∑ c : Fin C, vanillaSoftmax z c = 1 := (vanillaCELoss_properties z y).2.1.2
  have hpS_ge : 1 - (((C - 2 : ℕ) : ℝ) / 2) * Real.exp (-γ₀) ≤ ∑ c ∈ S, vanillaSoftmax z c := by
    simp only [Nat.cast_ofNat] at htail
    linarith [sum_univ_eq_sum_add_sum_compl S (vanillaSoftmax z)]
  have hZ_pos : 0 < ∑ k : Fin C, Real.exp (z k) :=
    lt_of_lt_of_le (Real.exp_pos (z y))
      (Finset.single_le_sum (fun k _ => (Real.exp_pos (z k)).le) (Finset.mem_univ y))
  have hden_pos : 0 < Real.exp (z y) + Real.exp (z y') := add_pos (Real.exp_pos (z y)) (Real.exp_pos (z y'))
  have hfactor : vanillaSoftmax z y' =
      (∑ c ∈ S, vanillaSoftmax z c) * (Real.exp (z y') / (Real.exp (z y) + Real.exp (z y'))) := by
    rw [show ∑ c ∈ S, vanillaSoftmax z c = vanillaSoftmax z y + vanillaSoftmax z y' from
      Finset.sum_pair hne.symm]
    unfold vanillaSoftmax; field_simp [hZ_pos.ne', hden_pos.ne']
  have hratio : 1 / (1 + Real.exp γ₁) ≤ Real.exp (z y') / (Real.exp (z y) + Real.exp (z y')) := by
    have heq : Real.exp (z y') / (Real.exp (z y) + Real.exp (z y')) = 1 / (1 + Real.exp (z y - z y')) := by
      rw [Real.exp_sub]; field_simp [(Real.exp_pos (z y')).ne', hden_pos.ne']; ring
    rw [heq]
    exact one_div_le_one_div_of_le (add_pos zero_lt_one (Real.exp_pos _))
      (add_le_add_right (Real.exp_le_exp.mpr hfine) 1)
  have hpS_nn : 0 ≤ ∑ c ∈ S, vanillaSoftmax z c :=
    Finset.sum_nonneg fun c _ => ((vanillaCELoss_properties z y).2.1.1 c).le
  rw [hfactor]
  exact (mul_le_mul_of_nonneg_right hpS_ge (by positivity)).trans (mul_le_mul_of_nonneg_left hratio hpS_nn)

/-- Concrete `C = 3, S = {1, 2}, γ₀ = γ₁ = 1` specialization of Lemma II.2(a):
`p_0 < 1 / 5`, `1 / 4 < 1 - p_1`, and `1 / 5 < p_2`. -/
theorem ce_three_class_unit_margin_release (z : Fin 3 → ℝ)
    (h10 : 1 ≤ z 1 - z 0) (h20 : 1 ≤ z 2 - z 0) (h12 : z 1 - z 2 ≤ 1) :
    vanillaSoftmax z 0 < 1 / 5 ∧ 1 / 4 < 1 - vanillaSoftmax z 1 ∧ 1 / 5 < vanillaSoftmax z 2 := by
  have he_gt : (5 / 2 : ℝ) < Real.exp 1 := by linarith [exp_one_bounds.1]
  have he_lt : Real.exp 1 < 3 := exp_one_bounds.2
  have hexp_neg : Real.exp (-1) < 2 / 5 := by
    rw [Real.exp_neg, inv_lt_comm₀ (Real.exp_pos 1) (by norm_num)]; linarith
  have hS_margin : ∀ c ∈ ({(1 : Fin 3), 2} : Finset (Fin 3)),
      ∀ k ∉ ({(1 : Fin 3), 2} : Finset (Fin 3)), (1 : ℝ) ≤ z c - z k := by
    intro c hc k hk
    have hk0 : k = 0 := by fin_cases k <;> simp_all
    subst hk0; simp only [Finset.mem_insert, Finset.mem_singleton] at hc
    rcases hc with rfl | rfl <;> assumption
  have htail := ce_coarse_saturation_tail_superclass ({(1 : Fin 3), 2} : Finset (Fin 3)) z ⟨1, by simp⟩ hS_margin
  rw [show ({(1 : Fin 3), 2} : Finset (Fin 3))ᶜ = {0} by decide, Finset.sum_singleton,
    show ({(1 : Fin 3), 2} : Finset (Fin 3)).card = 2 by decide,
    show (((3 - 2 : ℕ) : ℝ) / ((2 : ℕ) : ℝ)) = 1 / 2 by norm_num] at htail
  have hq : (1 / 4 : ℝ) < 1 / (1 + Real.exp 1) := by
    rw [div_lt_div_iff₀ (by norm_num) (by positivity)]; linarith
  have hres_ge := ce_unsplit_sibling_residual_ge z (by decide : (2 : Fin 3) ≠ 1) h12
  have hp2_ge := ce_two_sibling_prob_ge z (by decide : (2 : Fin 3) ≠ 1) hS_margin h12
  rw [show (((3 - 2 : ℕ) : ℝ) / 2) = 1 / 2 by norm_num] at hp2_ge
  exact ⟨by linarith, by linarith, by nlinarith⟩

/-! ## Section 2: Lemma II.2(b) — Explicit MSE Failure Counterexample -/

/-- Squared-error loss `ℓ_sq(f, y) = (1 / 2) * ∑_c (f_c - 1_{c = y})²` on `Fin C`. -/
def mseLoss {C : ℕ} (f : Fin C → ℝ) (y : Fin C) : ℝ :=
  (1 / 2 : ℝ) * ∑ c : Fin C, (f c - (if c = y then (1 : ℝ) else 0)) ^ 2

/-- Exact logit gradient of squared loss: `∇_f ℓ_sq(f, y)_c = f_c - 1_{c = y}`. -/
def mseLogitGrad {C : ℕ} (f : Fin C → ℝ) (y : Fin C) : Fin C → ℝ :=
  fun c => f c - (if c = y then (1 : ℝ) else 0)

/-- Exact first derivative of `mseLoss` along logit coordinate `c`. -/
theorem mseLoss_hasDerivAt {C : ℕ} (f : Fin C → ℝ) (y c : Fin C) :
    HasDerivAt (fun t : ℝ => mseLoss (Function.update f c t) y) (mseLogitGrad f y c) (f c) := by
  set target : Fin C → ℝ := fun k => if k = y then (1 : ℝ) else 0
  set rest : ℝ := ∑ k ∈ Finset.univ.erase c, (f k - target k) ^ 2
  have hfun : (fun t : ℝ => mseLoss (Function.update f c t) y) =
      fun t : ℝ => (1 / 2 : ℝ) * ((t - target c) ^ 2 + rest) := by
    funext t; unfold mseLoss; congr 1
    rw [← Finset.add_sum_erase Finset.univ (fun k => (Function.update f c t k - target k) ^ 2) (Finset.mem_univ c)]
    simp only [Function.update_self]; congr 1
    exact Finset.sum_congr rfl fun k hk => by simp [Function.update_of_ne (Finset.mem_erase.mp hk).1]
  rw [hfun]
  have hsq : HasDerivAt (fun t : ℝ => (t - target c) ^ 2) (2 * (f c - target c)) (f c) :=
    (((hasDerivAt_id' (f c)).sub_const (target c)).pow 2).congr_deriv (by norm_num)
  exact ((hsq.add_const rest).const_mul (1 / 2 : ℝ)).congr_deriv (by dsimp [mseLogitGrad, target]; ring)

/-- **Constant Unit Second Derivative of MSE (`ℓ_sq'' ≡ 1`)**:
Squared loss has constant second derivative `1` along every logit coordinate, independent of margin. -/
theorem mseLogitGrad_hasDerivAt_one {C : ℕ} (f : Fin C → ℝ) (y c : Fin C) :
    HasDerivAt (fun t : ℝ => mseLogitGrad (Function.update f c t) y c) 1 (f c) := by
  have hfun : (fun t : ℝ => mseLogitGrad (Function.update f c t) y c) =
      fun t : ℝ => t - (if c = y then (1 : ℝ) else 0) := by funext t; simp [mseLogitGrad]
  rw [hfun]; exact (hasDerivAt_id' (f c)).sub_const _

/-- **Lemma II.2(b) (Explicit MSE Failure Counterexample at `f^(A), f^(B), f^(C)`)**:
Contrasts CE saturation release against MSE coarse-margin erosion at `y = 1 : Fin 3` on
`f^(A) = (0, 4, 4)`, `f^(B) = (-4, 0, 0)`, and `f^(C) = (0, 1/2, 1/2)`. -/
theorem mse_failure_counterexample :
    let fA : Fin 3 → ℝ := ![0, 4, 4]
    let fB : Fin 3 → ℝ := ![-4, 0, 0]
    let fC : Fin 3 → ℝ := ![0, 1 / 2, 1 / 2]
    (vanillaSoftmax fA 0 < 1 / 100 ∧ vanillaCELogitGrad fA 1 1 < -(1 / 2) ∧
      49 / 100 < vanillaCELogitGrad fA 1 2 ∧
      109 < |vanillaCELogitGrad fA 1 1 - vanillaCELogitGrad fA 1 2| / |vanillaCELogitGrad fA 1 0| ∧
      mseLogitGrad fA 1 0 = 0 ∧ mseLogitGrad fA 1 1 + mseLogitGrad fA 1 2 = 7 ∧
      |mseLogitGrad fA 1 1 - mseLogitGrad fA 1 2| = 1) ∧
    (vanillaSoftmax fB 0 < 1 / 108 ∧ vanillaCELogitGrad fB 1 1 < -(1 / 2) ∧
      49 / 100 < vanillaCELogitGrad fB 1 2 ∧ mseLogitGrad fB 1 0 = -4 ∧
      |mseLogitGrad fB 1 1 - mseLogitGrad fB 1 2| = 1) ∧
    (mseLogitGrad fC 1 1 + mseLogitGrad fC 1 2 = 0 ∧ fC 1 - fC 0 = 1 / 2 ∧ fC 2 - fC 0 = 1 / 2) := by
  intro fA fB fC
  have he4 : (54 : ℝ) < Real.exp 4 := exp_four_gt_54
  have hZA : ∑ k : Fin 3, Real.exp (fA k) = 1 + 2 * Real.exp 4 := by
    rw [Fin.sum_univ_three]; dsimp [fA]; rw [Real.exp_zero]; ring
  have hZA_pos : 0 < 1 + 2 * Real.exp 4 := by linarith
  have hpA0 : vanillaSoftmax fA 0 = 1 / (1 + 2 * Real.exp 4) := by unfold vanillaSoftmax; rw [hZA]; dsimp [fA]; rw [Real.exp_zero]
  have hpA1 : vanillaSoftmax fA 1 = Real.exp 4 / (1 + 2 * Real.exp 4) := by unfold vanillaSoftmax; rw [hZA]; rfl
  have hpA2 : vanillaSoftmax fA 2 = Real.exp 4 / (1 + 2 * Real.exp 4) := by unfold vanillaSoftmax; rw [hZA]; rfl
  have hZB : ∑ k : Fin 3, Real.exp (fB k) = Real.exp (-4) + 2 := by
    rw [Fin.sum_univ_three]; dsimp [fB]; rw [Real.exp_zero]; ring
  have hZB_pos : 0 < Real.exp (-4) + 2 := by positivity
  have he_neg4_lt : Real.exp (-4) < 1 / 54 := by
    rw [Real.exp_neg, inv_lt_comm₀ (Real.exp_pos 4) (by norm_num)]; linarith
  have hpB0 : vanillaSoftmax fB 0 = Real.exp (-4) / (Real.exp (-4) + 2) := by unfold vanillaSoftmax; rw [hZB]; rfl
  have hpB1 : vanillaSoftmax fB 1 = 1 / (Real.exp (-4) + 2) := by unfold vanillaSoftmax; rw [hZB]; dsimp [fB]; rw [Real.exp_zero]
  have hpB2 : vanillaSoftmax fB 2 = 1 / (Real.exp (-4) + 2) := by unfold vanillaSoftmax; rw [hZB]; dsimp [fB]; rw [Real.exp_zero]
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · rw [hpA0, div_lt_div_iff₀ hZA_pos (by norm_num)]; linarith
  · unfold vanillaCELogitGrad; simp only [↓reduceIte, hpA1]
    rw [show Real.exp 4 / (1 + 2 * Real.exp 4) - 1 = -(1 + Real.exp 4) / (1 + 2 * Real.exp 4) by
      field_simp [hZA_pos.ne']; ring, show -(1 / 2 : ℝ) = (-1 : ℝ) / 2 by norm_num,
      div_lt_div_iff₀ hZA_pos (by norm_num)]; linarith
  · unfold vanillaCELogitGrad; simp only [show (2 : Fin 3) ≠ 1 by decide, ↓reduceIte, sub_zero, hpA2]
    rw [div_lt_div_iff₀ (by norm_num) hZA_pos]; linarith
  · unfold vanillaCELogitGrad
    simp only [↓reduceIte, show (2 : Fin 3) ≠ 1 by decide, show (0 : Fin 3) ≠ 1 by decide, sub_zero, hpA0, hpA1, hpA2]
    rw [show Real.exp 4 / (1 + 2 * Real.exp 4) - 1 - Real.exp 4 / (1 + 2 * Real.exp 4) = -1 by ring,
      abs_neg, abs_one, abs_of_pos (div_pos zero_lt_one hZA_pos), one_div_one_div]; linarith
  · simp [mseLogitGrad, fA]
  · simp [mseLogitGrad, fA]; norm_num
  · simp [mseLogitGrad, fA]
  · rw [hpB0, div_lt_div_iff₀ hZB_pos (by norm_num)]; linarith
  · unfold vanillaCELogitGrad; simp only [↓reduceIte, hpB1]
    rw [show 1 / (Real.exp (-4) + 2) - 1 = -(1 + Real.exp (-4)) / (Real.exp (-4) + 2) by
      field_simp [hZB_pos.ne']; ring, show -(1 / 2 : ℝ) = (-1 : ℝ) / 2 by norm_num,
      div_lt_div_iff₀ hZB_pos (by norm_num)]; linarith [Real.exp_pos (-4)]
  · unfold vanillaCELogitGrad; simp only [show (2 : Fin 3) ≠ 1 by decide, ↓reduceIte, sub_zero, hpB2]
    rw [div_lt_div_iff₀ (by norm_num) hZB_pos]; linarith
  · simp [mseLogitGrad, fB]
  · simp [mseLogitGrad, fB]
  · simp [mseLogitGrad, fC]; norm_num
  · simp [fC]
  · simp [fC]

/-! ## Section 3: Lemma II.3 — AM-GM Backward-Slicing Barrier Retention -/

/-- **Lemma II.3 (Two-Regime AM-GM / Capped-Tilting Exponent Bound)**:
For any `L ≥ 1`, `M_buf, μ_ret, η, G_m > 0`, `m_b ≥ 1`, and `λ_adm ≥ 2 * m_b * μ_ret / (η * G_m²)`,
there exists `lam ∈ (0, λ_adm]` achieving exponent `≤ -(m_b * μ_ret * M_buf / (2 * η * G_m²))`. -/
theorem am_gm_capped_tilting_exponent {M_buf μ_ret η G_m lam_adm : ℝ} {m_b L : ℕ}
    (hM : 0 < M_buf) (hμ : 0 < μ_ret) (hη : 0 < η) (hG : 0 < G_m) (hm : 1 ≤ m_b) (hL : 1 ≤ L)
    (hlam_adm : 2 * (m_b : ℝ) * μ_ret / (η * G_m ^ 2) ≤ lam_adm) :
    ∃ lam : ℝ, 0 < lam ∧ lam ≤ lam_adm ∧
      -lam * ((L : ℝ) * η * μ_ret + M_buf / 4) +
        lam ^ 2 * (L : ℝ) * η ^ 2 * G_m ^ 2 / (2 * (m_b : ℝ)) ≤
        -((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_m ^ 2)) := by
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hL)
  set D_L : ℝ := (L : ℝ) * η * μ_ret + M_buf / 4
  have hD_pos : 0 < D_L := by positivity
  set lam_opt : ℝ := (m_b : ℝ) * D_L / ((L : ℝ) * η ^ 2 * G_m ^ 2)
  by_cases hcase : lam_opt ≤ lam_adm
  · refine ⟨lam_opt, by positivity, hcase, ?_⟩
    have heq : -lam_opt * D_L + lam_opt ^ 2 * (L : ℝ) * η ^ 2 * G_m ^ 2 / (2 * (m_b : ℝ)) =
        -((m_b : ℝ) * D_L ^ 2 / (2 * (L : ℝ) * η ^ 2 * G_m ^ 2)) := by
      dsimp [lam_opt]; field_simp [hm_pos.ne', hL_pos.ne', hη.ne', hG.ne']; ring
    rw [heq]
    have hmul := mul_le_mul_of_nonneg_left (am_gm_excursion_exponent hM hμ hη hG hL) hm_pos.le
    linarith [show (m_b : ℝ) * (μ_ret * M_buf / (2 * η * G_m ^ 2)) =
        (m_b : ℝ) * μ_ret * M_buf / (2 * η * G_m ^ 2) by ring,
      show (m_b : ℝ) * ((M_buf / 4 + (L : ℝ) * (η * μ_ret)) ^ 2 / (2 * (L : ℝ) * (η * G_m) ^ 2)) =
        (m_b : ℝ) * D_L ^ 2 / (2 * (L : ℝ) * η ^ 2 * G_m ^ 2) by dsimp [D_L]; ring]
  · set lam_star : ℝ := 2 * (m_b : ℝ) * μ_ret / (η * G_m ^ 2)
    refine ⟨lam_star, by positivity, hlam_adm, ?_⟩
    exact (show -lam_star * D_L + lam_star ^ 2 * (L : ℝ) * η ^ 2 * G_m ^ 2 / (2 * (m_b : ℝ)) =
      -((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_m ^ 2)) by
      dsimp [lam_star, D_L]; field_simp [hm_pos.ne', hη.ne', hG.ne']; ring).le

open Classical in
/-- **Lemma II.3 (AM-GM Backward-Slicing Barrier Retention Wrapper)**:
Reuses `minibatch_barrier_retention_lemma` from `Paper.Math.Ratchet.MinibatchBarrierRetention`,
yielding `≤ (N² / 2) * exp (-(m_b * μ_ret * M_buf / (2 * η * G_m²)))`. -/
theorem stage_am_gm_barrier_retention
    {S : Type*} {n m_b N : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (step : ℕ → S → (Fin m_b → Fin n) → S) (θ₀ : S) (m : S → ℝ) (InCorridor : S → Prop)
    {γ₀ M_buf μ_ret η G_m G_step : ℝ}
    (hM : 0 < M_buf) (hM_le_γ₀ : M_buf ≤ γ₀) (hμ : 0 < μ_ret) (hη : 0 < η) (hG_m : 0 < G_m)
    (hstep_quarter : η * G_step ≤ M_buf / 4)
    (hcross_lb : ∀ (k : ℕ) (θ : S) (B : Fin m_b → Fin n),
      k < N → InCorridor θ → M_buf ≤ m θ → m (step k θ B) < M_buf → M_buf - η * G_step ≤ m (step k θ B))
    (haffine_lb : ∀ (k : ℕ) (θ : S), k < N → InCorridor θ → m θ < M_buf →
      ∃ (X : Fin n → ℝ) (c_curv : ℝ), (∀ u : Fin n, |X u| ≤ η * G_m) ∧
        (∀ B : Fin m_b → Fin n, (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ m (step k θ B) - m θ) ∧
        η * μ_ret ≤ ((n : ℝ)⁻¹ * ∑ u : Fin n, X u) - c_curv) :
    let Ω := Fin m_b → Fin n; let P : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n m_b
    let excursionFailEvent : Finset (Fin N → Ω) := Finset.univ.filter (fun ω : Fin N → Ω =>
      (∀ (t : ℕ) (ht : t ≤ N), InCorridor (prefixStochTraj step θ₀ ω t ht)) ∧
      ∃ (k : ℕ) (hk : k ≤ N), γ₀ ≤ m (prefixStochTraj step θ₀ ω k hk) ∧
        ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ N), k ≤ t₂ ∧ m (prefixStochTraj step θ₀ ω t₂ ht₂) ≤ M_buf / 2)
    ∑ ω ∈ excursionFailEvent, prodProb P N ω ≤
      ((N : ℝ) ^ 2 / 2) * Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_m ^ 2))) :=
  minibatch_barrier_retention_lemma hn hm step θ₀ m InCorridor hM hM_le_γ₀ hμ hη hG_m
    hstep_quarter hcross_lb haffine_lb

/-! ## Section 4: Lemma II.4 — `m_b`-Independent `O(ρ)` Idiosyncratic Drift Cap & Non-Memorization -/

/-- **Lemma II.4, Part 1 (`m_b`-Independent `O(ρ) = O(|S_noisy|/n)` Expected Idiosyncratic Drift Cap)**:
Under uniform i.i.d. mini-batch sampling (`finitePoolBatchProb n m_b`), if `g u = 0` for `u ∉ S_noisy`
and `|g u| ≤ L_noisy` for `u ∈ S_noisy`, then the expected mini-batch idiosyncratic increment
`Δζ(B) = -η * a * (1 / m_b) * ∑ s, g (B s)` is bounded **independently of `m_b`** by
`η * |a| * (|S_noisy| / n) * L_noisy`. -/
theorem noisy_idiosyncratic_drift_cap_mb_indep
    {n m_b : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (S_noisy : Finset (Fin n)) (g : Fin n → ℝ)
    {η a L_noisy : ℝ} (hη : 0 ≤ η) (_hL : 0 ≤ L_noisy)
    (hclean : ∀ u : Fin n, u ∉ S_noisy → g u = 0)
    (hnoisy : ∀ u : Fin n, u ∈ S_noisy → |g u| ≤ L_noisy) :
    |∑ B : (Fin m_b → Fin n), finitePoolBatchProb n m_b B *
        (-(η * a) * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, g (B s)))| ≤
      η * |a| * ((S_noisy.card : ℝ) / (n : ℝ)) * L_noisy := by
  have hexp : ∑ B : (Fin m_b → Fin n), finitePoolBatchProb n m_b B *
        ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, g (B s)) = (n : ℝ)⁻¹ * ∑ u : Fin n, g u := by
    simpa [smul_eq_mul] using expect_finitePool_batch_avg hn hm g
  have hpull : ∑ B : (Fin m_b → Fin n), finitePoolBatchProb n m_b B *
        (-(η * a) * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, g (B s))) =
      -(η * a) * ((n : ℝ)⁻¹ * ∑ u : Fin n, g u) := by
    calc ∑ B : (Fin m_b → Fin n), finitePoolBatchProb n m_b B *
            (-(η * a) * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, g (B s)))
        = ∑ B : (Fin m_b → Fin n), (-(η * a)) *
            (finitePoolBatchProb n m_b B * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, g (B s))) :=
          Finset.sum_congr rfl fun _ _ => by ring
      _ = -(η * a) * ∑ B : (Fin m_b → Fin n),
            finitePoolBatchProb n m_b B * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, g (B s)) :=
          (Finset.mul_sum _ _ _).symm
      _ = -(η * a) * ((n : ℝ)⁻¹ * ∑ u : Fin n, g u) := by rw [hexp]
  have hsum_eq : ∑ u : Fin n, g u = ∑ u ∈ S_noisy, g u := by
    rw [sum_univ_eq_sum_add_sum_compl S_noisy g]
    have hzero : ∑ u ∈ S_noisyᶜ, g u = 0 := Finset.sum_eq_zero fun u hu => hclean u (Finset.mem_compl.mp hu)
    linarith
  have hsum_abs : |∑ u : Fin n, g u| ≤ (S_noisy.card : ℝ) * L_noisy := by
    rw [hsum_eq]
    exact (Finset.abs_sum_le_sum_abs g S_noisy).trans
      ((Finset.sum_le_sum fun u hu => hnoisy u hu).trans_eq (by rw [Finset.sum_const, nsmul_eq_mul]))
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  rw [hpull, abs_mul, abs_neg, abs_mul, abs_of_nonneg hη, abs_mul, abs_of_pos (inv_pos.mpr hn_pos)]
  exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsum_abs (inv_pos.mpr hn_pos).le)
    (mul_nonneg hη (abs_nonneg a))).trans_eq (by field_simp [hn_pos.ne'])

/-- Re-exported batch-hit dilution bound from `Paper.Derived.NoisyDilution` for non-linear
batch-level observables `Δm : (Fin m_b → Fin n) → ℝ`. -/
theorem noisy_batch_hit_dilution_cap
    {n m_b : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (S_noisy : Finset (Fin n)) (Δm : (Fin m_b → Fin n) → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hclean : ∀ B : Fin m_b → Fin n, (∀ i : Fin m_b, B i ∉ S_noisy) → Δm B ≤ 0)
    (hnoisy : ∀ B : Fin m_b → Fin n, (∃ i : Fin m_b, B i ∈ S_noisy) → Δm B ≤ C) :
    ∑ B : Fin m_b → Fin n, finitePoolBatchProb n m_b B * Δm B ≤
      ((m_b : ℝ) * (S_noisy.card : ℝ) / (n : ℝ)) * C :=
  noisy_exp_dilution_of_nonresonance hn hm S_noisy Δm C hC hclean hnoisy

/-- 1-Lipschitz inequality for ReLU `z ↦ max 0 z` on `ℝ`. -/
lemma relu_abs_sub_le (a b : ℝ) : |max (0 : ℝ) a - max (0 : ℝ) b| ≤ |a - b| := by
  have h0 : 0 ≤ |a - b| := abs_nonneg (a - b)
  have h1 : a - b ≤ |a - b| := le_abs_self (a - b)
  have h2 : -(a - b) ≤ |a - b| := neg_le_abs (a - b)
  rcases le_total 0 a with ha | ha <;> rcases le_total 0 b with hb | hb <;>
    simp only [max_eq_left, max_eq_right, ha, hb] <;> rw [abs_le] <;> constructor <;> linarith

/-- **Lemma II.4, Part 3 (Deterministic Non-Memorization of Mislabeled Samples)**:
If `m_noisy ≤ -m_0 + 4 * A_max * (r_id * ζ_max + 2 * ε_cl * W_max)` with `γ_lo ≤ m_0` and
`4 * A_max * (r_id * ζ_max + 2 * ε_cl * W_max) < γ_lo`, then `m_noisy < 0`. -/
theorem noisy_sample_strict_non_memorization
    {m_noisy m_0 γ_lo A_max r_id ζ_max ε_cl W_max : ℝ}
    (hmargin : m_noisy ≤ -m_0 + 4 * A_max * (r_id * ζ_max + 2 * ε_cl * W_max))
    (hclean : γ_lo ≤ m_0) (hcap : 4 * A_max * (r_id * ζ_max + 2 * ε_cl * W_max) < γ_lo) :
    m_noisy < 0 := by
  linarith

end
end
end Paper.CoherentFitting
