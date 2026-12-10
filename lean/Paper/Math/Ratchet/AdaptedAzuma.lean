module

public import Paper.Math.Ratchet.HoeffdingProductMeasure
import Mathlib.Tactic

/-!
# Paper.Math.Ratchet.AdaptedAzuma — Adapted Multi-Step Azuma–Hoeffding Concentration

Provides `adapted_azuma_hoeffding_mgf_le` and `adapted_azuma_hoeffding_lower_tail`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Adapted Multi-Step Azuma–Hoeffding MGF Bound (`adapted_azuma_hoeffding_mgf_le`)**:
By induction on horizon `N : ℕ`, for any adapted step-increment family
`Y : Fin N → (Fin N → Ω) → ℝ` where `Y k ω` depends only on `ω 0, ..., ω k`, and at every step
`k` and prefix `ω_pre`, the conditional draw `u ↦ Y k (Function.update ω_pre k u)` lies in an
interval `[a, b]` of width `b - a ≤ 2 * R_step` (`0 ≤ R_step`) with conditional expectation
`≥ μ_step`, the centered MGF telescopes step-by-step:
`∑ ω : Fin N → Ω, prodProb p N ω * exp (-lam * ∑ k, (Y k ω - μ_step)) ≤ exp (N * lam^2 * R_step^2 / 2)`. -/
theorem adapted_azuma_hoeffding_mgf_le
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (p : Ω → ℝ) (hp_nn : ∀ ω : Ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    {N : ℕ} (Y : Fin N → (Fin N → Ω) → ℝ)
    {μ_step R_step lam : ℝ} (hR : 0 ≤ R_step) (hlam : 0 ≤ lam)
    (hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → Ω),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂)
    (hcond : ∀ (k : Fin N) (ω_pre : Fin N → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y k (Function.update ω_pre k u) ∧ Y k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, p u * Y k (Function.update ω_pre k u)) :
    ∑ ω : Fin N → Ω,
      prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) ≤
      Real.exp ((N : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := by
  have hnonempty : Nonempty Ω := by
    by_contra hne
    rw [not_nonempty_iff] at hne
    have h0 : (∑ ω : Ω, p ω) = 0 := Finset.sum_of_isEmpty _
    linarith
  rcases Classical.choice hnonempty with ω₀
  induction N with
  | zero =>
    simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, Real.exp_zero, mul_one,
      Nat.cast_zero, zero_mul, zero_div]
    rw [prodProb_sum_eq_one hp_sum 0]
  | succ M ih =>
    let Y_init : Fin M → (Fin M → Ω) → ℝ :=
      fun k ω_init => Y k.castSucc (snocSeq ω_init ω₀)
    have hY_cast_indep : ∀ (k : Fin M) (ω_init : Fin M → Ω) (ω_last : Ω),
        Y k.castSucc (snocSeq ω_init ω_last) = Y_init k ω_init := by
      intro k ω_init ω_last
      apply hadapt k.castSucc
      intro j hj
      have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
      dsimp [snocSeq]
      simp [hj_lt]
    have hadapt_init : ∀ (k : Fin M) (ω₁ ω₂ : Fin M → Ω),
        (∀ j : Fin M, j.val ≤ k.val → ω₁ j = ω₂ j) → Y_init k ω₁ = Y_init k ω₂ := by
      intro k ω₁ ω₂ hEq
      dsimp [Y_init]
      apply hadapt k.castSucc
      intro j hj
      have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
      dsimp [snocSeq]
      simp only [hj_lt, ↓reduceDIte]
      exact hEq ⟨j.val, hj_lt⟩ hj
    have hupdate_cast : ∀ (k : Fin M) (ω_init : Fin M → Ω) (u : Ω),
        Y_init k (Function.update ω_init k u) =
          Y k.castSucc (Function.update (snocSeq ω_init ω₀) k.castSucc u) := by
      intro k ω_init u
      dsimp [Y_init]
      apply hadapt k.castSucc
      intro j hj
      have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
      by_cases hjk : j.val = k.val
      · have hj_eq : j = k.castSucc := Fin.ext hjk
        have hfin_eq : (⟨j.val, hj_lt⟩ : Fin M) = k := Fin.ext hjk
        rw [hj_eq, Function.update_self]
        dsimp [snocSeq]
        simp [k.isLt]
      · have hj_ne : j ≠ k.castSucc := fun h => hjk (congrArg Fin.val h)
        have hfin_ne : (⟨j.val, hj_lt⟩ : Fin M) ≠ k := fun h => hjk (congrArg Fin.val h)
        rw [Function.update_of_ne hj_ne]
        dsimp [snocSeq]
        simp [hj_lt, Function.update_of_ne hfin_ne]
    have hcond_init : ∀ (k : Fin M) (ω_init : Fin M → Ω),
        ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
          (∀ u : Ω, a ≤ Y_init k (Function.update ω_init k u) ∧
            Y_init k (Function.update ω_init k u) ≤ b) ∧
          μ_step ≤ ∑ u : Ω, p u * Y_init k (Function.update ω_init k u) := by
      intro k ω_init
      obtain ⟨a, b, hba, hbounds, hdrift⟩ := hcond k.castSucc (snocSeq ω_init ω₀)
      refine ⟨a, b, hba, fun u => ?_, ?_⟩
      · rw [hupdate_cast]
        exact hbounds u
      · simp_rw [hupdate_cast]
        exact hdrift
    have hih := ih Y_init hadapt_init hcond_init
    have hupdate_last : ∀ (ω_init : Fin M → Ω) (u : Ω),
        Function.update (snocSeq ω_init ω₀) (Fin.last M) u = snocSeq ω_init u := by
      intro ω_init u
      funext j
      by_cases hj : j.val < M
      · have hj_ne : j ≠ Fin.last M := by
          intro h
          have : j.val = M := congrArg Fin.val h
          omega
        rw [Function.update_of_ne hj_ne]
        dsimp [snocSeq]
        simp [hj]
      · have hj_eq : j = Fin.last M := by
          apply Fin.ext
          dsimp [Fin.last]
          omega
        rw [hj_eq, Function.update_self, snocSeq_last]
    have hlast_step : ∀ ω_init : Fin M → Ω,
        ∑ u : Ω, p u * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init u) - μ_step)) ≤
          Real.exp (lam ^ 2 * R_step ^ 2 / 2) := by
      intro ω_init
      obtain ⟨a, b, hba, hbounds, hdrift⟩ := hcond (Fin.last M) (snocSeq ω_init ω₀)
      simp_rw [hupdate_last] at hbounds hdrift
      exact hoeffding_one_step_mgf_le p hp_nn hp_sum
        (fun u => Y (Fin.last M) (snocSeq ω_init u)) hR hba
        (fun u => (hbounds u).1) (fun u => (hbounds u).2) hdrift hlam
    rw [← Equiv.sum_comp (snocEquiv M Ω), Fintype.sum_prod_type]
    have hfactor : ∀ ω_init : Fin M → Ω,
        (∑ u : Ω,
          prodProb p (M + 1) (snocSeq ω_init u) *
            Real.exp (-lam * ∑ k : Fin (M + 1), (Y k (snocSeq ω_init u) - μ_step))) =
          (prodProb p M ω_init *
            Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            (∑ u : Ω, p u * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init u) - μ_step))) := by
      intro ω_init
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun u _ => ?_
      rw [prodProb_snocSeq, Fin.sum_univ_castSucc]
      have hprefix_eq :
          ∑ k : Fin M, (Y k.castSucc (snocSeq ω_init u) - μ_step) =
            ∑ k : Fin M, (Y_init k ω_init - μ_step) :=
        Finset.sum_congr rfl fun k _ => by rw [hY_cast_indep]
      rw [hprefix_eq, mul_add, Real.exp_add]
      ring
    dsimp [snocEquiv]
    simp_rw [hfactor]
    calc ∑ ω_init : Fin M → Ω,
          (prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            (∑ u : Ω, p u * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init u) - μ_step)))
        ≤ ∑ ω_init : Fin M → Ω,
            (prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
              Real.exp (lam ^ 2 * R_step ^ 2 / 2) := by
          refine Finset.sum_le_sum fun ω_init _ => ?_
          exact mul_le_mul_of_nonneg_left (hlast_step ω_init)
            (mul_nonneg (prodProb_nonneg hp_nn M ω_init) (Real.exp_pos _).le)
      _ = (∑ ω_init : Fin M → Ω,
            prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            Real.exp (lam ^ 2 * R_step ^ 2 / 2) := (Finset.sum_mul _ _ _).symm
      _ ≤ Real.exp ((M : ℝ) * lam ^ 2 * R_step ^ 2 / 2) *
            Real.exp (lam ^ 2 * R_step ^ 2 / 2) :=
          mul_le_mul_of_nonneg_right hih (Real.exp_pos _).le
      _ = Real.exp (((M + 1 : ℕ) : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := by
          rw [← Real.exp_add]
          congr 1
          push_cast
          ring

/-- **Adapted Multi-Step Azuma–Hoeffding Exponential Lower-Tail Bound
(`adapted_azuma_hoeffding_lower_tail`)**:
Optimizes `lam := Δ_tot / (N * R_step^2) ≥ 0` in `adapted_azuma_hoeffding_mgf_le` to bound the
probability of any lower-tail deviation `∑ k, Y k ω ≤ N * μ_step - Δ_tot` by
`exp (- Δ_tot^2 / (2 * N * R_step^2))`. -/
theorem adapted_azuma_hoeffding_lower_tail
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (p : Ω → ℝ) (hp_nn : ∀ ω : Ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    {N : ℕ} (hN : 1 ≤ N) (Y : Fin N → (Fin N → Ω) → ℝ)
    {μ_step R_step Δ_tot : ℝ} (hR : 0 < R_step) (hΔ : 0 ≤ Δ_tot)
    (hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → Ω),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂)
    (hcond : ∀ (k : Fin N) (ω_pre : Fin N → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y k (Function.update ω_pre k u) ∧ Y k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, p u * Y k (Function.update ω_pre k u))
    (E_fail : Finset (Fin N → Ω))
    (hE_fail : ∀ ω ∈ E_fail, ∑ k : Fin N, Y k ω ≤ (N : ℝ) * μ_step - Δ_tot) :
    ∑ ω ∈ E_fail, prodProb p N ω ≤
      Real.exp (-(Δ_tot ^ 2 / (2 * (N : ℝ) * R_step ^ 2))) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hden_pos : 0 < (N : ℝ) * R_step ^ 2 := mul_pos hN_pos (sq_pos_of_pos hR)
  set lam : ℝ := Δ_tot / ((N : ℝ) * R_step ^ 2)
  have hlam_nn : 0 ≤ lam := div_nonneg hΔ hden_pos.le
  have hmgf := adapted_azuma_hoeffding_mgf_le p hp_nn hp_sum Y hR.le hlam_nn hadapt hcond
  have hmarkov_pt : ∀ ω ∈ E_fail,
      prodProb p N ω * Real.exp (lam * Δ_tot) ≤
        prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) := by
    intro ω hω
    apply mul_le_mul_of_nonneg_left _ (prodProb_nonneg hp_nn N ω)
    apply Real.exp_le_exp.mpr
    have hsum_sub :
        ∑ k : Fin N, (Y k ω - μ_step) = (∑ k : Fin N, Y k ω) - (N : ℝ) * μ_step := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
    have hdev : Δ_tot ≤ -(∑ k : Fin N, (Y k ω - μ_step)) := by
      rw [hsum_sub]
      linarith [hE_fail ω hω]
    have hmul := mul_le_mul_of_nonneg_left hdev hlam_nn
    linarith
  have hmarkov :
      (∑ ω ∈ E_fail, prodProb p N ω) * Real.exp (lam * Δ_tot) ≤
        Real.exp ((N : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := by
    calc (∑ ω ∈ E_fail, prodProb p N ω) * Real.exp (lam * Δ_tot)
        = ∑ ω ∈ E_fail, prodProb p N ω * Real.exp (lam * Δ_tot) := Finset.sum_mul _ _ _
      _ ≤ ∑ ω ∈ E_fail, prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) :=
          Finset.sum_le_sum hmarkov_pt
      _ ≤ ∑ ω : Fin N → Ω,
            prodProb p N ω * Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) :=
          Finset.sum_le_univ_sum_of_nonneg fun ω =>
            mul_nonneg (prodProb_nonneg hp_nn N ω) (Real.exp_pos _).le
      _ ≤ Real.exp ((N : ℝ) * lam ^ 2 * R_step ^ 2 / 2) := hmgf
  have hshift := mul_le_mul_of_nonneg_right hmarkov (Real.exp_pos (-(lam * Δ_tot))).le
  rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one] at hshift
  refine hshift.trans ?_
  rw [← Real.exp_add]
  apply Real.exp_le_exp.mpr
  dsimp [lam]
  have hEq :
      (N : ℝ) * (Δ_tot / ((N : ℝ) * R_step ^ 2)) ^ 2 * R_step ^ 2 / 2 +
          -(Δ_tot / ((N : ℝ) * R_step ^ 2) * Δ_tot) =
        -(Δ_tot ^ 2 / (2 * (N : ℝ) * R_step ^ 2)) := by
    field_simp [hN_pos.ne', hR.ne']
    ring
  linarith

end
end
end Paper.CoherentFitting
