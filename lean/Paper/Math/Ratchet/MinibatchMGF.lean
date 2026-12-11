module

public import Paper.Math.Ratchet.AdaptedAzuma
import Mathlib.Tactic

/-!
# Paper.Math.Ratchet.MinibatchMGF — Finite-Pool Minibatch Hoeffding MGF & Adapted Tail

Provides `minibatch_avg_mgf_le`, `minibatch_lower_tail_of_affine_lb`,
`adapted_minibatch_azuma_hoeffding_mgf_le`, and
`adapted_minibatch_azuma_hoeffding_lower_tail`, tightening the single-step radius from `R`
to `R / √m_b` under uniform i.i.d. mini-batch sampling `Paper.Ch5.finitePoolBatchProb n m_b`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma batchProb_nonneg {n m_b : ℕ} (hn : 0 < n) (B : Fin m_b → Fin n) :
    0 ≤ Paper.Ch5.finitePoolBatchProb n m_b B :=
  inv_nonneg.mpr (pow_pos (Nat.cast_pos.mpr hn) m_b).le

private lemma batchProb_sum_eq_one {n m_b : ℕ} (hn : 0 < n) :
    ∑ B : Fin m_b → Fin n, Paper.Ch5.finitePoolBatchProb n m_b B = 1 := by
  have hnm : (0 : ℝ) < (n : ℝ) ^ m_b := pow_pos (Nat.cast_pos.mpr hn) m_b
  dsimp [Paper.Ch5.finitePoolBatchProb]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  simp [Nat.cast_pow, mul_inv_cancel₀ hnm.ne']

/-- **Minibatch Average MGF Bound (`minibatch_avg_mgf_le`)**:
Factoring `Paper.Ch5.finitePoolBatchProb n m_b` via `Fintype.prod_sum` and applying
`hoeffding_one_step_mgf_le` at `lam / m_b` yields the effective radius `R / √m_b`. -/
theorem minibatch_avg_mgf_le
    {n m_b : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (X : Fin n → ℝ) {R μ lam : ℝ} (hR : 0 < R)
    (hX : ∀ u : Fin n, |X u| ≤ R) (hμ : μ ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u) (hlam : 0 ≤ lam) :
    ∑ B : Fin m_b → Fin n, Paper.Ch5.finitePoolBatchProb n m_b B *
        Real.exp (-lam * (((m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r)) - μ)) ≤
      Real.exp (lam ^ 2 * (R / Real.sqrt (m_b : ℝ)) ^ 2 / 2) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hterm : ∀ B : Fin m_b → Fin n, Paper.Ch5.finitePoolBatchProb n m_b B *
        Real.exp (-lam * (((m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r)) - μ)) =
      ∏ r : Fin m_b, ((n : ℝ)⁻¹ * Real.exp (-(lam / (m_b : ℝ)) * (X (B r) - μ))) := by
    intro B
    have hprob : Paper.Ch5.finitePoolBatchProb n m_b B = ∏ _r : Fin m_b, (n : ℝ)⁻¹ := by
      dsimp [Paper.Ch5.finitePoolBatchProb]
      rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, inv_pow]
    have harg : -lam * (((m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r)) - μ) =
        ∑ r : Fin m_b, (-(lam / (m_b : ℝ)) * (X (B r) - μ)) := by
      rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      field_simp [hm_pos.ne']
    rw [hprob, harg, Real.exp_sum, ← Finset.prod_mul_distrib]
  simp_rw [hterm]
  rw [← Fintype.prod_sum (fun (_ : Fin m_b) (u : Fin n) =>
    (n : ℝ)⁻¹ * Real.exp (-(lam / (m_b : ℝ)) * (X u - μ)))]
  rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have hp_nn : ∀ _u : Fin n, (0 : ℝ) ≤ (n : ℝ)⁻¹ := fun _ => inv_nonneg.mpr hn_pos.le
  have hp_sum : ∑ _u : Fin n, (n : ℝ)⁻¹ = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hn_pos.ne']
  have h1 := hoeffding_one_step_mgf_le (fun _ : Fin n => (n : ℝ)⁻¹) hp_nn hp_sum X hR.le
    (by linarith : R - (-R) ≤ 2 * R) (fun u => (abs_le.mp (hX u)).1) (fun u => (abs_le.mp (hX u)).2)
    (by rw [← Finset.mul_sum]; exact hμ : μ ≤ ∑ u : Fin n, (n : ℝ)⁻¹ * X u)
    (div_nonneg hlam hm_pos.le)
  have hpow := pow_le_pow_left₀
    (Finset.sum_nonneg fun u _ => mul_nonneg (hp_nn u) (Real.exp_pos _).le) h1 m_b
  refine hpow.trans_eq ?_
  rw [← Real.exp_nat_mul]; congr 1
  simp_rw [div_pow, Real.sq_sqrt hm_pos.le]; field_simp [hm_pos.ne']

/-- **Minibatch MGF Bound Under Affine Curvature Lower Bound (`minibatch_lower_tail_of_affine_lb`)**:
For any increment `Y` with `(m_b : ℝ)⁻¹ * ∑ r, X (B r) - c_curv ≤ Y B`, the shifted MGF
centered at `μ - c_curv` inherits the same `R / √m_b` bound. -/
theorem minibatch_lower_tail_of_affine_lb
    {n m_b : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (X : Fin n → ℝ) {R μ : ℝ} (hR : 0 < R)
    (hX : ∀ u : Fin n, |X u| ≤ R) (hμ : μ ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u)
    (c_curv : ℝ) (Y : (Fin m_b → Fin n) → ℝ)
    (hY : ∀ B : Fin m_b → Fin n, (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ Y B)
    {lam : ℝ} (hlam : 0 ≤ lam) :
    ∑ B : Fin m_b → Fin n,
      Paper.Ch5.finitePoolBatchProb n m_b B * Real.exp (-lam * (Y B - (μ - c_curv))) ≤
      Real.exp (lam ^ 2 * (R / Real.sqrt (m_b : ℝ)) ^ 2 / 2) := by
  refine (Finset.sum_le_sum fun B _ => mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_)
    (batchProb_nonneg hn B)).trans (minibatch_avg_mgf_le hn hm X hR hX hμ hlam)
  have hdiff : ((m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r)) - μ ≤ Y B - (μ - c_curv) := by
    linarith [hY B]
  linarith [mul_le_mul_of_nonneg_left hdiff hlam]

/-- **Adapted Multi-Step Minibatch Azuma–Hoeffding MGF Bound
(`adapted_minibatch_azuma_hoeffding_mgf_le`)**:
Inductive MGF bound over `N` steps of uniform mini-batch draws `Fin m_b → Fin n`. -/
theorem adapted_minibatch_azuma_hoeffding_mgf_le
    {n m_b N : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (Y : Fin N → (Fin N → (Fin m_b → Fin n)) → ℝ)
    {μ_step R lam : ℝ} (hR : 0 < R) (hlam : 0 ≤ lam)
    (hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → (Fin m_b → Fin n)),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂)
    (hcond : ∀ (k : Fin N) (ω_pre : Fin N → (Fin m_b → Fin n)),
      ∃ (X : Fin n → ℝ) (c_curv : ℝ),
        (∀ u : Fin n, |X u| ≤ R) ∧ μ_step ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u - c_curv ∧
        (∀ B : Fin m_b → Fin n,
          (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ Y k (Function.update ω_pre k B))) :
    ∑ ω : Fin N → (Fin m_b → Fin n),
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N ω *
        Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) ≤
      Real.exp ((N : ℝ) * lam ^ 2 * (R / Real.sqrt (m_b : ℝ)) ^ 2 / 2) := by
  let Ω := Fin m_b → Fin n
  let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n m_b
  let B₀ : Ω := fun _ => ⟨0, hn⟩
  induction N with
  | zero =>
    simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, Real.exp_zero, mul_one,
      Nat.cast_zero, zero_mul, zero_div]
    rw [prodProb_sum_eq_one (batchProb_sum_eq_one hn) 0]
  | succ M ih =>
    let Y_init : Fin M → (Fin M → Ω) → ℝ := fun k ω_init => Y k.castSucc (snocSeq ω_init B₀)
    have hY_cast_indep : ∀ (k : Fin M) (ω_init : Fin M → Ω) (B_last : Ω),
        Y k.castSucc (snocSeq ω_init B_last) = Y_init k ω_init := fun k ω_init _ =>
      hadapt k.castSucc _ _ fun j hj => by
        have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt; simp [snocSeq, hj_lt]
    have hadapt_init : ∀ (k : Fin M) (ω₁ ω₂ : Fin M → Ω),
        (∀ j : Fin M, j.val ≤ k.val → ω₁ j = ω₂ j) → Y_init k ω₁ = Y_init k ω₂ :=
      fun k ω₁ ω₂ hEq => hadapt k.castSucc _ _ fun j hj => by
        have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
        simp only [snocSeq, hj_lt, ↓reduceDIte]; exact hEq ⟨j.val, hj_lt⟩ hj
    have hupdate_cast : ∀ (k : Fin M) (ω_init : Fin M → Ω) (B : Ω),
        Y_init k (Function.update ω_init k B) =
          Y k.castSucc (Function.update (snocSeq ω_init B₀) k.castSucc B) :=
      fun k ω_init B => hadapt k.castSucc _ _ fun j hj => by
        have hj_lt : j.val < M := lt_of_le_of_lt hj k.isLt
        by_cases hjk : j.val = k.val
        · rw [show j = k.castSucc from Fin.ext hjk, Function.update_self]
          dsimp [snocSeq]; simp [k.isLt]
        · have hj_ne : j ≠ k.castSucc := fun h => hjk (congrArg Fin.val h)
          have hfin_ne : (⟨j.val, hj_lt⟩ : Fin M) ≠ k := fun h => hjk (congrArg Fin.val h)
          rw [Function.update_of_ne hj_ne]; dsimp [snocSeq]
          simp [hj_lt, Function.update_of_ne hfin_ne]
    have hcond_init : ∀ (k : Fin M) (ω_init : Fin M → Ω),
        ∃ (X : Fin n → ℝ) (c_curv : ℝ), (∀ u : Fin n, |X u| ≤ R) ∧
          μ_step ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u - c_curv ∧
          (∀ B : Ω, (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤
            Y_init k (Function.update ω_init k B)) := fun k ω_init => by
      obtain ⟨X, c_curv, hX, hdrift, hlb⟩ := hcond k.castSucc (snocSeq ω_init B₀)
      exact ⟨X, c_curv, hX, hdrift, fun B => by rw [hupdate_cast]; exact hlb B⟩
    have hih := ih Y_init hadapt_init hcond_init
    have hupdate_last : ∀ (ω_init : Fin M → Ω) (B : Ω),
        Function.update (snocSeq ω_init B₀) (Fin.last M) B = snocSeq ω_init B := fun ω_init B => by
      funext j; by_cases hj : j.val < M
      · rw [Function.update_of_ne (fun h => by have : j.val = M := congrArg Fin.val h; omega)]
        dsimp [snocSeq]; simp [hj]
      · rw [show j = Fin.last M from Fin.ext (by dsimp [Fin.last]; omega),
          Function.update_self, snocSeq_last]
    have hlast_step : ∀ ω_init : Fin M → Ω,
        ∑ B : Ω, p B * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init B) - μ_step)) ≤
          Real.exp (lam ^ 2 * (R / Real.sqrt (m_b : ℝ)) ^ 2 / 2) := fun ω_init => by
      obtain ⟨X, c_curv, hX, hdrift, hlb⟩ := hcond (Fin.last M) (snocSeq ω_init B₀)
      simp_rw [hupdate_last] at hlb
      have hmgf1 := minibatch_lower_tail_of_affine_lb hn hm X hR hX (μ := μ_step + c_curv)
        (by linarith) c_curv
        (fun B => Y (Fin.last M) (snocSeq ω_init B)) hlb hlam
      have hsub : μ_step + c_curv - c_curv = μ_step := by ring
      rwa [hsub] at hmgf1
    rw [← Equiv.sum_comp (snocEquiv M Ω), Fintype.sum_prod_type]
    have hfactor : ∀ ω_init : Fin M → Ω,
        (∑ B : Ω, prodProb p (M + 1) (snocSeq ω_init B) *
            Real.exp (-lam * ∑ k : Fin (M + 1), (Y k (snocSeq ω_init B) - μ_step))) =
          (prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            (∑ B : Ω, p B * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init B) - μ_step))) := by
      intro ω_init; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun B _ => ?_
      rw [prodProb_snocSeq, Fin.sum_univ_castSucc]
      have hprefix_eq : ∑ k : Fin M, (Y k.castSucc (snocSeq ω_init B) - μ_step) =
          ∑ k : Fin M, (Y_init k ω_init - μ_step) :=
        Finset.sum_congr rfl fun k _ => by rw [hY_cast_indep]
      rw [hprefix_eq, mul_add, Real.exp_add]; ring
    have hsnoc : ∀ x : (Fin M → Ω) × Ω, snocEquiv M Ω x = snocSeq x.1 x.2 := fun _ => rfl
    dsimp only [p] at hfactor hlast_step
    simp_rw [hsnoc, hfactor]
    have hstep1 : ∑ ω_init : Fin M → Ω,
          (prodProb p M ω_init * Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
            (∑ B : Ω, p B * Real.exp (-lam * (Y (Fin.last M) (snocSeq ω_init B) - μ_step))) ≤
        (∑ ω_init : Fin M → Ω, prodProb p M ω_init *
            Real.exp (-lam * ∑ k : Fin M, (Y_init k ω_init - μ_step))) *
          Real.exp (lam ^ 2 * (R / Real.sqrt (m_b : ℝ)) ^ 2 / 2) := by
      rw [Finset.sum_mul]
      exact Finset.sum_le_sum fun ω_init _ => mul_le_mul_of_nonneg_left (hlast_step ω_init)
        (mul_nonneg (prodProb_nonneg (batchProb_nonneg hn) M ω_init) (Real.exp_pos _).le)
    refine hstep1.trans ((mul_le_mul_of_nonneg_right hih (Real.exp_pos _).le).trans_eq ?_)
    rw [← Real.exp_add]; congr 1; push_cast; ring

/-- **Adapted Multi-Step Minibatch Azuma–Hoeffding Exponential Lower-Tail Bound
(`adapted_minibatch_azuma_hoeffding_lower_tail`)**:
Optimizes `lam := Δ_tot / (N * R_eff^2)` with `R_eff := R / √m_b`, giving
`exp (-(m_b * Δ_tot^2 / (2 * N * R^2)))`. -/
theorem adapted_minibatch_azuma_hoeffding_lower_tail
    {n m_b N : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b) (hN : 1 ≤ N)
    (Y : Fin N → (Fin N → (Fin m_b → Fin n)) → ℝ)
    {μ_step R Δ_tot : ℝ} (hR : 0 < R) (hΔ : 0 ≤ Δ_tot)
    (hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → (Fin m_b → Fin n)),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂)
    (hcond : ∀ (k : Fin N) (ω_pre : Fin N → (Fin m_b → Fin n)),
      ∃ (X : Fin n → ℝ) (c_curv : ℝ), (∀ u : Fin n, |X u| ≤ R) ∧
        μ_step ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u - c_curv ∧
        (∀ B : Fin m_b → Fin n,
          (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ Y k (Function.update ω_pre k B)))
    (E_fail : Finset (Fin N → (Fin m_b → Fin n)))
    (hE_fail : ∀ ω ∈ E_fail, ∑ k : Fin N, Y k ω ≤ (N : ℝ) * μ_step - Δ_tot) :
    ∑ ω ∈ E_fail, prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N ω ≤
      Real.exp (-((m_b : ℝ) * Δ_tot ^ 2 / (2 * (N : ℝ) * R ^ 2))) := by
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  set R_eff : ℝ := R / Real.sqrt (m_b : ℝ)
  set lam : ℝ := Δ_tot / ((N : ℝ) * R_eff ^ 2)
  have hR_eff : 0 < R_eff := div_pos hR (Real.sqrt_pos.mpr hm_pos)
  have hlam_nn : 0 ≤ lam := div_nonneg hΔ (mul_pos hN_pos (sq_pos_of_pos hR_eff)).le
  have hmgf := adapted_minibatch_azuma_hoeffding_mgf_le hn hm Y hR hlam_nn hadapt hcond
  have hmarkov_pt : ∀ ω ∈ E_fail,
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N ω * Real.exp (lam * Δ_tot) ≤
        prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N ω *
          Real.exp (-lam * ∑ k : Fin N, (Y k ω - μ_step)) := fun ω hω => by
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_)
      (prodProb_nonneg (batchProb_nonneg hn) N ω)
    have hsum_sub : ∑ k : Fin N, (Y k ω - μ_step) = (∑ k : Fin N, Y k ω) - (N : ℝ) * μ_step := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hdev : Δ_tot ≤ -(∑ k : Fin N, (Y k ω - μ_step)) := by rw [hsum_sub]; linarith [hE_fail ω hω]
    linarith [mul_le_mul_of_nonneg_left hdev hlam_nn]
  have hmarkov : (∑ ω ∈ E_fail, prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N ω) *
      Real.exp (lam * Δ_tot) ≤ Real.exp ((N : ℝ) * lam ^ 2 * R_eff ^ 2 / 2) := by
    rw [Finset.sum_mul]
    exact (Finset.sum_le_sum hmarkov_pt).trans ((Finset.sum_le_univ_sum_of_nonneg fun ω =>
      mul_nonneg (prodProb_nonneg (batchProb_nonneg hn) N ω) (Real.exp_pos _).le).trans hmgf)
  have hshift := mul_le_mul_of_nonneg_right hmarkov (Real.exp_pos (-(lam * Δ_tot))).le
  rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one] at hshift
  refine hshift.trans ?_
  rw [← Real.exp_add]; apply Real.exp_le_exp.mpr
  dsimp [lam, R_eff]; simp_rw [div_pow, Real.sq_sqrt hm_pos.le]
  apply le_of_eq; field_simp [hN_pos.ne', hR.ne', hm_pos.ne']; ring

end
end
end Paper.CoherentFitting
