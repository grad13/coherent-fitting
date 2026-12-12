module

public import Paper.Math.Ratchet.MinibatchMGF
import Mathlib.Tactic

/-!
# Paper.Math.Ratchet.VarianceMinibatchMGF — Variance-Aware & Sparse Minibatch MGF + Pair Softmax Damping
-/

namespace Paper.CoherentFitting
open Paper.Vanilla Paper.Ch5
open scoped BigOperators
@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma nonneg_on_Icc_of_hasDerivAt_nonneg {f f' : ℝ → ℝ} (hf0 : f 0 = 0)
    (hd : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivAt f (f' s) s)
    (hnn : ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ f' s) {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1) : 0 ≤ f x := by
  have hmono : MonotoneOn f (Set.Icc 0 1) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1)
    (fun s hs => (hd s hs).continuousAt.continuousWithinAt)
    (fun s hs => (hd s (interior_subset hs)).hasDerivWithinAt)
    (fun s hs => hnn s (interior_subset hs))
  simpa [hf0] using hmono ⟨le_rfl, zero_le_one⟩ hx hx.1

private def poly5SubExp (c1 c2 c3 c4 c5 t : ℝ) : ℝ :=
  1 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3 + c4 * t ^ 4 + c5 * t ^ 5 - Real.exp t

private lemma hd_poly5SubExp (c1 c2 c3 c4 c5 s : ℝ) :
    HasDerivAt (poly5SubExp c1 c2 c3 c4 c5)
      (poly5SubExp (2 * c2) (3 * c3) (4 * c4) (5 * c5) 0 s + (c1 - 1)) s := by
  unfold poly5SubExp
  have hp (k : ℕ) := hasDerivAt_pow k s
  exact (((((((hasDerivAt_const s (1 : ℝ)).add ((hasDerivAt_id s).const_mul c1)).add
    ((hp 2).const_mul c2)).add ((hp 3).const_mul c3)).add ((hp 4).const_mul c4)).add
    ((hp 5).const_mul c5)).sub (Real.hasDerivAt_exp s)).congr_deriv (by norm_num; ring)

/-- For `|x| ≤ 1`, `Real.exp x ≤ 1 + x + (3 / 4) * x ^ 2`. -/
theorem exp_le_one_add_add_three_quarters_sq {x : ℝ} (hx : |x| ≤ 1) :
    Real.exp x ≤ 1 + x + (3 / 4 : ℝ) * x ^ 2 := by
  rcases le_or_gt 0 x with hx0 | hx0
  · have hx_mem : x ∈ Set.Icc (0 : ℝ) 1 := ⟨hx0, (abs_le.mp hx).2⟩
    have hexp_half : Real.exp (1 / 2 : ℝ) ≤ 2 := by
      have h2 := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (-(1 / 2 : ℝ)))
        (Real.exp_pos (1 / 2 : ℝ)).le
      rw [← Real.exp_add] at h2; norm_num at h2; linarith
    have hexp_le5 : ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ poly5SubExp 0 0 0 0 0 s + 4 := fun s hs => by
      have hsq := mul_le_mul hexp_half hexp_half (Real.exp_pos _).le (by norm_num)
      rw [← Real.exp_add] at hsq; norm_num at hsq
      have he : Real.exp s ≤ 4 := (Real.exp_le_exp.mpr hs.2).trans hsq
      unfold poly5SubExp; linarith
    have hstep : ∀ {c1 c2 c3 c4 c5 : ℝ}, (1 ≤ c1) →
        (∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ poly5SubExp (2 * c2) (3 * c3) (4 * c4) (5 * c5) 0 s) →
        ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ poly5SubExp c1 c2 c3 c4 c5 s := fun hc1 hprev s hs =>
      nonneg_on_Icc_of_hasDerivAt_nonneg (by unfold poly5SubExp; norm_num)
        (fun u _ => hd_poly5SubExp _ _ _ _ _ u) (fun u hu => by linarith [hprev u hu]) hs
    have hf4 : ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ poly5SubExp 5 0 0 0 0 s := fun s hs =>
      nonneg_on_Icc_of_hasDerivAt_nonneg (by unfold poly5SubExp; norm_num)
        (fun u _ => hd_poly5SubExp 5 0 0 0 0 u)
        (fun u hu => by have h := hexp_le5 u hu; unfold poly5SubExp at h ⊢; linarith) hs
    have hf3 := hstep (c1 := 1) (c2 := 5 / 2) (c3 := 0) (c4 := 0) (c5 := 0) le_rfl
      (fun s hs => by convert hf4 s hs using 2 <;> norm_num)
    have hf2 := hstep (c1 := 1) (c2 := 1 / 2) (c3 := 5 / 6) (c4 := 0) (c5 := 0) le_rfl
      (fun s hs => by convert hf3 s hs using 2 <;> norm_num)
    have hf1 := hstep (c1 := 1) (c2 := 1 / 2) (c3 := 1 / 6) (c4 := 5 / 24) (c5 := 0) le_rfl
      (fun s hs => by convert hf2 s hs using 2 <;> norm_num)
    have hf0 := hstep (c1 := 1) (c2 := 1 / 2) (c3 := 1 / 6) (c4 := 1 / 24) (c5 := 1 / 24) le_rfl
      (fun s hs => by convert hf1 s hs using 2 <;> norm_num) x hx_mem
    unfold poly5SubExp at hf0
    have hx1 : x ≤ 1 := hx_mem.2
    have hx3 : x ^ 3 ≤ x ^ 2 := by nlinarith [sq_nonneg x]
    have hx4 : x ^ 4 ≤ x ^ 2 := by nlinarith [pow_nonneg hx0 3]
    linarith [show x ^ 5 ≤ x ^ 2 by nlinarith [pow_nonneg hx0 4]]
  · have hnx_mem : -x ∈ Set.Icc (0 : ℝ) 1 := ⟨by linarith, by linarith [(abs_le.mp hx).1]⟩
    have hd2 (s : ℝ) : HasDerivAt (fun t : ℝ => t ^ 2) (2 * s) s := by simpa using hasDerivAt_pow 2 s
    have hneg : 0 ≤ 1 - (-x) + (1 / 2 : ℝ) * (-x) ^ 2 - Real.exp (-(-x)) :=
      nonneg_on_Icc_of_hasDerivAt_nonneg (f' := fun u => -1 + u + Real.exp (-u)) (by norm_num)
        (fun u _ => ((((hasDerivAt_const u (1 : ℝ)).sub (hasDerivAt_id u)).add
          ((hd2 u).const_mul (1 / 2 : ℝ))).sub ((hasDerivAt_id u).neg.exp)).congr_deriv
          (by dsimp [id]; ring)) (fun u _ => by linarith [Real.add_one_le_exp (-u)]) hnx_mem
    rw [neg_neg, neg_sq] at hneg; nlinarith [sq_nonneg x]

private lemma batchProb_nonneg (n m_b : ℕ) (B : Fin m_b → Fin n) :
    0 ≤ finitePoolBatchProb n m_b B := by dsimp [finitePoolBatchProb]; positivity
private lemma finitePoolBatch_mgf_eq {n m_b : ℕ} (X : Fin n → ℝ) (lam : ℝ) :
    ∑ batch : Fin m_b → Fin n, finitePoolBatchProb n m_b batch *
        Real.exp (lam * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s))) =
      ((n : ℝ)⁻¹ * ∑ u : Fin n, Real.exp ((lam / (m_b : ℝ)) * X u)) ^ m_b := by
  have hterm (batch : Fin m_b → Fin n) :
      finitePoolBatchProb n m_b batch * Real.exp (lam * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s))) =
      ∏ s : Fin m_b, ((n : ℝ)⁻¹ * Real.exp ((lam / (m_b : ℝ)) * X (batch s))) := by
    have hprob : finitePoolBatchProb n m_b batch = ∏ _s : Fin m_b, (n : ℝ)⁻¹ := by
      dsimp [finitePoolBatchProb]; rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, inv_pow]
    have harg : lam * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s)) =
        ∑ s : Fin m_b, ((lam / (m_b : ℝ)) * X (batch s)) := by rw [← Finset.mul_sum]; ring
    rw [hprob, harg, Real.exp_sum, ← Finset.prod_mul_distrib]
  simp_rw [hterm]; rw [← Fintype.prod_sum (fun (_ : Fin m_b) (u : Fin n) =>
    (n : ℝ)⁻¹ * Real.exp ((lam / (m_b : ℝ)) * X u)),
    Finset.prod_const, Finset.card_univ, Fintype.card_fin, ← Finset.mul_sum]
private lemma finitePoolBatch_chernoff_upper {n m_b : ℕ} (X : Fin n → ℝ) {lam θ M : ℝ} (hlam : 0 ≤ lam)
    (hmgf : ∑ batch : Fin m_b → Fin n, finitePoolBatchProb n m_b batch *
      Real.exp (lam * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s))) ≤ Real.exp M)
    (E_hi : Finset (Fin m_b → Fin n))
    (hE_hi : ∀ batch ∈ E_hi, θ ≤ (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s)) :
    ∑ batch ∈ E_hi, finitePoolBatchProb n m_b batch ≤ Real.exp (M - lam * θ) := by
  have hmarkov : (∑ batch ∈ E_hi, finitePoolBatchProb n m_b batch) * Real.exp (lam * θ) ≤ Real.exp M := by
    rw [Finset.sum_mul]
    exact (Finset.sum_le_sum fun batch hb => mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hE_hi batch hb) hlam))
      (batchProb_nonneg n m_b batch)).trans ((Finset.sum_le_univ_sum_of_nonneg fun batch =>
        mul_nonneg (batchProb_nonneg n m_b batch) (Real.exp_pos _).le).trans hmgf)
  have hshift := mul_le_mul_of_nonneg_right hmarkov (Real.exp_pos (-(lam * θ))).le
  rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one, ← Real.exp_add] at hshift
  simpa [sub_eq_add_neg] using hshift

/-- Single-draw variance-aware bounded MGF bound over uniform `Fin n`. -/
theorem variance_one_draw_mgf_le {n : ℕ} (hn : 0 < n) (X : Fin n → ℝ) {B v t : ℝ}
    (hmean : (n : ℝ)⁻¹ * ∑ u : Fin n, X u ≤ 0) (hbound : ∀ u : Fin n, |X u| ≤ B)
    (hvar : (n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2 ≤ v) (ht : 0 ≤ t) (htB : t * B ≤ 1) :
    (n : ℝ)⁻¹ * ∑ u : Fin n, Real.exp (t * X u) ≤ Real.exp ((3 / 4 : ℝ) * t ^ 2 * v) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hpt (u : Fin n) : Real.exp (t * X u) ≤ 1 + t * X u + (3 / 4 : ℝ) * t ^ 2 * (X u) ^ 2 := by
    have habs : |t * X u| ≤ 1 := by
      rw [abs_mul, abs_of_nonneg ht]; exact (mul_le_mul_of_nonneg_left (hbound u) ht).trans htB
    linarith [exp_le_one_add_add_three_quarters_sq habs,
      show (3 / 4 : ℝ) * (t * X u) ^ 2 = (3 / 4 : ℝ) * t ^ 2 * (X u) ^ 2 by ring]
  have hsum : (n : ℝ)⁻¹ * ∑ u : Fin n, Real.exp (t * X u) ≤ 1 + t * ((n : ℝ)⁻¹ * ∑ u : Fin n, X u) +
      (3 / 4 : ℝ) * t ^ 2 * ((n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2) := by
    refine (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun u _ => hpt u)
      (inv_nonneg.mpr hn_pos.le)).trans_eq ?_
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]; field_simp [hn_pos.ne']
  have h1 : t * ((n : ℝ)⁻¹ * ∑ u : Fin n, X u) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos ht hmean
  have h2 : (3 / 4 : ℝ) * t ^ 2 * ((n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2) ≤ (3 / 4 : ℝ) * t ^ 2 * v :=
    mul_le_mul_of_nonneg_left hvar (by positivity)
  linarith [Real.add_one_le_exp ((3 / 4 : ℝ) * t ^ 2 * v)]

/-- Variance-aware finite-pool `m_b`-sample minibatch average MGF bound. -/
theorem variance_minibatch_avg_mgf_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (X : Fin n → ℝ) {B v lam : ℝ} (hmean : (n : ℝ)⁻¹ * ∑ u : Fin n, X u ≤ 0)
    (hbound : ∀ u : Fin n, |X u| ≤ B) (hvar : (n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2 ≤ v)
    (hlam : 0 ≤ lam) (hstep : (lam / (m_b : ℝ)) * B ≤ 1) :
    ∑ batch : Fin m_b → Fin n, finitePoolBatchProb n m_b batch *
        Real.exp (lam * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s))) ≤
      Real.exp ((3 / 4 : ℝ) * lam ^ 2 * v / (m_b : ℝ)) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := Nat.cast_pos.mpr hm
  rw [finitePoolBatch_mgf_eq X lam]
  refine (pow_le_pow_left₀
    (mul_nonneg (inv_nonneg.mpr hn_pos.le) (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le))
    (variance_one_draw_mgf_le hn X hmean hbound hvar (div_nonneg hlam hm_pos.le) hstep) m_b).trans_eq ?_
  rw [← Real.exp_nat_mul]; congr 1; field_simp [hm_pos.ne']

/-- Variance-aware Chernoff upper-tail bound on any event `E_hi` with `ε ≤ avg(X)`. -/
theorem variance_minibatch_upper_event_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (X : Fin n → ℝ) {B v ε : ℝ} (hmean : (n : ℝ)⁻¹ * ∑ u : Fin n, X u ≤ 0)
    (hbound : ∀ u : Fin n, |X u| ≤ B) (hv : 0 < v) (hvar : (n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2 ≤ v)
    (hε : 0 ≤ ε) (hstep : 2 * ε * B ≤ 3 * v) (E_hi : Finset (Fin m_b → Fin n))
    (hE_hi : ∀ batch ∈ E_hi, ε ≤ (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s)) :
    ∑ batch ∈ E_hi, finitePoolBatchProb n m_b batch ≤ Real.exp (-((m_b : ℝ) * ε ^ 2 / (3 * v))) := by
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := Nat.cast_pos.mpr hm
  set lam : ℝ := (m_b : ℝ) * (2 * ε / (3 * v))
  have hlam_step : (lam / (m_b : ℝ)) * B ≤ 1 := by
    rw [show (lam / (m_b : ℝ)) * B = (2 * ε * B) / (3 * v) by
      dsimp [lam]; field_simp [hm_pos.ne', hv.ne'], div_le_one (by positivity)]; exact hstep
  refine (finitePoolBatch_chernoff_upper X (by positivity)
    (variance_minibatch_avg_mgf_le hn hm X hmean hbound hvar (by positivity) hlam_step)
    E_hi hE_hi).trans_eq ?_
  congr 1; dsimp [lam]; field_simp [hm_pos.ne', hv.ne']; ring

/-- Variance-aware two-sided Chernoff bound on any event `E_fail` with `ε ≤ |avg(X)|`. -/
theorem variance_minibatch_two_sided_event_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (X : Fin n → ℝ) {B v ε : ℝ} (hmean : (n : ℝ)⁻¹ * ∑ u : Fin n, X u = 0)
    (hbound : ∀ u : Fin n, |X u| ≤ B) (hv : 0 < v) (hvar : (n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2 ≤ v)
    (hε : 0 ≤ ε) (hstep : 2 * ε * B ≤ 3 * v) (E_fail : Finset (Fin m_b → Fin n))
    (hE_fail : ∀ batch ∈ E_fail, ε ≤ |(m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (batch s)|) :
    ∑ batch ∈ E_fail, finitePoolBatchProb n m_b batch ≤
      2 * Real.exp (-((m_b : ℝ) * ε ^ 2 / (3 * v))) := by
  let E_pos := Finset.univ.filter fun b : Fin m_b → Fin n => ε ≤ (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (b s)
  let E_neg := Finset.univ.filter fun b : Fin m_b → Fin n => ε ≤ (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, -X (b s)
  have hsub : E_fail ⊆ E_pos ∪ E_neg := fun batch hb => by
    simp only [E_pos, E_neg, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.sum_neg_distrib, mul_neg]; exact le_abs.mp (hE_fail batch hb)
  have hpos := variance_minibatch_upper_event_le hn hm X hmean.le hbound hv hvar hε hstep E_pos
    (fun _ hb => (Finset.mem_filter.mp hb).2)
  have hneg := variance_minibatch_upper_event_le hn hm (fun u => -X u)
    (by simp only [Finset.sum_neg_distrib, mul_neg, hmean, neg_zero, le_rfl])
    (fun u => by simpa using hbound u) hv (by simpa using hvar) hε hstep E_neg
    (fun _ hb => (Finset.mem_filter.mp hb).2)
  have hunion_eq := Finset.sum_union_inter (s₁ := E_pos) (s₂ := E_neg) (f := finitePoolBatchProb n m_b)
  have hinter_nn : 0 ≤ ∑ b ∈ E_pos ∩ E_neg, finitePoolBatchProb n m_b b :=
    Finset.sum_nonneg fun b _ => batchProb_nonneg n m_b b
  have hle_union := Finset.sum_le_sum_of_subset_of_nonneg hsub (fun b _ _ => batchProb_nonneg n m_b b)
  linarith

theorem variance_minibatch_two_sided_tail_ge_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (X : Fin n → ℝ) {v ε : ℝ} (hmean : (n : ℝ)⁻¹ * ∑ u : Fin n, X u = 0)
    (hbound : ∀ u : Fin n, |X u| ≤ 1) (hv : 0 < v) (hvar : (n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2 ≤ v)
    (hε : 0 ≤ ε) (hstep : 2 * ε ≤ 3 * v) :
    ∑ batch ∈ Finset.univ.filter (fun b : Fin m_b → Fin n => ε ≤ |(m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (b s)|),
      finitePoolBatchProb n m_b batch ≤ 2 * Real.exp (-((m_b : ℝ) * ε ^ 2 / (3 * v))) :=
  variance_minibatch_two_sided_event_le hn hm X hmean hbound hv hvar hε (by linarith) _
    (fun _ hb => (Finset.mem_filter.mp hb).2)
/-- Variance-aware two-sided minibatch concentration (`<` filter, `|X u| ≤ 1`). -/
theorem variance_minibatch_two_sided_tail_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (X : Fin n → ℝ) {v ε : ℝ} (hmean : (n : ℝ)⁻¹ * ∑ u : Fin n, X u = 0)
    (hbound : ∀ u : Fin n, |X u| ≤ 1) (hv : 0 < v) (hvar : (n : ℝ)⁻¹ * ∑ u : Fin n, (X u) ^ 2 ≤ v)
    (hε : 0 ≤ ε) (hstep : 2 * ε ≤ 3 * v) :
    ∑ batch ∈ Finset.univ.filter (fun b : Fin m_b → Fin n => ε < |(m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (b s)|),
      finitePoolBatchProb n m_b batch ≤ 2 * Real.exp (-((m_b : ℝ) * ε ^ 2 / (3 * v))) :=
  variance_minibatch_two_sided_event_le hn hm X hmean hbound hv hvar hε (by linarith) _
    (fun _ hb => (Finset.mem_filter.mp hb).2.le)
lemma exp_mul_le_one_add_mul_exp_sub_one {t x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    Real.exp (t * x) ≤ 1 + x * (Real.exp t - 1) := by
  have h := exp_convex_two_point (u := 0) (v := t) (sub_nonneg.mpr hx1) hx0 (sub_add_cancel 1 x)
  rw [mul_zero, zero_add, mul_comm x t, Real.exp_zero] at h; linarith

/-- Single-draw sparse-indicator MGF bound for `I : Fin n → [0, 1]` with pool mean `≤ p0`. -/
theorem sparse_indicator_one_draw_mgf_le {n : ℕ} (hn : 0 < n) (I : Fin n → ℝ) {p0 t : ℝ}
    (hI : ∀ u : Fin n, 0 ≤ I u ∧ I u ≤ 1) (hp0 : (n : ℝ)⁻¹ * ∑ u : Fin n, I u ≤ p0) (ht : 0 ≤ t) :
    (n : ℝ)⁻¹ * ∑ u : Fin n, Real.exp (t * I u) ≤ Real.exp (p0 * (Real.exp t - 1)) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hsum : (n : ℝ)⁻¹ * ∑ u : Fin n, Real.exp (t * I u) ≤
      1 + ((n : ℝ)⁻¹ * ∑ u : Fin n, I u) * (Real.exp t - 1) := by
    refine (mul_le_mul_of_nonneg_left
      (Finset.sum_le_sum fun u _ => exp_mul_le_one_add_mul_exp_sub_one (hI u).1 (hI u).2)
      (inv_nonneg.mpr hn_pos.le)).trans_eq ?_
    simp only [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]; field_simp [hn_pos.ne']
  have hmono : ((n : ℝ)⁻¹ * ∑ u : Fin n, I u) * (Real.exp t - 1) ≤ p0 * (Real.exp t - 1) :=
    mul_le_mul_of_nonneg_right hp0 (sub_nonneg.mpr (Real.one_le_exp ht))
  linarith [Real.add_one_le_exp (p0 * (Real.exp t - 1))]

theorem sparse_indicator_minibatch_upper_event_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (I : Fin n → ℝ) {p0 δ t : ℝ} (hI : ∀ u : Fin n, 0 ≤ I u ∧ I u ≤ 1)
    (hp0 : (n : ℝ)⁻¹ * ∑ u : Fin n, I u ≤ p0) (ht : 0 ≤ t) (E_hi : Finset (Fin m_b → Fin n))
    (hE_hi : ∀ batch ∈ E_hi, δ ≤ (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, I (batch s)) :
    ∑ batch ∈ E_hi, finitePoolBatchProb n m_b batch ≤
      Real.exp (-((m_b : ℝ) * (t * δ - p0 * (Real.exp t - 1)))) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := Nat.cast_pos.mpr hm
  have hmgf : ∑ batch : Fin m_b → Fin n, finitePoolBatchProb n m_b batch *
      Real.exp (((m_b : ℝ) * t) * ((m_b : ℝ)⁻¹ * ∑ s : Fin m_b, I (batch s))) ≤
      Real.exp ((m_b : ℝ) * p0 * (Real.exp t - 1)) := by
    rw [finitePoolBatch_mgf_eq I ((m_b : ℝ) * t), mul_div_cancel_left₀ t hm_pos.ne']
    refine (pow_le_pow_left₀
      (mul_nonneg (inv_nonneg.mpr hn_pos.le) (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le))
      (sparse_indicator_one_draw_mgf_le hn I hI hp0 ht) m_b).trans_eq ?_
    rw [← Real.exp_nat_mul]; congr 1; ring
  refine (finitePoolBatch_chernoff_upper I (by positivity) hmgf E_hi hE_hi).trans_eq ?_
  congr 1; ring

theorem sparse_indicator_minibatch_upper_tail_ge_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (I : Fin n → ℝ) {p0 δ t : ℝ} (hI : ∀ u : Fin n, 0 ≤ I u ∧ I u ≤ 1)
    (hp0 : (n : ℝ)⁻¹ * ∑ u : Fin n, I u ≤ p0) (ht : 0 ≤ t) :
    ∑ batch ∈ Finset.univ.filter (fun b : Fin m_b → Fin n => δ ≤ (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, I (b s)),
      finitePoolBatchProb n m_b batch ≤ Real.exp (-((m_b : ℝ) * (t * δ - p0 * (Real.exp t - 1)))) :=
  sparse_indicator_minibatch_upper_event_le hn hm I hI hp0 ht _ (fun _ hb => (Finset.mem_filter.mp hb).2)
/-- Sparse-indicator minibatch upper-tail concentration (`<` filter). -/
theorem sparse_indicator_minibatch_upper_tail_le {n m_b : ℕ} (hn : 0 < n) (hm : 0 < m_b)
    (I : Fin n → ℝ) {p0 δ t : ℝ} (hI : ∀ u : Fin n, 0 ≤ I u ∧ I u ≤ 1)
    (hp0 : (n : ℝ)⁻¹ * ∑ u : Fin n, I u ≤ p0) (ht : 0 ≤ t) :
    ∑ batch ∈ Finset.univ.filter (fun b : Fin m_b → Fin n => δ < (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, I (b s)),
      finitePoolBatchProb n m_b batch ≤ Real.exp (-((m_b : ℝ) * (t * δ - p0 * (Real.exp t - 1)))) :=
  sparse_indicator_minibatch_upper_event_le hn hm I hI hp0 ht _ (fun _ hb => (Finset.mem_filter.mp hb).2.le)

/-- Pair-symmetrized coarse/fine readout gradient decoupling (`100%` `b` and `a` cancellation). -/
theorem pair_symmetrized_coarse_fine_decoupling (a b y_c p_c y_sib p_sib y_opp p_opp : ℝ)
    (hy_opp : y_opp = 1 - y_c - y_sib) (hp_opp : p_opp = 1 - p_c - p_sib) :
    let g_c := (a + b) * (y_c - p_c) + (a - b) * (y_sib - p_sib) - a * (y_opp - p_opp)
    let g_sib := (a - b) * (y_c - p_c) + (a + b) * (y_sib - p_sib) - a * (y_opp - p_opp)
    (g_c + g_sib) / 2 = 2 * a * (p_opp - y_opp) ∧
      (g_c - g_sib) / 2 = b * ((y_c - y_sib) - (p_c - p_sib)) := by
  dsimp only; rw [hy_opp, hp_opp]; constructor <;> ring

/-- Normalized softmax residual `(2 * e + r) / (1 + e + r)` representing `1 - (p_own - p_sib)`. -/
def pairSoftmaxOwnPlusSib (e r : ℝ) : ℝ := (2 * e + r) / (1 + e + r)
theorem one_sub_pair_softmax_diff_eq (z_own z_sib R_opp : ℝ)
    (hZ : Real.exp z_own + Real.exp z_sib + R_opp ≠ 0) :
    let Z := Real.exp z_own + Real.exp z_sib + R_opp
    1 - (Real.exp z_own / Z - Real.exp z_sib / Z) =
      pairSoftmaxOwnPlusSib (Real.exp (z_sib - z_own)) (R_opp / Real.exp z_own) := by
  dsimp only [pairSoftmaxOwnPlusSib]; rw [Real.exp_sub]
  have he : Real.exp z_own ≠ 0 := (Real.exp_pos z_own).ne'
  have h1_ne : 1 + Real.exp z_sib / Real.exp z_own + R_opp / Real.exp z_own ≠ 0 := by
    rw [show 1 + Real.exp z_sib / Real.exp z_own + R_opp / Real.exp z_own =
      (Real.exp z_own + Real.exp z_sib + R_opp) / Real.exp z_own by field_simp [he]]
    exact div_ne_zero hZ he
  field_simp [hZ, he, h1_ne]; ring
/-- Exact rational difference identity for `pairSoftmaxOwnPlusSib`. -/
theorem pair_softmax_self_damping_diff_eq {e1 r1 e2 r2 : ℝ}
    (h1 : 1 + e1 + r1 ≠ 0) (h2 : 1 + e2 + r2 ≠ 0) :
    pairSoftmaxOwnPlusSib e1 r1 - pairSoftmaxOwnPlusSib e2 r2 =
      ((e1 - e2) * (2 + r2) + (r1 - r2) * (1 - e2)) / ((1 + e1 + r1) * (1 + e2 + r2)) := by
  dsimp [pairSoftmaxOwnPlusSib]; field_simp [h1, h2]; ring
/-- Universal factored self-damping numerator identity (`0` small-ratio restriction). -/
theorem pair_softmax_self_damping_num_eq (e2 r2 γ : ℝ) :
    let e1 := Real.exp (-2 * γ) * e2; let r1 := Real.exp (-γ) * r2
    (e1 - e2) * (2 + r2) + (r1 - r2) * (1 - e2) =
      -(1 - Real.exp (-γ)) * (2 * e2 * (1 + Real.exp (-γ)) + r2 * (1 + e2 * Real.exp (-γ))) := by
  dsimp only
  rw [show Real.exp (-2 * γ) = Real.exp (-γ) * Real.exp (-γ) by rw [← Real.exp_add]; congr 1; ring]; ring
/-- Universal exponential self-damping softmax contraction for all `0 ≤ e2`, `0 ≤ r2`, `0 ≤ γ`. -/
theorem pair_softmax_self_damping_le {e2 r2 γ : ℝ} (he2 : 0 ≤ e2) (hr2 : 0 ≤ r2) (hγ : 0 ≤ γ) :
    pairSoftmaxOwnPlusSib (Real.exp (-2 * γ) * e2) (Real.exp (-γ) * r2) ≤ pairSoftmaxOwnPlusSib e2 r2 := by
  have hd1 : 0 < 1 + Real.exp (-2 * γ) * e2 + Real.exp (-γ) * r2 := by positivity
  have hd2 : 0 < 1 + e2 + r2 := by positivity
  have hdiff := pair_softmax_self_damping_diff_eq hd1.ne' hd2.ne'
  have hnum := pair_softmax_self_damping_num_eq e2 r2 γ; dsimp only at hnum
  have h1_sub : 0 ≤ 1 - Real.exp (-γ) := sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith))
  have hpos_fac : 0 ≤ 2 * e2 * (1 + Real.exp (-γ)) + r2 * (1 + e2 * Real.exp (-γ)) := by positivity
  have hquot_le : ((Real.exp (-2 * γ) * e2 - e2) * (2 + r2) +
      (Real.exp (-γ) * r2 - r2) * (1 - e2)) /
      ((1 + Real.exp (-2 * γ) * e2 + Real.exp (-γ) * r2) * (1 + e2 + r2)) ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (by rw [hnum]; nlinarith) (by positivity)
  linarith

end
end
end Paper.CoherentFitting
