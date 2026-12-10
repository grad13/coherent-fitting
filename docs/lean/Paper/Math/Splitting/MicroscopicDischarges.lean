module

public import Paper.Math.Splitting.SoftmaxLipschitzSignal
import Mathlib.Tactic

/-!
# Chapter 5 — Microscopic Multi-Unit Normal-Distance Step & Tubular Residence
-/

namespace Paper.Ch5

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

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
