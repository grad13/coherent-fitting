module

public import Paper.Math.Kronecker.ConeAlignmentCore
import Mathlib.Tactic

/-!
# Chapter 1 — Stochastic Mini-Batch Poincaré Cone Alignment Rate (`G1-A` Companion)

Martingale / mini-batch Poincaré double-suppression cone alignment rate
(`theorem_G1A_stochastic_poincare_rate`), publicly re-exporting
`Paper.Math.Kronecker.ConeAlignmentCore`.
-/

namespace Paper.Ch1

open Paper.Vanilla
open scoped BigOperators InnerProductSpace

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Theorem G1-A (Companion — Martingale / Mini-Batch Poincaré Double-Suppression Rate
`ch1.tex:466`)**:
Over `t > 0` steps on a finite probability space `Ω` (`prob ω ≥ 0`, `∑ prob ω = 1`), if step
fluctuations decompose as `ξ(τ, ω) = a(τ) • (δ(τ, ω) + ζ(τ, ω))` with `0 < a_min ≤ a(τ) ≤ a_max`,
pointwise linearization residual `‖δ(τ, ω)‖ ≤ δ_bar`, pairwise expectation-orthogonal mini-batch
residuals `∑_ω prob ω * ⟪ζ(τ₁, ω), ζ(τ₂, ω)⟫ = 0` (`τ₁ ≠ τ₂`), and per-step Poincaré–Cross-Hessian
double suppression `∑_ω prob ω * ‖ζ(τ, ω)‖² ≤ V_M / (lam_in * m)`:
1. `E[‖∑_{τ<t} a(τ) • ζ(τ)‖²] ≤ t * a_max² * V_M / (lam_in * m)` and
   `E[‖∑_{τ<t} a(τ) • ζ(τ)‖] ≤ √(t * a_max² * V_M / (lam_in * m))`;
2. On every realization `ω` with `‖w0‖ ≤ r_0` and
   `‖∑_{τ<t} a(τ) • ζ(τ, ω)‖ ≤ C_ζ * a_max * √(t * V_M / (lam_in * m))`, the closed-form
   alignment defect `γ(t) = alignmentNoiseRatio w0 b η a (fun τ => ξ τ ω) t` obeys
   `γ(t) ≤ r_0 / (η * t * a_min * ‖b‖) + δ_bar / ‖b‖ +
     (C_ζ * a_max / (a_min * ‖b‖)) * √(V_M / (t * m * lam_in))`;
3. Under balanced `L = 1` small initialization `r_0 ≤ C_bal * a_min`, the small scale `r_0` cancels
   identically in the first term, yielding `C_bal / (η * t * ‖b‖)`. -/
theorem theorem_G1A_stochastic_poincare_rate
    {Ω E : Type*} [Fintype Ω] [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (prob : Ω → ℝ) (hprob_nn : ∀ ω : Ω, 0 ≤ prob ω) (hprob_sum : ∑ ω : Ω, prob ω = 1)
    (w0 b : E) {η a_min a_max δ_bar V_M lam_in r_0 C_ζ C_bal : ℝ} {t m : ℕ}
    (ht : 0 < t) (hm : 0 < m) (hη : 0 < η) (hb : 0 < ‖b‖)
    (ha_min : 0 < a_min) (hV_nn : 0 ≤ V_M) (hlam_in : 0 < lam_in)
    (a : ℕ → ℝ) (δ ζ : ℕ → Ω → E)
    (ha_lo : ∀ τ ∈ Finset.range t, a_min ≤ a τ)
    (ha_hi : ∀ τ ∈ Finset.range t, a τ ≤ a_max)
    (hδ_bd : ∀ τ ∈ Finset.range t, ∀ ω : Ω, ‖δ τ ω‖ ≤ δ_bar)
    (horth_ζ : ∀ τ₁ ∈ Finset.range t, ∀ τ₂ ∈ Finset.range t, τ₁ ≠ τ₂ →
      ∑ ω : Ω, prob ω * @inner ℝ E _ (ζ τ₁ ω) (ζ τ₂ ω) = 0)
    (hvar_ζ : ∀ τ ∈ Finset.range t,
      ∑ ω : Ω, prob ω * ‖ζ τ ω‖ ^ 2 ≤ V_M / (lam_in * (m : ℝ))) :
    let ξ : ℕ → Ω → E := fun τ ω => a τ • (δ τ ω + ζ τ ω)
    let S_ζ : Ω → E := fun ω => ∑ τ ∈ Finset.range t, a τ • ζ τ ω
    -- (1) Multi-step martingale L² and L¹ Poincaré double-suppression bounds
    (∑ ω : Ω, prob ω * ‖S_ζ ω‖ ^ 2 ≤
        (t : ℝ) * a_max ^ 2 * V_M / (lam_in * (m : ℝ)) ∧
      ∑ ω : Ω, prob ω * ‖S_ζ ω‖ ≤
        Real.sqrt ((t : ℝ) * a_max ^ 2 * V_M / (lam_in * (m : ℝ)))) ∧
    -- (2) Explicit closed-form O((η t)⁻¹ + δ̄ + (t m λ_in)^{-1/2}) alignment defect bound
    (∀ ω : Ω, ‖w0‖ ≤ r_0 →
      ‖S_ζ ω‖ ≤ C_ζ * a_max * Real.sqrt ((t : ℝ) * V_M / (lam_in * (m : ℝ))) →
      alignmentNoiseRatio w0 b η a (fun τ => ξ τ ω) t ≤
        r_0 / (η * (t : ℝ) * a_min * ‖b‖) + δ_bar / ‖b‖ +
          (C_ζ * a_max / (a_min * ‖b‖)) *
            Real.sqrt (V_M / ((t : ℝ) * (m : ℝ) * lam_in))) ∧
    -- (3) Exact r_0 scale cancellation at L = 1 balanced small initialization
    (r_0 ≤ C_bal * a_min →
      r_0 / (η * (t : ℝ) * a_min * ‖b‖) ≤ C_bal / (η * (t : ℝ) * ‖b‖)) := by
  intro ξ S_ζ
  have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have _ := hV_nn
  -- Part 1: Multi-step expectation orthogonality
  have hpt : ∀ ω : Ω,
      prob ω * ‖S_ζ ω‖ ^ 2 =
        ∑ τ₁ ∈ Finset.range t, ∑ τ₂ ∈ Finset.range t,
          a τ₁ * a τ₂ * (prob ω * @inner ℝ E _ (ζ τ₁ ω) (ζ τ₂ ω)) := by
    intro ω
    dsimp [S_ζ]
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    have h1 : ∀ τ₁ ∈ Finset.range t,
        @inner ℝ E _ (a τ₁ • ζ τ₁ ω) (∑ τ₂ ∈ Finset.range t, a τ₂ • ζ τ₂ ω) =
          ∑ τ₂ ∈ Finset.range t, a τ₁ * a τ₂ * @inner ℝ E _ (ζ τ₁ ω) (ζ τ₂ ω) := by
      intro τ₁ _
      rw [inner_sum]
      refine Finset.sum_congr rfl fun τ₂ _ => ?_
      rw [real_inner_smul_left, real_inner_smul_right]
      ring
    rw [Finset.sum_congr rfl h1, Finset.mul_sum]
    refine Finset.sum_congr rfl fun τ₁ _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun τ₂ _ => by ring
  have hl2 :
      ∑ ω : Ω, prob ω * ‖S_ζ ω‖ ^ 2 ≤
        (t : ℝ) * a_max ^ 2 * V_M / (lam_in * (m : ℝ)) := by
    simp_rw [hpt]
    rw [Finset.sum_comm]
    have hrow : ∀ τ₁ ∈ Finset.range t,
        (∑ ω : Ω, ∑ τ₂ ∈ Finset.range t,
            a τ₁ * a τ₂ * (prob ω * @inner ℝ E _ (ζ τ₁ ω) (ζ τ₂ ω))) ≤
          a_max ^ 2 * (V_M / (lam_in * (m : ℝ))) := by
      intro τ₁ hτ₁
      rw [Finset.sum_comm, Finset.sum_eq_single τ₁]
      · simp_rw [real_inner_self_eq_norm_sq, ← Finset.mul_sum]
        have ha_nn : 0 ≤ a τ₁ := le_trans ha_min.le (ha_lo τ₁ hτ₁)
        have ha_sq : a τ₁ * a τ₁ ≤ a_max ^ 2 := by
          have := mul_self_le_mul_self ha_nn (ha_hi τ₁ hτ₁)
          simpa [sq] using this
        have hsum_nn : 0 ≤ ∑ ω : Ω, prob ω * ‖ζ τ₁ ω‖ ^ 2 :=
          Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_nn ω) (sq_nonneg _)
        exact mul_le_mul ha_sq (hvar_ζ τ₁ hτ₁) hsum_nn (sq_nonneg a_max)
      · intro τ₂ hτ₂ hne
        simp_rw [← Finset.mul_sum]
        rw [horth_ζ τ₁ hτ₁ τ₂ hτ₂ hne.symm, mul_zero]
      · intro hnot
        exact absurd hτ₁ hnot
    calc ∑ x ∈ Finset.range t, ∑ ω : Ω, ∑ τ₂ ∈ Finset.range t,
            a x * a τ₂ * (prob ω * @inner ℝ E _ (ζ x ω) (ζ τ₂ ω))
        ≤ ∑ _x ∈ Finset.range t, a_max ^ 2 * (V_M / (lam_in * (m : ℝ))) :=
          Finset.sum_le_sum hrow
      _ = (t : ℝ) * a_max ^ 2 * V_M / (lam_in * (m : ℝ)) := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
          ring
  have hl1 :
      ∑ ω : Ω, prob ω * ‖S_ζ ω‖ ≤
        Real.sqrt ((t : ℝ) * a_max ^ 2 * V_M / (lam_in * (m : ℝ))) := by
    have hsplit : ∀ ω : Ω,
        prob ω * ‖S_ζ ω‖ = Real.sqrt (prob ω) * (Real.sqrt (prob ω) * ‖S_ζ ω‖) := fun ω => by
      rw [← mul_assoc, Real.mul_self_sqrt (hprob_nn ω)]
    have hcs : (∑ ω : Ω, prob ω * ‖S_ζ ω‖) ^ 2 ≤ ∑ ω : Ω, prob ω * ‖S_ζ ω‖ ^ 2 := by
      simp_rw [hsplit]
      have h1 := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset Ω)
        (fun ω => Real.sqrt (prob ω)) (fun ω => Real.sqrt (prob ω) * ‖S_ζ ω‖)
      have hs1 : ∑ ω : Ω, (Real.sqrt (prob ω)) ^ 2 = 1 := by
        rw [← hprob_sum]
        exact Finset.sum_congr rfl fun ω _ => Real.sq_sqrt (hprob_nn ω)
      have hs2 : ∑ ω : Ω, (Real.sqrt (prob ω) * ‖S_ζ ω‖) ^ 2 =
          ∑ ω : Ω, prob ω * ‖S_ζ ω‖ ^ 2 := by
        refine Finset.sum_congr rfl fun ω _ => ?_
        rw [mul_pow, Real.sq_sqrt (hprob_nn ω)]
      rw [hs1, one_mul, hs2] at h1
      exact h1
    have hnn : 0 ≤ ∑ ω : Ω, prob ω * ‖S_ζ ω‖ :=
      Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_nn ω) (norm_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt (hcs.trans hl2)
    rwa [Real.sqrt_sq hnn] at hsqrt
  -- Part 2: Closed-form alignmentNoiseRatio bound
  have hrat : ∀ ω : Ω, ‖w0‖ ≤ r_0 →
      ‖S_ζ ω‖ ≤ C_ζ * a_max * Real.sqrt ((t : ℝ) * V_M / (lam_in * (m : ℝ))) →
      alignmentNoiseRatio w0 b η a (fun τ => ξ τ ω) t ≤
        r_0 / (η * (t : ℝ) * a_min * ‖b‖) + δ_bar / ‖b‖ +
          (C_ζ * a_max / (a_min * ‖b‖)) *
            Real.sqrt (V_M / ((t : ℝ) * (m : ℝ) * lam_in)) := by
    intro ω hw0 hSζ
    set A : ℝ := ∑ τ ∈ Finset.range t, a τ
    have hA_lb : (t : ℝ) * a_min ≤ A := by
      calc (t : ℝ) * a_min
          = ∑ _τ ∈ Finset.range t, a_min := by
              rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        _ ≤ ∑ τ ∈ Finset.range t, a τ := Finset.sum_le_sum ha_lo
    have hA_pos : 0 < A := lt_of_lt_of_le (mul_pos ht_pos ha_min) hA_lb
    have hξ_split :
        ∑ τ ∈ Finset.range t, ξ τ ω =
          (∑ τ ∈ Finset.range t, a τ • δ τ ω) + S_ζ ω := by
      dsimp [ξ, S_ζ]
      simp_rw [smul_add, Finset.sum_add_distrib]
    have hδ_sum : ‖∑ τ ∈ Finset.range t, a τ • δ τ ω‖ ≤ A * δ_bar := by
      calc ‖∑ τ ∈ Finset.range t, a τ • δ τ ω‖
          ≤ ∑ τ ∈ Finset.range t, ‖a τ • δ τ ω‖ := norm_sum_le _ _
        _ ≤ ∑ τ ∈ Finset.range t, a τ * δ_bar := by
            refine Finset.sum_le_sum fun τ hτ => ?_
            have ha_nn : 0 ≤ a τ := le_trans ha_min.le (ha_lo τ hτ)
            rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ha_nn]
            exact mul_le_mul_of_nonneg_left (hδ_bd τ hτ ω) ha_nn
        _ = A * δ_bar := (Finset.sum_mul _ _ _).symm
    have hξ_norm : ‖∑ τ ∈ Finset.range t, ξ τ ω‖ ≤ A * δ_bar + ‖S_ζ ω‖ := by
      rw [hξ_split]
      have h1 := norm_add_le (∑ τ ∈ Finset.range t, a τ • δ τ ω) (S_ζ ω)
      linarith only [h1, hδ_sum]
    unfold alignmentNoiseRatio
    have hden_pos : 0 < η * A * ‖b‖ := mul_pos (mul_pos hη hA_pos) hb
    have hden_lo : η * (t : ℝ) * a_min * ‖b‖ ≤ η * A * ‖b‖ := by
      have h1 : η * ((t : ℝ) * a_min) ≤ η * A := mul_le_mul_of_nonneg_left hA_lb hη.le
      have h2 := mul_le_mul_of_nonneg_right h1 hb.le
      linarith
    have hden_lo_pos : 0 < η * (t : ℝ) * a_min * ‖b‖ := by positivity
    have hstep1 :
        (‖w0‖ + η * ‖∑ τ ∈ Finset.range t, ξ τ ω‖) / (η * A * ‖b‖) ≤
          ‖w0‖ / (η * A * ‖b‖) + δ_bar / ‖b‖ + ‖S_ζ ω‖ / (A * ‖b‖) := by
      have hnum : ‖w0‖ + η * ‖∑ τ ∈ Finset.range t, ξ τ ω‖ ≤
          ‖w0‖ + η * A * δ_bar + η * ‖S_ζ ω‖ := by
        have := mul_le_mul_of_nonneg_left hξ_norm hη.le
        linarith
      calc (‖w0‖ + η * ‖∑ τ ∈ Finset.range t, ξ τ ω‖) / (η * A * ‖b‖)
          ≤ (‖w0‖ + η * A * δ_bar + η * ‖S_ζ ω‖) / (η * A * ‖b‖) :=
            div_le_div_of_nonneg_right hnum hden_pos.le
        _ = ‖w0‖ / (η * A * ‖b‖) + δ_bar / ‖b‖ + ‖S_ζ ω‖ / (A * ‖b‖) := by
            rw [add_div, add_div]
            congr 1
            · congr 1
              field_simp [hη.ne', hA_pos.ne', hb.ne']
            · field_simp [hη.ne', hA_pos.ne', hb.ne']
    have hterm1 : ‖w0‖ / (η * A * ‖b‖) ≤ r_0 / (η * (t : ℝ) * a_min * ‖b‖) := by
      have hr0_nn : 0 ≤ r_0 := le_trans (norm_nonneg _) hw0
      calc ‖w0‖ / (η * A * ‖b‖)
          ≤ r_0 / (η * A * ‖b‖) := div_le_div_of_nonneg_right hw0 hden_pos.le
        _ ≤ r_0 / (η * (t : ℝ) * a_min * ‖b‖) :=
            div_le_div_of_nonneg_left hr0_nn hden_lo_pos hden_lo
    have hterm3 :
        ‖S_ζ ω‖ / (A * ‖b‖) ≤
          (C_ζ * a_max / (a_min * ‖b‖)) *
            Real.sqrt (V_M / ((t : ℝ) * (m : ℝ) * lam_in)) := by
      have hAb_lo : (t : ℝ) * a_min * ‖b‖ ≤ A * ‖b‖ :=
        mul_le_mul_of_nonneg_right hA_lb hb.le
      have hAb_lo_pos : 0 < (t : ℝ) * a_min * ‖b‖ := by positivity
      have h1 : ‖S_ζ ω‖ / (A * ‖b‖) ≤ ‖S_ζ ω‖ / ((t : ℝ) * a_min * ‖b‖) :=
        div_le_div_of_nonneg_left (norm_nonneg _) hAb_lo_pos hAb_lo
      have h2 : ‖S_ζ ω‖ / ((t : ℝ) * a_min * ‖b‖) ≤
          (C_ζ * a_max * Real.sqrt ((t : ℝ) * V_M / (lam_in * (m : ℝ)))) /
            ((t : ℝ) * a_min * ‖b‖) :=
        div_le_div_of_nonneg_right hSζ hAb_lo_pos.le
      have hsqrt_id :
          Real.sqrt ((t : ℝ) * V_M / (lam_in * (m : ℝ))) / (t : ℝ) =
            Real.sqrt (V_M / ((t : ℝ) * (m : ℝ) * lam_in)) := by
        have hdiv :
            Real.sqrt ((t : ℝ) * V_M / (lam_in * (m : ℝ))) / Real.sqrt ((t : ℝ) ^ 2) =
              Real.sqrt (((t : ℝ) * V_M / (lam_in * (m : ℝ))) / (t : ℝ) ^ 2) :=
          (Real.sqrt_div (by positivity) ((t : ℝ) ^ 2)).symm
        rw [Real.sqrt_sq ht_pos.le] at hdiv
        rw [hdiv]
        congr 1
        field_simp [ht_pos.ne', hm_pos.ne', hlam_in.ne']
      have hrew :
          (C_ζ * a_max * Real.sqrt ((t : ℝ) * V_M / (lam_in * (m : ℝ)))) /
              ((t : ℝ) * a_min * ‖b‖) =
            (C_ζ * a_max / (a_min * ‖b‖)) *
              (Real.sqrt ((t : ℝ) * V_M / (lam_in * (m : ℝ))) / (t : ℝ)) := by
        field_simp [ht_pos.ne', ha_min.ne', hb.ne']
      rw [hrew, hsqrt_id] at h2
      exact h1.trans h2
    linarith
  -- Part 3: r_0 scale cancellation under balanced L = 1 initialization
  have hbal : r_0 ≤ C_bal * a_min →
      r_0 / (η * (t : ℝ) * a_min * ‖b‖) ≤ C_bal / (η * (t : ℝ) * ‖b‖) := by
    intro hr0
    have hden_pos : 0 < η * (t : ℝ) * a_min * ‖b‖ := by positivity
    calc r_0 / (η * (t : ℝ) * a_min * ‖b‖)
        ≤ (C_bal * a_min) / (η * (t : ℝ) * a_min * ‖b‖) :=
          div_le_div_of_nonneg_right hr0 hden_pos.le
      _ = C_bal / (η * (t : ℝ) * ‖b‖) := by
          field_simp [hη.ne', ht_pos.ne', ha_min.ne', hb.ne']
  exact ⟨⟨hl2, hl1⟩, hrat, hbal⟩

end
end
end Paper.Ch1
