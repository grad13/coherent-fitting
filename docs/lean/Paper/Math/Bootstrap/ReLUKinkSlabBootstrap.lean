module

public import Paper.Math.Bootstrap.TimeIntegratedBihari
import Mathlib.Tactic

/-!
# Chapter 5 — Stage-Local ReLU Kink Bootstrap
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 8: Stage-Local Imaizumi–Fukumizu / Nakada–Imaizumi ReLU Kink Bootstrap
    (Issues 1-2A, 1-2B, 1-2C) -/

/-- **Cellwise Coherent Signal Implies Effective-Normal Transversality (Issue 1-2A)**:
On any upstream polyhedral cell where the coherent valley drive `b_c : W` factors through the
effective input-space normal `A_T_w : X` (representing `(A_c^(ℓ-1))^T w`) and conditioned input
moment `μ_c : X` via `⟨w, b_c⟩ = -⟨A_T_w, μ_c⟩`, any bounded downstream moment `‖μ_c‖ ≤ M_down`
(`0 < M_down`) and positive coherent signal `β_half ≤ |⟨w, b_c⟩|` (`0 < β_half`) force
`β_half / M_down ≤ ‖A_T_w‖` and `0 < ‖A_T_w‖` (hence `A_T_w ≠ 0`, ruling out `A_T_w = 0`
Dirac-atom degeneracy). -/
theorem cellwise_coherent_signal_implies_transversality
    {W X : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    (w b_c : W) (A_T_w μ_c : X) {M_down β_half : ℝ}
    (hadj : inner ℝ w b_c = -inner ℝ A_T_w μ_c)
    (hμ : ‖μ_c‖ ≤ M_down) (hM : 0 < M_down)
    (hcoh : β_half ≤ |inner ℝ w b_c|) (hβ : 0 < β_half) :
    β_half / M_down ≤ ‖A_T_w‖ ∧ 0 < ‖A_T_w‖ ∧ A_T_w ≠ 0 := by
  have habs_eq : |inner ℝ w b_c| = |inner ℝ A_T_w μ_c| := by
    rw [hadj, abs_neg]
  have hcs : |inner ℝ A_T_w μ_c| ≤ ‖A_T_w‖ * ‖μ_c‖ :=
    abs_real_inner_le_norm A_T_w μ_c
  have hmul : ‖A_T_w‖ * ‖μ_c‖ ≤ ‖A_T_w‖ * M_down :=
    mul_le_mul_of_nonneg_left hμ (norm_nonneg A_T_w)
  have hle : β_half ≤ ‖A_T_w‖ * M_down := by linarith
  have hdiv : β_half / M_down ≤ ‖A_T_w‖ := (div_le_iff₀ hM).mpr hle
  have hpos : 0 < ‖A_T_w‖ := lt_of_lt_of_le (div_pos hβ hM) hdiv
  exact ⟨hdiv, hpos, norm_pos_iff.mp hpos⟩

/-- **Multi-Step ReLU Neuron Norm-Balance Trajectory & Finite-Horizon Outgoing Suppression
(Issue 1-2B)**:
Iterating `relu_neuron_norm_balance_one_step` along a plain SGD trajectory (`λ_WD = 0`)
`u (τ + 1) = u τ - η • g_u τ`, `w (τ + 1) = w τ - η • g_w τ` satisfying node-wise positive
homogeneity `⟨w τ, g_w τ⟩ = ⟨u τ, g_u τ⟩` and `‖g_u τ‖² + ‖g_w τ‖² ≤ G_pair_sq` yields for all
`t : ℕ`:
`|(‖u t‖² - ‖w t‖²) - (‖u 0‖² - ‖w 0‖²)| ≤ t * η² * G_pair_sq`,
and whenever `|‖u 0‖² - ‖w 0‖²| ≤ ε_bal_sq` and `t * η ≤ H_mem` (`0 ≤ η`),
`‖u t‖² ≤ ‖w t‖² + ε_bal_sq + H_mem * η * G_pair_sq`. -/
theorem relu_neuron_norm_balance_trajectory
    {U W : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (u g_u : ℕ → U) (w g_w : ℕ → W) (η G_pair_sq : ℝ)
    (hu_step : ∀ τ, u (τ + 1) = u τ - η • g_u τ)
    (hw_step : ∀ τ, w (τ + 1) = w τ - η • g_w τ)
    (hhom : ∀ τ, inner ℝ (w τ) (g_w τ) = inner ℝ (u τ) (g_u τ))
    (hG : ∀ τ, ‖g_u τ‖ ^ 2 + ‖g_w τ‖ ^ 2 ≤ G_pair_sq) :
    (∀ t : ℕ,
      |(‖u t‖ ^ 2 - ‖w t‖ ^ 2) - (‖u 0‖ ^ 2 - ‖w 0‖ ^ 2)| ≤
        (t : ℝ) * η ^ 2 * G_pair_sq) ∧
    (∀ (t : ℕ) {ε_bal_sq H_mem : ℝ},
      0 ≤ η →
      |‖u 0‖ ^ 2 - ‖w 0‖ ^ 2| ≤ ε_bal_sq →
      (t : ℝ) * η ≤ H_mem →
      ‖u t‖ ^ 2 ≤ ‖w t‖ ^ 2 + ε_bal_sq + H_mem * η * G_pair_sq) := by
  have hdrift : ∀ t : ℕ,
      |(‖u t‖ ^ 2 - ‖w t‖ ^ 2) - (‖u 0‖ ^ 2 - ‖w 0‖ ^ 2)| ≤
        (t : ℝ) * η ^ 2 * G_pair_sq := by
    intro t
    induction t with
    | zero =>
      simp
    | succ t ih =>
      have hone := (relu_neuron_norm_balance_one_step (w t) (g_w t) (u t) (g_u t) η (hhom t)).2
      rw [← hu_step t, ← hw_step t] at hone
      have hstep_le :
          |(‖u (t + 1)‖ ^ 2 - ‖w (t + 1)‖ ^ 2) - (‖u t‖ ^ 2 - ‖w t‖ ^ 2)| ≤
            η ^ 2 * G_pair_sq :=
        le_trans hone (mul_le_mul_of_nonneg_left (hG t) (sq_nonneg η))
      have hih_bounds := abs_le.mp ih
      have hstep_bounds := abs_le.mp hstep_le
      rw [abs_le]
      push_cast
      constructor <;> linarith
  refine ⟨hdrift, ?_⟩
  intro t ε_bal_sq H_mem hη hbal hhor
  have hG_nn : 0 ≤ G_pair_sq :=
    le_trans (add_nonneg (sq_nonneg ‖g_u 0‖) (sq_nonneg ‖g_w 0‖)) (hG 0)
  have hηG_nn : 0 ≤ η * G_pair_sq := mul_nonneg hη hG_nn
  have hhor_mul : ((t : ℝ) * η) * (η * G_pair_sq) ≤ H_mem * (η * G_pair_sq) :=
    mul_le_mul_of_nonneg_right hhor hηG_nn
  have hd_upper := (abs_le.mp (hdrift t)).2
  have hb_upper := (abs_le.mp hbal).2
  linarith

/-- **Isospectral Dual-Gram `ε_dead = η^(1/3)` Small-Norm / Large-Norm Kink Tradeoff
(Issue 1-2B)**:
For `0 < η`, setting the small-norm cutoff `ε_dead := η ^ ((1 : ℝ) / 3)` satisfies:
(a) `ε_dead ^ 2 = η ^ ((2 : ℝ) / 3)` and `η / ε_dead = η ^ ((2 : ℝ) / 3)`, and
(b) for any neuron with `0 ≤ w_norm`, norm-balanced outgoing norm squared
`u_sq ≤ w_norm ^ 2 + Δ_bal` (`0 ≤ Δ_bal`), flip rate `0 ≤ ρ_flip ≤ 1` obeying the large-norm
slab bound `ε_dead < w_norm → ρ_flip ≤ C_slab * η / w_norm` (`0 ≤ C_slab`), and readout ceiling
`u_sq ≤ U_max_sq` (`0 ≤ U_max_sq`), the dual-Gram kink perturbation `u_sq * ρ_flip` is bounded
unconditionally (with zero cone assumption on `w_norm ≤ ε_dead`) by
`max (η ^ ((2 : ℝ) / 3) + Δ_bal) (U_max_sq * C_slab * η ^ ((2 : ℝ) / 3))`. -/
theorem dual_gram_eta_one_third_small_norm_tradeoff
    {η w_norm u_sq Δ_bal ρ_flip C_slab U_max_sq : ℝ}
    (hη : 0 < η)
    (hw_nn : 0 ≤ w_norm)
    (hu_bal : u_sq ≤ w_norm ^ 2 + Δ_bal) (hΔ_nn : 0 ≤ Δ_bal)
    (hρ_nn : 0 ≤ ρ_flip) (hρ_le1 : ρ_flip ≤ 1)
    (hC_nn : 0 ≤ C_slab)
    (hslab : η ^ ((1 : ℝ) / 3) < w_norm → ρ_flip ≤ C_slab * η / w_norm)
    (hu_max : u_sq ≤ U_max_sq) (hU_nn : 0 ≤ U_max_sq) :
    let ε_dead := η ^ ((1 : ℝ) / 3)
    (ε_dead ^ 2 = η ^ ((2 : ℝ) / 3) ∧ η / ε_dead = η ^ ((2 : ℝ) / 3)) ∧
    u_sq * ρ_flip ≤
      max (η ^ ((2 : ℝ) / 3) + Δ_bal) (U_max_sq * C_slab * η ^ ((2 : ℝ) / 3)) := by
  dsimp only
  set ε_dead : ℝ := η ^ ((1 : ℝ) / 3) with hε_def
  have hε_pos : 0 < ε_dead := Real.rpow_pos_of_pos hη ((1 : ℝ) / 3)
  have hη23_pos : 0 < η ^ ((2 : ℝ) / 3) := Real.rpow_pos_of_pos hη ((2 : ℝ) / 3)
  have hsq_eq : ε_dead ^ 2 = η ^ ((2 : ℝ) / 3) := by
    rw [hε_def, ← Real.rpow_natCast (η ^ ((1 : ℝ) / 3)) 2, ← Real.rpow_mul hη.le]
    norm_num
  have hdiv_eq : η / ε_dead = η ^ ((2 : ℝ) / 3) := by
    have hprod_eq : η ^ ((2 : ℝ) / 3) * ε_dead = η := by
      rw [hε_def, ← Real.rpow_add hη]
      have h1 : (2 : ℝ) / 3 + (1 : ℝ) / 3 = 1 := by norm_num
      rw [h1, Real.rpow_one]
    calc
      η / ε_dead = (η ^ ((2 : ℝ) / 3) * ε_dead) / ε_dead := by rw [hprod_eq]
      _ = η ^ ((2 : ℝ) / 3) := mul_div_cancel_right₀ _ hε_pos.ne'
  refine ⟨⟨hsq_eq, hdiv_eq⟩, ?_⟩
  by_cases hu_pos : 0 ≤ u_sq
  · by_cases hw_le : w_norm ≤ ε_dead
    · have hw_sq : w_norm ^ 2 ≤ η ^ ((2 : ℝ) / 3) := by
        calc
          w_norm ^ 2 ≤ ε_dead ^ 2 := pow_le_pow_left₀ hw_nn hw_le 2
          _ = η ^ ((2 : ℝ) / 3) := hsq_eq
      have hprod : u_sq * ρ_flip ≤ η ^ ((2 : ℝ) / 3) + Δ_bal := by
        calc
          u_sq * ρ_flip ≤ u_sq * 1 := mul_le_mul_of_nonneg_left hρ_le1 hu_pos
          _ = u_sq := mul_one u_sq
          _ ≤ w_norm ^ 2 + Δ_bal := hu_bal
          _ ≤ η ^ ((2 : ℝ) / 3) + Δ_bal := by linarith
      exact le_trans hprod (le_max_left _ _)
    · have hw_gt : ε_dead < w_norm := lt_of_not_ge hw_le
      have hρ_bound : ρ_flip ≤ C_slab * η ^ ((2 : ℝ) / 3) := by
        calc
          ρ_flip ≤ C_slab * η / w_norm := hslab hw_gt
          _ ≤ C_slab * η / ε_dead :=
            div_le_div_of_nonneg_left (mul_nonneg hC_nn hη.le) hε_pos hw_gt.le
          _ = C_slab * (η / ε_dead) := mul_div_assoc C_slab η ε_dead
          _ = C_slab * η ^ ((2 : ℝ) / 3) := by rw [hdiv_eq]
      have hprod : u_sq * ρ_flip ≤ U_max_sq * C_slab * η ^ ((2 : ℝ) / 3) := by
        calc
          u_sq * ρ_flip ≤ U_max_sq * ρ_flip := mul_le_mul_of_nonneg_right hu_max hρ_nn
          _ ≤ U_max_sq * (C_slab * η ^ ((2 : ℝ) / 3)) :=
            mul_le_mul_of_nonneg_left hρ_bound hU_nn
          _ = U_max_sq * C_slab * η ^ ((2 : ℝ) / 3) := by ring
      exact le_trans hprod (le_max_right _ _)
  · have hu_neg : u_sq ≤ 0 := le_of_not_ge hu_pos
    have hnonpos : u_sq * ρ_flip ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hu_neg hρ_nn
    have hnonneg : 0 ≤ η ^ ((2 : ℝ) / 3) + Δ_bal := add_nonneg hη23_pos.le hΔ_nn
    exact le_trans (le_trans hnonpos hnonneg) (le_max_left _ _)

/-- **Witness-Net Parameter-Lipschitz Slab Inflation (Issue 1-2C)**:
If pre-activation `z_θ` at a data-dependent parameter `θ` lies within `L_z * ε_net` of the
deterministic witness pre-activation `z_net` (`|z_θ - z_net| ≤ L_z * ε_net`), changes by at
most `|Δz_θ| ≤ Δ_step` across one SGD step, and flips sign across the step
(`z_θ * (z_θ + Δz_θ) ≤ 0`), then `|z_net| ≤ Δ_step + L_z * ε_net`. Hence every in-sample gate
flip along any trajectory inside the `ε_net`-neighborhood of `θ_net` falls inside the
deterministic inflated slab of `θ_net`. -/
theorem witness_net_lipschitz_slab_inflation
    {z_θ z_net Δz_θ L_z ε_net Δ_step : ℝ}
    (hlip : |z_θ - z_net| ≤ L_z * ε_net)
    (hstep : |Δz_θ| ≤ Δ_step)
    (hflip : z_θ * (z_θ + Δz_θ) ≤ 0) :
    |z_net| ≤ Δ_step + L_z * ε_net := by
  have hstep_bounds := abs_le.mp hstep
  have hlip_bounds := abs_le.mp hlip
  have hz_bounds : -Δ_step ≤ z_θ ∧ z_θ ≤ Δ_step := by
    rcases lt_trichotomy z_θ 0 with hz_neg | hz_zero | hz_pos
    · have hsum_nn : 0 ≤ z_θ + Δz_θ := by
        by_contra hlt
        push Not at hlt
        have hpos_prod : 0 < z_θ * (z_θ + Δz_θ) := mul_pos_of_neg_of_neg hz_neg hlt
        linarith
      constructor <;> linarith
    · subst hz_zero
      constructor <;> linarith
    · have hsum_np : z_θ + Δz_θ ≤ 0 := by
        by_contra hgt
        push Not at hgt
        have hpos_prod : 0 < z_θ * (z_θ + Δz_θ) := mul_pos hz_pos hgt
        linarith
      constructor <;> linarith
  rw [abs_le]
  constructor <;> linarith

end
end
end Paper.Math.Bootstrap
