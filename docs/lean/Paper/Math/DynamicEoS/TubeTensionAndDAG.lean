module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.DynamicEoS.CubicHermiteClosure
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.5) — Multi-Step Loss-Balance Telescoping, Tube-Tension Pinch, and DAG Non-Explosion

Section 13 of Bridge 5B: multi-step full-`ℝ^P` loss-balance telescoping, smoothness-free
tube-residence tension pinch, and bounded-activation upper-triangular DAG non-explosion.
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 13: Multi-Step Full-`ℝ^P` Loss-Balance Telescoping, Smoothness-Free Tube-Residence Tension Pinch, and Bounded-Activation Upper-Triangular DAG Non-Explosion -/

/-- Exact telescoping sum over `Finset.Ico t₁ t₂` (`t₁ ≤ t₂`) for any scalar trajectory
`f : ℕ → ℝ`. -/
lemma sum_Ico_succ_sub (f : ℕ → ℝ) {t₁ t₂ : ℕ} (ht : t₁ ≤ t₂) :
    ∑ t ∈ Finset.Ico t₁ t₂, (f (t + 1) - f t) = f t₂ - f t₁ := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le ht
  clear ht
  induction n with
  | zero =>
    simp
  | succ n ih =>
    rw [← Nat.add_assoc, Finset.sum_Ico_succ_top (Nat.le_add_right t₁ n), ih]
    ring

/-- **Multi-Step Full-`ℝ^P` Loss-Balance Telescoping & Window Tension Pinch**:
Given a loss trajectory `L_val : ℕ → ℝ`, gradient squared norms `G_norm_sq : ℕ → ℝ`,
Gauss–Newton quadratic forms `Q_GN : ℕ → ℝ`, step remainders `R_rem : ℕ → ℝ`, and step size
`η > 0` satisfying the 1-step GN quadratic increment lower bound on `[t₁, t₂)`:
1. **Exact full-`ℝ^P` telescoping (`t₁ ≤ t₂`)**:
   `∑ t ∈ Finset.Ico t₁ t₂, (η^2 / 2) * (Q_GN t - (2 / η) * G_norm_sq t) ≤
     L_val t₂ - L_val t₁ + ∑ t ∈ Finset.Ico t₁ t₂, R_rem t`;
2. **CC-fiber window tension pinch (`t₁ < t₂`)**:
   Whenever `G_norm_sq t = G_rest_sq t + τ t * G_w_sq t` and
   `Q_GN t ≥ (1 / 2) * (τ t)^2 * Q_w t - Q_rest t` across `[t₁, t₂)`, there exists at least
   one step `t_star ∈ Finset.Ico t₁ t₂` whose quadratic tension balance is bounded by the
   window average `(L_val t₂ - L_val t₁ + ∑ t ∈ Finset.Ico t₁ t₂, R_rem t) / (t₂ - t₁)`,
   ruling out persistent super-EoS high-tension states across multiple steps in full `ℝ^P`. -/
theorem multistep_full_RP_loss_balance_telescoping
    (L_val G_norm_sq Q_GN R_rem : ℕ → ℝ)
    {t₁ t₂ : ℕ} {η : ℝ}
    (hη : 0 < η) (ht : t₁ ≤ t₂)
    (hstep_lb : ∀ t ∈ Finset.Ico t₁ t₂,
      -η * G_norm_sq t + (η ^ 2 / 2) * Q_GN t - R_rem t ≤ L_val (t + 1) - L_val t) :
    (∑ t ∈ Finset.Ico t₁ t₂, (η ^ 2 / 2) * (Q_GN t - (2 / η) * G_norm_sq t) ≤
      L_val t₂ - L_val t₁ + ∑ t ∈ Finset.Ico t₁ t₂, R_rem t) ∧
    (t₁ < t₂ →
      ∀ (τ G_rest_sq G_w_sq Q_w Q_rest : ℕ → ℝ),
        (∀ t ∈ Finset.Ico t₁ t₂, G_norm_sq t = G_rest_sq t + τ t * G_w_sq t) →
        (∀ t ∈ Finset.Ico t₁ t₂, (1 / 2) * (τ t) ^ 2 * Q_w t - Q_rest t ≤ Q_GN t) →
        ∃ t_star ∈ Finset.Ico t₁ t₂,
          (η ^ 2 / 2) *
            ((1 / 2) * (τ t_star) ^ 2 * Q_w t_star - Q_rest t_star -
              (2 / η) * (G_rest_sq t_star + τ t_star * G_w_sq t_star)) ≤
          (L_val t₂ - L_val t₁ + ∑ t ∈ Finset.Ico t₁ t₂, R_rem t) /
            ((t₂ - t₁ : ℕ) : ℝ)) := by
  have hη_ne : η ≠ 0 := hη.ne'
  have hpt : ∀ t ∈ Finset.Ico t₁ t₂,
      (η ^ 2 / 2) * (Q_GN t - (2 / η) * G_norm_sq t) ≤
        (L_val (t + 1) - L_val t) + R_rem t := by
    intro t ht_mem
    have h1 := hstep_lb t ht_mem
    have hid : (η ^ 2 / 2) * (Q_GN t - (2 / η) * G_norm_sq t) =
        -η * G_norm_sq t + (η ^ 2 / 2) * Q_GN t := by
      field_simp [hη_ne]
      ring
    rw [hid]
    linarith
  have htele :
      ∑ t ∈ Finset.Ico t₁ t₂, (η ^ 2 / 2) * (Q_GN t - (2 / η) * G_norm_sq t) ≤
        L_val t₂ - L_val t₁ + ∑ t ∈ Finset.Ico t₁ t₂, R_rem t := by
    have hsum := Finset.sum_le_sum hpt
    rwa [Finset.sum_add_distrib, sum_Ico_succ_sub L_val ht] at hsum
  refine ⟨htele, ?_⟩
  intro ht_lt τ G_rest_sq G_w_sq Q_w Q_rest hG_decomp hQ_lb
  let φ : ℕ → ℝ := fun t =>
    (η ^ 2 / 2) *
      ((1 / 2) * (τ t) ^ 2 * Q_w t - Q_rest t -
        (2 / η) * (G_rest_sq t + τ t * G_w_sq t))
  have hη2_nn : (0 : ℝ) ≤ η ^ 2 / 2 := by positivity
  have hφ_le : ∀ t ∈ Finset.Ico t₁ t₂,
      φ t ≤ (η ^ 2 / 2) * (Q_GN t - (2 / η) * G_norm_sq t) := by
    intro t ht_mem
    dsimp [φ]
    rw [hG_decomp t ht_mem]
    exact mul_le_mul_of_nonneg_left
      (sub_le_sub_right (hQ_lb t ht_mem) ((2 / η) * (G_rest_sq t + τ t * G_w_sq t))) hη2_nn
  have hφ_sum :
      ∑ t ∈ Finset.Ico t₁ t₂, φ t ≤
        L_val t₂ - L_val t₁ + ∑ t ∈ Finset.Ico t₁ t₂, R_rem t :=
    le_trans (Finset.sum_le_sum hφ_le) htele
  have hne : (Finset.Ico t₁ t₂).Nonempty :=
    ⟨t₁, Finset.mem_Ico.mpr ⟨le_rfl, ht_lt⟩⟩
  obtain ⟨t_star, ht_star_mem, ht_star_min⟩ :=
    Finset.exists_min_image (Finset.Ico t₁ t₂) φ hne
  have hmin_sum : φ t_star * ((t₂ - t₁ : ℕ) : ℝ) ≤ ∑ t ∈ Finset.Ico t₁ t₂, φ t := by
    have hconst : ∑ _t ∈ Finset.Ico t₁ t₂, φ t_star ≤ ∑ t ∈ Finset.Ico t₁ t₂, φ t :=
      Finset.sum_le_sum fun t ht_mem => ht_star_min t ht_mem
    rw [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul, mul_comm] at hconst
    exact hconst
  have hlen_pos : (0 : ℝ) < ((t₂ - t₁ : ℕ) : ℝ) :=
    Nat.cast_pos.mpr (Nat.sub_pos_of_lt ht_lt)
  exact ⟨t_star, ht_star_mem, (le_div_iff₀ hlen_pos).mpr (le_trans hmin_sum hφ_sum)⟩

/-- **Hilbert-Space CC-Fiber Multi-Step Window Tension Pinch**:
Direct coupling of `full_space_colinear_gn_lower_bound` (`Q_GN t = ‖u_rest t + τ t • u_w t‖^2`)
with `multistep_full_RP_loss_balance_telescoping` over any non-empty step window `[t₁, t₂)`. -/
theorem multistep_full_RP_cc_fiber_window_pinch
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (u_rest u_w : ℕ → F)
    (L_val τ G_rest_sq G_w_sq R_rem : ℕ → ℝ)
    {t₁ t₂ : ℕ} {η : ℝ}
    (hη : 0 < η) (ht_lt : t₁ < t₂)
    (hstep_lb : ∀ t ∈ Finset.Ico t₁ t₂,
      -η * (G_rest_sq t + τ t * G_w_sq t) +
        (η ^ 2 / 2) * ‖u_rest t + τ t • u_w t‖ ^ 2 - R_rem t ≤
        L_val (t + 1) - L_val t) :
    ∃ t_star ∈ Finset.Ico t₁ t₂,
      (η ^ 2 / 2) *
        ((1 / 2) * (τ t_star) ^ 2 * ‖u_w t_star‖ ^ 2 - ‖u_rest t_star‖ ^ 2 -
          (2 / η) * (G_rest_sq t_star + τ t_star * G_w_sq t_star)) ≤
      (L_val t₂ - L_val t₁ + ∑ t ∈ Finset.Ico t₁ t₂, R_rem t) /
        ((t₂ - t₁ : ℕ) : ℝ) := by
  have htele :=
    multistep_full_RP_loss_balance_telescoping
      L_val (fun t => G_rest_sq t + τ t * G_w_sq t)
      (fun t => ‖u_rest t + τ t • u_w t‖ ^ 2) R_rem hη ht_lt.le hstep_lb
  exact htele.2 ht_lt τ G_rest_sq G_w_sq (fun t => ‖u_w t‖ ^ 2) (fun t => ‖u_rest t‖ ^ 2)
    (fun _ _ => rfl)
    (fun t _ => full_space_colinear_gn_lower_bound (u_rest t) (u_w t) (τ t))

/-- Centered variance identity on the `k`-simplex (`1 ≤ k`, `∑ j, a j = 1`):
`∑ j : Fin k, (a j - 1 / k)^2 = (∑ j : Fin k, a j^2) - 1 / k`. -/
lemma simplex_centered_sq_sum {k : ℕ} (hk : 1 ≤ k) (a : Fin k → ℝ)
    (ha_sum : ∑ j : Fin k, a j = 1) :
    ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = (∑ j : Fin k, a j ^ 2) - 1 / (k : ℝ) := by
  have hk_ne : (k : ℝ) ≠ 0 := (Nat.cast_pos.mpr (by omega)).ne'
  have hexp : ∀ j : Fin k,
      (a j - 1 / (k : ℝ)) ^ 2 =
        a j ^ 2 + (-(2 / (k : ℝ)) * a j + (1 / (k : ℝ)) ^ 2) := fun _ => by
    ring
  simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ha_sum]
  field_simp [hk_ne]
  ring

/-- Microscopic 1-step SGD mean-deviation decomposition on a `k`-unit CC tube:
if `w_next j = w j - η • (a j • g_w + e j)` with `∑ j, a j = 1`, then the pre-step tubular
perturbation `d_pre j = (w j - w_bar) - η • (e j - e_bar)` satisfies `∑ j, d_pre j = 0` and
`w_next j - w_next_bar = d_pre j - η • ((a j - 1 / k) • g_w)`. -/
lemma one_step_cc_tube_deviation_decomposition
    {W : Type*} [AddCommGroup W] [Module ℝ W]
    {k : ℕ} (hk : 1 ≤ k)
    (w w_next e : Fin k → W) (g_w : W) (a : Fin k → ℝ) (η : ℝ)
    (ha_sum : ∑ j : Fin k, a j = 1)
    (hw_step : ∀ j : Fin k, w_next j = w j - η • (a j • g_w + e j)) :
    let w_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, w i
    let e_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, e i
    let w_next_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, w_next i
    let d_pre : Fin k → W := fun j => (w j - w_bar) - η • (e j - e_bar)
    (∑ j : Fin k, d_pre j = 0) ∧
    (∀ j : Fin k, w_next j - w_next_bar = d_pre j - η • ((a j - 1 / (k : ℝ)) • g_w)) := by
  intro w_bar e_bar w_next_bar d_pre
  have hk_ne : (k : ℝ) ≠ 0 := (Nat.cast_pos.mpr (by omega)).ne'
  have hmean_zero : ∀ v : Fin k → W,
      ∑ j : Fin k, (v j - (1 / (k : ℝ)) • ∑ i : Fin k, v i) = 0 := fun v => by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
      show (k : ℝ) * (1 / (k : ℝ)) = 1 by field_simp [hk_ne], one_smul, sub_self]
  constructor
  · dsimp [d_pre, w_bar, e_bar]
    rw [Finset.sum_sub_distrib, ← Finset.smul_sum, hmean_zero w, hmean_zero e,
      smul_zero, sub_zero]
  · intro j
    have hw_next_sum :
        ∑ i : Fin k, w_next i =
          (∑ i : Fin k, w i) - η • (g_w + ∑ i : Fin k, e i) := by
      simp_rw [hw_step]
      rw [Finset.sum_sub_distrib, ← Finset.smul_sum, Finset.sum_add_distrib,
        ← Finset.sum_smul, ha_sum, one_smul]
    have hw_next_bar_eq :
        w_next_bar = w_bar - η • ((1 / (k : ℝ)) • g_w + e_bar) := by
      dsimp [w_next_bar, w_bar, e_bar]
      rw [hw_next_sum, smul_sub, smul_comm (1 / (k : ℝ)) η, smul_add]
    dsimp [d_pre]
    rw [hw_step j, hw_next_bar_eq]
    simp only [smul_add, smul_sub, sub_smul]
    abel

/-- **1-Step Smoothness-Free Tube-Residence Geometric Tension Pinch (`ReLU` & `tanh`)**:
In any real Hilbert space `W`, with zero `C^2` smoothness requirement (valid across `ReLU` kinks
and for `tanh`), if `k ≥ 1` units satisfy
`w_next j - w_next_bar = d_pre j - η • ((a j - 1 / k) • g_w)` with `∑ j, a j = 1`, `η > 0`,
`0 < ‖g_w‖`, pre-step tubular bound `∑ j, ‖d_pre j‖^2 ≤ δ_tube^2`, and 1-step post-update
tube residence `∑ j, ‖w_next j - w_next_bar‖^2 ≤ δ_tube^2`:
1. **General tubular pinch**:
   `(∑ j, a j^2) - 1 / k ≤ 4 * δ_tube^2 / (η^2 * ‖g_w‖^2)`;
2. **Exact-fiber corollary (`d_pre = 0`)**:
   `(∑ j, a j^2) - 1 / k ≤ δ_tube^2 / (η^2 * ‖g_w‖^2)`. -/
theorem one_step_tube_residence_smoothness_free_tension_pinch
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {k : ℕ} (hk : 1 ≤ k)
    (_w w_next d_pre : Fin k → W) (w_next_bar g_w : W) (a : Fin k → ℝ)
    {η δ_tube : ℝ}
    (hη : 0 < η) (hgw : 0 < ‖g_w‖) (_hδ : 0 ≤ δ_tube)
    (ha_sum : ∑ j : Fin k, a j = 1)
    (_hd_zero : ∑ j : Fin k, d_pre j = 0)
    (hstep_dev : ∀ j : Fin k,
      w_next j - w_next_bar = d_pre j - η • ((a j - 1 / (k : ℝ)) • g_w))
    (hd_tube : ∑ j : Fin k, ‖d_pre j‖ ^ 2 ≤ δ_tube ^ 2)
    (hpost_tube : ∑ j : Fin k, ‖w_next j - w_next_bar‖ ^ 2 ≤ δ_tube ^ 2) :
    ((∑ j : Fin k, a j ^ 2) - 1 / (k : ℝ) ≤ 4 * δ_tube ^ 2 / (η ^ 2 * ‖g_w‖ ^ 2)) ∧
    ((∀ j : Fin k, d_pre j = 0) →
      (∑ j : Fin k, a j ^ 2) - 1 / (k : ℝ) ≤ δ_tube ^ 2 / (η ^ 2 * ‖g_w‖ ^ 2)) := by
  let u : Fin k → W := fun j => η • ((a j - 1 / (k : ℝ)) • g_w)
  have hu_eq : ∀ j : Fin k, u j = d_pre j - (w_next j - w_next_bar) := fun j => by
    dsimp [u]
    rw [hstep_dev j]
    abel
  have hu_norm_sq : ∀ j : Fin k,
      ‖u j‖ ^ 2 = (η ^ 2 * ‖g_w‖ ^ 2) * (a j - 1 / (k : ℝ)) ^ 2 := fun j => by
    dsimp [u]
    rw [smul_smul, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  have hu_sum :
      ∑ j : Fin k, ‖u j‖ ^ 2 =
        (η ^ 2 * ‖g_w‖ ^ 2) * ((∑ j : Fin k, a j ^ 2) - 1 / (k : ℝ)) := by
    simp_rw [hu_norm_sq, ← Finset.mul_sum, simplex_centered_sq_sum hk a ha_sum]
  have hdenom_pos : 0 < η ^ 2 * ‖g_w‖ ^ 2 := by positivity
  constructor
  · have hpar : ∀ d v : W, ‖d - v‖ ^ 2 ≤ 2 * ‖v‖ ^ 2 + 2 * ‖d‖ ^ 2 := fun d v => by
      have h1 : ‖d - v‖ ^ 2 = ‖d‖ ^ 2 - 2 * inner ℝ d v + ‖v‖ ^ 2 := norm_sub_sq_real d v
      have h2 : ‖d + v‖ ^ 2 = ‖d‖ ^ 2 + 2 * inner ℝ d v + ‖v‖ ^ 2 := norm_add_sq_real d v
      have h3 : 0 ≤ ‖d + v‖ ^ 2 := sq_nonneg _
      linarith
    have hu_ub : ∑ j : Fin k, ‖u j‖ ^ 2 ≤ 4 * δ_tube ^ 2 := by
      have hpt : ∀ j : Fin k,
          ‖u j‖ ^ 2 ≤ 2 * ‖w_next j - w_next_bar‖ ^ 2 + 2 * ‖d_pre j‖ ^ 2 := fun j => by
        rw [hu_eq j]
        exact hpar (d_pre j) (w_next j - w_next_bar)
      have hsum :
          ∑ j : Fin k, ‖u j‖ ^ 2 ≤
            ∑ j : Fin k, (2 * ‖w_next j - w_next_bar‖ ^ 2 + 2 * ‖d_pre j‖ ^ 2) :=
        Finset.sum_le_sum fun j _ => hpt j
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hsum
      linarith [hsum, hd_tube, hpost_tube]
    rw [le_div_iff₀ hdenom_pos, mul_comm, ← hu_sum]
    exact hu_ub
  · intro hd0
    have hu_exact :
        ∑ j : Fin k, ‖u j‖ ^ 2 = ∑ j : Fin k, ‖w_next j - w_next_bar‖ ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hu_eq j, hd0 j, zero_sub, norm_neg]
    rw [le_div_iff₀ hdenom_pos, mul_comm, ← hu_sum, hu_exact]
    exact hpost_tube

/-- **Standalone Exact-Fiber Tube-Residence Corollary (`d_pre = 0`)**:
On an exact CC fiber (`w_next j - w_next_bar = -η • ((a j - 1 / k) • g_w)`), post-step tube
residence `∑ j, ‖w_next j - w_next_bar‖^2 ≤ δ_tube^2` pinches tension without the factor `4`:
`(∑ j, a j^2) - 1 / k ≤ δ_tube^2 / (η^2 * ‖g_w‖^2)`. -/
theorem one_step_exact_fiber_tube_residence_tension_pinch
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {k : ℕ} (hk : 1 ≤ k)
    (w_next : Fin k → W) (w_next_bar g_w : W) (a : Fin k → ℝ)
    {η δ_tube : ℝ}
    (hη : 0 < η) (hgw : 0 < ‖g_w‖) (hδ : 0 ≤ δ_tube)
    (ha_sum : ∑ j : Fin k, a j = 1)
    (hstep_exact : ∀ j : Fin k,
      w_next j - w_next_bar = -η • ((a j - 1 / (k : ℝ)) • g_w))
    (hpost_tube : ∑ j : Fin k, ‖w_next j - w_next_bar‖ ^ 2 ≤ δ_tube ^ 2) :
    (∑ j : Fin k, a j ^ 2) - 1 / (k : ℝ) ≤ δ_tube ^ 2 / (η ^ 2 * ‖g_w‖ ^ 2) := by
  have hmain :=
    one_step_tube_residence_smoothness_free_tension_pinch
      hk w_next w_next (fun _ => (0 : W)) w_next_bar g_w a
      hη hgw hδ ha_sum (by simp)
      (fun j => by simpa [zero_sub] using hstep_exact j)
      (by simpa using sq_nonneg δ_tube)
      hpost_tube
  exact hmain.2 (fun _ => rfl)

/-- Single upper-triangular DAG envelope relaxation step: layer `ℓ` depends strictly on upstream
layers `r > ℓ` (`Finset.univ.filter (fun r => ℓ < r)`), with empty product `= 1` at the top
layer `ℓ = L`. -/
def dagUpperStep (L : ℕ) (H : ℝ) (W₀ C_layer : Fin (L + 1) → ℝ)
    (B : Fin (L + 1) → ℝ) : Fin (L + 1) → ℝ :=
  fun ℓ => W₀ ℓ + H * C_layer ℓ *
    ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r), B r

/-- Structural `Nat`-iterate of `dagUpperStep`, stabilizing across all `L + 1` layers in `L + 1`
downward sweeps from `ℓ = L` to `ℓ = 0`. -/
def dagUpperIter (L : ℕ) (H : ℝ) (W₀ C_layer : Fin (L + 1) → ℝ) :
    ℕ → Fin (L + 1) → ℝ
  | 0 => W₀
  | k + 1 => dagUpperStep L H W₀ C_layer (dagUpperIter L H W₀ C_layer k)

/-- Downward-recursive upper-triangular DAG weight-norm envelope
`dagUpperEnvelope (L : ℕ) (H : ℝ) (W₀ C_layer : Fin (L + 1) → ℝ) : Fin (L + 1) → ℝ`
satisfying `B_env ℓ = W₀ ℓ + H * C_layer ℓ * ∏ r > ℓ, B_env r` from `ℓ = L` down to `ℓ = 0`. -/
def dagUpperEnvelope (L : ℕ) (H : ℝ) (W₀ C_layer : Fin (L + 1) → ℝ) :
    Fin (L + 1) → ℝ :=
  dagUpperIter L H W₀ C_layer (L + 1)

/-- Exact finite-step stabilization of `dagUpperIter` along the strict upstream DAG order
`L - r.val < L - ℓ.val`. -/
lemma dagUpperIter_stabilize (L : ℕ) (H : ℝ) (W₀ C_layer : Fin (L + 1) → ℝ) :
    ∀ (m k : ℕ) (ℓ : Fin (L + 1)), L - ℓ.val < m → m ≤ k →
      dagUpperIter L H W₀ C_layer (k + 1) ℓ = dagUpperIter L H W₀ C_layer k ℓ := by
  intro m
  induction m with
  | zero =>
    intro _ _ hlt _
    omega
  | succ m ih =>
    intro k ℓ hlt hmk
    obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
    have hm : m ≤ k' := by omega
    have hprod :
        ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r),
          dagUpperIter L H W₀ C_layer (k' + 1) r =
        ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r),
          dagUpperIter L H W₀ C_layer k' r := by
      refine Finset.prod_congr rfl fun r hr => ?_
      have hℓr : ℓ.val < r.val := (Finset.mem_filter.mp hr).2
      have hr_lt : r.val < L + 1 := r.isLt
      exact ih k' r (by omega) hm
    change dagUpperStep L H W₀ C_layer (dagUpperIter L H W₀ C_layer (k' + 1)) ℓ =
      dagUpperStep L H W₀ C_layer (dagUpperIter L H W₀ C_layer k') ℓ
    dsimp [dagUpperStep]
    rw [hprod]

/-- Exact downward fixed-point equation for `dagUpperEnvelope`:
`dagUpperEnvelope L H W₀ C_layer ℓ = W₀ ℓ + H * C_layer ℓ * ∏ r > ℓ, dagUpperEnvelope L H W₀ C_layer r`. -/
theorem dagUpperEnvelope_eq (L : ℕ) (H : ℝ) (W₀ C_layer : Fin (L + 1) → ℝ)
    (ℓ : Fin (L + 1)) :
    dagUpperEnvelope L H W₀ C_layer ℓ =
      W₀ ℓ + H * C_layer ℓ *
        ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r),
          dagUpperEnvelope L H W₀ C_layer r := by
  have hℓ_lt : ℓ.val < L + 1 := ℓ.isLt
  exact (dagUpperIter_stabilize L H W₀ C_layer (L + 1) (L + 1) ℓ (by omega) le_rfl).symm

/-- Elementwise product monotonicity on finite sets for nonnegative real factors. -/
lemma finset_prod_le_prod_nonneg {ι : Type*} [DecidableEq ι] (S : Finset ι)
    (f g : ι → ℝ) (hf : ∀ i ∈ S, 0 ≤ f i) (hfg : ∀ i ∈ S, f i ≤ g i) :
    ∏ i ∈ S, f i ≤ ∏ i ∈ S, g i := by
  induction S using Finset.induction_on with
  | empty =>
    simp
  | @insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have hfa : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hfga : f a ≤ g a := hfg a (Finset.mem_insert_self a s)
    have hga : 0 ≤ g a := le_trans hfa hfga
    have hfs : 0 ≤ ∏ i ∈ s, f i :=
      Finset.prod_nonneg fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have ihs : ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i :=
      ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
        (fun i hi => hfg i (Finset.mem_insert_of_mem hi))
    exact mul_le_mul hfga ihs hfs hga

/-- Nonnegativity of `dagUpperEnvelope` whenever `0 ≤ H`, `0 ≤ W₀`, and `0 ≤ C_layer`. -/
theorem dagUpperEnvelope_nonneg (L : ℕ) {H : ℝ} {W₀ C_layer : Fin (L + 1) → ℝ}
    (hH : 0 ≤ H) (hW₀ : ∀ ℓ : Fin (L + 1), 0 ≤ W₀ ℓ)
    (hC : ∀ ℓ : Fin (L + 1), 0 ≤ C_layer ℓ) :
    ∀ ℓ : Fin (L + 1), 0 ≤ dagUpperEnvelope L H W₀ C_layer ℓ := by
  suffices hiter : ∀ (k : ℕ) (ℓ : Fin (L + 1)), 0 ≤ dagUpperIter L H W₀ C_layer k ℓ from
    hiter (L + 1)
  intro k
  induction k with
  | zero =>
    intro ℓ
    exact hW₀ ℓ
  | succ k ih =>
    intro ℓ
    dsimp [dagUpperIter, dagUpperStep]
    exact add_nonneg (hW₀ ℓ)
      (mul_nonneg (mul_nonneg hH (hC ℓ)) (Finset.prod_nonneg fun r _ => ih r))

/-- **Bounded-Activation (`tanh`) Upper-Triangular DAG Backpropagation Non-Explosion**:
In an `(L + 1)`-layer network with bounded activation (`|σ(z)| ≤ M_σ`, e.g. `tanh` with
`M_σ = 1`) and `L_σ`-Lipschitz slope, hidden-layer activation norms are bounded independently
of downstream weights so backpropagated gradient norms at layer `ℓ` depend strictly on upstream
layers `r > ℓ` (an upper-triangular DAG with zero self-feedback):
`W_norm (t + 1) ℓ ≤ W_norm t ℓ + η * C_layer ℓ * ∏ r > ℓ, W_norm t r`.
Then for **any** initial scale `0 ≤ W_norm 0 ℓ ≤ W₀ ℓ`, **any** step size `η > 0`, and **any**
physical horizon `H ≥ 0` (requiring **no** smallness condition on `W₀` and **no** upper threshold
on `η`, in sharp contrast to positively homogeneous `ReLU`):
1. `0 ≤ dagUpperEnvelope L H W₀ C_layer ℓ` for every layer `ℓ`;
2. Every step `t : ℕ` with `(t : ℝ) * η ≤ H` satisfies
   `W_norm t ℓ ≤ dagUpperEnvelope L H W₀ C_layer ℓ` for all `ℓ : Fin (L + 1)`. -/
theorem bounded_activation_upper_triangular_dag_nonexplosion
    (L : ℕ) {η H : ℝ} (W₀ C_layer : Fin (L + 1) → ℝ)
    (W_norm : ℕ → Fin (L + 1) → ℝ)
    (hη : 0 < η) (hH : 0 ≤ H)
    (hW₀ : ∀ ℓ : Fin (L + 1), 0 ≤ W₀ ℓ)
    (hC : ∀ ℓ : Fin (L + 1), 0 ≤ C_layer ℓ)
    (hW_nonneg : ∀ t (ℓ : Fin (L + 1)), 0 ≤ W_norm t ℓ)
    (hW_init : ∀ ℓ : Fin (L + 1), W_norm 0 ℓ ≤ W₀ ℓ)
    (hW_step : ∀ t (ℓ : Fin (L + 1)),
      W_norm (t + 1) ℓ ≤
        W_norm t ℓ + η * C_layer ℓ *
          ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r), W_norm t r) :
    (∀ ℓ : Fin (L + 1), 0 ≤ dagUpperEnvelope L H W₀ C_layer ℓ) ∧
    (∀ t : ℕ, (t : ℝ) * η ≤ H →
      ∀ ℓ : Fin (L + 1), W_norm t ℓ ≤ dagUpperEnvelope L H W₀ C_layer ℓ) := by
  have hB_nn : ∀ ℓ : Fin (L + 1), 0 ≤ dagUpperEnvelope L H W₀ C_layer ℓ :=
    dagUpperEnvelope_nonneg L hH hW₀ hC
  refine ⟨hB_nn, ?_⟩
  have h_down :
      ∀ (m : ℕ) (ℓ : Fin (L + 1)), L - ℓ.val < m →
        ∀ t : ℕ, (t : ℝ) * η ≤ H →
          W_norm t ℓ ≤ dagUpperEnvelope L H W₀ C_layer ℓ := by
    intro m
    induction m with
    | zero =>
      intro _ hlt _ _
      omega
    | succ m ih =>
      intro ℓ hlt
      let P : ℝ :=
        ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r),
          dagUpperEnvelope L H W₀ C_layer r
      have hP_nn : 0 ≤ P := Finset.prod_nonneg fun r _ => hB_nn r
      have h_traj :
          ∀ τ : ℕ, (τ : ℝ) * η ≤ H →
            W_norm τ ℓ ≤ W₀ ℓ + ((τ : ℝ) * η) * C_layer ℓ * P := by
        intro τ
        induction τ with
        | zero =>
          intro _
          simpa using hW_init ℓ
        | succ τ ih_τ =>
          intro hτ1
          have hτ_le : (τ : ℝ) * η ≤ H :=
            le_trans
              (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (Nat.le_succ τ)) hη.le)
              hτ1
          have hprev := ih_τ hτ_le
          have hprod_le :
              ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r), W_norm τ r ≤ P := by
            refine finset_prod_le_prod_nonneg _ (W_norm τ)
              (dagUpperEnvelope L H W₀ C_layer) (fun r _ => hW_nonneg τ r) fun r hr => ?_
            have hℓr : ℓ.val < r.val := (Finset.mem_filter.mp hr).2
            have hr_lt : r.val < L + 1 := r.isLt
            exact ih r (by omega) τ hτ_le
          have hmul_step :
              η * C_layer ℓ *
                (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r), W_norm τ r) ≤
              η * C_layer ℓ * P :=
            mul_le_mul_of_nonneg_left hprod_le (mul_nonneg hη.le (hC ℓ))
          calc
            W_norm (τ + 1) ℓ
              ≤ W_norm τ ℓ + η * C_layer ℓ *
                  ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => ℓ < r), W_norm τ r :=
                hW_step τ ℓ
            _ ≤ (W₀ ℓ + ((τ : ℝ) * η) * C_layer ℓ * P) + η * C_layer ℓ * P :=
                add_le_add hprev hmul_step
            _ = W₀ ℓ + (((τ + 1 : ℕ) : ℝ) * η) * C_layer ℓ * P := by
                push_cast
                ring
      intro t ht
      have hCP_nn : 0 ≤ C_layer ℓ * P := mul_nonneg (hC ℓ) hP_nn
      calc
        W_norm t ℓ ≤ W₀ ℓ + ((t : ℝ) * η) * C_layer ℓ * P := h_traj t ht
        _ = W₀ ℓ + ((t : ℝ) * η) * (C_layer ℓ * P) := by ring
        _ ≤ W₀ ℓ + H * (C_layer ℓ * P) :=
            add_le_add le_rfl (mul_le_mul_of_nonneg_right ht hCP_nn)
        _ = W₀ ℓ + H * C_layer ℓ * P := by ring
        _ = dagUpperEnvelope L H W₀ C_layer ℓ :=
            (dagUpperEnvelope_eq L H W₀ C_layer ℓ).symm
  intro t ht ℓ
  have hℓ_lt : ℓ.val < L + 1 := ℓ.isLt
  exact h_down (L + 1) ℓ (by omega) t ht

end
end
end Paper.Math.DynamicEoS
