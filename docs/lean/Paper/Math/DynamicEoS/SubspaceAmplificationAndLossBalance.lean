module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.DynamicEoS.HolonomyScaling
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.3) — Line-Segment MVT `(H3)`, CC-Fiber Balance, Pigeonhole Cutoff, and Radial Bootstrap

Sections 7–10 of Bridge 5B: general `ℝ^P` `(H3)` amplification, CC-fiber loss balance,
pigeonhole dynamic cutoff, and stopping-time zero-WD radial bootstrap.
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 7: General `ℝ^P` `(H3)` Amplification via Line-Segment MVT & Davis–Kahan Rotation -/

/-- **General `ℝ^P` Eigenvector-Projection Step Bound (MVT + Davis–Kahan)**:
In an arbitrary real inner-product space `V`, under 1-step SGD `θ_{t+1} = θ_t - η g_t` with
line-segment Hessian-Lipschitz remainder `‖g_next - (g_t - η • H_gt)‖ ≤ (1/2) η² L₃ ‖g_t‖²`,
top eigenvector `⟪H_gt, v_t⟫ = S_t * ⟪g_t, v_t⟫` (`‖v_t‖ ≤ 1`), and Davis–Kahan rotation
`‖v_next - v_t‖ ≤ L₃ η ‖g_t‖ / Δ_gap`, the projected coordinate `⟪g_next, v_next⟫` tracks
`(1 - η S_t) ⟪g_t, v_t⟫` up to `η * ((1/2) η L₃ ‖g_t‖² + G_max L₃ ‖g_t‖ / Δ_gap)`. -/
theorem microscopic_rp_eigenvector_projection_step
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (g_t g_next v_t v_next H_gt : V) (η S_t L₃ Δ_gap G_max : ℝ)
    (hη : 0 < η) (hL₃ : 0 ≤ L₃) (_hΔ : 0 < Δ_gap)
    (hmvt : ‖g_next - (g_t - η • H_gt)‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2)
    (heig : inner ℝ H_gt v_t = S_t * inner ℝ g_t v_t)
    (hv_norm : ‖v_t‖ ≤ 1)
    (hdk : ‖v_next - v_t‖ ≤ L₃ * η * ‖g_t‖ / Δ_gap)
    (hg_next_ub : ‖g_next‖ ≤ G_max) :
    |inner ℝ g_next v_next - (1 - η * S_t) * inner ℝ g_t v_t| ≤
      η * ((1 / 2) * η * L₃ * ‖g_t‖ ^ 2 + G_max * L₃ * ‖g_t‖ / Δ_gap) := by
  have hdecomp : inner ℝ g_next v_next - (1 - η * S_t) * inner ℝ g_t v_t =
      inner ℝ g_next (v_next - v_t) + inner ℝ (g_next - (g_t - η • H_gt)) v_t := by
    rw [inner_sub_right, inner_sub_left, inner_sub_left, inner_smul_left]
    simp only [starRingEnd_apply, star_trivial, heig]
    ring
  have hcs1 : |inner ℝ g_next (v_next - v_t)| ≤ ‖g_next‖ * ‖v_next - v_t‖ :=
    abs_real_inner_le_norm g_next (v_next - v_t)
  have hcs2 : |inner ℝ (g_next - (g_t - η • H_gt)) v_t| ≤
      ‖g_next - (g_t - η • H_gt)‖ * ‖v_t‖ :=
    abs_real_inner_le_norm (g_next - (g_t - η • H_gt)) v_t
  have h1 : ‖g_next‖ * ‖v_next - v_t‖ ≤ G_max * (L₃ * η * ‖g_t‖ / Δ_gap) :=
    mul_le_mul hg_next_ub hdk (norm_nonneg _) (le_trans (norm_nonneg _) hg_next_ub)
  have h2 : ‖g_next - (g_t - η • H_gt)‖ * ‖v_t‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2 := by
    have hmul := mul_le_mul hmvt hv_norm (norm_nonneg _) (by positivity)
    linarith
  have htri := abs_add_le (inner ℝ g_next (v_next - v_t)) (inner ℝ (g_next - (g_t - η • H_gt)) v_t)
  have hring : G_max * (L₃ * η * ‖g_t‖ / Δ_gap) + (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2 =
      η * ((1 / 2) * η * L₃ * ‖g_t‖ ^ 2 + G_max * L₃ * ‖g_t‖ / Δ_gap) := by ring
  rw [hdecomp]
  linarith

/-- **General `ℝ^P` `(H3)` Multiplicative Amplification**:
Whenever `S_t > 2 / η + δ`, `|u_{t+1} - (1 - η S_t) u_t| ≤ η C_pert`, and
`E_t = u_t^2 ≥ (2 C_pert / δ)^2`, we have `E_{t+1} ≥ (1 + η δ) E_t` (and hence `(H3)`). -/
theorem microscopic_rp_gradient_projection_implies_hH3
    {u_t u_next η S_t δ C_pert E_sat : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (hC : 0 ≤ C_pert)
    (hS : 2 / η + δ < S_t)
    (hstep : |u_next - (1 - η * S_t) * u_t| ≤ η * C_pert)
    (hfloor : (2 * C_pert / δ) ^ 2 ≤ u_t ^ 2) :
    (1 + η * δ) * u_t ^ 2 ≤ u_next ^ 2 ∧
    min ((1 + η * δ) * u_t ^ 2) E_sat ≤ u_next ^ 2 := by
  have hηS : 2 + η * δ < η * S_t := by
    have hmul := mul_lt_mul_of_pos_left hS hη
    have hcancel : η * (2 / η + δ) = 2 + η * δ := by field_simp [hη.ne']
    linarith
  have hneg : 1 - η * S_t < -(1 + η * δ) := by linarith
  have hneg_lt : 1 - η * S_t < 0 := by linarith [mul_pos hη hδ]
  have habs_fac : 1 + η * δ ≤ |1 - η * S_t| := by
    rw [abs_of_neg hneg_lt]
    linarith
  have hlin : (1 + η * δ) * |u_t| ≤ |(1 - η * S_t) * u_t| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right habs_fac (abs_nonneg _)
  have hrev : |(1 - η * S_t) * u_t| - |u_next| ≤ η * C_pert := by
    have h1 := abs_sub_abs_le_abs_sub ((1 - η * S_t) * u_t) u_next
    rw [abs_sub_comm] at h1
    linarith
  have hfloor_abs : 2 * C_pert / δ ≤ |u_t| := by
    have hnonneg : 0 ≤ 2 * C_pert / δ := by positivity
    nlinarith [sq_abs u_t, abs_nonneg u_t]
  have hC_ub : η * C_pert ≤ (η * δ / 2) * |u_t| := by
    have hmul : δ * (2 * C_pert / δ) ≤ δ * |u_t| :=
      mul_le_mul_of_nonneg_left hfloor_abs hδ.le
    have hcancel : δ * (2 * C_pert / δ) = 2 * C_pert := by field_simp [hδ.ne']
    have h2C : C_pert ≤ (δ / 2) * |u_t| := by linarith
    have hmulη := mul_le_mul_of_nonneg_left h2C hη.le
    linarith
  have hu_grow : (1 + η * δ / 2) * |u_t| ≤ |u_next| := by linarith
  have hsq : (1 + η * δ / 2) ^ 2 * u_t ^ 2 ≤ u_next ^ 2 := by
    have hpow := pow_le_pow_left₀ (by positivity : 0 ≤ (1 + η * δ / 2) * |u_t|) hu_grow 2
    rw [mul_pow, sq_abs, sq_abs] at hpow
    exact hpow
  have hamp : (1 + η * δ) * u_t ^ 2 ≤ u_next ^ 2 := by
    have h1 : 1 + η * δ ≤ (1 + η * δ / 2) ^ 2 := by nlinarith [sq_nonneg (η * δ)]
    have h2 : (1 + η * δ) * u_t ^ 2 ≤ (1 + η * δ / 2) ^ 2 * u_t ^ 2 :=
      mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    linarith
  exact ⟨hamp, le_trans (min_le_left _ _) hamp⟩

/-- **General `ℝ^P` Unstable-Subspace Projection Step Bound (MVT + Subspace Davis–Kahan)**:
In an arbitrary real normed space `V`, under 1-step SGD `θ_{t+1} = θ_t - η g_t` with
line-segment Hessian-Lipschitz remainder `‖g_next - (g_t - η • H_gt)‖ ≤ (1/2) η² L₃ ‖g_t‖²`,
an unstable-subspace orthogonal projection `P_t` (`‖P_t‖ ≤ 1`) commuting with the Hessian
(`P_t H_gt = H_P_gt`) on which `‖P_t g_t - η • H_P_gt‖ ≥ (1 + η δ) ‖P_t g_t‖` (allowing
arbitrary eigenvalue multiplicity/crossing inside `ran(P_t)` above `2/η + δ`), and subspace
Davis–Kahan rotation `‖P_next - P_t‖ ≤ L₃ η ‖g_t‖ / Δ_gap`, the projected norm `‖P_next g_next‖`
satisfies `‖P_next g_next‖ ≥ (1 + η δ) ‖P_t g_t‖ - η C_pert`. -/
theorem microscopic_rp_subspace_projection_step
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (g_t g_next H_gt H_P_gt : V) (P_t P_next : V →L[ℝ] V)
    (η δ L₃ Δ_gap G_max : ℝ)
    (hP_norm : ‖P_t‖ ≤ 1)
    (hdk : ‖P_next - P_t‖ ≤ L₃ * η * ‖g_t‖ / Δ_gap)
    (hmvt : ‖g_next - (g_t - η • H_gt)‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2)
    (hP_comm : P_t H_gt = H_P_gt)
    (hamp : (1 + η * δ) * ‖P_t g_t‖ ≤ ‖P_t g_t - η • H_P_gt‖)
    (hg_next_ub : ‖g_next‖ ≤ G_max) :
    (1 + η * δ) * ‖P_t g_t‖ -
        η * ((1 / 2) * η * L₃ * ‖g_t‖ ^ 2 + G_max * L₃ * ‖g_t‖ / Δ_gap) ≤
      ‖P_next g_next‖ := by
  have hdecomp : P_t g_t - η • H_P_gt =
      P_next g_next - (P_next - P_t) g_next - P_t (g_next - (g_t - η • H_gt)) := by
    rw [sub_apply, map_sub, map_sub, map_smul, hP_comm]
    abel
  have htri : ‖P_t g_t - η • H_P_gt‖ ≤
      ‖P_next g_next‖ + ‖(P_next - P_t) g_next‖ + ‖P_t (g_next - (g_t - η • H_gt))‖ := by
    rw [hdecomp]
    calc
      ‖P_next g_next - (P_next - P_t) g_next - P_t (g_next - (g_t - η • H_gt))‖
        ≤ ‖P_next g_next - (P_next - P_t) g_next‖ + ‖P_t (g_next - (g_t - η • H_gt))‖ :=
          norm_sub_le _ _
      _ ≤ (‖P_next g_next‖ + ‖(P_next - P_t) g_next‖) + ‖P_t (g_next - (g_t - η • H_gt))‖ := by
          gcongr
          exact norm_sub_le _ _
      _ = ‖P_next g_next‖ + ‖(P_next - P_t) g_next‖ + ‖P_t (g_next - (g_t - η • H_gt))‖ := by ring
  have h1 : ‖(P_next - P_t) g_next‖ ≤ G_max * (L₃ * η * ‖g_t‖ / Δ_gap) := by
    calc
      ‖(P_next - P_t) g_next‖ ≤ ‖P_next - P_t‖ * ‖g_next‖ := ContinuousLinearMap.le_opNorm _ _
      _ ≤ (L₃ * η * ‖g_t‖ / Δ_gap) * G_max :=
          mul_le_mul hdk hg_next_ub (norm_nonneg _)
            (le_trans (norm_nonneg _) hdk)
      _ = G_max * (L₃ * η * ‖g_t‖ / Δ_gap) := by ring
  have h2 : ‖P_t (g_next - (g_t - η • H_gt))‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2 := by
    calc
      ‖P_t (g_next - (g_t - η • H_gt))‖ ≤ ‖P_t‖ * ‖g_next - (g_t - η • H_gt)‖ :=
          ContinuousLinearMap.le_opNorm _ _
      _ ≤ 1 * ((1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2) :=
          mul_le_mul hP_norm hmvt (norm_nonneg _) (by positivity)
      _ = (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2 := by ring
  have hring : G_max * (L₃ * η * ‖g_t‖ / Δ_gap) + (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2 =
      η * ((1 / 2) * η * L₃ * ‖g_t‖ ^ 2 + G_max * L₃ * ‖g_t‖ / Δ_gap) := by ring
  linarith

/-- **General `ℝ^P` Unstable-Subspace `(H3)` Multiplicative Amplification**:
From the subspace projection lower bound `‖P_next g_next‖ ≥ (1 + η δ) ‖P_t g_t‖ - η C_pert`
and `E_t = ‖P_t g_t‖^2 ≥ (2 C_pert / δ)^2` (with `0 < η`, `0 < δ`, `0 ≤ C_pert`), we conclude
`E_{t+1} = ‖P_next g_next‖^2 ≥ (1 + η δ) ‖P_t g_t‖^2` and hence `(H3)`. -/
theorem microscopic_rp_subspace_implies_hH3
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (g_t g_next : V) (P_t P_next : V →L[ℝ] V)
    {η δ C_pert E_sat : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (hC : 0 ≤ C_pert)
    (hstep : (1 + η * δ) * ‖P_t g_t‖ - η * C_pert ≤ ‖P_next g_next‖)
    (hfloor : (2 * C_pert / δ) ^ 2 ≤ ‖P_t g_t‖ ^ 2) :
    (1 + η * δ) * ‖P_t g_t‖ ^ 2 ≤ ‖P_next g_next‖ ^ 2 ∧
    min ((1 + η * δ) * ‖P_t g_t‖ ^ 2) E_sat ≤ ‖P_next g_next‖ ^ 2 := by
  have hfloor_norm : 2 * C_pert / δ ≤ ‖P_t g_t‖ := by
    have hnonneg : 0 ≤ 2 * C_pert / δ := by positivity
    nlinarith [norm_nonneg (P_t g_t)]
  have hC_ub : η * C_pert ≤ (η * δ / 2) * ‖P_t g_t‖ := by
    have hmul : δ * (2 * C_pert / δ) ≤ δ * ‖P_t g_t‖ :=
      mul_le_mul_of_nonneg_left hfloor_norm hδ.le
    have hcancel : δ * (2 * C_pert / δ) = 2 * C_pert := by field_simp [hδ.ne']
    have h2C : C_pert ≤ (δ / 2) * ‖P_t g_t‖ := by linarith
    have hmulη := mul_le_mul_of_nonneg_left h2C hη.le
    linarith
  have hu_grow : (1 + η * δ / 2) * ‖P_t g_t‖ ≤ ‖P_next g_next‖ := by linarith
  have hsq : (1 + η * δ / 2) ^ 2 * ‖P_t g_t‖ ^ 2 ≤ ‖P_next g_next‖ ^ 2 := by
    have hpow := pow_le_pow_left₀
      (by positivity : 0 ≤ (1 + η * δ / 2) * ‖P_t g_t‖) hu_grow 2
    rw [mul_pow] at hpow
    exact hpow
  have hamp : (1 + η * δ) * ‖P_t g_t‖ ^ 2 ≤ ‖P_next g_next‖ ^ 2 := by
    have h1 : 1 + η * δ ≤ (1 + η * δ / 2) ^ 2 := by nlinarith [sq_nonneg (η * δ)]
    have h2 : (1 + η * δ) * ‖P_t g_t‖ ^ 2 ≤ (1 + η * δ / 2) ^ 2 * ‖P_t g_t‖ ^ 2 :=
      mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    linarith
  exact ⟨hamp, le_trans (min_le_left _ _) hamp⟩

/-! ## Section 8: Full-`ℝ^P` CC-Fiber Loss Balance & Euler-Homogeneity Radial Restoring Force -/

/-- Full-`ℝ^P` Hilbert-space lower bound for the co-linear CC-fiber Gauss–Newton form:
`‖u_rest + τ • u_w‖² ≥ (1 / 2) * τ² * ‖u_w‖² - ‖u_rest‖²` via `‖2 • u_rest + τ • u_w‖² ≥ 0`. -/
lemma full_space_colinear_gn_lower_bound
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (u_rest u_w : F) (τ : ℝ) :
    (1 / 2 : ℝ) * τ ^ 2 * ‖u_w‖ ^ 2 - ‖u_rest‖ ^ 2 ≤ ‖u_rest + τ • u_w‖ ^ 2 := by
  have hsq : 0 ≤ ‖(2 : ℝ) • u_rest + τ • u_w‖ ^ 2 := sq_nonneg _
  have hexp1 : ‖u_rest + τ • u_w‖ ^ 2 =
      ‖u_rest‖ ^ 2 + 2 * inner ℝ u_rest (τ • u_w) + ‖τ • u_w‖ ^ 2 :=
    norm_add_sq_real u_rest (τ • u_w)
  have hexp2 : ‖(2 : ℝ) • u_rest + τ • u_w‖ ^ 2 =
      ‖(2 : ℝ) • u_rest‖ ^ 2 + 2 * inner ℝ ((2 : ℝ) • u_rest) (τ • u_w) + ‖τ • u_w‖ ^ 2 :=
    norm_add_sq_real ((2 : ℝ) • u_rest) (τ • u_w)
  rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, real_inner_smul_right] at hexp1
  rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    real_inner_smul_left, real_inner_smul_right] at hexp2
  nlinarith

/-- Full-`ℝ^P` `O(η⁻¹)` Cancellation-Tension ceiling directly from 1-step Cross-Entropy
Gauss–Newton loss balance (zero 2-variable reduction, zero `hH1`–`hH3`, ReLU & `tanh`). -/
theorem full_RP_loss_balance_tension_ceiling
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (u_rest u_w : F) {η τ G_rest_sq G_w_sq ΔL ΔL_max R_rem : ℝ}
    (hη : 0 < η) (hQw : 0 < ‖u_w‖ ^ 2) (_hGw_nn : 0 ≤ G_w_sq)
    (_hGrest_nn : 0 ≤ G_rest_sq) (_hR_nn : 0 ≤ R_rem) (hΔL_ub : ΔL ≤ ΔL_max)
    (hstep_lb :
      -η * (G_rest_sq + τ * G_w_sq) + (η ^ 2 / 2) * ‖u_rest + τ • u_w‖ ^ 2 - R_rem ≤ ΔL)
    (hB_nn : 0 ≤ ΔL_max + η * G_rest_sq + (η ^ 2 / 2) * ‖u_rest‖ ^ 2 + R_rem) :
    let Q_w := ‖u_w‖ ^ 2
    let B_tot := ΔL_max + η * G_rest_sq + (η ^ 2 / 2) * ‖u_rest‖ ^ 2 + R_rem
    τ ≤ (2 * G_w_sq / Q_w + 2 * Real.sqrt ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w)) / η := by
  intro Q_w B_tot
  have hgn := full_space_colinear_gn_lower_bound u_rest u_w τ
  have hquad : (η ^ 2 / 4) * Q_w * τ ^ 2 - η * G_w_sq * τ ≤ B_tot := by
    dsimp [Q_w, B_tot]
    have hmul := mul_le_mul_of_nonneg_left hgn (by positivity : (0 : ℝ) ≤ η ^ 2 / 2)
    linarith
  have hQw_ne : Q_w ≠ 0 := hQw.ne'
  have hcomp : (Q_w / 4) * (η * τ - 2 * G_w_sq / Q_w) ^ 2 - G_w_sq ^ 2 / Q_w =
      (η ^ 2 / 4) * Q_w * τ ^ 2 - η * G_w_sq * τ := by
    field_simp [hQw_ne]; ring
  have hsq_le : (η * τ - 2 * G_w_sq / Q_w) ^ 2 ≤
      4 * ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w) := by
    rw [show 4 * ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w) =
        (4 * (B_tot + G_w_sq ^ 2 / Q_w)) / Q_w by ring, le_div_iff₀ hQw]
    nlinarith [hquad, hcomp]
  have _hrad_nn : 0 ≤ (B_tot + G_w_sq ^ 2 / Q_w) / Q_w :=
    div_nonneg (add_nonneg hB_nn (div_nonneg (sq_nonneg _) hQw.le)) hQw.le
  have habs : η * τ - 2 * G_w_sq / Q_w ≤
      2 * Real.sqrt ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w) := by
    have h1 := Real.sqrt_le_sqrt hsq_le
    rw [Real.sqrt_sq_eq_abs,
      show (4 : ℝ) * ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w) =
        (2 : ℝ) ^ 2 * ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w) by ring,
      Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)] at h1
    exact le_trans (le_abs_self _) h1
  rw [le_div_iff₀ hη]
  linarith

/-- Exact Full-`ℝ^P` Euler-Homogeneity Radial Restoring Balance for Depth-`(L + 1)`
Positively Homogeneous Networks (ReLU / LeakyReLU / Conv+MaxPool) under Cross-Entropy. -/
theorem homogeneous_relu_ce_euler_radial_balance
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (θ g : E) {L : ℕ} {η L_CE log_C logit_inner : ℝ}
    (hη : 0 < η)
    (heuler : inner ℝ θ g = ((L : ℝ) + 1) * logit_inner)
    (hce_conv : L_CE - log_C ≤ logit_inner) :
    ‖θ - η • g‖ ^ 2 ≤
      ‖θ‖ ^ 2 - 2 * η * ((L : ℝ) + 1) * (L_CE - log_C) + η ^ 2 * ‖g‖ ^ 2 ∧
    (η * ‖g‖ ^ 2 ≤ 2 * ((L : ℝ) + 1) * (L_CE - log_C) → ‖θ - η • g‖ ^ 2 ≤ ‖θ‖ ^ 2) := by
  have hexp : ‖θ - η • g‖ ^ 2 = ‖θ‖ ^ 2 - 2 * inner ℝ θ (η • g) + ‖η • g‖ ^ 2 :=
    norm_sub_sq_real θ (η • g)
  rw [real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs] at hexp
  have hL1_pos : (0 : ℝ) < (L : ℝ) + 1 := by positivity
  have hinner_lb : ((L : ℝ) + 1) * (L_CE - log_C) ≤ inner ℝ θ g := by
    rw [heuler]
    exact mul_le_mul_of_nonneg_left hce_conv hL1_pos.le
  have hmain : ‖θ - η • g‖ ^ 2 ≤
      ‖θ‖ ^ 2 - 2 * η * ((L : ℝ) + 1) * (L_CE - log_C) + η ^ 2 * ‖g‖ ^ 2 := by
    have hmul := mul_le_mul_of_nonneg_left hinner_lb (by positivity : (0 : ℝ) ≤ 2 * η)
    nlinarith
  refine ⟨hmain, fun hsub_cat => ?_⟩
  have hmul_η := mul_le_mul_of_nonneg_left hsub_cat hη.le
  nlinarith

end
end
end Paper.Math.DynamicEoS
