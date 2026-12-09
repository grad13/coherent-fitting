module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Ch5.DynamicEoS.HolonomyScaling
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.3) — Line-Segment MVT `(H3)`, CC-Fiber Balance, Pigeonhole Cutoff, and Radial Bootstrap

Sections 7–10 of Bridge 5B: general `ℝ^P` `(H3)` amplification, CC-fiber loss balance,
pigeonhole dynamic cutoff, and stopping-time zero-WD radial bootstrap.
-/

namespace Paper.Ch5Bridge5B

open Paper.Shared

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

/-! ## Section 9: Stage-Local Pigeonhole Dynamic Cutoff & Spectral-Gap Resolution (Issue 1-1) -/

/-- **Stage-Local Weyl Spike-Gap Bound (Issue 1-1, Mechanism A)**:
Away from discrete stage-splitting instants, if Weyl's perturbation bounds around a rank-`r`
valley-aligned signal spike `H_sig` (`λ_{r+1}(H_sig) = 0`) give `lam_r_H ≥ lam_r_sig - bulk_op`
and `lam_r1_H ≤ bulk_op`, and `lam_r_sig ≥ 2 * bulk_op + Δ_gap`, then the boundary spectral gap
satisfies `lam_r_H - lam_r1_H ≥ Δ_gap`. -/
theorem stage_local_weyl_spike_gap
    {lam_r_H lam_r1_H lam_r_sig bulk_op Δ_gap : ℝ}
    (h_weyl_r : lam_r_sig - bulk_op ≤ lam_r_H)
    (h_weyl_r1 : lam_r1_H ≤ bulk_op)
    (h_spike : 2 * bulk_op + Δ_gap ≤ lam_r_sig) :
    Δ_gap ≤ lam_r_H - lam_r1_H := by
  linarith

/-- **Dimension-Free Markov Supercritical Eigenvalue Count Bound**:
For any non-negative spectrum `lam : ι → ℝ` over `[Fintype ι]` (such as the PSD Gauss–Newton
Hessian `H_GN` or positive eigenvalue parts `λ_i^+`), `(2 / η)` times the number of supercritical
eigenvalues `{i | 2 / η ≤ lam i}` is bounded by the trace `∑ i, lam i`, independent of ambient
parameter dimension `card ι`. -/
theorem markov_supercritical_count_bound
    {ι : Type*} [Fintype ι] (lam : ι → ℝ) (η : ℝ)
    (hlam_nn : ∀ i, 0 ≤ lam i) :
    (2 / η) * ((Finset.univ.filter (fun i => 2 / η ≤ lam i)).card : ℝ) ≤ ∑ i, lam i := by
  calc
    (2 / η) * ((Finset.univ.filter (fun i => 2 / η ≤ lam i)).card : ℝ)
      = ∑ _i ∈ Finset.univ.filter (fun i => 2 / η ≤ lam i), (2 / η) := by
          rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
    _ ≤ ∑ i ∈ Finset.univ.filter (fun i => 2 / η ≤ lam i), lam i := by
          exact Finset.sum_le_sum fun i hi => (Finset.mem_filter.mp hi).2
    _ ≤ ∑ i ∈ Finset.univ, lam i := by
          exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
            (fun i _ _ => hlam_nn i)

/-- **Weyl + Gauss–Newton Trace Supercritical Count Bound for Indefinite Hessians**:
For `H = H_GN + R_{θθ}` where `R_{θθ}` may have negative eigenvalues (`‖R_{θθ}‖_op ≤ ρ_R < 2 / η`),
Weyl's inequality `lam_H i ≤ lam_GN i + ρ_R` and PSD Gauss–Newton trace `∑ i, lam_GN i ≤ T_GN`
yield a strictly `P`-independent upper bound `T_GN / (2 / η - ρ_R)` on the supercritical count
`card {i | 2 / η ≤ lam_H i}`. -/
theorem markov_weyl_gn_supercritical_count_bound
    {ι : Type*} [Fintype ι] (lam_H lam_GN : ι → ℝ) {η ρ_R T_GN : ℝ}
    (hlam_GN_nn : ∀ i, 0 ≤ lam_GN i)
    (hweyl : ∀ i, lam_H i ≤ lam_GN i + ρ_R)
    (hρ : ρ_R < 2 / η)
    (htr : ∑ i, lam_GN i ≤ T_GN) :
    (2 / η - ρ_R) * ((Finset.univ.filter (fun i => 2 / η ≤ lam_H i)).card : ℝ) ≤ T_GN ∧
    ((Finset.univ.filter (fun i => 2 / η ≤ lam_H i)).card : ℝ) ≤ T_GN / (2 / η - ρ_R) := by
  have hpos : 0 < 2 / η - ρ_R := sub_pos.mpr hρ
  have hsub : Finset.univ.filter (fun i => 2 / η ≤ lam_H i) ⊆
      Finset.univ.filter (fun i => 2 / η - ρ_R ≤ lam_GN i) := by
    intro i hi
    rw [Finset.mem_filter] at hi ⊢
    exact ⟨hi.1, by linarith [hweyl i]⟩
  have hcard : ((Finset.univ.filter (fun i => 2 / η ≤ lam_H i)).card : ℝ) ≤
      ((Finset.univ.filter (fun i => 2 / η - ρ_R ≤ lam_GN i)).card : ℝ) := by
    exact_mod_cast Finset.card_le_card hsub
  have hmarkov :
      (2 / η - ρ_R) * ((Finset.univ.filter (fun i => 2 / η - ρ_R ≤ lam_GN i)).card : ℝ) ≤
        ∑ i, lam_GN i := by
    calc
      (2 / η - ρ_R) * ((Finset.univ.filter (fun i => 2 / η - ρ_R ≤ lam_GN i)).card : ℝ)
        = ∑ _i ∈ Finset.univ.filter (fun i => 2 / η - ρ_R ≤ lam_GN i), (2 / η - ρ_R) := by
            rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
      _ ≤ ∑ i ∈ Finset.univ.filter (fun i => 2 / η - ρ_R ≤ lam_GN i), lam_GN i := by
            exact Finset.sum_le_sum fun i hi => (Finset.mem_filter.mp hi).2
      _ ≤ ∑ i ∈ Finset.univ, lam_GN i := by
            exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
              (fun i _ _ => hlam_GN_nn i)
  have hmul :
      (2 / η - ρ_R) * ((Finset.univ.filter (fun i => 2 / η ≤ lam_H i)).card : ℝ) ≤ T_GN :=
    le_trans (mul_le_mul_of_nonneg_left hcard hpos.le) (le_trans hmarkov htr)
  refine ⟨hmul, ?_⟩
  rw [le_div_iff₀ hpos]
  linarith

/-- **Pigeonhole Open Sub-Interval Avoidance**:
Partitioning `[a, b]` (`a < b`) into `M + 1` pairwise disjoint open sub-intervals
`(a + k * Δ, a + (k + 1) * Δ)` (`k : Fin (M + 1)`, `Δ = (b - a) / (M + 1)`), for ANY finite set
`S : Finset ι` with `S.card ≤ M` and ANY eigenvalue map `lam : ι → ℝ`, there exists
`k : Fin (M + 1)` such that NO `i ∈ S` has `lam i` inside `(a + k * Δ, a + (k + 1) * Δ)`. -/
theorem pigeonhole_open_subinterval_avoidance
    {ι : Type*} (S : Finset ι) (lam : ι → ℝ) {M : ℕ} {a b : ℝ}
    (hab : a < b) (hS : S.card ≤ M) :
    let Δ := (b - a) / ((M : ℝ) + 1)
    ∃ k : Fin (M + 1),
      ∀ i ∈ S, ¬(a + (k.val : ℝ) * Δ < lam i ∧ lam i < a + ((k.val : ℝ) + 1) * Δ) := by
  classical
  intro Δ
  have hM_pos : (0 : ℝ) < (M : ℝ) + 1 := by positivity
  have hΔ_pos : 0 < Δ := div_pos (sub_pos.mpr hab) hM_pos
  by_contra h_all
  push Not at h_all
  let f : Fin (M + 1) → ι := fun k => Classical.choose (h_all k)
  have hf : ∀ k : Fin (M + 1),
      f k ∈ S ∧ a + (k.val : ℝ) * Δ < lam (f k) ∧ lam (f k) < a + ((k.val : ℝ) + 1) * Δ :=
    fun k => Classical.choose_spec (h_all k)
  have hinj : Function.Injective f := by
    intro k₁ k₂ hfk
    have hlam_eq : lam (f k₁) = lam (f k₂) := congrArg lam hfk
    rcases lt_trichotomy k₁.val k₂.val with hlt | heq | hgt
    · exfalso
      have hk_le : (k₁.val : ℝ) + 1 ≤ (k₂.val : ℝ) := by exact_mod_cast Nat.succ_le_of_lt hlt
      have hmul : ((k₁.val : ℝ) + 1) * Δ ≤ (k₂.val : ℝ) * Δ :=
        mul_le_mul_of_nonneg_right hk_le hΔ_pos.le
      linarith [(hf k₁).2.2, (hf k₂).2.1]
    · exact Fin.ext heq
    · exfalso
      have hk_le : (k₂.val : ℝ) + 1 ≤ (k₁.val : ℝ) := by exact_mod_cast Nat.succ_le_of_lt hgt
      have hmul : ((k₂.val : ℝ) + 1) * Δ ≤ (k₁.val : ℝ) * Δ :=
        mul_le_mul_of_nonneg_right hk_le hΔ_pos.le
      linarith [(hf k₂).2.2, (hf k₁).2.1]
  have hsub : (Finset.univ : Finset (Fin (M + 1))).image f ⊆ S := by
    intro x hx
    rcases Finset.mem_image.mp hx with ⟨k, -, rfl⟩
    exact (hf k).1
  have hcard : ((Finset.univ : Finset (Fin (M + 1))).image f).card ≤ S.card :=
    Finset.card_le_card hsub
  rw [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_fin] at hcard
  omega

/-- **Global Spectral Dichotomy and Dynamic Cutoff Gap Theorem**:
If `S : Finset ι` has `S.card ≤ M` and every index outside `S` satisfies `lam i ≤ a`, then there
exists `k : Fin (M + 1)` such that NO index `i : ι` lies in `(a + k * Δ, a + (k + 1) * Δ)`, and
the midpoint dynamic cutoff `c_k := a + (k + 1/2) * Δ ∈ (a, b)` separates `{i | c_k ≤ lam i}` from
`{j | lam j < c_k}` with guaranteed spectral gap `lam i - lam j ≥ Δ = (b - a) / (M + 1) > 0`. -/
theorem pigeonhole_dynamic_cutoff_gap
    {ι : Type*} (S : Finset ι) (lam : ι → ℝ) {M : ℕ} {a b : ℝ}
    (hab : a < b) (hS : S.card ≤ M) (hout : ∀ i, i ∉ S → lam i ≤ a) :
    let Δ := (b - a) / ((M : ℝ) + 1)
    ∃ k : Fin (M + 1),
      let c_k := a + ((k.val : ℝ) + 1 / 2) * Δ
      (a < c_k ∧ c_k < b) ∧
      (∀ i : ι, lam i ≤ a + (k.val : ℝ) * Δ ∨ a + ((k.val : ℝ) + 1) * Δ ≤ lam i) ∧
      (∀ i : ι, Δ / 2 ≤ |lam i - c_k|) ∧
      (∀ i j : ι, lam j < c_k → c_k ≤ lam i → Δ ≤ lam i - lam j) := by
  intro Δ
  have hM_pos : (0 : ℝ) < (M : ℝ) + 1 := by positivity
  have hΔ_pos : 0 < Δ := div_pos (sub_pos.mpr hab) hM_pos
  have hMΔ : ((M : ℝ) + 1) * Δ = b - a := by
    dsimp [Δ]
    field_simp [hM_pos.ne']
  rcases pigeonhole_open_subinterval_avoidance S lam hab hS with ⟨k, hk⟩
  refine ⟨k, ?_⟩
  intro c_k
  have hk_nn : (0 : ℝ) ≤ (k.val : ℝ) := by positivity
  have hk_le : (k.val : ℝ) + 1 ≤ (M : ℝ) + 1 := by exact_mod_cast Nat.succ_le_of_lt k.isLt
  have hck_bounds : a < c_k ∧ c_k < b := by
    dsimp [c_k]
    have h1 : 0 < ((k.val : ℝ) + 1 / 2) * Δ := mul_pos (by positivity) hΔ_pos
    have h2 : ((k.val : ℝ) + 1 / 2) * Δ < ((M : ℝ) + 1) * Δ :=
      mul_lt_mul_of_pos_right (by linarith) hΔ_pos
    exact ⟨by linarith, by linarith⟩
  have hdich : ∀ i : ι, lam i ≤ a + (k.val : ℝ) * Δ ∨ a + ((k.val : ℝ) + 1) * Δ ≤ lam i := by
    intro i
    by_cases hi : i ∈ S
    · by_cases hle : lam i ≤ a + (k.val : ℝ) * Δ
      · exact Or.inl hle
      · push Not at hle
        have hnot := hk i hi
        have hge : a + ((k.val : ℝ) + 1) * Δ ≤ lam i := by
          by_contra hlt
          push Not at hlt
          exact hnot ⟨hle, hlt⟩
        exact Or.inr hge
    · have hle_a := hout i hi
      have hkΔ_nn : 0 ≤ (k.val : ℝ) * Δ := mul_nonneg hk_nn hΔ_pos.le
      exact Or.inl (by linarith)
  refine ⟨hck_bounds, hdich, ?_, ?_⟩
  · intro i
    rcases hdich i with hlow | hhigh
    · have hneg := neg_le_abs (lam i - c_k)
      dsimp [c_k] at hneg
      linarith
    · have hpos := le_abs_self (lam i - c_k)
      dsimp [c_k] at hpos
      linarith
  · intro i j hj hi
    have hj_ub : lam j ≤ a + (k.val : ℝ) * Δ := by
      rcases hdich j with hlow | hhigh
      · exact hlow
      · exfalso
        dsimp [c_k] at hj
        linarith
    have hi_lb : a + ((k.val : ℝ) + 1) * Δ ≤ lam i := by
      rcases hdich i with hlow | hhigh
      · exfalso
        dsimp [c_k] at hi
        linarith
      · exact hhigh
    linarith

/-- **Stage-Local EoS Markov + Pigeonhole Dynamic Cutoff Resolution (Issue 1-1, Mechanism B)**:
On any stage-local ball where `∀ i, 0 ≤ lam i` and `∑ i, lam i ≤ T_tr` (with `0 < η`, `0 < δ`,
`0 ≤ T_tr`), setting `M := ⌊(η / 2) * T_tr⌋₊` and `Δ := δ / (2 * (M + 1)) > 0`, there exists a
dynamic cutoff `c_t ∈ (2 / η + δ / 2, 2 / η + δ)` at EVERY step — even at the exact instant an
eigenvalue equals `2 / η` — such that:
1. Every pair `(i, j)` across `c_t` (`lam j < c_t ≤ lam i`) has gap `lam i - lam j ≥ Δ`,
2. Every supercritical mode (`c_t ≤ lam i`) amplifies by `|1 - η * lam i| ≥ 1 + η * (δ / 2)`,
3. Every excursion mode (`2 / η + δ ≤ lam i`) lies strictly above `c_t`. -/
theorem eos_stage_local_pigeonhole_cutoff
    {ι : Type*} [Fintype ι] (lam : ι → ℝ) {η δ T_tr : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (_hT : 0 ≤ T_tr)
    (hlam_nn : ∀ i, 0 ≤ lam i) (htr : ∑ i, lam i ≤ T_tr) :
    let M : ℕ := Nat.floor ((η / 2) * T_tr)
    let Δ : ℝ := δ / (2 * ((M : ℝ) + 1))
    ∃ c_t : ℝ,
      (2 / η + δ / 2 < c_t ∧ c_t < 2 / η + δ) ∧
      (∀ i : ι, Δ / 2 ≤ |lam i - c_t|) ∧
      (∀ i j : ι, lam j < c_t → c_t ≤ lam i → Δ ≤ lam i - lam j) ∧
      (∀ i : ι, c_t ≤ lam i → 1 + η * (δ / 2) ≤ |1 - η * lam i|) ∧
      (∀ i : ι, 2 / η + δ ≤ lam i → c_t < lam i) := by
  intro M Δ
  let a : ℝ := 2 / η + δ / 2
  let b : ℝ := 2 / η + δ
  have hab : a < b := by dsimp [a, b]; linarith
  let S : Finset ι := Finset.univ.filter (fun i => a < lam i)
  have hS_sub : S ⊆ Finset.univ.filter (fun i => 2 / η ≤ lam i) := by
    intro i hi
    rw [Finset.mem_filter] at hi ⊢
    exact ⟨hi.1, by dsimp [a] at hi; linarith⟩
  have hmarkov := le_trans (markov_supercritical_count_bound lam η hlam_nn) htr
  have hcard_real : ((Finset.univ.filter (fun i => 2 / η ≤ lam i)).card : ℝ) ≤ (η / 2) * T_tr := by
    have hmul := mul_le_mul_of_nonneg_left hmarkov (by positivity : (0 : ℝ) ≤ η / 2)
    have hcancel : (η / 2) * ((2 / η) *
        ((Finset.univ.filter (fun i => 2 / η ≤ lam i)).card : ℝ)) =
        ((Finset.univ.filter (fun i => 2 / η ≤ lam i)).card : ℝ) := by
      field_simp [hη.ne']
    linarith
  have hcard_lt : (S.card : ℝ) < (M : ℝ) + 1 := by
    have h1 : (S.card : ℝ) ≤ ((Finset.univ.filter (fun i => 2 / η ≤ lam i)).card : ℝ) := by
      exact_mod_cast Finset.card_le_card hS_sub
    have hfloor : (η / 2) * T_tr < (M : ℝ) + 1 := Nat.lt_floor_add_one ((η / 2) * T_tr)
    linarith
  have hS_card : S.card ≤ M := by
    have hnat : S.card < M + 1 := by exact_mod_cast hcard_lt
    omega
  have hout : ∀ i : ι, i ∉ S → lam i ≤ a := by
    intro i hi
    rw [Finset.mem_filter] at hi
    push Not at hi
    exact hi (Finset.mem_univ i)
  have hΔ_eq : (b - a) / ((M : ℝ) + 1) = Δ := by
    have hM1 : ((M : ℝ) + 1) ≠ 0 := by positivity
    dsimp [a, b, Δ]
    field_simp [hM1]
    ring
  rcases pigeonhole_dynamic_cutoff_gap S lam hab hS_card hout with
    ⟨k, hck_bounds, _hdich, hdist, hgap⟩
  rw [hΔ_eq] at hck_bounds hdist hgap
  let c_t : ℝ := a + ((k.val : ℝ) + 1 / 2) * Δ
  refine ⟨c_t, hck_bounds, hdist, hgap, ?_, ?_⟩
  · intro i hi
    have hlam_gt : 2 / η + δ / 2 < lam i := lt_of_lt_of_le hck_bounds.1 hi
    have hη_lam : 2 + η * (δ / 2) < η * lam i := by
      have hmul := mul_lt_mul_of_pos_left hlam_gt hη
      have hcancel : η * (2 / η + δ / 2) = 2 + η * (δ / 2) := by
        field_simp [hη.ne']
      linarith
    have hneg : 1 - η * lam i < 0 := by linarith [mul_pos hη hδ]
    rw [abs_of_neg hneg]
    linarith
  · intro i hi
    exact lt_of_lt_of_le hck_bounds.2 hi

/-- **Eigenbasis Supercritical Amplification for Spectral Projections and Smooth Filters**:
For ANY spectral weight `w : ι → ℝ` supported on `{i | 2 / η + δ_eff ≤ lam i}` — covering both the
step-adaptive Pigeonhole indicator `w i = 1_{c_t ≤ lam i}` and the time-invariant `C^1`
operator-Lipschitz ramp `w i = φ(lam i)` at `δ_eff = δ / 2` — the Hessian-commuting action
`(I - η H) (W g)` amplifies `W g` by at least `(1 + η * δ_eff)` in Euclidean `ℓ²` norm. -/
theorem spectral_weight_amplification_on_eigenbasis
    {ι : Type*} [Fintype ι] (lam w g : ι → ℝ) {η δ_eff : ℝ}
    (hη : 0 < η) (hδ : 0 < δ_eff)
    (hw_supp : ∀ i, lam i < 2 / η + δ_eff → w i = 0) :
    (1 + η * δ_eff) ^ 2 * ∑ i, (w i * g i) ^ 2 ≤
      ∑ i, (w i * g i - η * (w i * lam i * g i)) ^ 2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases hlt : lam i < 2 / η + δ_eff
  · rw [hw_supp i hlt]
    simp
  · push Not at hlt
    have hη_lam : 2 + η * δ_eff ≤ η * lam i := by
      have hmul := mul_le_mul_of_nonneg_left hlt hη.le
      have hcancel : η * (2 / η + δ_eff) = 2 + η * δ_eff := by
        field_simp [hη.ne']
      linarith
    have hfac_pos : 0 < 1 + η * δ_eff := by positivity
    have hfac_le : 1 + η * δ_eff ≤ η * lam i - 1 := by linarith
    have hsq_le : (1 + η * δ_eff) ^ 2 ≤ (η * lam i - 1) ^ 2 := by nlinarith
    have hid : (w i * g i - η * (w i * lam i * g i)) ^ 2 =
        (η * lam i - 1) ^ 2 * (w i * g i) ^ 2 := by ring
    rw [hid]
    exact mul_le_mul_of_nonneg_right hsq_le (sq_nonneg _)

/-- **End-to-End Gap-Resolved Subspace / Spectral-Filter `(H3)` Amplification**:
Assembling `microscopic_rp_subspace_projection_step` and `microscopic_rp_subspace_implies_hH3` at
the effective amplification rate `δ / 2` and positive dynamic/filter gap `Δ_eff > 0`
(`Δ_eff = δ / (2 * (M + 1))` for 1-step Pigeonhole projections, or `Δ_eff = δ / C_φ` for
time-invariant operator-Lipschitz spectral filters `W_t = φ(H_t)`), any step satisfying the
noise/seeding floor `(4 * C_pert / δ)^2 ≤ ‖W_t g_t‖^2` amplifies `‖W_t g_t‖^2` by `1 + η * (δ / 2)`
and establishes `(H3)` without any fixed-rank boundary gap assumption. -/
theorem dynamic_gap_resolved_subspace_implies_hH3
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (g_t g_next H_gt H_W_gt : V) (W_t W_next : V →L[ℝ] V)
    {η δ L₃ Δ_eff G_max E_sat : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (hL₃ : 0 ≤ L₃) (hΔ : 0 < Δ_eff) (hG : 0 ≤ G_max)
    (hW_norm : ‖W_t‖ ≤ 1)
    (hdk : ‖W_next - W_t‖ ≤ L₃ * η * ‖g_t‖ / Δ_eff)
    (hmvt : ‖g_next - (g_t - η • H_gt)‖ ≤ (1 / 2) * η ^ 2 * L₃ * ‖g_t‖ ^ 2)
    (hW_comm : W_t H_gt = H_W_gt)
    (hamp : (1 + η * (δ / 2)) * ‖W_t g_t‖ ≤ ‖W_t g_t - η • H_W_gt‖)
    (hg_next_ub : ‖g_next‖ ≤ G_max)
    (hfloor :
      (2 * ((1 / 2) * η * L₃ * ‖g_t‖ ^ 2 + G_max * L₃ * ‖g_t‖ / Δ_eff) / (δ / 2)) ^ 2 ≤
        ‖W_t g_t‖ ^ 2) :
    (1 + η * (δ / 2)) * ‖W_t g_t‖ ^ 2 ≤ ‖W_next g_next‖ ^ 2 ∧
    min ((1 + η * (δ / 2)) * ‖W_t g_t‖ ^ 2) E_sat ≤ ‖W_next g_next‖ ^ 2 := by
  have hC_nn : 0 ≤ (1 / 2) * η * L₃ * ‖g_t‖ ^ 2 + G_max * L₃ * ‖g_t‖ / Δ_eff := by
    positivity
  have hstep := microscopic_rp_subspace_projection_step g_t g_next H_gt H_W_gt W_t W_next
    η (δ / 2) L₃ Δ_eff G_max hW_norm hdk hmvt hW_comm hamp hg_next_ub
  exact microscopic_rp_subspace_implies_hH3 g_t g_next W_t W_next
    hη (by positivity : 0 < δ / 2) hC_nn hstep hfloor

/-! ## Section 10: Stopping-Time Zero-WD Stage-Handoff & Non-Circular Euler Closure (Issues 1-3 & 2-1) -/

/-- **Non-Circular Radial Bootstrap and Zero-Lookahead Tension Ceiling (Issue 2-1)**:
Connecting `homogeneous_relu_ce_euler_radial_balance` (Theorem B) and
`full_RP_loss_balance_tension_ceiling` (Theorem A) without lookahead assumptions:
from `t = 0` primitives `R_Euler_sq := θ0_sq + 2 * (L + 1) * H_mem * log_C` and
`R_max_sq := 2 * R_Euler_sq`, if `(t : ℝ) * η ≤ H_mem`, `H_mem * η * G_max^2 ≤ R_Euler_sq`, and
the telescoped spike/low-loss Euler radial bound holds up to `t`, then:
1. `θt_sq ≤ R_max_sq` (ruling out radial norm exit at `t`), and
2. plugging step-`t` loss-balance data bounded on `R_max_sq` into
   `full_RP_loss_balance_tension_ceiling` yields the explicit zero-lookahead `O(η⁻¹)` ceiling on
   `τ` in terms of `B_max := L_max_R + η * G_max^2 + (η^2 / 2) * Q_rest_max + R_rem_max`. -/
theorem noncircular_radial_bootstrap_and_zero_lookahead_tension
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (u_rest u_w : F) {L t : ℕ}
    {θ0_sq θt_sq H_mem log_C η G_max τ G_rest_sq G_w_sq ΔL L_max_R Q_rest_max R_rem R_rem_max : ℝ}
    (_hθ0_nn : 0 ≤ θ0_sq) (_hH_nn : 0 ≤ H_mem) (hlogC_nn : 0 ≤ log_C)
    (hη : 0 < η) (_hG_nn : 0 ≤ G_max)
    (ht_hor : (t : ℝ) * η ≤ H_mem)
    (hη_rad :
      H_mem * η * G_max ^ 2 ≤ θ0_sq + 2 * ((L : ℝ) + 1) * H_mem * log_C)
    (hθt_tele :
      θt_sq ≤ θ0_sq + (t : ℝ) * (2 * η * ((L : ℝ) + 1) * log_C + η ^ 2 * G_max ^ 2))
    (hQw : 0 < ‖u_w‖ ^ 2) (hGw_nn : 0 ≤ G_w_sq)
    (hGrest_nn : 0 ≤ G_rest_sq) (hGrest_ub : G_rest_sq ≤ G_max ^ 2)
    (hLmax_nn : 0 ≤ L_max_R) (hΔL_ub : ΔL ≤ L_max_R)
    (_hQrest_nn : 0 ≤ Q_rest_max) (hQrest_ub : ‖u_rest‖ ^ 2 ≤ Q_rest_max)
    (hR_nn : 0 ≤ R_rem) (_hRmax_nn : 0 ≤ R_rem_max) (hR_ub : R_rem ≤ R_rem_max)
    (hstep_lb :
      -η * (G_rest_sq + τ * G_w_sq) + (η ^ 2 / 2) * ‖u_rest + τ • u_w‖ ^ 2 - R_rem ≤ ΔL) :
    let R_Euler_sq := θ0_sq + 2 * ((L : ℝ) + 1) * H_mem * log_C
    let R_max_sq := 2 * R_Euler_sq
    let Q_w := ‖u_w‖ ^ 2
    let B_max := L_max_R + η * G_max ^ 2 + (η ^ 2 / 2) * Q_rest_max + R_rem_max
    θt_sq ≤ R_max_sq ∧
    τ ≤ (2 * G_w_sq / Q_w + 2 * Real.sqrt ((B_max + G_w_sq ^ 2 / Q_w) / Q_w)) / η := by
  intro R_Euler_sq R_max_sq Q_w B_max
  have hrate_nn : 0 ≤ 2 * ((L : ℝ) + 1) * log_C + η * G_max ^ 2 := by positivity
  have hdrift_le :
      (t : ℝ) * (2 * η * ((L : ℝ) + 1) * log_C + η ^ 2 * G_max ^ 2) ≤
        2 * ((L : ℝ) + 1) * H_mem * log_C + H_mem * η * G_max ^ 2 := by
    calc
      (t : ℝ) * (2 * η * ((L : ℝ) + 1) * log_C + η ^ 2 * G_max ^ 2)
        = ((t : ℝ) * η) * (2 * ((L : ℝ) + 1) * log_C + η * G_max ^ 2) := by ring
      _ ≤ H_mem * (2 * ((L : ℝ) + 1) * log_C + η * G_max ^ 2) :=
        mul_le_mul_of_nonneg_right ht_hor hrate_nn
      _ = 2 * ((L : ℝ) + 1) * H_mem * log_C + H_mem * η * G_max ^ 2 := by ring
  have hrad_closed : θt_sq ≤ R_max_sq := by
    dsimp [R_max_sq, R_Euler_sq]
    linarith [hθt_tele, hdrift_le, hη_rad]
  refine ⟨hrad_closed, ?_⟩
  let B_tot := L_max_R + η * G_rest_sq + (η ^ 2 / 2) * ‖u_rest‖ ^ 2 + R_rem
  have hB_nn : 0 ≤ B_tot := by
    dsimp [B_tot]
    positivity
  have hτ_step :
      τ ≤ (2 * G_w_sq / Q_w + 2 * Real.sqrt ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w)) / η :=
    full_RP_loss_balance_tension_ceiling u_rest u_w hη hQw hGw_nn hGrest_nn hR_nn
      hΔL_ub hstep_lb hB_nn
  have hB_le : B_tot ≤ B_max := by
    dsimp [B_tot, B_max]
    have h1 : η * G_rest_sq ≤ η * G_max ^ 2 :=
      mul_le_mul_of_nonneg_left hGrest_ub hη.le
    have h2 : (η ^ 2 / 2) * ‖u_rest‖ ^ 2 ≤ (η ^ 2 / 2) * Q_rest_max :=
      mul_le_mul_of_nonneg_left hQrest_ub (by positivity)
    linarith [hR_ub]
  have harg_le : (B_tot + G_w_sq ^ 2 / Q_w) / Q_w ≤ (B_max + G_w_sq ^ 2 / Q_w) / Q_w :=
    div_le_div_of_nonneg_right (by linarith) hQw.le
  have hsqrt_le :
      Real.sqrt ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w) ≤
        Real.sqrt ((B_max + G_w_sq ^ 2 / Q_w) / Q_w) :=
    Real.sqrt_le_sqrt harg_le
  have hnum_le :
      2 * G_w_sq / Q_w + 2 * Real.sqrt ((B_tot + G_w_sq ^ 2 / Q_w) / Q_w) ≤
        2 * G_w_sq / Q_w + 2 * Real.sqrt ((B_max + G_w_sq ^ 2 / Q_w) / Q_w) := by
    linarith
  exact le_trans hτ_step (div_le_div_of_nonneg_right hnum_le hη.le)

/-- **Normalized Mean Sharpness Zero Upward Jump at Stage/Rank Transitions (Issue 1-3)**:
When `m ≥ 1` newly entering eigenvalues `lam_new : Fin m → ℝ` join an active cluster of rank
`r_s ≥ 1` (`S_sum_s / r_s = S_bar_s`) with `lam_new j ≤ S_bar_s` for all `j`, the updated
normalized cluster sharpness `(S_sum_s + ∑ j, lam_new j) / (r_s + m)` never jumps upward above
`S_bar_s`, eliminating the `Θ(1 / η)` stage-transition discontinuity of unnormalized sums. -/
theorem normalized_mean_sharpness_zero_upward_jump
    {r_s m : ℕ} {S_sum_s S_bar_s : ℝ} (lam_new : Fin m → ℝ)
    (hr : 1 ≤ r_s) (hm : 1 ≤ m)
    (hmean_s : S_sum_s / (r_s : ℝ) = S_bar_s)
    (hnew_le : ∀ j : Fin m, lam_new j ≤ S_bar_s) :
    (S_sum_s + ∑ j : Fin m, lam_new j) / ((r_s + m : ℕ) : ℝ) ≤ S_bar_s := by
  have hr_pos : (0 : ℝ) < (r_s : ℝ) :=
    Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hr)
  have hm_pos : (0 : ℝ) < (m : ℝ) :=
    Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hm)
  have hrm_pos : (0 : ℝ) < ((r_s + m : ℕ) : ℝ) := by
    rw [Nat.cast_add]
    linarith
  have hS_sum : S_sum_s = (r_s : ℝ) * S_bar_s := by
    rw [← hmean_s, mul_div_cancel₀ _ hr_pos.ne']
  have hsum_new : ∑ j : Fin m, lam_new j ≤ (m : ℝ) * S_bar_s := by
    calc
      ∑ j : Fin m, lam_new j ≤ ∑ _j : Fin m, S_bar_s :=
        Finset.sum_le_sum fun j _ => hnew_le j
      _ = (m : ℝ) * S_bar_s := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [div_le_iff₀ hrm_pos, Nat.cast_add]
  have hrhs : S_bar_s * ((r_s : ℝ) + (m : ℝ)) = (r_s : ℝ) * S_bar_s + (m : ℝ) * S_bar_s := by
    ring
  linarith [hS_sum, hsum_new, hrhs]

/-- **Supercritical Log-Ramp Barrier `W_t` Step-by-Step `+η * γ_ps` Cancellation (Issue 1-3)**:
During the supercritical `(H3)` ramp-up (`2 / η + δ < S_t`, `2 / η + δ < S_next`, `0 < E_t < E_sat`,
`(1 + η * δ) * E_t ≤ E_next ≤ E_sat`), the logarithmic excursion barrier
`W S E := (S - (2 / η + δ)) + (η * γ_ps / log(1 + η * δ)) * log(E_sat / min E E_sat)` drops its
logarithmic term by at least `-η * γ_ps`, cancelling `+η * γ_ps` in
`S_next ≤ S_t + η * γ_ps - η * c₃ * E_t` step-by-step to yield
`W S_next E_next ≤ W S_t E_t - η * c₃ * E_t`. -/
theorem log_ramp_barrier_step_cancellation
    {S_t S_next E_t E_next E_sat η δ γ_ps c₃ : ℝ}
    (hη : 0 < η) (hδ : 0 < δ) (hγ : 0 ≤ γ_ps) (_hc₃ : 0 < c₃)
    (_hSt : 2 / η + δ < S_t) (_hSnext : 2 / η + δ < S_next)
    (hEt_pos : 0 < E_t) (hEt_lt : E_t < E_sat)
    (hE_grow : (1 + η * δ) * E_t ≤ E_next) (hEnext_le : E_next ≤ E_sat)
    (hS_step : S_next ≤ S_t + η * γ_ps - η * c₃ * E_t) :
    let W : ℝ → ℝ → ℝ := fun S E =>
      (S - (2 / η + δ)) +
        (η * γ_ps / Real.log (1 + η * δ)) * Real.log (E_sat / min E E_sat)
    W S_next E_next ≤ W S_t E_t - η * c₃ * E_t := by
  intro W
  have h1_gt : 1 < 1 + η * δ := by linarith [mul_pos hη hδ]
  have h1_pos : 0 < 1 + η * δ := by linarith
  have hlog_pos : 0 < Real.log (1 + η * δ) := Real.log_pos h1_gt
  have hEsat_pos : 0 < E_sat := lt_trans hEt_pos hEt_lt
  have hprod_pos : 0 < (1 + η * δ) * E_t := mul_pos h1_pos hEt_pos
  have hEnext_pos : 0 < E_next := lt_of_lt_of_le hprod_pos hE_grow
  have hmin_t : min E_t E_sat = E_t := min_eq_left hEt_lt.le
  have hmin_next : min E_next E_sat = E_next := min_eq_left hEnext_le
  have hlog_grow : Real.log (1 + η * δ) + Real.log E_t ≤ Real.log E_next := by
    rw [← Real.log_mul h1_pos.ne' hEt_pos.ne']
    exact Real.log_le_log hprod_pos hE_grow
  have hlog_ratio :
      Real.log (E_sat / E_next) ≤ Real.log (E_sat / E_t) - Real.log (1 + η * δ) := by
    rw [Real.log_div hEsat_pos.ne' hEnext_pos.ne', Real.log_div hEsat_pos.ne' hEt_pos.ne']
    linarith
  have hcoeff_nn : 0 ≤ η * γ_ps / Real.log (1 + η * δ) :=
    div_nonneg (mul_nonneg hη.le hγ) hlog_pos.le
  have hterm_drop :
      (η * γ_ps / Real.log (1 + η * δ)) * Real.log (E_sat / E_next) ≤
        (η * γ_ps / Real.log (1 + η * δ)) * Real.log (E_sat / E_t) - η * γ_ps := by
    have hmul := mul_le_mul_of_nonneg_left hlog_ratio hcoeff_nn
    have hcancel :
        (η * γ_ps / Real.log (1 + η * δ)) * Real.log (1 + η * δ) = η * γ_ps :=
      div_mul_cancel₀ (η * γ_ps) hlog_pos.ne'
    have hsub :
        (η * γ_ps / Real.log (1 + η * δ)) * (Real.log (E_sat / E_t) - Real.log (1 + η * δ)) =
          (η * γ_ps / Real.log (1 + η * δ)) * Real.log (E_sat / E_t) -
            (η * γ_ps / Real.log (1 + η * δ)) * Real.log (1 + η * δ) := by
      ring
    linarith
  dsimp [W]
  rw [hmin_t, hmin_next]
  linarith [hS_step, hterm_drop]

/-- **Stopping-Time Inductive Stage-Handoff Master Relay (Issue 1-3, `T_s < τ_{exit,s}`)**:
Across `K` sequential expansion stages `0 = T 0 < T 1 < ... < T K`, if the pre-exit trajectory
invariant `Inv : ℕ → Prop` (encoding `‖θ t‖ ≤ R_max ∧ S̄ t ≤ 2 / η + C_ov ∧ transverse_suppressed t`)
holds at `t = 0` and advances step-by-step across each stage `[T s, T (s + 1))`, then `Inv t`
holds at every step `t ≤ T s` for every stage `s ≤ K` — and every exit stopping time `τ_exit`
(`¬ Inv τ_exit`) strictly exceeds the final stage horizon `T K < τ_exit`. -/
theorem stopping_time_inductive_stage_handoff
    (K : ℕ) (T : ℕ → ℕ) (Inv : ℕ → Prop)
    (hT0 : T 0 = 0)
    (hT_mono : ∀ s < K, T s < T (s + 1))
    (hInv0 : Inv 0)
    (hstage : ∀ s < K, ∀ t, T s ≤ t → t < T (s + 1) → Inv t → Inv (t + 1)) :
    (∀ s ≤ K, ∀ t ≤ T s, Inv t) ∧
    (∀ τ_exit : ℕ, ¬ Inv τ_exit → T K < τ_exit) := by
  have hall : ∀ s ≤ K, ∀ t ≤ T s, Inv t := by
    intro s
    induction s with
    | zero =>
      intro _ t ht
      rw [hT0] at ht
      have ht0 : t = 0 := Nat.eq_zero_of_le_zero ht
      rw [ht0]
      exact hInv0
    | succ s ih =>
      intro hs1
      have hs : s < K := Nat.lt_of_succ_le hs1
      have h_prev : ∀ t ≤ T s, Inv t := ih (Nat.le_of_lt hs)
      have h_handoff : Inv (T s + 1) :=
        hstage s hs (T s) (le_refl _) (hT_mono s hs) (h_prev (T s) (le_refl _))
      intro t
      induction t with
      | zero =>
        intro _
        exact hInv0
      | succ t ih_t =>
        intro ht1
        rcases lt_trichotomy t (T s) with hlt | rfl | hgt
        · exact h_prev (t + 1) (Nat.succ_le_of_lt hlt)
        · exact h_handoff
        · exact hstage s hs t (Nat.le_of_lt hgt) ht1 (ih_t (Nat.le_of_lt ht1))
  refine ⟨hall, fun τ_exit hnot_inv => ?_⟩
  exact lt_of_not_ge fun hle => hnot_inv (hall K (le_refl K) τ_exit hle)

end
end
end Paper.Ch5Bridge5B
