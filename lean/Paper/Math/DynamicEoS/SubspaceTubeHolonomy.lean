module

public import Paper.Math.DynamicEoS.C11CommutatorRemainder
import Mathlib.Tactic

/-!
# Chapter 5 — Non-Circular Sub-EoS Holonomy & Strict Separation Witness
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla
open Paper.Ch1 (IsCCAlloc cancellationTension)
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Theorem G2-B (`noncircular_subEoS_holonomy_with_taylor_validity`)**:
Complete, zero-circularity sub-EoS discrete holonomy theorem with explicit Taylor + residual
remainder and zero future-tube (`δ_tube`) or ball-center (`c : E`) assumptions:
1. **Non-circular time-`t` commutator bound**: from time-`t` step displacement `η * ‖g_i θ‖ ≤ D_max`
   and sub-EoS segment Lipschitz constant `2 / η` (`C_ov = 0` throughout the sub-EoS regime
   `S_seg ≤ 2 / η`), `‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ 16 * D_max ^ 2` holds with
   zero `t + 1` or `t + 2` tube premise.
2. **Explicit Taylor + residual remainder lower bound**: when `comm_perp j = (c_gn j - c_bar) + err j`
   with `‖err‖_2 ≤ η^2 * τ_k(a) * √(τ_k(a) - 1/k) * (Δ_res + C_T * η * τ_k(a) * G_w^2)` and the
   Stage-A `O(η⁻¹)` Taylor validity bound `Δ_res + C_T * η * τ_k(a) * G_w^2 ≤ √E₀ / 2` holds
   (e.g. from `0 ≤ L_CE` loss-balance `η * τ_k(a) ≤ C_LB` or displacement), the exact nonlinear
   normal commutator obeys `(1 / 4) * η^4 * τ_k(a)^2 * (τ_k(a) - 1/k) * E₀ ≤ ∑ j, ‖comm_perp j‖^2`.
3. **Simultaneous cubic `O(η^{-4/3})` and near-floor `O(η^{-4})` bounds**:
   `(τ_k(a) - 1/k)^3 ≤ 64 * D_max^2 / (η^4 * E₀)` and
   `τ_k(a) - 1/k ≤ 64 * k^2 * D_max^2 / (η^4 * E₀)`.
4. **Strict sub-EoS beat over BOTH zero-padding (`τ_k = 1`) and sub-EoS (`2 / (η * λ_w)`)**:
   whenever `η * λ_w < 2` (sub-EoS, where `1 < 2 / (η * λ_w)` fails to rule out `τ_k = 1`) and
   `64 * k^2 * D_max^2 < (1 - 1 / k) * η^4 * E₀`, discrete holonomy proves
   `1 / k ≤ τ_k(a) < 1 < 2 / (η * λ_w)`. -/
theorem noncircular_subEoS_holonomy_with_taylor_validity
    {E W : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    {k : ℕ} (hk : 2 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (g₁ g₂ : E → E) (θ : E) (u_hol : W) (comm_perp err_taylor : Fin k → W)
    {η D_max E₀ lam_w Δ_res C_T G_w : ℝ}
    (hη : 0 < η) (_hDmax : 0 ≤ D_max) (hE₀ : 0 < E₀) (hlam : 0 < lam_w)
    (hdisp₁ : η * ‖g₁ θ‖ ≤ D_max) (hdisp₂ : η * ‖g₂ θ‖ ≤ D_max)
    (hlip₁ : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ (2 / η) * ‖η • g₂ θ‖)
    (hlip₂ : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ (2 / η) * ‖η • g₁ θ‖)
    (hu_hol : ‖u_hol‖ = Real.sqrt E₀)
    (hblock_proj :
      ∑ j : Fin k, ‖comm_perp j‖ ^ 2 ≤ ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2)
    (hdecomp :
      let c_gn : Fin k → W := fun j => (η ^ 2 * cancellationTension a * a j) • u_hol
      let c_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, c_gn i
      ∀ j : Fin k, comm_perp j = (c_gn j - c_bar) + err_taylor j)
    (herr_taylor :
      Real.sqrt (∑ j : Fin k, ‖err_taylor j‖ ^ 2) ≤
        η ^ 2 * cancellationTension a *
          Real.sqrt (cancellationTension a - 1 / (k : ℝ)) *
          (Δ_res + C_T * η * cancellationTension a * G_w ^ 2))
    (htaylor_valid : Δ_res + C_T * η * cancellationTension a * G_w ^ 2 ≤ (1 / 2) * Real.sqrt E₀) :
    -- (1) Non-circular time-t normal commutator ceiling (zero δ_tube / c : E premise)
    ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ 16 * D_max ^ 2 ∧
    -- (2) Remainder-certified nonlinear normal holonomy lower bound
    (1 / 4 : ℝ) * η ^ 4 * (cancellationTension a) ^ 2 *
        (cancellationTension a - 1 / (k : ℝ)) * E₀ ≤
      ∑ j : Fin k, ‖comm_perp j‖ ^ 2 ∧
    -- (3) Simultaneous cubic O(η^{-4/3}) and near-floor linear O(η^{-4}) pinches
    ((cancellationTension a - 1 / (k : ℝ)) ^ 3 ≤ 64 * D_max ^ 2 / (η ^ 4 * E₀) ∧
      cancellationTension a - 1 / (k : ℝ) ≤
        (64 * D_max ^ 2 / (η ^ 4 * E₀)) ^ ((1 : ℝ) / 3) ∧
      cancellationTension a - 1 / (k : ℝ) ≤
        64 * (k : ℝ) ^ 2 * D_max ^ 2 / (η ^ 4 * E₀)) ∧
    -- (4) Strict sub-EoS compression below zero-padding τ_k = 1 AND sub-EoS ceiling 2 / (η * lam_w)
    (η * lam_w < 2 →
      64 * (k : ℝ) ^ 2 * D_max ^ 2 < (1 - 1 / (k : ℝ)) * (η ^ 4 * E₀) →
      1 / (k : ℝ) ≤ cancellationTension a ∧
      cancellationTension a < 1 ∧
      1 < 2 / (η * lam_w)) := by
  have hk1 : 1 ≤ k := by omega
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hcc := ccAlloc_normal_tension_inequalities hk1 ha
  -- Step 1: Time-t commutator ceiling ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖^2 ≤ 16 * D_max^2
  have hcomm_full : ‖sgdComm g₁ g₂ η θ‖ ≤ 4 * D_max := by
    rw [sgdComm_eq_eta_sub_diff]
    have htri := norm_sub_le (η • (g₁ (θ - η • g₂ θ) - g₁ θ))
      (η • (g₂ (θ - η • g₁ θ) - g₂ θ))
    rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos hη] at htri
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη] at hlip₁ hlip₂
    have h1 : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ (2 / η) * D_max :=
      hlip₁.trans (mul_le_mul_of_nonneg_left hdisp₂ (by positivity))
    have h2 : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ (2 / η) * D_max :=
      hlip₂.trans (mul_le_mul_of_nonneg_left hdisp₁ (by positivity))
    have hm1 := mul_le_mul_of_nonneg_left h1 hη.le
    have hm2 := mul_le_mul_of_nonneg_left h2 hη.le
    have hsimp : η * ((2 / η) * D_max) = 2 * D_max := by
      field_simp [hη.ne']
    linarith
  have hcomm_perp_ub : ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ 16 * D_max ^ 2 := by
    have hle := ((orthComplProj_properties U_s).2.2 (sgdComm g₁ g₂ η θ)).trans hcomm_full
    have hpow := pow_le_pow_left₀ (norm_nonneg _) hle 2
    linarith [show (4 * D_max) ^ 2 = 16 * D_max ^ 2 by ring]
  -- Step 2: Reverse triangle inequality in L2(Fin k; W) with explicit Taylor remainder
  let c_gn : Fin k → W := fun j => (η ^ 2 * cancellationTension a * a j) • u_hol
  let c_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, c_gn i
  let v_gn : Fin k → W := fun j => c_gn j - c_bar
  have hgn_energy :
      ∑ j : Fin k, ‖v_gn j‖ ^ 2 =
        η ^ 4 * (cancellationTension a) ^ 2 *
          (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
    have hid := (cc_fiber_normal_projected_commutator_energy_eq hk1 ha η u_hol).2.2
    dsimp [v_gn, c_gn, c_bar]
    rw [hid, hu_hol, Real.sq_sqrt hE₀.le]
  -- L2 triangle inequality √(∑ ‖v_gn‖^2) ≤ √(∑ ‖comm_perp‖^2) + √(∑ ‖err‖^2)
  have hl2_tri :
      Real.sqrt (∑ j : Fin k, ‖v_gn j‖ ^ 2) ≤
        Real.sqrt (∑ j : Fin k, ‖comm_perp j‖ ^ 2) +
          Real.sqrt (∑ j : Fin k, ‖err_taylor j‖ ^ 2) := by
    set A := Real.sqrt (∑ j : Fin k, ‖comm_perp j‖ ^ 2)
    set B := Real.sqrt (∑ j : Fin k, ‖err_taylor j‖ ^ 2)
    have hA_nn : 0 ≤ A := Real.sqrt_nonneg _
    have hB_nn : 0 ≤ B := Real.sqrt_nonneg _
    have hpt : ∀ j : Fin k,
        ‖v_gn j‖ ^ 2 ≤ ‖comm_perp j‖ ^ 2 + 2 * (‖comm_perp j‖ * ‖err_taylor j‖) +
          ‖err_taylor j‖ ^ 2 := by
      intro j
      have heq : v_gn j = comm_perp j - err_taylor j := by
        have hd := hdecomp j
        dsimp [v_gn, c_gn, c_bar] at hd ⊢
        rw [hd]; abel
      rw [heq]
      have htri := norm_sub_le (comm_perp j) (err_taylor j)
      have hpow := pow_le_pow_left₀ (norm_nonneg _) htri 2
      linarith [show (‖comm_perp j‖ + ‖err_taylor j‖) ^ 2 =
        ‖comm_perp j‖ ^ 2 + 2 * (‖comm_perp j‖ * ‖err_taylor j‖) + ‖err_taylor j‖ ^ 2 by ring]
    have hcs_sq :
        (∑ j : Fin k, ‖comm_perp j‖ * ‖err_taylor j‖) ^ 2 ≤ A ^ 2 * B ^ 2 := by
      dsimp [A, B]
      rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _),
        Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
      exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun j => ‖comm_perp j‖) (fun j => ‖err_taylor j‖)
    have hcs : ∑ j : Fin k, ‖comm_perp j‖ * ‖err_taylor j‖ ≤ A * B := by
      have h1 := Real.sqrt_le_sqrt hcs_sq
      have hsum_nn : 0 ≤ ∑ j : Fin k, ‖comm_perp j‖ * ‖err_taylor j‖ :=
        Finset.sum_nonneg fun _ _ => mul_nonneg (norm_nonneg _) (norm_nonneg _)
      rw [Real.sqrt_sq hsum_nn, ← mul_pow, Real.sqrt_sq (mul_nonneg hA_nn hB_nn)] at h1
      exact h1
    have hsum_ub : ∑ j : Fin k, ‖v_gn j‖ ^ 2 ≤ (A + B) ^ 2 := by
      have hs := Finset.sum_le_sum fun (j : Fin k) (_ : j ∈ Finset.univ) => hpt j
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum] at hs
      have hAsq : ∑ j : Fin k, ‖comm_perp j‖ ^ 2 = A ^ 2 :=
        (Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)).symm
      have hBsq : ∑ j : Fin k, ‖err_taylor j‖ ^ 2 = B ^ 2 :=
        (Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)).symm
      nlinarith
    calc Real.sqrt (∑ j : Fin k, ‖v_gn j‖ ^ 2)
        ≤ Real.sqrt ((A + B) ^ 2) := Real.sqrt_le_sqrt hsum_ub
      _ = A + B := Real.sqrt_sq (add_nonneg hA_nn hB_nn)
  have hτ_nn : 0 ≤ cancellationTension a := le_trans (by positivity) hcc.2.2.1
  have hgn_norm_eq :
      Real.sqrt (∑ j : Fin k, ‖v_gn j‖ ^ 2) =
        η ^ 2 * cancellationTension a *
          Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀ := by
    rw [hgn_energy]
    have hfac_nn : 0 ≤ η ^ 2 * cancellationTension a *
        Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀ := by positivity
    have hsq_eq :
        (η ^ 2 * cancellationTension a *
          Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀) ^ 2 =
        η ^ 4 * (cancellationTension a) ^ 2 *
          (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
      calc (η ^ 2 * cancellationTension a *
            Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀) ^ 2
          = η ^ 4 * (cancellationTension a) ^ 2 *
              (Real.sqrt (cancellationTension a - 1 / (k : ℝ))) ^ 2 *
              (Real.sqrt E₀) ^ 2 := by ring
        _ = η ^ 4 * (cancellationTension a) ^ 2 *
              (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
              rw [Real.sq_sqrt hcc.2.1, Real.sq_sqrt hE₀.le]
    rw [← hsq_eq, Real.sqrt_sq hfac_nn]
  have herr_half :
      Real.sqrt (∑ j : Fin k, ‖err_taylor j‖ ^ 2) ≤
        (1 / 2) * (η ^ 2 * cancellationTension a *
          Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀) := by
    have hfac_nn : 0 ≤ η ^ 2 * cancellationTension a *
        Real.sqrt (cancellationTension a - 1 / (k : ℝ)) := by positivity
    have hm := mul_le_mul_of_nonneg_left htaylor_valid hfac_nn
    linarith [herr_taylor]
  have hcomm_half_lb :
      (1 / 2) * (η ^ 2 * cancellationTension a *
        Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀) ≤
      Real.sqrt (∑ j : Fin k, ‖comm_perp j‖ ^ 2) := by
    linarith [hl2_tri, hgn_norm_eq, herr_half]
  have hhol_lb :
      (1 / 4 : ℝ) * η ^ 4 * (cancellationTension a) ^ 2 *
          (cancellationTension a - 1 / (k : ℝ)) * E₀ ≤
        ∑ j : Fin k, ‖comm_perp j‖ ^ 2 := by
    have hpow := pow_le_pow_left₀ (by positivity) hcomm_half_lb 2
    rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hpow
    have hlhs :
        ((1 / 2 : ℝ) * (η ^ 2 * cancellationTension a *
          Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀)) ^ 2 =
        (1 / 4 : ℝ) * η ^ 4 * (cancellationTension a) ^ 2 *
          (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
      calc ((1 / 2 : ℝ) * (η ^ 2 * cancellationTension a *
            Real.sqrt (cancellationTension a - 1 / (k : ℝ)) * Real.sqrt E₀)) ^ 2
          = (1 / 4 : ℝ) * η ^ 4 * (cancellationTension a) ^ 2 *
              (Real.sqrt (cancellationTension a - 1 / (k : ℝ))) ^ 2 *
              (Real.sqrt E₀) ^ 2 := by ring
        _ = (1 / 4 : ℝ) * η ^ 4 * (cancellationTension a) ^ 2 *
              (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
              rw [Real.sq_sqrt hcc.2.1, Real.sq_sqrt hE₀.le]
    rwa [hlhs] at hpow
  -- Step 3: Deduce cubic O(η^{-4/3}) and linear O(η^{-4}) pinches
  have hden_pos : 0 < η ^ 4 * E₀ := mul_pos (pow_pos hη 4) hE₀
  have hmixed :
      (cancellationTension a) ^ 2 * (cancellationTension a - 1 / (k : ℝ)) ≤
        64 * D_max ^ 2 / (η ^ 4 * E₀) := by
    rw [le_div_iff₀ hden_pos]
    have hchain := hhol_lb.trans (hblock_proj.trans hcomm_perp_ub)
    linarith
  have hcub : (cancellationTension a - 1 / (k : ℝ)) ^ 3 ≤ 64 * D_max ^ 2 / (η ^ 4 * E₀) :=
    hcc.2.2.2.1.trans hmixed
  have hrpow :
      cancellationTension a - 1 / (k : ℝ) ≤
        (64 * D_max ^ 2 / (η ^ 4 * E₀)) ^ ((1 : ℝ) / 3) :=
    le_rpow_one_third_of_cube_le (div_nonneg (by positivity) hden_pos.le) hcc.2.1 hcub
  have hlin :
      cancellationTension a - 1 / (k : ℝ) ≤
        64 * (k : ℝ) ^ 2 * D_max ^ 2 / (η ^ 4 * E₀) := by
    have h1 : (1 / (k : ℝ) ^ 2) * (cancellationTension a - 1 / (k : ℝ)) ≤
        64 * D_max ^ 2 / (η ^ 4 * E₀) :=
      hcc.2.2.2.2.trans hmixed
    have hm := mul_le_mul_of_nonneg_left h1 (sq_nonneg (k : ℝ))
    have hlhs :
        (k : ℝ) ^ 2 * ((1 / (k : ℝ) ^ 2) * (cancellationTension a - 1 / (k : ℝ))) =
          cancellationTension a - 1 / (k : ℝ) := by
      field_simp [hk_pos.ne']
    have hrhs :
        (k : ℝ) ^ 2 * (64 * D_max ^ 2 / (η ^ 4 * E₀)) =
          64 * (k : ℝ) ^ 2 * D_max ^ 2 / (η ^ 4 * E₀) := by ring
    rwa [hlhs, hrhs] at hm
  -- Step 4: Strict sub-EoS compression below zero-padding τ_k = 1 and sub-EoS ceiling 2 / (η * lam_w)
  refine ⟨hcomm_perp_ub, hhol_lb, ⟨hcub, hrpow, hlin⟩, ?_⟩
  intro hsub_eos hhol_sub1
  have heos_gt1 : 1 < 2 / (η * lam_w) :=
    (one_lt_div (mul_pos hη hlam)).mpr hsub_eos
  have hΔ_lt : cancellationTension a - 1 / (k : ℝ) < 1 - 1 / (k : ℝ) := by
    have hdiv_lt : 64 * (k : ℝ) ^ 2 * D_max ^ 2 / (η ^ 4 * E₀) < 1 - 1 / (k : ℝ) :=
      (div_lt_iff₀ hden_pos).mpr hhol_sub1
    exact lt_of_le_of_lt hlin hdiv_lt
  exact ⟨hcc.2.2.1, by linarith, heos_gt1⟩

/-- **Concrete Non-Vacuity & Single-Batch Separation Witness (`subEoS_holonomy_strict_separation_witness`)**:
Exhibits concrete sub-EoS parameters (`k = 2`, `η = 1`, `lam_w = 1`, `G_rest = 3 / 100`,
`G_w = 4 / 100`, `Q_w = (4 / 100)^2`, `D_max = 5 / 100`, `E₀ = 2`) where:
1. The zero-padded single-unit allocation `a_pad = (1, 0) ∈ 𝒜_2` (`τ_2(a_pad) = 1`) **simultaneously**
   satisfies ALL single-batch / full-batch constraints:
   - Strict sub-EoS sharpness: `τ_2(a_pad) * lam_w = 1 < 2 / η = 2`;
   - Bounded 1-step displacement: `η * √(G_rest^2 + τ_2(a_pad) * G_w^2) = D_max`;
   - Strict 1-step Gauss–Newton loss descent:
     `-η * (G_rest^2 + τ_2(a_pad) * G_w^2) + (η^2 / 2) * τ_2(a_pad)^2 * Q_w < 0`
     (so `0 ≤ L_CE` loss-balance cannot exclude `a_pad`!).
2. Yet two-batch discrete holonomy (`E₀ = 2`, remainder-certified bound `64 * k^2 * D_max^2 / (η^4 * E₀) = 8 / 25 < 1 / 2`)
   **strictly excludes `a_pad`** and forces **strict same-sign co-alignment** (`τ_2(a) ≤ 41 / 50 < 1`,
   hence `0 < a 0 < 1` and `0 < a 1 < 1`) for every `a ∈ 𝒜_2` satisfying the holonomy bound! -/
theorem subEoS_holonomy_strict_separation_witness :
    let η : ℝ := 1
    let lam_w : ℝ := 1
    let G_rest : ℝ := 3 / 100
    let G_w : ℝ := 4 / 100
    let Q_w : ℝ := (4 / 100) ^ 2
    let D_max : ℝ := 5 / 100
    let E₀ : ℝ := 2
    let a_pad : Fin 2 → ℝ := ![1, 0]
    IsCCAlloc a_pad ∧
    cancellationTension a_pad = 1 ∧
    cancellationTension a_pad * lam_w < 2 / η ∧
    η * Real.sqrt (G_rest ^ 2 + cancellationTension a_pad * G_w ^ 2) = D_max ∧
    -η * (G_rest ^ 2 + cancellationTension a_pad * G_w ^ 2) +
      (η ^ 2 / 2) * (cancellationTension a_pad) ^ 2 * Q_w < 0 ∧
    64 * (2 : ℝ) ^ 2 * D_max ^ 2 < (1 - 1 / (2 : ℝ)) * (η ^ 4 * E₀) ∧
    (∀ a : Fin 2 → ℝ, IsCCAlloc a →
      cancellationTension a - 1 / (2 : ℝ) ≤ 64 * (2 : ℝ) ^ 2 * D_max ^ 2 / (η ^ 4 * E₀) →
      cancellationTension a ≤ 41 / 50 ∧
      0 < a 0 ∧ a 0 < 1 ∧ 0 < a 1 ∧ a 1 < 1) := by
  intro η lam_w G_rest G_w Q_w D_max E₀ a_pad
  have ha_pad : IsCCAlloc a_pad := by
    unfold IsCCAlloc
    simp [Fin.sum_univ_two, a_pad]
  have hτ_pad : cancellationTension a_pad = 1 := by
    unfold cancellationTension Paper.Ch1.sqNorm
    simp [Fin.sum_univ_two, a_pad]
  have hdisp_pad : η * Real.sqrt (G_rest ^ 2 + cancellationTension a_pad * G_w ^ 2) = D_max := by
    rw [hτ_pad]
    dsimp [η, G_rest, G_w, D_max]
    have hrad : (3 / 100 : ℝ) ^ 2 + 1 * (4 / 100) ^ 2 = (5 / 100 : ℝ) ^ 2 := by norm_num
    rw [hrad, Real.sqrt_sq (by norm_num)]
    norm_num
  refine ⟨ha_pad, hτ_pad, ?_, hdisp_pad, ?_, ?_, ?_⟩
  · rw [hτ_pad]; dsimp [η, lam_w]; norm_num
  · rw [hτ_pad]; dsimp [η, G_rest, G_w, Q_w]; norm_num
  · dsimp [η, D_max, E₀]; norm_num
  · intro a ha hhol
    have ha_sum : a 0 + a 1 = 1 := by
      unfold IsCCAlloc at ha
      simpa [Fin.sum_univ_two] using ha
    have hτ_a : cancellationTension a = (a 0) ^ 2 + (a 1) ^ 2 := by
      unfold cancellationTension Paper.Ch1.sqNorm
      simp [Fin.sum_univ_two]
    have hbound : cancellationTension a ≤ 41 / 50 := by
      dsimp [η, D_max, E₀] at hhol
      linarith
    have ha1_eq : a 1 = 1 - a 0 := by linarith
    have hquad : (a 0) ^ 2 + (1 - a 0) ^ 2 < 1 := by
      rw [← ha1_eq, ← hτ_a]
      linarith
    have hprod_pos : 0 < a 0 * (1 - a 0) := by nlinarith
    have ha0_pos : 0 < a 0 := by
      by_contra hle
      push Not at hle
      have h1 : 0 < 1 - a 0 := by linarith
      nlinarith [mul_nonpos_of_nonpos_of_nonneg hle h1.le]
    have ha0_lt1 : a 0 < 1 := by
      by_contra hge
      push Not at hge
      have h1 : 1 - a 0 ≤ 0 := by linarith
      nlinarith [mul_nonpos_of_nonneg_of_nonpos ha0_pos.le h1]
    exact ⟨hbound, ha0_pos, ha0_lt1, by linarith, by linarith⟩

end
end
end Paper.Math.DynamicEoS
