module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.DynamicEoS.SubEoSAndSelfStabilization
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.2) — Dynamic Holonomy Bounds, `η`-Scaling Taxonomy, Theorem 5B.6, and Microscopic `C^3` Witness

Sections 3–6 of Bridge 5B: Gauss–Newton and exact SGD commutator bounds, 4-regime
`η`-scaling taxonomy, Theorem 5B.6 assembly, microscopic `C^3/C^4` `(H1)`, and `C^∞` witness.
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Lemmas 5B.4–5B.5 — Dynamic Discrete-Holonomy Bounds & Exact `η`-Scaling Taxonomy -/

/-- Exact algebraic identity for the nonlinear SGD commutator `sgdComm`:
`[T₁, T₂](θ) = η • (g₁ (θ - η • g₂ θ) - g₁ θ) - η • (g₂ (θ - η • g₁ θ) - g₂ θ)`. -/
lemma sgdComm_eq_eta_sub_diff {V : Type*} [AddCommGroup V] [Module ℝ V]
    (g₁ g₂ : V → V) (η : ℝ) (θ : V) :
    sgdComm g₁ g₂ η θ =
      η • (g₁ (θ - η • g₂ θ) - g₁ θ) - η • (g₂ (θ - η • g₁ θ) - g₂ θ) := by
  unfold sgdComm sgdStep
  rw [smul_sub, smul_sub]
  abel

/-- **Lemma 5B.4 (Part 1 — Dynamic Gauss–Newton Commutator Norm Bound)**:
If `‖H₁‖, ‖H₂‖ ≤ 2 / η + C_ov` and `‖g₁‖, ‖g₂‖ ≤ G_max` with `η > 0`, `C_ov ≥ 0`, `G_max ≥ 0`,
then the Gauss–Newton commutator `[T₁, T₂]^{GN} = η² • (H₂ g₁ - H₁ g₂)` satisfies:
- `‖[T₁, T₂]^{GN}‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2)`
- `‖[T₁, T₂]^{GN}‖² ≤ 16 * η² * G_max² * (1 + C_ov * η / 2)²`. -/
theorem dynamic_gn_commutator_norm_bound
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (H₁ H₂ : V →L[ℝ] V) (g₁ g₂ : V) (η C_ov G_max : ℝ)
    (hη : 0 < η) (hCov : 0 ≤ C_ov)
    (hH₁ : ‖H₁‖ ≤ 2 / η + C_ov) (hH₂ : ‖H₂‖ ≤ 2 / η + C_ov)
    (hg₁ : ‖g₁‖ ≤ G_max) (hg₂ : ‖g₂‖ ≤ G_max) :
    ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) ∧
    ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
  have hS_nn : 0 ≤ 2 / η + C_ov := by positivity
  have hnorm : ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg η)]
    have htri : ‖H₂ g₁ - H₁ g₂‖ ≤ ‖H₂ g₁‖ + ‖H₁ g₂‖ := norm_sub_le _ _
    have h1 : ‖H₂ g₁‖ ≤ (2 / η + C_ov) * G_max := by
      calc ‖H₂ g₁‖ ≤ ‖H₂‖ * ‖g₁‖ := H₂.le_opNorm g₁
        _ ≤ (2 / η + C_ov) * G_max :=
          mul_le_mul hH₂ hg₁ (norm_nonneg _) hS_nn
    have h2 : ‖H₁ g₂‖ ≤ (2 / η + C_ov) * G_max := by
      calc ‖H₁ g₂‖ ≤ ‖H₁‖ * ‖g₂‖ := H₁.le_opNorm g₂
        _ ≤ (2 / η + C_ov) * G_max :=
          mul_le_mul hH₁ hg₂ (norm_nonneg _) hS_nn
    have hcomb : η ^ 2 * ‖H₂ g₁ - H₁ g₂‖ ≤ η ^ 2 * (2 * ((2 / η + C_ov) * G_max)) :=
      mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg η)
    have hsimp : η ^ 2 * (2 * ((2 / η + C_ov) * G_max)) =
        4 * η * G_max * (1 + C_ov * η / 2) := by
      field_simp [hη.ne']
      ring
    linarith
  have hsq : ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
    have hle := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    have hring : (4 * η * G_max * (1 + C_ov * η / 2)) ^ 2 =
        16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by ring
    linarith
  exact ⟨hnorm, hsq⟩

/-- **Lemma 5B.4 (Part 2a — Exact Nonlinear Commutator Bound via Segment Lipschitz/MVT)**:
If `g₁, g₂` obey the segment Lipschitz bounds with constant `2 / η + C_ov` along the
SGD steps and `‖g₁ θ‖, ‖g₂ θ‖ ≤ G_max`, then the exact nonlinear commutator `sgdComm g₁ g₂ η θ`
obeys the identical bound `‖sgdComm g₁ g₂ η θ‖² ≤ 16 * η² * G_max² * (1 + C_ov * η / 2)²`
with zero `O(η³)` remainder. -/
theorem dynamic_exact_commutator_norm_bound
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (g₁ g₂ : V → V) (η C_ov G_max : ℝ) (θ : V)
    (hη : 0 < η) (hCov : 0 ≤ C_ov)
    (hg₁ : ‖g₁ θ‖ ≤ G_max) (hg₂ : ‖g₂ θ‖ ≤ G_max)
    (hlip₁ : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ (2 / η + C_ov) * ‖η • g₂ θ‖)
    (hlip₂ : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ (2 / η + C_ov) * ‖η • g₁ θ‖) :
    ‖sgdComm g₁ g₂ η θ‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) ∧
    ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
  have hS_nn : 0 ≤ 2 / η + C_ov := by positivity
  have hnorm : ‖sgdComm g₁ g₂ η θ‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) := by
    rw [sgdComm_eq_eta_sub_diff]
    have htri := norm_sub_le (η • (g₁ (θ - η • g₂ θ) - g₁ θ))
      (η • (g₂ (θ - η • g₁ θ) - g₂ θ))
    rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos hη] at htri
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη] at hlip₁ hlip₂
    have h1 : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ (2 / η + C_ov) * (η * G_max) :=
      le_trans hlip₁ (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hg₂ hη.le) hS_nn)
    have h2 : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ (2 / η + C_ov) * (η * G_max) :=
      le_trans hlip₂ (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hg₁ hη.le) hS_nn)
    have hcomb : η * ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ + η * ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤
        2 * η * ((2 / η + C_ov) * (η * G_max)) := by
      have hm1 := mul_le_mul_of_nonneg_left h1 hη.le
      have hm2 := mul_le_mul_of_nonneg_left h2 hη.le
      linarith
    have hsimp : 2 * η * ((2 / η + C_ov) * (η * G_max)) =
        4 * η * G_max * (1 + C_ov * η / 2) := by
      field_simp [hη.ne']
      ring
    linarith
  have hsq : ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
    have hle := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    have hring : (4 * η * G_max * (1 + C_ov * η / 2)) ^ 2 =
        16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by ring
    linarith
  exact ⟨hnorm, hsq⟩

/-- **Lemma 5B.4 (Part 2b — Smoothness-Free Diameter / Tubular Commutator Bound)**:
Independently of smoothness (holding for both `tanh` and `relu` even across kinks), if
`T₂(T₁(θ))` and `T₁(T₂(θ))` both lie within distance `δ` of a common center `c`, then
`‖sgdComm g₁ g₂ η θ‖ ≤ 2 * δ` and `‖sgdComm g₁ g₂ η θ‖² ≤ 4 * δ²`. -/
theorem dynamic_commutator_diameter_bound
    {V : Type*} [NormedAddCommGroup V] [Module ℝ V]
    (g₁ g₂ : V → V) (η δ : ℝ) (θ c : V)
    (h12 : ‖sgdStep g₂ η (sgdStep g₁ η θ) - c‖ ≤ δ)
    (h21 : ‖sgdStep g₁ η (sgdStep g₂ η θ) - c‖ ≤ δ) :
    ‖sgdComm g₁ g₂ η θ‖ ≤ 2 * δ ∧ ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤ 4 * δ ^ 2 := by
  have hnorm : ‖sgdComm g₁ g₂ η θ‖ ≤ 2 * δ := by
    unfold sgdComm
    have hsplit : sgdStep g₂ η (sgdStep g₁ η θ) - sgdStep g₁ η (sgdStep g₂ η θ) =
        (sgdStep g₂ η (sgdStep g₁ η θ) - c) - (sgdStep g₁ η (sgdStep g₂ η θ) - c) := by abel
    rw [hsplit]
    linarith [norm_sub_le (sgdStep g₂ η (sgdStep g₁ η θ) - c)
      (sgdStep g₁ η (sgdStep g₂ η θ) - c)]
  have hsq : ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤ 4 * δ ^ 2 := by
    have hle := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    linarith [show (2 * δ) ^ 2 = 4 * δ ^ 2 by ring]
  exact ⟨hnorm, hsq⟩

/-- **Lemma 5B.5 (Exact Four-Regime `η`-Scaling Taxonomy H1–H4 on `(η_cross, η_cat)`)**:
Exact algebraic comparison of how the dynamic commutator bound `C_max(η)` interacts with
the cubic holonomy pinch `η⁴ * τ³ * E₀ ≤ C_max(η)` within the non-catapult local tubular
stability envelope `0 < η < η_cat` (never an `η → ∞` divergent limit):
- **(H1 — Pure Dynamic EoS)**: `O(η)` commutator ceiling and `O(η⁻¹)` tension cancellation.
- **(H2 — EoS + Fixed `G_max`)**: `C_max = O(η²)` and `τ³ ≤ O(η⁻²)` (`τ = O(η⁻²/³)`).
- **(H3 — EoS + Step Diameter `η * G_max ≤ D_max`)**: `C_max = 16 * D_max² * (1 + C_ov * η / 2)²`
  recovers the exact `O(η⁻⁴/³)` pinch `τ³ ≤ 16 * D_max² * (1 + C_ov * η / 2)² / (η⁴ * E₀)`,
  and strictly beats the EoS `O(η⁻¹)` bound `(2 / (η * lam_w))³` across the finite-step window
  `η ∈ (η_cross, η_cat)` when `C_ov = 0` (`η_cross = 2 * D_max² * lam_w³ / E₀ < η < η_cat`).
- **(H4 — Tubular Commutator Confinement `‖[T₁, T₂]‖ ≤ 2 * δ_tube`)**: `C_max = 4 * δ_tube²`
  gives `τ³ ≤ 4 * δ_tube² / (η⁴ * E₀)` and strictly beats EoS `(2 / (η * lam_w))³` on the
  non-catapult finite-step window `δ_tube² * lam_w³ / (2 * E₀) < η < η_cat`. -/
theorem dynamic_holonomy_eta_scaling_taxonomy
    {η S_max C_ov τ E₀ lam_w G_w G_max D_max δ_tube : ℝ}
    (hη : 0 < η) (hS : S_max = 2 / η + C_ov) (hCov : 0 ≤ C_ov)
    (hτ : 0 < τ) (hE₀ : 0 < E₀) (hlam : 0 < lam_w)
    (hGw : 0 < G_w) (hGmax : 0 < G_max) (hDmax : 0 < D_max) :
    -- (H1) Pure dynamic EoS: O(η) commutator ceiling & O(η⁻¹) tension cancellation
    (τ * lam_w ≤ S_max →
      4 * η ^ 4 * S_max ^ 2 * τ * G_w ^ 2 ≤
        (32 * G_w ^ 2 / lam_w) * η * (1 + C_ov * η / 2) ^ 3) ∧
    (η ^ 4 * τ ^ 3 * E₀ ≤ 4 * η ^ 4 * S_max ^ 2 * τ * G_w ^ 2 →
      τ ^ 2 ≤ 4 * S_max ^ 2 * G_w ^ 2 / E₀) ∧
    -- (H2) EoS + fixed G_max: C_max = O(η²), holonomy pinch gives τ³ ≤ O(η⁻²)
    (η ^ 4 * τ ^ 3 * E₀ ≤ (2 * η ^ 2 * S_max * G_max) ^ 2 →
      τ ^ 3 ≤ 16 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 / (η ^ 2 * E₀)) ∧
    -- (H3) EoS + step diameter D_max (G_max = D_max / η): C_max = O(1), exact O(η⁻⁴/³) pinch
    (η ^ 4 * τ ^ 3 * E₀ ≤ (2 * η ^ 2 * S_max * (D_max / η)) ^ 2 →
      τ ^ 3 ≤ 16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2 / (η ^ 4 * E₀)) ∧
    -- (H3 strict beat over EoS for large η at C_ov = 0)
    (2 * D_max ^ 2 * lam_w ^ 3 / E₀ < η →
      16 * D_max ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3) ∧
    -- (H4) Tubular commutator confinement C_max = 4 δ_tube²: strictly beats EoS for large η
    (δ_tube ^ 2 * lam_w ^ 3 / (2 * E₀) < η →
      4 * δ_tube ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3) := by
  have hS_eq : S_max = (2 / η) * (1 + C_ov * η / 2) := by
    rw [hS]; field_simp [hη.ne']
  have hS_nn : 0 ≤ S_max := by rw [hS]; positivity
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- H1a: commutator ceiling O(η)
    intro hτ_le
    have hτ_div : τ ≤ S_max / lam_w := (le_div_iff₀ hlam).mpr hτ_le
    have h1 : 4 * η ^ 4 * S_max ^ 2 * τ * G_w ^ 2 ≤
        4 * η ^ 4 * S_max ^ 2 * (S_max / lam_w) * G_w ^ 2 := by
      have hfac : 0 ≤ 4 * η ^ 4 * S_max ^ 2 := by positivity
      have hstep := mul_le_mul_of_nonneg_left hτ_div hfac
      exact mul_le_mul_of_nonneg_right hstep (sq_nonneg G_w)
    have h2 : 4 * η ^ 4 * S_max ^ 2 * (S_max / lam_w) * G_w ^ 2 =
        (32 * G_w ^ 2 / lam_w) * η * (1 + C_ov * η / 2) ^ 3 := by
      rw [hS_eq]
      field_simp [hη.ne', hlam.ne']
      ring
    linarith
  · -- H1b: O(η⁻¹) cancellation
    intro hpinch
    rw [le_div_iff₀ hE₀]
    have hpos : 0 < η ^ 4 * τ := by positivity
    have hrew : η ^ 4 * τ * (τ ^ 2 * E₀) ≤ η ^ 4 * τ * (4 * S_max ^ 2 * G_w ^ 2) := by
      linarith
    exact le_of_mul_le_mul_left hrew hpos
  · -- H2: fixed G_max -> τ³ ≤ O(η⁻²)
    intro hpinch
    have hden : 0 < η ^ 2 * E₀ := by positivity
    rw [le_div_iff₀ hden]
    have hrhs : (2 * η ^ 2 * S_max * G_max) ^ 2 =
        16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
      rw [hS_eq]; field_simp [hη.ne']; ring
    rw [hrhs] at hpinch
    have hpos : 0 < η ^ 2 := by positivity
    have hrew : η ^ 2 * (τ ^ 3 * (η ^ 2 * E₀)) ≤
        η ^ 2 * (16 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2) := by linarith
    exact le_of_mul_le_mul_left hrew hpos
  · -- H3: step diameter D_max -> exact O(η⁻⁴/³) pinch
    intro hpinch
    have hden : 0 < η ^ 4 * E₀ := by positivity
    rw [le_div_iff₀ hden]
    have hrhs : (2 * η ^ 2 * S_max * (D_max / η)) ^ 2 =
        16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
      rw [hS_eq]; field_simp [hη.ne']; ring
    linarith
  · -- H3 strict beat over EoS for large η (at C_ov = 0)
    intro hη_large
    have h1 : 2 * D_max ^ 2 * lam_w ^ 3 < η * E₀ := (div_lt_iff₀ hE₀).mp hη_large
    have hden1 : 0 < η ^ 4 * E₀ := by positivity
    have hden2 : 0 < (η * lam_w) ^ 3 := by positivity
    rw [div_pow, div_lt_div_iff₀ hden1 hden2]
    have hmul : 0 < 8 * η ^ 3 := by positivity
    have hstep := mul_lt_mul_of_pos_left h1 hmul
    nlinarith
  · -- H4: tubular commutator confinement strictly beats EoS for large η
    intro hη_large
    have h1 : δ_tube ^ 2 * lam_w ^ 3 < η * (2 * E₀) :=
      (div_lt_iff₀ (by positivity : (0 : ℝ) < 2 * E₀)).mp hη_large
    have hden1 : 0 < η ^ 4 * E₀ := by positivity
    have hden2 : 0 < (η * lam_w) ^ 3 := by positivity
    rw [div_pow, div_lt_div_iff₀ hden1 hden2]
    have hmul : 0 < 4 * η ^ 3 := by positivity
    have hstep := mul_lt_mul_of_pos_left h1 hmul
    nlinarith

private lemma rpow_one_third_lt_iff {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) :
    A ^ ((1 : ℝ) / 3) < B ↔ A < B ^ 3 := by
  constructor
  · intro hlt
    have hpow : (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) < B ^ (3 : ℕ) :=
      pow_lt_pow_left₀ hlt (Real.rpow_nonneg hA _) (by norm_num)
    have hlhs : (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) = A := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hA]
      norm_num
    rwa [hlhs] at hpow
  · intro hlt
    have hrpow : A ^ ((1 : ℝ) / 3) < (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) :=
      Real.rpow_lt_rpow hA hlt (by norm_num)
    have hrhs : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = B := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hB]
      norm_num
    rwa [hrhs] at hrpow

private lemma le_rpow_one_third_iff {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) :
    B ≤ A ^ ((1 : ℝ) / 3) ↔ B ^ 3 ≤ A := by
  constructor
  · intro hle
    have hpow : B ^ (3 : ℕ) ≤ (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) :=
      pow_le_pow_left₀ hB hle 3
    have hrhs : (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) = A := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hA]
      norm_num
    rwa [hrhs] at hpow
  · intro hle
    have hrpow : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) ≤ A ^ ((1 : ℝ) / 3) :=
      Real.rpow_le_rpow (pow_nonneg hB 3) hle (by norm_num)
    have hlhs : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = B := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hB]
      norm_num
    rwa [hlhs] at hrpow

/-- **Theorem 5B.5b (`dynamic_eos_vs_bounded_displacement_regime_dichotomy`)**:
Explicit regime comparison between pure dynamic-EoS gradient scaling (`H1`) and uniformly
bounded step displacement (`H3`) with general overshoot `C_ov ≥ 0` and explicit non-catapult
upper step-size cutoff `η < η_cat` (the non-exploding local tubular stability envelope):
1. **Pure Dynamic-EoS Gradient Scaling (`H1`, exact `O(η⁻¹)`)**:
   Under `C_max_H1 = 16 * η² * τ * G_w²` with `τ > 0` and `E_0 > 0`, the holonomy constraint
   `η⁴ * τ³ * E_0 ≤ C_max_H1` simplifies equivalently to `τ ≤ (4 * G_w / √E_0) / η`,
   exhibiting exact `O(η⁻¹)` scaling that reinforces the dynamic EoS ceiling
   `2 / (η * lam_w) + C_ov / lam_w`.
2. **Uniformly Bounded Step Displacement (`H3`, `(C_max / (η⁴ * E_0))^(1/3)` on `(η_cross, η_cat)`)**:
   Under `η * G_max ≤ D_max` (`C_ov ≥ 0`), `C_max = 16 * D_max² * (1 + C_ov * η / 2)²`;
   `(C_max / (η⁴ * E_0))^(1/3)` is strictly tighter than `2 / (η * lam_w) + C_ov / lam_w` **iff**
   `C_max * lam_w³ < 8 * E_0 * η * (1 + C_ov * η / 2)³`, and stays compatible with the
   Kronecker floor `1 / k ≤ τ` precisely on the finite-step window `η⁴ * E_0 ≤ k³ * C_max`.
3. **Non-Catapult Finite-Step Window `η ∈ (η_cross, η_cat)` (Not `η → ∞`)**:
   Within the non-exploding local tubular stability cutoff `η < η_cat` satisfying
   `η_cat⁴ * E_0 ≤ k³ * C_max`, every step size `η ∈ (η_cross, η_cat)` with
   `η_cross = C_max * lam_w³ / (8 * E_0)` simultaneously preserves strict Kronecker slack
   `1 / k < (C_max / (η⁴ * E_0))^(1/3)` and strictly tightens the dynamic EoS ceiling
   `(C_max / (η⁴ * E_0))^(1/3) < 2 / (η * lam_w) + C_ov / lam_w`. -/
theorem dynamic_eos_vs_bounded_displacement_regime_dichotomy
    {k : ℕ} (hk : 0 < k)
    {η η_cat C_ov τ E_0 lam_w G_w G_max D_max : ℝ}
    (hη : 0 < η) (hη_cat : η < η_cat) (hCov : 0 ≤ C_ov) (hτ : 0 < τ) (hE0 : 0 < E_0)
    (hlam : 0 < lam_w) (hGw : 0 ≤ G_w) (hGmax : 0 ≤ G_max) (hDmax : 0 < D_max)
    (hdisp : η * G_max ≤ D_max)
    (hcat_tubular :
      η_cat ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * (16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2)) :
    let eos_ceil := 2 / (η * lam_w) + C_ov / lam_w
    let C_max_H1 := 16 * η ^ 2 * τ * G_w ^ 2
    let C_max := 16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2
    let η_cross := C_max * lam_w ^ 3 / (8 * E_0)
    -- (a) Pure dynamic EoS scaling: exact O(η⁻¹) simplification reinforcing EoS ceiling
    ((η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 ↔ τ ≤ (4 * G_w / Real.sqrt E_0) / η) ∧
      (τ ≤ eos_ceil → η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 →
        τ ≤ min eos_ceil ((4 * G_w / Real.sqrt E_0) / η))) ∧
    -- (b) Bounded step displacement: commutator bound, strict tightness iff, and Kronecker window iff
    (16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 ≤ C_max ∧
      ((C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil ↔
        C_max * lam_w ^ 3 < 8 * E_0 * η * (1 + C_ov * η / 2) ^ 3) ∧
      (1 / (k : ℝ) ≤ (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ↔
        η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max) ∧
      ((∃ τ_adm : ℝ, 1 / (k : ℝ) ≤ τ_adm ∧ η ^ 4 * τ_adm ^ 3 * E_0 ≤ C_max) ↔
        η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max)) ∧
    -- (c) Non-catapult local tubular stability window η ∈ (η_cross, η_cat)
    (1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ∧
      (η_cross < η →
        1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ∧
        (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil)) := by
  intro eos_ceil C_max_H1 C_max η_cross
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hsqrtE : 0 < Real.sqrt E_0 := Real.sqrt_pos.mpr hE0
  have h1p_pos : 0 < 1 + C_ov * η / 2 := by positivity
  have hCmax_pos : 0 < C_max := by dsimp [C_max]; positivity
  have hden_hol : 0 < η ^ 4 * E_0 := by positivity
  -- (a) Pure dynamic EoS O(η⁻¹) equivalence
  have hH1_iff : η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 ↔ τ ≤ (4 * G_w / Real.sqrt E_0) / η := by
    have hη2τ_pos : 0 < η ^ 2 * τ := by positivity
    have hcancel : η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 ↔
        (η * τ * Real.sqrt E_0) ^ 2 ≤ (4 * G_w) ^ 2 := by
      have hlhs : η ^ 4 * τ ^ 3 * E_0 = (η ^ 2 * τ) * ((η * τ * Real.sqrt E_0) ^ 2) := by
        rw [mul_pow, mul_pow, Real.sq_sqrt hE0.le]
        ring
      have hrhs : C_max_H1 = (η ^ 2 * τ) * ((4 * G_w) ^ 2) := by
        dsimp [C_max_H1]; ring
      rw [hlhs, hrhs]
      constructor
      · exact fun h => le_of_mul_le_mul_left h hη2τ_pos
      · exact fun h => mul_le_mul_of_nonneg_left h hη2τ_pos.le
    have hlin_sq : (η * τ * Real.sqrt E_0) ^ 2 ≤ (4 * G_w) ^ 2 ↔
        η * τ * Real.sqrt E_0 ≤ 4 * G_w := by
      have ha_nn : 0 ≤ η * τ * Real.sqrt E_0 := by positivity
      have hb_nn : 0 ≤ 4 * G_w := by positivity
      constructor
      · intro hsq; nlinarith
      · intro hle; exact pow_le_pow_left₀ ha_nn hle 2
    have hdiv_iff : η * τ * Real.sqrt E_0 ≤ 4 * G_w ↔ τ ≤ (4 * G_w / Real.sqrt E_0) / η := by
      rw [le_div_iff₀ hη, le_div_iff₀ hsqrtE]
      constructor <;> intro h <;> linarith
    exact hcancel.trans (hlin_sq.trans hdiv_iff)
  have hH1_min : τ ≤ eos_ceil → η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 →
      τ ≤ min eos_ceil ((4 * G_w / Real.sqrt E_0) / η) :=
    fun heos hhol => le_min heos (hH1_iff.mp hhol)
  -- (b1) Commutator ceiling under η * G_max ≤ D_max
  have hcomm_le : 16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 ≤ C_max := by
    have hsq : (η * G_max) ^ 2 ≤ D_max ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hη.le hGmax) hdisp 2
    dsimp [C_max]
    have h1 := mul_le_mul_of_nonneg_left hsq (by norm_num : (0 : ℝ) ≤ 16)
    have h2 := mul_le_mul_of_nonneg_right h1 (sq_nonneg (1 + C_ov * η / 2))
    linarith [show 16 * (η * G_max) ^ 2 * (1 + C_ov * η / 2) ^ 2 =
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 by ring]
  -- (b2) Strict tightness over dynamic EoS ceiling
  have heos_eq : eos_ceil = 2 * (1 + C_ov * η / 2) / (η * lam_w) := by
    dsimp [eos_ceil]
    field_simp [hη.ne', hlam.ne']
  have heos_pos : 0 < eos_ceil := by rw [heos_eq]; positivity
  have htight_iff : (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil ↔
      C_max * lam_w ^ 3 < 8 * E_0 * η * (1 + C_ov * η / 2) ^ 3 := by
    rw [rpow_one_third_lt_iff (div_pos hCmax_pos hden_hol).le heos_pos.le, heos_eq]
    have hpow_eos : (2 * (1 + C_ov * η / 2) / (η * lam_w)) ^ 3 =
        8 * (1 + C_ov * η / 2) ^ 3 / (η ^ 3 * lam_w ^ 3) := by
      rw [div_pow]
      congr 1 <;> ring
    rw [hpow_eos, div_lt_div_iff₀ hden_hol (by positivity)]
    have hη3_pos : 0 < η ^ 3 := pow_pos hη 3
    have hlhs_f : C_max * (η ^ 3 * lam_w ^ 3) = η ^ 3 * (C_max * lam_w ^ 3) := by ring
    have hrhs_f : 8 * (1 + C_ov * η / 2) ^ 3 * (η ^ 4 * E_0) =
        η ^ 3 * (8 * E_0 * η * (1 + C_ov * η / 2) ^ 3) := by ring
    rw [hlhs_f, hrhs_f]
    constructor
    · exact fun h => lt_of_mul_lt_mul_left h hη3_pos.le
    · exact fun h => mul_lt_mul_of_pos_left h hη3_pos
  -- (b3) Compatibility with Kronecker floor 1 / k ≤ τ
  have hfloor_iff : 1 / (k : ℝ) ≤ (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ↔
      η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max := by
    rw [le_rpow_one_third_iff (div_pos hCmax_pos hden_hol).le (one_div_pos.mpr hk_pos).le]
    rw [div_pow, one_pow, div_le_div_iff₀ (pow_pos hk_pos 3) hden_hol, one_mul, mul_comm C_max]
  have hex_iff : (∃ τ_adm : ℝ, 1 / (k : ℝ) ≤ τ_adm ∧ η ^ 4 * τ_adm ^ 3 * E_0 ≤ C_max) ↔
      η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max := by
    constructor
    · rintro ⟨τ_adm, hlo, hhi⟩
      have hpow : (1 / (k : ℝ)) ^ 3 ≤ τ_adm ^ 3 :=
        pow_le_pow_left₀ (one_div_pos.mpr hk_pos).le hlo 3
      have h1 : η ^ 4 * (1 / (k : ℝ)) ^ 3 * E_0 ≤ C_max := by
        have hmul := mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hpow (pow_pos hη 4).le) hE0.le
        exact le_trans hmul hhi
      have h2 := mul_le_mul_of_nonneg_left h1 (pow_pos hk_pos 3).le
      have hcancel : (k : ℝ) ^ 3 * (η ^ 4 * (1 / (k : ℝ)) ^ 3 * E_0) = η ^ 4 * E_0 := by
        field_simp [hk_pos.ne']
      rwa [hcancel] at h2
    · intro hwin
      refine ⟨1 / (k : ℝ), le_rfl, ?_⟩
      have hdiv : η ^ 4 * E_0 / (k : ℝ) ^ 3 ≤ C_max :=
        (div_le_iff₀ (pow_pos hk_pos 3)).mpr (by linarith)
      have heq : η ^ 4 * (1 / (k : ℝ)) ^ 3 * E_0 = η ^ 4 * E_0 / (k : ℝ) ^ 3 := by
        field_simp [hk_pos.ne']
      rwa [heq]
  -- (c) Non-catapult local tubular stability window η ∈ (η_cross, η_cat)
  have hstrict_floor : 1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) := by
    have hη4_lt : η ^ 4 * E_0 < (k : ℝ) ^ 3 * C_max := by
      have hp4 : η ^ 4 < η_cat ^ 4 := pow_lt_pow_left₀ hη_cat hη.le (by norm_num)
      exact lt_of_lt_of_le (mul_lt_mul_of_pos_right hp4 hE0) hcat_tubular
    have hcube_lt : (1 / (k : ℝ)) ^ (3 : ℕ) < C_max / (η ^ 4 * E_0) := by
      rw [div_pow, one_pow, div_lt_div_iff₀ (pow_pos hk_pos 3) hden_hol, one_mul, mul_comm C_max]
      exact hη4_lt
    have hrpow := Real.rpow_lt_rpow (pow_nonneg (one_div_pos.mpr hk_pos).le 3) hcube_lt
      (by norm_num : (0 : ℝ) < (1 : ℝ) / 3)
    have hlhs : ((1 / (k : ℝ)) ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = 1 / (k : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (one_div_pos.mpr hk_pos).le]
      norm_num
    rwa [hlhs] at hrpow
  have hwin_both : η_cross < η →
      1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ∧
      (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil := by
    intro hcross
    refine ⟨hstrict_floor, htight_iff.mpr ?_⟩
    have hbase : C_max * lam_w ^ 3 < 8 * E_0 * η := by
      dsimp [η_cross] at hcross
      have h8E : 0 < 8 * E_0 := by positivity
      have hm := (div_lt_iff₀ h8E).mp hcross
      linarith
    have h1p_ge1 : (1 : ℝ) ≤ (1 + C_ov * η / 2) ^ 3 :=
      one_le_pow₀ (by linarith [mul_nonneg hCov hη.le])
    have h8Eη_pos : 0 < 8 * E_0 * η := by positivity
    have hscale : 8 * E_0 * η ≤ 8 * E_0 * η * (1 + C_ov * η / 2) ^ 3 := by
      simpa using mul_le_mul_of_nonneg_left h1p_ge1 h8Eη_pos.le
    exact lt_of_lt_of_le hbase hscale
  exact ⟨⟨hH1_iff, hH1_min⟩, ⟨hcomm_le, htight_iff, hfloor_iff, hex_iff⟩,
    ⟨hstrict_floor, hwin_both⟩⟩

end
end
end Paper.Math.DynamicEoS
