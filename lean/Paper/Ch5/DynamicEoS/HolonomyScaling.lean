module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Ch5.DynamicEoS.SubEoSAndSelfStabilization
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.2) — Dynamic Holonomy Bounds, `η`-Scaling Taxonomy, Theorem 5B.6, and Microscopic `C^3` Witness

Sections 3–6 of Bridge 5B: Gauss–Newton and exact SGD commutator bounds, 4-regime
`η`-scaling taxonomy, Theorem 5B.6 assembly, microscopic `C^3/C^4` `(H1)`, and `C^∞` witness.
-/

namespace Paper.Ch5Bridge5B

open Paper.Shared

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

/-! ## Section 4: Theorem 5B.6 — End-to-End Dynamic EoS & Holonomy Confinement from `t = 0` -/

/-- **Theorem 5B.6 (End-to-End Dynamic EoS Ceiling & Holonomy Confinement from `t = 0`)**:
Assembles Lemmas 5B.1–5B.5 into a single theorem starting from `t = 0`:
1. **Regime I**: For all `t ≤ T_env`, `r t ≤ r_EoS` and `S t ≤ 2 / η`.
2. **Regime II**: Every excursion above `2 / η + δ` returns within `K₁ + K₂` steps, and for
   all `t : ℕ`, `S t ≤ 2 / η + C_ov` where `C_ov = δ + (K₁ + 1) * η * γ_ps`.
3. **Dynamic Cancellation Tension**: On any step where `τ_k * lam_w ≤ S t`,
   `τ_k ≤ (2 / η + C_ov) / lam_w`.
4. **Dynamic Holonomy Pinch (H3 & H4)**: Under step-diameter bound `G_max = D_max / η` or
   tubular confinement `‖[T₁, T₂]‖ ≤ 2 * δ_tube`, the exact `O(η⁻⁴/³)` pinch holds and
   strictly beats EoS `O(η⁻¹)` for large `η`. -/
theorem theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0
    (L : ℕ) (η c_CE c_g R r₀ r_EoS δ γ_ps c₃ E_min E_sat lam_w E₀ D_max δ_tube : ℝ)
    (K₁ K₂ : ℕ) (r S E : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hδ : 0 < δ) (hγ : 0 ≤ γ_ps) (hc₃ : 0 < c₃)
    (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hμ : 0 < c₃ * E_sat - γ_ps)
    (hK₁ : E_sat ≤ (1 + η * δ) ^ K₁ * E_min)
    (hK₂ : ((K₁ : ℝ) + 1) * γ_ps ≤ (K₂ : ℝ) * (c₃ * E_sat - γ_ps))
    (hE_nn : ∀ t, 0 ≤ E t)
    (hH1 : ∀ t, S (t + 1) ≤ S t + η * γ_ps - η * c₃ * E t)
    (hH2 : ∀ t, S t ≤ 2 / η + δ → 2 / η + δ < S (t + 1) → E_min ≤ E (t + 1))
    (hH3 : ∀ t, 2 / η + δ < S t → E_min ≤ E t →
      min ((1 + η * δ) * E t) E_sat ≤ E (t + 1))
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max) :
    -- (1) Regime I: sub-EoS invariance for all t ≤ T_env
    (∀ t ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)),
      r t ≤ r_EoS ∧ S t ≤ 2 / η) ∧
    -- (2) Regime II: finite-time excursion return & uniform all-time dynamic EoS ceiling
    (∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
      ∃ k ≤ K₁ + K₂, 1 ≤ k ∧ S (t₀ + k) ≤ 2 / η + δ) ∧
    (∀ t, S t ≤ 2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps)) ∧
    -- (3) Dynamic cancellation tension ceiling
    (∀ t τ_k, τ_k * lam_w ≤ S t →
      τ_k ≤ (2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps)) / lam_w) ∧
    -- (4) Dynamic H3 & H4 holonomy O(η⁻⁴/³) pinch and H4 strict improvement over EoS
    (∀ τ_k, 0 < τ_k →
      (η ^ 4 * τ_k ^ 3 * E₀ ≤
        (2 * η ^ 2 * (2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps)) * (D_max / η)) ^ 2 →
        τ_k ^ 3 ≤ 16 * D_max ^ 2 * (1 + (δ + ((K₁ : ℝ) + 1) * η * γ_ps) * η / 2) ^ 2 /
          (η ^ 4 * E₀)) ∧
      (δ_tube ^ 2 * lam_w ^ 3 / (2 * E₀) < η →
        4 * δ_tube ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3)) := by
  have hRegI := regimeI_subEoS_invariance_up_to_T_env L η c_CE c_g R r₀ r_EoS r S
    hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
  have hS0 : S 0 ≤ 2 / η + δ := by
    have h0 := (hRegI 0 (Nat.zero_le _)).2
    linarith
  obtain ⟨hRet, hCeil⟩ := dynamic_eos_finite_return_and_uniform_ceiling
    S E η δ γ_ps c₃ E_min E_sat K₁ K₂ hη hδ hγ hc₃ hEmin hE_le hμ hK₁ hK₂
    hE_nn hS0 hH1 hH2 hH3
  have hCeil' : ∀ t, S t ≤ 2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps) := fun t => by
    linarith [hCeil t]
  refine ⟨hRegI, hRet, hCeil', ?_, ?_⟩
  · intro t τ_k htub
    exact dynamic_cancellation_tension_ceiling hlam (hCeil' t) htub
  · intro τ_k hτ
    have hCov_nn : 0 ≤ δ + ((K₁ : ℝ) + 1) * η * γ_ps := by positivity
    have htax := dynamic_holonomy_eta_scaling_taxonomy
      (η := η) (S_max := 2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps))
      (C_ov := δ + ((K₁ : ℝ) + 1) * η * γ_ps) (τ := τ_k) (E₀ := E₀) (lam_w := lam_w)
      (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := δ_tube)
      hη rfl hCov_nn hτ hE₀ hlam one_pos one_pos hDmax
    exact ⟨htax.2.2.2.1, htax.2.2.2.2.2⟩

/-! ## Section 5: Microscopic C^3/C^4 Derivation of `(H1)` and `r_EoS` Displacement Cancellation -/

/-- **Microscopic C^3/C^4 Damian–Nichani–Lee Taylor Step → `(H1)`**:
From the 3rd-order Taylor step expansion around the valley projection `θ̄ t = θ t - x t • u t`
with `E t = (x t)^2`, cancels the `Θ(η⁻¹)` kinetic `D^2 S(u, u)` term via
`|η * lam₁ t - 2| ≤ η * Δ_EoS`, absorbs any linear cubic asymmetry `|err_lin t| ≤ A_asym * √(E t)`
by Young's inequality, and derives `(H1)` with `O(1)` self-stabilization coefficient
`c₃ = c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2`. -/
theorem microscopic_c3_taylor_implies_hH1
    (S E lam₁ D2S_uu gradS_sq err_lin err_cub : ℕ → ℝ)
    (η γ_ps0 A_asym Δ_EoS L_S2 c₃_raw : ℝ)
    (hη : 0 < η) (hΔ : 0 ≤ Δ_EoS) (_hLS2 : 0 ≤ L_S2) (hc₃_raw : 0 < c₃_raw)
    (hE_nn : ∀ t, 0 ≤ E t)
    (hStep : ∀ t, S (t + 1) - S t ≤
      η * γ_ps0
      + η * err_lin t
      - η * (gradS_sq t / 2) * E t
      + η * (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t * E t
      + η * err_cub t)
    (hEoS_band : ∀ t, 0 ≤ lam₁ t ∧ lam₁ t ≤ 2 / η + Δ_EoS ∧ |η * lam₁ t - 2| ≤ η * Δ_EoS)
    (hD2S : ∀ t, |D2S_uu t| ≤ L_S2)
    (hLin : ∀ t, |err_lin t| ≤ A_asym * Real.sqrt (E t))
    (hCub : ∀ t, err_cub t ≤ (gradS_sq t / 2 - c₃_raw) * E t) :
    ∀ t, S (t + 1) ≤ S t + η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))
      - η * (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E t := by
  intro t
  have hEt := hE_nn t
  have hsq : (Real.sqrt (E t)) ^ 2 = E t := Real.sq_sqrt hEt
  have h2c : (0 : ℝ) < 2 * c₃_raw := by positivity
  have hYoung_mul : 2 * c₃_raw * (A_asym * Real.sqrt (E t)) ≤
      A_asym ^ 2 + c₃_raw ^ 2 * E t := by
    nlinarith [sq_nonneg (A_asym - c₃_raw * Real.sqrt (E t)), hsq]
  have hYoung : A_asym * Real.sqrt (E t) ≤
      A_asym ^ 2 / (2 * c₃_raw) + (c₃_raw / 2) * E t := by
    have hEq : A_asym ^ 2 / (2 * c₃_raw) + (c₃_raw / 2) * E t =
        (A_asym ^ 2 + c₃_raw ^ 2 * E t) / (2 * c₃_raw) := by
      field_simp
    rw [hEq, le_div_iff₀ h2c]
    linarith [hYoung_mul]
  have hlin_ub : err_lin t ≤ A_asym ^ 2 / (2 * c₃_raw) + (c₃_raw / 2) * E t :=
    le_trans (le_trans (le_abs_self _) (hLin t)) hYoung
  obtain ⟨hlam_nn, hlam_ub, hband⟩ := hEoS_band t
  have hD2S_abs : |(lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t| ≤
      Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 := by
    have h1 : |lam₁ t * (η * lam₁ t - 2) / 2| = lam₁ t * |η * lam₁ t - 2| / 2 := by
      rw [abs_div, abs_mul, abs_of_nonneg hlam_nn, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have h2 : lam₁ t * |η * lam₁ t - 2| / 2 ≤ (2 / η + Δ_EoS) * (η * Δ_EoS) / 2 := by
      have hmul : lam₁ t * |η * lam₁ t - 2| ≤ (2 / η + Δ_EoS) * (η * Δ_EoS) :=
        mul_le_mul hlam_ub hband (abs_nonneg _) (by positivity)
      linarith
    have h3 : (2 / η + Δ_EoS) * (η * Δ_EoS) / 2 = Δ_EoS * (1 + η * Δ_EoS / 2) := by
      field_simp
    rw [abs_mul, h1]
    calc (lam₁ t * |η * lam₁ t - 2| / 2) * |D2S_uu t|
        ≤ ((2 / η + Δ_EoS) * (η * Δ_EoS) / 2) * L_S2 :=
          mul_le_mul h2 (hD2S t) (abs_nonneg _) (by positivity)
      _ = Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 := by rw [h3]
  have hD2S_ub : (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t ≤
      Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 :=
    le_trans (le_abs_self _) hD2S_abs
  have hD2S_E : (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t * E t ≤
      Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 * E t :=
    mul_le_mul_of_nonneg_right hD2S_ub hEt
  have hst := hStep t
  have hcb := hCub t
  nlinarith

/-- **`r_EoS` Step-Displacement Cancellation**:
At the sub-EoS envelope radius `r_EoS` defined by `c_CE * (L + 1) * R^2 * r_EoS^(2 * L) = 2 / η`,
the factors `(L + 1)`, `R`, and `r_EoS^L` cancel identically in the squared full-network step
displacement, yielding `(η * √(L + 1) * c_g * R * r_EoS^L)^2 = 2 * η * c_g^2 / c_CE = O(η)`. -/
theorem tanh_rEoS_step_displacement_cancellation
    (L : ℕ) (η c_CE c_g R r_EoS : ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (_hcg : 0 < c_g) (_hR : 0 < R) (_hrEoS : 0 ≤ r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η) :
    (η * Real.sqrt ((L : ℝ) + 1) * c_g * R * r_EoS ^ L) ^ 2 =
      2 * η * c_g ^ 2 / c_CE := by
  have hL_nn : (0 : ℝ) ≤ (L : ℝ) + 1 := by positivity
  have hsqrt : Real.sqrt ((L : ℝ) + 1) ^ 2 = (L : ℝ) + 1 := Real.sq_sqrt hL_nn
  have hpow : (r_EoS ^ L) ^ 2 = r_EoS ^ (2 * L) := by
    rw [← pow_mul]; ring_nf
  have hmul : c_CE * (η * Real.sqrt ((L : ℝ) + 1) * c_g * R * r_EoS ^ L) ^ 2 =
      2 * η * c_g ^ 2 := by
    calc c_CE * (η * Real.sqrt ((L : ℝ) + 1) * c_g * R * r_EoS ^ L) ^ 2
        = η ^ 2 * c_g ^ 2 * (c_CE * Real.sqrt ((L : ℝ) + 1) ^ 2 * R ^ 2 * (r_EoS ^ L) ^ 2) := by
          ring
      _ = η ^ 2 * c_g ^ 2 * (c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L)) := by
          rw [hsqrt, hpow]
      _ = η ^ 2 * c_g ^ 2 * (2 / η) := by rw [hEoS_def]
      _ = 2 * η * c_g ^ 2 := by field_simp
  exact (eq_div_iff hcCE.ne').mpr (by linarith [hmul])

/-- **Theorem 5B.7 (Microscopic C^3/C^4 End-to-End Dynamic EoS & Holonomy from `t = 0`)**:
Plugs `microscopic_c3_taylor_implies_hH1` directly into
`theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0` so that `(H1)` is derived from the
microscopic `C^3`/`C^4` Taylor step rather than assumed directly. -/
theorem theorem_5B_7_microscopic_c3_dynamic_eos_holonomy
    (L : ℕ) (η c_CE c_g R r₀ r_EoS δ γ_ps0 A_asym Δ_EoS L_S2 c₃_raw
      E_min E_sat lam_w E₀ D_max δ_tube : ℝ)
    (K₁ K₂ : ℕ) (r S E lam₁ D2S_uu gradS_sq err_lin err_cub : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hδ : 0 < δ) (hγ₀ : 0 ≤ γ_ps0) (hΔ : 0 ≤ Δ_EoS) (hLS2 : 0 ≤ L_S2) (hc₃_raw : 0 < c₃_raw)
    (hc₃ : 0 < c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2)
    (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hμ : 0 < (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E_sat -
      (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))
    (hK₁ : E_sat ≤ (1 + η * δ) ^ K₁ * E_min)
    (hK₂ : ((K₁ : ℝ) + 1) * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)) ≤
      (K₂ : ℝ) * ((c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E_sat -
        (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))))
    (hE_nn : ∀ t, 0 ≤ E t)
    (hStep : ∀ t, S (t + 1) - S t ≤
      η * γ_ps0
      + η * err_lin t
      - η * (gradS_sq t / 2) * E t
      + η * (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t * E t
      + η * err_cub t)
    (hEoS_band : ∀ t, 0 ≤ lam₁ t ∧ lam₁ t ≤ 2 / η + Δ_EoS ∧ |η * lam₁ t - 2| ≤ η * Δ_EoS)
    (hD2S : ∀ t, |D2S_uu t| ≤ L_S2)
    (hLin : ∀ t, |err_lin t| ≤ A_asym * Real.sqrt (E t))
    (hCub : ∀ t, err_cub t ≤ (gradS_sq t / 2 - c₃_raw) * E t)
    (hH2 : ∀ t, S t ≤ 2 / η + δ → 2 / η + δ < S (t + 1) → E_min ≤ E (t + 1))
    (hH3 : ∀ t, 2 / η + δ < S t → E_min ≤ E t →
      min ((1 + η * δ) * E t) E_sat ≤ E (t + 1))
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max) :
    (∀ t ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)),
      r t ≤ r_EoS ∧ S t ≤ 2 / η) ∧
    (∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
      ∃ k ≤ K₁ + K₂, 1 ≤ k ∧ S (t₀ + k) ≤ 2 / η + δ) ∧
    (∀ t, S t ≤ 2 / η + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))) ∧
    (∀ t τ_k, τ_k * lam_w ≤ S t →
      τ_k ≤ (2 / η + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))) / lam_w) ∧
    (∀ τ_k, 0 < τ_k →
      (η ^ 4 * τ_k ^ 3 * E₀ ≤
        (2 * η ^ 2 * (2 / η + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))) *
          (D_max / η)) ^ 2 →
        τ_k ^ 3 ≤ 16 * D_max ^ 2 *
          (1 + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))) * η / 2) ^ 2 /
          (η ^ 4 * E₀)) ∧
      (δ_tube ^ 2 * lam_w ^ 3 / (2 * E₀) < η →
        4 * δ_tube ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3)) := by
  have hγ : 0 ≤ γ_ps0 + A_asym ^ 2 / (2 * c₃_raw) := by positivity
  have hH1 : ∀ t, S (t + 1) ≤ S t + η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)) -
      η * (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E t :=
    microscopic_c3_taylor_implies_hH1 S E lam₁ D2S_uu gradS_sq err_lin err_cub
      η γ_ps0 A_asym Δ_EoS L_S2 c₃_raw hη hΔ hLS2 hc₃_raw hE_nn
      hStep hEoS_band hD2S hLin hCub
  exact theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0
    L η c_CE c_g R r₀ r_EoS δ (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))
    (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) E_min E_sat lam_w E₀ D_max δ_tube
    K₁ K₂ r S E hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
    hδ hγ hc₃ hEmin hE_le hμ hK₁ hK₂ hE_nn hH1 hH2 hH3 hlam hE₀ hDmax

/-! ## Section 6: Fixed-Radius Sub-EoS Confinement & Exact `C^∞` Curvature-Attenuating Witness -/

/-- **Fixed-Radius Sub-EoS First-Principles Confinement** (`hH1`–`hH3` completely eliminated):
For any fixed radius `r_star > r₀` and any step size `0 < η ≤ 2 / (c_CE * (L + 1) * R^2 * r_star^(2L))`,
every step `t` up to physical horizon `t * η ≤ (r_star - r₀) / (c_g * R * r_star^L)` satisfies
`r t ≤ r_star`, `S t ≤ 2 / η` (`C_ov = 0`), and tubular holonomy `O(η⁻⁴/³)` pinching. -/
theorem subEoS_first_principles_confinement
    (L : ℕ) (η c_CE c_g R r₀ r_star δ_tube E₀ : ℝ) (r S : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_star)
    (hη_sub : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_star ^ (2 * L) ≤ 2 / η)
    (hinit : r 0 = r₀)
    (hstep : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hE₀ : 0 < E₀) :
    ∀ t : ℕ, (t : ℝ) * (η * c_g * R * r_star ^ L) ≤ r_star - r₀ →
      r t ≤ r_star ∧ S t ≤ 2 / η ∧
      (∀ τ_k : ℝ, η ^ 4 * τ_k ^ 3 * E₀ ≤ 4 * δ_tube ^ 2 →
        τ_k ^ 3 ≤ 4 * δ_tube ^ 2 / (η ^ 4 * E₀)) := by
  have hr_pos : 0 < r_star := lt_of_le_of_lt hr₀_nn hr₀_lt
  have hlin : ∀ t : ℕ, (t : ℝ) * (η * c_g * R * r_star ^ L) ≤ r_star - r₀ →
      r t ≤ r₀ + (t : ℝ) * (η * c_g * R * r_star ^ L) := by
    intro t
    induction t with
    | zero => intro _; simp [hinit]
    | succ t ih =>
      intro ht
      have hcast : ((t + 1 : ℕ) : ℝ) = (t : ℝ) + 1 := by push_cast; ring
      rw [hcast] at ht ⊢
      have ht_prev : (t : ℝ) * (η * c_g * R * r_star ^ L) ≤ r_star - r₀ := by
        have : 0 < η * c_g * R * r_star ^ L := by positivity
        nlinarith
      have hrt_le : r t ≤ r_star := by linarith [ih ht_prev]
      have hpow : (r t) ^ L ≤ r_star ^ L := pow_le_pow_left₀ (hstep t).1 hrt_le L
      have hmul : η * c_g * R * (r t) ^ L ≤ η * c_g * R * r_star ^ L :=
        mul_le_mul_of_nonneg_left hpow (by positivity)
      linarith [(hstep t).2, ih ht_prev]
  intro t ht
  have hrt_le : r t ≤ r_star := by linarith [hlin t ht]
  have hpow2L : (r t) ^ (2 * L) ≤ r_star ^ (2 * L) :=
    pow_le_pow_left₀ (hstep t).1 hrt_le (2 * L)
  have hS_le : S t ≤ 2 / η := by
    calc S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L) := hS_env t
      _ ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * r_star ^ (2 * L) :=
          mul_le_mul_of_nonneg_left hpow2L (by positivity)
      _ ≤ 2 / η := hη_sub
  refine ⟨hrt_le, hS_le, fun τ_k hhol => ?_⟩
  rw [le_div_iff₀ (by positivity : 0 < η ^ 4 * E₀)]
  linarith

/-- Elementary log lower bound `x / (1 + x) ≤ log (1 + x)` for `x ≥ 0`. -/
lemma real_log_one_add_ge_div {x : ℝ} (hx : 0 ≤ x) :
    x / (1 + x) ≤ Real.log (1 + x) := by
  have h1x : 0 < 1 + x := by linarith
  have hexp : 1 / (1 + x) ≤ Real.exp (-(x / (1 + x))) := by
    have h1 : 1 - x / (1 + x) = 1 / (1 + x) := by field_simp; ring
    linarith [Real.add_one_le_exp (-(x / (1 + x)))]
  have hexp_pos : Real.exp (x / (1 + x)) ≤ 1 + x := by
    have hmul := mul_le_mul_of_nonneg_left hexp (Real.exp_pos (x / (1 + x))).le
    have hcancel : Real.exp (x / (1 + x)) * Real.exp (-(x / (1 + x))) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    rw [hcancel] at hmul
    have h1x_ne : 1 + x ≠ 0 := h1x.ne'
    calc Real.exp (x / (1 + x))
        = Real.exp (x / (1 + x)) * (1 / (1 + x) * (1 + x)) := by field_simp
      _ = (Real.exp (x / (1 + x)) * (1 / (1 + x))) * (1 + x) := by ring
      _ ≤ 1 * (1 + x) := mul_le_mul_of_nonneg_right hmul h1x.le
      _ = 1 + x := one_mul _
  calc x / (1 + x) = Real.log (Real.exp (x / (1 + x))) := (Real.log_exp _).symm
    _ ≤ Real.log (1 + x) := Real.log_le_log (Real.exp_pos _) hexp_pos

/-- Exact `(H1)` curvature descent for the smooth attenuating-curvature `C^∞` witness
`S_{t+1} = S_t + η α_gps - η (‖α‖² / (2κ)) log(1 + κ E_t)` on the invariant tube `κ E_t ≤ ε₂`. -/
theorem smooth_eos_log_hH1
    {S_t S_next η α_gps α_norm_sq κ E_t ε₂ : ℝ}
    (hη : 0 < η) (hα_sq : 0 ≤ α_norm_sq) (hκ : 0 < κ) (hE_nn : 0 ≤ E_t)
    (hε₂_nn : 0 ≤ ε₂) (hE_ub : κ * E_t ≤ ε₂)
    (hS_eq : S_next = S_t + η * α_gps - η * (α_norm_sq / (2 * κ)) * Real.log (1 + κ * E_t)) :
    S_next ≤ S_t + η * max 0 α_gps - η * (α_norm_sq / (2 * (1 + ε₂))) * E_t := by
  have hlog : (κ * E_t) / (1 + κ * E_t) ≤ Real.log (1 + κ * E_t) :=
    real_log_one_add_ge_div (mul_nonneg hκ.le hE_nn)
  have h1kE : 0 < 1 + κ * E_t := by nlinarith
  have h1ε : 0 < 1 + ε₂ := by linarith
  have hfrac : E_t / (1 + ε₂) ≤ (κ * E_t) / (κ * (1 + κ * E_t)) := by
    have hdiv : E_t / (1 + ε₂) ≤ E_t / (1 + κ * E_t) :=
      div_le_div_of_nonneg_left hE_nn h1kE (by linarith)
    have heq : E_t / (1 + κ * E_t) = (κ * E_t) / (κ * (1 + κ * E_t)) := by
      field_simp [hκ.ne', h1kE.ne']
    linarith
  have hlog_div : E_t / (1 + ε₂) ≤ Real.log (1 + κ * E_t) / κ := by
    have h1 : (κ * E_t) / (1 + κ * E_t) / κ ≤ Real.log (1 + κ * E_t) / κ :=
      div_le_div_of_nonneg_right hlog hκ.le
    have h2 : (κ * E_t) / (1 + κ * E_t) / κ = (κ * E_t) / (κ * (1 + κ * E_t)) := by
      field_simp [hκ.ne', h1kE.ne']
    linarith
  have hcoef : η * (α_norm_sq / 2) * (E_t / (1 + ε₂)) ≤
      η * (α_norm_sq / (2 * κ)) * Real.log (1 + κ * E_t) := by
    have hmul := mul_le_mul_of_nonneg_left hlog_div (by positivity : 0 ≤ η * (α_norm_sq / 2))
    have heq : η * (α_norm_sq / 2) * (Real.log (1 + κ * E_t) / κ) =
        η * (α_norm_sq / (2 * κ)) * Real.log (1 + κ * E_t) := by ring
    linarith
  have hmax : α_gps ≤ max 0 α_gps := le_max_right 0 α_gps
  have hgps : η * α_gps ≤ η * max 0 α_gps := mul_le_mul_of_nonneg_left hmax hη.le
  have hrew : η * (α_norm_sq / (2 * (1 + ε₂))) * E_t =
      η * (α_norm_sq / 2) * (E_t / (1 + ε₂)) := by
    field_simp [h1ε.ne']
  linarith

/-- Non-catapult tube forward invariance + first-principles derivation of `(H3)`
for the smooth attenuating-curvature SGD update `u⁺ = u - η S u / (1 + κ u²)`
in dimensionless variable `x = κ u²`, `A = η S`, `ε₁ = η δ`, `ε₂ = η C_ov ≤ 2/5`. -/
theorem smooth_eos_tube_invariance_and_hH3
    {x A ε₁ ε₂ : ℝ}
    (hε₁_pos : 0 < ε₁) (hε_le : ε₁ ≤ ε₂) (hε₂_ub : ε₂ ≤ 2 / 5)
    (hx_nn : 0 ≤ x) (hx_ub : x ≤ ε₂) (hA_nn : 0 ≤ A) (hA_ub : A ≤ 2 + ε₂) :
    let x_next := x * (1 - A / (1 + x)) ^ 2
    (0 ≤ x_next ∧ x_next ≤ ε₂) ∧
    (2 + ε₁ ≤ A → min ((1 + ε₁ / 2) * x) (ε₁ / 4) ≤ x_next) := by
  intro x_next
  have h1x_pos : 0 < 1 + x := by linarith
  have h1x_sq_pos : 0 < (1 + x) ^ 2 := sq_pos_of_pos h1x_pos
  have hx_next_eq : x_next = x * (A - 1 - x) ^ 2 / (1 + x) ^ 2 := by
    dsimp [x_next]; field_simp [h1x_pos.ne']; ring
  have hinv : 0 ≤ x_next ∧ x_next ≤ ε₂ := by
    refine ⟨by dsimp [x_next]; positivity, ?_⟩
    rw [hx_next_eq, div_le_iff₀ h1x_sq_pos]
    by_cases hA_split : A ≤ 1 + x
    · have hsq : (A - 1 - x) ^ 2 ≤ (1 + x) ^ 2 := by nlinarith
      nlinarith
    · by_cases hx_half : ε₂ / 2 ≤ x
      · have hsq : (A - 1 - x) ^ 2 ≤ (1 + x) ^ 2 := by nlinarith
        nlinarith
      · have hsq : (A - 1 - x) ^ 2 ≤ 2 * (1 + x) ^ 2 := by nlinarith
        nlinarith
  refine ⟨hinv, fun hA_sup => ?_⟩
  rw [hx_next_eq, le_div_iff₀ h1x_sq_pos]
  have hnum_mono : (1 + ε₁ - x) ^ 2 ≤ (A - 1 - x) ^ 2 := by nlinarith
  have hx_mono : x * (1 + ε₁ - x) ^ 2 ≤ x * (A - 1 - x) ^ 2 :=
    mul_le_mul_of_nonneg_left hnum_mono hx_nn
  by_cases hx_sat : x ≤ ε₁ / 4
  · have hmin : min ((1 + ε₁ / 2) * x) (ε₁ / 4) ≤ (1 + ε₁ / 2) * x := min_le_left _ _
    have hpoly : (1 + ε₁ / 2) * (1 + x) ^ 2 ≤ (1 + ε₁ - x) ^ 2 := by
      have hgap : 0 < ε₁ * (8 + 4 * ε₁ - ε₁ ^ 2 / 2) := by nlinarith
      nlinarith
    have hmul := mul_le_mul_of_nonneg_left hpoly hx_nn
    nlinarith
  · have hmin : min ((1 + ε₁ / 2) * x) (ε₁ / 4) ≤ ε₁ / 4 := min_le_right _ _
    set u : ℝ := x - ε₁ / 4
    have hu_nn : 0 ≤ u := by dsimp [u]; linarith
    have hu_ub : u ≤ 2 / 5 := by dsimp [u]; linarith
    have hid : 16 * x * (1 + ε₁ - x) ^ 2 - 4 * ε₁ * (1 + x) ^ 2 =
        2 * ε₁ ^ 3 + 4 * ε₁ ^ 2 + u * ((4 + ε₁ - 4 * u) ^ 2 - 16 * ε₁ * u) := by
      dsimp [u]; ring
    have hquad_pos : 0 ≤ (4 + ε₁ - 4 * u) ^ 2 - 16 * ε₁ * u := by nlinarith
    have hprod_nn : 0 ≤ u * ((4 + ε₁ - 4 * u) ^ 2 - 16 * ε₁ * u) :=
      mul_nonneg hu_nn hquad_pos
    have hpoly_ge : 4 * ε₁ * (1 + x) ^ 2 ≤ 16 * x * (1 + ε₁ - x) ^ 2 := by
      have hpos_eps : 0 ≤ 2 * ε₁ ^ 3 + 4 * ε₁ ^ 2 := by positivity
      linarith
    have hdiv4 : (ε₁ / 4) * (1 + x) ^ 2 ≤ x * (1 + ε₁ - x) ^ 2 := by linarith
    exact le_trans (mul_le_mul_of_nonneg_right hmin h1x_sq_pos.le) (le_trans hdiv4 hx_mono)

end
end
end Paper.Ch5Bridge5B
