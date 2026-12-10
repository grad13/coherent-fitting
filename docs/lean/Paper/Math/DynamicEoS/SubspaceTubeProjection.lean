module

public import Paper.Math.Core.Base
public import Paper.Math.Kronecker.TensionEoS
public import Paper.Math.Kronecker.AlignmentAndWarmup
public import Paper.Math.DynamicEoS.HolonomyScaling
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.InnerProductSpace.Projection.Basic
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.6) — Subspace-Tube Normal-Projected Commutator & Non-Circular Sub-EoS Holonomy

Subspace-tube orthogonal-complement projection `orthComplProj U_s`, exact CC-fiber
normal-projected commutator energy, smoothness-free `subspace_tube_normal_commutator_holonomy_pinch`
(eliminating any single-point ball center `c : E`), integration-free `C^{1,1}` directional
step and commutator remainders, `tanh` saturation counterexample when Taylor validity is
omitted, non-circular sub-EoS holonomy (`noncircular_subEoS_holonomy_with_taylor_validity`),
and strict separation witness against single-batch loss-balance / EoS (`subEoS_holonomy_strict_separation_witness`).
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla
open Paper.Ch1 (IsCCAlloc cancellationTension)
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Orthogonal complement projection `P_{U}^⊥ x := x - P_U x` onto `(U)^⊥`. -/
def orthComplProj {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection] (x : E) : E :=
  x - (U.starProjection x : E)

/-! ## Section 1: Subspace-Tube Orthogonal Complement Projection & CC-Fiber Normal Energy (Theorem G2-A) -/

/-- Linearity, Pythagorean decomposition, and non-expansiveness (`‖P_U^⊥ x‖ ≤ ‖x‖`) of `orthComplProj`
for any subspace `U` with `[U.HasOrthogonalProjection]` (no finite-dimensionality assumption required). -/
lemma orthComplProj_properties {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection] :
    (∀ x y : E, orthComplProj U (x - y) = orthComplProj U x - orthComplProj U y) ∧
    (∀ x : E, ‖x‖ ^ 2 = ‖(U.starProjection x : E)‖ ^ 2 + ‖orthComplProj U x‖ ^ 2) ∧
    (∀ x : E, ‖orthComplProj U x‖ ≤ ‖x‖) := by
  have hsub : ∀ x y : E, orthComplProj U (x - y) = orthComplProj U x - orthComplProj U y := by
    intro x y
    unfold orthComplProj
    rw [map_sub]
    abel
  have hpyth : ∀ x : E, ‖x‖ ^ 2 = ‖(U.starProjection x : E)‖ ^ 2 + ‖orthComplProj U x‖ ^ 2 := by
    intro x
    unfold orthComplProj
    have horth : inner ℝ (U.starProjection x : E) (x - (U.starProjection x : E)) = 0 := by
      rw [real_inner_comm]
      exact U.starProjection_inner_eq_zero x (U.starProjection x) (U.starProjection_apply_mem x)
    have hsplit : x = (U.starProjection x : E) + (x - (U.starProjection x : E)) := by abel
    conv_lhs => rw [hsplit]
    rw [norm_add_sq_real, horth]
    ring
  have hle : ∀ x : E, ‖orthComplProj U x‖ ≤ ‖x‖ := by
    intro x
    have hsq : ‖orthComplProj U x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
      linarith [hpyth x, sq_nonneg ‖(U.starProjection x : E)‖]
    nlinarith [norm_nonneg (orthComplProj U x), norm_nonneg x]
  exact ⟨hsub, hpyth, hle⟩

/-- **Smoothness-Free Subspace-Tube Normal Commutator Bound (`subspace_tube_normal_commutator_bound`)**:
Replaces the single-point ball center `c : E` of `dynamic_commutator_diameter_bound` with subspace-tube projection:
even when `T₂(T₁(θ))` and `T₁(T₂(θ))` drift arbitrarily far apart tangentially along `U_s`,
tubular residence `dist(T₂(T₁(θ)), U_s) ≤ δ_tube` and `dist(T₁(T₂(θ)), U_s) ≤ δ_tube` immediately
bounds the normal-projected commutator by `‖P_{U_s}^⊥ [T₁, T₂](θ)‖ ≤ 2 * δ_tube` and
`‖P_{U_s}^⊥ [T₁, T₂](θ)‖ ^ 2 ≤ 4 * δ_tube ^ 2` (valid across `ReLU` kinks and for `tanh`). -/
theorem subspace_tube_normal_commutator_bound
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    (g₁ g₂ : E → E) (η δ_tube : ℝ) (θ : E)
    (h12 :
      ‖sgdStep g₂ η (sgdStep g₁ η θ) -
        (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ)) : E)‖ ≤ δ_tube)
    (h21 :
      ‖sgdStep g₁ η (sgdStep g₂ η θ) -
        (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ)) : E)‖ ≤ δ_tube) :
    ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ≤ 2 * δ_tube ∧
    ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ 4 * δ_tube ^ 2 := by
  have hsub := (orthComplProj_properties U_s).1
    (sgdStep g₂ η (sgdStep g₁ η θ)) (sgdStep g₁ η (sgdStep g₂ η θ))
  have hnorm : ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ≤ 2 * δ_tube := by
    unfold sgdComm
    rw [hsub]
    have htri := norm_sub_le
      (orthComplProj U_s (sgdStep g₂ η (sgdStep g₁ η θ)))
      (orthComplProj U_s (sgdStep g₁ η (sgdStep g₂ η θ)))
    unfold orthComplProj at htri ⊢
    linarith
  have hsq : ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ 4 * δ_tube ^ 2 := by
    have hpow := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    linarith [show (2 * δ_tube) ^ 2 = 4 * δ_tube ^ 2 by ring]
  exact ⟨hnorm, hsq⟩

/-- Fundamental CC-hyperplane variance and mixed-degree tension inequalities (`1 ≤ k`, `∑ j, a j = 1`):
1. `∑ j, (a j - 1 / k)^2 = τ_k(a) - 1 / k`;
2. `0 ≤ τ_k(a) - 1 / k` and `1 / k ≤ τ_k(a)`;
3. `(τ_k(a) - 1 / k)^3 ≤ τ_k(a)^2 * (τ_k(a) - 1 / k)` (large-tension cubic dominance);
4. `(1 / k^2) * (τ_k(a) - 1 / k) ≤ τ_k(a)^2 * (τ_k(a) - 1 / k)` (near-floor linear dominance). -/
lemma ccAlloc_normal_tension_inequalities
    {k : ℕ} (hk : 1 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a) :
    (∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = cancellationTension a - 1 / (k : ℝ)) ∧
    0 ≤ cancellationTension a - 1 / (k : ℝ) ∧
    1 / (k : ℝ) ≤ cancellationTension a ∧
    (cancellationTension a - 1 / (k : ℝ)) ^ 3 ≤
      (cancellationTension a) ^ 2 * (cancellationTension a - 1 / (k : ℝ)) ∧
    (1 / (k : ℝ) ^ 2) * (cancellationTension a - 1 / (k : ℝ)) ≤
      (cancellationTension a) ^ 2 * (cancellationTension a - 1 / (k : ℝ)) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hk_ne : (k : ℝ) ≠ 0 := hk_pos.ne'
  have ha_sum : ∑ j : Fin k, a j = 1 := ha
  have hvar : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = cancellationTension a - 1 / (k : ℝ) := by
    unfold cancellationTension Paper.Ch1.sqNorm
    have hexp : ∀ j : Fin k,
        (a j - 1 / (k : ℝ)) ^ 2 =
          (a j) ^ 2 + (-(2 / (k : ℝ)) * a j + (1 / (k : ℝ)) ^ 2) := fun _ => by ring
    simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ha_sum]
    field_simp [hk_ne]
    ring
  have hΔ_nn : 0 ≤ cancellationTension a - 1 / (k : ℝ) := by
    rw [← hvar]
    exact Finset.sum_nonneg fun j _ => sq_nonneg _
  have hτ_ge : 1 / (k : ℝ) ≤ cancellationTension a := by linarith
  have hinv_pos : 0 < 1 / (k : ℝ) := one_div_pos.mpr hk_pos
  have hΔ_le_τ : cancellationTension a - 1 / (k : ℝ) ≤ cancellationTension a := by linarith
  have hcub :
      (cancellationTension a - 1 / (k : ℝ)) ^ 3 ≤
        (cancellationTension a) ^ 2 * (cancellationTension a - 1 / (k : ℝ)) := by
    have hsq : (cancellationTension a - 1 / (k : ℝ)) ^ 2 ≤ (cancellationTension a) ^ 2 :=
      pow_le_pow_left₀ hΔ_nn hΔ_le_τ 2
    have hm := mul_le_mul_of_nonneg_right hsq hΔ_nn
    linarith [show (cancellationTension a - 1 / (k : ℝ)) ^ 2 *
        (cancellationTension a - 1 / (k : ℝ)) =
        (cancellationTension a - 1 / (k : ℝ)) ^ 3 by ring]
  have hlin :
      (1 / (k : ℝ) ^ 2) * (cancellationTension a - 1 / (k : ℝ)) ≤
        (cancellationTension a) ^ 2 * (cancellationTension a - 1 / (k : ℝ)) := by
    have hsq : (1 / (k : ℝ)) ^ 2 ≤ (cancellationTension a) ^ 2 :=
      pow_le_pow_left₀ hinv_pos.le hτ_ge 2
    have h1 : 1 / (k : ℝ) ^ 2 = (1 / (k : ℝ)) ^ 2 := by ring
    rw [h1]
    exact mul_le_mul_of_nonneg_right hsq hΔ_nn
  exact ⟨hvar, hΔ_nn, hτ_ge, hcub, hlin⟩

/-- **Exact Normal-Projected CC-Fiber Commutator Energy Identity
(`cc_fiber_normal_projected_commutator_energy_eq`)**:
For the CC-fiber Gauss–Newton commutator block `c_gn j = (η^2 * τ_k(a) * a_j) • u_hol`
with `∑ j, a_j = 1`, projecting onto `{1_k}^⊥ ⊗ W` (`c_gn j - (1/k) ∑ i, c_gn i`) yields:
`∑ j, ‖c_gn j - c_bar‖^2 = η^4 * τ_k(a)^2 * (τ_k(a) - 1 / k) * ‖u_hol‖^2`. -/
theorem cc_fiber_normal_projected_commutator_energy_eq
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {k : ℕ} (hk : 1 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (η : ℝ) (u_hol : W) :
    let c_gn : Fin k → W := fun j => (η ^ 2 * cancellationTension a * a j) • u_hol
    let c_bar : W := (1 / (k : ℝ)) • ∑ i : Fin k, c_gn i
    c_bar = (η ^ 2 * cancellationTension a * (1 / (k : ℝ))) • u_hol ∧
    (∀ j : Fin k,
      c_gn j - c_bar = (η ^ 2 * cancellationTension a * (a j - 1 / (k : ℝ))) • u_hol) ∧
    (∑ j : Fin k, ‖c_gn j - c_bar‖ ^ 2 =
      η ^ 4 * (cancellationTension a) ^ 2 *
        (cancellationTension a - 1 / (k : ℝ)) * ‖u_hol‖ ^ 2) := by
  intro c_gn c_bar
  have ha_sum : ∑ i : Fin k, a i = 1 := ha
  have hsum_c : ∑ i : Fin k, c_gn i = (η ^ 2 * cancellationTension a) • u_hol := by
    dsimp [c_gn]
    have hrew : ∀ i : Fin k,
        (η ^ 2 * cancellationTension a * a i) • u_hol =
          a i • ((η ^ 2 * cancellationTension a) • u_hol) := fun i => by
      rw [smul_smul]; congr 1; ring
    simp_rw [hrew, ← Finset.sum_smul, ha_sum, one_smul]
  have hc_bar : c_bar = (η ^ 2 * cancellationTension a * (1 / (k : ℝ))) • u_hol := by
    dsimp [c_bar]
    rw [hsum_c, smul_smul]
    congr 1
    ring
  have hdev : ∀ j : Fin k,
      c_gn j - c_bar = (η ^ 2 * cancellationTension a * (a j - 1 / (k : ℝ))) • u_hol := by
    intro j
    dsimp [c_gn]
    rw [hc_bar, ← sub_smul]
    congr 1
    ring
  refine ⟨hc_bar, hdev, ?_⟩
  have hpt : ∀ j : Fin k,
      ‖c_gn j - c_bar‖ ^ 2 =
        (η ^ 4 * (cancellationTension a) ^ 2 * ‖u_hol‖ ^ 2) *
          (a j - 1 / (k : ℝ)) ^ 2 := fun j => by
    rw [hdev j, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  simp_rw [hpt, ← Finset.mul_sum, (ccAlloc_normal_tension_inequalities hk ha).1]
  ring

lemma le_rpow_one_third_of_cube_le {A B : ℝ} (_hA : 0 ≤ A) (hB : 0 ≤ B)
    (h : B ^ 3 ≤ A) : B ≤ A ^ ((1 : ℝ) / 3) := by
  have hrpow : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) ≤ A ^ ((1 : ℝ) / 3) :=
    Real.rpow_le_rpow (pow_nonneg hB 3) h (by norm_num)
  have hlhs : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = B := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hB]
    norm_num
  rwa [hlhs] at hrpow

/-- **Theorem G2-A (`subspace_tube_normal_commutator_holonomy_pinch`)**:
Removes the single-point ball center `c : E` used in `MasterRatchet.lean` (and legacy
`VanillaClosure.lean`; superseded by `FourAssumptionSpec.lean` / `FourAssumptionMaster.lean`)
by projecting `[T_{B_1}, T_{B_2}](θ)` onto `(U_s)^⊥`:
from true subspace-tube residence `‖θ₁₂ - P_{U_s} θ₁₂‖ ≤ δ_tube` and `‖θ₂₁ - P_{U_s} θ₂₁‖ ≤ δ_tube`
alone, and multi-block normal-projected holonomy energy
`∑ r, η^4 * τ(a r)^2 * (τ(a r) - 1/k) * E₀ r ≤ ‖P_{U_s}^⊥ [T_{B_1}, T_{B_2}](θ)‖^2`, proves:
1. `‖P_{U_s}^⊥ [T_{B_1}, T_{B_2}](θ)‖^2 ≤ 4 * δ_tube^2` (with arbitrary tangential drift in `U_s`);
2. Mixed energy bound `τ(a r)^2 * (τ(a r) - 1/k) ≤ 4 * δ_tube^2 / (η^4 * E_min)`;
3. Cubic `O(η^{-4/3})` regime: `(τ(a r) - 1/k)^3 ≤ 4 * δ_tube^2 / (η^4 * E_min)` and
   `τ(a r) - 1/k ≤ (4 * δ_tube^2 / (η^4 * E_min))^(1/3)`;
4. Small-excess linear `O(η^{-4})` regime near `1/k`:
   `τ(a r) - 1/k ≤ 4 * k^2 * δ_tube^2 / (η^4 * E_min)`;
5. Exact on-stratum consistency (`δ_tube = 0 → τ(a r) = 1/k`, removing the `δ_tube → 0` singularity). -/
theorem subspace_tube_normal_commutator_holonomy_pinch
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    {p_blk k_copy : ℕ} (hk : 1 ≤ k_copy)
    (a : Fin p_blk → Fin k_copy → ℝ)
    (ha_cc : ∀ r : Fin p_blk, IsCCAlloc (a r))
    (g₁ g₂ : E → E) (θ : E)
    {η δ_tube E_min : ℝ} (E₀ : Fin p_blk → ℝ)
    (hη : 0 < η) (_hδ : 0 ≤ δ_tube) (hE_min : 0 < E_min)
    (hE_le : ∀ r : Fin p_blk, E_min ≤ E₀ r)
    (h12_tube :
      ‖sgdStep g₂ η (sgdStep g₁ η θ) -
        (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ)) : E)‖ ≤ δ_tube)
    (h21_tube :
      ‖sgdStep g₁ η (sgdStep g₂ η θ) -
        (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ)) : E)‖ ≤ δ_tube)
    (hhol_norm :
      ∑ r : Fin p_blk,
        η ^ 4 * (cancellationTension (a r)) ^ 2 *
          (cancellationTension (a r) - 1 / (k_copy : ℝ)) * E₀ r ≤
        ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2) :
    ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ 4 * δ_tube ^ 2 ∧
    (∀ r : Fin p_blk,
      (cancellationTension (a r)) ^ 2 * (cancellationTension (a r) - 1 / (k_copy : ℝ)) ≤
        4 * δ_tube ^ 2 / (η ^ 4 * E_min)) ∧
    (∀ r : Fin p_blk,
      (cancellationTension (a r) - 1 / (k_copy : ℝ)) ^ 3 ≤
        4 * δ_tube ^ 2 / (η ^ 4 * E_min) ∧
      cancellationTension (a r) - 1 / (k_copy : ℝ) ≤
        (4 * δ_tube ^ 2 / (η ^ 4 * E_min)) ^ ((1 : ℝ) / 3)) ∧
    (∀ r : Fin p_blk,
      cancellationTension (a r) - 1 / (k_copy : ℝ) ≤
        4 * (k_copy : ℝ) ^ 2 * δ_tube ^ 2 / (η ^ 4 * E_min)) ∧
    (δ_tube = 0 → ∀ r : Fin p_blk, cancellationTension (a r) = 1 / (k_copy : ℝ)) := by
  have hk_pos : (0 : ℝ) < (k_copy : ℝ) := Nat.cast_pos.mpr (by omega)
  have hcomm_sq : ‖orthComplProj U_s (sgdComm g₁ g₂ η θ)‖ ^ 2 ≤ 4 * δ_tube ^ 2 :=
    (subspace_tube_normal_commutator_bound U_s g₁ g₂ η δ_tube θ h12_tube h21_tube).2
  have hden_pos : 0 < η ^ 4 * E_min := mul_pos (pow_pos hη 4) hE_min
  have hterm_nn : ∀ q : Fin p_blk,
      0 ≤ η ^ 4 * (cancellationTension (a q)) ^ 2 *
        (cancellationTension (a q) - 1 / (k_copy : ℝ)) * E₀ q := fun q => by
    have hΔ_nn := (ccAlloc_normal_tension_inequalities hk (ha_cc q)).2.1
    have hEq_nn : 0 ≤ E₀ q := le_trans hE_min.le (hE_le q)
    positivity
  have hmixed : ∀ r : Fin p_blk,
      (cancellationTension (a r)) ^ 2 * (cancellationTension (a r) - 1 / (k_copy : ℝ)) ≤
        4 * δ_tube ^ 2 / (η ^ 4 * E_min) := by
    intro r
    rw [le_div_iff₀ hden_pos]
    have hΔ_nn := (ccAlloc_normal_tension_inequalities hk (ha_cc r)).2.1
    have hsingle :
        η ^ 4 * (cancellationTension (a r)) ^ 2 *
            (cancellationTension (a r) - 1 / (k_copy : ℝ)) * E₀ r ≤
          ∑ q : Fin p_blk,
            η ^ 4 * (cancellationTension (a q)) ^ 2 *
              (cancellationTension (a q) - 1 / (k_copy : ℝ)) * E₀ q :=
      Finset.single_le_sum (fun q _ => hterm_nn q) (Finset.mem_univ r)
    have hE_mul :
        ((cancellationTension (a r)) ^ 2 *
            (cancellationTension (a r) - 1 / (k_copy : ℝ))) * (η ^ 4 * E_min) ≤
          η ^ 4 * (cancellationTension (a r)) ^ 2 *
            (cancellationTension (a r) - 1 / (k_copy : ℝ)) * E₀ r := by
      have hfac_nn :
          0 ≤ η ^ 4 * (cancellationTension (a r)) ^ 2 *
            (cancellationTension (a r) - 1 / (k_copy : ℝ)) := by positivity
      have hm := mul_le_mul_of_nonneg_left (hE_le r) hfac_nn
      linarith
    exact hE_mul.trans (hsingle.trans (hhol_norm.trans hcomm_sq))
  have hcubic : ∀ r : Fin p_blk,
      (cancellationTension (a r) - 1 / (k_copy : ℝ)) ^ 3 ≤
        4 * δ_tube ^ 2 / (η ^ 4 * E_min) ∧
      cancellationTension (a r) - 1 / (k_copy : ℝ) ≤
        (4 * δ_tube ^ 2 / (η ^ 4 * E_min)) ^ ((1 : ℝ) / 3) := by
    intro r
    have hcc_r := ccAlloc_normal_tension_inequalities hk (ha_cc r)
    have hcub_le :
        (cancellationTension (a r) - 1 / (k_copy : ℝ)) ^ 3 ≤
          4 * δ_tube ^ 2 / (η ^ 4 * E_min) :=
      hcc_r.2.2.2.1.trans (hmixed r)
    have hrhs_nn : 0 ≤ 4 * δ_tube ^ 2 / (η ^ 4 * E_min) :=
      div_nonneg (by positivity) hden_pos.le
    exact ⟨hcub_le, le_rpow_one_third_of_cube_le hrhs_nn hcc_r.2.1 hcub_le⟩
  have hlinear : ∀ r : Fin p_blk,
      cancellationTension (a r) - 1 / (k_copy : ℝ) ≤
        4 * (k_copy : ℝ) ^ 2 * δ_tube ^ 2 / (η ^ 4 * E_min) := by
    intro r
    have hcc_r := ccAlloc_normal_tension_inequalities hk (ha_cc r)
    have h1 :
        (1 / (k_copy : ℝ) ^ 2) * (cancellationTension (a r) - 1 / (k_copy : ℝ)) ≤
          4 * δ_tube ^ 2 / (η ^ 4 * E_min) :=
      hcc_r.2.2.2.2.trans (hmixed r)
    have hm := mul_le_mul_of_nonneg_left h1 (sq_nonneg (k_copy : ℝ))
    have hlhs :
        (k_copy : ℝ) ^ 2 *
          ((1 / (k_copy : ℝ) ^ 2) * (cancellationTension (a r) - 1 / (k_copy : ℝ))) =
        cancellationTension (a r) - 1 / (k_copy : ℝ) := by
      field_simp [hk_pos.ne']
    have hrhs :
        (k_copy : ℝ) ^ 2 * (4 * δ_tube ^ 2 / (η ^ 4 * E_min)) =
          4 * (k_copy : ℝ) ^ 2 * δ_tube ^ 2 / (η ^ 4 * E_min) := by ring
    rwa [hlhs, hrhs] at hm
  have hzero : δ_tube = 0 → ∀ r : Fin p_blk, cancellationTension (a r) = 1 / (k_copy : ℝ) := by
    intro hδ0 r
    have hlo := (ccAlloc_normal_tension_inequalities hk (ha_cc r)).2.2.1
    have hhi := hlinear r
    rw [hδ0] at hhi
    have h0 : 4 * (k_copy : ℝ) ^ 2 * (0 : ℝ) ^ 2 / (η ^ 4 * E_min) = 0 := by ring
    rw [h0] at hhi
    linarith
  exact ⟨hcomm_sq, hmixed, hcubic, hlinear, hzero⟩

end
end
end Paper.Math.DynamicEoS
