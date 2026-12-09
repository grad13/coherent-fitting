module

public import Paper.Shared
public import Paper.Ch1
public import Paper.Ch5.DynamicEoS.HolonomyScaling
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

namespace Paper.Ch5Bridge5B

open Paper.Shared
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
Eliminates the fake single-point ball center `c : E` of `dynamic_commutator_diameter_bound`:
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

private lemma le_rpow_one_third_of_cube_le {A B : ℝ} (_hA : 0 ≤ A) (hB : 0 ≤ B)
    (h : B ^ 3 ≤ A) : B ≤ A ^ ((1 : ℝ) / 3) := by
  have hrpow : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) ≤ A ^ ((1 : ℝ) / 3) :=
    Real.rpow_le_rpow (pow_nonneg hB 3) h (by norm_num)
  have hlhs : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = B := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hB]
    norm_num
  rwa [hlhs] at hrpow

/-- **Theorem G2-A (`subspace_tube_normal_commutator_holonomy_pinch`)**:
Completely eliminates the fake single-point ball center `c : E` in `MasterRatchet.lean` and
`VanillaClosure.lean` by projecting `[T_{B_1}, T_{B_2}](θ)` onto `(U_s)^⊥`:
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

/-! ## Section 2: Exact `C^{1,1}` Commutator Taylor Remainder, `tanh`/`ReLU` Saturation, and Non-Circular Sub-EoS Holonomy (Theorem G2-B) -/

/-- General integration-free Hilbert `C^{1,1}` directional line-segment Taylor remainder:
if `g : E → E` has Fréchet derivative `H` along `[θ, θ - v]` and `‖H x - H θ‖ ≤ L₃ * ‖x - θ‖`,
then `‖g (θ - v) - (g θ - H θ v)‖ ≤ (1 / 2) * L₃ * ‖v‖ ^ 2`. -/
lemma c11_directional_step_remainder
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g : E → E) (H : E → (E →L[ℝ] E)) (θ v : E) {L₃ : ℝ}
    (hL₃ : 0 ≤ L₃)
    (hg : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasFDerivAt g (H (θ - s • v)) (θ - s • v))
    (hLip : ∀ x : E, ‖H x - H θ‖ ≤ L₃ * ‖x - θ‖) :
    ‖g (θ - v) - (g θ - H θ v)‖ ≤ (1 / 2) * L₃ * ‖v‖ ^ 2 := by
  let E_err : E := g (θ - v) - (g θ - H θ v)
  change ‖E_err‖ ≤ (1 / 2) * L₃ * ‖v‖ ^ 2
  by_cases hE0 : ‖E_err‖ = 0
  · rw [hE0]; positivity
  · have hE_pos : 0 < ‖E_err‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hE0)
    let u : E := (‖E_err‖⁻¹) • E_err
    have hu_norm : ‖u‖ = 1 := by
      dsimp [u]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hE_pos), inv_mul_cancel₀ hE0]
    have hu_inner : inner ℝ u E_err = ‖E_err‖ := by
      dsimp [u]
      rw [real_inner_smul_left, real_inner_self_eq_norm_sq, sq, ← mul_assoc,
        inv_mul_cancel₀ hE0, one_mul]
    let γ : ℝ → E := fun s => θ - s • v
    let ψ : ℝ → E := fun s => g (γ s) - (g θ - s • H θ v)
    let φ : ℝ → ℝ := fun s => (1 / 2) * s ^ 2 * L₃ * ‖v‖ ^ 2 - inner ℝ u (ψ s)
    let φ' : ℝ → ℝ := fun s => s * L₃ * ‖v‖ ^ 2 + inner ℝ u ((H (γ s) - H θ) v)
    have hφ_deriv : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivAt φ (φ' s) s := by
      intro s hs
      have hγ : HasDerivAt γ (-v) s := by
        dsimp [γ]
        simpa using ((hasDerivAt_id s).smul_const v).const_sub θ
      have hgγ : HasDerivAt (fun t => g (γ t)) (H (γ s) (-v)) s :=
        (hg s hs).comp_hasDerivAt s hγ
      have hlin : HasDerivAt (fun t : ℝ => g θ - t • H θ v) (-(H θ v)) s := by
        simpa using ((hasDerivAt_id s).smul_const (H θ v)).const_sub (g θ)
      have hψ : HasDerivAt ψ (-((H (γ s) - H θ) v)) s := by
        refine (hgγ.sub hlin).congr_deriv ?_
        rw [map_neg, sub_apply]
        abel
      have hinn :
          HasDerivAt (fun t => inner ℝ u (ψ t)) (-inner ℝ u ((H (γ s) - H θ) v)) s := by
        refine (HasDerivAt.inner ℝ (hasDerivAt_const s u) hψ).congr_deriv ?_
        rw [inner_zero_left, add_zero, inner_neg_right]
      have hquad :
          HasDerivAt (fun t : ℝ => (1 / 2) * t ^ 2 * L₃ * ‖v‖ ^ 2)
            (s * L₃ * ‖v‖ ^ 2) s := by
        have hpow : HasDerivAt (fun t : ℝ => t ^ 2) (2 * s ^ (2 - 1)) s := hasDerivAt_pow 2 s
        exact (((hpow.const_mul ((1 : ℝ) / 2)).mul_const L₃).mul_const (‖v‖ ^ 2)).congr_deriv
          (by ring)
      exact (hquad.sub hinn).congr_deriv (by dsimp [φ']; ring)
    have hφ'_nn : ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ φ' s := by
      intro s hs
      have hdist : ‖γ s - θ‖ = s * ‖v‖ := by
        have hsub : γ s - θ = -(s • v) := by dsimp [γ]; abel
        rw [hsub, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg hs.1]
      have hop : ‖(H (γ s) - H θ) v‖ ≤ s * L₃ * ‖v‖ ^ 2 := by
        calc ‖(H (γ s) - H θ) v‖
            ≤ ‖H (γ s) - H θ‖ * ‖v‖ := ContinuousLinearMap.le_opNorm _ _
          _ ≤ (L₃ * ‖γ s - θ‖) * ‖v‖ :=
              mul_le_mul_of_nonneg_right (hLip (γ s)) (norm_nonneg _)
          _ = s * L₃ * ‖v‖ ^ 2 := by rw [hdist]; ring
      have hcs : |inner ℝ u ((H (γ s) - H θ) v)| ≤ s * L₃ * ‖v‖ ^ 2 := by
        calc |inner ℝ u ((H (γ s) - H θ) v)|
            ≤ ‖u‖ * ‖(H (γ s) - H θ) v‖ := abs_real_inner_le_norm _ _
          _ = ‖(H (γ s) - H θ) v‖ := by rw [hu_norm, one_mul]
          _ ≤ s * L₃ * ‖v‖ ^ 2 := hop
      have hneg := neg_abs_le (inner ℝ u ((H (γ s) - H θ) v))
      dsimp [φ']
      linarith
    have hdiff_all : DifferentiableOn ℝ φ (Set.Icc (0 : ℝ) 1) :=
      fun s hs => (hφ_deriv s hs).differentiableAt.differentiableWithinAt
    have hmono :=
      monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) 1) hdiff_all.continuousOn
        (hdiff_all.mono interior_subset)
        (fun s hs => by
          rw [(hφ_deriv s (interior_subset hs)).deriv]
          exact hφ'_nn s (interior_subset hs))
    have h01 : φ 0 ≤ φ 1 := hmono (by norm_num) (by norm_num) (by norm_num)
    have hφ0 : φ 0 = 0 := by simp [φ, ψ, γ]
    have hφ1 : φ 1 = (1 / 2) * L₃ * ‖v‖ ^ 2 - ‖E_err‖ := by
      have hψ1 : ψ 1 = E_err := by simp [ψ, γ, E_err]
      dsimp [φ]; rw [hψ1, hu_inner]; ring
    linarith

/-- **Exact `C^{1,1}` SGD Commutator Decomposition & Explicit `O(η^3)` Remainder
(`exact_c11_sgdComm_decomposition_and_remainder`)**:
Proves `[T₁, T₂](θ) = η^2 • (H₂ θ (g₁ θ) - H₁ θ (g₂ θ)) + R_comm` with explicit remainder bound
`‖R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)` and normal-projected remainder bound
`‖orthComplProj U_s R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)`. -/
theorem exact_c11_sgdComm_decomposition_and_remainder
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    (g₁ g₂ : E → E) (H₁ H₂ : E → (E →L[ℝ] E)) (θ : E)
    {η L₃ : ℝ} (hη : 0 ≤ η) (hL₃ : 0 ≤ L₃)
    (hg₁ : ∀ s ∈ Set.Icc (0 : ℝ) 1,
      HasFDerivAt g₁ (H₁ (θ - s • (η • g₂ θ))) (θ - s • (η • g₂ θ)))
    (hg₂ : ∀ s ∈ Set.Icc (0 : ℝ) 1,
      HasFDerivAt g₂ (H₂ (θ - s • (η • g₁ θ))) (θ - s • (η • g₁ θ)))
    (hLip₁ : ∀ x : E, ‖H₁ x - H₁ θ‖ ≤ L₃ * ‖x - θ‖)
    (hLip₂ : ∀ x : E, ‖H₂ x - H₂ θ‖ ≤ L₃ * ‖x - θ‖) :
    let linComm : E := (η ^ 2) • (H₂ θ (g₁ θ) - H₁ θ (g₂ θ))
    let R_comm : E := sgdComm g₁ g₂ η θ - linComm
    sgdComm g₁ g₂ η θ = linComm + R_comm ∧
    ‖R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) ∧
    ‖orthComplProj U_s R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) := by
  intro linComm R_comm
  let r₁ : E := g₁ (θ - η • g₂ θ) - (g₁ θ - H₁ θ (η • g₂ θ))
  let r₂ : E := g₂ (θ - η • g₁ θ) - (g₂ θ - H₂ θ (η • g₁ θ))
  have hr₁ : ‖r₁‖ ≤ (1 / 2) * L₃ * ‖η • g₂ θ‖ ^ 2 :=
    c11_directional_step_remainder g₁ H₁ θ (η • g₂ θ) hL₃ hg₁ hLip₁
  have hr₂ : ‖r₂‖ ≤ (1 / 2) * L₃ * ‖η • g₁ θ‖ ^ 2 :=
    c11_directional_step_remainder g₂ H₂ θ (η • g₁ θ) hL₃ hg₂ hLip₂
  have hR_eq : R_comm = η • r₁ - η • r₂ := by
    simp only [R_comm, linComm, r₁, r₂, sgdComm_eq_eta_sub_diff, map_smul, sq, mul_smul, smul_sub]
    abel
  have hR_norm : ‖R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) := by
    rw [hR_eq]
    have htri := norm_sub_le (η • r₁) (η • r₂)
    rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη] at htri
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη, mul_pow] at hr₁ hr₂
    have hm₁ := mul_le_mul_of_nonneg_left hr₁ hη
    have hm₂ := mul_le_mul_of_nonneg_left hr₂ hη
    linarith
  exact ⟨by dsimp [R_comm]; abel, hR_norm,
    ((orthComplProj_properties U_s).2.2 R_comm).trans hR_norm⟩

/-- Exact SOS bound for the normal projection of elementwise-squared CC allocations
(`tanh` residual Hessian coordinate `a^{\odot 2}`):
for `1 ≤ k` and `IsCCAlloc a`,
`Real.sqrt (∑ j : Fin k, (a j ^ 2 - (1 / k) * ∑ i : Fin k, a i ^ 2) ^ 2) ≤
  (2 + Real.sqrt (k : ℝ) / 2) * cancellationTension a *
    Real.sqrt (cancellationTension a - 1 / (k : ℝ))`. -/
lemma ccAlloc_sq_normal_norm_le
    {k : ℕ} (hk : 1 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a) :
    let μ2 : ℝ := (1 / (k : ℝ)) * ∑ i : Fin k, (a i) ^ 2
    ∑ j : Fin k, ((a j) ^ 2 - μ2) ^ 2 ≤
      ((2 + Real.sqrt (k : ℝ) / 2) * cancellationTension a) ^ 2 *
        (cancellationTension a - 1 / (k : ℝ)) := by
  intro μ2
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hk_ne : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hcc := ccAlloc_normal_tension_inequalities hk ha
  set Δ : ℝ := cancellationTension a - 1 / (k : ℝ)
  set τ : ℝ := cancellationTension a
  have hΔ_nn : 0 ≤ Δ := hcc.2.1
  have hτ_eq : τ = 1 / (k : ℝ) + Δ := by dsimp [Δ, τ]; ring
  -- Mean minimizes squared distance: ∑ (a_j^2 - μ2)^2 ≤ ∑ (a_j^2 - 1/k^2)^2
  have hmin : ∑ j : Fin k, ((a j) ^ 2 - μ2) ^ 2 ≤
      ∑ j : Fin k, ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 := by
    have hmean_zero : ∑ j : Fin k, ((a j) ^ 2 - μ2) = 0 := by
      dsimp [μ2]
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      field_simp [hk_ne]
      ring
    have hexp : ∀ j : Fin k,
        ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 =
          ((a j) ^ 2 - μ2) ^ 2 +
            2 * (μ2 - (1 / (k : ℝ)) ^ 2) * ((a j) ^ 2 - μ2) +
            (μ2 - (1 / (k : ℝ)) ^ 2) ^ 2 := fun _ => by ring
    simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, hmean_zero, mul_zero, add_zero,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hnn : 0 ≤ (k : ℝ) * (μ2 - (1 / (k : ℝ)) ^ 2) ^ 2 := by positivity
    linarith
  -- Pointwise bound: (a_j + 1/k)^2 ≤ (2/k + √Δ)^2
  have hpt : ∀ j : Fin k,
      ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 ≤
        (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 := by
    intro j
    have hdj_sq : (a j - 1 / (k : ℝ)) ^ 2 ≤ Δ := by
      rw [← hcc.1]
      exact Finset.single_le_sum (fun i _ => sq_nonneg (a i - 1 / (k : ℝ))) (Finset.mem_univ j)
    have hdj_abs : |a j - 1 / (k : ℝ)| ≤ Real.sqrt Δ := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt hdj_sq
    have hsum_abs : |a j + 1 / (k : ℝ)| ≤ 2 / (k : ℝ) + Real.sqrt Δ := by
      have htri : |a j + 1 / (k : ℝ)| ≤ |a j - 1 / (k : ℝ)| + |2 / (k : ℝ)| := by
        have h := abs_add_le (a j - 1 / (k : ℝ)) (2 / (k : ℝ))
        have heq : (a j - 1 / (k : ℝ)) + 2 / (k : ℝ) = a j + 1 / (k : ℝ) := by ring
        rwa [heq] at h
      rw [abs_of_pos (by positivity : (0 : ℝ) < 2 / (k : ℝ))] at htri
      linarith
    have hsum_sq : (a j + 1 / (k : ℝ)) ^ 2 ≤ (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 := by
      rw [← sq_abs (a j + 1 / (k : ℝ))]
      exact pow_le_pow_left₀ (abs_nonneg _) hsum_abs 2
    calc ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2
        = (a j + 1 / (k : ℝ)) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 := by ring
      _ ≤ (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 :=
          mul_le_mul_of_nonneg_right hsum_sq (sq_nonneg _)
  -- Exact SOS dominance: 2 / k + √Δ ≤ (2 + √k / 2) * τ
  have hsos : 2 / (k : ℝ) + Real.sqrt Δ ≤ (2 + Real.sqrt (k : ℝ) / 2) * τ := by
    have hsqrt_k_pos : 0 < Real.sqrt (k : ℝ) := Real.sqrt_pos.mpr hk_pos
    have hsq_k : (Real.sqrt (k : ℝ)) ^ 2 = (k : ℝ) := Real.sq_sqrt hk_pos.le
    have hsq_Δ : (Real.sqrt Δ) ^ 2 = Δ := Real.sq_sqrt hΔ_nn
    have hid :
        (2 + Real.sqrt (k : ℝ) / 2) * (1 / (k : ℝ) + Δ) - (2 / (k : ℝ) + Real.sqrt Δ) =
          2 * Δ + (1 / (2 * Real.sqrt (k : ℝ))) *
            (1 - Real.sqrt (k : ℝ) * Real.sqrt Δ) ^ 2 := by
      set sk : ℝ := Real.sqrt (k : ℝ)
      set sΔ : ℝ := Real.sqrt Δ
      have hk_eq : (k : ℝ) = sk ^ 2 := hsq_k.symm
      have hΔ_eq : Δ = sΔ ^ 2 := hsq_Δ.symm
      have hsk_ne : sk ≠ 0 := hsqrt_k_pos.ne'
      rw [hk_eq, hΔ_eq]
      field_simp [hsk_ne]
      ring
    rw [hτ_eq]
    have hnn : 0 ≤ 2 * Δ + (1 / (2 * Real.sqrt (k : ℝ))) *
        (1 - Real.sqrt (k : ℝ) * Real.sqrt Δ) ^ 2 := by positivity
    linarith
  have hfac_sq :
      (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 ≤ ((2 + Real.sqrt (k : ℝ) / 2) * τ) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hsos 2
  calc ∑ j : Fin k, ((a j) ^ 2 - μ2) ^ 2
      ≤ ∑ j : Fin k, ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 := hmin
    _ ≤ ∑ j : Fin k, (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 :=
        Finset.sum_le_sum fun j _ => hpt j
    _ = (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * Δ := by
        rw [← Finset.mul_sum, hcc.1]
    _ ≤ ((2 + Real.sqrt (k : ℝ) / 2) * τ) ^ 2 * Δ :=
        mul_le_mul_of_nonneg_right hfac_sq hΔ_nn

/-- **Exact `tanh` Derivative Saturation & Universal Bounded-Slope (`tanh` & `ReLU`) Breakdown
When Taylor Validity Is Omitted (`tanh_saturation_and_taylor_omission_counterexample`)**:
1. **Exponential `tanh'` saturation**: for every `z : ℝ`,
   `0 < deriv Real.tanh z`, `deriv Real.tanh z ≤ 1`, and `deriv Real.tanh z ≤ 4 * Real.exp (-2 * |z|)`
   (so 1-step excursion `w_j^{(1)} = w - η * a_j * g_w` with large `|a_j|` pushes `tanh'` to `0`!).
2. **Global `O(η^2 * τ_k)` ceiling on exact nonlinear incoming commutator**: under bounded CE + slope
   per-unit gradients `‖g_unit_i θ' j‖ ≤ |a j| * M_ce` (holding globally for both `tanh` and `ReLU`
   under Cross-Entropy with `M_ce = ‖v_out‖ * R`), the exact nonlinear incoming commutator satisfies
   `∑ j, ‖([T₁, T₂](θ))_{W, j}‖^2 ≤ 16 * η^2 * τ_k(a) * M_ce^2` for **all** `a`.
3. **Constructive refutation of remainder-free cubic holonomy lower bound**: for any `k ≥ 2`, `η > 0`,
   `E₀ > 0`, `M_ce ≥ 0`, there **explicitly exists** `a ∈ 𝒜_k` (`IsCCAlloc a`) such that
   `16 * η^2 * τ_k(a) * M_ce^2 < η^4 * τ_k(a)^2 * (τ_k(a) - 1 / k) * E₀`, proving that dropping the
   Taylor remainder validity cutoff `η * τ_k(a) ≤ r_Taylor` makes the cubic lower bound false! -/
theorem tanh_saturation_and_taylor_omission_counterexample
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W] :
    -- (1) Exact tanh' global bound & exponential saturation
    (∀ z : ℝ,
      0 < deriv Real.tanh z ∧
      deriv Real.tanh z ≤ 1 ∧
      deriv Real.tanh z ≤ 4 * Real.exp (-2 * |z|)) ∧
    -- (2) Global O(η^2 τ_k) ceiling on exact nonlinear incoming commutator for ReLU & tanh under CE
    (∀ {E : Type*} [AddCommGroup E] [Module ℝ E]
      {k : ℕ} (a : Fin k → ℝ) (g₁ g₂ : E → E) (projW : E → Fin k → W)
      (θ : E) {η M_ce : ℝ},
      (∀ (c : ℝ) (u v : E) (j : Fin k),
        projW (c • u - v) j = c • projW u j - projW v j) →
      0 ≤ η → 0 ≤ M_ce →
      (∀ (θ' : E) (j : Fin k),
        ‖projW (g₁ θ') j‖ ≤ |a j| * M_ce ∧ ‖projW (g₂ θ') j‖ ≤ |a j| * M_ce) →
      ∑ j : Fin k, ‖projW (sgdComm g₁ g₂ η θ) j‖ ^ 2 ≤
        16 * η ^ 2 * cancellationTension a * M_ce ^ 2) ∧
    -- (3) Explicit witness a ∈ 𝒜_k (k ≥ 2) refuting the remainder-free normal/full cubic lower bound
    (∀ {k : ℕ}, 2 ≤ k → ∀ {η E₀ M_ce : ℝ}, 0 < η → 0 < E₀ → 0 ≤ M_ce →
      ∃ a : Fin k → ℝ, IsCCAlloc a ∧
        16 * η ^ 2 * cancellationTension a * M_ce ^ 2 <
          η ^ 4 * (cancellationTension a) ^ 2 * (cancellationTension a - 1 / (k : ℝ)) * E₀) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Exact tanh' bounds: deriv tanh z = 1 / (cosh z)^2 ∈ (0, min(1, 4 e^{-2|z|})]
    intro z
    have hcosh_ge1 : (1 : ℝ) ≤ Real.cosh z := Real.one_le_cosh z
    have hcosh_pos : (0 : ℝ) < Real.cosh z := lt_of_lt_of_le one_pos hcosh_ge1
    have hhas : HasDerivAt Real.tanh (1 / (Real.cosh z) ^ 2) z := by
      have h := (Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hcosh_pos.ne'
      have hid :
          (Real.cosh z * Real.cosh z - Real.sinh z * Real.sinh z) / (Real.cosh z) ^ 2 =
            1 / (Real.cosh z) ^ 2 := by
        have hcs : (Real.cosh z) ^ 2 - (Real.sinh z) ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
        rw [show Real.cosh z * Real.cosh z - Real.sinh z * Real.sinh z = 1 by nlinarith [hcs]]
      rw [hid] at h
      exact h.congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun y => Real.tanh_eq_sinh_div_cosh y)
    rw [hhas.deriv]
    have hpos : 0 < 1 / (Real.cosh z) ^ 2 := by positivity
    have hle1 : 1 / (Real.cosh z) ^ 2 ≤ 1 := by
      rw [div_le_iff₀ (sq_pos_of_pos hcosh_pos)]
      nlinarith
    have hcosh_exp : Real.exp |z| / 2 ≤ Real.cosh z := by
      rw [Real.cosh_eq]
      rcases le_total 0 z with hz | hz
      · rw [abs_of_nonneg hz]
        linarith [Real.exp_pos (-z)]
      · rw [abs_of_nonpos hz]
        linarith [Real.exp_pos z]
    have hexp_pos : 0 < Real.exp |z| := Real.exp_pos |z|
    have hcosh_sq_lb : Real.exp (2 * |z|) / 4 ≤ (Real.cosh z) ^ 2 := by
      have hpow := pow_le_pow_left₀ (by positivity) hcosh_exp 2
      have hrew : (Real.exp |z| / 2) ^ 2 = Real.exp (2 * |z|) / 4 := by
        rw [div_pow, ← Real.exp_nat_mul]
        norm_num
      rwa [hrew] at hpow
    have hsat : 1 / (Real.cosh z) ^ 2 ≤ 4 * Real.exp (-2 * |z|) := by
      rw [div_le_iff₀ (sq_pos_of_pos hcosh_pos)]
      have hm := mul_le_mul_of_nonneg_left hcosh_sq_lb
        (by positivity : 0 ≤ 4 * Real.exp (-2 * |z|))
      have hcancel :
          (4 * Real.exp (-2 * |z|)) * (Real.exp (2 * |z|) / 4) = 1 := by
        have hexp_mul : Real.exp (-2 * |z|) * Real.exp (2 * |z|) = 1 := by
          rw [← Real.exp_add]
          ring_nf
          exact Real.exp_zero
        linarith
      linarith
    exact ⟨hpos, hle1, hsat⟩
  · -- (2) Global O(η^2 τ_k) ceiling on exact nonlinear incoming commutator
    intro E _ _ k a g₁ g₂ projW θ η M_ce proj_lin hη hM hgrad
    have hpt : ∀ j : Fin k,
        ‖projW (sgdComm g₁ g₂ η θ) j‖ ^ 2 ≤
          (16 * η ^ 2 * M_ce ^ 2) * (a j) ^ 2 := by
      intro j
      rw [sgdComm_eq_eta_sub_diff]
      have hlin1 := proj_lin η (g₁ (θ - η • g₂ θ) - g₁ θ)
        (η • (g₂ (θ - η • g₁ θ) - g₂ θ)) j
      have hsub_zero : ∀ u v : E, projW (u - v) j = projW u j - projW v j := fun u v => by
        simpa [one_smul] using proj_lin 1 u v j
      have hproj_zero : projW 0 j = 0 := by
        have hz := hsub_zero 0 0
        rw [sub_self, sub_self] at hz
        exact hz
      have hsmul_only : ∀ (c : ℝ) (u : E), projW (c • u) j = c • projW u j := fun c u => by
        have hs := proj_lin c u 0 j
        rw [sub_zero, hproj_zero, sub_zero] at hs
        exact hs
      rw [hlin1, hsmul_only, hsub_zero, hsub_zero]
      have htri1 := norm_sub_le (η • (projW (g₁ (θ - η • g₂ θ)) j - projW (g₁ θ) j))
        (η • (projW (g₂ (θ - η • g₁ θ)) j - projW (g₂ θ) j))
      rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη] at htri1
      have htri_a := norm_sub_le (projW (g₁ (θ - η • g₂ θ)) j) (projW (g₁ θ) j)
      have htri_b := norm_sub_le (projW (g₂ (θ - η • g₁ θ)) j) (projW (g₂ θ) j)
      have hb1 := (hgrad (θ - η • g₂ θ) j).1
      have hb2 := (hgrad θ j).1
      have hb3 := (hgrad (θ - η • g₁ θ) j).2
      have hb4 := (hgrad θ j).2
      have hnorm_ub :
          ‖η • (projW (g₁ (θ - η • g₂ θ)) j - projW (g₁ θ) j) -
            η • (projW (g₂ (θ - η • g₁ θ)) j - projW (g₂ θ) j)‖ ≤
          4 * η * M_ce * |a j| := by
        have hm1 : η * ‖projW (g₁ (θ - η • g₂ θ)) j - projW (g₁ θ) j‖ ≤
            η * (2 * (|a j| * M_ce)) :=
          mul_le_mul_of_nonneg_left (by linarith) hη
        have hm2 : η * ‖projW (g₂ (θ - η • g₁ θ)) j - projW (g₂ θ) j‖ ≤
            η * (2 * (|a j| * M_ce)) :=
          mul_le_mul_of_nonneg_left (by linarith) hη
        linarith
      have hpow := pow_le_pow_left₀ (norm_nonneg _) hnorm_ub 2
      have hrhs : (4 * η * M_ce * |a j|) ^ 2 = (16 * η ^ 2 * M_ce ^ 2) * (a j) ^ 2 := by
        rw [mul_pow, sq_abs]
        ring
      rwa [hrhs] at hpow
    calc ∑ j : Fin k, ‖projW (sgdComm g₁ g₂ η θ) j‖ ^ 2
        ≤ ∑ j : Fin k, (16 * η ^ 2 * M_ce ^ 2) * (a j) ^ 2 :=
          Finset.sum_le_sum fun j _ => hpt j
      _ = 16 * η ^ 2 * cancellationTension a * M_ce ^ 2 := by
          unfold cancellationTension Paper.Ch1.sqNorm
          rw [← Finset.mul_sum]
          ring
  · -- (3) Explicit witness a = (1 + B, -B, 0, ..., 0) ∈ 𝒜_k (k ≥ 2) refuting remainder-free bound
    intro k hk η E₀ M_ce hη hE₀ hM
    let B : ℝ := 1 + 4 * M_ce / (η * Real.sqrt E₀)
    have hsqrtE : 0 < Real.sqrt E₀ := Real.sqrt_pos.mpr hE₀
    have hB_ge1 : 1 ≤ B := by
      dsimp [B]
      have hdiv_nn : 0 ≤ 4 * M_ce / (η * Real.sqrt E₀) := by positivity
      linarith
    let i0 : Fin k := ⟨0, by omega⟩
    let i1 : Fin k := ⟨1, by omega⟩
    have hi01 : i0 ≠ i1 := by
      intro h
      have hv := congrArg Fin.val h
      norm_num [i0, i1] at hv
    let a : Fin k → ℝ := fun j =>
      if j = i0 then 1 + B else if j = i1 then -B else 0
    have ha_cc : IsCCAlloc a := by
      unfold IsCCAlloc
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
      have hi1_mem : i1 ∈ Finset.univ.erase i0 :=
        Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ i1⟩
      rw [← Finset.add_sum_erase _ _ hi1_mem]
      have hrest :
          ∑ j ∈ (Finset.univ.erase i0).erase i1, a j = 0 := by
        refine Finset.sum_eq_zero fun j hj => ?_
        have hj1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
        have hj0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
        simp [a, hj0, hj1]
      rw [hrest]
      simp [a, hi01.symm]
    have hτ_eq : cancellationTension a = (1 + B) ^ 2 + B ^ 2 := by
      unfold cancellationTension Paper.Ch1.sqNorm
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
      have hi1_mem : i1 ∈ Finset.univ.erase i0 :=
        Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ i1⟩
      rw [← Finset.add_sum_erase _ _ hi1_mem]
      have hrest :
          ∑ j ∈ (Finset.univ.erase i0).erase i1, (a j) ^ 2 = 0 := by
        refine Finset.sum_eq_zero fun j hj => ?_
        have hj1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
        have hj0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
        simp [a, hj0, hj1]
      rw [hrest]
      simp [a, hi01.symm]
    have hk_ge2 : (2 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
    have hk_pos : (0 : ℝ) < (k : ℝ) := by linarith
    have hinv_le : 1 / (k : ℝ) ≤ 1 / 2 := by
      rw [div_le_div_iff₀ hk_pos (by norm_num)]
      linarith
    have hΔ_gt : B < cancellationTension a - 1 / (k : ℝ) := by
      rw [hτ_eq]
      nlinarith [hB_ge1, hinv_le]
    have hτ_pos : 0 < cancellationTension a := by
      rw [hτ_eq]; positivity
    have hB_gt_thresh : 4 * M_ce / (η * Real.sqrt E₀) < B := by
      dsimp [B]; linarith
    have hΔ_thresh : 4 * M_ce / (η * Real.sqrt E₀) < cancellationTension a - 1 / (k : ℝ) :=
      lt_trans hB_gt_thresh hΔ_gt
    have hτ_gt_B : B < cancellationTension a := by
      rw [hτ_eq]; nlinarith [hB_ge1]
    have hτ_thresh : 4 * M_ce / (η * Real.sqrt E₀) < cancellationTension a :=
      lt_trans hB_gt_thresh hτ_gt_B
    have h1 : 4 * M_ce < (cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀) :=
      (div_lt_iff₀ (mul_pos hη hsqrtE)).mp hΔ_thresh
    have h2 : 4 * M_ce < cancellationTension a * (η * Real.sqrt E₀) :=
      (div_lt_iff₀ (mul_pos hη hsqrtE)).mp hτ_thresh
    have hprod :
        (4 * M_ce) * (4 * M_ce) <
          ((cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀)) *
            (cancellationTension a * (η * Real.sqrt E₀)) := by
      by_cases hM0 : M_ce = 0
      · subst hM0
        have hpos1 : 0 < (cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀) :=
          mul_pos (by linarith [hB_ge1]) (mul_pos hη hsqrtE)
        have hpos2 : 0 < cancellationTension a * (η * Real.sqrt E₀) :=
          mul_pos hτ_pos (mul_pos hη hsqrtE)
        nlinarith [mul_pos hpos1 hpos2]
      · have hM_pos : 0 < M_ce := lt_of_le_of_ne hM (Ne.symm hM0)
        exact mul_lt_mul'' h1 h2 (by positivity) (by positivity)
    have hrhs_eq :
        ((cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀)) *
          (cancellationTension a * (η * Real.sqrt E₀)) =
        η ^ 2 * cancellationTension a * (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
      have hsqE : Real.sqrt E₀ * Real.sqrt E₀ = E₀ := Real.mul_self_sqrt hE₀.le
      calc ((cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀)) *
            (cancellationTension a * (η * Real.sqrt E₀))
          = η ^ 2 * cancellationTension a * (cancellationTension a - 1 / (k : ℝ)) *
              (Real.sqrt E₀ * Real.sqrt E₀) := by ring
        _ = η ^ 2 * cancellationTension a * (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
              rw [hsqE]
    rw [hrhs_eq] at hprod
    have hmul_η2τ : 0 < η ^ 2 * cancellationTension a := mul_pos (sq_pos_of_pos hη) hτ_pos
    have hfinal := mul_lt_mul_of_pos_left hprod hmul_η2τ
    refine ⟨a, ha_cc, ?_⟩
    nlinarith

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
    (hη : 0 < η) (hDmax : 0 < D_max) (hE₀ : 0 < E₀) (hlam : 0 < lam_w)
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
end Paper.Ch5Bridge5B
