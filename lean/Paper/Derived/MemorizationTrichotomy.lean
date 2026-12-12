module

public import Paper.Vanilla.Activation
public import Paper.Vanilla.Loss
public import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic

/-!
# Paper.Derived.MemorizationTrichotomy — Architectural Trichotomy (`2-Layer ReLU` vs `L ≥ 3 ReLU` vs `2-Layer tanh`)

Formalizes Blueprint §9.4:
1. **§9.4.1**: Two-layer `ReLU` convex-hull kink localization, Bound (B2), & 4-unit skewed-covariance counterexample;
2. **§9.4.2**: Explicit `L = 3` deep `ReLU` continuum tent bump & 3-layer Lipschitz crossing lower bound;
3. **§9.4.3**: Explicit 2-layer `tanh` boxcar counterexample & `Ω(1 / r^4)` convex-hull crossing lower bound.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1 (§9.4.1): 2-Layer `ReLU` Convex-Hull Kink Localization, Bound (B2), & 4-Unit Counterexample -/

/-- **Convex-Hull `ReLU` Kink Localization**: for `x₀ = ∑ s, lam s • x s` (`‖x s - x₀‖ ≤ r`),
`φ(y) = ⟨w, y⟩ + b`: (a) `r * ‖w‖ ≤ |φ x₀|` forces zero excess; (b) `|φ x₀| < r * ‖w‖` bounds
the convex excess in `[0, (r * ‖w‖ - |φ x₀|) / 2]`. -/
theorem convex_hull_relu_kink_localization {d k : ℕ}
    (x₀ : EuclideanSpace ℝ (Fin d)) (x : Fin k → EuclideanSpace ℝ (Fin d)) (lam : Fin k → ℝ)
    (hlam_nn : ∀ s : Fin k, 0 ≤ lam s) (hlam_sum : ∑ s : Fin k, lam s = 1) (hconv : ∑ s : Fin k, lam s • (x s - x₀) = 0)
    {r : ℝ} (_hr_pos : 0 < r) (hx_rad : ∀ s : Fin k, ‖x s - x₀‖ ≤ r) (w : EuclideanSpace ℝ (Fin d)) (b : ℝ) :
    let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun y => inner ℝ w y + b
    (r * ‖w‖ ≤ |φ x₀| → ∑ s : Fin k, lam s * relu (φ (x s)) - relu (φ x₀) = 0) ∧
    (|φ x₀| < r * ‖w‖ → 0 ≤ ∑ s : Fin k, lam s * relu (φ (x s)) - relu (φ x₀) ∧
      ∑ s : Fin k, lam s * relu (φ (x s)) - relu (φ x₀) ≤ (r * ‖w‖ - |φ x₀|) / 2) := by
  intro φ; set a : ℝ := φ x₀; set M : ℝ := r * ‖w‖; set u : Fin k → ℝ := fun s => inner ℝ w (x s - x₀)
  have hsplit : ∀ s : Fin k, φ (x s) = a + u s := fun s => by dsimp [φ, a, u]; rw [inner_sub_right]; ring
  have hu_sum : ∑ s : Fin k, lam s * u s = 0 := by
    have h0 : inner ℝ w (∑ s : Fin k, lam s • (x s - x₀)) = 0 := by rw [hconv, inner_zero_right]
    rw [inner_sum] at h0
    exact (Finset.sum_congr rfl fun s _ => real_inner_smul_right w (x s - x₀) (lam s)).symm.trans h0
  have hu_bd : ∀ s : Fin k, |u s| ≤ M := fun s =>
    (abs_real_inner_le_norm w (x s - x₀)).trans (by rw [mul_comm]; exact mul_le_mul_of_nonneg_right (hx_rad s) (norm_nonneg w))
  have hlin_avg : ∑ s : Fin k, lam s * (a + u s) = a := by
    simp_rw [show ∀ s : Fin k, lam s * (a + u s) = a * lam s + lam s * u s from fun _ => by ring,
      Finset.sum_add_distrib, ← Finset.mul_sum, hlam_sum, hu_sum]; ring
  refine ⟨fun hfar => ?_, fun hnear => ?_⟩
  · rcases le_or_gt 0 a with ha_nn | ha_neg
    · have ha_ge : M ≤ a := by rwa [abs_of_nonneg ha_nn] at hfar
      simp_rw [show ∀ s : Fin k, lam s * relu (φ (x s)) = lam s * (a + u s) from fun s => by
        rw [hsplit s]; unfold relu; rw [max_eq_left (by linarith [(abs_le.mp (hu_bd s)).1])]]
      rw [hlin_avg]; unfold relu; rw [max_eq_left ha_nn, sub_self]
    · have ha_le : a + M ≤ 0 := by rw [abs_of_neg ha_neg] at hfar; linarith
      simp_rw [show ∀ s : Fin k, lam s * relu (φ (x s)) = 0 from fun s => by
        rw [hsplit s]; unfold relu; rw [max_eq_right (by linarith [(abs_le.mp (hu_bd s)).2]), mul_zero]]
      rw [Finset.sum_const_zero]; unfold relu; rw [max_eq_right ha_neg.le, sub_zero]
  · have hM_pos : 0 < M := lt_of_le_of_lt (abs_nonneg a) hnear
    have hlower : 0 ≤ ∑ s : Fin k, lam s * relu (φ (x s)) - relu a := by
      have ha_le : a ≤ ∑ s : Fin k, lam s * relu (φ (x s)) := hlin_avg.symm.trans_le
        (Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (by rw [hsplit s]; exact le_max_left _ _) (hlam_nn s))
      have h0 : 0 ≤ ∑ s : Fin k, lam s * relu (φ (x s)) := Finset.sum_nonneg fun s _ => mul_nonneg (hlam_nn s) (le_max_right _ _)
      have hmax : max a 0 ≤ ∑ s : Fin k, lam s * relu (φ (x s)) := max_le ha_le h0
      change 0 ≤ (∑ s : Fin k, lam s * relu (φ (x s))) - max a 0
      linarith
    have ha_abs := abs_lt.mp hnear
    have hpt_le : ∀ s : Fin k, relu (φ (x s)) ≤ ((M + a) / (2 * M)) * (M + u s) := fun s => by
      have hus := abs_le.mp (hu_bd s); rw [hsplit s]; unfold relu
      rcases le_or_gt (a + u s) 0 with hle | hgt
      · rw [max_eq_right hle]; exact mul_nonneg (div_nonneg (by linarith) (by linarith)) (by linarith)
      · rw [max_eq_left hgt.le, div_mul_eq_mul_div, le_div_iff₀ (by linarith)]; nlinarith
    have hsum_le : ∑ s : Fin k, lam s * relu (φ (x s)) ≤ (M + a) / 2 := (Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hpt_le s) (hlam_nn s)).trans_eq (by
      simp_rw [show ∀ s : Fin k, lam s * (((M + a) / (2 * M)) * (M + u s)) = ((M + a) / (2 * M)) * (M * lam s + lam s * u s) from fun _ => by ring,
        ← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, hlam_sum, hu_sum]; field_simp [hM_pos.ne']; ring)
    have hsub_eq : (M + a) / 2 - relu a = (M - |a|) / 2 := by
      unfold relu; rcases le_or_gt 0 a with ha_nn | ha_neg <;> [rw [max_eq_left ha_nn, abs_of_nonneg ha_nn]; rw [max_eq_right ha_neg.le, abs_of_neg ha_neg]] <;> ring
    exact ⟨hlower, by linarith⟩

/-- Geometric cone preactivation lower bound (`R_cl > r` and `R_cl * w_norm - |φ₀| ≤ φ_x`). -/
lemma cone_preact_lower_bound {r R_cl w_norm abs_phi0 φ_x : ℝ} (hr : 0 < r) (hrR : r < R_cl) (habs : 0 ≤ abs_phi0) (hφ : R_cl * w_norm - abs_phi0 ≤ φ_x) :
    (R_cl / r) * (r * w_norm - abs_phi0) ≤ φ_x := by
  have h1 : (R_cl / r) * (r * w_norm - abs_phi0) = R_cl * w_norm - (R_cl / r) * abs_phi0 := by field_simp [hr.ne']
  have h2 : 1 ≤ R_cl / r := (one_le_div hr).mpr hrR.le; nlinarith

/-- Explicit AM–GM curvature step for Bound (B2) (`1 ≤ v_norm`, `v_norm = 1` for unit probe). -/
lemma amgm_curvature_unit_lower_bound {v_norm φ_x a_tilde R₀ R_cl r w_norm abs_phi0 : ℝ}
    (hv : 1 ≤ v_norm) (ha : 0 ≤ a_tilde) (hR₀ : 0 ≤ R₀) (_hr : 0 < r) (_hRcl : 0 ≤ R_cl) (_hdiff : 0 ≤ r * w_norm - abs_phi0)
    (hφ : (R_cl / r) * (r * w_norm - abs_phi0) ≤ φ_x) : (2 * R_cl * R₀ / r) * a_tilde * (r * w_norm - abs_phi0) ≤ v_norm ^ 2 * φ_x ^ 2 + a_tilde ^ 2 * R₀ ^ 2 := by
  have hamgm : 2 * a_tilde * φ_x * R₀ ≤ φ_x ^ 2 + a_tilde ^ 2 * R₀ ^ 2 := by nlinarith [sq_nonneg (φ_x - a_tilde * R₀)]
  have h_v : φ_x ^ 2 ≤ v_norm ^ 2 * φ_x ^ 2 := by nlinarith [sq_nonneg φ_x, show 1 ≤ v_norm ^ 2 by nlinarith]
  have hle := mul_le_mul_of_nonneg_left hφ (by positivity : 0 ≤ 2 * a_tilde * R₀)
  linarith [show (2 * R_cl * R₀ / r) * a_tilde * (r * w_norm - abs_phi0) = 2 * a_tilde * R₀ * ((R_cl / r) * (r * w_norm - abs_phi0)) by ring]

/-- **Bound (B2) — Dinh-Invariant Convex-Hull Curvature Lower Bound**. -/
theorem convex_hull_dinh_invariant_curvature_lower_bound {ι α : Type*} (K_r : Finset ι) (C_cl : Finset α)
    (hC_pos : 0 < C_cl.card) (inCone : ι → α → Bool) (a_tilde w_norm abs_phi0 : ι → ℝ) (gradSq : ι → α → ℝ)
    {r R_cl R₀ c_z p_cone Δγ : ℝ} (hr : 0 < r) (hrR : r < R_cl) (hR₀ : 0 < R₀) (hc_z : 0 < c_z) (hp_cone : 0 < p_cone)
    (hΔγ : 2 * Δγ ≤ ∑ j ∈ K_r, a_tilde j * (r * w_norm j - abs_phi0 j)) (ha : ∀ j ∈ K_r, 0 < a_tilde j ∧ 0 ≤ r * w_norm j - abs_phi0 j)
    (hcone : ∀ j ∈ K_r, p_cone * (C_cl.card : ℝ) ≤ ((C_cl.filter fun x => inCone j x).card : ℝ)) (hgrad_nn : ∀ j ∈ K_r, ∀ x ∈ C_cl, 0 ≤ gradSq j x)
    (hgrad_cone : ∀ j ∈ K_r, ∀ x ∈ C_cl, inCone j x = true → (2 * R_cl * R₀ / r) * a_tilde j * (r * w_norm j - abs_phi0 j) ≤ gradSq j x) :
    (4 * p_cone * c_z * R_cl * R₀ * Δγ) / r ≤ (C_cl.card : ℝ)⁻¹ * ∑ x ∈ C_cl, c_z * ∑ j ∈ K_r, gradSq j x := by
  have hRcl_pos : 0 < R_cl := lt_trans hr hrR; have hC_real : (0 : ℝ) < (C_cl.card : ℝ) := Nat.cast_pos.mpr hC_pos
  have hj_sum : ∀ j ∈ K_r, p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * (a_tilde j * (r * w_norm j - abs_phi0 j)) ≤ ∑ x ∈ C_cl, gradSq j x := fun j hj => by
    have hcoeff_nn : 0 ≤ (2 * R_cl * R₀ / r) * a_tilde j * (r * w_norm j - abs_phi0 j) := by have := (ha j hj).1.le; have := (ha j hj).2; positivity
    have hsub := Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset (fun x => inCone j x) C_cl) fun x hx _ => hgrad_nn j hj x hx
    have hfilt : ((C_cl.filter fun x => inCone j x).card : ℝ) * ((2 * R_cl * R₀ / r) * a_tilde j * (r * w_norm j - abs_phi0 j)) ≤
        ∑ x ∈ C_cl.filter (fun x => inCone j x), gradSq j x := by
      rw [← nsmul_eq_mul, ← Finset.sum_const]; exact Finset.sum_le_sum fun x hx => hgrad_cone j hj x (Finset.mem_filter.mp hx).1 (Finset.mem_filter.mp hx).2
    linarith [mul_le_mul_of_nonneg_right (hcone j hj) hcoeff_nn]
  have htot : p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * (2 * Δγ) ≤ ∑ x ∈ C_cl, ∑ j ∈ K_r, gradSq j x := by
    calc p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * (2 * Δγ)
        ≤ p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * ∑ j ∈ K_r, a_tilde j * (r * w_norm j - abs_phi0 j) :=
          mul_le_mul_of_nonneg_left hΔγ (by positivity)
      _ = ∑ j ∈ K_r, p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * (a_tilde j * (r * w_norm j - abs_phi0 j)) := Finset.mul_sum _ _ _
      _ ≤ ∑ j ∈ K_r, ∑ x ∈ C_cl, gradSq j x := Finset.sum_le_sum hj_sum
      _ = ∑ x ∈ C_cl, ∑ j ∈ K_r, gradSq j x := Finset.sum_comm
  have hscaled : (c_z * (C_cl.card : ℝ)⁻¹) * (p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * (2 * Δγ)) ≤
      (C_cl.card : ℝ)⁻¹ * ∑ x ∈ C_cl, c_z * ∑ j ∈ K_r, gradSq j x := by
    calc (c_z * (C_cl.card : ℝ)⁻¹) * (p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * (2 * Δγ))
        ≤ (c_z * (C_cl.card : ℝ)⁻¹) * ∑ x ∈ C_cl, ∑ j ∈ K_r, gradSq j x :=
          mul_le_mul_of_nonneg_left htot (mul_nonneg hc_z.le (inv_nonneg.mpr hC_real.le))
      _ = (C_cl.card : ℝ)⁻¹ * (c_z * ∑ x ∈ C_cl, ∑ j ∈ K_r, gradSq j x) := by ring
      _ = (C_cl.card : ℝ)⁻¹ * ∑ x ∈ C_cl, c_z * ∑ j ∈ K_r, gradSq j x := by rw [← Finset.mul_sum]
  have hlhs : (c_z * (C_cl.card : ℝ)⁻¹) * (p_cone * (C_cl.card : ℝ) * (2 * R_cl * R₀ / r) * (2 * Δγ)) = (4 * p_cone * c_z * R_cl * R₀ * Δγ) / r := by
    field_simp [hC_real.ne', hr.ne']; ring
  linarith

/-- Explicit 1D 4-unit 2-layer `ReLU` counterexample to covariance coverage `Σ_C ⪰ σ_cl² I`. -/
def f_skew (γ_cl Δγ r x : ℝ) : ℝ :=
  γ_cl - Real.sqrt (2 * Δγ) * relu ((Real.sqrt (2 * Δγ) / r) * (x + (3 / 4 : ℝ) * r))
    + Real.sqrt (2 * Δγ) * relu ((Real.sqrt (2 * Δγ) / r) * (x + (1 / 4 : ℝ) * r))
    + Real.sqrt (2 * Δγ) * relu ((Real.sqrt (2 * Δγ) / r) * (x - (1 / 4 : ℝ) * r))
    - Real.sqrt (2 * Δγ) * relu ((Real.sqrt (2 * Δγ) / r) * (x - (3 / 4 : ℝ) * r))
def skewSign : Fin 4 → ℝ | 0 => -1 | 1 => 1 | 2 => 1 | 3 => -1
def skewOffset (r : ℝ) : Fin 4 → ℝ | 0 => -(3 / 4 : ℝ) * r | 1 => -(1 / 4 : ℝ) * r | 2 => (1 / 4 : ℝ) * r | 3 => (3 / 4 : ℝ) * r
def reluUnitGradSq (v w b x : ℝ) : ℝ := (relu (w * x + b)) ^ 2 + (v * VanillaActivation.relu.deriv (w * x + b) * x) ^ 2 + (v * VanillaActivation.relu.deriv (w * x + b)) ^ 2
private lemma reluUnitGradSq_of_nonpos {v w b x : ℝ} (hz : w * x + b ≤ 0) : reluUnitGradSq v w b x = 0 := by
  dsimp [reluUnitGradSq, VanillaActivation.deriv, relu]; rw [max_eq_right hz, ite_eq_right (not_lt.mpr hz)]; ring
private lemma reluUnitGradSq_of_pos {v w b x : ℝ} (hz : 0 < w * x + b) : reluUnitGradSq v w b x = (w * x + b) ^ 2 + v ^ 2 * (x ^ 2 + 1) := by
  dsimp [reluUnitGradSq, VanillaActivation.deriv, relu]; rw [max_eq_left hz.le, ite_eq_left hz]; ring
def gradNormSq_skew (Δγ r x : ℝ) : ℝ := let A := Real.sqrt (2 * Δγ); 1 + ∑ j : Fin 4, reluUnitGradSq (skewSign j * A) (A / r) (-(A / r) * skewOffset r j) x
def skewDataset (M : ℕ) (r : ℝ) : Fin M ⊕ Fin 2 → ℝ | .inl _ => r | .inr 0 => -r | .inr 1 => -(((M : ℝ) - 1) * r)

/-- **§9.4.1(3) Skewed-Covariance 4-Unit `ReLU` Counterexample**. -/
theorem skewed_covariance_four_unit_relu_counterexample {γ_cl Δγ r σ_cl : ℝ} {M : ℕ}
    (hΔγ : 0 < Δγ) (hr : 0 < r) (hr1 : r ≤ 1) (hM2 : 2 ≤ M) (hM_var : 2 * σ_cl ^ 2 / r ^ 2 + 2 ≤ (M : ℝ)) :
    f_skew γ_cl Δγ r 0 = γ_cl - Δγ ∧ f_skew γ_cl Δγ r r = γ_cl ∧ (∀ y : ℝ, y ≤ -r → f_skew γ_cl Δγ r y = γ_cl) ∧
    gradNormSq_skew Δγ r 0 = 1 + (21 / 4 : ℝ) * Δγ ∧ gradNormSq_skew Δγ r r = 1 + (37 / 2 + 8 * r ^ 2) * Δγ ∧ (∀ y : ℝ, y ≤ -r → gradNormSq_skew Δγ r y = 1) ∧
    ((Fintype.card (Fin M ⊕ Fin 2) : ℝ)⁻¹ * ∑ i : Fin M ⊕ Fin 2, skewDataset M r i = 0) ∧
    σ_cl ^ 2 ≤ (Fintype.card (Fin M ⊕ Fin 2) : ℝ)⁻¹ * ∑ i : Fin M ⊕ Fin 2, (skewDataset M r i) ^ 2 ∧
    (∀ i : Fin M ⊕ Fin 2, f_skew γ_cl Δγ r (skewDataset M r i) = γ_cl ∧ gradNormSq_skew Δγ r (skewDataset M r i) ≤ 1 + (53 / 2 : ℝ) * Δγ) := by
  set A : ℝ := Real.sqrt (2 * Δγ); have hA_def : Real.sqrt (2 * Δγ) = A := rfl
  have hA_pos : 0 < A := Real.sqrt_pos.mpr (by linarith)
  have hA_sq : A ^ 2 = 2 * Δγ := Real.sq_sqrt (by linarith); have hAr_pos : 0 < A / r := div_pos hA_pos hr
  have hf0 : f_skew γ_cl Δγ r 0 = γ_cl - Δγ := by
    unfold f_skew relu; rw [max_eq_left (by positivity : 0 ≤ (A / r) * (0 + (3 / 4 : ℝ) * r)), max_eq_left (by positivity : 0 ≤ (A / r) * (0 + (1 / 4 : ℝ) * r)),
      max_eq_right (by nlinarith : (A / r) * (0 - (1 / 4 : ℝ) * r) ≤ 0), max_eq_right (by nlinarith : (A / r) * (0 - (3 / 4 : ℝ) * r) ≤ 0)]
    change γ_cl - A * ((A / r) * (0 + (3 / 4 : ℝ) * r)) + A * ((A / r) * (0 + (1 / 4 : ℝ) * r)) + A * 0 - A * 0 = _
    rw [show A * ((A / r) * (0 + (3 / 4 : ℝ) * r)) = (3 / 4 : ℝ) * A ^ 2 by field_simp [hr.ne']; ring,
      show A * ((A / r) * (0 + (1 / 4 : ℝ) * r)) = (1 / 4 : ℝ) * A ^ 2 by field_simp [hr.ne']; ring, hA_sq]; ring
  have hfr : f_skew γ_cl Δγ r r = γ_cl := by
    unfold f_skew relu; rw [max_eq_left (by positivity : 0 ≤ (A / r) * (r + (3 / 4 : ℝ) * r)), max_eq_left (by positivity : 0 ≤ (A / r) * (r + (1 / 4 : ℝ) * r)),
      max_eq_left (by nlinarith : 0 ≤ (A / r) * (r - (1 / 4 : ℝ) * r)), max_eq_left (by nlinarith : 0 ≤ (A / r) * (r - (3 / 4 : ℝ) * r))]
    change γ_cl - A * ((A / r) * (r + (3 / 4 : ℝ) * r)) + A * ((A / r) * (r + (1 / 4 : ℝ) * r)) + A * ((A / r) * (r - (1 / 4 : ℝ) * r)) - A * ((A / r) * (r - (3 / 4 : ℝ) * r)) = γ_cl; field_simp [hr.ne']; ring
  have hfy : ∀ y : ℝ, y ≤ -r → f_skew γ_cl Δγ r y = γ_cl := fun y hy => by
    unfold f_skew relu; rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos hAr_pos.le (by linarith : y + (3 / 4 : ℝ) * r ≤ 0)),
      max_eq_right (mul_nonpos_of_nonneg_of_nonpos hAr_pos.le (by linarith : y + (1 / 4 : ℝ) * r ≤ 0)),
      max_eq_right (mul_nonpos_of_nonneg_of_nonpos hAr_pos.le (by linarith : y - (1 / 4 : ℝ) * r ≤ 0)), max_eq_right (mul_nonpos_of_nonneg_of_nonpos hAr_pos.le (by linarith : y - (3 / 4 : ℝ) * r ≤ 0))]; ring
  have hpos_r : ∀ s q : ℝ, s ^ 2 = 1 → q < 1 → reluUnitGradSq (s * A) (A / r) (-(A / r) * (q * r)) r = (1 - q) ^ 2 * A ^ 2 + A ^ 2 * (r ^ 2 + 1) := fun s q hs hq => by
    rw [reluUnitGradSq_of_pos (by rw [show (A / r) * r + -(A / r) * (q * r) = A * (1 - q) by field_simp [hr.ne']; ring]; nlinarith), show (s * A) ^ 2 = A ^ 2 by rw [mul_pow, hs, one_mul]]; field_simp [hr.ne']; ring
  have hg0 : gradNormSq_skew Δγ r 0 = 1 + (21 / 4 : ℝ) * Δγ := by
    dsimp only [gradNormSq_skew]; simp only [hA_def]; rw [Fin.sum_univ_four]; dsimp only [skewSign, skewOffset]
    have h0 : reluUnitGradSq (-1 * A) (A / r) (-(A / r) * (-(3 / 4 : ℝ) * r)) 0 = (25 / 16 : ℝ) * A ^ 2 := by rw [reluUnitGradSq_of_pos (by nlinarith)]; field_simp [hr.ne']; ring
    have h1 : reluUnitGradSq (1 * A) (A / r) (-(A / r) * (-(1 / 4 : ℝ) * r)) 0 = (17 / 16 : ℝ) * A ^ 2 := by rw [reluUnitGradSq_of_pos (by nlinarith)]; field_simp [hr.ne']; ring
    rw [h0, h1, reluUnitGradSq_of_nonpos (v := 1 * A) (by nlinarith), reluUnitGradSq_of_nonpos (v := -1 * A) (by nlinarith), hA_sq]; ring
  have hgr : gradNormSq_skew Δγ r r = 1 + (37 / 2 + 8 * r ^ 2) * Δγ := by
    dsimp only [gradNormSq_skew]; simp only [hA_def]; rw [Fin.sum_univ_four]; dsimp only [skewSign, skewOffset]
    rw [hpos_r (-1) (-(3 / 4)) (by norm_num) (by norm_num), hpos_r 1 (-(1 / 4)) (by norm_num) (by norm_num),
      hpos_r 1 (1 / 4) (by norm_num) (by norm_num), hpos_r (-1) (3 / 4) (by norm_num) (by norm_num), hA_sq]; ring
  have hgy : ∀ y : ℝ, y ≤ -r → gradNormSq_skew Δγ r y = 1 := fun y hy => by
    dsimp only [gradNormSq_skew]; simp only [hA_def]; rw [Fin.sum_univ_four]; dsimp only [skewSign, skewOffset]
    have hle : ∀ ξ : ℝ, -(3 / 4 : ℝ) * r ≤ ξ → (A / r) * y + -(A / r) * ξ ≤ 0 := fun ξ hξ => by
      rw [show (A / r) * y + -(A / r) * ξ = (A / r) * (y - ξ) by ring]; exact mul_nonpos_of_nonneg_of_nonpos hAr_pos.le (by linarith)
    rw [reluUnitGradSq_of_nonpos (hle _ le_rfl), reluUnitGradSq_of_nonpos (hle _ (by linarith)), reluUnitGradSq_of_nonpos (hle _ (by linarith)), reluUnitGradSq_of_nonpos (hle _ (by linarith))]; ring
  have hcard : (Fintype.card (Fin M ⊕ Fin 2) : ℝ) = (M : ℝ) + 2 := by rw [Fintype.card_sum, Fintype.card_fin, Fintype.card_fin]; push_cast; ring
  have hmean : (Fintype.card (Fin M ⊕ Fin 2) : ℝ)⁻¹ * ∑ i : Fin M ⊕ Fin 2, skewDataset M r i = 0 := by
    rw [Fintype.sum_sum_type, Fin.sum_univ_two]; simp only [skewDataset, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [show (M : ℝ) * r + (-r + -(((M : ℝ) - 1) * r)) = 0 by ring, mul_zero]
  have hM_real : (2 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM2
  have hvar : σ_cl ^ 2 ≤ (Fintype.card (Fin M ⊕ Fin 2) : ℝ)⁻¹ * ∑ i : Fin M ⊕ Fin 2, (skewDataset M r i) ^ 2 := by
    rw [hcard, Fintype.sum_sum_type, Fin.sum_univ_two]; simp only [skewDataset, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have halg : (((M : ℝ) - 2) / 2) * r ^ 2 ≤ ((M : ℝ) + 2)⁻¹ * ((M : ℝ) * r ^ 2 + ((-r) ^ 2 + (-(((M : ℝ) - 1) * r)) ^ 2)) := by
      rw [inv_mul_eq_div, le_div_iff₀ (by linarith)]; nlinarith [sq_nonneg (((M : ℝ) - 1) * r), sq_nonneg r]
    have h1 : 2 * σ_cl ^ 2 / r ^ 2 ≤ (M : ℝ) - 2 := by linarith
    rw [div_le_iff₀ (sq_pos_of_pos hr)] at h1; linarith
  have hdata : ∀ i : Fin M ⊕ Fin 2, f_skew γ_cl Δγ r (skewDataset M r i) = γ_cl ∧ gradNormSq_skew Δγ r (skewDataset M r i) ≤ 1 + (53 / 2 : ℝ) * Δγ := by
    have hle_neg_r : -(((M : ℝ) - 1) * r) ≤ -r := by nlinarith
    have hr_sq_le : r ^ 2 ≤ 1 := by nlinarith
    intro i; rcases i with _ | j
    · dsimp [skewDataset]; exact ⟨hfr, by rw [hgr]; nlinarith⟩
    · fin_cases j <;> dsimp [skewDataset]
      · exact ⟨hfy (-r) le_rfl, by rw [hgy (-r) le_rfl]; linarith⟩
      · exact ⟨hfy _ hle_neg_r, by rw [hgy _ hle_neg_r]; linarith⟩
  exact ⟨hf0, hfr, hfy, hg0, hgr, hgy, hmean, hvar, hdata⟩

/-! ## Section 2 (§9.4.2): Explicit `L = 3` Deep `ReLU` Continuum Tent Bump Counterexample -/

def tentZ1Plus (c r x₀ x : ℝ) : ℝ := (c / r) * (x - x₀)
def tentZ1Minus (c r x₀ x : ℝ) : ℝ := -(c / r) * (x - x₀)
def tentZ2 (c r x₀ x : ℝ) : ℝ := c ^ 2 - c * relu (tentZ1Plus c r x₀ x) - c * relu (tentZ1Minus c r x₀ x)
def tentH2 (c r x₀ x : ℝ) : ℝ := relu (tentZ2 c r x₀ x)
def F_tent (γ_cl c r x₀ x : ℝ) : ℝ := γ_cl - c * tentH2 c r x₀ x
def gradNormSq_tent (c r x₀ x : ℝ) : ℝ :=
  let d1p := VanillaActivation.relu.deriv (tentZ1Plus c r x₀ x); let d1m := VanillaActivation.relu.deriv (tentZ1Minus c r x₀ x)
  let d2 := VanillaActivation.relu.deriv (tentZ2 c r x₀ x); let h1p := relu (tentZ1Plus c r x₀ x); let h1m := relu (tentZ1Minus c r x₀ x)
  1 + (tentH2 c r x₀ x) ^ 2 + (-c * d2) ^ 2 + (-c * d2 * h1p) ^ 2 + (-c * d2 * h1m) ^ 2 + (c ^ 2 * d2 * d1p * x) ^ 2 + (c ^ 2 * d2 * d1p) ^ 2 + (c ^ 2 * d2 * d1m * x) ^ 2 + (c ^ 2 * d2 * d1m) ^ 2
private lemma gradNormSq_tent_eq (c r x₀ x : ℝ) : gradNormSq_tent c r x₀ x = 1 + (tentH2 c r x₀ x) ^ 2 + (VanillaActivation.relu.deriv (tentZ2 c r x₀ x)) ^ 2 *
    (c ^ 2 + c ^ 2 * ((relu (tentZ1Plus c r x₀ x)) ^ 2 + (relu (tentZ1Minus c r x₀ x)) ^ 2) + c ^ 4 * ((VanillaActivation.relu.deriv (tentZ1Plus c r x₀ x)) ^ 2 +
    (VanillaActivation.relu.deriv (tentZ1Minus c r x₀ x)) ^ 2) * (x ^ 2 + 1)) := by unfold gradNormSq_tent; ring
private lemma tentZ2_eq {c r : ℝ} (hc : 0 < c) (hr : 0 < r) (x₀ x : ℝ) : tentZ2 c r x₀ x = c ^ 2 - (c ^ 2 / r) * |x - x₀| := by
  unfold tentZ2 tentZ1Plus tentZ1Minus relu; rcases le_or_gt 0 (x - x₀) with hx | hx
  · rw [max_eq_left (mul_nonneg (div_pos hc hr).le hx), max_eq_right (by nlinarith [div_pos hc hr]), abs_of_nonneg hx]; ring
  · rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos (div_pos hc hr).le hx.le), max_eq_left (by nlinarith [div_pos hc hr]), abs_of_neg hx]; ring

/-- **§9.4.2 Explicit `L = 3` Deep `ReLU` Continuum Tent Bump Counterexample**. -/
theorem deep_relu_tent_counterexample {γ_cl c r x₀ : ℝ} (hc : 0 < c) (hr : 0 < r) (hr1 : r ≤ 1) :
    F_tent γ_cl c r x₀ x₀ = γ_cl - c ^ 3 ∧ (∀ x : ℝ, r ≤ |x - x₀| → tentH2 c r x₀ x = 0 ∧ F_tent γ_cl c r x₀ x = γ_cl) ∧
    (∀ x : ℝ, gradNormSq_tent c r x₀ x ≤ 1 + c ^ 2 + (3 + (|x₀| + 1) ^ 2) * c ^ 4) := by
  have h0 : F_tent γ_cl c r x₀ x₀ = γ_cl - c ^ 3 := by unfold F_tent tentH2; rw [tentZ2_eq hc hr x₀ x₀, sub_self, abs_zero, mul_zero, sub_zero]; unfold relu; rw [max_eq_left (sq_nonneg c)]; ring
  have hout : ∀ x : ℝ, r ≤ |x - x₀| → tentH2 c r x₀ x = 0 ∧ F_tent γ_cl c r x₀ x = γ_cl := fun x hx => by
    have hh2 : tentH2 c r x₀ x = 0 := by
      unfold tentH2 relu; apply max_eq_right; rw [tentZ2_eq hc hr x₀ x]
      have h1 : c ^ 2 = (c ^ 2 / r) * r := by field_simp [hr.ne']
      linarith [mul_le_mul_of_nonneg_left hx (div_pos (sq_pos_of_pos hc) hr).le]
    exact ⟨hh2, by unfold F_tent; rw [hh2]; ring⟩
  have hgrad : ∀ x : ℝ, gradNormSq_tent c r x₀ x ≤ 1 + c ^ 2 + (3 + (|x₀| + 1) ^ 2) * c ^ 4 := fun x => by
    rw [gradNormSq_tent_eq]; dsimp only [VanillaActivation.deriv]
    rcases le_or_gt (tentZ2 c r x₀ x) 0 with hz2 | hz2
    · have hh2 : tentH2 c r x₀ x = 0 := by unfold tentH2 relu; exact max_eq_right hz2
      rw [ite_eq_right (not_lt.mpr hz2), hh2]; norm_num
      linarith [show 0 ≤ c ^ 2 + (3 + (|x₀| + 1) ^ 2) * c ^ 4 by positivity]
    · have hrad : |x - x₀| < r := by
        by_contra hge; have h1 : c ^ 2 = (c ^ 2 / r) * r := by field_simp [hr.ne']
        linarith [tentZ2_eq hc hr x₀ x, mul_le_mul_of_nonneg_left (not_lt.mp hge) (div_pos (sq_pos_of_pos hc) hr).le]
      have hx_bd : x ^ 2 ≤ (|x₀| + 1) ^ 2 := by
        have habs : |x| ≤ |x₀| + 1 := by rw [show x = (x - x₀) + x₀ by ring]; linarith [abs_add_le (x - x₀) x₀]
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg x) habs 2
      have hh2_bd : (tentH2 c r x₀ x) ^ 2 ≤ c ^ 4 := by
        unfold tentH2 relu; rw [max_eq_left hz2.le, tentZ2_eq hc hr x₀ x]
        have hpos : 0 ≤ c ^ 2 - (c ^ 2 / r) * |x - x₀| := by rw [← tentZ2_eq hc hr x₀ x]; exact hz2.le
        linarith [pow_le_pow_left₀ hpos (by linarith [show 0 ≤ (c ^ 2 / r) * |x - x₀| by positivity] : c ^ 2 - (c ^ 2 / r) * |x - x₀| ≤ c ^ 2) 2, show (c ^ 2) ^ 2 = c ^ 4 by ring]
      have hh1_bd : (relu (tentZ1Plus c r x₀ x)) ^ 2 + (relu (tentZ1Minus c r x₀ x)) ^ 2 ≤ c ^ 2 := by
        unfold tentZ1Plus tentZ1Minus relu
        have hcr : (c / r) * |x - x₀| ≤ c := (mul_le_mul_of_nonneg_left hrad.le (div_pos hc hr).le).trans_eq (by field_simp [hr.ne'])
        rcases le_or_gt 0 (x - x₀) with hx | hx
        · have hp : 0 ≤ (c / r) * (x - x₀) := mul_nonneg (div_pos hc hr).le hx
          rw [max_eq_left hp, max_eq_right (by nlinarith [div_pos hc hr]), abs_of_nonneg hx] at *
          rw [zero_pow two_ne_zero, add_zero]; exact pow_le_pow_left₀ hp hcr 2
        · have hp : 0 ≤ -(c / r) * (x - x₀) := by nlinarith [div_pos hc hr]
          rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos (div_pos hc hr).le hx.le), max_eq_left hp, abs_of_neg hx] at *
          rw [zero_pow two_ne_zero, zero_add]; exact pow_le_pow_left₀ hp (by linarith : -(c / r) * (x - x₀) ≤ c) 2
      have hact_sum : (if 0 < tentZ1Plus c r x₀ x then (1 : ℝ) else 0) ^ 2 + (if 0 < tentZ1Minus c r x₀ x then (1 : ℝ) else 0) ^ 2 ≤ 1 := by
        have hsum0 : tentZ1Plus c r x₀ x + tentZ1Minus c r x₀ x = 0 := by dsimp [tentZ1Plus, tentZ1Minus]; ring
        by_cases hp : 0 < tentZ1Plus c r x₀ x <;> by_cases hm : 0 < tentZ1Minus c r x₀ x
        · linarith
        · rw [ite_eq_left hp, ite_eq_right hm]; norm_num
        · rw [ite_eq_right hp, ite_eq_left hm]; norm_num
        · rw [ite_eq_right hp, ite_eq_right hm]; norm_num
      rw [ite_eq_left hz2, one_pow, one_mul]
      have h12 := (mul_le_mul_of_nonneg_left hh1_bd (sq_nonneg c)).trans_eq (show c ^ 2 * c ^ 2 = c ^ 4 by ring)
      have h34 : c ^ 4 * ((if 0 < tentZ1Plus c r x₀ x then (1 : ℝ) else 0) ^ 2 + (if 0 < tentZ1Minus c r x₀ x then (1 : ℝ) else 0) ^ 2) * (x ^ 2 + 1) ≤
          c ^ 4 * ((|x₀| + 1) ^ 2 + 1) :=
        mul_le_mul ((mul_le_mul_of_nonneg_left hact_sum (by positivity : 0 ≤ c ^ 4)).trans_eq (mul_one _)) (by linarith) (by positivity) (by positivity)
      linarith
  exact ⟨h0, hout, hgrad⟩

/-- **Converse 3-Layer Lipschitz Crossing Lower Bound**. -/
theorem three_layer_lipschitz_crossing_lower_bound {E₀ E₁ E₂ : Type*} [NormedAddCommGroup E₀] [NormedAddCommGroup E₁] [NormedAddCommGroup E₂]
    (F₁ : E₀ → E₁) (F₂ : E₁ → E₂) (F₃ : E₂ → ℝ) {op₁ op₂ op₃ : ℝ} (_hop₁ : 0 ≤ op₁) (hop₂ : 0 ≤ op₂) (hop₃ : 0 ≤ op₃)
    (hL₁ : ∀ u v : E₀, ‖F₁ u - F₁ v‖ ≤ op₁ * ‖u - v‖) (hL₂ : ∀ u v : E₁, ‖F₂ u - F₂ v‖ ≤ op₂ * ‖u - v‖) (hL₃ : ∀ u v : E₂, |F₃ u - F₃ v| ≤ op₃ * ‖u - v‖) :
    (∀ x_cl x₀ : E₀, |F₃ (F₂ (F₁ x_cl)) - F₃ (F₂ (F₁ x₀))| ≤ op₃ * op₂ * op₁ * ‖x_cl - x₀‖) ∧
    (∀ (x_cl x₀ : E₀) {r Δγ : ℝ}, 0 < r → ‖x_cl - x₀‖ ≤ r → Δγ ≤ F₃ (F₂ (F₁ x_cl)) - F₃ (F₂ (F₁ x₀)) → Δγ / r ≤ op₃ * op₂ * op₁) := by
  have hcomp : ∀ x_cl x₀ : E₀, |F₃ (F₂ (F₁ x_cl)) - F₃ (F₂ (F₁ x₀))| ≤ op₃ * op₂ * op₁ * ‖x_cl - x₀‖ := fun x_cl x₀ =>
    (hL₃ _ _).trans ((mul_le_mul_of_nonneg_left (hL₂ _ _) hop₃).trans ((mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hL₁ _ _) hop₂) hop₃).trans_eq (by ring)))
  refine ⟨hcomp, fun x_cl x₀ {r Δγ} hr hrad hgap => ?_⟩
  have h1 := (le_abs_self _).trans (hcomp x_cl x₀); have h2 := mul_le_mul_of_nonneg_left hrad (by positivity : 0 ≤ op₃ * op₂ * op₁); rw [div_le_iff₀ hr]; linarith

/-! ## Section 3 (§9.4.3): Explicit 2-Layer `tanh` Boxcar & Bounded-Weight `Ω(1 / r^4)` Lower Bound -/

private lemma abs_tanh_lt_one_real (z : ℝ) : |Real.tanh z| < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, abs_div, abs_of_pos (Real.cosh_pos z), div_lt_one (Real.cosh_pos z), Real.sinh_eq, Real.cosh_eq, abs_lt]
  exact ⟨by linarith [Real.exp_pos z, Real.exp_pos (-z)], by linarith [Real.exp_pos z, Real.exp_pos (-z)]⟩
private lemma sech_sq_pos_le_one (z : ℝ) : 0 < 1 - (Real.tanh z) ^ 2 ∧ 1 - (Real.tanh z) ^ 2 ≤ 1 := by
  have hsq : (Real.tanh z) ^ 2 < 1 := by nlinarith [abs_lt.mp (abs_tanh_lt_one_real z)]
  exact ⟨by linarith, by nlinarith [sq_nonneg (Real.tanh z)]⟩
def boxEps (K : ℝ) : ℝ := (Real.tanh (3 * K) - Real.tanh K) / (2 * Real.tanh K)
def boxDeltaF (Δγ K : ℝ) : ℝ := Δγ / (1 - boxEps K)
def boxBias (γ_cl Δγ K : ℝ) : ℝ := γ_cl + boxEps K * boxDeltaF Δγ K
def F_box (γ_cl Δγ K r x₀ x : ℝ) : ℝ := -(boxDeltaF Δγ K / (2 * Real.tanh K)) * Real.tanh ((2 * K / r) * (x - x₀) + K) +
  (boxDeltaF Δγ K / (2 * Real.tanh K)) * Real.tanh ((2 * K / r) * (x - x₀) - K) + (boxBias γ_cl Δγ K / Real.tanh K) * Real.tanh K
def tanhUnitGradSq (v z x : ℝ) : ℝ := (Real.tanh z) ^ 2 + (v * (1 - (Real.tanh z) ^ 2) * x) ^ 2 + (v * (1 - (Real.tanh z) ^ 2)) ^ 2
def gradNormSq_box (γ_cl Δγ K r x₀ x : ℝ) : ℝ := tanhUnitGradSq (-(boxDeltaF Δγ K / (2 * Real.tanh K))) ((2 * K / r) * (x - x₀) + K) x +
  tanhUnitGradSq (boxDeltaF Δγ K / (2 * Real.tanh K)) ((2 * K / r) * (x - x₀) - K) x + tanhUnitGradSq (boxBias γ_cl Δγ K / Real.tanh K) K x

/-- **§9.4.3(1) Explicit 3-Unit `tanh` Boxcar Counterexample**. -/
theorem tanh_boxcar_counterexample {γ_cl Δγ K r x₀ R_cl : ℝ} (hK : 2 ≤ K) (hr : 0 < r) (hΔγ : 0 < Δγ) (_hRcl : 0 ≤ R_cl) :
    (1 / 2 : ℝ) < Real.tanh K ∧ 0 < boxEps K ∧ boxEps K < (1 / 2 : ℝ) ∧
    F_box γ_cl Δγ K r x₀ x₀ = γ_cl - Δγ ∧ F_box γ_cl Δγ K r x₀ (x₀ + r) = γ_cl ∧ F_box γ_cl Δγ K r x₀ (x₀ - r) = γ_cl ∧
    (∀ x : ℝ, |x - x₀| ≤ R_cl → gradNormSq_box γ_cl Δγ K r x₀ x ≤ 3 + (8 * Δγ ^ 2 + 4 * (|γ_cl| + Δγ) ^ 2) * ((|x₀| + R_cl) ^ 2 + 1)) := by
  have htanh_half : (1 / 2 : ℝ) < Real.tanh K := by
    have he_pos : 0 < Real.exp K := Real.exp_pos K
    have h2K : (5 : ℝ) ≤ Real.exp K * Real.exp K := by rw [← Real.exp_add, ← two_mul]; linarith [Real.add_one_le_exp (2 * K)]
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.exp_neg, lt_div_iff₀ (by positivity)]; field_simp [he_pos.ne']; nlinarith
  have htanh_pos : 0 < Real.tanh K := by linarith
  have htanh3_lt : Real.tanh (3 * K) < 1 := (abs_lt.mp (abs_tanh_lt_one_real (3 * K))).2
  have htanh_inc : Real.tanh K < Real.tanh (3 * K) :=
    strictMono_of_deriv_pos (fun x => by change 0 < deriv VanillaActivation.tanh.eval x; rw [(vanillaActivation_deriv_spec.1 x).deriv]; exact (sech_sq_pos_le_one x).1) (by linarith)
  have heps_pos : 0 < boxEps K := div_pos (by linarith) (by linarith)
  have heps_half : boxEps K < (1 / 2 : ℝ) := by unfold boxEps; rw [div_lt_iff₀ (by linarith)]; linarith
  have hne_eps : 1 - (Real.tanh (3 * K) - Real.tanh K) / (2 * Real.tanh K) ≠ 0 := by
    have hlt1 : (Real.tanh (3 * K) - Real.tanh K) / (2 * Real.tanh K) < 1 := (div_lt_one (by linarith)).mpr (by linarith)
    linarith
  have hDF_pos : 0 < boxDeltaF Δγ K := div_pos hΔγ (by linarith)
  have hDF_lt : boxDeltaF Δγ K < 2 * Δγ := by unfold boxDeltaF; rw [div_lt_iff₀ (by linarith)]; nlinarith
  have hbox0 : F_box γ_cl Δγ K r x₀ x₀ = γ_cl - Δγ := by
    unfold F_box; rw [show (2 * K / r) * (x₀ - x₀) + K = K by ring, show (2 * K / r) * (x₀ - x₀) - K = -K by ring, Real.tanh_neg]
    unfold boxBias boxDeltaF; field_simp [htanh_pos.ne', (by linarith : 1 - boxEps K ≠ 0)]; ring
  have hbox_plus : F_box γ_cl Δγ K r x₀ (x₀ + r) = γ_cl := by
    unfold F_box; rw [show (2 * K / r) * ((x₀ + r) - x₀) + K = 3 * K by field_simp [hr.ne']; ring, show (2 * K / r) * ((x₀ + r) - x₀) - K = K by field_simp [hr.ne']; ring]
    unfold boxBias boxEps boxDeltaF; field_simp [htanh_pos.ne', hne_eps]; ring
  have hbox_minus : F_box γ_cl Δγ K r x₀ (x₀ - r) = γ_cl := by
    unfold F_box; rw [show (2 * K / r) * ((x₀ - r) - x₀) + K = -K by field_simp [hr.ne']; ring, show (2 * K / r) * ((x₀ - r) - x₀) - K = -(3 * K) by field_simp [hr.ne']; ring, Real.tanh_neg K, Real.tanh_neg (3 * K)]
    unfold boxBias boxEps boxDeltaF; field_simp [htanh_pos.ne', hne_eps]; ring
  have hunit_le : ∀ v z x : ℝ, tanhUnitGradSq v z x ≤ 1 + v ^ 2 * (x ^ 2 + 1) := fun v z x => by
    unfold tanhUnitGradSq; have ht_sq : (Real.tanh z) ^ 2 ≤ 1 := by nlinarith [abs_lt.mp (abs_tanh_lt_one_real z)]
    have hs := sech_sq_pos_le_one z; have hs_sq : (1 - (Real.tanh z) ^ 2) ^ 2 ≤ 1 := by nlinarith [hs.1, hs.2]
    have hbc : (v * (1 - (Real.tanh z) ^ 2) * x) ^ 2 + (v * (1 - (Real.tanh z) ^ 2)) ^ 2 ≤ v ^ 2 * (x ^ 2 + 1) := by
      rw [show (v * (1 - (Real.tanh z) ^ 2) * x) ^ 2 + (v * (1 - (Real.tanh z) ^ 2)) ^ 2 = v ^ 2 * (1 - (Real.tanh z) ^ 2) ^ 2 * (x ^ 2 + 1) by ring]
      exact mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left hs_sq (sq_nonneg v)).trans_eq (mul_one _)) (by positivity)
    linarith
  have hgrad : ∀ x : ℝ, |x - x₀| ≤ R_cl → gradNormSq_box γ_cl Δγ K r x₀ x ≤ 3 + (8 * Δγ ^ 2 + 4 * (|γ_cl| + Δγ) ^ 2) * ((|x₀| + R_cl) ^ 2 + 1) := fun x hx => by
    have hx_bd : x ^ 2 ≤ (|x₀| + R_cl) ^ 2 := by
      have habs : |x| ≤ |x₀| + R_cl := by rw [show x = (x - x₀) + x₀ by ring]; linarith [abs_add_le (x - x₀) x₀]
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg x) habs 2
    have hv1_abs : |boxDeltaF Δγ K / (2 * Real.tanh K)| ≤ 2 * Δγ := by rw [abs_of_pos (div_pos hDF_pos (by linarith)), div_le_iff₀ (by linarith)]; nlinarith
    have hv1_sq : (-(boxDeltaF Δγ K / (2 * Real.tanh K))) ^ 2 ≤ 4 * Δγ ^ 2 := by rw [← sq_abs, abs_neg]; exact (pow_le_pow_left₀ (abs_nonneg _) hv1_abs 2).trans_eq (by ring)
    have hv2_sq : (boxDeltaF Δγ K / (2 * Real.tanh K)) ^ 2 ≤ 4 * Δγ ^ 2 := by rw [← sq_abs]; exact (pow_le_pow_left₀ (abs_nonneg _) hv1_abs 2).trans_eq (by ring)
    have hv3_abs : |boxBias γ_cl Δγ K / Real.tanh K| ≤ 2 * (|γ_cl| + Δγ) := by
      rw [abs_div, abs_of_pos htanh_pos, div_le_iff₀ htanh_pos]
      have hB : |boxBias γ_cl Δγ K| ≤ |γ_cl| + Δγ := by unfold boxBias; exact (abs_add_le _ _).trans (by rw [abs_of_pos (mul_pos heps_pos hDF_pos)]; nlinarith)
      nlinarith [abs_nonneg γ_cl]
    have hv3_sq : (boxBias γ_cl Δγ K / Real.tanh K) ^ 2 ≤ 4 * (|γ_cl| + Δγ) ^ 2 := by rw [← sq_abs]; exact (pow_le_pow_left₀ (abs_nonneg _) hv3_abs 2).trans_eq (by ring)
    have hmul := mul_le_mul (by linarith : (-(boxDeltaF Δγ K / (2 * Real.tanh K))) ^ 2 + (boxDeltaF Δγ K / (2 * Real.tanh K)) ^ 2 +
        (boxBias γ_cl Δγ K / Real.tanh K) ^ 2 ≤ 8 * Δγ ^ 2 + 4 * (|γ_cl| + Δγ) ^ 2) (by linarith : x ^ 2 + 1 ≤ (|x₀| + R_cl) ^ 2 + 1) (by positivity) (by positivity)
    unfold gradNormSq_box; have hu1 := hunit_le (-(boxDeltaF Δγ K / (2 * Real.tanh K))) ((2 * K / r) * (x - x₀) + K) x
    have hu2 := hunit_le (boxDeltaF Δγ K / (2 * Real.tanh K)) ((2 * K / r) * (x - x₀) - K) x; have hu3 := hunit_le (boxBias γ_cl Δγ K / Real.tanh K) K x
    linarith [show (1 + (-(boxDeltaF Δγ K / (2 * Real.tanh K))) ^ 2 * (x ^ 2 + 1)) + (1 + (boxDeltaF Δγ K / (2 * Real.tanh K)) ^ 2 * (x ^ 2 + 1)) +
        (1 + (boxBias γ_cl Δγ K / Real.tanh K) ^ 2 * (x ^ 2 + 1)) = 3 + ((-(boxDeltaF Δγ K / (2 * Real.tanh K))) ^ 2 +
        (boxDeltaF Δγ K / (2 * Real.tanh K)) ^ 2 + (boxBias γ_cl Δγ K / Real.tanh K) ^ 2) * (x ^ 2 + 1) by ring]
  exact ⟨htanh_half, heps_pos, heps_half, hbox0, hbox_plus, hbox_minus, hgrad⟩

private lemma sech_sq_shift_le (z t : ℝ) : 1 - (Real.tanh (z + t)) ^ 2 ≤ Real.exp (2 * |t|) * (1 - (Real.tanh z) ^ 2) := by
  have heq : ∀ y : ℝ, 1 - (Real.tanh y) ^ 2 = (Real.cosh y ^ 2)⁻¹ := fun y => by
    have hc : Real.cosh y ≠ 0 := (Real.cosh_pos y).ne'; rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc), inv_eq_one_div]; congr 1; linarith [Real.cosh_sq_sub_sinh_sq y]
  have hcosh : Real.cosh z ≤ Real.exp |t| * Real.cosh (z + t) := by
    rw [Real.cosh_eq, Real.cosh_eq]
    have h1 : Real.exp z ≤ Real.exp |t| * Real.exp (z + t) := by rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (by linarith [neg_le_abs t])
    have h2 : Real.exp (-z) ≤ Real.exp |t| * Real.exp (-(z + t)) := by rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (by linarith [le_abs_self t])
    linarith
  have hsq : Real.cosh z ^ 2 ≤ Real.exp (2 * |t|) * Real.cosh (z + t) ^ 2 :=
    (pow_le_pow_left₀ (Real.cosh_pos z).le hcosh 2).trans_eq (by rw [mul_pow, sq (Real.exp |t|), ← Real.exp_add, ← two_mul])
  rw [heq, heq, inv_eq_one_div, inv_eq_one_div, mul_one_div, div_le_div_iff₀ (sq_pos_of_pos (Real.cosh_pos _)) (sq_pos_of_pos (Real.cosh_pos _))]; linarith

private lemma abs_le_half_mul_sq_of_abs_deriv_le_on_Icc {f f' : ℝ → ℝ} {C a : ℝ} (ha : 0 ≤ a)
    (hf0 : f 0 = 0) (hderiv : ∀ s ∈ Set.Icc 0 a, HasDerivAt f (f' s) s) (hbound : ∀ s ∈ Set.Icc 0 a, |f' s| ≤ C * s) : |f a| ≤ (C / 2) * a ^ 2 := by
  let g_pos : ℝ → ℝ := fun s => (C / 2) * s ^ 2 - f s; let g_neg : ℝ → ℝ := fun s => (C / 2) * s ^ 2 + f s
  have hsq : ∀ s : ℝ, HasDerivAt (fun t : ℝ => (C / 2) * t ^ 2) (C * s) s := fun s =>
    ((hasDerivAt_pow 2 s).const_mul (C / 2)).congr_deriv (by ring)
  have h1 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 a) (fun s hs => (((hsq s).sub (hderiv s hs)).continuousAt).continuousWithinAt)
    (fun s hs => ((hsq s).sub (hderiv s (interior_subset hs))).hasDerivWithinAt) (fun s hs => by linarith [(abs_le.mp (hbound s (interior_subset hs))).2])) ⟨le_rfl, ha⟩ ⟨ha, le_rfl⟩ ha
  have h2 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 a) (fun s hs => (((hsq s).add (hderiv s hs)).continuousAt).continuousWithinAt)
    (fun s hs => ((hsq s).add (hderiv s (interior_subset hs))).hasDerivWithinAt) (fun s hs => by linarith [(abs_le.mp (hbound s (interior_subset hs))).1])) ⟨le_rfl, ha⟩ ⟨ha, le_rfl⟩ ha
  dsimp [g_pos, g_neg] at h1 h2; rw [hf0] at h1 h2; rw [abs_le]; constructor <;> nlinarith

/-- **Second-Order `tanh` Taylor Remainder Bound**. -/
theorem tanh_second_order_taylor_bound (z u : ℝ) :
    |Real.tanh (z + u) - Real.tanh z - (1 - (Real.tanh z) ^ 2) * u| ≤ u ^ 2 * Real.exp (2 * |u|) * (1 - (Real.tanh z) ^ 2) := by
  let Φ : ℝ → ℝ := fun s => Real.tanh (z + s) - Real.tanh z - (1 - (Real.tanh z) ^ 2) * s
  let Φ' : ℝ → ℝ := fun s => (1 - (Real.tanh (z + s)) ^ 2) - (1 - (Real.tanh z) ^ 2)
  have hΦ0 : Φ 0 = 0 := by dsimp [Φ]; rw [add_zero, sub_self, mul_zero, sub_zero]
  have htanh : ∀ s : ℝ, HasDerivAt (fun t : ℝ => Real.tanh (z + t)) (1 - (Real.tanh (z + s)) ^ 2) s := fun s => by
    have hinner : HasDerivAt (fun t : ℝ => z + t) 1 s := (hasDerivAt_id s).const_add z
    exact ((vanillaActivation_deriv_spec.1 (z + s)).comp s hinner).congr_deriv (by dsimp [VanillaActivation.deriv]; ring)
  have hΦ_deriv : ∀ s : ℝ, HasDerivAt Φ (Φ' s) s := fun s => by
    have hrem : HasDerivAt (fun t : ℝ => (1 - (Real.tanh z) ^ 2) * t) (1 - (Real.tanh z) ^ 2) s :=
      ((hasDerivAt_id s).const_mul (1 - (Real.tanh z) ^ 2)).congr_deriv (mul_one _)
    exact ((htanh s).sub_const (Real.tanh z)).sub hrem
  set C : ℝ := 2 * Real.exp (2 * |u|) * (1 - (Real.tanh z) ^ 2)
  have hC_half : C / 2 = Real.exp (2 * |u|) * (1 - (Real.tanh z) ^ 2) := by dsimp [C]; ring
  have hΦ'_C : ∀ s : ℝ, |s| ≤ |u| → |Φ' s| ≤ C * |s| := fun s hs => by
    let g : ℝ → ℝ := fun t => 1 - (Real.tanh (z + t)) ^ 2; let g' : ℝ → ℝ := fun t => -(2 * Real.tanh (z + t) * (1 - (Real.tanh (z + t)) ^ 2))
    have hgd : ∀ t ∈ Set.Icc (-|s|) |s|, HasDerivWithinAt g (g' t) (Set.Icc (-|s|) |s|) t := fun t _ =>
      ((((htanh t).pow 2).const_sub 1).congr_deriv (by dsimp [g']; ring)).hasDerivWithinAt
    have hgb : ∀ t ∈ Set.Icc (-|s|) |s|, ‖g' t‖ ≤ C := fun t ht => by
      rw [Real.norm_eq_abs]; dsimp [g']; rw [abs_neg, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg (sech_sq_pos_le_one _).1.le]
      have hsh : 1 - (Real.tanh (z + t)) ^ 2 ≤ Real.exp (2 * |u|) * (1 - (Real.tanh z) ^ 2) :=
        (sech_sq_shift_le z t).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith [abs_le.mpr ht, hs])) (sech_sq_pos_le_one z).1.le)
      exact (mul_le_mul (mul_le_mul_of_nonneg_left (abs_tanh_lt_one_real _).le (by norm_num)) hsh (sech_sq_pos_le_one _).1.le (by positivity)).trans_eq (by dsimp [C]; ring)
    have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hgd hgb (convex_Icc (-|s|) |s|) ⟨neg_nonpos.mpr (abs_nonneg s), abs_nonneg s⟩ (abs_le.mp le_rfl)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, sub_zero] at hmv
    dsimp [g] at hmv; rw [add_zero] at hmv; exact hmv
  rcases le_or_gt 0 u with hu | hu
  · have hpos_bd : ∀ s ∈ Set.Icc 0 u, |Φ' s| ≤ C * s := fun s hs => by
      have h1 := hΦ'_C s (by rw [abs_of_nonneg hs.1, abs_of_nonneg hu]; exact hs.2)
      rwa [abs_of_nonneg hs.1] at h1
    have hres := abs_le_half_mul_sq_of_abs_deriv_le_on_Icc (a := u) (C := C) hu hΦ0 (fun s _ => hΦ_deriv s) hpos_bd
    rw [hC_half] at hres; dsimp [Φ] at hres; exact hres.trans_eq (by ring)
  · have hneg_deriv : ∀ s : ℝ, HasDerivAt (fun t : ℝ => Φ (-t)) (-(Φ' (-s))) s := fun s =>
      ((hΦ_deriv (-s)).comp s (hasDerivAt_neg s)).congr_deriv (by ring)
    have hneg_bd : ∀ s ∈ Set.Icc 0 (-u), |-(Φ' (-s))| ≤ C * s := fun s hs => by
      rw [abs_neg]
      have h1 := hΦ'_C (-s) (by rw [abs_neg, abs_of_nonneg hs.1, abs_of_neg hu]; exact hs.2)
      rwa [abs_neg, abs_of_nonneg hs.1] at h1
    have hres := abs_le_half_mul_sq_of_abs_deriv_le_on_Icc (a := -u) (C := C) (by linarith) (by rw [neg_zero]; exact hΦ0) (fun s _ => hneg_deriv s) hneg_bd
    rw [hC_half, neg_neg] at hres; dsimp [Φ] at hres; exact hres.trans_eq (by ring)

/-- First-order Taylor cancellation on a convex hull `∑ s, lam s • (x s - x₀) = 0`. -/
lemma convex_hull_first_order_cancellation {d k : ℕ} (x₀ : EuclideanSpace ℝ (Fin d)) (x : Fin k → EuclideanSpace ℝ (Fin d))
    (lam : Fin k → ℝ) (hconv : ∑ s : Fin k, lam s • (x s - x₀) = 0) (w : EuclideanSpace ℝ (Fin d)) (a : ℝ) : ∑ s : Fin k, lam s * (a * inner ℝ w (x s - x₀)) = 0 := by
  have h0 : inner ℝ w (∑ s : Fin k, lam s • (x s - x₀)) = 0 := by rw [hconv, inner_zero_right]
  rw [inner_sum] at h0
  have h1 : ∑ s : Fin k, lam s * inner ℝ w (x s - x₀) = 0 := (Finset.sum_congr rfl fun s _ => real_inner_smul_right w (x s - x₀) (lam s)).symm.trans h0
  rw [show (∑ s : Fin k, lam s * (a * inner ℝ w (x s - x₀))) = a * ∑ s : Fin k, lam s * inner ℝ w (x s - x₀) by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring, h1, mul_zero]

/-- Convex-hull `tanh` unit average deviation bound (`O(r² ‖w‖²)` via first-order cancellation). -/
theorem convex_hull_tanh_unit_avg_bound {d k : ℕ} (x₀ : EuclideanSpace ℝ (Fin d)) (x : Fin k → EuclideanSpace ℝ (Fin d))
    (lam : Fin k → ℝ) (hlam_nn : ∀ s : Fin k, 0 ≤ lam s) (hlam_sum : ∑ s : Fin k, lam s = 1) (hconv : ∑ s : Fin k, lam s • (x s - x₀) = 0)
    {r : ℝ} (_hr : 0 < r) (hx_rad : ∀ s : Fin k, ‖x s - x₀‖ ≤ r) (w : EuclideanSpace ℝ (Fin d)) (b : ℝ) :
    |∑ s : Fin k, lam s * Real.tanh (inner ℝ w (x s) + b) - Real.tanh (inner ℝ w x₀ + b)| ≤ r ^ 2 * ‖w‖ ^ 2 * Real.exp (2 * r * ‖w‖) * (1 - (Real.tanh (inner ℝ w x₀ + b)) ^ 2) := by
  set z : ℝ := inner ℝ w x₀ + b; set u : Fin k → ℝ := fun s => inner ℝ w (x s - x₀)
  have hsplit : ∀ s : Fin k, inner ℝ w (x s) + b = z + u s := fun s => by dsimp [z, u]; rw [inner_sub_right]; ring
  have hu_bd : ∀ s : Fin k, |u s| ≤ r * ‖w‖ := fun s => (abs_real_inner_le_norm w (x s - x₀)).trans (by rw [mul_comm]; exact mul_le_mul_of_nonneg_right (hx_rad s) (norm_nonneg w))
  have hfirst := convex_hull_first_order_cancellation x₀ x lam hconv w (1 - (Real.tanh z) ^ 2)
  have hrew : ∑ s : Fin k, lam s * Real.tanh (inner ℝ w (x s) + b) - Real.tanh z = ∑ s : Fin k, lam s * (Real.tanh (z + u s) - Real.tanh z - (1 - (Real.tanh z) ^ 2) * u s) := by
    have hpt_s : ∀ s : Fin k, lam s * (Real.tanh (z + u s) - Real.tanh z - (1 - (Real.tanh z) ^ 2) * u s) =
        lam s * Real.tanh (inner ℝ w (x s) + b) - Real.tanh z * lam s - lam s * ((1 - (Real.tanh z) ^ 2) * u s) :=
      fun s => by rw [hsplit s]; ring
    simp_rw [hpt_s]
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hlam_sum, hfirst]; ring
  rw [hrew]
  calc |∑ s : Fin k, lam s * (Real.tanh (z + u s) - Real.tanh z - (1 - (Real.tanh z) ^ 2) * u s)|
      ≤ ∑ s : Fin k, |lam s * (Real.tanh (z + u s) - Real.tanh z - (1 - (Real.tanh z) ^ 2) * u s)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s : Fin k, lam s * (r ^ 2 * ‖w‖ ^ 2 * Real.exp (2 * r * ‖w‖) * (1 - (Real.tanh z) ^ 2)) := Finset.sum_le_sum fun s _ => by
        rw [abs_mul, abs_of_nonneg (hlam_nn s)]
        have hus_sq : (u s) ^ 2 ≤ r ^ 2 * ‖w‖ ^ 2 := by
          rw [← sq_abs, ← mul_pow]; exact pow_le_pow_left₀ (abs_nonneg (u s)) (hu_bd s) 2
        exact mul_le_mul_of_nonneg_left ((tanh_second_order_taylor_bound z (u s)).trans (mul_le_mul_of_nonneg_right
          (mul_le_mul hus_sq (Real.exp_le_exp.mpr (by linarith [hu_bd s])) (Real.exp_pos _).le (by positivity)) (sech_sq_pos_le_one z).1.le)) (hlam_nn s)
    _ = r ^ 2 * ‖w‖ ^ 2 * Real.exp (2 * r * ‖w‖) * (1 - (Real.tanh z) ^ 2) := by rw [← Finset.sum_mul, hlam_sum, one_mul]

/-- **§9.4.3(2) Algebraic Cauchy–Schwarz Core for `Ω(1 / r^4)` Crossing Lower Bound**. -/
theorem convex_hull_tanh_curvature_algebraic_core {d m : ℕ}
    (v : Fin m → ℝ) (w : Fin m → EuclideanSpace ℝ (Fin d)) (σ_avg σ_0 C_lip sech_sq_0 : Fin m → ℝ)
    {r Δγ : ℝ} (hr : 0 < r) (hΔγ : 0 ≤ Δγ) (_hC_nn : ∀ j : Fin m, 0 ≤ C_lip j) (_hs_nn : ∀ j : Fin m, 0 ≤ sech_sq_0 j)
    (hgap : Δγ ≤ ∑ j : Fin m, |v j| * |σ_avg j - σ_0 j|) (hunit : ∀ j : Fin m, |σ_avg j - σ_0 j| ≤ r ^ 2 * ‖w j‖ ^ 2 * C_lip j * sech_sq_0 j)
    (hden : 0 < ∑ j : Fin m, ‖w j‖ ^ 4 * (C_lip j) ^ 2) : Δγ ^ 2 / (r ^ 4 * ∑ j : Fin m, ‖w j‖ ^ 4 * (C_lip j) ^ 2) ≤ ∑ j : Fin m, (v j) ^ 2 * (sech_sq_0 j) ^ 2 := by
  have hlin : Δγ ≤ r ^ 2 * ∑ j : Fin m, (|v j| * sech_sq_0 j) * (‖w j‖ ^ 2 * C_lip j) :=
    hgap.trans ((Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hunit j) (abs_nonneg _)).trans_eq (by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring))
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin m)) (fun j => |v j| * sech_sq_0 j) (fun j => ‖w j‖ ^ 2 * C_lip j)
  have hs1 : ∑ j : Fin m, (|v j| * sech_sq_0 j) ^ 2 = ∑ j : Fin m, (v j) ^ 2 * (sech_sq_0 j) ^ 2 := Finset.sum_congr rfl fun j _ => by rw [mul_pow, sq_abs]
  have hs2 : ∑ j : Fin m, (‖w j‖ ^ 2 * C_lip j) ^ 2 = ∑ j : Fin m, ‖w j‖ ^ 4 * (C_lip j) ^ 2 := Finset.sum_congr rfl fun j _ => by ring
  rw [hs1, hs2] at hcs
  have hsq : Δγ ^ 2 ≤ r ^ 4 * (∑ j : Fin m, (v j) ^ 2 * (sech_sq_0 j) ^ 2) * (∑ j : Fin m, ‖w j‖ ^ 4 * (C_lip j) ^ 2) :=
    (pow_le_pow_left₀ hΔγ hlin 2).trans (by rw [mul_pow, show (r ^ 2) ^ 2 = r ^ 4 by ring]; exact (mul_le_mul_of_nonneg_left hcs (by positivity)).trans_eq (by ring))
  rw [div_le_iff₀ (mul_pos (pow_pos hr 4) hden)]; linarith

/-- **§9.4.3(2) Concrete 2-Layer `tanh` Convex-Hull `Ω(1 / r^4)` Crossing Lower Bound**. -/
theorem convex_hull_tanh_crossing_omega_r4 {d k m : ℕ}
    (x₀ : EuclideanSpace ℝ (Fin d)) (x : Fin k → EuclideanSpace ℝ (Fin d)) (lam : Fin k → ℝ)
    (hlam_nn : ∀ s : Fin k, 0 ≤ lam s) (hlam_sum : ∑ s : Fin k, lam s = 1) (hconv : ∑ s : Fin k, lam s • (x s - x₀) = 0)
    {r Δγ : ℝ} (hr : 0 < r) (hΔγ : 0 ≤ Δγ) (hx_rad : ∀ s : Fin k, ‖x s - x₀‖ ≤ r)
    (b₂ : ℝ) (v : Fin m → ℝ) (w : Fin m → EuclideanSpace ℝ (Fin d)) (b : Fin m → ℝ)
    (hgap_F : Δγ ≤ ∑ s : Fin k, lam s * (b₂ + ∑ j : Fin m, v j * Real.tanh (inner ℝ (w j) (x s) + b j)) - (b₂ + ∑ j : Fin m, v j * Real.tanh (inner ℝ (w j) x₀ + b j)))
    (hden : 0 < ∑ j : Fin m, ‖w j‖ ^ 4 * Real.exp (4 * r * ‖w j‖)) :
    (Δγ ^ 2 * (‖x₀‖ ^ 2 + 1)) / (r ^ 4 * ∑ j : Fin m, ‖w j‖ ^ 4 * Real.exp (4 * r * ‖w j‖)) ≤ ∑ j : Fin m, (v j) ^ 2 * (1 - (Real.tanh (inner ℝ (w j) x₀ + b j)) ^ 2) ^ 2 * (‖x₀‖ ^ 2 + 1) := by
  set σ_avg : Fin m → ℝ := fun j => ∑ s : Fin k, lam s * Real.tanh (inner ℝ (w j) (x s) + b j); set σ_0 : Fin m → ℝ := fun j => Real.tanh (inner ℝ (w j) x₀ + b j)
  set C_lip : Fin m → ℝ := fun j => Real.exp (2 * r * ‖w j‖); set sech_sq_0 : Fin m → ℝ := fun j => 1 - (Real.tanh (inner ℝ (w j) x₀ + b j)) ^ 2
  have hgap_rew : ∑ s : Fin k, lam s * (b₂ + ∑ j : Fin m, v j * Real.tanh (inner ℝ (w j) (x s) + b j)) - (b₂ + ∑ j : Fin m, v j * Real.tanh (inner ℝ (w j) x₀ + b j)) =
      ∑ j : Fin m, v j * (σ_avg j - σ_0 j) := by
    have hpt : ∀ s : Fin k, lam s * (b₂ + ∑ j : Fin m, v j * Real.tanh (inner ℝ (w j) (x s) + b j)) = b₂ * lam s + ∑ j : Fin m, v j * (lam s * Real.tanh (inner ℝ (w j) (x s) + b j)) := by
      intro s; rw [mul_add, Finset.mul_sum, mul_comm (lam s) b₂]; congr 1; exact Finset.sum_congr rfl fun j _ => by ring
    have hswap : (∑ s : Fin k, ∑ j : Fin m, v j * (lam s * Real.tanh (inner ℝ (w j) (x s) + b j))) = ∑ j : Fin m, v j * σ_avg j := by
      rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => by dsimp [σ_avg]; rw [← Finset.mul_sum]
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, hlam_sum, hswap]
    rw [show (b₂ * 1 + ∑ j : Fin m, v j * σ_avg j) - (b₂ + ∑ j : Fin m, v j * σ_0 j) = ∑ j : Fin m, (v j * σ_avg j - v j * σ_0 j) by rw [Finset.sum_sub_distrib]; ring]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hgap : Δγ ≤ ∑ j : Fin m, |v j| * |σ_avg j - σ_0 j| := (hgap_rew ▸ hgap_F).trans ((le_abs_self _).trans ((Finset.abs_sum_le_sum_abs _ _).trans_eq (Finset.sum_congr rfl fun j _ => abs_mul _ _)))
  have hC_sq : ∑ j : Fin m, ‖w j‖ ^ 4 * (C_lip j) ^ 2 = ∑ j : Fin m, ‖w j‖ ^ 4 * Real.exp (4 * r * ‖w j‖) := Finset.sum_congr rfl fun j _ => by dsimp [C_lip]; rw [sq, ← Real.exp_add]; congr 2; ring
  have hcore := convex_hull_tanh_curvature_algebraic_core v w σ_avg σ_0 C_lip sech_sq_0 hr hΔγ (fun _ => (Real.exp_pos _).le) (fun _ => (sech_sq_pos_le_one _).1.le)
    hgap (fun j => convex_hull_tanh_unit_avg_bound x₀ x lam hlam_nn hlam_sum hconv hr hx_rad (w j) (b j)) (hC_sq ▸ hden)
  rw [hC_sq] at hcore; have hmul := mul_le_mul_of_nonneg_right hcore (by positivity : 0 ≤ ‖x₀‖ ^ 2 + 1); rwa [div_mul_eq_mul_div, Finset.sum_mul] at hmul

end
end
end Paper.CoherentFitting
