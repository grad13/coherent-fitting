module

public import Paper.Vanilla.Loss
public import Paper.Derived.ConservationBreaking
import Mathlib.Tactic

/-!
# Paper.Derived.StageTubeMemorizationBarrier — Stage-Tube Curvature, Wu–Ma–E Ceilings, & Euler Delay Bounds

Layer-2 formalization of Blueprint §9.2 and §9.3:
1. §9.2.1 Softmax CE Harmonic-Mean Loewner Curvature Floor.
2. §9.2.2 Bound (B0) Stage-Tube Excess Redundancy Tension & Crossing Curvature.
3. §9.2.2 Bound (B1) Geometry-Free Directional Two-Point Dinh-Invariant Product.
4. §9.2.3 Wu–Ma–E Mini-Batch Second-Moment Stability Ceilings.
5. §9.3 Kink-Exact Euler Norm Budget, Cluster-Constant CE Minimizer, & Delay Lower Bounds.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: §9.2.1 Softmax CE Harmonic-Mean Loewner Curvature Floor -/

/-- Softmax CE logit-Hessian quadratic form `vᵀ H_z(p) v = ∑ c, p_c (v_c - ∑ k, p_k v_k)²`. -/
def softmaxLogitHessQuad {C : ℕ} (p v : Fin C → ℝ) : ℝ :=
  ∑ c : Fin C, p c * (v c - ∑ k : Fin C, p k * v k) ^ 2

/-- Harmonic-mean pair weight `h_{a,b}(p) := 2 p_a p_b / (p_a + p_b)`. -/
def harmonicPairWeight (p_a p_b : ℝ) : ℝ :=
  (2 * p_a * p_b) / (p_a + p_b)

/-- **Softmax CE Harmonic-Mean Loewner Curvature Floor**: `h_{a,b}(p) ((v_a - v_b) / √2)² ≤ vᵀ H_z(p) v`. -/
theorem softmax_ce_harmonic_loewner_floor {C : ℕ} (p v : Fin C → ℝ) (a b : Fin C)
    (hab : a ≠ b) (hp_nn : ∀ c : Fin C, 0 ≤ p c) (hp_pos : 0 < p a + p b) :
    harmonicPairWeight (p a) (p b) * ((v a - v b) / Real.sqrt 2) ^ 2 ≤
      softmaxLogitHessQuad p v := by
  set vbar : ℝ := ∑ k : Fin C, p k * v k
  have hpair_le : p a * (v a - vbar) ^ 2 + p b * (v b - vbar) ^ 2 ≤ softmaxLogitHessQuad p v := by
    unfold softmaxLogitHessQuad
    have hsub := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ ({a, b} : Finset (Fin C)))
      fun c _ _ => mul_nonneg (hp_nn c) (sq_nonneg (v c - vbar))
    rwa [Finset.sum_pair hab] at hsub
  have hid : (p a * (v a - vbar) ^ 2 + p b * (v b - vbar) ^ 2) * (p a + p b) -
      p a * p b * (v a - v b) ^ 2 = (p a * (v a - vbar) + p b * (v b - vbar)) ^ 2 := by ring
  have hnum : p a * p b * (v a - v b) ^ 2 ≤
      (p a * (v a - vbar) ^ 2 + p b * (v b - vbar) ^ 2) * (p a + p b) := by
    linarith [hid, sq_nonneg (p a * (v a - vbar) + p b * (v b - vbar))]
  have hharm : harmonicPairWeight (p a) (p b) * ((v a - v b) / Real.sqrt 2) ^ 2 ≤
      p a * (v a - vbar) ^ 2 + p b * (v b - vbar) ^ 2 := by
    rw [div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), harmonicPairWeight,
      show (2 * p a * p b) / (p a + p b) * ((v a - v b) ^ 2 / 2) =
        (p a * p b * (v a - v b) ^ 2) / (p a + p b) by ring]
    exact (div_le_iff₀ hp_pos).mpr hnum
  exact hharm.trans hpair_le

/-- **Crossing-Band Harmonic-Mean Probability Floor**: top-2 band `|z_a - z_b| ≤ γ_band` gives `exp(-γ_band)/C`. -/
theorem crossing_band_harmonic_floor {C : ℕ} (z : Fin C → ℝ) (a b : Fin C)
    (hC : 0 < C) (hab : a ≠ b) {γ_band : ℝ} (hγ : 0 ≤ γ_band)
    (htop : ∀ c : Fin C, z c ≤ max (z a) (z b)) (hband : |z a - z b| ≤ γ_band) :
    Real.exp (-γ_band) / (C : ℝ) ≤ vanillaSoftmax z a ∧
    Real.exp (-γ_band) / (C : ℝ) ≤ vanillaSoftmax z b ∧
    Real.exp (-γ_band) / (C : ℝ) ≤
      harmonicPairWeight (vanillaSoftmax z a) (vanillaSoftmax z b) := by
  have _ := hab
  have hC_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC
  set Z : ℝ := ∑ c : Fin C, Real.exp (z c)
  have hZ_pos : 0 < Z := lt_of_lt_of_le (Real.exp_pos (z a))
    (Finset.single_le_sum (fun c _ => (Real.exp_pos (z c)).le) (Finset.mem_univ a))
  have hbound : ∀ x y : Fin C,
      (∀ c : Fin C, z c ≤ max (z x) (z y)) → |z x - z y| ≤ γ_band →
      Real.exp (-γ_band) / (C : ℝ) ≤ vanillaSoftmax z x := by
    intro x y hxy hbd
    have hmax : max (z x) (z y) ≤ z x + γ_band :=
      max_le (by linarith) (by linarith [neg_le_abs (z x - z y)])
    have hZ_le : Z ≤ (C : ℝ) * Real.exp (z x + γ_band) := by
      calc Z ≤ ∑ _ : Fin C, Real.exp (z x + γ_band) :=
            Finset.sum_le_sum fun c _ => Real.exp_le_exp.mpr ((hxy c).trans hmax)
        _ = (C : ℝ) * Real.exp (z x + γ_band) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    unfold vanillaSoftmax; rw [div_le_div_iff₀ hC_pos hZ_pos]
    calc Real.exp (-γ_band) * Z
        ≤ Real.exp (-γ_band) * ((C : ℝ) * Real.exp (z x + γ_band)) :=
          mul_le_mul_of_nonneg_left hZ_le (Real.exp_pos _).le
      _ = Real.exp (z x) * (C : ℝ) := by
          rw [← mul_assoc, mul_comm (Real.exp (-γ_band)) (C : ℝ), mul_assoc, ← Real.exp_add,
            show -γ_band + (z x + γ_band) = z x by ring, mul_comm]
  have ha_ge := hbound a b htop hband
  have hb_ge := hbound b a (fun c => by rw [max_comm]; exact htop c) (by rwa [abs_sub_comm])
  have hpa_pos : 0 < vanillaSoftmax z a := div_pos (Real.exp_pos (z a)) hZ_pos
  have hpb_pos : 0 < vanillaSoftmax z b := div_pos (Real.exp_pos (z b)) hZ_pos
  have hharm_ge : Real.exp (-γ_band) / (C : ℝ) ≤
      harmonicPairWeight (vanillaSoftmax z a) (vanillaSoftmax z b) := by
    unfold harmonicPairWeight; rw [le_div_iff₀ (add_pos hpa_pos hpb_pos)]
    set m : ℝ := Real.exp (-γ_band) / (C : ℝ)
    have hdiff : 2 * vanillaSoftmax z a * vanillaSoftmax z b -
        m * (vanillaSoftmax z a + vanillaSoftmax z b) =
        vanillaSoftmax z a * (vanillaSoftmax z b - m) +
          vanillaSoftmax z b * (vanillaSoftmax z a - m) := by ring
    linarith [hdiff, mul_nonneg hpa_pos.le (sub_nonneg.mpr hb_ge),
      mul_nonneg hpb_pos.le (sub_nonneg.mpr ha_ge)]
  exact ⟨ha_ge, hb_ge, hharm_ge⟩

/-! ## Section 2: §9.2.2 Bound (B0) — Stage-Tube Excess Redundancy Tension & Crossing Curvature -/

/-- Stage-subspace block mean weight `w̄ := (1/k) ∑_{j ∈ B} w_j`. -/
def stageBlockMeanWeight {k d : ℕ} (w : Fin k → EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  (k : ℝ)⁻¹ • ∑ j : Fin k, w j

/-- Squared directional stage-tube radius `d_{ṽ}(W_B, F_π)² := ∑ j, ⟨w_j - w̄, ṽ⟩²`. -/
def stageDirectionalTubeSq {k d : ℕ} (w : Fin k → EuclideanSpace ℝ (Fin d))
    (v_tilde : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∑ j : Fin k, (inner ℝ (w j - stageBlockMeanWeight w) v_tilde) ^ 2

/-- **Exact Stage-Tube Contrast Decomposition**: coherent stage-mean slope + transverse dipole folding. -/
theorem stageTube_contrast_decomposition {k d : ℕ} (hk : 0 < k) (a : Fin k → ℝ)
    (ha : ∑ j : Fin k, a j = 1) (w : Fin k → EuclideanSpace ℝ (Fin d))
    (v_tilde : EuclideanSpace ℝ (Fin d)) (r A_net : ℝ) :
    r * A_net * ∑ j : Fin k, a j * inner ℝ (w j) v_tilde =
      r * A_net * inner ℝ (stageBlockMeanWeight w) v_tilde +
      r * A_net * ∑ j : Fin k, (a j - (k : ℝ)⁻¹) * inner ℝ (w j - stageBlockMeanWeight w) v_tilde := by
  have hk_ne : (k : ℝ) ≠ 0 := (Nat.cast_pos.mpr hk).ne'
  set wbar := stageBlockMeanWeight w
  have hwbar_inner : inner ℝ wbar v_tilde = (k : ℝ)⁻¹ * ∑ j : Fin k, inner ℝ (w j) v_tilde := by
    dsimp [wbar, stageBlockMeanWeight]; rw [real_inner_smul_left, sum_inner]
  have hsum_dev : ∑ j : Fin k, inner ℝ (w j - wbar) v_tilde = 0 := by
    simp_rw [inner_sub_left, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, hwbar_inner]
    rw [← mul_assoc, mul_inv_cancel₀ hk_ne, one_mul, sub_self]
  have hrhs : ∑ j : Fin k, (a j - (k : ℝ)⁻¹) * inner ℝ (w j - wbar) v_tilde =
      (∑ j : Fin k, a j * inner ℝ (w j) v_tilde) - inner ℝ wbar v_tilde := by
    have hpt : ∀ j : Fin k, (a j - (k : ℝ)⁻¹) * inner ℝ (w j - wbar) v_tilde =
        a j * inner ℝ (w j) v_tilde - a j * inner ℝ wbar v_tilde -
          (k : ℝ)⁻¹ * inner ℝ (w j - wbar) v_tilde := fun j => by rw [inner_sub_left]; ring
    simp_rw [hpt]
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ha, one_mul,
      ← Finset.mul_sum, hsum_dev, mul_zero, sub_zero]
  rw [hrhs]; ring

/-- **Bound (B0) — Excess-Tension × Stage-Tube Radius Barrier**. -/
theorem stageTube_excessTension_mul_tubeRadius_ge {k d : ℕ} (hk : 0 < k) (a : Fin k → ℝ)
    (ha : ∑ j : Fin k, a j = 1) (w : Fin k → EuclideanSpace ℝ (Fin d))
    (v_tilde : EuclideanSpace ℝ (Fin d)) {r A_net Δγ_trans : ℝ}
    (hr : 0 < r) (hA : A_net ≠ 0) (hΔ_nn : 0 ≤ Δγ_trans)
    (htrans : Δγ_trans ≤ r * A_net *
      ∑ j : Fin k, (a j - (k : ℝ)⁻¹) * inner ℝ (w j - stageBlockMeanWeight w) v_tilde) :
    (Δγ_trans / (r * A_net)) ^ 2 ≤
      excessRedundancyTension a * stageDirectionalTubeSq w v_tilde := by
  have _ := hk; have _ := ha
  set S : ℝ := ∑ j : Fin k, (a j - (k : ℝ)⁻¹) * inner ℝ (w j - stageBlockMeanWeight w) v_tilde
  have hcs : S ^ 2 ≤ excessRedundancyTension a * stageDirectionalTubeSq w v_tilde := by
    unfold excessRedundancyTension stageDirectionalTubeSq
    exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun j => a j - (k : ℝ)⁻¹) (fun j => inner ℝ (w j - stageBlockMeanWeight w) v_tilde)
  have hΔ_sq : Δγ_trans ^ 2 ≤ (r * A_net) ^ 2 * S ^ 2 := by
    have hpow := pow_le_pow_left₀ hΔ_nn htrans 2; rwa [mul_pow] at hpow
  rw [div_pow, div_le_iff₀ (sq_pos_of_ne_zero (mul_ne_zero hr.ne' hA))]
  calc Δγ_trans ^ 2 ≤ (r * A_net) ^ 2 * S ^ 2 := hΔ_sq
    _ ≤ (r * A_net) ^ 2 * (excessRedundancyTension a * stageDirectionalTubeSq w v_tilde) :=
        mul_le_mul_of_nonneg_left hcs (sq_nonneg _)
    _ = excessRedundancyTension a * stageDirectionalTubeSq w v_tilde * (r * A_net) ^ 2 := by ring

/-- **Bound (B0) — Crossing-Point Curvature & Tension Scaling**. -/
theorem stageTube_crossing_curvature_ge {k d : ℕ} (hk : 0 < k) (a : Fin k → ℝ)
    (ha : ∑ j : Fin k, a j = 1) (w : Fin k → EuclideanSpace ℝ (Fin d))
    (v_tilde : EuclideanSpace ℝ (Fin d)) {r A_net Δγ_trans c_z R₀ norm_x0_sq : ℝ}
    (hr : 0 < r) (hA : A_net ≠ 0) (hΔ_nn : 0 ≤ Δγ_trans)
    (htrans : Δγ_trans ≤ r * A_net *
      ∑ j : Fin k, (a j - (k : ℝ)⁻¹) * inner ℝ (w j - stageBlockMeanWeight w) v_tilde)
    (hc_z : 0 ≤ c_z) (hR₀ : 0 ≤ R₀) (hR₀_le : R₀ ^ 2 ≤ norm_x0_sq)
    (hd_pos : 0 < stageDirectionalTubeSq w v_tilde) :
    c_z * A_net ^ 2 * R₀ ^ 2 * redundancyTension a ≤
      c_z * norm_x0_sq * ∑ j : Fin k, (A_net * a j) ^ 2 ∧
    (c_z * (R₀ * Δγ_trans) ^ 2) / (r ^ 2 * stageDirectionalTubeSq w v_tilde) ≤
      c_z * A_net ^ 2 * R₀ ^ 2 * redundancyTension a := by
  have _ := hR₀
  have hpart1 : c_z * A_net ^ 2 * R₀ ^ 2 * redundancyTension a ≤
      c_z * norm_x0_sq * ∑ j : Fin k, (A_net * a j) ^ 2 := by
    have hsum_eq : ∑ j : Fin k, (A_net * a j) ^ 2 = A_net ^ 2 * redundancyTension a := by
      simp_rw [mul_pow]; rw [← Finset.mul_sum]; rfl
    rw [hsum_eq]
    calc c_z * A_net ^ 2 * R₀ ^ 2 * redundancyTension a
        ≤ c_z * A_net ^ 2 * norm_x0_sq * redundancyTension a :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hR₀_le (mul_nonneg hc_z (sq_nonneg A_net)))
            (cancellationTension_nonneg a)
      _ = c_z * norm_x0_sq * (A_net ^ 2 * redundancyTension a) := by ring
  have hex_le : excessRedundancyTension a ≤ redundancyTension a := by
    have hfloor := cancellationTension_eq_floor_add_dist_sq hk.ne' a ha
    have hinv_nn : (0 : ℝ) ≤ (k : ℝ)⁻¹ := inv_nonneg.mpr (Nat.cast_nonneg k)
    change ∑ j : Fin k, (a j - (k : ℝ)⁻¹) ^ 2 ≤ cancellationTension a; linarith
  have hB0 := (stageTube_excessTension_mul_tubeRadius_ge hk a ha w v_tilde hr hA hΔ_nn htrans).trans
    (mul_le_mul_of_nonneg_right hex_le hd_pos.le)
  rw [div_pow, div_le_iff₀ (sq_pos_of_ne_zero (mul_ne_zero hr.ne' hA))] at hB0
  have hΔ_sq : Δγ_trans ^ 2 ≤
      A_net ^ 2 * redundancyTension a * (r ^ 2 * stageDirectionalTubeSq w v_tilde) := by
    calc Δγ_trans ^ 2 ≤ redundancyTension a * stageDirectionalTubeSq w v_tilde * (r * A_net) ^ 2 := hB0
      _ = A_net ^ 2 * redundancyTension a * (r ^ 2 * stageDirectionalTubeSq w v_tilde) := by ring
  refine ⟨hpart1, ?_⟩
  rw [div_le_iff₀ (mul_pos (sq_pos_of_pos hr) hd_pos)]
  calc c_z * (R₀ * Δγ_trans) ^ 2 = c_z * R₀ ^ 2 * Δγ_trans ^ 2 := by ring
    _ ≤ c_z * R₀ ^ 2 * (A_net ^ 2 * redundancyTension a * (r ^ 2 * stageDirectionalTubeSq w v_tilde)) :=
        mul_le_mul_of_nonneg_left hΔ_sq (mul_nonneg hc_z (sq_nonneg R₀))
    _ = c_z * A_net ^ 2 * R₀ ^ 2 * redundancyTension a * (r ^ 2 * stageDirectionalTubeSq w v_tilde) := by ring

/-! ## Section 3: §9.2.2 Bound (B1) — Geometry-Free Directional Two-Point Dinh-Invariant Product -/

/-- Two-layer ReLU directional logit contrast `∑ j, ã_j ReLU(⟨w_j, x⟩)`. -/
def twoLayerReLUContrast {m d : ℕ} (a_tilde : Fin m → ℝ)
    (w : Fin m → EuclideanSpace ℝ (Fin d)) (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∑ j : Fin m, a_tilde j * Paper.Vanilla.relu (inner ℝ (w j) x)

/-- First-layer Frobenius gradient squared norm `‖x‖² ∑_{⟨w_j, x⟩ > 0} ã_j²` at `x`. -/
def twoLayerReLUGradFrobSq {m d : ℕ} (a_tilde : Fin m → ℝ)
    (w : Fin m → EuclideanSpace ℝ (Fin d)) (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ‖x‖ ^ 2 * ∑ j : Fin m, if 0 < inner ℝ (w j) x then (a_tilde j) ^ 2 else 0

private lemma abs_relu_sub_le (u v : ℝ) :
    |Paper.Vanilla.relu u - Paper.Vanilla.relu v| ≤ |u - v| := by
  unfold Paper.Vanilla.relu
  rcases le_total u 0 with hu | hu <;> rcases le_total v 0 with hv | hv
  · rw [max_eq_right hu, max_eq_right hv, sub_self, abs_zero]; exact abs_nonneg _
  · rw [max_eq_right hu, max_eq_left hv, zero_sub, abs_neg, abs_of_nonneg hv]; linarith [neg_le_abs (u - v)]
  · rw [max_eq_left hu, max_eq_right hv, sub_zero, abs_of_nonneg hu]; linarith [le_abs_self (u - v)]
  · rw [max_eq_left hu, max_eq_left hv]

/-- **Bound (B1) — Geometry-Free Directional Two-Point Dinh-Invariant Product Inequality**. -/
theorem relu_two_point_directional_dinh_product_ge {m d : ℕ}
    (a_tilde : Fin m → ℝ) (w : Fin m → EuclideanSpace ℝ (Fin d))
    (x₀ x_cl v_tilde : EuclideanSpace ℝ (Fin d)) {r R₀ Δγ : ℝ}
    (hx_diff : x_cl - x₀ = r • v_tilde) (hr : 0 < r)
    (hR₀ : 0 ≤ R₀) (hx₀_norm : R₀ ≤ ‖x₀‖) (hxcl_norm : R₀ ≤ ‖x_cl‖)
    (hΔ_nn : 0 ≤ Δγ)
    (hΔ_le : Δγ ≤ twoLayerReLUContrast a_tilde w x_cl - twoLayerReLUContrast a_tilde w x₀) :
    ((Δγ * R₀) / r) ^ 2 ≤
      (∑ j : Fin m, (inner ℝ (w j) v_tilde) ^ 2) *
        (twoLayerReLUGradFrobSq a_tilde w x₀ + twoLayerReLUGradFrobSq a_tilde w x_cl) := by
  let A_act : Finset (Fin m) :=
    Finset.univ.filter fun j : Fin m => 0 < inner ℝ (w j) x₀ ∨ 0 < inner ℝ (w j) x_cl
  let δ : Fin m → ℝ := fun j =>
    Paper.Vanilla.relu (inner ℝ (w j) x_cl) - Paper.Vanilla.relu (inner ℝ (w j) x₀)
  have hcontrast_eq : twoLayerReLUContrast a_tilde w x_cl - twoLayerReLUContrast a_tilde w x₀ =
      ∑ j ∈ A_act, a_tilde j * δ j := by
    unfold twoLayerReLUContrast; rw [← Finset.sum_sub_distrib]
    simp_rw [show ∀ j, a_tilde j * Paper.Vanilla.relu (inner ℝ (w j) x_cl) -
        a_tilde j * Paper.Vanilla.relu (inner ℝ (w j) x₀) = a_tilde j * δ j from fun j => by dsimp [δ]; ring]
    symm; refine Finset.sum_subset (Finset.filter_subset _ _) fun j _ hj_not => ?_
    simp only [A_act, Finset.mem_filter, Finset.mem_univ, true_and, not_or, not_lt] at hj_not
    dsimp [δ, Paper.Vanilla.relu]; rw [max_eq_right hj_not.2, max_eq_right hj_not.1, sub_self, mul_zero]
  have hδ_sq : ∀ j : Fin m, δ j ^ 2 ≤ r ^ 2 * (inner ℝ (w j) v_tilde) ^ 2 := fun j => by
    have h1 := abs_relu_sub_le (inner ℝ (w j) x_cl) (inner ℝ (w j) x₀)
    rw [← inner_sub_right, hx_diff, real_inner_smul_right, abs_mul, abs_of_pos hr] at h1
    have hsq := pow_le_pow_left₀ (abs_nonneg _) h1 2
    rwa [sq_abs, mul_pow, sq_abs] at hsq
  have hΔ_sq : Δγ ^ 2 ≤ (∑ j ∈ A_act, a_tilde j ^ 2) * (∑ j ∈ A_act, δ j ^ 2) :=
    (pow_le_pow_left₀ hΔ_nn (hΔ_le.trans_eq hcontrast_eq) 2).trans
      (Finset.sum_mul_sq_le_sq_mul_sq A_act a_tilde δ)
  have hδ_sum : ∑ j ∈ A_act, δ j ^ 2 ≤ r ^ 2 * ∑ j : Fin m, (inner ℝ (w j) v_tilde) ^ 2 := by
    calc ∑ j ∈ A_act, δ j ^ 2
        ≤ ∑ j ∈ A_act, r ^ 2 * (inner ℝ (w j) v_tilde) ^ 2 := Finset.sum_le_sum fun j _ => hδ_sq j
      _ ≤ ∑ j : Fin m, r ^ 2 * (inner ℝ (w j) v_tilde) ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
            fun j _ _ => mul_nonneg (sq_nonneg _) (sq_nonneg _)
      _ = r ^ 2 * ∑ j : Fin m, (inner ℝ (w j) v_tilde) ^ 2 := (Finset.mul_sum _ _ _).symm
  have ha_sum : ∑ j ∈ A_act, a_tilde j ^ 2 ≤
      (∑ j : Fin m, if 0 < inner ℝ (w j) x₀ then (a_tilde j) ^ 2 else 0) +
      (∑ j : Fin m, if 0 < inner ℝ (w j) x_cl then (a_tilde j) ^ 2 else 0) := by
    rw [← Finset.sum_add_distrib]
    refine (Finset.sum_le_sum fun j hj => ?_).trans
      (Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
        fun j _ _ => add_nonneg (by split_ifs <;> positivity) (by split_ifs <;> positivity))
    simp only [A_act, Finset.mem_filter, Finset.mem_univ, true_and] at hj
    rcases hj with h0 | h1
    · rw [ite_eq_left h0]; linarith [show 0 ≤ (if 0 < inner ℝ (w j) x_cl then (a_tilde j) ^ 2 else 0) by split_ifs <;> positivity]
    · rw [ite_eq_left h1]; linarith [show 0 ≤ (if 0 < inner ℝ (w j) x₀ then (a_tilde j) ^ 2 else 0) by split_ifs <;> positivity]
  have hR₀_sum : R₀ ^ 2 * ∑ j ∈ A_act, a_tilde j ^ 2 ≤
      twoLayerReLUGradFrobSq a_tilde w x₀ + twoLayerReLUGradFrobSq a_tilde w x_cl := by
    unfold twoLayerReLUGradFrobSq
    have hnn₀ : 0 ≤ ∑ j : Fin m, if 0 < inner ℝ (w j) x₀ then (a_tilde j) ^ 2 else 0 :=
      Finset.sum_nonneg fun j _ => by split_ifs <;> positivity
    have hnn_cl : 0 ≤ ∑ j : Fin m, if 0 < inner ℝ (w j) x_cl then (a_tilde j) ^ 2 else 0 :=
      Finset.sum_nonneg fun j _ => by split_ifs <;> positivity
    have hx₀_sq := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hR₀ hx₀_norm 2) hnn₀
    have hxcl_sq := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hR₀ hxcl_norm 2) hnn_cl
    have hdist := (mul_le_mul_of_nonneg_left ha_sum (sq_nonneg R₀)).trans_eq (mul_add _ _ _)
    exact hdist.trans (add_le_add hx₀_sq hxcl_sq)
  rw [div_pow, mul_pow, div_le_iff₀ (sq_pos_of_pos hr)]
  calc Δγ ^ 2 * R₀ ^ 2
      ≤ (∑ j ∈ A_act, a_tilde j ^ 2) * (∑ j ∈ A_act, δ j ^ 2) * R₀ ^ 2 :=
        mul_le_mul_of_nonneg_right hΔ_sq (sq_nonneg R₀)
    _ ≤ (∑ j ∈ A_act, a_tilde j ^ 2) * (r ^ 2 * ∑ j : Fin m, (inner ℝ (w j) v_tilde) ^ 2) * R₀ ^ 2 :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hδ_sum (Finset.sum_nonneg fun j _ => sq_nonneg _)) (sq_nonneg R₀)
    _ = (R₀ ^ 2 * ∑ j ∈ A_act, a_tilde j ^ 2) * (r ^ 2 * ∑ j : Fin m, (inner ℝ (w j) v_tilde) ^ 2) := by ring
    _ ≤ (twoLayerReLUGradFrobSq a_tilde w x₀ + twoLayerReLUGradFrobSq a_tilde w x_cl) *
          (r ^ 2 * ∑ j : Fin m, (inner ℝ (w j) v_tilde) ^ 2) :=
        mul_le_mul_of_nonneg_right hR₀_sum (mul_nonneg (sq_nonneg r) (Finset.sum_nonneg fun j _ => sq_nonneg _))
    _ = (∑ j : Fin m, (inner ℝ (w j) v_tilde) ^ 2) *
          (twoLayerReLUGradFrobSq a_tilde w x₀ + twoLayerReLUGradFrobSq a_tilde w x_cl) * r ^ 2 := by ring

/-! ## Section 4: §9.2.3 Wu–Ma–E Mini-Batch Second-Moment Stability Ceilings -/

/-- **Wu–Ma–E Universal Participation-Ratio Stability Ceiling**. -/
theorem wu_ma_e_participation_ratio_ceiling {m_b : ℕ} {η lam_v rho_eff : ℝ}
    (hη : 0 < η) (hlam : 0 < lam_v) (hm_b : 1 ≤ (m_b : ℝ))
    (hrho_pos : 0 < rho_eff) (hrho_le : rho_eff ≤ 1)
    (hstab : η ^ 2 * ((1 - (m_b : ℝ)⁻¹) * lam_v ^ 2 + (m_b : ℝ)⁻¹ * (lam_v ^ 2 / rho_eff)) ≤
      2 * η * lam_v) :
    η * lam_v / 2 ≤ ((m_b : ℝ) * rho_eff) / ((m_b : ℝ) * rho_eff + 1 - rho_eff) := by
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := lt_of_lt_of_le zero_lt_one hm_b
  have hden_pos : 0 < (m_b : ℝ) * rho_eff + 1 - rho_eff := by linarith [mul_pos hm_pos hrho_pos]
  have hmul_eq : (m_b : ℝ) * rho_eff *
      (η ^ 2 * ((1 - (m_b : ℝ)⁻¹) * lam_v ^ 2 + (m_b : ℝ)⁻¹ * (lam_v ^ 2 / rho_eff))) =
      (η * lam_v) * (η * lam_v * ((m_b : ℝ) * rho_eff + 1 - rho_eff)) := by
    field_simp [hm_pos.ne', hrho_pos.ne']; ring
  have hmul_le : (η * lam_v) * (η * lam_v * ((m_b : ℝ) * rho_eff + 1 - rho_eff)) ≤
      (η * lam_v) * (2 * ((m_b : ℝ) * rho_eff)) := by
    calc (η * lam_v) * (η * lam_v * ((m_b : ℝ) * rho_eff + 1 - rho_eff))
        = (m_b : ℝ) * rho_eff *
            (η ^ 2 * ((1 - (m_b : ℝ)⁻¹) * lam_v ^ 2 + (m_b : ℝ)⁻¹ * (lam_v ^ 2 / rho_eff))) := hmul_eq.symm
      _ ≤ (m_b : ℝ) * rho_eff * (2 * η * lam_v) :=
          mul_le_mul_of_nonneg_left hstab (mul_pos hm_pos hrho_pos).le
      _ = (η * lam_v) * (2 * ((m_b : ℝ) * rho_eff)) := by ring
  have hred := le_of_mul_le_mul_left hmul_le (mul_pos hη hlam)
  rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hden_pos]; linarith

/-- **Wu–Ma–E Single-Sample Directional Pocket Curvature Ceiling**. -/
theorem wu_ma_e_pocket_curvature_ceiling {m_b n : ℕ} {η lam_v mu_i N_pocket sum_mu_sq : ℝ}
    (hη : 0 < η) (hn : 0 < (n : ℝ)) (hm_b : 1 ≤ (m_b : ℝ))
    (hmu_pos : 0 < mu_i) (hN_pos : 0 < N_pocket)
    (hlam : lam_v = (N_pocket / (n : ℝ)) * mu_i) (hsum_sq : mu_i ^ 2 ≤ sum_mu_sq)
    (hstab : η ^ 2 * ((1 - (m_b : ℝ)⁻¹) * lam_v ^ 2 + ((m_b : ℝ) * (n : ℝ))⁻¹ * sum_mu_sq) ≤
      2 * η * lam_v) :
    mu_i ≤ (2 * (m_b : ℝ) * N_pocket) /
        (η * (1 + ((m_b : ℝ) - 1) * (N_pocket ^ 2 / (n : ℝ)))) ∧
    mu_i ≤ (2 * (m_b : ℝ) * N_pocket) / η := by
  have _ := hN_pos
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := lt_of_lt_of_le zero_lt_one hm_b
  have hstab_mu : η ^ 2 * ((1 - (m_b : ℝ)⁻¹) * lam_v ^ 2 + ((m_b : ℝ) * (n : ℝ))⁻¹ * mu_i ^ 2) ≤
      2 * η * lam_v :=
    (mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (mul_le_mul_of_nonneg_left hsum_sq (inv_nonneg.mpr (mul_pos hm_pos hn).le)))
      (sq_nonneg η)).trans hstab
  rw [hlam] at hstab_mu
  have hlhs_eq : (m_b : ℝ) * (n : ℝ) *
      (η ^ 2 * ((1 - (m_b : ℝ)⁻¹) * ((N_pocket / (n : ℝ)) * mu_i) ^ 2 +
        ((m_b : ℝ) * (n : ℝ))⁻¹ * mu_i ^ 2)) =
      (η * mu_i) * (mu_i * (η * (1 + ((m_b : ℝ) - 1) * (N_pocket ^ 2 / (n : ℝ))))) := by
    field_simp [hm_pos.ne', hn.ne']; ring
  have hrhs_eq : (m_b : ℝ) * (n : ℝ) * (2 * η * ((N_pocket / (n : ℝ)) * mu_i)) =
      (η * mu_i) * (2 * (m_b : ℝ) * N_pocket) := by field_simp [hn.ne']
  have hmul : (η * mu_i) * (mu_i * (η * (1 + ((m_b : ℝ) - 1) * (N_pocket ^ 2 / (n : ℝ))))) ≤
      (η * mu_i) * (2 * (m_b : ℝ) * N_pocket) := by
    rw [← hlhs_eq, ← hrhs_eq]; exact mul_le_mul_of_nonneg_left hstab_mu (mul_pos hm_pos hn).le
  have hred := le_of_mul_le_mul_left hmul (mul_pos hη hmu_pos)
  have hden_ge : 1 ≤ 1 + ((m_b : ℝ) - 1) * (N_pocket ^ 2 / (n : ℝ)) := by
    linarith [mul_nonneg (sub_nonneg.mpr hm_b) (div_nonneg (sq_nonneg N_pocket) hn.le)]
  have hden_pos : 0 < η * (1 + ((m_b : ℝ) - 1) * (N_pocket ^ 2 / (n : ℝ))) :=
    mul_pos hη (lt_of_lt_of_le zero_lt_one hden_ge)
  have hbound1 : mu_i ≤ (2 * (m_b : ℝ) * N_pocket) /
      (η * (1 + ((m_b : ℝ) - 1) * (N_pocket ^ 2 / (n : ℝ)))) := (le_div_iff₀ hden_pos).mpr hred
  refine ⟨hbound1, hbound1.trans ?_⟩
  rw [div_le_div_iff₀ hden_pos hη]
  calc (2 * (m_b : ℝ) * N_pocket) * η = (2 * (m_b : ℝ) * N_pocket) * (η * 1) := by ring
    _ ≤ (2 * (m_b : ℝ) * N_pocket) * (η * (1 + ((m_b : ℝ) - 1) * (N_pocket ^ 2 / (n : ℝ)))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hden_ge hη.le) (by positivity)

/-- **Wu–Ma–E Redundancy-Tension Ceiling & Stage-Tube Expansion Lower Bound**. -/
theorem wu_ma_e_redundancyTension_and_stageTube_bounds {k m_b : ℕ} (a : Fin k → ℝ)
    {η k_eff mu_0 c_z A_net R₀ Δγ_trans r d_v_sq : ℝ}
    (hη : 0 < η) (hm_b : 0 < (m_b : ℝ)) (hk_eff : 0 < k_eff)
    (hc_z : 0 < c_z) (hA : A_net ≠ 0) (hR₀ : 0 < R₀) (hr : 0 < r) (hdv : 0 ≤ d_v_sq)
    (hmu : mu_0 ≤ (2 * (m_b : ℝ) * k_eff) / η)
    (hcurv : c_z * A_net ^ 2 * R₀ ^ 2 * redundancyTension a ≤ mu_0)
    (hB0 : (Δγ_trans / (r * A_net)) ^ 2 ≤ redundancyTension a * d_v_sq) :
    redundancyTension a ≤ (2 * (m_b : ℝ) * k_eff) / (η * c_z * A_net ^ 2 * R₀ ^ 2) ∧
    (η * c_z * (R₀ * Δγ_trans) ^ 2) / (2 * (m_b : ℝ) * k_eff * r ^ 2) ≤ d_v_sq := by
  have hA_sq : 0 < A_net ^ 2 := sq_pos_of_ne_zero hA
  have hden1 : 0 < η * c_z * A_net ^ 2 * R₀ ^ 2 := by positivity
  have hτ_le : redundancyTension a ≤ (2 * (m_b : ℝ) * k_eff) / (η * c_z * A_net ^ 2 * R₀ ^ 2) := by
    have h1 := hcurv.trans hmu
    rw [le_div_iff₀ hη] at h1; rw [le_div_iff₀ hden1]
    calc redundancyTension a * (η * c_z * A_net ^ 2 * R₀ ^ 2)
        = c_z * A_net ^ 2 * R₀ ^ 2 * redundancyTension a * η := by ring
      _ ≤ 2 * (m_b : ℝ) * k_eff := h1
  have hden2 : 0 < 2 * (m_b : ℝ) * k_eff * r ^ 2 := by positivity
  have hcomb : Δγ_trans ^ 2 / (r * A_net) ^ 2 ≤
      (2 * (m_b : ℝ) * k_eff * d_v_sq) / (η * c_z * A_net ^ 2 * R₀ ^ 2) := by
    calc Δγ_trans ^ 2 / (r * A_net) ^ 2 = (Δγ_trans / (r * A_net)) ^ 2 := (div_pow _ _ 2).symm
      _ ≤ redundancyTension a * d_v_sq := hB0
      _ ≤ ((2 * (m_b : ℝ) * k_eff) / (η * c_z * A_net ^ 2 * R₀ ^ 2)) * d_v_sq :=
          mul_le_mul_of_nonneg_right hτ_le hdv
      _ = (2 * (m_b : ℝ) * k_eff * d_v_sq) / (η * c_z * A_net ^ 2 * R₀ ^ 2) := by ring
  rw [div_le_div_iff₀ (sq_pos_of_ne_zero (mul_ne_zero hr.ne' hA)) hden1] at hcomb
  have hmul : A_net ^ 2 * (η * c_z * (R₀ * Δγ_trans) ^ 2) ≤
      A_net ^ 2 * (d_v_sq * (2 * (m_b : ℝ) * k_eff * r ^ 2)) := by
    calc A_net ^ 2 * (η * c_z * (R₀ * Δγ_trans) ^ 2) = Δγ_trans ^ 2 * (η * c_z * A_net ^ 2 * R₀ ^ 2) := by ring
      _ ≤ 2 * (m_b : ℝ) * k_eff * d_v_sq * (r * A_net) ^ 2 := hcomb
      _ = A_net ^ 2 * (d_v_sq * (2 * (m_b : ℝ) * k_eff * r ^ 2)) := by ring
  exact ⟨hτ_le, (div_le_iff₀ hden2).mpr (le_of_mul_le_mul_left hmul hA_sq)⟩

/-- **Wu–Ma–E Directional Weight-Norm Floor**. -/
theorem wu_ma_e_directional_weight_norm_floor {m_b : ℕ}
    {η k_eff c_z0 c_zcl G0_sq Gcl_sq Δγ R₀ r dir_norm_sq : ℝ}
    (hη : 0 < η) (hm_b : 0 < (m_b : ℝ)) (hk_eff : 0 < k_eff)
    (hc_z0 : 0 < c_z0) (hc_zcl : 0 < c_zcl) (hr : 0 < r) (hdir_nn : 0 ≤ dir_norm_sq)
    (h0 : c_z0 * G0_sq ≤ (2 * (m_b : ℝ) * k_eff) / η)
    (hcl : c_zcl * Gcl_sq ≤ (2 * (m_b : ℝ) * k_eff) / η)
    (hB1 : ((Δγ * R₀) / r) ^ 2 ≤ dir_norm_sq * (G0_sq + Gcl_sq)) :
    (η * (R₀ * Δγ) ^ 2) / (2 * (m_b : ℝ) * k_eff * (c_z0⁻¹ + c_zcl⁻¹) * r ^ 2) ≤
      dir_norm_sq := by
  have hG_le : ∀ {c G : ℝ}, 0 < c → c * G ≤ (2 * (m_b : ℝ) * k_eff) / η →
      G ≤ ((2 * (m_b : ℝ) * k_eff) / η) * c⁻¹ := fun {c G} hc hle => by
    calc G = c⁻¹ * (c * G) := (inv_mul_cancel_left₀ hc.ne' G).symm
      _ ≤ c⁻¹ * ((2 * (m_b : ℝ) * k_eff) / η) := mul_le_mul_of_nonneg_left hle (inv_pos.mpr hc).le
      _ = ((2 * (m_b : ℝ) * k_eff) / η) * c⁻¹ := mul_comm _ _
  have hsum : G0_sq + Gcl_sq ≤ (2 * (m_b : ℝ) * k_eff * (c_z0⁻¹ + c_zcl⁻¹)) / η :=
    (add_le_add (hG_le hc_z0 h0) (hG_le hc_zcl hcl)).trans_eq (by ring)
  have h1 : (Δγ * R₀) ^ 2 / r ^ 2 ≤
      (dir_norm_sq * (2 * (m_b : ℝ) * k_eff * (c_z0⁻¹ + c_zcl⁻¹))) / η :=
    ((div_pow _ _ 2).symm.trans_le (hB1.trans (mul_le_mul_of_nonneg_left hsum hdir_nn))).trans_eq
      (by ring)
  rw [div_le_div_iff₀ (sq_pos_of_pos hr) hη] at h1
  have hden_pos : 0 < 2 * (m_b : ℝ) * k_eff * (c_z0⁻¹ + c_zcl⁻¹) * r ^ 2 := by
    have := add_pos (inv_pos.mpr hc_z0) (inv_pos.mpr hc_zcl); positivity
  rw [div_le_iff₀ hden_pos]
  calc η * (R₀ * Δγ) ^ 2 = (Δγ * R₀) ^ 2 * η := by ring
    _ ≤ dir_norm_sq * (2 * (m_b : ℝ) * k_eff * (c_z0⁻¹ + c_zcl⁻¹)) * r ^ 2 := h1
    _ = dir_norm_sq * (2 * (m_b : ℝ) * k_eff * (c_z0⁻¹ + c_zcl⁻¹) * r ^ 2) := by ring

/-! ## Section 5: §9.3 Kink-Exact Euler Norm Budget, Cluster-Constant Minimizer, & Delay Bounds -/

/-- **Kink-Exact ReLU Euler Identity**: `z * 1_{z > 0} = ReLU(z)` everywhere on `ℝ`. -/
theorem relu_kink_exact_euler_identity (z : ℝ) :
    z * (if 0 < z then (1 : ℝ) else 0) = Paper.Vanilla.relu z := by
  unfold Paper.Vanilla.relu; split_ifs with h
  · rw [mul_one, max_eq_left h.le]
  · rw [mul_zero, eq_comm, max_eq_right (not_lt.mp h)]

/-- **Exact One-Step Frobenius Euler Norm Budget**: `‖W - η g‖² - ‖W‖² = -2 η ⟨W, g⟩ + η² ‖g‖²`. -/
theorem euler_frobenius_step_norm_budget {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (W g : E) (η : ℝ) :
    ‖W - η • g‖ ^ 2 - ‖W‖ ^ 2 = -2 * η * inner ℝ W g + η ^ 2 * ‖g‖ ^ 2 := by
  rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]; ring

/-- **Cluster-Constant CE Minimizer Zero Euler Supply**. -/
theorem cluster_constant_ce_minimizer_zero_euler_supply {n C : ℕ}
    (S_cl : Finset (Fin n)) (y : Fin n → Fin C) (f_star : Fin C → ℝ)
    (hfreq : ∀ k : Fin C,
      ((S_cl.filter (fun i => y i = k)).card : ℝ) = (S_cl.card : ℝ) * vanillaSoftmax f_star k) :
    ∑ i ∈ S_cl, (f_star (y i) - ∑ k : Fin C, vanillaSoftmax f_star k * f_star k) = 0 := by
  have hpt : ∀ i : Fin n, f_star (y i) = ∑ k : Fin C, if y i = k then f_star k else 0 := by
    intro i; rw [Finset.sum_eq_single (y i)]
    · simp
    · intro k _ hne; simp [Ne.symm hne]
    · intro hmem; exact absurd (Finset.mem_univ (y i)) hmem
  have hsum_y : ∑ i ∈ S_cl, f_star (y i) =
      (S_cl.card : ℝ) * ∑ k : Fin C, vanillaSoftmax f_star k * f_star k := by
    calc ∑ i ∈ S_cl, f_star (y i)
        = ∑ i ∈ S_cl, ∑ k : Fin C, if y i = k then f_star k else 0 := Finset.sum_congr rfl fun i _ => hpt i
      _ = ∑ k : Fin C, ∑ i ∈ S_cl, if y i = k then f_star k else 0 := Finset.sum_comm
      _ = ∑ k : Fin C, ∑ _ ∈ S_cl.filter (fun i => y i = k), f_star k :=
          Finset.sum_congr rfl fun k _ => by rw [← Finset.sum_filter]
      _ = ∑ k : Fin C, ((S_cl.filter (fun i => y i = k)).card : ℝ) * f_star k :=
          Finset.sum_congr rfl fun k _ => by rw [Finset.sum_const, nsmul_eq_mul]
      _ = ∑ k : Fin C, ((S_cl.card : ℝ) * vanillaSoftmax f_star k) * f_star k :=
          Finset.sum_congr rfl fun k _ => by rw [hfreq k]
      _ = (S_cl.card : ℝ) * ∑ k : Fin C, vanillaSoftmax f_star k * f_star k := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [Finset.sum_sub_distrib, hsum_y, Finset.sum_const, nsmul_eq_mul, sub_self]

/-- **Identity A — Exact Softmax Logit-Hessian Inverse Action on CE Residual**. -/
theorem softmax_logit_hessian_inverse_residual {C : ℕ} (p : Fin C → ℝ) (y : Fin C)
    (hp_sum : ∑ c : Fin C, p c = 1) (hpy : 0 < p y) :
    let u : Fin C → ℝ := fun c => if c = y then -(p y)⁻¹ else 0
    let res : Fin C → ℝ := fun c => p c - (if c = y then 1 else 0)
    (∀ c : Fin C, p c * (u c - ∑ k : Fin C, p k * u k) = res c) ∧
    (∑ c : Fin C, u c * res c = (1 - p y) / p y) := by
  have _ := hp_sum; intro u res
  have hpu : ∑ k : Fin C, p k * u k = -1 := by
    rw [Finset.sum_eq_single y]
    · dsimp [u]; rw [ite_eq_left rfl, mul_neg, mul_inv_cancel₀ hpy.ne']
    · intro k _ hky; dsimp [u]; rw [ite_eq_right hky, mul_zero]
    · intro hy_mem; exact absurd (Finset.mem_univ y) hy_mem
  refine ⟨fun c => ?_, ?_⟩
  · rw [hpu]; by_cases hcy : c = y
    · subst hcy; dsimp [u, res]; rw [ite_eq_left rfl, ite_eq_left rfl, mul_sub, mul_neg, mul_inv_cancel₀ hpy.ne']; ring
    · dsimp [u, res]; rw [ite_eq_right hcy, ite_eq_right hcy]; ring
  · rw [Finset.sum_eq_single y]
    · dsimp [u, res]; rw [ite_eq_left rfl, ite_eq_left rfl, div_eq_mul_inv]; ring
    · intro c _ hcy; dsimp [u]; rw [ite_eq_right hcy, zero_mul]
    · intro hy_mem; exact absurd (Finset.mem_univ y) hy_mem

/-- **Memorization Frobenius Euler Delay Lower Bound**. -/
theorem memorization_frobenius_delay_lower_bound {Q T : ℕ} (dir_sq : Fin Q → ℝ)
    {K_dir_sq S_V_op W_0_sq W_T_sq η R_univ : ℝ}
    (hη : 0 < η) (hR : 0 < R_univ) (hSV : 0 < S_V_op)
    (hdir : ∀ q : Fin Q, K_dir_sq ≤ dir_sq q)
    (hframe : ∑ q : Fin Q, dir_sq q ≤ S_V_op * W_T_sq)
    (hbudget : W_T_sq - W_0_sq ≤ (T : ℝ) * (η * R_univ)) :
    ((Q : ℝ) / S_V_op) * K_dir_sq ≤ W_T_sq ∧
    (((Q : ℝ) / S_V_op) * K_dir_sq - W_0_sq) / R_univ ≤ η * (T : ℝ) := by
  have _ := hη
  have hQ_sum : (Q : ℝ) * K_dir_sq ≤ S_V_op * W_T_sq := by
    calc (Q : ℝ) * K_dir_sq = ∑ _ : Fin Q, K_dir_sq := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ ≤ ∑ q : Fin Q, dir_sq q := Finset.sum_le_sum fun q _ => hdir q
      _ ≤ S_V_op * W_T_sq := hframe
  have hWT : ((Q : ℝ) / S_V_op) * K_dir_sq ≤ W_T_sq := by
    rw [show ((Q : ℝ) / S_V_op) * K_dir_sq = ((Q : ℝ) * K_dir_sq) / S_V_op by ring, div_le_iff₀ hSV]
    linarith [mul_comm S_V_op W_T_sq]
  refine ⟨hWT, ?_⟩
  rw [div_le_iff₀ hR]
  calc ((Q : ℝ) / S_V_op) * K_dir_sq - W_0_sq ≤ W_T_sq - W_0_sq := by linarith
    _ ≤ (T : ℝ) * (η * R_univ) := hbudget
    _ = η * (T : ℝ) * R_univ := by ring

end
end
end Paper.CoherentFitting
