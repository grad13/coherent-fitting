module

public import Paper.Math.Kronecker.TanhLinearization
import Mathlib.Tactic

/-!
# Chapter 1 — `ReLU` Projective CC-Fiber Identification & Half-Space Drift (`G1-B.2`)

`ReLU` projective CC-fiber identification, zero gate-discrepancy outside the `γ`-slab,
parity-symmetric half-space drift, and dead-cone converse
(`theorem_G1B_part2_relu_projective_fiber_and_halfspace`), publicly re-exporting
`Paper.Math.Kronecker.TanhLinearization`.
-/

namespace Paper.Ch1

open Paper.Vanilla
open scoped BigOperators InnerProductSpace

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Theorem G1-B.2 — `ReLU` Projective Fiber, Zero Gate-Discrepancy & Half-Spaces -/

/-- Positive `1`-homogeneity of `Paper.Vanilla.relu`: `relu (α * z) = α * relu z` for `0 ≤ α`. -/
lemma relu_pos_homog {α : ℝ} (hα : 0 ≤ α) (z : ℝ) :
    relu (α * z) = α * relu z := by
  unfold relu
  rw [mul_max_of_nonneg z 0 hα, mul_zero]

/-- **Theorem G1-B.2 (`ReLU` Projective CC Fiber Identification Under Unequal Norms, Zero Gate
Discrepancy Outside the `γ`-Slab, Parity-Symmetric Half-Space Invariance & Dead-Cone Converse)**:
1. **Exact projective CC fiber identification (`‖w_1‖ ≠ ‖w_2‖`)**: For any `k` units `(v_j, w_j)`
   with `w_j ≠ 0`, setting `w_hat j := ‖w_j‖⁻¹ • w_j` (`‖w_hat j‖ = 1`) and projective readouts
   `v_tilde j := ‖w_j‖ • v_j` preserves the represented function **identically** at every input
   `x : E` (`∑_j relu ⟪w_j, x⟫ • v_j = ∑_j relu ⟪w_hat j, x⟫ • v_tilde j`) and preserves active
   gates (`0 < ⟪w_j, x⟫ ↔ 0 < ⟪w_hat j, x⟫`), regardless of unequal norms `‖w_1‖ ≠ ‖w_2‖`;
2. **`0`-homogeneous gate agreement outside the thin `γ`-slab**: Whenever each `w_j` lies in the
   `γ`-cone around `u` (`‖u‖ = 1`, `0 < ⟪w_j, u⟫`, `‖w_j - ⟪w_j, u⟫ • u‖ ≤ γ * ⟪w_j, u⟫`), the
   unit-sphere directions satisfy `‖w_hat j - w_hat ℓ‖² ≤ 8 * γ²`, and for **every** sample `x`
   outside the `γ`-slab (`γ * ‖x‖ < |⟪u, x⟫|`), **all `k` units share the exact same ReLU gate**
   `(if 0 < ⟪w_j, x⟫ then (1 : ℝ) else 0) = (if 0 < ⟪u, x⟫ then (1 : ℝ) else 0)` with **zero**
   derivative error (`ε_s = 0`), even for arbitrarily unequal unit norms `‖w_1‖ ≠ ‖w_2‖`;
3. **Exact parity-symmetric `ReLU` half-space drift invariance at `t = 0`**: On any paired
   antisymmetric residual sample `{ (x_i, ψ_i), (-x_i, -ψ_i) }` avoiding exact hyperplane ties
   (`⟪w, x_i⟫ ≠ 0`), **every** `w : E` (even mutually orthogonal `w_j(0) ⊥ w_ℓ(0)` or obtuse
   `⟪w_j(0), b⟫ < 0`) receives the **exact same** coherent half-space drift `(1 / 2) • b`;
4. **General asymmetric disagreement-wedge bound & dead-cone obstruction converse**:
   - On general data, `‖b_relu(w) - b_relu(u)‖` is bounded by the indicator-disagreement wedge sum;
   - Conversely, if `∀ i, ⟪w_0, x_i⟫ ≤ 0` (dead half-space initialization), `relu ⟪w_0, x_i⟫ = 0`
     and `(0 < ⟪w_0, x_i⟫)` is false on every sample, so both `v` and `w` ReLU gradients vanish. -/
theorem theorem_G1B_part2_relu_projective_fiber_and_halfspace
    {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {k n : ℕ} (v : Fin k → F) (w : Fin k → E) (hw_ne : ∀ j : Fin k, w j ≠ 0)
    {u : E} {γ : ℝ} (hu : ‖u‖ = 1) (hγ_nn : 0 ≤ γ)
    (hβ : ∀ j : Fin k, 0 < @inner ℝ E _ (w j) u)
    (hcone : ∀ j : Fin k, ‖w j - (@inner ℝ E _ (w j) u) • u‖ ≤ γ * @inner ℝ E _ (w j) u)
    -- Data parameters for parts (3)-(4)
    (μ : Fin n → ℝ) (hμ_nn : ∀ i : Fin n, 0 ≤ μ i)
    (x : Fin n → E) (ψ : Fin n → ℝ) :
    let w_hat : Fin k → E := fun j => ‖w j‖⁻¹ • w j
    let v_tilde : Fin k → F := fun j => ‖w j‖ • v j
    let b_full : E := ∑ i : Fin n, (μ i * ψ i) • x i
    let b_relu : E → E := fun w_dir =>
      ∑ i : Fin n, (μ i * (if 0 < @inner ℝ E _ w_dir (x i) then (1 : ℝ) else 0) * ψ i) • x i
    -- (1) Exact projective CC fiber identification on (v_tilde, w_hat) with unequal norms
    ((∀ j : Fin k, ‖w_hat j‖ = 1) ∧
      (∀ x_pt : E,
        ∑ j : Fin k, relu (@inner ℝ E _ (w j) x_pt) • v j =
          ∑ j : Fin k, relu (@inner ℝ E _ (w_hat j) x_pt) • v_tilde j) ∧
      (∀ (j : Fin k) (x_pt : E),
        0 < @inner ℝ E _ (w j) x_pt ↔ 0 < @inner ℝ E _ (w_hat j) x_pt)) ∧
    -- (2) Unit-sphere Euclidean convergence & exact zero gate-discrepancy outside γ-slab
    ((∀ j l : Fin k, ‖w_hat j - w_hat l‖ ^ 2 ≤ 8 * γ ^ 2) ∧
      (∀ (j : Fin k) (x_pt : E), γ * ‖x_pt‖ < |@inner ℝ E _ u x_pt| →
        (if 0 < @inner ℝ E _ (w j) x_pt then (1 : ℝ) else 0) =
          (if 0 < @inner ℝ E _ u x_pt then (1 : ℝ) else 0))) ∧
    -- (3) Exact parity-symmetric ReLU half-space drift identity = (1/2) • b_full for ANY w
    (∀ w_any : E, (∀ i : Fin n, @inner ℝ E _ w_any (x i) ≠ 0) →
      (1 / 2 : ℝ) • ∑ i : Fin n, μ i •
        (((if 0 < @inner ℝ E _ w_any (x i) then (1 : ℝ) else 0) * ψ i) • x i +
          ((if 0 < @inner ℝ E _ w_any (-(x i)) then (1 : ℝ) else 0) * (-ψ i)) • (-(x i))) =
        (1 / 2 : ℝ) • b_full) ∧
    -- (4) General disagreement-wedge bound & dead-cone zero-gradient converse
    ((∀ w_any : E,
        ‖b_relu w_any - b_relu u‖ ≤
          ∑ i : Fin n,
            μ i * |(if 0 < @inner ℝ E _ w_any (x i) then (1 : ℝ) else 0) -
              (if 0 < @inner ℝ E _ u (x i) then (1 : ℝ) else 0)| * |ψ i| * ‖x i‖) ∧
      (∀ w_dead : E, (∀ i : Fin n, @inner ℝ E _ w_dead (x i) ≤ 0) →
        ∀ i : Fin n, relu (@inner ℝ E _ w_dead (x i)) = 0 ∧
          (if 0 < @inner ℝ E _ w_dead (x i) then (1 : ℝ) else 0) = 0)) := by
  intro w_hat v_tilde b_full b_relu
  have hnw_pos : ∀ j : Fin k, 0 < ‖w j‖ := fun j => norm_pos_iff.mpr (hw_ne j)
  -- Part 1: Projective CC fiber identification
  have hwh_unit : ∀ j : Fin k, ‖w_hat j‖ = 1 := fun j => by
    dsimp [w_hat]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (hnw_pos j)),
      inv_mul_cancel₀ (hnw_pos j).ne']
  have hfunc_eq : ∀ x_pt : E,
      ∑ j : Fin k, relu (@inner ℝ E _ (w j) x_pt) • v j =
        ∑ j : Fin k, relu (@inner ℝ E _ (w_hat j) x_pt) • v_tilde j := fun x_pt => by
    refine Finset.sum_congr rfl fun j _ => ?_
    have hw_eq : w j = ‖w j‖ • w_hat j := by
      dsimp [w_hat]
      rw [smul_smul, mul_inv_cancel₀ (hnw_pos j).ne', one_smul]
    conv_lhs => rw [hw_eq]
    rw [real_inner_smul_left, relu_pos_homog (hnw_pos j).le, mul_comm (‖w j‖), mul_smul]
  have hgate_iff : ∀ (j : Fin k) (x_pt : E),
      0 < @inner ℝ E _ (w j) x_pt ↔ 0 < @inner ℝ E _ (w_hat j) x_pt := fun j x_pt => by
    dsimp [w_hat]
    rw [real_inner_smul_left]
    exact ⟨fun h => mul_pos (inv_pos.mpr (hnw_pos j)) h,
      fun h => by
        have := mul_pos (hnw_pos j) h
        rwa [← mul_assoc, mul_inv_cancel₀ (hnw_pos j).ne', one_mul] at this⟩
  -- Part 2a: Unit-sphere pairwise Euclidean distance ‖w_hat j - w_hat l‖² ≤ 8 * γ²
  have hsphere_single : ∀ j : Fin k, ‖w_hat j - u‖ ^ 2 ≤ 2 * γ ^ 2 := fun j => by
    obtain ⟨_, hsq, _⟩ := unit_orth_decomp hu (w j)
    have hnw2_pos : 0 < ‖w j‖ ^ 2 := sq_pos_of_pos (hnw_pos j)
    have htube : 1 - (@inner ℝ E _ (w j) u / ‖w j‖) ^ 2 ≤ γ ^ 2 := by
      rw [div_pow, one_sub_div hnw2_pos.ne', div_le_iff₀ hnw2_pos]
      have he_sq := pow_le_pow_left₀ (norm_nonneg _) (hcone j) 2
      nlinarith [hsq, he_sq, sq_nonneg γ, sq_nonneg ‖w j - (@inner ℝ E _ (w j) u) • u‖]
    have hexp : ‖w_hat j - u‖ ^ 2 = 2 * (1 - @inner ℝ E _ (w j) u / ‖w j‖) := by
      rw [norm_sub_sq_real, hwh_unit j, hu]
      dsimp [w_hat]
      rw [real_inner_smul_left]
      ring
    have hc_pos : 0 < @inner ℝ E _ (w j) u / ‖w j‖ := div_pos (hβ j) (hnw_pos j)
    have h1mc : 1 - @inner ℝ E _ (w j) u / ‖w j‖ ≤ 1 - (@inner ℝ E _ (w j) u / ‖w j‖) ^ 2 := by
      nlinarith [hc_pos, sq_nonneg (1 - @inner ℝ E _ (w j) u / ‖w j‖)]
    nlinarith
  have hsphere_pair : ∀ j l : Fin k, ‖w_hat j - w_hat l‖ ^ 2 ≤ 8 * γ ^ 2 := fun j l => by
    have htri : ‖w_hat j - w_hat l‖ ≤ ‖w_hat j - u‖ + ‖w_hat l - u‖ := by
      have h1 : w_hat j - w_hat l = (w_hat j - u) - (w_hat l - u) := by abel
      rw [h1]
      exact norm_sub_le _ _
    have hsq1 := pow_le_pow_left₀ (norm_nonneg _) htri 2
    have h2ab : (‖w_hat j - u‖ + ‖w_hat l - u‖) ^ 2 ≤
        2 * ‖w_hat j - u‖ ^ 2 + 2 * ‖w_hat l - u‖ ^ 2 := by
      nlinarith [sq_nonneg (‖w_hat j - u‖ - ‖w_hat l - u‖)]
    linarith [hsq1, h2ab, hsphere_single j, hsphere_single l]
  -- Part 2b: Exact zero gate discrepancy outside the γ-slab (even for unequal norms!)
  have hgate_slab : ∀ (j : Fin k) (x_pt : E), γ * ‖x_pt‖ < |@inner ℝ E _ u x_pt| →
      (if 0 < @inner ℝ E _ (w j) x_pt then (1 : ℝ) else 0) =
        (if 0 < @inner ℝ E _ u x_pt then (1 : ℝ) else 0) := by
    intro j x_pt hslab
    set β_j := @inner ℝ E _ (w j) u
    set e_j := w j - β_j • u
    have hw_split : @inner ℝ E _ (w j) x_pt = β_j * @inner ℝ E _ u x_pt + @inner ℝ E _ e_j x_pt := by
      have hwj : w j = β_j • u + e_j := by simp [e_j]
      conv_lhs => rw [hwj]
      rw [inner_add_left, real_inner_smul_left]
    have he_abs : |@inner ℝ E _ e_j x_pt| ≤ γ * β_j * ‖x_pt‖ := by
      calc |@inner ℝ E _ e_j x_pt|
          ≤ ‖e_j‖ * ‖x_pt‖ := abs_real_inner_le_norm e_j x_pt
        _ ≤ (γ * β_j) * ‖x_pt‖ := mul_le_mul_of_nonneg_right (hcone j) (norm_nonneg x_pt)
        _ = γ * β_j * ‖x_pt‖ := by ring
    rcases lt_or_ge 0 (@inner ℝ E _ u x_pt) with hpos | hnonpos
    · rw [abs_of_pos hpos] at hslab
      have hmul := mul_lt_mul_of_pos_left hslab (hβ j)
      have hlo := (abs_le.mp he_abs).1
      have hw_pos : 0 < @inner ℝ E _ (w j) x_pt := by nlinarith [hw_split, hmul, hlo]
      simp [hpos, hw_pos]
    · have hneg : @inner ℝ E _ u x_pt < 0 := by
        rcases eq_or_lt_of_le hnonpos with heq | hlt
        · rw [heq, abs_zero] at hslab
          exfalso
          have hnn := mul_nonneg hγ_nn (norm_nonneg x_pt)
          linarith only [hslab, hnn]
        · exact hlt
      rw [abs_of_neg hneg] at hslab
      have hmul := mul_lt_mul_of_pos_left hslab (hβ j)
      have hhi := (abs_le.mp he_abs).2
      have hw_neg : @inner ℝ E _ (w j) x_pt < 0 := by nlinarith [hw_split, hmul, hhi]
      have hnot_u : ¬ (0 < @inner ℝ E _ u x_pt) := not_lt.mpr hneg.le
      have hnot_w : ¬ (0 < @inner ℝ E _ (w j) x_pt) := not_lt.mpr hw_neg.le
      simp [hnot_u, hnot_w]
  -- Part 3: Exact parity-symmetric ReLU half-space drift invariance
  have hparity : ∀ w_any : E, (∀ i : Fin n, @inner ℝ E _ w_any (x i) ≠ 0) →
      (1 / 2 : ℝ) • ∑ i : Fin n, μ i •
        (((if 0 < @inner ℝ E _ w_any (x i) then (1 : ℝ) else 0) * ψ i) • x i +
          ((if 0 < @inner ℝ E _ w_any (-(x i)) then (1 : ℝ) else 0) * (-ψ i)) • (-(x i))) =
        (1 / 2 : ℝ) • b_full := by
    intro w_any hne_tie
    congr 1
    dsimp [b_full]
    refine Finset.sum_congr rfl fun i _ => ?_
    rcases lt_or_gt_of_ne (hne_tie i) with hlt | hgt
    · have h1 : ¬ (0 < @inner ℝ E _ w_any (x i)) := not_lt.mpr hlt.le
      have h2 : 0 < @inner ℝ E _ w_any (-(x i)) := by
        rw [inner_neg_right]; linarith only [hlt]
      simp only [h1, h2, ↓reduceIte, zero_mul, zero_smul, zero_add, one_mul,
        smul_neg, neg_smul, neg_neg, smul_smul]
    · have h2 : ¬ (0 < @inner ℝ E _ w_any (-(x i))) := by
        rw [inner_neg_right]; linarith only [hgt]
      simp only [hgt, h2, ↓reduceIte, one_mul, zero_mul, zero_smul, add_zero, smul_smul]
  -- Part 4: Disagreement-wedge bound & dead-cone zero-gradient converse
  have hwedge : ∀ w_any : E,
      ‖b_relu w_any - b_relu u‖ ≤
        ∑ i : Fin n,
          μ i * |(if 0 < @inner ℝ E _ w_any (x i) then (1 : ℝ) else 0) -
            (if 0 < @inner ℝ E _ u (x i) then (1 : ℝ) else 0)| * |ψ i| * ‖x i‖ := by
    intro w_any
    have hdiff : b_relu w_any - b_relu u =
        ∑ i : Fin n,
          (μ i * ((if 0 < @inner ℝ E _ w_any (x i) then (1 : ℝ) else 0) -
            (if 0 < @inner ℝ E _ u (x i) then (1 : ℝ) else 0)) * ψ i) • x i := by
      dsimp [b_relu]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← sub_smul]
      congr 1; ring
    rw [hdiff]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg (hμ_nn i), mul_assoc]
  have hdead : ∀ w_dead : E, (∀ i : Fin n, @inner ℝ E _ w_dead (x i) ≤ 0) →
      ∀ i : Fin n, relu (@inner ℝ E _ w_dead (x i)) = 0 ∧
        (if 0 < @inner ℝ E _ w_dead (x i) then (1 : ℝ) else 0) = 0 := by
    intro w_dead hle i
    have hnot : ¬ (0 < @inner ℝ E _ w_dead (x i)) := not_lt.mpr (hle i)
    exact ⟨max_eq_right (hle i), by simp [hnot]⟩
  exact ⟨⟨hwh_unit, hfunc_eq, hgate_iff⟩, ⟨hsphere_pair, hgate_slab⟩, hparity, ⟨hwedge, hdead⟩⟩

end
end
end Paper.Ch1
