module

public import Paper.Math.VanillaBounds.SubsetMarginAndSlices
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.LipschitzBounds — Arbitrary-Depth Ball Lipschitz & 1-Step Margin Bounds

Establishes arbitrary-depth (`setting.model.depth : ℕ`) parameter-ball Lipschitz bounds for
`vanillaLogits` valid uniformly across both `VanillaActivation.relu` and `.tanh`, together with
the unconditional 1-step CE-SGD subset-margin lower bound on parameter balls.
-/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Uniform `1`-Lipschitz property `|act.eval a - act.eval b| ≤ |a - b|` across both
`VanillaActivation.relu` and `.tanh`. -/
theorem vanillaActivation_eval_one_lipschitz (act : VanillaActivation) (a b : ℝ) :
    |act.eval a - act.eval b| ≤ |a - b| := by
  cases act with
  | relu =>
    change |Paper.Vanilla.relu a - Paper.Vanilla.relu b| ≤ |a - b|
    unfold Paper.Vanilla.relu
    rcases le_total 0 a with ha | ha <;> rcases le_total 0 b with hb | hb
    · rw [max_eq_left ha, max_eq_left hb]
    · rw [max_eq_left ha, max_eq_right hb, sub_zero, abs_of_nonneg ha]
      rw [abs_of_nonneg (sub_nonneg.mpr (hb.trans ha))]
      linarith
    · rw [max_eq_right ha, max_eq_left hb, zero_sub, abs_neg, abs_of_nonneg hb]
      rw [abs_of_nonpos (sub_nonpos.mpr (ha.trans hb)), neg_sub]
      linarith
    · rw [max_eq_right ha, max_eq_right hb, sub_self, abs_zero]
      exact abs_nonneg _
  | tanh =>
    change |Real.tanh a - Real.tanh b| ≤ |a - b|
    have hderiv : ∀ t ∈ (Set.univ : Set ℝ),
        HasDerivWithinAt Real.tanh (1 - (Real.tanh t) ^ 2) Set.univ t := fun t _ =>
      (vanillaActivation_deriv_spec.1 t).hasDerivWithinAt
    have hbound : ∀ t ∈ (Set.univ : Set ℝ), ‖1 - (Real.tanh t) ^ 2‖ ≤ (1 : ℝ) := by
      intro t _
      have hpos : 0 < 1 - (Real.tanh t) ^ 2 := by
        have hdef : 1 - (Real.tanh t) ^ 2 = 1 / (Real.cosh t) ^ 2 := by
          have hc : Real.cosh t ≠ 0 := (Real.cosh_pos t).ne'
          rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]
          congr 1
          linarith [Real.cosh_sq_sub_sinh_sq t]
        rw [hdef]
        exact div_pos one_pos (sq_pos_of_pos (Real.cosh_pos t))
      rw [Real.norm_eq_abs, abs_of_pos hpos]
      linarith [sq_nonneg (Real.tanh t)]
    have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      hderiv hbound convex_univ (Set.mem_univ b) (Set.mem_univ a)
    simpa [Real.norm_eq_abs, one_mul] using hmv

private lemma vanillaFwdSqBound_nn (R_par R_x : ℝ) (k : ℕ) :
    0 ≤ vanillaFwdSqBound R_par R_x k := by
  induction k with
  | zero => exact sq_nonneg R_x
  | succ k ih =>
    dsimp [vanillaFwdSqBound]
    positivity

/-- Recursive parameter-ball Lipschitz coefficient for layer-`k` forward activations on a
parameter ball of Euclidean norm bound `R_par` and input norm bound `R_x`. -/
def vanillaActLipCoeff (R_par R_x : ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => R_par * vanillaActLipCoeff R_par R_x k + Real.sqrt (vanillaFwdSqBound R_par R_x k + 1)

private lemma vanillaActLipCoeff_nn {R_par R_x : ℝ} (hR_par : 0 ≤ R_par) (k : ℕ) :
    0 ≤ vanillaActLipCoeff R_par R_x k := by
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
    dsimp [vanillaActLipCoeff]
    positivity

/-- Explicit arbitrary-depth (`cfg.depth`) logit Lipschitz bound on parameter balls of norm
`R_par` and input norm bound `R_x`. -/
def vanillaLogitLipBound (cfg : VanillaModelConfig) (R_par R_x : ℝ) : ℝ :=
  vanillaActLipCoeff R_par R_x (cfg.depth + 1)

lemma vanillaLogitLipBound_nonneg (cfg : VanillaModelConfig) {R_par R_x : ℝ}
    (hR_par : 0 ≤ R_par) :
    0 ≤ vanillaLogitLipBound cfg R_par R_x :=
  vanillaActLipCoeff_nn hR_par (cfg.depth + 1)

private lemma euclid_layer_sq_sum_le {cfg : VanillaModelConfig}
    (v : VanillaParamSpace cfg) (i : Fin (cfg.depth + 1)) :
    (∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc),
        v ⟨i, Sum.inl (r, c)⟩ ^ 2) +
      ∑ r : Fin (cfg.widths i.succ), v ⟨i, Sum.inr r⟩ ^ 2 ≤ ‖v‖ ^ 2 := by
  rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma]
  have hterm_nn : ∀ k : Fin (cfg.depth + 1),
      0 ≤ ∑ s : (Fin (cfg.widths k.succ) × Fin (cfg.widths k.castSucc)) ⊕
          Fin (cfg.widths k.succ), v ⟨k, s⟩ ^ 2 := fun k =>
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hle := Finset.single_le_sum (fun k _ => hterm_nn k) (Finset.mem_univ i)
  rwa [Fintype.sum_sum_type, Fintype.sum_prod_type] at hle

/-- Arbitrary-depth `L^2` activation-difference bound on parameter balls of radius `R_par`. -/
lemma vanillaActivations_diff_sq_sum_le {cfg : VanillaModelConfig}
    (θ₁ θ₂ : VanillaParams cfg) {R_par R_x : ℝ}
    (hθ₁ : ‖vanillaParamsToEuclid θ₁‖ ≤ R_par)
    (hθ₂ : ‖vanillaParamsToEuclid θ₂‖ ≤ R_par)
    (x : Fin (cfg.widths 0) → ℝ) (hx : ∑ c : Fin (cfg.widths 0), x c ^ 2 ≤ R_x ^ 2)
    (t : Fin (cfg.depth + 2)) :
    ∑ c : Fin (cfg.widths t),
        (vanillaActivations cfg θ₁ x t c - vanillaActivations cfg θ₂ x t c) ^ 2 ≤
      (vanillaActLipCoeff R_par R_x t.val *
        ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2 := by
  have hR_par_nn : 0 ≤ R_par := (norm_nonneg _).trans hθ₁
  induction t using Fin.induction with
  | zero =>
    simp [vanillaActivations, vanillaActLipCoeff]
  | succ i ih =>
    let h₁ := vanillaActivations cfg θ₁ x i.castSucc
    let h₂ := vanillaActivations cfg θ₂ x i.castSucc
    let A : Fin (cfg.widths i.succ) → ℝ := fun r =>
      ∑ c : Fin (cfg.widths i.castSucc), (θ₁ i).W r c * (h₁ c - h₂ c)
    let B : Fin (cfg.widths i.succ) → ℝ := fun r =>
      (∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) * h₂ c) +
        ((θ₁ i).b r - (θ₂ i).b r)
    have haff_eq : ∀ r : Fin (cfg.widths i.succ),
        ((θ₁ i).W r ⬝ᵥ h₁ + (θ₁ i).b r) - ((θ₂ i).W r ⬝ᵥ h₂ + (θ₂ i).b r) =
          A r + B r := by
      intro r
      dsimp [A, B, dotProduct]
      simp only [mul_sub, sub_mul, Finset.sum_sub_distrib]
      ring
    have hact_diff_le : ∀ r : Fin (cfg.widths i.succ),
        (vanillaActivations cfg θ₁ x i.succ r - vanillaActivations cfg θ₂ x i.succ r) ^ 2 ≤
          (A r + B r) ^ 2 := by
      intro r
      have hpt_abs :
          |vanillaActivations cfg θ₁ x i.succ r - vanillaActivations cfg θ₂ x i.succ r| ≤
            |A r + B r| := by
        unfold vanillaActivations
        simp only [Fin.induction_succ]
        split_ifs
        · exact (vanillaActivation_eval_one_lipschitz cfg.activation _ _).trans
            (le_of_eq (congrArg abs (haff_eq r)))
        · exact le_of_eq (congrArg abs (haff_eq r))
      calc (vanillaActivations cfg θ₁ x i.succ r - vanillaActivations cfg θ₂ x i.succ r) ^ 2
          = |vanillaActivations cfg θ₁ x i.succ r - vanillaActivations cfg θ₂ x i.succ r| ^ 2 :=
            (sq_abs _).symm
        _ ≤ |A r + B r| ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hpt_abs 2
        _ = (A r + B r) ^ 2 := sq_abs _
    have hsum_act_le :
        ∑ r : Fin (cfg.widths i.succ),
            (vanillaActivations cfg θ₁ x i.succ r - vanillaActivations cfg θ₂ x i.succ r) ^ 2 ≤
          ∑ r : Fin (cfg.widths i.succ), (A r + B r) ^ 2 :=
      Finset.sum_le_sum fun r _ => hact_diff_le r
    have hW₁_le :
        (∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc), (θ₁ i).W r c ^ 2) ≤
          R_par ^ 2 := by
      have h := euclid_layer_sq_sum_le (vanillaParamsToEuclid θ₁) i
      have hb_nn : 0 ≤ ∑ r : Fin (cfg.widths i.succ), (θ₁ i).b r ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hsq : ‖vanillaParamsToEuclid θ₁‖ ^ 2 ≤ R_par ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) hθ₁ 2
      change (∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc), (θ₁ i).W r c ^ 2) +
          ∑ r : Fin (cfg.widths i.succ), (θ₁ i).b r ^ 2 ≤ ‖vanillaParamsToEuclid θ₁‖ ^ 2 at h
      linarith
    have hA_sq_sum :
        ∑ r : Fin (cfg.widths i.succ), (A r) ^ 2 ≤
          (R_par * (vanillaActLipCoeff R_par R_x i.val *
            ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖)) ^ 2 := by
      have hA_pt : ∀ r : Fin (cfg.widths i.succ),
          (A r) ^ 2 ≤
            (∑ c : Fin (cfg.widths i.castSucc), (θ₁ i).W r c ^ 2) *
              ∑ c : Fin (cfg.widths i.castSucc), (h₁ c - h₂ c) ^ 2 := fun r =>
        Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
          (fun c => (θ₁ i).W r c) (fun c => h₁ c - h₂ c)
      have hdiff_nn : 0 ≤ ∑ c : Fin (cfg.widths i.castSucc), (h₁ c - h₂ c) ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      calc ∑ r : Fin (cfg.widths i.succ), (A r) ^ 2
          ≤ ∑ r : Fin (cfg.widths i.succ),
              (∑ c : Fin (cfg.widths i.castSucc), (θ₁ i).W r c ^ 2) *
                ∑ c : Fin (cfg.widths i.castSucc), (h₁ c - h₂ c) ^ 2 :=
            Finset.sum_le_sum fun r _ => hA_pt r
        _ = (∑ r : Fin (cfg.widths i.succ),
                ∑ c : Fin (cfg.widths i.castSucc), (θ₁ i).W r c ^ 2) *
              ∑ c : Fin (cfg.widths i.castSucc), (h₁ c - h₂ c) ^ 2 := by
            rw [← Finset.sum_mul]
        _ ≤ R_par ^ 2 *
              (vanillaActLipCoeff R_par R_x i.val *
                ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2 :=
            mul_le_mul hW₁_le ih hdiff_nn (sq_nonneg R_par)
        _ = (R_par * (vanillaActLipCoeff R_par R_x i.val *
              ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖)) ^ 2 := by ring
    have hh₂_sq :
        ∑ c : Fin (cfg.widths i.castSucc), h₂ c ^ 2 ≤ vanillaFwdSqBound R_par R_x i.val :=
      vanillaActivations_sq_sum_le θ₂ hθ₂ x hx i.castSucc
    have hB_sq_sum :
        ∑ r : Fin (cfg.widths i.succ), (B r) ^ 2 ≤
          (‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ *
            Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1)) ^ 2 := by
      have hB_pt : ∀ r : Fin (cfg.widths i.succ),
          (B r) ^ 2 ≤
            ((∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) ^ 2) +
                ((θ₁ i).b r - (θ₂ i).b r) ^ 2) *
              ((∑ c : Fin (cfg.widths i.castSucc), h₂ c ^ 2) + 1) := by
        intro r
        set S_W : ℝ := ∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) * h₂ c
        set Δb : ℝ := (θ₁ i).b r - (θ₂ i).b r
        set X : ℝ := ∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) ^ 2
        set Z : ℝ := ∑ c : Fin (cfg.widths i.castSucc), h₂ c ^ 2
        have hcs : S_W ^ 2 ≤ X * Z :=
          Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
            (fun c => (θ₁ i).W r c - (θ₂ i).W r c) (fun c => h₂ c)
        have hX_nn : 0 ≤ X := Finset.sum_nonneg fun _ _ => sq_nonneg _
        have hZ_nn : 0 ≤ Z := Finset.sum_nonneg fun _ _ => sq_nonneg _
        change (S_W + Δb) ^ 2 ≤ (X + Δb ^ 2) * (Z + 1)
        rcases eq_or_lt_of_le hZ_nn with hZ0 | hZ_pos
        · rw [← hZ0, mul_zero] at hcs
          have hS0 : S_W = 0 := sq_eq_zero_iff.mp (le_antisymm hcs (sq_nonneg _))
          rw [hS0, ← hZ0, zero_add, zero_add, mul_one]
          linarith
        · have hpoly : 0 ≤ (Z + 1) * (X * Z - S_W ^ 2) + (S_W - Z * Δb) ^ 2 :=
            add_nonneg (mul_nonneg (by linarith) (sub_nonneg.mpr hcs)) (sq_nonneg _)
          have hid : Z * ((X + Δb ^ 2) * (Z + 1) - (S_W + Δb) ^ 2) =
              (Z + 1) * (X * Z - S_W ^ 2) + (S_W - Z * Δb) ^ 2 := by ring
          rw [← hid] at hpoly
          by_contra hlt
          push Not at hlt
          have hneg : Z * ((X + Δb ^ 2) * (Z + 1) - (S_W + Δb) ^ 2) < 0 :=
            mul_neg_of_pos_of_neg hZ_pos (sub_neg.mpr hlt)
          linarith
      have hlayer_diff :
          (∑ r : Fin (cfg.widths i.succ),
              ((∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) ^ 2) +
                ((θ₁ i).b r - (θ₂ i).b r) ^ 2)) ≤
            ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ ^ 2 := by
        have h := euclid_layer_sq_sum_le
          (vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂) i
        rw [Finset.sum_add_distrib]
        exact h
      have hfwd1_nn : 0 ≤ vanillaFwdSqBound R_par R_x i.val + 1 :=
        add_nonneg (vanillaFwdSqBound_nn R_par R_x i.val) zero_le_one
      have hZ1_nn : 0 ≤ (∑ c : Fin (cfg.widths i.castSucc), h₂ c ^ 2) + 1 :=
        add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) zero_le_one
      have hsum_nn : 0 ≤ ∑ r : Fin (cfg.widths i.succ),
          ((∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) ^ 2) +
            ((θ₁ i).b r - (θ₂ i).b r) ^ 2) :=
        Finset.sum_nonneg fun _ _ =>
          add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)
      calc ∑ r : Fin (cfg.widths i.succ), (B r) ^ 2
          ≤ ∑ r : Fin (cfg.widths i.succ),
              ((∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) ^ 2) +
                  ((θ₁ i).b r - (θ₂ i).b r) ^ 2) *
                ((∑ c : Fin (cfg.widths i.castSucc), h₂ c ^ 2) + 1) :=
            Finset.sum_le_sum fun r _ => hB_pt r
        _ = (∑ r : Fin (cfg.widths i.succ),
                ((∑ c : Fin (cfg.widths i.castSucc), ((θ₁ i).W r c - (θ₂ i).W r c) ^ 2) +
                  ((θ₁ i).b r - (θ₂ i).b r) ^ 2)) *
              ((∑ c : Fin (cfg.widths i.castSucc), h₂ c ^ 2) + 1) := by
            rw [← Finset.sum_mul]
        _ ≤ ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ ^ 2 *
              (vanillaFwdSqBound R_par R_x i.val + 1) :=
            mul_le_mul hlayer_diff (add_le_add hh₂_sq le_rfl) hZ1_nn (sq_nonneg _)
        _ = (‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ *
              Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1)) ^ 2 := by
            rw [mul_pow, Real.sq_sqrt hfwd1_nn]
    let v_A : EuclideanSpace ℝ (Fin (cfg.widths i.succ)) := WithLp.toLp 2 A
    let v_B : EuclideanSpace ℝ (Fin (cfg.widths i.succ)) := WithLp.toLp 2 B
    have hvA_le : ‖v_A‖ ≤ R_par * (vanillaActLipCoeff R_par R_x i.val *
        ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) := by
      have hsq : ‖v_A‖ ^ 2 ≤ (R_par * (vanillaActLipCoeff R_par R_x i.val *
          ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖)) ^ 2 := by
        rw [euclidSpace_norm_sq_eq_sum]
        exact hA_sq_sum
      have hcoeff_nn : 0 ≤ R_par * (vanillaActLipCoeff R_par R_x i.val *
          ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) :=
        mul_nonneg hR_par_nn (mul_nonneg (vanillaActLipCoeff_nn hR_par_nn i.val) (norm_nonneg _))
      have hsqrt := Real.sqrt_le_sqrt hsq
      rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hcoeff_nn] at hsqrt
    have hvB_le : ‖v_B‖ ≤ ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ *
        Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1) := by
      have hsq : ‖v_B‖ ^ 2 ≤ (‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ *
          Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1)) ^ 2 := by
        rw [euclidSpace_norm_sq_eq_sum]
        exact hB_sq_sum
      have hcoeff_nn : 0 ≤ ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ *
          Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1) :=
        mul_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
      have hsqrt := Real.sqrt_le_sqrt hsq
      rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hcoeff_nn] at hsqrt
    have hsum_AB_sq :
        ∑ r : Fin (cfg.widths i.succ), (A r + B r) ^ 2 = ‖v_A + v_B‖ ^ 2 := by
      rw [euclidSpace_norm_sq_eq_sum]
      rfl
    have hnorm_sum_le :
        ‖v_A + v_B‖ ≤ vanillaActLipCoeff R_par R_x i.succ.val *
          ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
      calc ‖v_A + v_B‖
          ≤ ‖v_A‖ + ‖v_B‖ := norm_add_le v_A v_B
        _ ≤ R_par * (vanillaActLipCoeff R_par R_x i.val *
              ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) +
            ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ *
              Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1) :=
            add_le_add hvA_le hvB_le
        _ = (R_par * vanillaActLipCoeff R_par R_x i.val +
              Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1)) *
            ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by ring
        _ = vanillaActLipCoeff R_par R_x i.succ.val *
            ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := rfl
    exact hsum_act_le.trans
      (hsum_AB_sq ▸ pow_le_pow_left₀ (norm_nonneg _) hnorm_sum_le 2)

/-- **Arbitrary-Depth Parameter-Ball Lipschitz Bound for `vanillaLogits`**:
Valid uniformly across both `.relu` and `.tanh` activations with zero external Lipschitz assumptions. -/
theorem vanillaLogits_lip_on_ball
    (cfg : VanillaModelConfig)
    (θ_ref : VanillaParams cfg) {R_horizon R_x : ℝ}
    (x : Fin (cfg.widths 0) → ℝ)
    (hx : ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (cfg.widths 0)))‖ ≤ R_x)
    (θ₁ θ₂ : VanillaParams cfg)
    (hball₁ : ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon)
    (hball₂ : ‖vanillaParamsToEuclid θ₂ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon)
    (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    |vanillaLogits cfg θ₁ x c - vanillaLogits cfg θ₂ x c| ≤
      vanillaLogitLipBound cfg (‖vanillaParamsToEuclid θ_ref‖ + R_horizon) R_x *
        ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
  let R_par : ℝ := ‖vanillaParamsToEuclid θ_ref‖ + R_horizon
  have hθ₁ : ‖vanillaParamsToEuclid θ₁‖ ≤ R_par := by
    have htri := norm_add_le (vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ_ref)
      (vanillaParamsToEuclid θ_ref)
    rw [sub_add_cancel] at htri
    dsimp [R_par]
    linarith [hball₁, htri]
  have hθ₂ : ‖vanillaParamsToEuclid θ₂‖ ≤ R_par := by
    have htri := norm_add_le (vanillaParamsToEuclid θ₂ - vanillaParamsToEuclid θ_ref)
      (vanillaParamsToEuclid θ_ref)
    rw [sub_add_cancel] at htri
    dsimp [R_par]
    linarith [hball₂, htri]
  have hx_sq : ∑ i : Fin (cfg.widths 0), x i ^ 2 ≤ R_x ^ 2 := by
    have hsq :
        ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (cfg.widths 0)))‖ ^ 2 ≤ R_x ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hx 2
    rwa [euclidSpace_norm_sq_eq_sum] at hsq
  have hdiff_sum := vanillaActivations_diff_sq_sum_le θ₁ θ₂ hθ₁ hθ₂ x hx_sq
    (Fin.last (cfg.depth + 1))
  have hsingle :
      (vanillaLogits cfg θ₁ x c - vanillaLogits cfg θ₂ x c) ^ 2 ≤
        (vanillaLogitLipBound cfg R_par R_x *
          ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2 := by
    unfold vanillaLogits vanillaLogitLipBound
    exact (Finset.single_le_sum
      (fun c' _ => sq_nonneg
        (vanillaActivations cfg θ₁ x (Fin.last (cfg.depth + 1)) c' -
          vanillaActivations cfg θ₂ x (Fin.last (cfg.depth + 1)) c'))
      (Finset.mem_univ c)).trans hdiff_sum
  have hR_par_nn : 0 ≤ R_par := (norm_nonneg _).trans hθ₁
  have hrhs_nn : 0 ≤ vanillaLogitLipBound cfg R_par R_x *
      ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ :=
    mul_nonneg (vanillaLogitLipBound_nonneg cfg hR_par_nn) (norm_nonneg _)
  have hsqrt := Real.sqrt_le_sqrt hsingle
  rwa [Real.sqrt_sq_eq_abs, Real.sqrt_sq hrhs_nn] at hsqrt

/-- **Unconditional 1-Step Subset-Margin Drift Bound on Parameter Balls**:
Combines `vanillaEuclidMiniBatchCEGrad_norm_le_on_ball` with `vanillaLogits_lip_on_ball` on the
1-step enlarged ball `B(θ_ref, R_horizon + η * vanillaBallGradBound ...)`. -/
theorem vanillaSubsetMargin_step_abs_diff_le_on_ball
    (setting : VanillaSetting)
    (S : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (θ_ref : VanillaParams setting.model) {R_horizon R_x : ℝ}
    (hX : ∀ u : Fin setting.data.n_samples,
      ‖(WithLp.toLp 2 (setting.data.X u) : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ R_x)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hη : 0 ≤ setting.opt.η)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon) :
    |vanillaSubsetMargin setting S c_pos c_neg (vanillaCESGDStep setting B θ) -
        vanillaSubsetMargin setting S c_pos c_neg θ| ≤
      setting.opt.η *
        (2 *
          vanillaLogitLipBound setting.model
            (‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
              setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x)
            R_x *
          vanillaBallGradBound setting θ_ref R_horizon R_x) := by
  have hG_nn : 0 ≤ vanillaBallGradBound setting θ_ref R_horizon R_x :=
    vanillaBallGradBound_nonneg setting θ_ref R_horizon R_x
  have hR_hor_nn : 0 ≤ R_horizon := (norm_nonneg _).trans hball
  have hR_par'_nn : 0 ≤ ‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
      setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x := by
    positivity
  have hL_nn : 0 ≤ vanillaLogitLipBound setting.model
      (‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
        setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x) R_x :=
    vanillaLogitLipBound_nonneg setting.model hR_par'_nn
  by_cases hS : S = ∅
  · subst hS
    simp only [vanillaSubsetMargin, Finset.sum_empty, Finset.card_empty, Nat.cast_zero,
      div_zero, sub_self, abs_zero]
    positivity
  · have hS_ne : S.Nonempty := Finset.nonempty_iff_ne_empty.mpr hS
    have hcard_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr hS_ne)
    let θ' := vanillaCESGDStep setting B θ
    have hstep_diff :
        vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ =
          -(setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)) := by
      have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
      ext ⟨i, s⟩
      cases s with
      | inl rc =>
        change (θ i).W rc.1 rc.2 - setting.opt.η * (vanillaMiniBatchCEGrad setting B θ i).W rc.1 rc.2 -
            (θ i).W rc.1 rc.2 =
          -(setting.opt.η *
            (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) i).W
              rc.1 rc.2)
        rw [hθ_rt]
        ring
      | inr r =>
        change (θ i).b r - setting.opt.η * (vanillaMiniBatchCEGrad setting B θ i).b r -
            (θ i).b r =
          -(setting.opt.η *
            (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) i).b r)
        rw [hθ_rt]
        ring
    have hstep_norm :
        ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ ≤
          setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x := by
      rw [hstep_diff, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
      exact mul_le_mul_of_nonneg_left
        (vanillaEuclidMiniBatchCEGrad_norm_le_on_ball setting θ_ref hX θ B hball) hη
    have hball' :
        ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ_ref‖ ≤
          R_horizon + setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x := by
      have htri := norm_add_le
        (vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ)
        (vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref)
      rw [sub_add_sub_cancel] at htri
      linarith
    have hball_big :
        ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤
          R_horizon + setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x :=
      hball.trans (le_add_of_nonneg_right (mul_nonneg hη hG_nn))
    have hlogit_diff : ∀ (u : Fin setting.data.n_samples)
        (c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))),
        |vanillaLogits setting.model θ' (setting.data.X u) c -
            vanillaLogits setting.model θ (setting.data.X u) c| ≤
          vanillaLogitLipBound setting.model
              (‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
                setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x) R_x *
            (setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x) := by
      intro u c
      have hlip := vanillaLogits_lip_on_ball setting.model θ_ref (setting.data.X u) (hX u)
        θ' θ hball' hball_big c
      rw [← add_assoc] at hlip
      exact hlip.trans (mul_le_mul_of_nonneg_left hstep_norm hL_nn)
    have hterm_diff : ∀ u ∈ S,
        |(vanillaLogits setting.model θ' (setting.data.X u) c_pos -
            vanillaLogits setting.model θ' (setting.data.X u) c_neg) -
          (vanillaLogits setting.model θ (setting.data.X u) c_pos -
            vanillaLogits setting.model θ (setting.data.X u) c_neg)| ≤
          setting.opt.η *
            (2 *
              vanillaLogitLipBound setting.model
                (‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
                  setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x)
                R_x *
              vanillaBallGradBound setting θ_ref R_horizon R_x) := by
      intro u _
      have hid :
          (vanillaLogits setting.model θ' (setting.data.X u) c_pos -
              vanillaLogits setting.model θ' (setting.data.X u) c_neg) -
            (vanillaLogits setting.model θ (setting.data.X u) c_pos -
              vanillaLogits setting.model θ (setting.data.X u) c_neg) =
          (vanillaLogits setting.model θ' (setting.data.X u) c_pos -
              vanillaLogits setting.model θ (setting.data.X u) c_pos) -
            (vanillaLogits setting.model θ' (setting.data.X u) c_neg -
              vanillaLogits setting.model θ (setting.data.X u) c_neg) := by ring
      rw [hid]
      exact (abs_sub _ _).trans
        ((add_le_add (hlogit_diff u c_pos) (hlogit_diff u c_neg)).trans_eq (by ring))
    have hmargin_sub :
        vanillaSubsetMargin setting S c_pos c_neg θ' -
            vanillaSubsetMargin setting S c_pos c_neg θ =
          (∑ u ∈ S,
            ((vanillaLogits setting.model θ' (setting.data.X u) c_pos -
                vanillaLogits setting.model θ' (setting.data.X u) c_neg) -
              (vanillaLogits setting.model θ (setting.data.X u) c_pos -
                vanillaLogits setting.model θ (setting.data.X u) c_neg))) / (S.card : ℝ) := by
      unfold vanillaSubsetMargin
      rw [← sub_div, ← Finset.sum_sub_distrib]
    rw [hmargin_sub, abs_div, abs_of_pos hcard_pos, div_le_iff₀ hcard_pos]
    calc |∑ u ∈ S,
            ((vanillaLogits setting.model θ' (setting.data.X u) c_pos -
                vanillaLogits setting.model θ' (setting.data.X u) c_neg) -
              (vanillaLogits setting.model θ (setting.data.X u) c_pos -
                vanillaLogits setting.model θ (setting.data.X u) c_neg))|
        ≤ ∑ u ∈ S,
            |(vanillaLogits setting.model θ' (setting.data.X u) c_pos -
                vanillaLogits setting.model θ' (setting.data.X u) c_neg) -
              (vanillaLogits setting.model θ (setting.data.X u) c_pos -
                vanillaLogits setting.model θ (setting.data.X u) c_neg)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _u ∈ S,
            (setting.opt.η *
              (2 *
                vanillaLogitLipBound setting.model
                  (‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
                    setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x)
                  R_x *
                vanillaBallGradBound setting θ_ref R_horizon R_x)) :=
          Finset.sum_le_sum hterm_diff
      _ = setting.opt.η *
            (2 *
              vanillaLogitLipBound setting.model
                (‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
                  setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x)
                R_x *
              vanillaBallGradBound setting θ_ref R_horizon R_x) * (S.card : ℝ) := by
          rw [Finset.sum_const, nsmul_eq_mul, mul_comm]

/-- **Unconditional 1-Step Subset-Margin Lower Bound on Parameter Balls**:
Every finite-`η` vanilla mini-batch CE-SGD step from `θ ∈ B(θ_ref, R_horizon)` satisfies
`m(θ) - η * κ_lip ≤ m(step(θ))` with zero external margin-step hypotheses. -/
theorem vanillaSubsetMargin_step_ge_on_ball
    (setting : VanillaSetting)
    (S : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (θ_ref : VanillaParams setting.model) {R_horizon R_x : ℝ}
    (hX : ∀ u : Fin setting.data.n_samples,
      ‖(WithLp.toLp 2 (setting.data.X u) : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ R_x)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hη : 0 ≤ setting.opt.η)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon) :
    vanillaSubsetMargin setting S c_pos c_neg θ -
        setting.opt.η *
          (2 *
            vanillaLogitLipBound setting.model
              (‖vanillaParamsToEuclid θ_ref‖ + R_horizon +
                setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x)
              R_x *
            vanillaBallGradBound setting θ_ref R_horizon R_x) ≤
      vanillaSubsetMargin setting S c_pos c_neg (vanillaCESGDStep setting B θ) := by
  have h := abs_sub_le_iff.mp
    (vanillaSubsetMargin_step_abs_diff_le_on_ball setting S c_pos c_neg θ_ref hX θ B hη hball)
  linarith [h.2]

end
end
end Paper.Vanilla
