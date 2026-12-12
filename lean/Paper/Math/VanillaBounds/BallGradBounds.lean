module

public import Paper.Math.VanillaBounds.UnitSlices
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.BallGradBounds — Arbitrary-Depth Ball Gradient Bounds

Provides `vanillaFwdSqBound`, `vanillaBwdSqBound`, `vanillaBallGradBound`, and
`vanillaEuclidMiniBatchCEGrad_norm_le_on_ball`: arbitrary-depth (`setting.model.depth`)
dimension-independent Euclidean CE-SGD gradient norm bound on any ball
`‖θ_E - θ_ref_E‖ ≤ R_horizon`.
-/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Arbitrary-Depth Euclidean Mini-Batch CE Gradient Bound on Parameter Balls -/

/-- Recursive squared forward-activation bound at layer `k` on parameter ball of radius `R_par`
and input norm bound `R_x`. -/
def vanillaFwdSqBound (R_par R_x : ℝ) : ℕ → ℝ
  | 0 => R_x ^ 2
  | k + 1 => 2 * R_par ^ 2 * vanillaFwdSqBound R_par R_x k + 2 * R_par ^ 2

/-- Recursive squared backprop-sensitivity bound `m` layers from the output on parameter ball
of radius `R_par`, initialized at the universal CE logit bound `2`. -/
def vanillaBwdSqBound (R_par : ℝ) : ℕ → ℝ
  | 0 => 2
  | m + 1 => R_par ^ 2 * vanillaBwdSqBound R_par m

/-- Explicit arbitrary-depth (`setting.model.depth`) Euclidean mini-batch CE gradient norm cap on
`B(θ_ref, R_horizon)` with dataset input norm cap `R_x`. -/
def vanillaBallGradBound (setting : VanillaSetting)
    (θ_ref : VanillaParams setting.model) (R_horizon R_x : ℝ) : ℝ :=
  let R_par : ℝ := ‖vanillaParamsToEuclid θ_ref‖ + R_horizon
  Real.sqrt
    (∑ i : Fin (setting.model.depth + 1),
      vanillaBwdSqBound R_par (setting.model.depth - i.val) *
        (vanillaFwdSqBound R_par R_x i.val + 1))

lemma vanillaFwdSqBound_nonneg (R_par R_x : ℝ) (k : ℕ) :
    0 ≤ vanillaFwdSqBound R_par R_x k := by
  induction k with
  | zero => exact sq_nonneg R_x
  | succ k ih =>
    dsimp [vanillaFwdSqBound]
    positivity

lemma vanillaBwdSqBound_nonneg (R_par : ℝ) (m : ℕ) :
    0 ≤ vanillaBwdSqBound R_par m := by
  induction m with
  | zero => norm_num [vanillaBwdSqBound]
  | succ m ih =>
    dsimp [vanillaBwdSqBound]
    positivity

lemma vanillaBallGradBound_nonneg (setting : VanillaSetting)
    (θ_ref : VanillaParams setting.model) (R_horizon R_x : ℝ) :
    0 ≤ vanillaBallGradBound setting θ_ref R_horizon R_x :=
  Real.sqrt_nonneg _

lemma vanillaParamsToEuclid_layer_sq_le {cfg : VanillaModelConfig}
    (θ : VanillaParams cfg) {R_par : ℝ} (hθ : ‖vanillaParamsToEuclid θ‖ ≤ R_par)
    (i : Fin (cfg.depth + 1)) :
    (∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) ≤
        R_par ^ 2 ∧
    (∑ r : Fin (cfg.widths i.succ), (θ i).b r ^ 2) ≤ R_par ^ 2 := by
  have hnorm_sq : ‖vanillaParamsToEuclid θ‖ ^ 2 ≤ R_par ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hθ 2
  have hfull :
      ‖vanillaParamsToEuclid θ‖ ^ 2 =
        ∑ k : Fin (cfg.depth + 1),
          ((∑ r : Fin (cfg.widths k.succ), ∑ c : Fin (cfg.widths k.castSucc), (θ k).W r c ^ 2) +
            ∑ r : Fin (cfg.widths k.succ), (θ k).b r ^ 2) := by
    rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
    rfl
  have hterm_nn : ∀ k : Fin (cfg.depth + 1),
      0 ≤ (∑ r : Fin (cfg.widths k.succ), ∑ c : Fin (cfg.widths k.castSucc), (θ k).W r c ^ 2) +
        ∑ r : Fin (cfg.widths k.succ), (θ k).b r ^ 2 := fun k =>
    add_nonneg
      (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
      (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hi_le :
      (∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) +
          ∑ r : Fin (cfg.widths i.succ), (θ i).b r ^ 2 ≤
        ‖vanillaParamsToEuclid θ‖ ^ 2 := by
    rw [hfull]
    exact Finset.single_le_sum (fun k _ => hterm_nn k) (Finset.mem_univ i)
  have hW_nn :
      0 ≤ ∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hb_nn : 0 ≤ ∑ r : Fin (cfg.widths i.succ), (θ i).b r ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  exact ⟨by linarith, by linarith⟩

lemma vanillaActivations_sq_sum_le {cfg : VanillaModelConfig}
    (θ : VanillaParams cfg) {R_par R_x : ℝ} (hθ : ‖vanillaParamsToEuclid θ‖ ≤ R_par)
    (x : Fin (cfg.widths 0) → ℝ) (hx : ∑ c : Fin (cfg.widths 0), x c ^ 2 ≤ R_x ^ 2)
    (t : Fin (cfg.depth + 2)) :
    ∑ c : Fin (cfg.widths t), (vanillaActivations cfg θ x t c) ^ 2 ≤
      vanillaFwdSqBound R_par R_x t.val := by
  induction t using Fin.induction with
  | zero =>
    simpa [vanillaActivations, vanillaFwdSqBound] using hx
  | succ i ih =>
    have hW_le := (vanillaParamsToEuclid_layer_sq_le θ hθ i).1
    have hb_le := (vanillaParamsToEuclid_layer_sq_le θ hθ i).2
    have hact_le : ∀ r : Fin (cfg.widths i.succ),
        (vanillaActivations cfg θ x i.succ r) ^ 2 ≤
          (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) +
            biasFactor cfg * (θ i).b r) ^ 2 := by
      intro r
      unfold vanillaActivations
      rw [Fin.induction_succ]
      split_ifs
      · have h1 := vanillaActivation_abs_eval_le cfg.activation
          (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r)
        calc (cfg.activation.eval
              (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r)) ^ 2
            = |cfg.activation.eval
                (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r)| ^ 2 :=
              (sq_abs _).symm
          _ ≤ |((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r| ^ 2 :=
              pow_le_pow_left₀ (abs_nonneg _) h1 2
          _ = (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r) ^ 2 :=
              sq_abs _
      · exact le_rfl
    have hdot_le : ∀ r : Fin (cfg.widths i.succ),
        ((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) ^ 2 ≤
          (∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) *
            vanillaFwdSqBound R_par R_x i.val := by
      intro r
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun c => (θ i).W r c) (fun c => vanillaActivations cfg θ x i.castSucc c)
      have hdot :
          ((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) ^ 2 ≤
            (∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) *
              (∑ c : Fin (cfg.widths i.castSucc),
                (vanillaActivations cfg θ x i.castSucc c) ^ 2) := hcs
      have hW_r_nn : 0 ≤ ∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      exact hdot.trans (mul_le_mul_of_nonneg_left ih hW_r_nn)
    have hpt : ∀ r : Fin (cfg.widths i.succ),
        (vanillaActivations cfg θ x i.succ r) ^ 2 ≤
          2 * (∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) *
              vanillaFwdSqBound R_par R_x i.val +
            2 * (θ i).b r ^ 2 := by
      intro r
      have h2sq :
          (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r) ^ 2 ≤
            2 * ((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) ^ 2 +
              2 * (biasFactor cfg * (θ i).b r) ^ 2 := by
        nlinarith [sq_nonneg
          (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) - biasFactor cfg * (θ i).b r)]
      have hb_sq : (biasFactor cfg * (θ i).b r) ^ 2 ≤ (θ i).b r ^ 2 := by
        rw [mul_pow]; exact mul_le_of_le_one_left (sq_nonneg _) (biasFactor_sq_le_one cfg)
      exact (hact_le r).trans (h2sq.trans (by linarith [hdot_le r, hb_sq]))
    calc ∑ r : Fin (cfg.widths i.succ), (vanillaActivations cfg θ x i.succ r) ^ 2
        ≤ ∑ r : Fin (cfg.widths i.succ),
            (2 * (∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) *
                vanillaFwdSqBound R_par R_x i.val +
              2 * (θ i).b r ^ 2) := Finset.sum_le_sum fun r _ => hpt r
      _ = 2 * (∑ r : Fin (cfg.widths i.succ),
              ∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) *
              vanillaFwdSqBound R_par R_x i.val +
            2 * ∑ r : Fin (cfg.widths i.succ), (θ i).b r ^ 2 := by
          rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← Finset.mul_sum]
      _ ≤ 2 * R_par ^ 2 * vanillaFwdSqBound R_par R_x i.val + 2 * R_par ^ 2 := by
          have hf_nn : 0 ≤ vanillaFwdSqBound R_par R_x i.val :=
            vanillaFwdSqBound_nonneg R_par R_x i.val
          nlinarith [hW_le, hb_le]
      _ = vanillaFwdSqBound R_par R_x i.succ.val := rfl

private lemma vanillaBackpropSensitivities_sq_sum_le {cfg : VanillaModelConfig}
    (θ : VanillaParams cfg) {R_par : ℝ} (hθ : ‖vanillaParamsToEuclid θ‖ ≤ R_par)
    (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (hδ_out : ∑ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), δ_out c ^ 2 ≤ 2)
    (i : Fin (cfg.depth + 1)) :
    ∑ r : Fin (cfg.widths i.succ),
        (vanillaBackpropSensitivities cfg θ x δ_out i r) ^ 2 ≤
      vanillaBwdSqBound R_par (cfg.depth - i.val) := by
  induction i using Fin.reverseInduction with
  | last =>
    have hlast_eq : (Fin.last cfg.depth).val = cfg.depth := rfl
    rw [hlast_eq, Nat.sub_self]
    simpa [vanillaBackpropSensitivities, vanillaBwdSqBound] using hδ_out
  | cast i ih =>
    have hW_le := (vanillaParamsToEuclid_layer_sq_le θ hθ i.succ).1
    have hder_le : ∀ r : Fin (cfg.widths i.castSucc.succ),
        (vanillaBackpropSensitivities cfg θ x δ_out i.castSucc r) ^ 2 ≤
          ((Matrix.mulVec (Matrix.transpose (θ i.succ).W) (vanillaBackpropSensitivities cfg θ x δ_out i.succ)) r) ^ 2 := by
      intro r
      unfold vanillaBackpropSensitivities
      rw [Fin.reverseInduction_castSucc]
      have hd1 := vanillaActivation_abs_deriv_le_one cfg.activation
        (vanillaPreactivations cfg θ x i.castSucc r)
      have hd_sq :
          (cfg.activation.deriv (vanillaPreactivations cfg θ x i.castSucc r)) ^ 2 ≤ 1 := by
        calc (cfg.activation.deriv (vanillaPreactivations cfg θ x i.castSucc r)) ^ 2
            = |cfg.activation.deriv (vanillaPreactivations cfg θ x i.castSucc r)| ^ 2 := (sq_abs _).symm
          _ ≤ (1 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hd1 2
          _ = 1 := one_pow 2
      rw [mul_pow]
      exact mul_le_of_le_one_left (sq_nonneg _) hd_sq
    have hmulVec_le : ∀ r : Fin (cfg.widths i.succ.castSucc),
        ((Matrix.mulVec (Matrix.transpose (θ i.succ).W) (vanillaBackpropSensitivities cfg θ x δ_out i.succ)) r) ^ 2 ≤
          (∑ k : Fin (cfg.widths i.succ.succ), (θ i.succ).W k r ^ 2) *
            ∑ k : Fin (cfg.widths i.succ.succ),
              (vanillaBackpropSensitivities cfg θ x δ_out i.succ k) ^ 2 := by
      intro r
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun k => (θ i.succ).W k r)
        (fun k => vanillaBackpropSensitivities cfg θ x δ_out i.succ k)
      simpa [Matrix.mulVec, dotProduct] using hcs
    have hsum_swap :
        (∑ r : Fin (cfg.widths i.succ.castSucc),
            ∑ k : Fin (cfg.widths i.succ.succ), (θ i.succ).W k r ^ 2) =
          ∑ k : Fin (cfg.widths i.succ.succ),
            ∑ r : Fin (cfg.widths i.succ.castSucc), (θ i.succ).W k r ^ 2 := Finset.sum_comm
    have hsub_eq : cfg.depth - i.castSucc.val = (cfg.depth - i.succ.val) + 1 := by
      have hi : i.val < cfg.depth := i.isLt
      change cfg.depth - i.val = (cfg.depth - (i.val + 1)) + 1
      omega
    rw [hsub_eq]
    calc ∑ r : Fin (cfg.widths i.castSucc.succ),
          (vanillaBackpropSensitivities cfg θ x δ_out i.castSucc r) ^ 2
        ≤ ∑ r : Fin (cfg.widths i.succ.castSucc),
            ((Matrix.mulVec (Matrix.transpose (θ i.succ).W) (vanillaBackpropSensitivities cfg θ x δ_out i.succ)) r) ^ 2 :=
          Finset.sum_le_sum fun r _ => hder_le r
      _ ≤ ∑ r : Fin (cfg.widths i.succ.castSucc),
            (∑ k : Fin (cfg.widths i.succ.succ), (θ i.succ).W k r ^ 2) *
              ∑ k : Fin (cfg.widths i.succ.succ),
                (vanillaBackpropSensitivities cfg θ x δ_out i.succ k) ^ 2 :=
          Finset.sum_le_sum fun r _ => hmulVec_le r
      _ = (∑ k : Fin (cfg.widths i.succ.succ),
              ∑ r : Fin (cfg.widths i.succ.castSucc), (θ i.succ).W k r ^ 2) *
            ∑ k : Fin (cfg.widths i.succ.succ),
              (vanillaBackpropSensitivities cfg θ x δ_out i.succ k) ^ 2 := by
          rw [← Finset.sum_mul, hsum_swap]
      _ ≤ R_par ^ 2 * vanillaBwdSqBound R_par (cfg.depth - i.succ.val) := by
          have hnn1 :
              0 ≤ ∑ k : Fin (cfg.widths i.succ.succ),
                (vanillaBackpropSensitivities cfg θ x δ_out i.succ k) ^ 2 :=
            Finset.sum_nonneg fun _ _ => sq_nonneg _
          have hnn2 : 0 ≤ R_par ^ 2 := sq_nonneg R_par
          exact mul_le_mul hW_le ih hnn1 hnn2
      _ = vanillaBwdSqBound R_par ((cfg.depth - i.succ.val) + 1) := rfl

/-- **Arbitrary-Depth Euclidean Mini-Batch CE Gradient Bound on Parameter Balls**:
For any `setting : VanillaSetting` (`depth : ℕ`, `.relu` or `.tanh` activation), reference `θ_ref`,
dataset input norm bound `‖X u‖ ≤ R_x`, and ball residence `‖θ_E - θ_ref_E‖ ≤ R_horizon`, the
concrete Euclidean mini-batch cross-entropy gradient is bounded explicitly by `vanillaBallGradBound`
with zero external bounded-gradient hypotheses. -/
theorem vanillaEuclidMiniBatchCEGrad_norm_le_on_ball
    (setting : VanillaSetting)
    (θ_ref : VanillaParams setting.model) {R_horizon R_x : ℝ}
    (hX : ∀ u : Fin setting.data.n_samples,
      ‖(WithLp.toLp 2 (setting.data.X u) : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ R_x)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon) :
    ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤
      vanillaBallGradBound setting θ_ref R_horizon R_x := by
  let R_par : ℝ := ‖vanillaParamsToEuclid θ_ref‖ + R_horizon
  have hθ_par : ‖vanillaParamsToEuclid θ‖ ≤ R_par := by
    have htri := norm_add_le (vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref) (vanillaParamsToEuclid θ_ref)
    rw [sub_add_cancel] at htri
    dsimp [R_par]
    linarith [hball, htri]
  have hsample : ∀ idx : Fin setting.data.n_samples,
      ‖vanillaParamsToEuclid (vanillaSampleCEGrad setting idx θ)‖ ≤
        vanillaBallGradBound setting θ_ref R_horizon R_x := by
    intro idx
    let x := setting.data.X idx
    let δ_out := vanillaCELogitGrad
      (vanillaLogits setting.model θ x) (setting.data.Y idx)
    have hx_sq : ∑ c : Fin (setting.model.widths 0), x c ^ 2 ≤ R_x ^ 2 := by
      have hx_norm := hX idx
      have hsq : ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ^ 2 ≤
          R_x ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) hx_norm 2
      rwa [euclidSpace_norm_sq_eq_sum] at hsq
    have hδ_out_sq :
        ∑ c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))), δ_out c ^ 2 ≤ 2 :=
      vanillaCELogitGrad_sq_sum_le_two _ _
    have hnorm_sq :
        ‖vanillaParamsToEuclid (vanillaSampleCEGrad setting idx θ)‖ ^ 2 ≤
          ∑ i : Fin (setting.model.depth + 1),
            vanillaBwdSqBound R_par (setting.model.depth - i.val) *
              (vanillaFwdSqBound R_par R_x i.val + 1) := by
      rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
      have hlayer_le :
          (∑ r : Fin (setting.model.widths i.succ),
              ∑ c : Fin (setting.model.widths i.castSucc),
                ((vanillaSampleCEGrad setting idx θ i).W r c) ^ 2) +
            ∑ r : Fin (setting.model.widths i.succ),
              ((vanillaSampleCEGrad setting idx θ i).b r) ^ 2 ≤
          (∑ r : Fin (setting.model.widths i.succ),
              (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2) *
            ((∑ c : Fin (setting.model.widths i.castSucc),
              (vanillaActivations setting.model θ x i.castSucc c) ^ 2) + 1) := by
        have hW_eq :
            (∑ r : Fin (setting.model.widths i.succ),
                ∑ c : Fin (setting.model.widths i.castSucc),
                  ((vanillaSampleCEGrad setting idx θ i).W r c) ^ 2) =
              (∑ r : Fin (setting.model.widths i.succ),
                  (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2) *
                ∑ c : Fin (setting.model.widths i.castSucc),
                  (vanillaActivations setting.model θ x i.castSucc c) ^ 2 := by
          have hpt : ∀ r : Fin (setting.model.widths i.succ),
              (∑ c : Fin (setting.model.widths i.castSucc),
                  ((vanillaSampleCEGrad setting idx θ i).W r c) ^ 2) =
                (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2 *
                  ∑ c : Fin (setting.model.widths i.castSucc),
                    (vanillaActivations setting.model θ x i.castSucc c) ^ 2 := fun r => by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun c _ => ?_
            change (vanillaBackpropSensitivities setting.model θ x δ_out i r *
              vanillaActivations setting.model θ x i.castSucc c) ^ 2 = _
            ring
          simp_rw [hpt, ← Finset.sum_mul]
        have hb_le :
            ∑ r : Fin (setting.model.widths i.succ),
              ((vanillaSampleCEGrad setting idx θ i).b r) ^ 2 ≤
            ∑ r : Fin (setting.model.widths i.succ),
              (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2 := by
          refine Finset.sum_le_sum fun r _ => ?_
          change (biasFactor setting.model *
              vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2 ≤ _
          rw [mul_pow]
          exact mul_le_of_le_one_left (sq_nonneg _) (biasFactor_sq_le_one setting.model)
        calc (∑ r : Fin (setting.model.widths i.succ),
                ∑ c : Fin (setting.model.widths i.castSucc),
                  ((vanillaSampleCEGrad setting idx θ i).W r c) ^ 2) +
              ∑ r : Fin (setting.model.widths i.succ),
                ((vanillaSampleCEGrad setting idx θ i).b r) ^ 2
            ≤ (∑ r : Fin (setting.model.widths i.succ),
                  (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2) *
                (∑ c : Fin (setting.model.widths i.castSucc),
                  (vanillaActivations setting.model θ x i.castSucc c) ^ 2) +
              ∑ r : Fin (setting.model.widths i.succ),
                (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2 :=
              add_le_add (le_of_eq hW_eq) hb_le
          _ = (∑ r : Fin (setting.model.widths i.succ),
                  (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2) *
                ((∑ c : Fin (setting.model.widths i.castSucc),
                  (vanillaActivations setting.model θ x i.castSucc c) ^ 2) + 1) := by ring
      change (∑ r : Fin (setting.model.widths i.succ),
          ∑ c : Fin (setting.model.widths i.castSucc),
            ((vanillaSampleCEGrad setting idx θ i).W r c) ^ 2) +
        ∑ r : Fin (setting.model.widths i.succ),
          ((vanillaSampleCEGrad setting idx θ i).b r) ^ 2 ≤ _
      refine hlayer_le.trans ?_
      have hact := vanillaActivations_sq_sum_le θ hθ_par x hx_sq i.castSucc
      have hsens := vanillaBackpropSensitivities_sq_sum_le θ hθ_par x δ_out hδ_out_sq i
      have hact1 :
          (∑ c : Fin (setting.model.widths i.castSucc),
              (vanillaActivations setting.model θ x i.castSucc c) ^ 2) + 1 ≤
            vanillaFwdSqBound R_par R_x i.val + 1 := by
        simpa using add_le_add_right hact 1
      have hsens_nn :
          0 ≤ ∑ r : Fin (setting.model.widths i.succ),
            (vanillaBackpropSensitivities setting.model θ x δ_out i r) ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hfwd_nn : 0 ≤ vanillaFwdSqBound R_par R_x i.val + 1 :=
        add_nonneg (vanillaFwdSqBound_nonneg R_par R_x i.val) zero_le_one
      exact mul_le_mul hsens hact1 (add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) zero_le_one)
        (vanillaBwdSqBound_nonneg R_par _)
    have hsqrt := Real.sqrt_le_sqrt hnorm_sq
    rwa [Real.sqrt_sq (norm_nonneg _)] at hsqrt
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have havg_eq :
      vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) =
        (setting.opt.batchSize : ℝ)⁻¹ •
          ∑ m : Fin setting.opt.batchSize,
            vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ) := by
    unfold vanillaEuclidMiniBatchCEGrad
    rw [hθ_rt]
    ext ⟨i, s⟩
    cases s with
    | inl rc =>
      rcases rc with ⟨r, c⟩
      have hsum_apply : ∀ (s : Finset (Fin setting.opt.batchSize)) (idx : VanillaParamIdx setting.model),
          (∑ m ∈ s, vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ)) idx =
            ∑ m ∈ s, vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ) idx := by
        intro s idx
        induction s using Finset.cons_induction with
        | empty => simp
        | cons a s ha ih => rw [Finset.sum_cons, PiLp.add_apply, ih, Finset.sum_cons]
      change (vanillaMiniBatchCEGrad setting B θ i).W r c =
        (setting.opt.batchSize : ℝ)⁻¹ *
          (∑ m : Fin setting.opt.batchSize,
            vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ)) ⟨i, Sum.inl (r, c)⟩
      rw [hsum_apply]
      rfl
    | inr r =>
      have hsum_apply : ∀ (s : Finset (Fin setting.opt.batchSize)) (idx : VanillaParamIdx setting.model),
          (∑ m ∈ s, vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ)) idx =
            ∑ m ∈ s, vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ) idx := by
        intro s idx
        induction s using Finset.cons_induction with
        | empty => simp
        | cons a s ha ih => rw [Finset.sum_cons, PiLp.add_apply, ih, Finset.sum_cons]
      change (vanillaMiniBatchCEGrad setting B θ i).b r =
        (setting.opt.batchSize : ℝ)⁻¹ *
          (∑ m : Fin setting.opt.batchSize,
            vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ)) ⟨i, Sum.inr r⟩
      rw [hsum_apply]
      rfl
  have hm_pos : (0 : ℝ) < (setting.opt.batchSize : ℝ) :=
    Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one setting.opt.hbatchSize)
  rw [havg_eq, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hm_pos)]
  calc (setting.opt.batchSize : ℝ)⁻¹ *
        ‖∑ m : Fin setting.opt.batchSize,
          vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ)‖
      ≤ (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ m : Fin setting.opt.batchSize,
            ‖vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) θ)‖ :=
        mul_le_mul_of_nonneg_left (norm_sum_le _ _) (inv_nonneg.mpr hm_pos.le)
    _ ≤ (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ _m : Fin setting.opt.batchSize,
            vanillaBallGradBound setting θ_ref R_horizon R_x :=
        mul_le_mul_of_nonneg_left
          (Finset.sum_le_sum fun m _ => hsample (B m)) (inv_nonneg.mpr hm_pos.le)
    _ = vanillaBallGradBound setting θ_ref R_horizon R_x := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
          inv_mul_cancel_left₀ hm_pos.ne']
end
end
end Paper.Vanilla
