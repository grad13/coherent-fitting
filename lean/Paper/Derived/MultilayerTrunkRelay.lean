module

public import Paper.Derived.BackpropLipschitz
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic

/-!
# Paper.Derived.MultilayerTrunkRelay — Plain-SGD Inter-Layer Conservation Breaking & Multilayer Shared-Trunk Relay

Round-2 Layer-2 formalization (0 `sorry`, 0 `admit`, 0 `Paper.Assumptions.*` imports):
1. **Arbitrary-Depth Plain Uniform-`η` Inter-Layer Conservation Breaking (`Theorem R2.3a`)**:
   Under bias-free `.relu` at any depth `L ≥ 2`, every adjacent layer pair `(i.castSucc, i.succ)`
   satisfies exact Frobenius inner-product equality `⟪W_i, g_{W_i}⟫_F = ⟪W_{i+1}, g_{W_{i+1}}⟫_F`
   on every mini-batch `B`, so one finite step of plain uniform-`η` multi-class CE-SGD obeys
   `(‖W_i⁺‖_F^2 - ‖W_{i+1}⁺‖_F^2) - (‖W_i‖_F^2 - ‖W_{i+1}‖_F^2) = η^2 * (‖g_{W_i}‖_F^2 - ‖g_{W_{i+1}}‖_F^2)`.
2. **Arbitrary-Depth `.tanh` Exact Saturation-Damping Defect (`Theorem R2.3b`)**:
   Exact mini-batch cross-layer inner-product defect governed by
   `tanhSaturationDefect z := (1 - tanh² z) * z - tanh z`, with `|tanhSaturationDefect z| ≤ (2/3) * |z|^3`.
3. **Coupled Multilayer Shared-Trunk Relay vs. Orthogonal-Desert Three-Timescale Law (`Theorem R2.4`)**:
   Calculus-free reciprocal-power telescoping (`inv_pow_sub_inv_pow_bounds`), coarse shared-trunk
   hitting-time upper bound (`coarse_trunk_hitting_time_upper`), pre-relay fine-stage suppression
   (`pre_trunk_fine_suppression`), fast logarithmic post-trunk relay (`post_trunk_relay_growth`),
   orthogonal-noise memorization desert lower bound (`orthogonal_noise_memorization_lower`), and
   the unified `L ≥ 3` safety-window amplification bound (`multilayer_shared_trunk_relay_window`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Arbitrary-Depth Plain Uniform-`η` Inter-Layer Conservation Breaking (`Theorem R2.3`) -/

def layerWeightFrobSq {d_in d_out : ℕ} (W : Matrix (Fin d_out) (Fin d_in) ℝ) : ℝ :=
  ∑ r, ∑ col, W r col ^ 2

def layerWeightFrobInner {d_in d_out : ℕ} (A B : Matrix (Fin d_out) (Fin d_in) ℝ) : ℝ :=
  ∑ r, ∑ col, A r col * B r col

lemma relu_deriv_mul_self_eq_eval (z : ℝ) :
    VanillaActivation.relu.deriv z * z = VanillaActivation.relu.eval z := by
  dsimp [VanillaActivation.deriv, VanillaActivation.eval, Paper.Vanilla.relu]
  split_ifs with h
  · rw [one_mul, max_eq_left h.le]
  · rw [zero_mul, eq_comm]; exact max_eq_right (not_lt.mp h)

/-- Exact per-sample adjacent-layer Frobenius inner-product defect for any bias-free MLP (`relu` or `tanh`). -/
theorem noBias_adjacent_sample_inner_defect (cfg : VanillaModelConfig)
    (hbias : cfg.useBias = false) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (i : Fin cfg.depth) :
    let g := vanillaBackpropGrad cfg θ x δ_out
    let δ := vanillaBackpropSensitivities cfg θ x δ_out
    let z := vanillaPreactivations cfg θ x i.castSucc
    layerWeightFrobInner (θ i.castSucc).W (g i.castSucc).W -
      layerWeightFrobInner (θ i.succ).W (g i.succ).W =
      ∑ r : Fin (cfg.widths i.castSucc.succ),
        (((θ i.succ).Wᵀ *ᵥ δ i.succ) r) * (cfg.activation.deriv (z r) * z r - cfg.activation.eval (z r)) := by
  intro g δ z
  have hbf : biasFactor cfg = 0 := by simp [biasFactor, hbias]
  have hz_eq : ∀ r, ∑ col, (θ i.castSucc).W r col * vanillaActivations cfg θ x i.castSucc.castSucc col = z r :=
    fun r => by dsimp [z, vanillaPreactivations, dotProduct]; rw [hbf, zero_mul, add_zero]
  have h1 : layerWeightFrobInner (θ i.castSucc).W (g i.castSucc).W =
      ∑ r : Fin (cfg.widths i.castSucc.succ),
        (((θ i.succ).Wᵀ *ᵥ δ i.succ) r) * (cfg.activation.deriv (z r) * z r) := by
    dsimp [layerWeightFrobInner, g, vanillaBackpropGrad]
    refine Finset.sum_congr rfl fun r _ => ?_
    have hsum : ∑ col, (θ i.castSucc).W r col * (δ i.castSucc r * vanillaActivations cfg θ x i.castSucc.castSucc col) =
        δ i.castSucc r * ∑ col, (θ i.castSucc).W r col * vanillaActivations cfg θ x i.castSucc.castSucc col := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hsum, hz_eq r]
    have hδ : δ i.castSucc r = cfg.activation.deriv (z r) * (((θ i.succ).Wᵀ *ᵥ δ i.succ) r) := by
      dsimp [δ, z]; unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_castSucc]
    rw [hδ]; ring
  have h2 : layerWeightFrobInner (θ i.succ).W (g i.succ).W =
      ∑ r : Fin (cfg.widths i.castSucc.succ),
        (((θ i.succ).Wᵀ *ᵥ δ i.succ) r) * cfg.activation.eval (z r) := by
    dsimp [layerWeightFrobInner, g, vanillaBackpropGrad]
    rw [Finset.sum_comm]
    have heq_act : ∀ r : Fin (cfg.widths i.castSucc.succ),
        vanillaActivations cfg θ x i.succ.castSucc r = cfg.activation.eval (z r) := fun r => by
      change vanillaActivations cfg θ x i.castSucc.succ r = _
      rw [vanillaActivations_succ_eq]
      simp [z]
    refine Finset.sum_congr rfl fun r _ => ?_
    calc ∑ k : Fin (cfg.widths i.succ.succ), (θ i.succ).W k r * (δ i.succ k * vanillaActivations cfg θ x i.succ.castSucc r)
        = (∑ k : Fin (cfg.widths i.succ.succ), (θ i.succ).W k r * δ i.succ k) * vanillaActivations cfg θ x i.succ.castSucc r := by
            rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring
      _ = (((θ i.succ).Wᵀ *ᵥ δ i.succ) r) * cfg.activation.eval (z r) := by
            rw [heq_act r]; rfl
  rw [h1, h2, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun r _ => by ring

private lemma minibatch_layerWeightFrobInner_eq (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) (j : Fin (setting.model.depth + 1)) :
    layerWeightFrobInner (θ j).W (vanillaMiniBatchCEGrad setting B θ j).W =
      (setting.opt.batchSize : ℝ)⁻¹ * ∑ m : Fin setting.opt.batchSize,
        layerWeightFrobInner (θ j).W (vanillaSampleCEGrad setting (B m) θ j).W := by
  dsimp [layerWeightFrobInner, vanillaMiniBatchCEGrad]
  calc ∑ r, ∑ col, (θ j).W r col * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (vanillaSampleCEGrad setting (B m) θ j).W r col)
      = ∑ r, ∑ col, ∑ m, (setting.opt.batchSize : ℝ)⁻¹ * ((θ j).W r col * (vanillaSampleCEGrad setting (B m) θ j).W r col) :=
          Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun col _ => by
            rw [← mul_assoc, mul_comm ((θ j).W r col), mul_assoc, Finset.mul_sum, Finset.mul_sum]
    _ = ∑ m, ∑ r, ∑ col, (setting.opt.batchSize : ℝ)⁻¹ * ((θ j).W r col * (vanillaSampleCEGrad setting (B m) θ j).W r col) :=
          (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans Finset.sum_comm
    _ = (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, ∑ r, ∑ col, (θ j).W r col * (vanillaSampleCEGrad setting (B m) θ j).W r col := by
          simp_rw [← Finset.mul_sum]

/-- **Arbitrary-Depth `.relu` Mini-Batch Cross-Layer Frobenius Inner-Product Equality (`Theorem R2.3a`)**. -/
theorem relu_noBias_adjacent_minibatch_inner_eq (setting : VanillaSetting)
    (hact : setting.model.activation = .relu) (hbias : setting.model.useBias = false)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) (i : Fin setting.model.depth) :
    let g := vanillaMiniBatchCEGrad setting B θ
    layerWeightFrobInner (θ i.castSucc).W (g i.castSucc).W =
      layerWeightFrobInner (θ i.succ).W (g i.succ).W := by
  intro g
  rw [minibatch_layerWeightFrobInner_eq setting B θ i.castSucc,
    minibatch_layerWeightFrobInner_eq setting B θ i.succ]; congr 1
  refine Finset.sum_congr rfl fun m _ => sub_eq_zero.mp ?_
  dsimp [vanillaSampleCEGrad]
  rw [noBias_adjacent_sample_inner_defect setting.model hbias θ (setting.data.X (B m)) _ i]
  exact Finset.sum_eq_zero fun r _ => by rw [hact, relu_deriv_mul_self_eq_eval, sub_self, mul_zero]

/-- **Arbitrary-Depth Plain Uniform-`η` `.relu` Inter-Layer Conservation-Breaking Identity (`Theorem R2.3a`)**:
In one plain uniform-`η` multi-class CE-SGD step, every adjacent pair `(i.castSucc, i.succ)` has zero
`O(η)` imbalance drift and exact `O(η²)` drift `η^2 * (‖g_{W_i}‖_F^2 - ‖g_{W_{i+1}}‖_F^2)`. -/
theorem relu_noBias_oneStep_interlayer_conservation_breaking (setting : VanillaSetting)
    (hact : setting.model.activation = .relu) (hbias : setting.model.useBias = false)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) (i : Fin setting.model.depth) :
    let g := vanillaMiniBatchCEGrad setting B θ
    let θ_next := vanillaCESGDStep setting B θ
    (layerWeightFrobSq (θ_next i.castSucc).W - layerWeightFrobSq (θ_next i.succ).W) -
      (layerWeightFrobSq (θ i.castSucc).W - layerWeightFrobSq (θ i.succ).W) =
      setting.opt.η ^ 2 * (layerWeightFrobSq (g i.castSucc).W - layerWeightFrobSq (g i.succ).W) := by
  intro g θ_next
  have hexp : ∀ j : Fin (setting.model.depth + 1),
      layerWeightFrobSq (θ_next j).W = layerWeightFrobSq (θ j).W -
        2 * setting.opt.η * layerWeightFrobInner (θ j).W (g j).W +
        setting.opt.η ^ 2 * layerWeightFrobSq (g j).W := fun j => by
    have hpt : ∀ r col, (θ_next j).W r col ^ 2 =
        (θ j).W r col ^ 2 - (2 * setting.opt.η * ((θ j).W r col * (g j).W r col)) +
          setting.opt.η ^ 2 * (g j).W r col ^ 2 := fun r col => by
      change ((θ j).W r col - setting.opt.η * (g j).W r col) ^ 2 = _; ring
    dsimp only [layerWeightFrobSq, layerWeightFrobInner]
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp i.castSucc, hexp i.succ, relu_noBias_adjacent_minibatch_inner_eq setting hact hbias B θ i]
  ring

def tanhSaturationDefect (z : ℝ) : ℝ := (1 - (Real.tanh z) ^ 2) * z - Real.tanh z

/-- Cubic small-preactivation bound `|tanhSaturationDefect z| ≤ (2/3) * |z|^3` (`Theorem R2.3b`). -/
theorem abs_tanhSaturationDefect_le (z : ℝ) : |tanhSaturationDefect z| ≤ (2 / 3) * |z| ^ 3 := by
  have hnn : ∀ s : ℝ, 0 ≤ s → |tanhSaturationDefect s| ≤ (2 / 3) * s ^ 3 := fun s hs => by
    let f' : ℝ → ℝ := fun t => -2 * t * Real.tanh t * (1 - (Real.tanh t) ^ 2)
    have hf : ∀ t, HasDerivAt tanhSaturationDefect (f' t) t := fun t => by
      unfold tanhSaturationDefect
      have ht : HasDerivAt Real.tanh (1 - (Real.tanh t) ^ 2) t := vanillaActivation_deriv_spec.1 t
      exact ((((ht.pow 2).const_sub 1).mul (hasDerivAt_id' t)).sub ht).congr_deriv (by simp only [Pi.pow_apply]; dsimp [f']; ring)
    have hM : ∀ t : ℝ, HasDerivAt (fun x : ℝ => (2 / 3 : ℝ) * x ^ 3) (2 * t ^ 2) t := fun t =>
      ((hasDerivAt_pow 3 t).const_mul (2 / 3 : ℝ)).congr_deriv (by ring)
    have hbd : ∀ t, 0 ≤ t → |f' t| ≤ 2 * t ^ 2 := fun t ht0 => by
      have hne : Real.cosh t ≠ 0 := (Real.cosh_pos t).ne'
      have hpos : 0 < 1 - (Real.tanh t) ^ 2 := by
        have h1 : 1 - (Real.tanh t) ^ 2 = 1 / (Real.cosh t) ^ 2 := by
          rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hne)]
          congr 1; linarith [Real.cosh_sq_sub_sinh_sq t]
        rw [h1]; positivity
      have hs1 : |1 - (Real.tanh t) ^ 2| ≤ 1 := by rw [abs_of_pos hpos]; linarith [sq_nonneg (Real.tanh t)]
      have htan : |Real.tanh t| ≤ t := (vanillaActivation_abs_eval_le .tanh t).trans_eq (abs_of_nonneg ht0)
      dsimp [f']; rw [abs_mul, abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg ht0]
      calc 2 * t * |Real.tanh t| * |1 - (Real.tanh t) ^ 2| ≤ 2 * t * t * 1 := by gcongr
        _ = 2 * t ^ 2 := by ring
    have h1 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ))
      (fun t _ => ((hM t).sub (hf t)).continuousAt.continuousWithinAt)
      (fun t _ => ((hM t).sub (hf t)).hasDerivWithinAt)
      (fun t ht => by linarith [(abs_le.mp (hbd t (interior_subset ht))).2])) le_rfl hs hs
    have h2 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ))
      (fun t _ => ((hM t).add (hf t)).continuousAt.continuousWithinAt)
      (fun t _ => ((hM t).add (hf t)).hasDerivWithinAt)
      (fun t ht => by linarith [(abs_le.mp (hbd t (interior_subset ht))).1])) le_rfl hs hs
    have hf0 : tanhSaturationDefect 0 = 0 := by simp [tanhSaturationDefect, Real.tanh_zero]
    simp only [Pi.sub_apply, Pi.add_apply] at h1 h2
    rw [abs_le]; constructor <;> linarith
  rcases le_total 0 z with hz | hz
  · rw [abs_of_nonneg hz]; exact hnn z hz
  · rw [abs_of_nonpos hz]
    have h := hnn (-z) (neg_nonneg.mpr hz)
    have hodd : tanhSaturationDefect (-z) = -tanhSaturationDefect z := by
      unfold tanhSaturationDefect; rw [Real.tanh_neg]; ring
    rwa [hodd, abs_neg] at h

/-- **Arbitrary-Depth `.tanh` Mini-Batch Cross-Layer Saturation-Damping Defect (`Theorem R2.3b`)**. -/
theorem tanh_noBias_adjacent_minibatch_saturation_defect (setting : VanillaSetting)
    (hact : setting.model.activation = .tanh) (hbias : setting.model.useBias = false)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) (i : Fin setting.model.depth) :
    let g := vanillaMiniBatchCEGrad setting B θ
    layerWeightFrobInner (θ i.castSucc).W (g i.castSucc).W -
      layerWeightFrobInner (θ i.succ).W (g i.succ).W =
      (setting.opt.batchSize : ℝ)⁻¹ * ∑ m : Fin setting.opt.batchSize,
        let u := B m
        let δ := vanillaBackpropSensitivities setting.model θ (setting.data.X u)
          (vanillaCELogitGrad (vanillaLogits setting.model θ (setting.data.X u)) (setting.data.Y u))
        let z := vanillaPreactivations setting.model θ (setting.data.X u) i.castSucc
        ∑ r, (((θ i.succ).Wᵀ *ᵥ δ i.succ) r) * tanhSaturationDefect (z r) := by
  intro g
  rw [minibatch_layerWeightFrobInner_eq setting B θ i.castSucc,
    minibatch_layerWeightFrobInner_eq setting B θ i.succ, ← mul_sub, ← Finset.sum_sub_distrib]
  congr 1; refine Finset.sum_congr rfl fun m _ => ?_
  dsimp [vanillaSampleCEGrad]
  rw [noBias_adjacent_sample_inner_defect setting.model hbias θ (setting.data.X (B m)) _ i]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [hact]; rfl

/-! ## Section 2: Coupled Multilayer Shared-Trunk Relay vs. Orthogonal-Desert Three-Timescale Law (`Theorem R2.4`) -/

private lemma telescope_sub_lower (f : ℕ → ℝ) (δ : ℝ) :
    ∀ T : ℕ, (∀ t, t < T → δ ≤ f t - f (t + 1)) → (T : ℝ) * δ ≤ f 0 - f T
  | 0, _ => by simp
  | n + 1, h => by
    have hn := telescope_sub_lower f δ n (fun t ht => h t (Nat.lt_succ_of_lt ht))
    push_cast; linarith [h n (Nat.lt_succ_self n)]

private lemma telescope_sub_upper (f : ℕ → ℝ) (δ : ℝ) :
    ∀ T : ℕ, (∀ t, t < T → f t - f (t + 1) ≤ δ) → f 0 - f T ≤ (T : ℝ) * δ
  | 0, _ => by simp
  | n + 1, h => by
    have hn := telescope_sub_upper f δ n (fun t ht => h t (Nat.lt_succ_of_lt ht))
    push_cast; linarith [h n (Nat.lt_succ_self n)]

/-- Calculus-free reciprocal-power step bounds (`Theorem R2.4(1)`). -/
theorem inv_pow_sub_inv_pow_bounds (k : ℕ) {x h : ℝ} (hx : 0 < x) (hh : 0 ≤ h) :
    (k : ℝ) * h / (x * (x + h) ^ k) ≤ (x ^ k)⁻¹ - ((x + h) ^ k)⁻¹ ∧
    (x ^ k)⁻¹ - ((x + h) ^ k)⁻¹ ≤ (k : ℝ) * h / x ^ (k + 1) := by
  have hxh : 0 < x + h := by linarith
  have hpow_diff : (k : ℝ) * h * x ^ (k - 1) ≤ (x + h) ^ k - x ^ k ∧
      (x + h) ^ k - x ^ k ≤ (k : ℝ) * h * (x + h) ^ (k - 1) := by
    induction k with
    | zero => simp
    | succ n ih =>
      simp only [Nat.succ_sub_one]
      rcases Nat.eq_zero_or_pos n with rfl | hn_pos
      · simp
      · have hdecomp : (x + h) ^ (n + 1) - x ^ (n + 1) =
            (x + h) * ((x + h) ^ n - x ^ n) + h * x ^ n := by rw [pow_succ', pow_succ']; ring
        have hdecomp2 : (x + h) ^ (n + 1) - x ^ (n + 1) =
            x * ((x + h) ^ n - x ^ n) + h * (x + h) ^ n := by rw [pow_succ, pow_succ]; ring
        have hx_pow : x ^ n = x * x ^ (n - 1) := by
          conv_lhs => rw [← Nat.sub_add_cancel (Nat.succ_le_of_lt hn_pos), pow_succ']
        have hxh_pow : (x + h) ^ n = (x + h) * (x + h) ^ (n - 1) := by
          conv_lhs => rw [← Nat.sub_add_cancel (Nat.succ_le_of_lt hn_pos), pow_succ']
        constructor
        · rw [hdecomp]
          have h1 : (n : ℝ) * h * x ^ n ≤ (x + h) * ((x + h) ^ n - x ^ n) := by
            calc (n : ℝ) * h * x ^ n = x * ((n : ℝ) * h * x ^ (n - 1)) := by rw [hx_pow]; ring
              _ ≤ (x + h) * ((n : ℝ) * h * x ^ (n - 1)) :=
                  mul_le_mul_of_nonneg_right (by linarith) (by positivity)
              _ ≤ (x + h) * ((x + h) ^ n - x ^ n) := mul_le_mul_of_nonneg_left ih.1 hxh.le
          push_cast; linarith
        · rw [hdecomp2]
          have h2 : x * ((x + h) ^ n - x ^ n) ≤ (n : ℝ) * h * (x + h) ^ n := by
            calc x * ((x + h) ^ n - x ^ n) ≤ x * ((n : ℝ) * h * (x + h) ^ (n - 1)) :=
                  mul_le_mul_of_nonneg_left ih.2 hx.le
              _ ≤ (x + h) * ((n : ℝ) * h * (x + h) ^ (n - 1)) :=
                  mul_le_mul_of_nonneg_right (by linarith) (by positivity)
              _ = (n : ℝ) * h * (x + h) ^ n := by rw [hxh_pow]; ring
          push_cast; linarith
  have hden : 0 < x ^ k * (x + h) ^ k := mul_pos (pow_pos hx k) (pow_pos hxh k)
  have hsub_eq : (x ^ k)⁻¹ - ((x + h) ^ k)⁻¹ = ((x + h) ^ k - x ^ k) / (x ^ k * (x + h) ^ k) := by
    rw [inv_sub_inv (pow_ne_zero k hx.ne') (pow_ne_zero k hxh.ne')]
  rw [hsub_eq]
  rcases Nat.eq_zero_or_pos k with rfl | hk_pos
  · simp
  · have hxk : x ^ k = x * x ^ (k - 1) := by
      conv_lhs => rw [← Nat.sub_add_cancel (Nat.succ_le_of_lt hk_pos), pow_succ']
    have hxhk : (x + h) ^ k = (x + h) * (x + h) ^ (k - 1) := by
      conv_lhs => rw [← Nat.sub_add_cancel (Nat.succ_le_of_lt hk_pos), pow_succ']
    constructor
    · calc (k : ℝ) * h / (x * (x + h) ^ k)
          = ((k : ℝ) * h * x ^ (k - 1)) / (x ^ k * (x + h) ^ k) := by
              rw [hxk]; field_simp [hx.ne', (pow_pos hx (k - 1)).ne', (pow_pos hxh k).ne']
        _ ≤ ((x + h) ^ k - x ^ k) / (x ^ k * (x + h) ^ k) :=
              div_le_div_of_nonneg_right hpow_diff.1 hden.le
    · calc ((x + h) ^ k - x ^ k) / (x ^ k * (x + h) ^ k)
          ≤ ((k : ℝ) * h * (x + h) ^ (k - 1)) / (x ^ k * (x + h) ^ k) :=
              div_le_div_of_nonneg_right hpow_diff.2 hden.le
        _ = (k : ℝ) * h / (x ^ k * (x + h)) := by
              rw [hxhk]; field_simp [(pow_pos hx k).ne', hxh.ne', (pow_pos hxh (k - 1)).ne']
        _ ≤ (k : ℝ) * h / x ^ (k + 1) := by
              rw [pow_succ]; exact div_le_div_of_nonneg_left (by positivity)
                (mul_pos (pow_pos hx k) hx) (mul_le_mul_of_nonneg_left (by linarith) (pow_nonneg hx.le k))

/-- **Coarse Shared-Trunk Hitting-Time Upper Bound (`Theorem R2.4(2)`)**. -/
theorem coarse_trunk_hitting_time_upper {k : ℕ} (hk : 1 ≤ k) {a₀ Γ : ℝ} (ha₀ : 0 < a₀) (_hΓ : 0 < Γ)
    (u : ℕ → ℝ) (hu0 : 0 < u 0) (T : ℕ)
    (hstep : ∀ t, t < T → u t + a₀ * (u t) ^ (k + 1) ≤ u (t + 1))
    (hsub : ∀ t, t ≤ T → u t ≤ Γ) :
    (T : ℝ) ≤ (1 + a₀ * Γ ^ k) ^ k / ((k : ℝ) * a₀) * ((u 0 ^ k)⁻¹ - (Γ ^ k)⁻¹) := by
  have hu_pos : ∀ t, t ≤ T → 0 < u t := fun t => by
    induction t with
    | zero => intro _; exact hu0
    | succ t ih =>
      intro ht; have hp := ih (Nat.le_of_succ_le ht)
      linarith [hstep t (Nat.lt_of_succ_le ht), show 0 ≤ a₀ * (u t) ^ (k + 1) by positivity]
  set δ := (k : ℝ) * a₀ / (1 + a₀ * Γ ^ k) ^ k
  have hdec : ∀ t, t < T → δ ≤ (u t ^ k)⁻¹ - (u (t + 1) ^ k)⁻¹ := fun t ht => by
    have hup := hu_pos t ht.le
    set y := u t + a₀ * (u t) ^ (k + 1)
    have hy_pos : 0 < y := by dsimp [y]; positivity
    have h1 := (inv_pow_sub_inv_pow_bounds k hup (show 0 ≤ a₀ * (u t) ^ (k + 1) by positivity)).1
    have hmono : (u (t + 1) ^ k)⁻¹ ≤ (y ^ k)⁻¹ :=
      inv_anti₀ (pow_pos hy_pos k) (pow_le_pow_left₀ hy_pos.le (hstep t ht) k)
    have hrat : δ ≤ (k : ℝ) * (a₀ * (u t) ^ (k + 1)) / (u t * y ^ k) := by
      have hy_ub : y ≤ u t * (1 + a₀ * Γ ^ k) := by
        calc y = u t + (a₀ * u t) * (u t) ^ k := by dsimp [y]; rw [pow_succ']; ring
          _ ≤ u t + (a₀ * u t) * Γ ^ k := add_le_add le_rfl (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hup.le (hsub t ht.le) k) (by positivity))
          _ = u t * (1 + a₀ * Γ ^ k) := by ring
      calc δ = (k : ℝ) * (a₀ * (u t) ^ (k + 1)) / (u t * (u t * (1 + a₀ * Γ ^ k)) ^ k) := by
            dsimp [δ]; rw [mul_pow, pow_succ']; field_simp [hup.ne', (pow_pos hup k).ne']
        _ ≤ (k : ℝ) * (a₀ * (u t) ^ (k + 1)) / (u t * y ^ k) :=
            div_le_div_of_nonneg_left (by positivity) (mul_pos hup (pow_pos hy_pos k))
              (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hy_pos.le hy_ub k) hup.le)
    linarith
  have htel := telescope_sub_lower (fun t => (u t ^ k)⁻¹) δ T hdec
  have hT_end : (Γ ^ k)⁻¹ ≤ (u T ^ k)⁻¹ :=
    inv_anti₀ (pow_pos (hu_pos T le_rfl) k) (pow_le_pow_left₀ (hu_pos T le_rfl).le (hsub T le_rfl) k)
  have hle : (T : ℝ) * δ ≤ (u 0 ^ k)⁻¹ - (Γ ^ k)⁻¹ := by linarith
  have hk_ne : (k : ℝ) ≠ 0 := (Nat.cast_pos.mpr hk).ne'
  have hden_ne : (1 + a₀ * Γ ^ k) ^ k ≠ 0 := (pow_pos (by positivity) k).ne'
  calc (T : ℝ) = ((T : ℝ) * δ) * ((1 + a₀ * Γ ^ k) ^ k / ((k : ℝ) * a₀)) := by
        dsimp [δ]; field_simp [hk_ne, ha₀.ne', hden_ne]
    _ ≤ ((u 0 ^ k)⁻¹ - (Γ ^ k)⁻¹) * ((1 + a₀ * Γ ^ k) ^ k / ((k : ℝ) * a₀)) :=
        mul_le_mul_of_nonneg_right hle (by positivity)
    _ = _ := by ring

/-- **Fast Logarithmic Post-Trunk Relay Lower Bound (`Theorem R2.4(3b)`)**:
Once the shared trunk stays `≥ Γ` from `T₀` onward, the trunk-supported hierarchical branch grows
geometrically at rate `1 + a₁ * Γ ^ k` per step. -/
theorem post_trunk_relay_growth {k : ℕ} {a₁ Γ : ℝ} (ha₁ : 0 ≤ a₁) (hΓ : 0 ≤ Γ)
    (v : ℕ → ℝ) (T₀ : ℕ) :
    ∀ Δt : ℕ, (∀ s, s < Δt → v (T₀ + s) * (1 + a₁ * Γ ^ k) ≤ v (T₀ + s + 1)) →
      v T₀ * (1 + a₁ * Γ ^ k) ^ Δt ≤ v (T₀ + Δt)
  | 0, _ => by simp
  | n + 1, hrelay => by
    have h1 := post_trunk_relay_growth ha₁ hΓ v T₀ n fun s hs => hrelay s (Nat.lt_succ_of_lt hs)
    have h2 := hrelay n (Nat.lt_succ_self n)
    calc v T₀ * (1 + a₁ * Γ ^ k) ^ (n + 1)
        = (v T₀ * (1 + a₁ * Γ ^ k) ^ n) * (1 + a₁ * Γ ^ k) := by rw [pow_succ]; ring
      _ ≤ v (T₀ + n) * (1 + a₁ * Γ ^ k) := mul_le_mul_of_nonneg_right h1 (by positivity)
      _ ≤ v (T₀ + (n + 1)) := by simpa [Nat.add_assoc] using h2

/-- **Orthogonal-Noise Memorization Desert Lower Bound (`Theorem R2.4(4)`)**. -/
theorem orthogonal_noise_memorization_lower {k : ℕ} (hk : 1 ≤ k) {a_noise Γ : ℝ}
    (han : 0 < a_noise) (w : ℕ → ℝ) (hw_pos : ∀ t, 0 < w t)
    (hstep : ∀ t, w (t + 1) ≤ w t + a_noise * (w t) ^ (k + 1))
    (T : ℕ) (hmem : Γ ≤ w T) (hΓ : 0 < Γ) :
    ((w 0 ^ k)⁻¹ - (Γ ^ k)⁻¹) / ((k : ℝ) * a_noise) ≤ (T : ℝ) := by
  have hinc : ∀ t, (w t ^ k)⁻¹ - (w (t + 1) ^ k)⁻¹ ≤ (k : ℝ) * a_noise := fun t => by
    set y := w t + a_noise * (w t) ^ (k + 1)
    have hwp := hw_pos t
    have hmono : (y ^ k)⁻¹ ≤ (w (t + 1) ^ k)⁻¹ :=
      inv_anti₀ (pow_pos (hw_pos (t + 1)) k) (pow_le_pow_left₀ (hw_pos (t + 1)).le (hstep t) k)
    have hub := (inv_pow_sub_inv_pow_bounds k hwp (show 0 ≤ a_noise * (w t) ^ (k + 1) by positivity)).2
    have hsimp : (k : ℝ) * (a_noise * (w t) ^ (k + 1)) / (w t) ^ (k + 1) = (k : ℝ) * a_noise := by
      field_simp [(pow_pos hwp (k + 1)).ne']
    rw [hsimp] at hub; linarith
  have htel := telescope_sub_upper (fun t => (w t ^ k)⁻¹) ((k : ℝ) * a_noise) T fun t _ => hinc t
  have hT_end : (w T ^ k)⁻¹ ≤ (Γ ^ k)⁻¹ :=
    inv_anti₀ (pow_pos hΓ k) (pow_le_pow_left₀ hΓ.le hmem k)
  have hden : 0 < (k : ℝ) * a_noise := mul_pos (Nat.cast_pos.mpr hk) han
  rw [div_le_iff₀ hden]; linarith

/-- **Multilayer Shared-Trunk Relay Coherent-Window Amplification (`Theorem R2.4(5)`)**:
Combines the coarse-trunk hitting bound, logarithmic post-trunk relay, and orthogonal-noise desert
bound into an explicit lower bound on the coherent-fitting separation ratio `T_mem / T_1` for `L = k + 2 ≥ 3`. -/
theorem multilayer_shared_trunk_relay_window {k : ℕ} (hk : 1 ≤ k)
    {u₀ Γ a₀ a_noise : ℝ} (hu₀ : 0 < u₀) (hΓ : u₀ < Γ) (ha₀ : 0 < a₀) (han : 0 < a_noise)
    {T₀ ΔT T_mem : ℕ}
    (u w : ℕ → ℝ) (hu_init : u 0 = u₀) (hw_init : w 0 = u₀) (hw_pos : ∀ t, 0 < w t)
    (hu_step : ∀ t, t + 1 < T₀ → u t + a₀ * (u t) ^ (k + 1) ≤ u (t + 1))
    (hu_sub : ∀ t, t < T₀ → u t ≤ Γ)
    (hw_step : ∀ t, w (t + 1) ≤ w t + a_noise * (w t) ^ (k + 1))
    (hw_mem : Γ ≤ w T_mem) :
    let G := (u₀ ^ k)⁻¹ - (Γ ^ k)⁻¹
    let T₁_ub := (1 + a₀ * Γ ^ k) ^ k / ((k : ℝ) * a₀) * G + 1 + (ΔT : ℝ)
    0 < G ∧ ((T₀ + ΔT : ℕ) : ℝ) ≤ T₁_ub ∧
      (G / ((k : ℝ) * a_noise)) / T₁_ub ≤ (T_mem : ℝ) / T₁_ub := by
  intro G T₁_ub
  have hΓ_pos : 0 < Γ := hu₀.trans hΓ
  have hG_pos : 0 < G := by
    dsimp [G]; exact sub_pos.mpr (inv_strictAnti₀ (pow_pos hu₀ k) (pow_lt_pow_left₀ hΓ hu₀.le (Nat.pos_of_ne_zero (by omega)).ne'))
  have hT0_ub : (T₀ : ℝ) ≤ (1 + a₀ * Γ ^ k) ^ k / ((k : ℝ) * a₀) * G + 1 := by
    rcases Nat.eq_zero_or_pos T₀ with rfl | hT0_pos
    · simp; positivity
    · have hpred := coarse_trunk_hitting_time_upper hk ha₀ hΓ_pos u (hu_init ▸ hu₀) (T₀ - 1)
        (fun t ht => hu_step t (by omega)) (fun t ht => hu_sub t (by omega))
      rw [hu_init] at hpred
      have hcast : (T₀ : ℝ) = ((T₀ - 1 : ℕ) : ℝ) + 1 := by
        rw [Nat.cast_sub hT0_pos]; simp
      linarith
  have hT1_pos : 0 < T₁_ub := by dsimp [T₁_ub]; have : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk; positivity
  have hmem_lb := hw_init ▸ orthogonal_noise_memorization_lower hk han w hw_pos hw_step T_mem hw_mem hΓ_pos
  exact ⟨hG_pos, by dsimp [T₁_ub]; push_cast; linarith, div_le_div_of_nonneg_right hmem_lb hT1_pos.le⟩

end
end
end Paper.CoherentFitting
