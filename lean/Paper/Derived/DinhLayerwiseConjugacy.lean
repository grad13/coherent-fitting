module

public import Paper.Vanilla.Optimizer
public import Paper.Derived.ConservationBreaking
import Mathlib.Tactic

/-!
# Paper.Derived.DinhLayerwiseConjugacy — Dinh Conjugacy, Lazy Converse, Stage-0 XOR Lock, Bias-Cube Walsh Identity & Fast Finite-`η` Cancellation

Self-contained Layer-2 deductive formalization (0 `sorry`, 0 `admit`, 0 `Paper.Assumptions.*` imports):
1. **§9.1** `dinhRescale`, `relu_pos_homog`, `dinhRescale_vanillaLogits_eq`, `dinhRescale_vanillaMiniBatchCEGrad`,
   `vanillaLayerwiseCESGDStep`, `vanillaLayerwiseCESGDTraj`, `dinhRescale_vanillaCESGDStep_conj`,
   `dinhRescale_vanillaCESGDTraj_conj`, `dinhRescale_euclid_norm_arbitrarily_large`.
2. **§8.2** `lazy_large_scale_order_inversion_converse`.
3. **§9.5(1)** `monotone_relu_eval`, `monotone_tanh_eval`, `stage0_affinely_nonseparable_fine_margin_lock`, `stage0_xor_2d_lock`.
4. **§9.5(2)** `cubeSign`, `walshChar`, `bias_cube_walsh_projector_eq`, `bias_cube_walsh_eigenvalue_identity`.
5. **§8.4** `relu_one_step_dipole_gate_extinction` (Thm 8.A), `super_eos_finite_step_expulsion` (Thm 8.B).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Dinh Rescaling & Exact Layerwise-LR Trajectory Conjugacy (§9.1) -/

/-- Dinh layerwise rescaling `T_c` on `VanillaParams cfg`: scales layer `0` by `c⁻¹` and other layers by `c`. -/
def dinhRescale (cfg : VanillaModelConfig) (c : ℝ) (θ : VanillaParams cfg) : VanillaParams cfg :=
  fun i => if i.val = 0 then { W := c⁻¹ • (θ i).W, b := c⁻¹ • (θ i).b } else { W := c • (θ i).W, b := c • (θ i).b }

/-- Positive homogeneity of `Paper.Vanilla.relu` for `0 ≤ c`. -/
lemma relu_pos_homog {c x : ℝ} (hc : 0 ≤ c) : Paper.Vanilla.relu (c * x) = c * Paper.Vanilla.relu x := by
  unfold Paper.Vanilla.relu; rcases le_total x 0 with hx | hx
  · rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos hc hx), max_eq_right hx, mul_zero]
  · rw [max_eq_left (mul_nonneg hc hx), max_eq_left hx]

/-- Positive scale invariance of `VanillaActivation.relu.deriv` everywhere, including `z = 0`. -/
lemma relu_deriv_pos_scale {c z : ℝ} (hc : 0 < c) :
    VanillaActivation.relu.deriv (c * z) = VanillaActivation.relu.deriv z := by
  unfold VanillaActivation.deriv; by_cases hz : 0 < z
  · simp [hz, mul_pos hc hz]
  · simp [hz, not_lt.mpr (mul_nonpos_of_nonneg_of_nonpos hc.le (not_lt.mp hz))]

private lemma biasFactor_eq_zero_of_false {cfg : VanillaModelConfig} (hbias : cfg.useBias = false) :
    biasFactor cfg = 0 := by unfold biasFactor; simp [hbias]

private lemma dinhRescale_dot_eq (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    {c : ℝ} (hc : 0 < c) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ))
    (ih : ∀ col, vanillaActivations cfg (dinhRescale cfg c θ) x i.castSucc col =
      if (i.castSucc).val = 1 then c⁻¹ * vanillaActivations cfg θ x i.castSucc col
      else vanillaActivations cfg θ x i.castSucc col) :
    dotProduct ((dinhRescale cfg c θ i).W r) (vanillaActivations cfg (dinhRescale cfg c θ) x i.castSucc) =
      if i.val = 0 then c⁻¹ * dotProduct ((θ i).W r) (vanillaActivations cfg θ x i.castSucc)
      else dotProduct ((θ i).W r) (vanillaActivations cfg θ x i.castSucc) := by
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · have hcast0 : (i.castSucc).val ≠ 1 := by simp [hi0]
    simp only [hi0, ↓reduceIte, dotProduct, dinhRescale, Matrix.smul_apply, smul_eq_mul]
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun col _ => ?_; rw [ih col, ite_eq_right hcast0]; ring
  · have hne0 : i.val ≠ 0 := by omega
    have hcast1 : (i.castSucc).val = 1 := by simp [hi1]
    simp only [hne0, ↓reduceIte, dotProduct, dinhRescale, Matrix.smul_apply, smul_eq_mul]
    refine Finset.sum_congr rfl fun col _ => ?_; rw [ih col, ite_eq_left hcast1]
    calc (c * (θ i).W r col) * (c⁻¹ * vanillaActivations cfg θ x i.castSucc col)
        = (c * c⁻¹) * ((θ i).W r col * vanillaActivations cfg θ x i.castSucc col) := by ring
      _ = (θ i).W r col * vanillaActivations cfg θ x i.castSucc col := by rw [mul_inv_cancel₀ hc.ne', one_mul]

/-- Pointwise activation scaling under `dinhRescale` for a 2-layer bias-free ReLU MLP. -/
lemma dinhRescale_vanillaActivations_apply (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (hact : cfg.activation = .relu) (hbias : cfg.useBias = false) {c : ℝ} (hc : 0 < c)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (t : Fin (cfg.depth + 2)) (r : Fin (cfg.widths t)) :
    vanillaActivations cfg (dinhRescale cfg c θ) x t r =
      if t.val = 1 then c⁻¹ * vanillaActivations cfg θ x t r else vanillaActivations cfg θ x t r := by
  have hb0 : biasFactor cfg = 0 := biasFactor_eq_zero_of_false hbias
  induction t using Fin.induction with
  | zero => simp [vanillaActivations, Fin.induction_zero]
  | succ i ih =>
    have hsucc : ∀ (ϑ : VanillaParams cfg) (k : Fin (cfg.widths i.succ)),
        vanillaActivations cfg ϑ x i.succ k =
          if i.val < cfg.depth then
            cfg.activation.eval (dotProduct ((ϑ i).W k) (vanillaActivations cfg ϑ x i.castSucc) + biasFactor cfg * (ϑ i).b k)
          else dotProduct ((ϑ i).W k) (vanillaActivations cfg ϑ x i.castSucc) + biasFactor cfg * (ϑ i).b k := fun ϑ k => by
      unfold vanillaActivations; rw [Fin.induction_succ]; split_ifs <;> rfl
    have hdot := dinhRescale_dot_eq cfg hdepth hc θ x i r ih
    rw [hsucc (dinhRescale cfg c θ) r, hsucc θ r]
    rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · have hlt : i.val < cfg.depth := by omega
      have hsucc1 : (i.succ).val = 1 := by simp [hi0]
      simp only [hi0, ↓reduceIte] at hdot
      simp only [hlt, ↓reduceIte, hb0, zero_mul, add_zero, hsucc1, hact, VanillaActivation.eval, hdot]
      exact relu_pos_homog (inv_pos.mpr hc).le
    · have hnlt : ¬ (i.val < cfg.depth) := by omega
      have hne0 : i.val ≠ 0 := by omega
      have hsucc2 : (i.succ).val ≠ 1 := by simp [hi1]
      simp only [hne0, ↓reduceIte] at hdot
      simp only [hnlt, ↓reduceIte, hb0, zero_mul, add_zero, hsucc2, hdot]

/-- **Pointwise Logit Invariance Under `dinhRescale`** (`depth = 1`, `.relu`, `useBias = false`, `0 < c`). -/
theorem dinhRescale_vanillaLogits_eq (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (hact : cfg.activation = .relu) (hbias : cfg.useBias = false) {c : ℝ} (hc : 0 < c)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    vanillaLogits cfg (dinhRescale cfg c θ) x = vanillaLogits cfg θ x := by
  funext r
  simpa [vanillaLogits, hdepth] using
    dinhRescale_vanillaActivations_apply cfg hdepth hact hbias hc θ x (Fin.last (cfg.depth + 1)) r

private lemma dinhRescale_vanillaPreactivations_apply (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (hact : cfg.activation = .relu) (hbias : cfg.useBias = false) {c : ℝ} (hc : 0 < c)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    vanillaPreactivations cfg (dinhRescale cfg c θ) x i r =
      if i.val = 0 then c⁻¹ * vanillaPreactivations cfg θ x i r else vanillaPreactivations cfg θ x i r := by
  have hb0 : biasFactor cfg = 0 := biasFactor_eq_zero_of_false hbias
  unfold vanillaPreactivations; simp only [hb0, zero_mul, add_zero]
  exact dinhRescale_dot_eq cfg hdepth hc θ x i r fun col =>
    dinhRescale_vanillaActivations_apply cfg hdepth hact hbias hc θ x i.castSucc col

private lemma dinhRescale_vanillaBackpropSensitivities_apply (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hact : cfg.activation = .relu) (hbias : cfg.useBias = false)
    {c : ℝ} (hc : 0 < c) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    vanillaBackpropSensitivities cfg (dinhRescale cfg c θ) x δ_out i r =
      if i.val = 0 then c * vanillaBackpropSensitivities cfg θ x δ_out i r
      else vanillaBackpropSensitivities cfg θ x δ_out i r := by
  induction i using Fin.reverseInduction with
  | last =>
    simp [vanillaBackpropSensitivities, Fin.reverseInduction_last, hdepth]
  | cast i ih =>
    have hi0 : i.val = 0 := by omega
    have hcast0 : (i.castSucc).val = 0 := by simp [hi0]
    have hsucc1 : (i.succ).val ≠ 0 := by simp [hi0]
    have hstep : ∀ (ϑ : VanillaParams cfg) (r₀ : Fin (cfg.widths i.castSucc.succ)),
        vanillaBackpropSensitivities cfg ϑ x δ_out i.castSucc r₀ =
          cfg.activation.deriv (vanillaPreactivations cfg ϑ x i.castSucc r₀) *
            Matrix.mulVec (Matrix.transpose (ϑ i.succ).W) (vanillaBackpropSensitivities cfg ϑ x δ_out i.succ) r₀ :=
      fun ϑ r₀ => by unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_castSucc]
    rw [hstep (dinhRescale cfg c θ) r, hstep θ r, ite_eq_left hcast0,
      dinhRescale_vanillaPreactivations_apply cfg hdepth hact hbias hc θ x i.castSucc r,
      ite_eq_left hcast0, hact, relu_deriv_pos_scale (inv_pos.mpr hc)]
    have hmv : Matrix.mulVec (Matrix.transpose (dinhRescale cfg c θ i.succ).W)
          (vanillaBackpropSensitivities cfg (dinhRescale cfg c θ) x δ_out i.succ) r =
        c * Matrix.mulVec (Matrix.transpose (θ i.succ).W) (vanillaBackpropSensitivities cfg θ x δ_out i.succ) r := by
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, dinhRescale, hsucc1, ↓reduceIte, Matrix.smul_apply, smul_eq_mul]
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => ?_; rw [ih k, ite_eq_right hsucc1]; ring
    rw [hmv]; ring

/-- **Exact Mini-Batch CE Gradient Rescaling Under `dinhRescale`**:
layer `0` gradient scales by `c`, layer `1` gradient scales by `c⁻¹`, and bias gradient is `0`. -/
theorem dinhRescale_vanillaMiniBatchCEGrad (setting : VanillaSetting) (hdepth : setting.model.depth = 1)
    (hact : setting.model.activation = .relu) (hbias : setting.model.useBias = false) {c : ℝ} (hc : 0 < c)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) (i : Fin (setting.model.depth + 1)) :
    (vanillaMiniBatchCEGrad setting B (dinhRescale setting.model c θ) i).W =
      (if i.val = 0 then c else c⁻¹) • (vanillaMiniBatchCEGrad setting B θ i).W ∧
    (vanillaMiniBatchCEGrad setting B (dinhRescale setting.model c θ) i).b = 0 ∧
    (vanillaMiniBatchCEGrad setting B θ i).b = 0 := by
  have hb0 : biasFactor setting.model = 0 := biasFactor_eq_zero_of_false hbias
  have hsampleW : ∀ (idx : Fin setting.data.n_samples) (r col),
      (vanillaSampleCEGrad setting idx (dinhRescale setting.model c θ) i).W r col =
        (if i.val = 0 then c else c⁻¹) * (vanillaSampleCEGrad setting idx θ i).W r col := by
    intro idx r col; unfold vanillaSampleCEGrad
    rw [dinhRescale_vanillaLogits_eq setting.model hdepth hact hbias hc θ (setting.data.X idx)]
    dsimp [vanillaBackpropGrad]
    rw [dinhRescale_vanillaBackpropSensitivities_apply setting.model hdepth hact hbias hc θ (setting.data.X idx) _ i r,
      dinhRescale_vanillaActivations_apply setting.model hdepth hact hbias hc θ (setting.data.X idx) i.castSucc col]
    rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · simp [hi0, mul_assoc]
    · have hne0 : i.val ≠ 0 := by omega
      have hcast1 : (i.castSucc).val = 1 := by simp [hi1]
      simp only [hne0, ↓reduceIte, hcast1]; ring
  refine ⟨?_, ?_, ?_⟩
  · ext r col
    change (vanillaMiniBatchCEGrad setting B (dinhRescale setting.model c θ) i).W r col =
      (if i.val = 0 then c else c⁻¹) * (vanillaMiniBatchCEGrad setting B θ i).W r col
    simp only [vanillaMiniBatchCEGrad]
    simp_rw [hsampleW]; rw [← Finset.mul_sum]; ring
  · ext r; simp [vanillaMiniBatchCEGrad, vanillaSampleCEGrad, vanillaBackpropGrad, hb0]
  · ext r; simp [vanillaMiniBatchCEGrad, vanillaSampleCEGrad, vanillaBackpropGrad, hb0]

/-- Single finite-`η` vanilla mini-batch CE-SGD step with layerwise step sizes `η₀` and `η₁`. -/
def vanillaLayerwiseCESGDStep (setting : VanillaSetting) (η₀ η₁ : ℝ)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) : VanillaParams setting.model :=
  let g := vanillaMiniBatchCEGrad setting B θ
  fun i => let η_i := if i.val = 0 then η₀ else η₁
    { W := (θ i).W - η_i • (g i).W, b := (θ i).b - η_i • (g i).b }

/-- Discrete trajectory of layerwise mini-batch CE-SGD along `setting.opt.batches`. -/
def vanillaLayerwiseCESGDTraj (setting : VanillaSetting) (η₀ η₁ : ℝ)
    (θ₀ : VanillaParams setting.model) : ℕ → VanillaParams setting.model
  | 0 => θ₀
  | t + 1 => vanillaLayerwiseCESGDStep setting η₀ η₁ (setting.opt.batches t) (vanillaLayerwiseCESGDTraj setting η₀ η₁ θ₀ t)

/-- **One-Step Dinh Conjugacy**: common-`η` CE-SGD from `dinhRescale cfg c θ` equals
`dinhRescale cfg c` applied to layerwise `(η * c^2, η / c^2)` CE-SGD from `θ`. -/
theorem dinhRescale_vanillaCESGDStep_conj (setting : VanillaSetting) (hdepth : setting.model.depth = 1)
    (hact : setting.model.activation = .relu) (hbias : setting.model.useBias = false) {c : ℝ} (hc : 0 < c)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (θ : VanillaParams setting.model) :
    vanillaCESGDStep setting B (dinhRescale setting.model c θ) =
      dinhRescale setting.model c
        (vanillaLayerwiseCESGDStep setting (setting.opt.η * c ^ 2) (setting.opt.η / c ^ 2) B θ) := by
  funext i
  obtain ⟨hgW, hgb', hgb⟩ := dinhRescale_vanillaMiniBatchCEGrad setting hdepth hact hbias hc B θ i
  dsimp [vanillaCESGDStep, vanillaLayerwiseCESGDStep, dinhRescale]
  by_cases hi : i.val = 0
  · simp only [hi, ↓reduceIte, hgW, hgb', hgb, smul_zero, sub_zero]; congr 1
    · ext r col; simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
      calc c⁻¹ * (θ i).W r col - setting.opt.η * (c * (vanillaMiniBatchCEGrad setting B θ i).W r col)
          = c⁻¹ * (θ i).W r col - setting.opt.η * ((c⁻¹ * c) * c) * (vanillaMiniBatchCEGrad setting B θ i).W r col := by rw [inv_mul_cancel₀ hc.ne', one_mul]; ring
        _ = c⁻¹ * ((θ i).W r col - setting.opt.η * c ^ 2 * (vanillaMiniBatchCEGrad setting B θ i).W r col) := by ring
  · simp only [hi, ↓reduceIte, hgW, hgb', hgb, smul_zero, sub_zero]; congr 1
    · ext r col; simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
      calc c * (θ i).W r col - setting.opt.η * (c⁻¹ * (vanillaMiniBatchCEGrad setting B θ i).W r col)
          = c * (θ i).W r col - (c * c⁻¹) * (setting.opt.η * c⁻¹) * (vanillaMiniBatchCEGrad setting B θ i).W r col := by rw [mul_inv_cancel₀ hc.ne', one_mul]; ring
        _ = c * ((θ i).W r col - setting.opt.η / c ^ 2 * (vanillaMiniBatchCEGrad setting B θ i).W r col) := by rw [div_eq_mul_inv]; ring

/-- **Full-Trajectory Dinh Layerwise-LR Conjugacy (`t : ℕ`)**:
common-`η` CE-SGD from `T_c(θ₀)` tracks `T_c` of layerwise `(η * c^2, η / c^2)` CE-SGD from `θ₀`
with identical logits at every step `t` and invariant bilinear LR product `(η * c^2) * (η / c^2) = η^2`. -/
theorem dinhRescale_vanillaCESGDTraj_conj (setting : VanillaSetting) (hdepth : setting.model.depth = 1)
    (hact : setting.model.activation = .relu) (hbias : setting.model.useBias = false)
    {c : ℝ} (hc : 0 < c) (θ₀ : VanillaParams setting.model) (t : ℕ) :
    vanillaCESGDTraj setting (dinhRescale setting.model c θ₀) t =
      dinhRescale setting.model c
        (vanillaLayerwiseCESGDTraj setting (setting.opt.η * c ^ 2) (setting.opt.η / c ^ 2) θ₀ t) ∧
    (∀ x, vanillaLogits setting.model (vanillaCESGDTraj setting (dinhRescale setting.model c θ₀) t) x =
      vanillaLogits setting.model
        (vanillaLayerwiseCESGDTraj setting (setting.opt.η * c ^ 2) (setting.opt.η / c ^ 2) θ₀ t) x) ∧
    (setting.opt.η * c ^ 2) * (setting.opt.η / c ^ 2) = setting.opt.η ^ 2 := by
  have htraj : ∀ n : ℕ, vanillaCESGDTraj setting (dinhRescale setting.model c θ₀) n =
      dinhRescale setting.model c
        (vanillaLayerwiseCESGDTraj setting (setting.opt.η * c ^ 2) (setting.opt.η / c ^ 2) θ₀ n) := by
    intro n; induction n with
    | zero => rfl
    | succ k ih =>
      dsimp [vanillaCESGDTraj, vanillaLayerwiseCESGDTraj]; rw [ih]
      exact dinhRescale_vanillaCESGDStep_conj setting hdepth hact hbias hc (setting.opt.batches k) _
  refine ⟨htraj t, fun x => ?_, ?_⟩
  · rw [htraj t]; exact dinhRescale_vanillaLogits_eq setting.model hdepth hact hbias hc _ x
  · calc (setting.opt.η * c ^ 2) * (setting.opt.η / c ^ 2) = setting.opt.η ^ 2 * (c ^ 2 / c ^ 2) := by ring
      _ = setting.opt.η ^ 2 := by rw [div_self (pow_ne_zero 2 hc.ne'), mul_one]

/-- **Unbounded Parameter Norm Under Function-Preserving `dinhRescale`**:
if any non-input layer weight entry `(θ i).W r col` (`i.val ≠ 0`) is nonzero, then `‖T_c(θ)‖₂`
exceeds any bound `M_norm` for sufficiently large `c > 0`. -/
theorem dinhRescale_euclid_norm_arbitrarily_large (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (hW : ∃ (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) (col : Fin (cfg.widths i.castSucc)),
      i.val ≠ 0 ∧ (θ i).W r col ≠ 0) (M_norm : ℝ) :
    ∃ c : ℝ, 0 < c ∧ M_norm < ‖vanillaParamsToEuclid (dinhRescale cfg c θ)‖ := by
  rcases hW with ⟨i, r, col, hi, hne⟩
  have habs_pos : 0 < |(θ i).W r col| := abs_pos.mpr hne
  let c : ℝ := (max M_norm 0 + 1) / |(θ i).W r col|
  have hc_pos : 0 < c := div_pos (by linarith [le_max_right M_norm 0]) habs_pos
  let u : VanillaParamSpace cfg := vanillaParamsToEuclid (dinhRescale cfg c θ)
  let idx : VanillaParamIdx cfg := ⟨i, Sum.inl (r, col)⟩
  have hcoord : u idx = c * (θ i).W r col := by
    change (dinhRescale cfg c θ i).W r col = c * (θ i).W r col; simp [dinhRescale, hi]
  have hsq : |u idx| ^ 2 ≤ ‖u‖ ^ 2 := by
    rw [sq_abs, ← real_inner_self_eq_norm_sq, PiLp.inner_apply]
    have hsingle := Finset.single_le_sum (fun (j : VanillaParamIdx cfg) _ => mul_self_nonneg (u j)) (Finset.mem_univ idx)
    change u idx * u idx ≤ ∑ j : VanillaParamIdx cfg, u j * u j at hsingle; rw [sq]; exact hsingle
  have hle : |u idx| ≤ ‖u‖ := le_of_sq_le_sq hsq (norm_nonneg u)
  have hval : |u idx| = max M_norm 0 + 1 := by
    rw [hcoord, abs_mul, abs_of_pos hc_pos]; dsimp [c]; rw [div_mul_cancel₀ _ habs_pos.ne']
  exact ⟨c, hc_pos, by linarith [le_max_left M_norm 0]⟩

/-! ## Section 2: Exact Large-Scale Lazy Order-Inversion Converse (§8.2) -/

/-- **Large-Scale Lazy Order-Inversion Converse**:
for `α = 1`, `0 < p_bar < 1 / 2`, `1 < α² / (2 * p_bar)` and `p_bar ≤ 3 / 8 → 4 / 3 ≤ α² / (2 * p_bar)`. -/
theorem lazy_large_scale_order_inversion_converse
    {p_bar α : ℝ} (hp_pos : 0 < p_bar) (hp_lt : p_bar < 1 / 2) (hα : α = 1) :
    1 < α ^ 2 / (2 * p_bar) ∧ (p_bar ≤ 3 / 8 → (4 / 3 : ℝ) ≤ α ^ 2 / (2 * p_bar)) := by
  subst hα; have hden : 0 < 2 * p_bar := by linarith
  exact ⟨(one_lt_div hden).mpr (by linarith), fun hp38 => (le_div_iff₀ hden).mpr (by linarith)⟩

/-! ## Section 3: Gate-Free Stage-0 Algebraic Lock on Affinely Non-Separable Pairs (§9.5(1)) -/

/-- Monotonicity of `VanillaActivation.relu.eval`. -/
theorem monotone_relu_eval : Monotone VanillaActivation.relu.eval := fun _ _ hxy => max_le_max hxy le_rfl

/-- Monotonicity of `VanillaActivation.tanh.eval`. -/
theorem monotone_tanh_eval : Monotone VanillaActivation.tanh.eval := by
  have hsm : StrictMono VanillaActivation.tanh.eval :=
    strictMono_of_deriv_pos fun x => by
      rw [(vanillaActivation_deriv_spec.1 x).deriv]; change 0 < 1 - (Real.tanh x) ^ 2
      rw [Real.tanh_eq_sinh_div_cosh, div_pow, sub_pos, div_lt_one (sq_pos_of_pos (Real.cosh_pos x))]
      linarith [Real.cosh_sq_sub_sinh_sq x]
  exact hsm.monotone

private lemma convex_strict_sep_false {m₀ m₁ : ℕ}
    (lam₀ : Fin m₀ → ℝ) (lam₁ : Fin m₁ → ℝ) (z₀ : Fin m₀ → ℝ) (z₁ : Fin m₁ → ℝ)
    (hlam₀ : ∀ i, 0 ≤ lam₀ i) (hsum₀ : ∑ i : Fin m₀, lam₀ i = 1)
    (hlam₁ : ∀ j, 0 ≤ lam₁ j) (hsum₁ : ∑ j : Fin m₁, lam₁ j = 1)
    (hz_eq : ∑ i : Fin m₀, lam₀ i * z₀ i = ∑ j : Fin m₁, lam₁ j * z₁ j)
    (hstrict : ∀ i j, z₀ i < z₁ j) : False := by
  have hpos_mem : ∀ {m : ℕ} (lam : Fin m → ℝ), (∀ i, 0 ≤ lam i) → ∑ i, lam i = 1 → ∃ i₀, 0 < lam i₀ :=
    fun lam hl hs => by
      by_contra h
      have hz : ∑ i, lam i = 0 := Finset.sum_eq_zero fun i _ => le_antisymm (not_lt.mp fun hi => h ⟨i, hi⟩) (hl i)
      linarith
  rcases hpos_mem lam₀ hlam₀ hsum₀ with ⟨i₀, hi₀⟩
  rcases hpos_mem lam₁ hlam₁ hsum₁ with ⟨j₀, hj₀⟩
  have hpos : 0 < ∑ i : Fin m₀, ∑ j : Fin m₁, lam₀ i * lam₁ j * (z₁ j - z₀ i) := by
    have hnn : ∀ i j, 0 ≤ lam₀ i * lam₁ j * (z₁ j - z₀ i) := fun i j =>
      mul_nonneg (mul_nonneg (hlam₀ i) (hlam₁ j)) (sub_nonneg.mpr (hstrict i j).le)
    exact lt_of_lt_of_le
      (lt_of_lt_of_le (mul_pos (mul_pos hi₀ hj₀) (sub_pos.mpr (hstrict i₀ j₀)))
        (Finset.single_le_sum (fun j _ => hnn i₀ j) (Finset.mem_univ j₀)))
      (Finset.single_le_sum (fun i _ => Finset.sum_nonneg fun j _ => hnn i j) (Finset.mem_univ i₀))
  have hsum0 : ∑ i : Fin m₀, ∑ j : Fin m₁, lam₀ i * lam₁ j * (z₁ j - z₀ i) =
      (∑ j : Fin m₁, lam₁ j * z₁ j) - (∑ i : Fin m₀, lam₀ i * z₀ i) := by
    have hpt : ∀ i j, lam₀ i * lam₁ j * (z₁ j - z₀ i) =
        lam₀ i * (lam₁ j * z₁ j) - (lam₀ i * z₀ i) * lam₁ j := fun i j => by ring
    simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hsum₀, hsum₁]; ring
  linarith

/-- **Gate-Free Stage-0 Algebraic Lock on Affinely Non-Separable Sibling Supports**:
for any monotone `σ`, `x ↦ ΔA * σ (w_star ⬝ᵥ x + b_star)` cannot separate `x₀, x₁` with intersecting convex hulls. -/
theorem stage0_affinely_nonseparable_fine_margin_lock {d m₀ m₁ : ℕ}
    (σ : ℝ → ℝ) (hmono : Monotone σ) (w_star : Fin d → ℝ) (b_star ΔA : ℝ)
    (x₀ : Fin m₀ → Fin d → ℝ) (x₁ : Fin m₁ → Fin d → ℝ) (lam₀ : Fin m₀ → ℝ) (lam₁ : Fin m₁ → ℝ)
    (hm₀ : 0 < m₀) (hm₁ : 0 < m₁) (hlam₀ : ∀ i, 0 ≤ lam₀ i) (hsum₀ : ∑ i : Fin m₀, lam₀ i = 1)
    (hlam₁ : ∀ j, 0 ≤ lam₁ j) (hsum₁ : ∑ j : Fin m₁, lam₁ j = 1)
    (hconv : ∀ col : Fin d, ∑ i : Fin m₀, lam₀ i * x₀ i col = ∑ j : Fin m₁, lam₁ j * x₁ j col) :
    ¬ ((∀ i : Fin m₀, 0 < ΔA * σ ((w_star ⬝ᵥ x₀ i) + b_star)) ∧
       (∀ j : Fin m₁, 0 < -ΔA * σ ((w_star ⬝ᵥ x₁ j) + b_star))) := by
  rintro ⟨h₀, h₁⟩
  let z₀ : Fin m₀ → ℝ := fun i => (w_star ⬝ᵥ x₀ i) + b_star
  let z₁ : Fin m₁ → ℝ := fun j => (w_star ⬝ᵥ x₁ j) + b_star
  have hz_eq : ∑ i : Fin m₀, lam₀ i * z₀ i = ∑ j : Fin m₁, lam₁ j * z₁ j := by
    have hexp : ∀ {m : ℕ} (lam : Fin m → ℝ) (x : Fin m → Fin d → ℝ), ∑ i, lam i = 1 →
        ∑ i, lam i * ((w_star ⬝ᵥ x i) + b_star) = (∑ col : Fin d, w_star col * (∑ i, lam i * x i col)) + b_star :=
      fun lam x hs => by
        simp only [dotProduct, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hs, one_mul]
        congr 1; simp_rw [Finset.mul_sum]; rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun col _ => Finset.sum_congr rfl fun i _ => by ring
    rw [hexp lam₀ x₀ hsum₀, hexp lam₁ x₁ hsum₁]; congr 1
    exact Finset.sum_congr rfl fun col _ => by rw [hconv col]
  rcases lt_trichotomy ΔA 0 with hΔ | rfl | hΔ
  · exact convex_strict_sep_false lam₀ lam₁ z₀ z₁ hlam₀ hsum₀ hlam₁ hsum₁ hz_eq fun i j => by
      have hsi : σ (z₀ i) < 0 := by nlinarith [h₀ i]
      have hsj : 0 < σ (z₁ j) := by nlinarith [h₁ j]
      exact not_le.mp fun hle => absurd (hmono hle) (not_le.mpr (hsi.trans hsj))
  · have h0 : (0 : ℝ) < 0 := by simpa using h₀ ⟨0, hm₀⟩
    have _h1 := h₁ ⟨0, hm₁⟩; linarith
  · exact convex_strict_sep_false lam₁ lam₀ z₁ z₀ hlam₁ hsum₁ hlam₀ hsum₀ hz_eq.symm fun j i => by
      have hsi : 0 < σ (z₀ i) := by nlinarith [h₀ i]
      have hsj : σ (z₁ j) < 0 := by nlinarith [h₁ j]
      exact not_le.mp fun hle => absurd (hmono hle) (not_le.mpr (hsj.trans hsi))

/-- Concrete 4-point 2D XOR witness for both `VanillaActivation.relu.eval` and `VanillaActivation.tanh.eval`. -/
theorem stage0_xor_2d_lock (w_star : Fin 2 → ℝ) (b_star ΔA : ℝ) :
    let x₀ : Fin 2 → Fin 2 → ℝ := ![ ![1, 1], ![-1, -1] ]
    let x₁ : Fin 2 → Fin 2 → ℝ := ![ ![1, -1], ![-1, 1] ]
    ¬ ((∀ i : Fin 2, 0 < ΔA * VanillaActivation.relu.eval ((w_star ⬝ᵥ x₀ i) + b_star)) ∧
       (∀ j : Fin 2, 0 < -ΔA * VanillaActivation.relu.eval ((w_star ⬝ᵥ x₁ j) + b_star))) ∧
    ¬ ((∀ i : Fin 2, 0 < ΔA * VanillaActivation.tanh.eval ((w_star ⬝ᵥ x₀ i) + b_star)) ∧
       (∀ j : Fin 2, 0 < -ΔA * VanillaActivation.tanh.eval ((w_star ⬝ᵥ x₁ j) + b_star))) := by
  intro x₀ x₁; let lam : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
  have hlam : ∀ i : Fin 2, 0 ≤ lam i := fun _ => by norm_num
  have hsum : ∑ i : Fin 2, lam i = 1 := by rw [Fin.sum_univ_two]; dsimp [lam]; norm_num
  have hconv : ∀ col : Fin 2, ∑ i : Fin 2, lam i * x₀ i col = ∑ j : Fin 2, lam j * x₁ j col := by
    intro col; rw [Fin.sum_univ_two, Fin.sum_univ_two]; fin_cases col
    · change (1 / 2 : ℝ) * 1 + (1 / 2 : ℝ) * (-1) = (1 / 2 : ℝ) * 1 + (1 / 2 : ℝ) * (-1); norm_num
    · change (1 / 2 : ℝ) * 1 + (1 / 2 : ℝ) * (-1) = (1 / 2 : ℝ) * (-1) + (1 / 2 : ℝ) * 1; norm_num
  exact
    ⟨stage0_affinely_nonseparable_fine_margin_lock VanillaActivation.relu.eval monotone_relu_eval
        w_star b_star ΔA x₀ x₁ lam lam (by omega) (by omega) hlam hsum hlam hsum hconv,
     stage0_affinely_nonseparable_fine_margin_lock VanillaActivation.tanh.eval monotone_tanh_eval
        w_star b_star ΔA x₀ x₁ lam lam (by omega) (by omega) hlam hsum hlam hsum hconv⟩

/-! ## Section 4: Bias-Cube Walsh–Fourier Eigenvalue Identity (§9.5(2)) -/

/-- Boolean-to-`±1` hypercube sign map. -/
def cubeSign (b : Bool) : ℝ := if b then 1 else -1

/-- Walsh character `χ_S(z) := ∏_{i ∈ S} z_i` on `{±1}^d`. -/
def walshChar {d : ℕ} (S : Finset (Fin d)) (z : Fin d → Bool) : ℝ := ∏ i ∈ S, cubeSign (z i)

/-- Bias-cube Walsh projector identity: `(1 + z_0) χ_S(z) = χ_S(z) + χ_{{0} ∪ S}(z)` (`0 ∉ S`). -/
lemma bias_cube_walsh_projector_eq {d : ℕ} (S : Finset (Fin (d + 1)))
    (hS : (0 : Fin (d + 1)) ∉ S) (z : Fin (d + 1) → Bool) :
    (1 + cubeSign (z 0)) * walshChar S z = walshChar S z + walshChar (insert 0 S) z ∧
    (z 0 = true → (1 + cubeSign (z 0)) * walshChar S z = 2 * walshChar S z) ∧
    (z 0 = false → (1 + cubeSign (z 0)) * walshChar S z = 0) := by
  have hins : walshChar (insert 0 S) z = cubeSign (z 0) * walshChar S z := by
    unfold walshChar; exact Finset.prod_insert hS
  refine ⟨by rw [hins]; ring, fun ht => ?_, fun hf => ?_⟩
  · rw [show cubeSign (z 0) = 1 by simp [cubeSign, ht]]; ring
  · rw [show cubeSign (z 0) = -1 by simp [cubeSign, hf]]; ring

/-- **Bias-Cube Walsh–Fourier Eigenvalue Identity**:
restricting an inner-product kernel `K` from `{±1}^{d+1}` (eigenvalues `lam_q`, `lam_q1`) to
`{z' | z' 0 = true}` gives eigenvector `χ_S` with eigenvalue `lam_q + lam_q1`. -/
theorem bias_cube_walsh_eigenvalue_identity {d : ℕ}
    (K : (Fin (d + 1) → Bool) → (Fin (d + 1) → Bool) → ℝ)
    (S : Finset (Fin (d + 1))) (hS : (0 : Fin (d + 1)) ∉ S) (lam_q lam_q1 : ℝ)
    (heig_q : ∀ z, (2 : ℝ)⁻¹ ^ (d + 1) * ∑ z' : Fin (d + 1) → Bool, K z z' * walshChar S z' = lam_q * walshChar S z)
    (heig_q1 : ∀ z, (2 : ℝ)⁻¹ ^ (d + 1) * ∑ z' : Fin (d + 1) → Bool, K z z' * walshChar (insert 0 S) z' =
      lam_q1 * walshChar (insert 0 S) z)
    (z : Fin (d + 1) → Bool) (hz : z 0 = true) :
    (2 : ℝ)⁻¹ ^ d * ∑ z' ∈ Finset.univ.filter (fun z' : Fin (d + 1) → Bool => z' 0 = true),
        K z z' * walshChar S z' = (lam_q + lam_q1) * walshChar S z := by
  have hfilter : 2 * (∑ z' ∈ Finset.univ.filter (fun z' : Fin (d + 1) → Bool => z' 0 = true),
        K z z' * walshChar S z') =
      ∑ z' : Fin (d + 1) → Bool, K z z' * ((1 + cubeSign (z' 0)) * walshChar S z') := by
    rw [Finset.mul_sum, Finset.sum_filter]; refine Finset.sum_congr rfl fun z' _ => ?_
    cases z' 0 with
    | false => simp [cubeSign]
    | true => simp [cubeSign]; ring
  have hpow : (2 : ℝ)⁻¹ ^ d = (2 : ℝ)⁻¹ ^ (d + 1) * 2 := by rw [pow_succ]; ring
  have hsplit : (∑ z' : Fin (d + 1) → Bool, K z z' * ((1 + cubeSign (z' 0)) * walshChar S z')) =
      (∑ z' : Fin (d + 1) → Bool, K z z' * walshChar S z') +
      (∑ z' : Fin (d + 1) → Bool, K z z' * walshChar (insert 0 S) z') := by
    have hterm : ∀ z', K z z' * ((1 + cubeSign (z' 0)) * walshChar S z') =
        K z z' * walshChar S z' + K z z' * walshChar (insert 0 S) z' := fun z' => by
      rw [(bias_cube_walsh_projector_eq S hS z').1]; ring
    simp_rw [hterm, Finset.sum_add_distrib]
  have hz_ins : walshChar (insert 0 S) z = walshChar S z := by
    unfold walshChar; rw [Finset.prod_insert hS, show cubeSign (z 0) = 1 by simp [cubeSign, hz], one_mul]
  rw [hpow, mul_assoc, hfilter, hsplit, mul_add, heig_q z, heig_q1 z, hz_ins]; ring

/-! ## Section 5: Fast `O(1)`-Step Finite-`η` Tension Cancellation (§8.4) -/

/-- **Theorem 8.A (One-Step Dipole Gate Extinction in `ReLU`)**:
from `α₀ = ⟪w₀, x⟫ > 0`, `r₀ < 0`, `M₀ ≥ c₀ + α₀ / (η * (-r₀) * ‖x‖²)`, one step sends `a₂ = c₀ - M₀ < 0`
across the ReLU kink (`⟪w₂', x⟫ ≤ 0`) while keeping `M₀` active (`⟪w₁', x⟫ > 0`). -/
theorem relu_one_step_dipole_gate_extinction {d : ℕ}
    (w₀ x : EuclideanSpace ℝ (Fin d)) (hα₀ : 0 < inner ℝ w₀ x) (hx : x ≠ 0)
    {η r₀ c₀ M₀ : ℝ} (hη : 0 < η) (hr₀ : r₀ < 0) (hc₀ : 0 < c₀)
    (hM₀ : c₀ + inner ℝ w₀ x / (η * (-r₀) * ‖x‖ ^ 2) ≤ M₀) :
    let a₂ : ℝ := c₀ - M₀
    let w₁' : EuclideanSpace ℝ (Fin d) := w₀ - η • (M₀ * r₀) • x
    let w₂' : EuclideanSpace ℝ (Fin d) := w₀ - η • (a₂ * r₀) • x
    a₂ < 0 ∧ inner ℝ w₂' x ≤ 0 ∧ Paper.Vanilla.relu (inner ℝ w₂' x) = 0 ∧ 0 < inner ℝ w₁' x := by
  intro a₂ w₁' w₂'
  have hD_pos : 0 < η * (-r₀) * ‖x‖ ^ 2 := mul_pos (mul_pos hη (neg_pos.mpr hr₀)) (sq_pos_of_ne_zero (norm_ne_zero_iff.mpr hx))
  have hfrac_pos : 0 < inner ℝ w₀ x / (η * (-r₀) * ‖x‖ ^ 2) := div_pos hα₀ hD_pos
  have ha₂ : a₂ < 0 := by dsimp [a₂]; linarith
  have hM₀_pos : 0 < M₀ := by linarith
  have hmul_le : c₀ * (η * (-r₀) * ‖x‖ ^ 2) + inner ℝ w₀ x ≤ M₀ * (η * (-r₀) * ‖x‖ ^ 2) := by
    have h := mul_le_mul_of_nonneg_right hM₀ hD_pos.le; rw [add_mul, div_mul_cancel₀ _ hD_pos.ne'] at h; exact h
  have hw₂_eq : inner ℝ w₂' x = inner ℝ w₀ x + (c₀ - M₀) * (η * (-r₀) * ‖x‖ ^ 2) := by
    dsimp [w₂', a₂]; rw [inner_sub_left, real_inner_smul_left, real_inner_smul_left, real_inner_self_eq_norm_sq]; ring
  have hw₂_le : inner ℝ w₂' x ≤ 0 := by rw [hw₂_eq]; linarith
  have hw₁_eq : inner ℝ w₁' x = inner ℝ w₀ x + M₀ * (η * (-r₀) * ‖x‖ ^ 2) := by
    dsimp [w₁']; rw [inner_sub_left, real_inner_smul_left, real_inner_smul_left, real_inner_self_eq_norm_sq]; ring
  exact ⟨ha₂, hw₂_le, by unfold Paper.Vanilla.relu; exact max_eq_right hw₂_le,
    by rw [hw₁_eq]; exact add_pos hα₀ (mul_pos hM₀_pos hD_pos)⟩

/-- **Theorem 8.B (`O(1)`-Step Super-EoS Expulsion)**:
if `redundancyTension a ≥ (2 + κ) / (η * lam_w)` (`η, lam_w, κ > 0`), `1 - η * τ_k(a) * lam_w` amplifies
perturbations geometrically by at least `(1 + κ) ^ T`. -/
theorem super_eos_finite_step_expulsion {k : ℕ} (a : Fin k → ℝ)
    {η lam_w κ δ₀ : ℝ} (hη : 0 < η) (hlam : 0 < lam_w) (hκ : 0 < κ)
    (htau : (2 + κ) / (η * lam_w) ≤ redundancyTension a) (hδ₀ : 0 < |δ₀|) (T : ℕ) :
    (1 + κ) ^ T * |δ₀| ≤ |(1 - η * redundancyTension a * lam_w) ^ T * δ₀| := by
  have hden : 0 < η * lam_w := mul_pos hη hlam
  have hprod : 2 + κ ≤ η * redundancyTension a * lam_w := by
    have h := mul_le_mul_of_nonneg_right htau hden.le; rw [div_mul_cancel₀ _ hden.ne'] at h; nlinarith
  have hbase : 1 + κ ≤ |1 - η * redundancyTension a * lam_w| :=
    le_trans (by linarith) (neg_le_abs (1 - η * redundancyTension a * lam_w))
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (by rw [abs_pow]; exact pow_le_pow_left₀ (by linarith) hbase T) hδ₀.le

end
end
end Paper.CoherentFitting
