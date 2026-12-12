module

public import Paper.Derived.ConservationBreaking
public import Paper.Derived.BackpropLipschitz
import Mathlib.Tactic

/-!
# Paper.Derived.RelativeDepthOperator — Relative Depth `(L - 1) ↪ L` & Width-Depth Bifibration Operator

Layer-2 formalization (0 `sorry`, 0 `admit`, 0 `Paper.Assumptions.*` imports) unifying horizontal
Kronecker width stages (`段`: `a ∈ 𝒜_k`, `τ_k(a)`) and vertical depth insertion (`層`: `W = B * A`):
1. `relu_per_neuron_minibatch_inner_eq`, `relu_per_neuron_oneStep_conservation_breaking` (`Theorem U.1`);
2. `signed_pair_gate_partition_kernel`, `joint_width_depth_forward_eq`, `joint_width_depth_master_linear_step`,
   `joint_sylvester_tension_width_product`, `relative_depth_four_term_output_decomposition` (`Theorem U.2`);
3. `sylvester_rank1_or_relay_and_barrier` (`Theorem U.3`), `coherent_pseudo_minimum_one_step_xor_escape` (`Theorem U.4`);
4. `joint_width_depth_variational_lower_bound` (`Theorem U.5`), `joint_sylvester_igr_dirichlet_duality`,
   `bilinear_matrix_conservation_breaking_and_oblique_counterexample` (`Theorem U.6`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Arbitrary-Depth Per-Neuron With-Bias `.relu` Conservation Breaking (`Theorem U.1`) -/

private lemma relu_deriv_mul_self (z : ℝ) :
    VanillaActivation.relu.deriv z * z = VanillaActivation.relu.eval z := by
  dsimp [VanillaActivation.deriv, VanillaActivation.eval, Paper.Vanilla.relu]
  split_ifs with h
  · rw [one_mul, max_eq_left h.le]
  · rw [zero_mul, eq_comm]; exact max_eq_right (not_lt.mp h)

/-- **Arbitrary-Depth Per-Neuron Incoming-vs-Outgoing Inner-Product Equality (`Theorem U.1a`)**:
For any `.relu` MLP (`cfg.useBias` unrestricted — holds both with and without biases!), every hidden
neuron `r` at every hidden boundary `i : Fin setting.model.depth` satisfies exact mini-batch balance
`⟪w_in(i,r), g_in(i,r)⟫ + b(i,r) * g_b(i,r) = ⟪w_out(i+1,r), g_out(i+1,r)⟫`. -/
theorem relu_per_neuron_minibatch_inner_eq (setting : VanillaSetting)
    (hact : setting.model.activation = .relu)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) (i : Fin setting.model.depth)
    (r : Fin (setting.model.widths i.castSucc.succ)) :
    let g := vanillaMiniBatchCEGrad setting B θ
    let r_next : Fin (setting.model.widths i.succ.castSucc) := r
    (∑ col, (θ i.castSucc).W r col * (g i.castSucc).W r col) + (θ i.castSucc).b r * (g i.castSucc).b r =
      ∑ k, (θ i.succ).W k r_next * (g i.succ).W k r_next := by
  intro g r_next
  have hsample : ∀ idx : Fin setting.data.n_samples,
      let gs := vanillaSampleCEGrad setting idx θ
      (∑ col, (θ i.castSucc).W r col * (gs i.castSucc).W r col) + (θ i.castSucc).b r * (gs i.castSucc).b r =
        ∑ k, (θ i.succ).W k r_next * (gs i.succ).W k r_next := fun idx => by
    intro gs
    set x := setting.data.X idx
    set δ_out := vanillaCELogitGrad (vanillaLogits setting.model θ x) (setting.data.Y idx)
    set δ := vanillaBackpropSensitivities setting.model θ x δ_out
    set z := vanillaPreactivations setting.model θ x i.castSucc r
    have h_in : (∑ col, (θ i.castSucc).W r col * (gs i.castSucc).W r col) + (θ i.castSucc).b r * (gs i.castSucc).b r = δ i.castSucc r * z := by
      dsimp [gs, vanillaSampleCEGrad, vanillaBackpropGrad, z, vanillaPreactivations, dotProduct]
      have h1 : ∑ col, (θ i.castSucc).W r col * (δ i.castSucc r * vanillaActivations setting.model θ x i.castSucc.castSucc col) =
          δ i.castSucc r * ∑ col, (θ i.castSucc).W r col * vanillaActivations setting.model θ x i.castSucc.castSucc col := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
      rw [h1]; ring
    have h_δ : δ i.castSucc r * z = (((θ i.succ).Wᵀ *ᵥ δ i.succ) r_next) * setting.model.activation.eval z := by
      have hd : δ i.castSucc r = setting.model.activation.deriv z * (((θ i.succ).Wᵀ *ᵥ δ i.succ) r_next) := by dsimp [δ, z, r_next]; unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_castSucc]
      rw [hd, mul_assoc, mul_comm (((θ i.succ).Wᵀ *ᵥ δ i.succ) r_next) z, ← mul_assoc, hact, relu_deriv_mul_self]; ring
    have h_out : ∑ k, (θ i.succ).W k r_next * (gs i.succ).W k r_next = (((θ i.succ).Wᵀ *ᵥ δ i.succ) r_next) * setting.model.activation.eval z := by
      have hact_eq : vanillaActivations setting.model θ x i.succ.castSucc r_next = setting.model.activation.eval z := by change vanillaActivations setting.model θ x i.castSucc.succ r = _; rw [vanillaActivations_succ_eq]; simp [z]
      change ∑ k, (θ i.succ).W k r_next * (δ i.succ k * vanillaActivations setting.model θ x i.succ.castSucc r_next) = (∑ k, (θ i.succ).W k r_next * δ i.succ k) * setting.model.activation.eval z
      rw [hact_eq, Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring
    rw [h_in, h_δ, h_out]
  dsimp [g, vanillaMiniBatchCEGrad]
  have hlhs : (∑ col, (θ i.castSucc).W r col * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (vanillaSampleCEGrad setting (B m) θ i.castSucc).W r col)) +
      (θ i.castSucc).b r * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (vanillaSampleCEGrad setting (B m) θ i.castSucc).b r) =
      (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, ((∑ col, (θ i.castSucc).W r col * (vanillaSampleCEGrad setting (B m) θ i.castSucc).W r col) +
        (θ i.castSucc).b r * (vanillaSampleCEGrad setting (B m) θ i.castSucc).b r) := by
    have hw : ∑ col, (θ i.castSucc).W r col * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (vanillaSampleCEGrad setting (B m) θ i.castSucc).W r col) =
        (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, ∑ col, (θ i.castSucc).W r col * (vanillaSampleCEGrad setting (B m) θ i.castSucc).W r col := by
      calc _ = ∑ col, ∑ m, (setting.opt.batchSize : ℝ)⁻¹ * ((θ i.castSucc).W r col * (vanillaSampleCEGrad setting (B m) θ i.castSucc).W r col) := Finset.sum_congr rfl fun col _ => by rw [← mul_assoc, mul_comm ((θ i.castSucc).W r col), mul_assoc, Finset.mul_sum, Finset.mul_sum]
        _ = ∑ m, ∑ col, (setting.opt.batchSize : ℝ)⁻¹ * ((θ i.castSucc).W r col * (vanillaSampleCEGrad setting (B m) θ i.castSucc).W r col) := Finset.sum_comm
        _ = _ := by simp_rw [← Finset.mul_sum]
    have hb : (θ i.castSucc).b r * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (vanillaSampleCEGrad setting (B m) θ i.castSucc).b r) =
        (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (θ i.castSucc).b r * (vanillaSampleCEGrad setting (B m) θ i.castSucc).b r := by rw [← mul_assoc, mul_comm ((θ i.castSucc).b r), mul_assoc, Finset.mul_sum]
    rw [hw, hb, ← mul_add, ← Finset.sum_add_distrib]
  have hrhs : ∑ k, (θ i.succ).W k r_next * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (vanillaSampleCEGrad setting (B m) θ i.succ).W k r_next) =
      (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, ∑ k, (θ i.succ).W k r_next * (vanillaSampleCEGrad setting (B m) θ i.succ).W k r_next := by
    calc _ = ∑ k, ∑ m, (setting.opt.batchSize : ℝ)⁻¹ * ((θ i.succ).W k r_next * (vanillaSampleCEGrad setting (B m) θ i.succ).W k r_next) := Finset.sum_congr rfl fun k _ => by rw [← mul_assoc, mul_comm ((θ i.succ).W k r_next), mul_assoc, Finset.mul_sum, Finset.mul_sum]
      _ = ∑ m, ∑ k, (setting.opt.batchSize : ℝ)⁻¹ * ((θ i.succ).W k r_next * (vanillaSampleCEGrad setting (B m) θ i.succ).W k r_next) := Finset.sum_comm
      _ = _ := by simp_rw [← Finset.mul_sum]
  rw [hlhs, hrhs]; congr 1; exact Finset.sum_congr rfl fun m _ => hsample (B m)

/-- **Arbitrary-Depth Per-Neuron With-Bias `.relu` One-Step Conservation Breaking (`Theorem U.1b`)**. -/
theorem relu_per_neuron_oneStep_conservation_breaking (setting : VanillaSetting)
    (hact : setting.model.activation = .relu)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) (i : Fin setting.model.depth)
    (r : Fin (setting.model.widths i.castSucc.succ)) :
    let g := vanillaMiniBatchCEGrad setting B θ
    let θ_next := vanillaCESGDStep setting B θ
    let r_next : Fin (setting.model.widths i.succ.castSucc) := r
    (((∑ col, (θ_next i.castSucc).W r col ^ 2) + (θ_next i.castSucc).b r ^ 2 - ∑ k, (θ_next i.succ).W k r_next ^ 2) -
      ((∑ col, (θ i.castSucc).W r col ^ 2) + (θ i.castSucc).b r ^ 2 - ∑ k, (θ i.succ).W k r_next ^ 2)) =
      setting.opt.η ^ 2 * ((∑ col, (g i.castSucc).W r col ^ 2) + (g i.castSucc).b r ^ 2 - ∑ k, (g i.succ).W k r_next ^ 2) := by
  intro g θ_next r_next
  have hin_sq : ∑ col, (θ_next i.castSucc).W r col ^ 2 = (∑ col, (θ i.castSucc).W r col ^ 2) -
      2 * setting.opt.η * (∑ col, (θ i.castSucc).W r col * (g i.castSucc).W r col) + setting.opt.η ^ 2 * ∑ col, (g i.castSucc).W r col ^ 2 := by
    have hpt : ∀ col, (θ_next i.castSucc).W r col ^ 2 = (θ i.castSucc).W r col ^ 2 -
        2 * setting.opt.η * ((θ i.castSucc).W r col * (g i.castSucc).W r col) + setting.opt.η ^ 2 * (g i.castSucc).W r col ^ 2 := fun col => by
      change ((θ i.castSucc).W r col - setting.opt.η * (g i.castSucc).W r col) ^ 2 = _; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hb_sq : (θ_next i.castSucc).b r ^ 2 = (θ i.castSucc).b r ^ 2 -
      2 * setting.opt.η * ((θ i.castSucc).b r * (g i.castSucc).b r) + setting.opt.η ^ 2 * (g i.castSucc).b r ^ 2 := by
    change ((θ i.castSucc).b r - setting.opt.η * (g i.castSucc).b r) ^ 2 = _; ring
  have hout_sq : ∑ k, (θ_next i.succ).W k r_next ^ 2 = (∑ k, (θ i.succ).W k r_next ^ 2) -
      2 * setting.opt.η * (∑ k, (θ i.succ).W k r_next * (g i.succ).W k r_next) + setting.opt.η ^ 2 * ∑ k, (g i.succ).W k r_next ^ 2 := by
    have hpt : ∀ k, (θ_next i.succ).W k r_next ^ 2 = (θ i.succ).W k r_next ^ 2 -
        2 * setting.opt.η * ((θ i.succ).W k r_next * (g i.succ).W k r_next) + setting.opt.η ^ 2 * (g i.succ).W k r_next ^ 2 := fun k => by
      change ((θ i.succ).W k r_next - setting.opt.η * (g i.succ).W k r_next) ^ 2 = _; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hbal : (∑ col, (θ i.castSucc).W r col * (g i.castSucc).W r col) + (θ i.castSucc).b r * (g i.castSucc).b r =
      ∑ k, (θ i.succ).W k r_next * (g i.succ).W k r_next := relu_per_neuron_minibatch_inner_eq setting hact B θ i r
  have hbal2 : 2 * setting.opt.η * ((∑ col, (θ i.castSucc).W r col * (g i.castSucc).W r col) + (θ i.castSucc).b r * (g i.castSucc).b r) =
      2 * setting.opt.η * ∑ k, (θ i.succ).W k r_next * (g i.succ).W k r_next := congrArg (2 * setting.opt.η * ·) hbal
  rw [hin_sq, hb_sq, hout_sq]; linarith

/-! ## Section 2: Exact Relative `(L - 1) ↪ L` Signed-Pair Lift, Gate-Partition Kernel & Joint Width-Depth Master Update (`Theorem U.2`) -/

def realSign (u : ℝ) : ℝ := if 0 < u then 1 else if u < 0 then -1 else 0

lemma relu_sub_neg_relu (u : ℝ) : Paper.Vanilla.relu u - Paper.Vanilla.relu (-u) = u := by
  dsimp [Paper.Vanilla.relu]
  rcases le_total 0 u with hu | hu
  · rw [max_eq_left hu, max_eq_right (neg_nonpos.mpr hu), sub_zero]
  · rw [max_eq_right hu, max_eq_left (neg_nonneg.mpr hu)]; ring

lemma relu_add_neg_relu (u : ℝ) : Paper.Vanilla.relu u + Paper.Vanilla.relu (-u) = |u| := by
  dsimp [Paper.Vanilla.relu]
  rcases le_total 0 u with hu | hu
  · rw [max_eq_left hu, max_eq_right (neg_nonpos.mpr hu), add_zero, abs_of_nonneg hu]
  · rw [max_eq_right hu, max_eq_left (neg_nonneg.mpr hu), zero_add, abs_of_nonpos hu]

/-- **Exact Information-Partition Coincidence Kernel Identity (`Theorem U.2b`)**:
Under the signed-pair `.relu` relative depth lift `(L - 1) ↪ L`, both the backward derivative
coupling and the forward activation coupling split identically into `1/2` (parent linear kernel)
plus `(1/2) * sgn(u) * sgn(v)` (half-space information-partition refinement kernel `ℱ_{ℓ-1} → ℱ_ℓ`). -/
theorem signed_pair_gate_partition_kernel {u v : ℝ} (hu : u ≠ 0) (hv : v ≠ 0) :
    VanillaActivation.relu.deriv u * VanillaActivation.relu.deriv v +
      VanillaActivation.relu.deriv (-u) * VanillaActivation.relu.deriv (-v) =
      (1 + realSign u * realSign v) / 2 ∧
    Paper.Vanilla.relu u * Paper.Vanilla.relu v + Paper.Vanilla.relu (-u) * Paper.Vanilla.relu (-v) =
      ((1 + realSign u * realSign v) / 2) * (u * v) := by
  dsimp [VanillaActivation.deriv, Paper.Vanilla.relu, realSign]
  rcases lt_or_gt_of_ne hu with hu_neg | hu_pos <;> rcases lt_or_gt_of_ne hv with hv_neg | hv_pos
  · have hnu : ¬ 0 < u := not_lt.mpr hu_neg.le; have hnv : ¬ 0 < v := not_lt.mpr hv_neg.le
    have hpu : 0 < -u := neg_pos.mpr hu_neg; have hpv : 0 < -v := neg_pos.mpr hv_neg
    simp only [hnu, hnv, hu_neg, hv_neg, hpu, hpv, ↓reduceIte, max_eq_right hu_neg.le,
      max_eq_right hv_neg.le, max_eq_left hpu.le, max_eq_left hpv.le]; constructor <;> ring
  · have hnu : ¬ 0 < u := not_lt.mpr hu_neg.le; have hpu : 0 < -u := neg_pos.mpr hu_neg; have hnv : ¬ 0 < -v := not_lt.mpr (neg_nonpos.mpr hv_pos.le)
    simp only [hnu, hv_pos, hu_neg, hpu, hnv, ↓reduceIte, max_eq_right hu_neg.le, max_eq_left hv_pos.le, max_eq_left hpu.le, max_eq_right (neg_nonpos.mpr hv_pos.le)]; constructor <;> ring
  · have hnv : ¬ 0 < v := not_lt.mpr hv_neg.le; have hpv : 0 < -v := neg_pos.mpr hv_neg; have hnu : ¬ 0 < -u := not_lt.mpr (neg_nonpos.mpr hu_pos.le)
    simp only [hu_pos, hnv, hv_neg, hnu, hpv, ↓reduceIte, max_eq_left hu_pos.le, max_eq_right hv_neg.le, max_eq_right (neg_nonpos.mpr hu_pos.le), max_eq_left hpv.le]; constructor <;> ring
  · have hnu : ¬ 0 < -u := not_lt.mpr (neg_nonpos.mpr hu_pos.le); have hnv : ¬ 0 < -v := not_lt.mpr (neg_nonpos.mpr hv_pos.le)
    simp only [hu_pos, hv_pos, hnu, hnv, ↓reduceIte, max_eq_left hu_pos.le, max_eq_left hv_pos.le, max_eq_right (neg_nonpos.mpr hu_pos.le), max_eq_right (neg_nonpos.mpr hv_pos.le)]; constructor <;> ring

/-- **Exact Iso-Functional Joint Width-Depth Forward Lift (`Theorem U.2a`)**. -/
theorem joint_width_depth_forward_eq {d_in r d_out k : ℕ}
    (A : Matrix (Fin r) (Fin d_in) ℝ) (B : Matrix (Fin d_out) (Fin r) ℝ)
    (a : Fin k → ℝ) (ha : ∑ c : Fin k, a c = 1) (h : Fin d_in → ℝ) :
    (fun o => ∑ c : Fin k, a c * ∑ m : Fin r,
      (B o m * Paper.Vanilla.relu ((A *ᵥ h) m) - B o m * Paper.Vanilla.relu (-((A *ᵥ h) m)))) =
      ((B * A) *ᵥ h) := by
  funext o
  have h1 : ∀ c : Fin k, ∑ m : Fin r,
      (B o m * Paper.Vanilla.relu ((A *ᵥ h) m) - B o m * Paper.Vanilla.relu (-((A *ᵥ h) m))) =
      ((B * A) *ᵥ h) o := fun _ => by
    calc _ = ∑ m : Fin r, B o m * (Paper.Vanilla.relu ((A *ᵥ h) m) - Paper.Vanilla.relu (-((A *ᵥ h) m))) :=
          Finset.sum_congr rfl fun _ _ => by ring
      _ = ∑ m : Fin r, B o m * (A *ᵥ h) m := Finset.sum_congr rfl fun m _ => by rw [relu_sub_neg_relu]
      _ = ((B * A) *ᵥ h) o := by
          simp only [Matrix.mulVec, dotProduct, Matrix.mul_apply]; simp_rw [Finset.sum_mul]; rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun m _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
  calc ∑ c : Fin k, a c * ∑ m : Fin r, (B o m * Paper.Vanilla.relu ((A *ᵥ h) m) - B o m * Paper.Vanilla.relu (-((A *ᵥ h) m)))
      = ∑ c : Fin k, a c * ((B * A) *ᵥ h) o := Finset.sum_congr rfl fun c _ => congrArg (a c * ·) (h1 c)
    _ = ((B * A) *ᵥ h) o := by rw [← Finset.sum_mul, ha, one_mul]

/-- **Joint Width-Depth Master One-Step Effective Linear Operator Identity (`Theorem U.2c`)**. -/
theorem joint_width_depth_master_linear_step {d_in r d_out k : ℕ}
    (A : Matrix (Fin r) (Fin d_in) ℝ) (B : Matrix (Fin d_out) (Fin r) ℝ)
    (G : Matrix (Fin d_out) (Fin d_in) ℝ) (a : Fin k → ℝ) (ha : ∑ c : Fin k, a c = 1) (η : ℝ) :
    let W := B * A
    let A_lin_next : Fin k → Matrix (Fin r) (Fin d_in) ℝ := fun c => A - ((η / 2) * a c) • (Bᵀ * G)
    let B_lin_next : Fin k → Matrix (Fin d_out) (Fin r) ℝ := fun c => a c • B - (η / 2) • (G * Aᵀ)
    ∑ c : Fin k, (B_lin_next c * A_lin_next c) =
      W - (η / 2) • (redundancyTension a • ((B * Bᵀ) * G) + (k : ℝ) • (G * (Aᵀ * A))) +
        (η ^ 2 / 4) • (G * Wᵀ * G) := by
  intro W A_lin_next B_lin_next
  ext o col
  simp only [Matrix.sum_apply, A_lin_next, B_lin_next, Matrix.mul_apply, Matrix.sub_apply,
    Matrix.add_apply, Matrix.smul_apply, Matrix.transpose_apply, smul_eq_mul, W]
  have hexp : ∀ c : Fin k,
      ∑ m : Fin r, (a c * B o m - η / 2 * ∑ j, G o j * A m j) *
        (A m col - η / 2 * a c * ∑ i, B i m * G i col) =
      a c * (∑ m, B o m * A m col) -
      a c ^ 2 * ((η / 2) * ∑ m, B o m * ∑ i, B i m * G i col) -
      (η / 2) * (∑ m, (∑ j, G o j * A m j) * A m col) +
      a c * ((η ^ 2 / 4) * ∑ m, (∑ j, G o j * A m j) * ∑ i, B i m * G i col) := fun c => by
    calc _ = ∑ m : Fin r, (a c * (B o m * A m col) -
          a c ^ 2 * ((η / 2) * (B o m * ∑ i, B i m * G i col)) -
          (η / 2) * ((∑ j, G o j * A m j) * A m col) +
          a c * ((η ^ 2 / 4) * ((∑ j, G o j * A m j) * ∑ i, B i m * G i col))) :=
          Finset.sum_congr rfl fun _ _ => by ring
      _ = _ := by simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hτ : ∑ c : Fin k, a c ^ 2 = redundancyTension a := rfl
  have h1 : ∑ m : Fin r, B o m * ∑ i : Fin d_out, B i m * G i col = ∑ i : Fin d_out, (∑ m : Fin r, B o m * B i m) * G i col := by
    simp_rw [Finset.mul_sum, Finset.sum_mul]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun m _ => by ring
  have h2 : ∑ m : Fin r, (∑ j : Fin d_in, G o j * A m j) * A m col = ∑ j : Fin d_in, G o j * ∑ m : Fin r, A m j * A m col := by
    simp_rw [Finset.sum_mul, Finset.mul_sum]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun m _ => by ring
  have h3' : ∑ m : Fin r, (∑ j : Fin d_in, G o j * A m j) * ∑ i : Fin d_out, B i m * G i col =
      ∑ i : Fin d_out, (∑ j : Fin d_in, G o j * ∑ m : Fin r, B i m * A m j) * G i col := by
    calc _ = ∑ m : Fin r, ∑ i : Fin d_out, ∑ j : Fin d_in, G o j * (B i m * A m j) * G i col :=
          Finset.sum_congr rfl fun m _ => by rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => ?_; rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by ring
      _ = ∑ i : Fin d_out, ∑ m : Fin r, ∑ j : Fin d_in, G o j * (B i m * A m j) * G i col := Finset.sum_comm
      _ = ∑ i : Fin d_out, ∑ j : Fin d_in, ∑ m : Fin r, G o j * (B i m * A m j) * G i col := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = _ := Finset.sum_congr rfl fun i _ => by rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun j _ => ?_; rw [Finset.mul_sum, Finset.sum_mul]
  rw [ha, hτ, h1, h2, h3']; ring

/-- **Kronecker Stage vs. Dinh Scale Equivalence & Excess-Tension Product Inflation (`Theorem U.2d`)**:
At the Kronecker midpoint `a = a^K`, `(τ_k(a^K), k) = (k⁻¹, k)` matches Dinh rescaling `(√k A, k⁻¹/² B)`
with unit product `1`; away from `a^K`, Excess Redundancy Tension inflates `τ_k(a) * k = 1 + k * excessRedundancyTension a`. -/
theorem joint_sylvester_tension_width_product {k : ℕ} (hk : 1 ≤ k) (a : Fin k → ℝ) (ha : ∑ c, a c = 1) :
    redundancyTension (kroneckerMidpoint k) * (k : ℝ) = 1 ∧
    redundancyTension a * (k : ℝ) = 1 + (k : ℝ) * excessRedundancyTension a := by
  have hk_ne : (k : ℝ) ≠ 0 := (Nat.cast_pos.mpr hk).ne'
  refine ⟨?_, ?_⟩
  · dsimp [redundancyTension, cancellationTension, kroneckerMidpoint]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp [hk_ne]
  · rw [redundancyTension, cancellationTension_eq_floor_add_dist_sq (by omega) a ha]
    dsimp [excessRedundancyTension]; field_simp [hk_ne]

/-- **Exact 4-Term Relative `(L - 1) ↪ L` Step Output Decomposition (`Theorem U.2e`)**:
Whenever the updated positive/negative pre-activations retain gate indicator weights `(1 ± s_m) / 2`,
the updated signed-pair layer output equals `(B_lin * A_lin) h + (B_lin * S * A_nl + B_nl * S * A_lin) h + (B_nl * A_nl) h`. -/
theorem relative_depth_four_term_output_decomposition {d_in r d_out : ℕ}
    (A_lin A_nl : Matrix (Fin r) (Fin d_in) ℝ) (B_lin B_nl : Matrix (Fin d_out) (Fin r) ℝ)
    (h : Fin d_in → ℝ) (s : Fin r → ℝ)
    (hgate_p : ∀ m, Paper.Vanilla.relu (((A_lin + A_nl) *ᵥ h) m) = ((1 + s m) / 2) * (((A_lin + A_nl) *ᵥ h) m))
    (hgate_m : ∀ m, Paper.Vanilla.relu (((-A_lin + A_nl) *ᵥ h) m) = ((1 - s m) / 2) * (((-A_lin + A_nl) *ᵥ h) m)) :
    let S : Matrix (Fin r) (Fin r) ℝ := Matrix.diagonal s
    (fun o => ∑ m : Fin r,
      ((B_lin o m + B_nl o m) * Paper.Vanilla.relu (((A_lin + A_nl) *ᵥ h) m) +
       (-B_lin o m + B_nl o m) * Paper.Vanilla.relu (((-A_lin + A_nl) *ᵥ h) m))) =
      (((B_lin * A_lin) + (B_lin * S * A_nl + B_nl * S * A_lin) + (B_nl * A_nl)) *ᵥ h) := by
  intro S; funext o
  simp_rw [hgate_p, hgate_m]
  have hpt : ∀ m : Fin r,
      (B_lin o m + B_nl o m) * (((1 + s m) / 2) * (((A_lin + A_nl) *ᵥ h) m)) +
      (-B_lin o m + B_nl o m) * (((1 - s m) / 2) * (((-A_lin + A_nl) *ᵥ h) m)) =
      B_lin o m * (A_lin *ᵥ h) m + (B_lin o m * s m * (A_nl *ᵥ h) m + B_nl o m * s m * (A_lin *ᵥ h) m) +
        B_nl o m * (A_nl *ᵥ h) m := fun m => by
    simp only [Matrix.add_mulVec, Matrix.neg_mulVec, Pi.add_apply, Pi.neg_apply]; ring
  simp_rw [hpt]
  have hPQ : ∀ (P : Matrix (Fin d_out) (Fin r) ℝ) (Q : Matrix (Fin r) (Fin d_in) ℝ),
      ((P * Q) *ᵥ h) o = ∑ m : Fin r, P o m * (Q *ᵥ h) m := fun P Q => by
    simp only [Matrix.mulVec, dotProduct, Matrix.mul_apply, Finset.sum_mul]; rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun m _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
  have hPSQ : ∀ (P : Matrix (Fin d_out) (Fin r) ℝ) (Q : Matrix (Fin r) (Fin d_in) ℝ),
      ((P * S * Q) *ᵥ h) o = ∑ m : Fin r, P o m * s m * (Q *ᵥ h) m := fun P Q => by
    rw [hPQ (P * S) Q]; refine Finset.sum_congr rfl fun m _ => ?_
    have hPm : (P * S) o m = P o m * s m := by
      rw [Matrix.mul_apply, Finset.sum_eq_single m (fun x _ hx => by simp [S, hx])
        (fun hm => absurd (Finset.mem_univ m) hm)]
      simp [S]
    rw [hPm]
  simp only [Matrix.add_mulVec, Pi.add_apply]; rw [hPQ B_lin A_lin, hPSQ B_lin A_nl, hPSQ B_nl A_lin, hPQ B_nl A_nl]
  simp only [← Finset.sum_add_distrib]

/-! ## Section 3: Sylvester OR-Gate Hierarchical Relay vs. AND-Gate Noise Barrier (`Theorem U.3`) -/

/-- **Sylvester Kronecker-Sum Rank-1 Rayleigh Law (`Theorem U.3`)**:
For `P(G) = (1 / 2) • (τ • (B * Bᵀ * G) + κ • (G * Aᵀ * A))`, any rank-1 probe `E = u vᵀ` satisfies
`⟪E, P(E)⟫_F = (1 / 2) * (τ * ‖v‖₂² * ‖Bᵀ u‖₂² + κ * ‖u‖₂² * ‖A v‖₂²)`, acting as an OR-gate when either
`Bᵀ u` or `A v` is warm and an AND-gate `O(ε²)` barrier when both are `≤ ε`. -/
theorem sylvester_rank1_or_relay_and_barrier {d_in r d_out : ℕ}
    (A : Matrix (Fin r) (Fin d_in) ℝ) (B : Matrix (Fin d_out) (Fin r) ℝ)
    (u : Fin d_out → ℝ) (v : Fin d_in → ℝ) {τ κ : ℝ} (hτ : 0 ≤ τ) (hκ : 0 ≤ κ) :
    let E : Matrix (Fin d_out) (Fin d_in) ℝ := fun i j => u i * v j
    let P_E : Matrix (Fin d_out) (Fin d_in) ℝ :=
      (1 / 2 : ℝ) • (τ • ((B * Bᵀ) * E) + κ • (E * (Aᵀ * A)))
    let rayleigh := ∑ i, ∑ j, E i j * P_E i j
    let norm_u_sq := ∑ i, u i ^ 2
    let norm_v_sq := ∑ j, v j ^ 2
    let norm_BTu_sq := ∑ m, ((Bᵀ *ᵥ u) m) ^ 2
    let norm_Av_sq := ∑ m, ((A *ᵥ v) m) ^ 2
    rayleigh = (1 / 2) * (τ * norm_v_sq * norm_BTu_sq + κ * norm_u_sq * norm_Av_sq) ∧
    (∀ {γ ε : ℝ}, norm_u_sq = 1 → norm_v_sq = 1 →
      ((γ ^ 2 ≤ norm_BTu_sq → (τ / 2) * γ ^ 2 ≤ rayleigh) ∧
       (γ ^ 2 ≤ norm_Av_sq → (κ / 2) * γ ^ 2 ≤ rayleigh) ∧
       (norm_BTu_sq ≤ ε ^ 2 → norm_Av_sq ≤ ε ^ 2 → rayleigh ≤ ((τ + κ) / 2) * ε ^ 2))) := by
  intro E P_E rayleigh norm_u_sq norm_v_sq norm_BTu_sq norm_Av_sq
  have hid : rayleigh = (1 / 2) * (τ * norm_v_sq * norm_BTu_sq + κ * norm_u_sq * norm_Av_sq) := by
    dsimp only [rayleigh, P_E, norm_u_sq, norm_v_sq, norm_BTu_sq, norm_Av_sq]
    simp only [Matrix.smul_apply, Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.mulVec, dotProduct, smul_eq_mul]
    simp only [E]
    have hB : ∑ i : Fin d_out, ∑ j : Fin d_in, u i * v j * (∑ i' : Fin d_out, (∑ m : Fin r, B i m * B i' m) * (u i' * v j)) =
        (∑ j : Fin d_in, v j ^ 2) * ∑ m : Fin r, (∑ i : Fin d_out, B i m * u i) ^ 2 := by
      calc _ = ∑ i, ∑ j, ∑ i', ∑ m, (v j ^ 2) * ((B i m * u i) * (B i' m * u i')) :=
            Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i' _ => ?_
              rw [Finset.sum_mul, Finset.mul_sum]; exact Finset.sum_congr rfl fun m _ => by ring
        _ = (∑ j, v j ^ 2) * ∑ m, (∑ i, B i m * u i) * (∑ i', B i' m * u i') := by
            rw [Finset.sum_mul]; refine (Finset.sum_comm.trans ?_)
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum]; simp_rw [← Finset.mul_sum]
            congr 1
            calc ∑ i, ∑ i', ∑ m, (B i m * u i) * (B i' m * u i')
                = ∑ i, ∑ m, ∑ i', (B i m * u i) * (B i' m * u i') := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
              _ = ∑ m, ∑ i, ∑ i', (B i m * u i) * (B i' m * u i') := Finset.sum_comm
              _ = _ := Finset.sum_congr rfl fun m _ => by
                  rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
        _ = _ := by simp_rw [sq]
    have hA : ∑ i : Fin d_out, ∑ j : Fin d_in, u i * v j * (∑ j' : Fin d_in, (u i * v j') * ∑ m : Fin r, A m j' * A m j) =
        (∑ i : Fin d_out, u i ^ 2) * ∑ m : Fin r, (∑ j : Fin d_in, A m j * v j) ^ 2 := by
      calc _ = ∑ i, ∑ j, ∑ j', ∑ m, (u i ^ 2) * ((A m j * v j) * (A m j' * v j')) :=
            Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j' _ => ?_
              rw [Finset.mul_sum, Finset.mul_sum]; exact Finset.sum_congr rfl fun m _ => by ring
        _ = (∑ i, u i ^ 2) * ∑ m, (∑ j, A m j * v j) * (∑ j', A m j' * v j') := by
            rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun i _ => ?_
            simp_rw [← Finset.mul_sum]; congr 1
            calc ∑ j, ∑ j', ∑ m, (A m j * v j) * (A m j' * v j')
                = ∑ j, ∑ m, ∑ j', (A m j * v j) * (A m j' * v j') := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
              _ = ∑ m, ∑ j, ∑ j', (A m j * v j) * (A m j' * v j') := Finset.sum_comm
              _ = _ := Finset.sum_congr rfl fun m _ => by
                  rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => (Finset.mul_sum _ _ _).symm
        _ = _ := by simp_rw [sq]
    have hlin : (∑ i : Fin d_out, ∑ j : Fin d_in,
        u i * v j * ((1 / 2 : ℝ) * (τ * ∑ i', (∑ m, B i m * B i' m) * (u i' * v j) +
          κ * ∑ j', u i * v j' * ∑ m, A m j' * A m j))) =
        (1 / 2) * (τ * (∑ i, ∑ j, u i * v j * ∑ i', (∑ m, B i m * B i' m) * (u i' * v j)) +
          κ * (∑ i, ∑ j, u i * v j * ∑ j', (u i * v j') * ∑ m, A m j' * A m j)) := by
      have hpt : ∀ i j, u i * v j * ((1 / 2 : ℝ) * (τ * ∑ i', (∑ m, B i m * B i' m) * (u i' * v j) +
          κ * ∑ j', u i * v j' * ∑ m, A m j' * A m j)) =
          ((1 / 2) * τ) * (u i * v j * ∑ i', (∑ m, B i m * B i' m) * (u i' * v j)) +
          ((1 / 2) * κ) * (u i * v j * ∑ j', (u i * v j') * ∑ m, A m j' * A m j) := fun _ _ => by ring
      simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]; ring
    rw [hlin, hB, hA]; ring
  refine ⟨hid, fun {γ ε} hu1 hv1 => ?_⟩
  have hBTu_nn : 0 ≤ norm_BTu_sq := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hAv_nn : 0 ≤ norm_Av_sq := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [hid, hu1, hv1]
  refine ⟨fun h1 => by nlinarith [mul_nonneg hκ hAv_nn],
          fun h2 => by nlinarith [mul_nonneg hτ hBTu_nn],
          fun h1 h2 => by nlinarith⟩

/-! ## Section 4: One-Step Escape from a Depth-`(L - 1)` Coherent Pseudo-Minimum onto XOR (`Theorem U.4`) -/

/-- **One-Step Escape from Depth-`(L - 1)` Coherent Pseudo-Minimum onto XOR (`Theorem U.4`)**. -/
theorem coherent_pseudo_minimum_one_step_xor_escape {η : ℝ} (hη : 0 < η) :
    let X : Fin 4 → Fin 2 → ℝ := fun s =>
      match s.val with
      | 0 => ![1, 1]
      | 1 => ![-1, -1]
      | 2 => ![1, -1]
      | _ => ![-1, 1]
    let Y : Fin 4 → Fin 2 := fun s => if s.val < 2 then 0 else 1
    let A : Matrix (Fin 2) (Fin 2) ℝ := ![![1, 1], ![1, -1]]
    let B : Matrix (Fin 2) (Fin 2) ℝ := ![![1, 1], ![1, 1]]
    let W : Matrix (Fin 2) (Fin 2) ℝ := B * A
    let δ : Fin 4 → Fin 2 → ℝ := fun s => if s.val < 2 then ![-1 / 2, 1 / 2] else ![1 / 2, -1 / 2]
    let G_Lm1 : Matrix (Fin 2) (Fin 2) ℝ := fun i j => (1 / 4 : ℝ) * ∑ s : Fin 4, δ s i * X s j
    let gV_plus : Matrix (Fin 2) (Fin 2) ℝ := fun i m => (1 / 4 : ℝ) * ∑ s : Fin 4, δ s i * Paper.Vanilla.relu ((A *ᵥ X s) m)
    let gV_minus : Matrix (Fin 2) (Fin 2) ℝ := fun i m => (1 / 4 : ℝ) * ∑ s : Fin 4, δ s i * Paper.Vanilla.relu (-((A *ᵥ X s) m))
    let V_plus_next : Matrix (Fin 2) (Fin 2) ℝ := B - η • gV_plus
    let V_minus_next : Matrix (Fin 2) (Fin 2) ℝ := -B - η • gV_minus
    let logits_next : Fin 4 → Fin 2 → ℝ := fun s i =>
      ∑ m : Fin 2, (V_plus_next i m * Paper.Vanilla.relu ((A *ᵥ X s) m) +
        V_minus_next i m * Paper.Vanilla.relu (-((A *ᵥ X s) m)))
    G_Lm1 = 0 ∧ (∀ s : Fin 4, (Bᵀ *ᵥ δ s) = 0) ∧
    (∀ s : Fin 4, ((W *ᵥ X s) (Y s) - (W *ᵥ X s) (1 - Y s)) = 0) ∧
    (∀ s : Fin 4, logits_next s (Y s) - logits_next s (1 - Y s) = η ∧
      0 < logits_next s (Y s) - logits_next s (1 - Y s)) := by
  intro X Y A B W δ G_Lm1 gV_plus gV_minus V_plus_next V_minus_next logits_next
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp [G_Lm1, Fin.sum_univ_four, δ, X]
  · intro s; ext m; simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Fin.sum_univ_two]
    fin_cases s <;> fin_cases m <;> (simp [B, δ]; try norm_num)
  · intro s; simp only [W, Matrix.mulVec, dotProduct, Matrix.mul_apply, Fin.sum_univ_two]
    fin_cases s <;> simp [A, B, X, Y]
  · intro s
    have hm : logits_next s (Y s) - logits_next s (1 - Y s) = η := by
      simp only [logits_next, V_plus_next, V_minus_next, Matrix.sub_apply, Matrix.neg_apply, Matrix.smul_apply, smul_eq_mul, Fin.sum_univ_two]
      fin_cases s <;> (simp [gV_plus, gV_minus, A, B, X, Y, δ, Paper.Vanilla.relu, Matrix.mulVec, dotProduct, Fin.sum_univ_four, Fin.sum_univ_two]; norm_num; ring)
    exact ⟨hm, by linarith⟩

/-! ## Section 5: Joint Width-Depth Variational Nuclear Lower Bound (`Theorem U.5`) -/

/-- **Joint Width-Depth Variational Nuclear / Trace Lower Bound (`Theorem U.5`)**:
For any width multiplicity `k ≥ 1`, any allocation `a ∈ 𝒜_k` (`∑ a_c = 1`), any factorization `W = B * A`,
and any probe pair sequence `(u_m, v_m)` with `‖u_m‖₂ ≤ 1`, `‖v_m‖₂ ≤ 1`:
`(1 / 2) * (k * ‖A‖_F² + τ_k(a) * ‖B‖_F²) ≥ (1 / 2) * (k * ‖A‖_F² + k⁻¹ * ‖B‖_F²) ≥ ∑_m |u_mᵀ B_•,m * A_m,• v_m|`. -/
theorem joint_width_depth_variational_lower_bound {d_in r d_out k : ℕ} (hk : 1 ≤ k)
    (A : Matrix (Fin r) (Fin d_in) ℝ) (B : Matrix (Fin d_out) (Fin r) ℝ)
    (a : Fin k → ℝ) (ha : ∑ c : Fin k, a c = 1) :
    let frobA := ∑ m, ∑ j, A m j ^ 2
    let frobB := ∑ i, ∑ m, B i m ^ 2
    (1 / 2 : ℝ) * ((k : ℝ) * frobA + (k : ℝ)⁻¹ * frobB) ≤
      (1 / 2 : ℝ) * ((k : ℝ) * frobA + redundancyTension a * frobB) ∧
    (∑ m : Fin r, Real.sqrt (∑ j, A m j ^ 2) * Real.sqrt (∑ i, B i m ^ 2)) ≤
      (1 / 2 : ℝ) * ((k : ℝ) * frobA + (k : ℝ)⁻¹ * frobB) := by
  intro frobA frobB
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hfB_nn : 0 ≤ frobB := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hτ_ge : (k : ℝ)⁻¹ ≤ redundancyTension a := by
    rw [redundancyTension, cancellationTension_eq_floor_add_dist_sq (by omega) a ha]
    linarith [Finset.sum_nonneg fun c (_ : c ∈ Finset.univ) => sq_nonneg (a c - (k : ℝ)⁻¹)]
  refine ⟨by nlinarith [mul_le_mul_of_nonneg_right hτ_ge hfB_nn], ?_⟩
  have hB_swap : frobB = ∑ m, ∑ i, B i m ^ 2 := Finset.sum_comm
  rw [hB_swap]
  calc ∑ m : Fin r, Real.sqrt (∑ j, A m j ^ 2) * Real.sqrt (∑ i, B i m ^ 2)
      ≤ ∑ m : Fin r, (1 / 2 : ℝ) * ((k : ℝ) * (∑ j, A m j ^ 2) + (k : ℝ)⁻¹ * (∑ i, B i m ^ 2)) :=
        Finset.sum_le_sum fun m _ => by
          set sA := Real.sqrt (∑ j, A m j ^ 2)
          set sB := Real.sqrt (∑ i, B i m ^ 2)
          set sk := Real.sqrt (k : ℝ)
          have hsk_pos : 0 < sk := Real.sqrt_pos.mpr hk_pos
          have hsqA : sA ^ 2 = ∑ j, A m j ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
          have hsqB : sB ^ 2 = ∑ i, B i m ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
          have hsk2 : sk ^ 2 = (k : ℝ) := Real.sq_sqrt hk_pos.le
          have hamgm : 0 ≤ (sk * sA - sk⁻¹ * sB) ^ 2 := sq_nonneg _
          have hexp : (sk * sA - sk⁻¹ * sB) ^ 2 = (k : ℝ) * sA ^ 2 + (k : ℝ)⁻¹ * sB ^ 2 - 2 * (sA * sB) := by
            have h1 : (sk * sA - sk⁻¹ * sB) ^ 2 = sk ^ 2 * sA ^ 2 + (sk ^ 2)⁻¹ * sB ^ 2 - 2 * ((sk * sk⁻¹) * (sA * sB)) := by ring
            rw [h1, hsk2, mul_inv_cancel₀ hsk_pos.ne', one_mul]
          rw [← hsqA, ← hsqB]; linarith
    _ = (1 / 2 : ℝ) * ((k : ℝ) * frobA + (k : ℝ)⁻¹ * ∑ m, ∑ i, B i m ^ 2) := by
        rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

/-- **Sylvester–IGR Dirichlet Quadratic Form Duality (`Theorem U.6a`)**:
The `O(η²)` Implicit Gradient Regularization fiber energy `∑_c (‖a_c Bᵀ G‖_F² + ‖G Aᵀ‖_F²)` equals
the Frobenius quadratic form `⟪G, P^{DW}_{a,A,B}(G)⟫_F` of the `O(η)` Joint Width-Depth Sylvester operator. -/
theorem joint_sylvester_igr_dirichlet_duality {d_in r d_out k : ℕ}
    (A : Matrix (Fin r) (Fin d_in) ℝ) (B : Matrix (Fin d_out) (Fin r) ℝ)
    (G : Matrix (Fin d_out) (Fin d_in) ℝ) (a : Fin k → ℝ) :
    let P_G := redundancyTension a • ((B * Bᵀ) * G) + (k : ℝ) • (G * (Aᵀ * A))
    (∑ c : Fin k, ((∑ m, ∑ j, (a c * (Bᵀ * G) m j) ^ 2) + ∑ i, ∑ m, (G * Aᵀ) i m ^ 2)) =
      ∑ i, ∑ j, G i j * P_G i j := by
  intro P_G; dsimp only [P_G, redundancyTension, cancellationTension]
  simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, smul_eq_mul]
  have hL : (∑ c : Fin k, ((∑ m, ∑ j, (a c * ∑ i, B i m * G i j) ^ 2) + ∑ i, ∑ m, (∑ j, G i j * A m j) ^ 2)) =
      (∑ c : Fin k, a c ^ 2) * (∑ m, ∑ j, (∑ i, B i m * G i j) ^ 2) + (k : ℝ) * (∑ i, ∑ m, (∑ j, G i j * A m j) ^ 2) := by
    have hp : ∀ c : Fin k, (∑ m, ∑ j, (a c * ∑ i, B i m * G i j) ^ 2) = a c ^ 2 * ∑ m, ∑ j, (∑ i, B i m * G i j) ^ 2 := fun c => by
      simp_rw [mul_pow, ← Finset.mul_sum]
    simp_rw [hp, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hB : ∑ m : Fin r, ∑ j : Fin d_in, (∑ i : Fin d_out, B i m * G i j) ^ 2 =
      ∑ i, ∑ j, G i j * ∑ i', (∑ m, B i m * B i' m) * G i' j := by
    simp_rw [sq, Finset.sum_mul, Finset.mul_sum]
    calc ∑ m, ∑ j, ∑ i, ∑ i', B i m * G i j * (B i' m * G i' j)
        = ∑ m, ∑ i, ∑ j, ∑ i', G i j * (B i m * B i' m * G i' j) :=
          Finset.sum_congr rfl fun _ _ => Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ =>
            Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring)
      _ = ∑ i, ∑ m, ∑ j, ∑ i', G i j * (B i m * B i' m * G i' j) := Finset.sum_comm
      _ = ∑ i, ∑ j, ∑ i', ∑ m, G i j * (B i m * B i' m * G i' j) :=
          Finset.sum_congr rfl fun _ _ => Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ => Finset.sum_comm)
  have hA : ∑ i : Fin d_out, ∑ m : Fin r, (∑ j : Fin d_in, G i j * A m j) ^ 2 =
      ∑ i, ∑ j, G i j * ∑ j', G i j' * ∑ m, A m j' * A m j := by
    simp_rw [sq, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_comm.trans (Finset.sum_congr rfl fun j _ => ?_)
    refine Finset.sum_comm.trans (Finset.sum_congr rfl fun j' _ => Finset.sum_congr rfl fun m _ => by ring)
  have hR : (∑ i : Fin d_out, ∑ j : Fin d_in, G i j * ((∑ c, a c ^ 2) * ∑ i', (∑ m, B i m * B i' m) * G i' j +
      (k : ℝ) * ∑ j', G i j' * ∑ m, A m j' * A m j)) =
      (∑ c, a c ^ 2) * (∑ i, ∑ j, G i j * ∑ i', (∑ m, B i m * B i' m) * G i' j) +
      (k : ℝ) * (∑ i, ∑ j, G i j * ∑ j', G i j' * ∑ m, A m j' * A m j) := by
    have hpt : ∀ i j, G i j * ((∑ c, a c ^ 2) * ∑ i', (∑ m, B i m * B i' m) * G i' j + (k : ℝ) * ∑ j', G i j' * ∑ m, A m j' * A m j) =
        (∑ c, a c ^ 2) * (G i j * ∑ i', (∑ m, B i m * B i' m) * G i' j) + (k : ℝ) * (G i j * ∑ j', G i j' * ∑ m, A m j' * A m j) := fun _ _ => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hL, hB, hA, hR]

/-- **Exact Bilinear Matrix Conservation Breaking & Oblique Equilibrium Counterexample (`Theorem U.6b`)**. -/
theorem bilinear_matrix_conservation_breaking_and_oblique_counterexample :
    (∀ {d_in r d_out : ℕ} (A : Matrix (Fin r) (Fin d_in) ℝ) (B : Matrix (Fin d_out) (Fin r) ℝ)
      (G : Matrix (Fin d_out) (Fin d_in) ℝ) (η : ℝ),
      let A_next := A - η • (Bᵀ * G)
      let B_next := B - η • (G * Aᵀ)
      (A_next * A_nextᵀ - B_nextᵀ * B_next) - (A * Aᵀ - Bᵀ * B) =
        η ^ 2 • (Bᵀ * (G * Gᵀ) * B - A * (Gᵀ * G) * Aᵀ)) ∧
    (let A0 : Matrix (Fin 2) (Fin 2) ℝ := ![![2, 0], ![0, 1]]
     let B0 : Matrix (Fin 2) (Fin 2) ℝ := ![![2, 0], ![0, 1]]
     let G0 : Matrix (Fin 2) (Fin 2) ℝ := ![![1, 3], ![0, 1]]
     A0 * A0ᵀ = B0ᵀ * B0 ∧
     B0ᵀ * (G0 * G0ᵀ) * B0 - A0 * (G0ᵀ * G0) * A0ᵀ = ![![36, 0], ![0, -9]]) := by
  refine ⟨fun {d_in r d_out} A B G η => ?_, ?_⟩
  · ext m n; simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.smul_apply, smul_eq_mul]
    simp_rw [sub_mul, mul_sub, Finset.sum_sub_distrib]
    have h1 : ∑ j : Fin d_in, A m j * (η * ∑ i : Fin d_out, B i n * G i j) = ∑ i : Fin d_out, (η * ∑ j : Fin d_in, G i j * A m j) * B i n := by
      simp_rw [Finset.mul_sum, Finset.sum_mul]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    have h2 : ∑ j : Fin d_in, (η * ∑ i : Fin d_out, B i m * G i j) * A n j = ∑ i : Fin d_out, B i m * (η * ∑ j : Fin d_in, G i j * A n j) := by
      simp_rw [Finset.mul_sum, Finset.sum_mul]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    have h3 : ∑ j : Fin d_in, (η * ∑ i : Fin d_out, B i m * G i j) * (η * ∑ i' : Fin d_out, B i' n * G i' j) =
        η ^ 2 * ∑ i' : Fin d_out, (∑ i : Fin d_out, B i m * ∑ j : Fin d_in, G i j * G i' j) * B i' n := by
      calc ∑ j, (η * ∑ i, B i m * G i j) * (η * ∑ i', B i' n * G i' j)
          = ∑ j, ∑ i, ∑ i', η ^ 2 * (B i m * (G i j * G i' j) * B i' n) := Finset.sum_congr rfl fun j _ => by
              rw [show (η * ∑ i, B i m * G i j) * (η * ∑ i', B i' n * G i' j) = η ^ 2 * ((∑ i, B i m * G i j) * ∑ i', B i' n * G i' j) by ring]
              rw [Finset.sum_mul, Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum, Finset.mul_sum]; exact Finset.sum_congr rfl fun i' _ => by ring
        _ = ∑ j, ∑ i', ∑ i, η ^ 2 * (B i m * (G i j * G i' j) * B i' n) := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = ∑ i', ∑ j, ∑ i, η ^ 2 * (B i m * (G i j * G i' j) * B i' n) := Finset.sum_comm
        _ = ∑ i', ∑ i, ∑ j, η ^ 2 * (B i m * (G i j * G i' j) * B i' n) := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = η ^ 2 * ∑ i', (∑ i, B i m * ∑ j, G i j * G i' j) * B i' n := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i' _ => ?_; rw [Finset.sum_mul, Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => ?_; rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
    have h4 : ∑ i : Fin d_out, (η * ∑ j : Fin d_in, G i j * A m j) * (η * ∑ j' : Fin d_in, G i j' * A n j') =
        η ^ 2 * ∑ j' : Fin d_in, (∑ j : Fin d_in, A m j * ∑ i : Fin d_out, G i j * G i j') * A n j' := by
      calc ∑ i, (η * ∑ j, G i j * A m j) * (η * ∑ j', G i j' * A n j')
          = ∑ i, ∑ j, ∑ j', η ^ 2 * (A m j * (G i j * G i j') * A n j') := Finset.sum_congr rfl fun i _ => by
              rw [show (η * ∑ j, G i j * A m j) * (η * ∑ j', G i j' * A n j') = η ^ 2 * ((∑ j, G i j * A m j) * ∑ j', G i j' * A n j') by ring]
              rw [Finset.sum_mul, Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.mul_sum, Finset.mul_sum]; exact Finset.sum_congr rfl fun j' _ => by ring
        _ = ∑ i, ∑ j', ∑ j, η ^ 2 * (A m j * (G i j * G i j') * A n j') := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = ∑ j', ∑ i, ∑ j, η ^ 2 * (A m j * (G i j * G i j') * A n j') := Finset.sum_comm
        _ = ∑ j', ∑ j, ∑ i, η ^ 2 * (A m j * (G i j * G i j') * A n j') := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = η ^ 2 * ∑ j', (∑ j, A m j * ∑ i, G i j * G i j') * A n j' := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j' _ => ?_; rw [Finset.sum_mul, Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => ?_; rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
    rw [h1, h2, h3, h4]; ring
  · intro A0 B0 G0; refine ⟨Matrix.ext fun i j => ?_, Matrix.ext fun i j => ?_⟩
    · fin_cases i <;> fin_cases j <;> (simp only [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]; simp [A0, B0])
    · fin_cases i <;> fin_cases j <;> (simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]; simp [A0, B0, G0]; try norm_num)

end
end
end Paper.CoherentFitting
