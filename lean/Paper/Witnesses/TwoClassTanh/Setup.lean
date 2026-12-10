module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Setup — 2-Class `.tanh` Witness Model, Dataset & Core Definitions

Concrete 2-layer (`1 → 2 → 2`, `.tanh`) witness model, dataset, optimizer, initial weights
`tanhTheta0`, symmetry subspace `tanhU0`, and forward/backprop/batch-1 helpers.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Concrete `.tanh` Witness Model, Dataset, Optimizer & Subspace -/

/-- Concrete 2-layer (`depth = 1`, `1 → 2 → 2`, `.tanh`) network configuration. -/
abbrev tanhModel : VanillaModelConfig where
  depth := 1
  widths := fun i : Fin 3 => if i.val = 0 then 1 else 2
  activation := .tanh
  hd_in := by decide
  hd_out := by decide

/-- Non-zero distinct 2-sample input vector (`x₀ = 1`, `x₁ = 10001 / 10000`). -/
abbrev tanhX (u : Fin 2) : Fin 1 → ℝ :=
  fun _ => if u = 0 then (1 : ℝ) else (10001 / 10000 : ℝ)

/-- Concrete 2-sample labeled dataset (`widths 0 = 1`, `widths 2 = 2`). -/
abbrev tanhData :
    VanillaDataset (tanhModel.widths 0) (tanhModel.widths (Fin.last (tanhModel.depth + 1))) where
  n_samples := 2
  hn_samples := by decide
  X := tanhX
  Y := fun _ => 0

/-- Concrete plain vanilla mini-batch CE-SGD optimizer (`η = 10⁻³²`, `batchSize = 1`). -/
abbrev tanhOpt : VanillaOptimizerConfig tanhData.n_samples where
  η := (1 : ℝ) / 10 ^ 32
  batchSize := 1
  hbatchSize := by decide
  batches := fun t _ => if t % 2 = 0 then 0 else 1

/-- Canonical `VanillaSetting` for the constructive 2-layer `.tanh` witness. -/
abbrev tanhSetting : VanillaSetting where
  model := tanhModel
  data := tanhData
  opt := tanhOpt

/-- Small asymmetric first-layer full-rank initialization `θ₀` (`w₀ = 3e-27`, `w₁ = 1e-27`, `b₀ = 1/2`). -/
def tanhTheta0 : VanillaParams tanhSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j _ => if j = 0 then (3 / 10 ^ 27 : ℝ) else (1 / 10 ^ 27 : ℝ)
      b := fun _ => (1 / 2 : ℝ) }
  else
    { W := Matrix.of fun c j =>
        if c = 0 then (if j = 0 then (1 : ℝ) else (1 - 1 / (12 * 10 ^ 17) : ℝ))
        else (if j = 0 then (1 / 100 : ℝ) else (-1 / 100 : ℝ))
      b := fun _ => (0 : ℝ) }

/-- Nearest symmetric reference point in `tanhU0`. -/
def tanhThetaSym : VanillaParams tanhSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun _ _ => (2 / 10 ^ 27 : ℝ)
      b := fun _ => (1 / 2 : ℝ) }
  else
    { W := Matrix.of fun c _ => if c = 0 then (1 : ℝ) else (0 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Symmetric hidden-unit swap-invariant parameter subspace `U₀ ≤ VanillaParamSpace tanhModel`. -/
abbrev tanhU0 : Submodule ℝ (VanillaParamSpace tanhSetting.model) :=
  twoLayer_swapU0 tanhSetting.model rfl rfl

lemma tanh_euclid_norm_sq_eq (v : VanillaParamSpace tanhSetting.model) :
    ‖v‖ ^ 2 =
      (v ⟨0, Sum.inl (0, 0)⟩ ^ 2 + v ⟨0, Sum.inl (1, 0)⟩ ^ 2 +
        v ⟨0, Sum.inr 0⟩ ^ 2 + v ⟨0, Sum.inr 1⟩ ^ 2) +
      (v ⟨1, Sum.inl (0, 0)⟩ ^ 2 + v ⟨1, Sum.inl (0, 1)⟩ ^ 2 +
        v ⟨1, Sum.inl (1, 0)⟩ ^ 2 + v ⟨1, Sum.inl (1, 1)⟩ ^ 2 +
        v ⟨1, Sum.inr 0⟩ ^ 2 + v ⟨1, Sum.inr 1⟩ ^ 2) := by
  rw [witnessEuclid_norm_sq, Fintype.sum_sigma, Fin.sum_univ_two]
  dsimp only
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  dsimp [tanhSetting, tanhModel]
  simp only [Fin.sum_univ_two, Fin.sum_univ_one]
  ring

lemma tanh_mb_0W (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad tanhSetting B θ 0).W j 0 =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 0).W j 0 :=
  batch1_mb_0W tanhSetting rfl B θ j 0

lemma tanh_mb_0b (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad tanhSetting B θ 0).b j =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 0).b j :=
  batch1_mb_0b tanhSetting rfl B θ j

lemma tanh_mb_1W (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (c j : Fin 2) :
    (vanillaMiniBatchCEGrad tanhSetting B θ 1).W c j =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 1).W c j :=
  batch1_mb_1W tanhSetting rfl B θ c j

lemma tanh_mb_1b (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (c : Fin 2) :
    (vanillaMiniBatchCEGrad tanhSetting B θ 1).b c =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 1).b c :=
  batch1_mb_1b tanhSetting rfl B θ c

lemma tanh_euclid_mb_0W (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩ =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 0).W j 0 :=
  batch1_euclid_mb_0W tanhSetting rfl B θ j 0

lemma tanh_euclid_mb_0b (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 0).b j :=
  batch1_euclid_mb_0b tanhSetting rfl B θ j

lemma tanh_euclid_mb_1W (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (c j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩ =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 1).W c j :=
  batch1_euclid_mb_1W tanhSetting rfl B θ c j

lemma tanh_euclid_mb_1b (B : Fin 1 → Fin 2) (θ : VanillaParams tanhSetting.model) (c : Fin 2) :
    vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inr c⟩ =
      (vanillaSampleCEGrad tanhSetting (B 0) θ 1).b c :=
  batch1_euclid_mb_1b tanhSetting rfl B θ c

lemma tanhParam_coord_abs_le {θ θ' : VanillaParams tanhSetting.model} {r : ℝ}
    (hdist : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ'‖ ≤ r)
    (idx : VanillaParamIdx tanhSetting.model) :
    |(vanillaParamsToEuclid θ - vanillaParamsToEuclid θ') idx| ≤ r :=
  (witnessEuclid_abs_apply_le _ idx).trans hdist

/-! ## Section 2: Exact Closed-Form `.tanh` Forward/Backward Quantities -/

/-- Hidden preactivation `z_{0,j}(θ, x_u)` for `tanhModel`. -/
def tanhZ0 (θ : VanillaParams tanhSetting.model) (j u : Fin 2) : ℝ :=
  (θ 0).W j 0 * (tanhX u 0) + (θ 0).b j

/-- Hidden post-activation `h_j(θ, x_u) = Real.tanh (z_{0,j}(θ, x_u))`. -/
def tanhH0 (θ : VanillaParams tanhSetting.model) (j u : Fin 2) : ℝ :=
  Real.tanh (tanhZ0 θ j u)

/-- Hidden activation derivative `σ'_j(θ, x_u) = 1 - tanh(z_{0,j}(θ, x_u))^2`. -/
def tanhS0 (θ : VanillaParams tanhSetting.model) (j u : Fin 2) : ℝ :=
  1 - (tanhH0 θ j u) ^ 2

/-- Readout difference `d_j(θ) = (θ 1).W 0 j - (θ 1).W 1 j`. -/
def tanhReadoutDiff (θ : VanillaParams tanhSetting.model) (j : Fin 2) : ℝ :=
  (θ 1).W 0 j - (θ 1).W 1 j

/-- Closed-form `.tanh` logit margin `M_u(θ) = d₀ h₀ + d₁ h₁ + (b₁₀ - b₁₁)`. -/
def tanhMargin (θ : VanillaParams tanhSetting.model) (u : Fin 2) : ℝ :=
  tanhReadoutDiff θ 0 * tanhH0 θ 0 u +
    tanhReadoutDiff θ 1 * tanhH0 θ 1 u +
    ((θ 1).b 0 - (θ 1).b 1)

/-- True network logit margin `z₀(x_u) - z₁(x_u)` for **every** `θ : VanillaParams tanhSetting.model`. -/
def tanhTrueMargin (θ : VanillaParams tanhSetting.model) (u : Fin 2) : ℝ :=
  vanillaLogits tanhSetting.model θ (tanhX u) 0 -
    vanillaLogits tanhSetting.model θ (tanhX u) 1

lemma tanh_subset_margin_clean (θ : VanillaParams tanhSetting.model) :
    vanillaSubsetMargin tanhSetting Finset.univ 0 1 θ =
      (tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2 := by
  dsimp [vanillaSubsetMargin, tanhTrueMargin]
  rw [Fin.sum_univ_two]
  norm_num

lemma tanh_subset_margin_noisy (θ : VanillaParams tanhSetting.model) :
    vanillaSubsetMargin tanhSetting Finset.univ 1 0 θ =
      -((tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2) := by
  dsimp [vanillaSubsetMargin, tanhTrueMargin]
  rw [Fin.sum_univ_two]
  norm_num
  ring

/-- Wrong-class softmax probability `q_u(θ) = 1 / (1 + exp (M_u(θ)))`. -/
def tanhQ (θ : VanillaParams tanhSetting.model) (u : Fin 2) : ℝ :=
  (1 + Real.exp (tanhMargin θ u))⁻¹

lemma tanh_logistic_lipschitz (a b : ℝ) :
    |(1 + Real.exp a)⁻¹ - (1 + Real.exp b)⁻¹| ≤ |a - b| := by
  let f : ℝ → ℝ := fun t => (1 + Real.exp t)⁻¹
  let f' : ℝ → ℝ := fun t => -(Real.exp t) / (1 + Real.exp t) ^ 2
  have hf_deriv : ∀ t ∈ Set.univ, HasDerivWithinAt f (f' t) Set.univ t := by
    intro t _
    have h1 : HasDerivAt (fun x => 1 + Real.exp x) (Real.exp t) t :=
      (Real.hasDerivAt_exp t).const_add 1
    have hpos : 1 + Real.exp t ≠ 0 := (by positivity : (0 : ℝ) < 1 + Real.exp t).ne'
    exact (h1.inv hpos).hasDerivWithinAt
  have hf_bd : ∀ t ∈ Set.univ, ‖f' t‖ ≤ (1 : ℝ) := by
    intro t _
    dsimp [f']
    rw [abs_div, abs_neg, abs_of_pos (Real.exp_pos t),
      abs_of_pos (pow_pos (by positivity : (0 : ℝ) < 1 + Real.exp t) 2),
      div_le_one (pow_pos (by positivity : (0 : ℝ) < 1 + Real.exp t) 2)]
    have hexp_pos := Real.exp_pos t
    nlinarith [sq_nonneg (Real.exp t)]
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hf_deriv hf_bd convex_univ (Set.mem_univ b) (Set.mem_univ a)
  simpa only [Real.norm_eq_abs, one_mul] using hmv

lemma tanh_exp_one_lt_three : Real.exp 1 < 3 := by
  have hexp_sixth : Real.exp (1 / 6 : ℝ) ≤ 6 / 5 := by
    have hneg : (5 / 6 : ℝ) ≤ (Real.exp (1 / 6 : ℝ))⁻¹ := by
      have h1 := Real.add_one_le_exp (-1 / 6 : ℝ)
      rw [show (-1 / 6 : ℝ) = -(1 / 6 : ℝ) by ring, Real.exp_neg] at h1
      linarith
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 5 / 6) hneg
    rw [inv_inv] at hinv
    linarith
  have h6 : Real.exp 1 = (Real.exp (1 / 6 : ℝ)) ^ 6 := by
    conv_lhs => rw [show (1 : ℝ) = (6 : ℕ) * (1 / 6 : ℝ) by norm_num, Real.exp_nat_mul]
  rw [h6]
  calc (Real.exp (1 / 6 : ℝ)) ^ 6
      ≤ (6 / 5 : ℝ) ^ 6 := pow_le_pow_left₀ (Real.exp_pos _).le hexp_sixth 6
    _ < 3 := by norm_num

lemma tanh_exp_four_lt : Real.exp 4 < 81 := by
  have h4 : Real.exp 4 = (Real.exp 1) ^ 4 := by
    rw [show (4 : ℝ) = (4 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
  rw [h4]
  calc (Real.exp 1) ^ 4 < 3 ^ 4 := pow_lt_pow_left₀ tanh_exp_one_lt_three (Real.exp_pos 1).le (by norm_num)
    _ = 81 := by norm_num

lemma tanh_exp_three_lt : Real.exp 3 < 27 := by
  have h3 : Real.exp 3 = (Real.exp 1) ^ 3 := by
    rw [show (3 : ℝ) = (3 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
  rw [h3]
  calc (Real.exp 1) ^ 3 < 3 ^ 3 := pow_lt_pow_left₀ tanh_exp_one_lt_three (Real.exp_pos 1).le (by norm_num)
    _ = 27 := by norm_num

lemma tanh_activations_0
    (θ : VanillaParams tanhSetting.model) (x : Fin 1 → ℝ) (c : Fin 1) :
    vanillaActivations tanhSetting.model θ x 0 c = x c :=
  twoLayer_activations_0 tanhSetting.model θ x c

lemma tanh_activations_1
    (θ : VanillaParams tanhSetting.model) (x : Fin 1 → ℝ) (j : Fin 2) :
    vanillaActivations tanhSetting.model θ x 1 j =
      tanhSetting.model.activation.eval (((θ 0).W j ⬝ᵥ x) + (θ 0).b j) :=
  twoLayer_activations_1 tanhSetting.model (by decide) θ x j

lemma tanh_activations_2
    (θ : VanillaParams tanhSetting.model) (x : Fin 1 → ℝ) (c : Fin 2) :
    vanillaLogits tanhSetting.model θ x c =
      ((θ 1).W c ⬝ᵥ vanillaActivations tanhSetting.model θ x 1) + (θ 1).b c :=
  twoLayer_activations_2 tanhSetting.model θ x c

lemma tanh_backprop_1
    (θ : VanillaParams tanhSetting.model) (x : Fin 1 → ℝ) (δ_out : Fin 2 → ℝ) (c : Fin 2) :
    vanillaBackpropSensitivities tanhSetting.model θ x δ_out 1 c = δ_out c :=
  twoLayer_backprop_1 tanhSetting.model θ x δ_out c

lemma tanh_backprop_0
    (θ : VanillaParams tanhSetting.model) (x : Fin 1 → ℝ) (δ_out : Fin 2 → ℝ) (j : Fin 2) :
    vanillaBackpropSensitivities tanhSetting.model θ x δ_out 0 j =
      tanhSetting.model.activation.deriv
          (vanillaPreactivations tanhSetting.model θ x 0 j) *
        (((θ 1).Wᵀ *ᵥ vanillaBackpropSensitivities tanhSetting.model θ x δ_out 1) j) :=
  twoLayer_backprop_0 tanhSetting.model (by decide) θ x δ_out j

end
end
end Paper.CoherentFitting
