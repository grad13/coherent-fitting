module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Setup — 2-Class ReLU Witness Model, Data & Identities

Concrete 2-layer (`1 → 2 → 2`, `.relu`) witness model, dataset, optimizer, initial weights,
swap-symmetry subspace `witnessU0`, and forward/backprop/batch-1 reductions via `Common.Helpers`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Concrete Witness Model, Dataset, Optimizer, Initial Weights & Subspace -/

/-- Concrete 2-layer (`depth = 1`, `1 → 2 → 2`, `.relu`) network configuration. -/
abbrev witnessModel : VanillaModelConfig where
  depth := 1
  widths := fun i : Fin 3 => if i.val = 0 then 1 else 2
  activation := .relu
  hd_in := by decide
  hd_out := by decide

/-- Non-zero distinct 2-sample input vector (`x₀ = 1`, `x₁ = 10001 / 10000`). -/
abbrev witnessX (u : Fin 2) : Fin 1 → ℝ :=
  fun _ => if u = 0 then (1 : ℝ) else (10001 / 10000 : ℝ)

/-- Concrete 2-sample labeled dataset (`widths 0 = 1`, `widths 2 = 2`). -/
abbrev witnessData :
    VanillaDataset (witnessModel.widths 0) (witnessModel.widths (Fin.last (witnessModel.depth + 1))) where
  n_samples := 2
  hn_samples := by decide
  X := witnessX
  Y := fun _ => 0

/-- Concrete plain vanilla mini-batch CE-SGD optimizer (`η = 10⁻¹⁰`, `batchSize = 1`). -/
abbrev witnessOpt : VanillaOptimizerConfig witnessData.n_samples where
  η := (1 : ℝ) / 10 ^ 10
  batchSize := 1
  hbatchSize := by decide
  batches := fun t _ => if t % 2 = 0 then 0 else 1

/-- Canonical `VanillaSetting` for the constructive 2-layer ReLU witness. -/
abbrev witnessSetting : VanillaSetting where
  model := witnessModel
  data := witnessData
  opt := witnessOpt

/-- Small asymmetric first-layer full-rank initialization `θ₀` (`w₀ = 3e-6`, `w₁ = 1e-6`, `b₀ = 1`). -/
def witnessTheta0 : VanillaParams witnessSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j _ => if j = 0 then (3 / 1000000 : ℝ) else (1 / 1000000 : ℝ)
      b := fun _ => (1 : ℝ) }
  else
    { W := Matrix.of fun c j =>
        if c = 0 then (if j = 0 then (1 : ℝ) else (1 - 1 / (45 * 10 ^ 17) : ℝ))
        else (if j = 0 then (1 / 100 : ℝ) else (-1 / 100 : ℝ))
      b := fun _ => (0 : ℝ) }

/-- Nearest symmetric reference point in `witnessU0`. -/
def witnessThetaSym : VanillaParams witnessSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun _ _ => (2 / 1000000 : ℝ)
      b := fun _ => (1 : ℝ) }
  else
    { W := Matrix.of fun c _ => if c = 0 then (1 : ℝ) else (0 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Symmetric hidden-unit swap-invariant parameter subspace `U₀ ≤ VanillaParamSpace witnessModel`. -/
abbrev witnessU0 : Submodule ℝ (VanillaParamSpace witnessSetting.model) :=
  twoLayer_swapU0 witnessSetting.model rfl rfl

lemma witness_euclid_norm_sq_eq (v : VanillaParamSpace witnessSetting.model) :
    ‖v‖ ^ 2 =
      (v ⟨0, Sum.inl (0, 0)⟩ ^ 2 + v ⟨0, Sum.inl (1, 0)⟩ ^ 2 +
        v ⟨0, Sum.inr 0⟩ ^ 2 + v ⟨0, Sum.inr 1⟩ ^ 2) +
      (v ⟨1, Sum.inl (0, 0)⟩ ^ 2 + v ⟨1, Sum.inl (0, 1)⟩ ^ 2 +
        v ⟨1, Sum.inl (1, 0)⟩ ^ 2 + v ⟨1, Sum.inl (1, 1)⟩ ^ 2 +
        v ⟨1, Sum.inr 0⟩ ^ 2 + v ⟨1, Sum.inr 1⟩ ^ 2) := by
  rw [witnessEuclid_norm_sq, Fintype.sum_sigma, Fin.sum_univ_two]
  dsimp only
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  dsimp [witnessSetting, witnessModel]
  simp only [Fin.sum_univ_two, Fin.sum_univ_one]
  ring

lemma witness_mb_0W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).W j 0 :=
  batch1_mb_0W witnessSetting rfl B θ j 0

lemma witness_mb_0b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 0).b j =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).b j :=
  batch1_mb_0b witnessSetting rfl B θ j

lemma witness_mb_1W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c j : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 1).W c j =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).W c j :=
  batch1_mb_1W witnessSetting rfl B θ c j

lemma witness_mb_1b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 1).b c =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).b c :=
  batch1_mb_1b witnessSetting rfl B θ c

lemma witness_euclid_mb_0W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).W j 0 :=
  batch1_euclid_mb_0W witnessSetting rfl B θ j 0

lemma witness_euclid_mb_0b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).b j :=
  batch1_euclid_mb_0b witnessSetting rfl B θ j

lemma witness_euclid_mb_1W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).W c j :=
  batch1_euclid_mb_1W witnessSetting rfl B θ c j

lemma witness_euclid_mb_1b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inr c⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).b c :=
  batch1_euclid_mb_1b witnessSetting rfl B θ c

lemma witnessParam_coord_abs_le {θ θ' : VanillaParams witnessSetting.model} {r : ℝ}
    (hdist : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ'‖ ≤ r)
    (idx : VanillaParamIdx witnessSetting.model) :
    |(vanillaParamsToEuclid θ - vanillaParamsToEuclid θ') idx| ≤ r :=
  (witnessEuclid_abs_apply_le _ idx).trans hdist

/-! ## Section 2: Exact Closed-Form ReLU Forward/Backward Analysis on `B(θ₀, 1/5)` -/

/-- Hidden preactivation `z_{0,j}(θ, x_u)` for `witnessModel`. -/
def witnessZ0 (θ : VanillaParams witnessSetting.model) (j u : Fin 2) : ℝ :=
  (θ 0).W j 0 * (witnessX u 0) + (θ 0).b j

/-- Readout difference `d_j(θ) = (θ 1).W 0 j - (θ 1).W 1 j`. -/
def witnessReadoutDiff (θ : VanillaParams witnessSetting.model) (j : Fin 2) : ℝ :=
  (θ 1).W 0 j - (θ 1).W 1 j

/-- Active-ReLU linear logit margin `M_u(θ) = d₀ z₀ + d₁ z₁ + (b₁₀ - b₁₁)`. -/
def witnessMargin (θ : VanillaParams witnessSetting.model) (u : Fin 2) : ℝ :=
  witnessReadoutDiff θ 0 * witnessZ0 θ 0 u +
    witnessReadoutDiff θ 1 * witnessZ0 θ 1 u +
    ((θ 1).b 0 - (θ 1).b 1)

/-- True network logit margin `z₀(x_u) - z₁(x_u)` for **every** `θ : VanillaParams witnessSetting.model`. -/
def witnessTrueMargin (θ : VanillaParams witnessSetting.model) (u : Fin 2) : ℝ :=
  vanillaLogits witnessSetting.model θ (witnessX u) 0 -
    vanillaLogits witnessSetting.model θ (witnessX u) 1

lemma witness_subset_margin_clean (θ : VanillaParams witnessSetting.model) :
    vanillaSubsetMargin witnessSetting Finset.univ 0 1 θ =
      (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2 := by
  dsimp [vanillaSubsetMargin, witnessTrueMargin]
  rw [Fin.sum_univ_two]
  norm_num

lemma witness_subset_margin_noisy (θ : VanillaParams witnessSetting.model) :
    vanillaSubsetMargin witnessSetting Finset.univ 1 0 θ =
      -((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2) := by
  dsimp [vanillaSubsetMargin, witnessTrueMargin]
  rw [Fin.sum_univ_two]
  norm_num
  ring

/-- Wrong-class softmax probability `q_u(θ) = 1 / (1 + exp (M_u(θ)))`. -/
def witnessQ (θ : VanillaParams witnessSetting.model) (u : Fin 2) : ℝ :=
  (1 + Real.exp (witnessMargin θ u))⁻¹

lemma witness_logistic_lipschitz (a b : ℝ) :
    |(1 + Real.exp a)⁻¹ - (1 + Real.exp b)⁻¹| ≤ |a - b| := by
  let f : ℝ → ℝ := fun t => (1 + Real.exp t)⁻¹
  let f' : ℝ → ℝ := fun t => -(Real.exp t) / (1 + Real.exp t) ^ 2
  have hf_deriv : ∀ t ∈ Set.univ, HasDerivWithinAt f (f' t) Set.univ t := fun t _ =>
    ((Real.hasDerivAt_exp t).const_add 1 |>.inv (by positivity)).hasDerivWithinAt
  have hf_bd : ∀ t ∈ Set.univ, ‖f' t‖ ≤ (1 : ℝ) := by
    intro t _
    dsimp [f']
    rw [abs_div, abs_neg, abs_of_pos (Real.exp_pos t),
      abs_of_pos (pow_pos (by positivity : (0 : ℝ) < 1 + Real.exp t) 2),
      div_le_one (pow_pos (by positivity : (0 : ℝ) < 1 + Real.exp t) 2)]
    nlinarith [sq_nonneg (Real.exp t), Real.exp_pos t]
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hf_deriv hf_bd convex_univ (Set.mem_univ b) (Set.mem_univ a)
  simpa only [Real.norm_eq_abs, one_mul] using hmv

lemma witness_exp_five_lt : Real.exp 5 < 249 := by
  have hexp1 : Real.exp 1 < 3 := witness_exp1_tight.2.trans_lt (by norm_num)
  rw [show (5 : ℝ) = (5 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
  exact (pow_lt_pow_left₀ hexp1 (Real.exp_pos 1).le (by norm_num)).trans (by norm_num)

lemma witness_activations_0
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (c : Fin 1) :
    vanillaActivations witnessSetting.model θ x 0 c = x c :=
  twoLayer_activations_0 witnessSetting.model θ x c

lemma witness_activations_1
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (j : Fin 2) :
    vanillaActivations witnessSetting.model θ x 1 j =
      witnessSetting.model.activation.eval (((θ 0).W j ⬝ᵥ x) + (θ 0).b j) :=
  twoLayer_activations_1 witnessSetting.model Nat.zero_lt_one θ x j

lemma witness_activations_2
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (c : Fin 2) :
    vanillaLogits witnessSetting.model θ x c =
      ((θ 1).W c ⬝ᵥ vanillaActivations witnessSetting.model θ x 1) + (θ 1).b c :=
  twoLayer_activations_2 witnessSetting.model θ x c

lemma witness_backprop_1
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (δ_out : Fin 2 → ℝ) (c : Fin 2) :
    vanillaBackpropSensitivities witnessSetting.model θ x δ_out 1 c = δ_out c :=
  twoLayer_backprop_1 witnessSetting.model θ x δ_out c

lemma witness_backprop_0
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (δ_out : Fin 2 → ℝ) (j : Fin 2) :
    vanillaBackpropSensitivities witnessSetting.model θ x δ_out 0 j =
      witnessSetting.model.activation.deriv
          (vanillaPreactivations witnessSetting.model θ x 0 j) *
        (((θ 1).Wᵀ *ᵥ vanillaBackpropSensitivities witnessSetting.model θ x δ_out 1) j) :=
  twoLayer_backprop_0 witnessSetting.model Nat.zero_lt_one θ x δ_out j

end
end
end Paper.CoherentFitting
