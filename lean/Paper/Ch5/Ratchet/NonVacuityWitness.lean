module

public import Paper.Ch5.Ratchet.FourAssumptionMaster
import Mathlib.Tactic

/-!
# Paper.Ch5.Ratchet.NonVacuityWitness — Constructive Non-Degenerate 2-Layer ReLU Witness

Constructs an explicit, non-degenerate finite-width (`depth = 1`, `1 → 2 → 2`, `.relu` activation)
`VanillaSetting`, initial parameter `θ₀ : VanillaParams witnessSetting.model`, locally scoped
`VanillaStageArchitecture witnessSetting 1`, and concrete instances of all four independent
standing assumptions `(A1, A2, A3, A4)` satisfying **every** premise of
`vanilla_coherent_fitting_strict_four_assumptions` (`0` `sorry`, `0` axioms beyond
`[propext, Classical.choice, Quot.sound]`).

In particular, proves `nonvacuous_witness_joint_success` and
`four_assumptions_nonvacuous_witness`, demonstrating that the strictly four-assumption Master
Theorem is mathematically non-vacuous on non-zero distinct data with non-zero CE mini-batch
gradient at `θ₀`, genuine first-layer hidden-unit backprop, exact empirical `vanillaLogits`
margin observable `stageMarginObs 0 θ` across all `θ`, positive coherent signal `β_s 0 > 0`,
and non-trivial (`≥ 1/2`) joint probability mass inside `InStageActive 0` hitting `γ₀` while
staying strictly unmemorized (`< γ_mem`) across `N_stage 0 = 30000000` steps.
-/

namespace Paper.Ch5Bridge5D

open Matrix
open Paper.Shared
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
    { W := Matrix.of fun c _ => if c = 0 then (1 : ℝ) else (0 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Nearest symmetric reference point in `witnessU0` (`2e-6` away from `witnessTheta0` in norm²). -/
def witnessThetaSym : VanillaParams witnessSetting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun _ _ => (2 / 1000000 : ℝ)
      b := fun _ => (1 : ℝ) }
  else
    { W := Matrix.of fun c _ => if c = 0 then (1 : ℝ) else (0 : ℝ)
      b := fun _ => (0 : ℝ) }

/-- Symmetric hidden-unit swap-invariant parameter subspace `U₀ ≤ VanillaParamSpace witnessModel`. -/
def witnessU0 : Submodule ℝ (VanillaParamSpace witnessSetting.model) where
  carrier := { v |
    v ⟨0, Sum.inl (0, 0)⟩ = v ⟨0, Sum.inl (1, 0)⟩ ∧
    v ⟨0, Sum.inr 0⟩ = v ⟨0, Sum.inr 1⟩ ∧
    v ⟨1, Sum.inl (0, 0)⟩ = v ⟨1, Sum.inl (0, 1)⟩ ∧
    v ⟨1, Sum.inl (1, 0)⟩ = v ⟨1, Sum.inl (1, 1)⟩ }
  zero_mem' := by
    simp only [Set.mem_ofPred_eq, PiLp.zero_apply]
    exact ⟨trivial, trivial, trivial, trivial⟩
  add_mem' {a b} ha hb := by
    simp only [Set.mem_ofPred_eq] at ha hb ⊢
    simp only [PiLp.add_apply]
    exact ⟨by rw [ha.1, hb.1], by rw [ha.2.1, hb.2.1],
      by rw [ha.2.2.1, hb.2.2.1], by rw [ha.2.2.2, hb.2.2.2]⟩
  smul_mem' c {a} ha := by
    simp only [Set.mem_ofPred_eq] at ha ⊢
    simp only [PiLp.smul_apply, smul_eq_mul]
    exact ⟨by rw [ha.1], by rw [ha.2.1], by rw [ha.2.2.1], by rw [ha.2.2.2]⟩

lemma witnessEuclid_norm_sq {ι : Type*} [Fintype ι] (u : EuclideanSpace ℝ ι) :
    ‖u‖ ^ 2 = ∑ i : ι, (u i) ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  change u i * u i = (u i) ^ 2
  exact (sq (u i)).symm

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

lemma witness_fin2_cases (j : Fin 2) : j = 0 ∨ j = 1 := by
  fin_cases j <;> [left; right] <;> rfl

lemma witness_single_apply_ofLp (a : ℝ) :
    (EuclideanSpace.single (0 : Fin 1) a : EuclideanSpace ℝ (Fin 1)).ofLp 0 = a := by
  change (Pi.single (0 : Fin 1) a : Fin 1 → ℝ) 0 = a
  simp only [Pi.single_apply, ↓reduceIte]

lemma witness_single_apply (a : ℝ) :
    (EuclideanSpace.single (0 : Fin 1) a : EuclideanSpace ℝ (Fin 1)) 0 = a :=
  witness_single_apply_ofLp a

lemma witness_single_norm (a : ℝ) :
    ‖(EuclideanSpace.single (0 : Fin 1) a : EuclideanSpace ℝ (Fin 1))‖ = |a| := by
  have hsq : ‖(EuclideanSpace.single (0 : Fin 1) a : EuclideanSpace ℝ (Fin 1))‖ ^ 2 = a ^ 2 := by
    rw [witnessEuclid_norm_sq, Fin.sum_univ_one, witness_single_apply]
  have h2 := congrArg Real.sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2

lemma witness_mb_0W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).W j 0 := by
  dsimp [vanillaMiniBatchCEGrad]
  rw [Fin.sum_univ_one]
  simp

lemma witness_mb_0b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 0).b j =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).b j := by
  dsimp [vanillaMiniBatchCEGrad]
  rw [Fin.sum_univ_one]
  simp

lemma witness_mb_1W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c j : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 1).W c j =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).W c j := by
  dsimp [vanillaMiniBatchCEGrad]
  rw [Fin.sum_univ_one]
  simp

lemma witness_mb_1b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c : Fin 2) :
    (vanillaMiniBatchCEGrad witnessSetting B θ 1).b c =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).b c := by
  dsimp [vanillaMiniBatchCEGrad]
  rw [Fin.sum_univ_one]
  simp

lemma witness_euclid_mb_0W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).W j 0 := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad witnessSetting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).W j 0 = _
  rw [hθ]
  exact witness_mb_0W B θ j

lemma witness_euclid_mb_0b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 0).b j := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad witnessSetting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).b j = _
  rw [hθ]
  exact witness_mb_0b B θ j

lemma witness_euclid_mb_1W (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c j : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).W c j := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad witnessSetting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) 1).W c j = _
  rw [hθ]
  exact witness_mb_1W B θ c j

lemma witness_euclid_mb_1b (B : Fin 1 → Fin 2) (θ : VanillaParams witnessSetting.model) (c : Fin 2) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inr c⟩ =
      (vanillaSampleCEGrad witnessSetting (B 0) θ 1).b c := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad witnessSetting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) 1).b c = _
  rw [hθ]
  exact witness_mb_1b B θ c

lemma witness_abs_mul_le {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) (hA : 0 ≤ A) :
    |a * b| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg b) hA

lemma witness_sq_le_nine {x : ℝ} (h : |x| ≤ 3) : x ^ 2 ≤ 9 := by
  simpa only [sq_abs] using (pow_le_pow_left₀ (abs_nonneg x) h 2).trans_eq (by norm_num)

lemma witnessEuclid_abs_apply_le {ι : Type*} [Fintype ι] (u : EuclideanSpace ℝ ι) (i : ι) :
    |u i| ≤ ‖u‖ := by
  have hsq : (u i) ^ 2 ≤ ‖u‖ ^ 2 := by
    rw [witnessEuclid_norm_sq]
    exact Finset.single_le_sum (f := fun j => (u j) ^ 2)
      (fun j _ => sq_nonneg _) (Finset.mem_univ i)
  exact abs_le.mpr (abs_le_of_sq_le_sq' hsq (norm_nonneg u))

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

/-- Wrong-class softmax probability `q_u(θ) = 1 / (1 + exp (M_u(θ)))`. -/
def witnessQ (θ : VanillaParams witnessSetting.model) (u : Fin 2) : ℝ :=
  (1 + Real.exp (witnessMargin θ u))⁻¹

lemma witness_logistic_lipschitz (a b : ℝ) :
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

lemma witness_exp_five_lt : Real.exp 5 < 249 := by
  have hexp_sixth : Real.exp (1 / 6 : ℝ) ≤ 6 / 5 := by
    have hneg : (5 / 6 : ℝ) ≤ (Real.exp (1 / 6 : ℝ))⁻¹ := by
      have h1 := Real.add_one_le_exp (-1 / 6 : ℝ)
      rw [show (-1 / 6 : ℝ) = -(1 / 6 : ℝ) by ring, Real.exp_neg] at h1
      linarith
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 5 / 6) hneg
    rw [inv_inv] at hinv
    linarith
  have hexp1 : Real.exp 1 < 3 := by
    have h6 : Real.exp 1 = (Real.exp (1 / 6 : ℝ)) ^ 6 := by
      conv_lhs => rw [show (1 : ℝ) = (6 : ℕ) * (1 / 6 : ℝ) by norm_num, Real.exp_nat_mul]
    rw [h6]
    calc (Real.exp (1 / 6 : ℝ)) ^ 6
        ≤ (6 / 5 : ℝ) ^ 6 := pow_le_pow_left₀ (Real.exp_pos _).le hexp_sixth 6
      _ < 3 := by norm_num
  have h5 : Real.exp 5 = (Real.exp 1) ^ 5 := by
    rw [show (5 : ℝ) = (5 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
  rw [h5]
  calc (Real.exp 1) ^ 5
      < 3 ^ 5 := pow_lt_pow_left₀ hexp1 (Real.exp_pos 1).le (by norm_num)
    _ < 249 := by norm_num

lemma witness_activations_0
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (c : Fin 1) :
    vanillaActivations witnessSetting.model θ x 0 c = x c := by
  simp only [vanillaActivations, Fin.induction_zero]

lemma witness_activations_1
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (j : Fin 2) :
    vanillaActivations witnessSetting.model θ x 1 j =
      witnessSetting.model.activation.eval (((θ 0).W j ⬝ᵥ x) + (θ 0).b j) := by
  have h :
      vanillaActivations witnessSetting.model θ x (0 : Fin 2).succ j =
        let aff := ((θ 0).W j ⬝ᵥ vanillaActivations witnessSetting.model θ x 0) + (θ 0).b j
        if (0 : Fin 2).val < 1 then witnessSetting.model.activation.eval aff else aff := by
    unfold vanillaActivations
    rw [Fin.induction_succ]
    split_ifs <;> rfl
  have hlt : (0 : Fin 2).val < 1 := by decide
  simp only [hlt, ↓reduceIte] at h
  change vanillaActivations witnessSetting.model θ x (0 : Fin 2).succ j = _
  rw [h]
  rfl

lemma witness_activations_2
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (c : Fin 2) :
    vanillaLogits witnessSetting.model θ x c =
      ((θ 1).W c ⬝ᵥ vanillaActivations witnessSetting.model θ x 1) + (θ 1).b c := by
  have h :
      vanillaActivations witnessSetting.model θ x (1 : Fin 2).succ c =
        let aff := ((θ 1).W c ⬝ᵥ vanillaActivations witnessSetting.model θ x 1) + (θ 1).b c
        if (1 : Fin 2).val < 1 then witnessSetting.model.activation.eval aff else aff := by
    unfold vanillaActivations
    rw [Fin.induction_succ]
    split_ifs <;> rfl
  have hnot : ¬ ((1 : Fin 2).val < 1) := by decide
  simp only [hnot, ↓reduceIte] at h
  exact h

lemma witness_backprop_1
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (δ_out : Fin 2 → ℝ) (c : Fin 2) :
    vanillaBackpropSensitivities witnessSetting.model θ x δ_out 1 c = δ_out c := by
  change vanillaBackpropSensitivities witnessSetting.model θ x δ_out (Fin.last 1) c = δ_out c
  unfold vanillaBackpropSensitivities
  rw [Fin.reverseInduction_last]

lemma witness_backprop_0
    (θ : VanillaParams witnessSetting.model) (x : Fin 1 → ℝ) (δ_out : Fin 2 → ℝ) (j : Fin 2) :
    vanillaBackpropSensitivities witnessSetting.model θ x δ_out 0 j =
      witnessSetting.model.activation.deriv
          (vanillaPreactivations witnessSetting.model θ x 0 j) *
        (((θ 1).Wᵀ *ᵥ vanillaBackpropSensitivities witnessSetting.model θ x δ_out 1) j) := by
  change vanillaBackpropSensitivities witnessSetting.model θ x δ_out (0 : Fin 1).castSucc j = _
  unfold vanillaBackpropSensitivities
  rw [Fin.reverseInduction_castSucc]
  rfl

structure WitnessBallBounds (θ : VanillaParams witnessSetting.model) : Prop where
  hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 4
  hb0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 6 / 5
  hw1_0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 6 / 5
  hw1_1_bd : ∀ j : Fin 2, |(θ 1).W 1 j| ≤ 1 / 5
  hb1_diff : |(θ 1).b 0 - (θ 1).b 1| ≤ 2 / 5
  hd_bd : ∀ j : Fin 2, 3 / 5 ≤ witnessReadoutDiff θ j ∧ witnessReadoutDiff θ j ≤ 7 / 5
  hz0_bd : ∀ j u : Fin 2, 1 / 2 ≤ witnessZ0 θ j u ∧ witnessZ0 θ j u ≤ 3 / 2
  hM_lt5 : ∀ u : Fin 2, witnessMargin θ u < 5
  hq_bd : ∀ u : Fin 2, 1 / 250 ≤ witnessQ θ u ∧ witnessQ θ u ≤ 1
  htrue_eq : ∀ u : Fin 2, witnessTrueMargin θ u = witnessMargin θ u
  hsoft1 : ∀ u : Fin 2,
    vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 1 = witnessQ θ u
  hsoft0 : ∀ u : Fin 2,
    vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 0 = 1 - witnessQ θ u
  hg0_W : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 =
      -(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0
  hg0_b : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 0).b j =
      -(witnessQ θ u) * witnessReadoutDiff θ j
  hg1_W0 : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j = -(witnessQ θ u) * witnessZ0 θ j u
  hg1_W1 : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j = witnessQ θ u * witnessZ0 θ j u
  hg1_b0 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 0 = -(witnessQ θ u)
  hg1_b1 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 1 = witnessQ θ u
  hgnorm : ∀ B : Fin 1 → Fin 2,
    ‖vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ 10

lemma witness_ball_bounds (θ : VanillaParams witnessSetting.model)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 5) :
    WitnessBallBounds θ := by
  have hw0_coord : ∀ j : Fin 2, |(θ 0).W j 0 - (witnessTheta0 0).W j 0| ≤ 1 / 5 := fun j =>
    witnessParam_coord_abs_le hball ⟨0, Sum.inl (j, 0)⟩
  have hb0_coord : ∀ j : Fin 2, |(θ 0).b j - (witnessTheta0 0).b j| ≤ 1 / 5 := fun j =>
    witnessParam_coord_abs_le hball ⟨0, Sum.inr j⟩
  have hw1_coord : ∀ c j : Fin 2, |(θ 1).W c j - (witnessTheta0 1).W c j| ≤ 1 / 5 := fun c j =>
    witnessParam_coord_abs_le hball ⟨1, Sum.inl (c, j)⟩
  have hb1_coord : ∀ c : Fin 2, |(θ 1).b c - (witnessTheta0 1).b c| ≤ 1 / 5 := fun c =>
    witnessParam_coord_abs_le hball ⟨1, Sum.inr c⟩
  have hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 4 := by
    intro j
    have hj := abs_le.mp (hw0_coord j)
    change -(1 / 5) ≤ (θ 0).W j 0 - (witnessTheta0 0).W j 0 ∧
      (θ 0).W j 0 - (witnessTheta0 0).W j 0 ≤ 1 / 5 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witnessTheta0] at hj
      norm_num at hj
      rw [abs_le]
      constructor <;> linarith
  have hb0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 6 / 5 := by
    intro j
    have h0j : (witnessTheta0 0).b j = 1 := rfl
    have hj := abs_le.mp (hb0_coord j)
    change -(1 / 5) ≤ (θ 0).b j - (witnessTheta0 0).b j ∧
      (θ 0).b j - (witnessTheta0 0).b j ≤ 1 / 5 at hj
    rw [h0j] at hj
    constructor <;> linarith
  have hw1_0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 6 / 5 := by
    intro j
    have h0j : (witnessTheta0 1).W 0 j = 1 := by fin_cases j <;> rfl
    have hj := abs_le.mp (hw1_coord 0 j)
    change -(1 / 5) ≤ (θ 1).W 0 j - (witnessTheta0 1).W 0 j ∧
      (θ 1).W 0 j - (witnessTheta0 1).W 0 j ≤ 1 / 5 at hj
    rw [h0j] at hj
    constructor <;> linarith
  have hw1_1_bd : ∀ j : Fin 2, |(θ 1).W 1 j| ≤ 1 / 5 := by
    intro j
    have h1j : (witnessTheta0 1).W 1 j = 0 := by fin_cases j <;> rfl
    have hj := hw1_coord 1 j
    change |(θ 1).W 1 j - (witnessTheta0 1).W 1 j| ≤ 1 / 5 at hj
    rwa [h1j, sub_zero] at hj
  have hb1_diff : |(θ 1).b 0 - (θ 1).b 1| ≤ 2 / 5 := by
    have h10 : (witnessTheta0 1).b 0 = 0 := rfl
    have h11 : (witnessTheta0 1).b 1 = 0 := rfl
    have h0 := abs_le.mp (hb1_coord 0)
    have h1 := abs_le.mp (hb1_coord 1)
    change -(1 / 5) ≤ (θ 1).b 0 - (witnessTheta0 1).b 0 ∧
      (θ 1).b 0 - (witnessTheta0 1).b 0 ≤ 1 / 5 at h0
    change -(1 / 5) ≤ (θ 1).b 1 - (witnessTheta0 1).b 1 ∧
      (θ 1).b 1 - (witnessTheta0 1).b 1 ≤ 1 / 5 at h1
    rw [h10, sub_zero] at h0
    rw [h11, sub_zero] at h1
    rw [abs_le]
    constructor <;> linarith
  have hd_bd : ∀ j : Fin 2, 3 / 5 ≤ witnessReadoutDiff θ j ∧ witnessReadoutDiff θ j ≤ 7 / 5 := by
    intro j
    obtain ⟨h0a, h0b⟩ := hw1_0_bd j
    obtain ⟨h1a, h1b⟩ := abs_le.mp (hw1_1_bd j)
    dsimp [witnessReadoutDiff]
    constructor <;> linarith
  have hx_bd : ∀ u : Fin 2, 1 ≤ witnessX u 0 ∧ witnessX u 0 ≤ 10001 / 10000 := by
    intro u
    fin_cases u <;> dsimp [witnessX] <;> norm_num
  have hz0_bd : ∀ j u : Fin 2, 1 / 2 ≤ witnessZ0 θ j u ∧ witnessZ0 θ j u ≤ 3 / 2 := by
    intro j u
    obtain ⟨hwa, hwb⟩ := abs_le.mp (hw0_abs j)
    obtain ⟨hba, hbb⟩ := hb0_bd j
    obtain ⟨hxa, hxb⟩ := hx_bd u
    dsimp [witnessZ0]
    constructor <;> nlinarith
  have hM_lt5 : ∀ u : Fin 2, witnessMargin θ u < 5 := by
    intro u
    obtain ⟨hd0a, hd0b⟩ := hd_bd 0
    obtain ⟨hd1a, hd1b⟩ := hd_bd 1
    obtain ⟨hz0a, hz0b⟩ := hz0_bd 0 u
    obtain ⟨hz1a, hz1b⟩ := hz0_bd 1 u
    obtain ⟨hba, hbb⟩ := abs_le.mp hb1_diff
    dsimp [witnessMargin]
    nlinarith
  have hq_bd : ∀ u : Fin 2, 1 / 250 ≤ witnessQ θ u ∧ witnessQ θ u ≤ 1 := by
    intro u
    have hexp_pos := Real.exp_pos (witnessMargin θ u)
    have hden_pos : (0 : ℝ) < 1 + Real.exp (witnessMargin θ u) := by positivity
    have hden_le : 1 + Real.exp (witnessMargin θ u) ≤ 250 := by
      have h1 : Real.exp (witnessMargin θ u) < Real.exp 5 :=
        Real.exp_lt_exp.mpr (hM_lt5 u)
      linarith [witness_exp_five_lt]
    dsimp [witnessQ]
    refine ⟨?_, ?_⟩
    · exact (by norm_num : (1 / 250 : ℝ) = (250 : ℝ)⁻¹).trans_le (inv_anti₀ hden_pos hden_le)
    · rw [inv_le_one₀ hden_pos]
      linarith
  have hpre0 : ∀ j u : Fin 2,
      vanillaPreactivations witnessSetting.model θ (witnessX u) 0 j = witnessZ0 θ j u := by
    intro j u
    dsimp [vanillaPreactivations, witnessZ0]
    change ∑ i : Fin 1, (θ 0).W j i * vanillaActivations witnessSetting.model θ (witnessX u) 0 i +
      (θ 0).b j = _
    rw [Fin.sum_univ_one, witness_activations_0]
  have hact1 : ∀ j u : Fin 2,
      vanillaActivations witnessSetting.model θ (witnessX u) 1 j = witnessZ0 θ j u := by
    intro j u
    rw [witness_activations_1]
    have hz_eq : ((θ 0).W j ⬝ᵥ witnessX u) + (θ 0).b j = witnessZ0 θ j u := by
      change ∑ i : Fin 1, (θ 0).W j i * witnessX u i + (θ 0).b j = _
      rw [Fin.sum_univ_one]
      rfl
    have hz_pos : 0 < witnessZ0 θ j u := lt_of_lt_of_le (by norm_num) (hz0_bd j u).1
    rw [hz_eq]
    change Paper.Shared.relu (witnessZ0 θ j u) = witnessZ0 θ j u
    exact max_eq_left hz_pos.le
  have hlogits : ∀ u c : Fin 2,
      vanillaLogits witnessSetting.model θ (witnessX u) c =
        (θ 1).W c 0 * witnessZ0 θ 0 u + (θ 1).W c 1 * witnessZ0 θ 1 u + (θ 1).b c := by
    intro u c
    rw [witness_activations_2]
    change ∑ i : Fin 2, (θ 1).W c i * vanillaActivations witnessSetting.model θ (witnessX u) 1 i +
      (θ 1).b c = _
    rw [Fin.sum_univ_two, hact1 0 u, hact1 1 u]
  have htrue_eq : ∀ u : Fin 2, witnessTrueMargin θ u = witnessMargin θ u := by
    intro u
    dsimp [witnessTrueMargin, witnessMargin, witnessReadoutDiff]
    rw [hlogits u 0, hlogits u 1]
    ring
  have hsoft1 : ∀ u : Fin 2,
      vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 1 = witnessQ θ u := by
    intro u
    set z0 := vanillaLogits witnessSetting.model θ (witnessX u) 0
    set z1 := vanillaLogits witnessSetting.model θ (witnessX u) 1
    have hz_diff : z0 - z1 = witnessMargin θ u := htrue_eq u
    have hz0_eq : z0 = z1 + witnessMargin θ u := by linarith
    have he1_pos : 0 < Real.exp z1 := Real.exp_pos z1
    dsimp [vanillaSoftmax, witnessQ]
    change Real.exp z1 / ∑ k : Fin 2, Real.exp (vanillaLogits witnessSetting.model θ (witnessX u) k) =
      (1 + Real.exp (witnessMargin θ u))⁻¹
    rw [Fin.sum_univ_two]
    change Real.exp z1 / (Real.exp z0 + Real.exp z1) = (1 + Real.exp (witnessMargin θ u))⁻¹
    rw [hz0_eq, Real.exp_add]
    have hden_pos : (0 : ℝ) < 1 + Real.exp (witnessMargin θ u) := by positivity
    field_simp [he1_pos.ne', hden_pos.ne']
    ring
  have hsoft0 : ∀ u : Fin 2,
      vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 0 = 1 - witnessQ θ u := by
    intro u
    have hsum1 :
        vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 0 +
          vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 1 = 1 := by
      have hprops :=
        (vanillaCELoss_properties (vanillaLogits witnessSetting.model θ (witnessX u)) 0).2.1.2
      change ∑ c : Fin 2, vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) c = 1 at hprops
      rwa [Fin.sum_univ_two] at hprops
    rw [hsoft1 u] at hsum1
    linarith
  have hgrad_all : ∀ (u j : Fin 2),
      (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 =
        -(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0 ∧
      (vanillaSampleCEGrad witnessSetting u θ 0).b j =
        -(witnessQ θ u) * witnessReadoutDiff θ j ∧
      (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j = -(witnessQ θ u) * witnessZ0 θ j u ∧
      (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j = witnessQ θ u * witnessZ0 θ j u := by
    intro u j
    let δ_out : Fin 2 → ℝ :=
      vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessX u)) 0
    have hδ_out0 : δ_out 0 = -(witnessQ θ u) := by
      dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft0 u]; simp
    have hδ_out1 : δ_out 1 = witnessQ θ u := by
      dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft1 u]; simp
    have hsens1 : ∀ c : Fin 2,
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 c = δ_out c :=
      witness_backprop_1 θ (witnessX u) δ_out
    have hsens0_j :
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 0 j =
          -(witnessQ θ u) * witnessReadoutDiff θ j := by
      rw [witness_backprop_0, hpre0 j u]
      have hz_pos : 0 < witnessZ0 θ j u := lt_of_lt_of_le (by norm_num) (hz0_bd j u).1
      have hderiv : witnessSetting.model.activation.deriv (witnessZ0 θ j u) = 1 := by
        change (if 0 < witnessZ0 θ j u then (1 : ℝ) else 0) = 1
        simp only [hz_pos, ↓reduceIte]
      rw [hderiv, one_mul, Matrix.mulVec_apply]
      dsimp [dotProduct]
      rw [Fin.sum_univ_two]
      simp only [hsens1 0, hsens1 1, hδ_out0, hδ_out1]
      dsimp [witnessReadoutDiff]
      ring
    have hact0_0 : vanillaActivations witnessSetting.model θ (witnessX u) 0 0 = witnessX u 0 :=
      witness_activations_0 θ (witnessX u) 0
    have hg0w : (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 0 j *
          vanillaActivations witnessSetting.model θ (witnessX u) 0 0 := rfl
    have hg0b : (vanillaSampleCEGrad witnessSetting u θ 0).b j =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 0 j := rfl
    have hg10 : (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 0 *
          vanillaActivations witnessSetting.model θ (witnessX u) 1 j := rfl
    have hg11 : (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 1 *
          vanillaActivations witnessSetting.model θ (witnessX u) 1 j := rfl
    rw [hg0w, hg0b, hg10, hg11, hsens0_j, hsens1 0, hsens1 1, hδ_out0, hδ_out1, hact0_0, hact1 j u]
    exact ⟨rfl, rfl, rfl, rfl⟩
  have hg1_b0 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 0 = -(witnessQ θ u) := by
    intro u
    let δ_out : Fin 2 → ℝ :=
      vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessX u)) 0
    have h : (vanillaSampleCEGrad witnessSetting u θ 1).b 0 =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 0 := rfl
    rw [h, witness_backprop_1]
    dsimp [δ_out, vanillaCELogitGrad]
    rw [hsoft0 u]
    simp
  have hg1_b1 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 1 = witnessQ θ u := by
    intro u
    let δ_out : Fin 2 → ℝ :=
      vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessX u)) 0
    have h : (vanillaSampleCEGrad witnessSetting u θ 1).b 1 =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 1 := rfl
    rw [h, witness_backprop_1]
    dsimp [δ_out, vanillaCELogitGrad]
    rw [hsoft1 u]
    simp
  have hgnorm : ∀ B : Fin 1 → Fin 2,
      ‖vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ 10 := by
    intro B
    set u := B 0
    have hq_abs : |witnessQ θ u| ≤ 1 := abs_le.mpr ⟨by linarith [(hq_bd u).1], (hq_bd u).2⟩
    have hq_neg_abs : |-(witnessQ θ u)| ≤ 1 := by rwa [abs_neg]
    have hx_abs : |witnessX u 0| ≤ 11 / 10 :=
      abs_le.mpr ⟨by linarith [(hx_bd u).1], by linarith [(hx_bd u).2]⟩
    have hd_abs : ∀ j : Fin 2, |witnessReadoutDiff θ j| ≤ 7 / 5 := fun j =>
      abs_le.mpr ⟨by linarith [(hd_bd j).1], by linarith [(hd_bd j).2]⟩
    have hz_abs : ∀ j : Fin 2, |witnessZ0 θ j u| ≤ 3 / 2 := fun j =>
      abs_le.mpr ⟨by linarith [(hz0_bd j u).1], by linarith [(hz0_bd j u).2]⟩
    have hw0_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).1]
      refine witness_sq_le_nine ?_
      rw [show -(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0 =
        (-(witnessQ θ u) * witnessReadoutDiff θ j) * witnessX u 0 by ring]
      have hqd := witness_abs_mul_le hq_neg_abs (hd_abs j) (by norm_num)
      exact (witness_abs_mul_le hqd hx_abs (by norm_num)).trans (by norm_num)
    have hb0_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 0).b j ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).2.1]
      refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_neg_abs (hd_abs j) (by norm_num)).trans (by norm_num)
    have hw10_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).2.2.1]
      refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_neg_abs (hz_abs j) (by norm_num)).trans (by norm_num)
    have hw11_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).2.2.2]
      refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_abs (hz_abs j) (by norm_num)).trans (by norm_num)
    have hb10_sq : (vanillaSampleCEGrad witnessSetting u θ 1).b 0 ^ 2 ≤ 9 := by
      rw [hg1_b0 u]
      exact witness_sq_le_nine (by rw [abs_neg]; exact hq_abs.trans (by norm_num))
    have hb11_sq : (vanillaSampleCEGrad witnessSetting u θ 1).b 1 ^ 2 ≤ 9 := by
      rw [hg1_b1 u]
      exact witness_sq_le_nine (hq_abs.trans (by norm_num))
    have hnorm_sq :
        ‖vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ^ 2 ≤ 10 ^ 2 := by
      rw [witness_euclid_norm_sq_eq, witness_euclid_mb_0W B θ 0, witness_euclid_mb_0W B θ 1,
        witness_euclid_mb_0b B θ 0, witness_euclid_mb_0b B θ 1,
        witness_euclid_mb_1W B θ 0 0, witness_euclid_mb_1W B θ 0 1,
        witness_euclid_mb_1W B θ 1 0, witness_euclid_mb_1W B θ 1 1,
        witness_euclid_mb_1b B θ 0, witness_euclid_mb_1b B θ 1]
      linarith [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
        hw10_sq 0, hw10_sq 1, hw11_sq 0, hw11_sq 1, hb10_sq, hb11_sq]
    exact le_of_sq_le_sq hnorm_sq (by norm_num)
  exact
    { hw0_abs, hb0_bd, hw1_0_bd, hw1_1_bd, hb1_diff, hd_bd, hz0_bd, hM_lt5, hq_bd, htrue_eq,
      hsoft1, hsoft0, hg0_W := fun u j => (hgrad_all u j).1, hg0_b := fun u j => (hgrad_all u j).2.1,
      hg1_W0 := fun u j => (hgrad_all u j).2.2.1, hg1_W1 := fun u j => (hgrad_all u j).2.2.2,
      hg1_b0, hg1_b1, hgnorm }

lemma witness_theta0_orthCompl_le :
    ‖Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid witnessTheta0)‖ ≤ 1 / 100000 := by
  have hmem : vanillaParamsToEuclid witnessThetaSym ∈ witnessU0 := by
    refine ⟨?_, ?_, ?_, ?_⟩ <;> dsimp [vanillaParamsToEuclid, witnessThetaSym] <;> norm_num
  have hsub_eq :
      Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid witnessTheta0) =
        Paper.Ch5Bridge5B.orthComplProj witnessU0
          (vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym) := by
    rw [(Paper.Ch5Bridge5B.orthComplProj_properties witnessU0).1]
    have hzero : Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid witnessThetaSym) = 0 := by
      unfold Paper.Ch5Bridge5B.orthComplProj
      rw [Submodule.starProjection_eq_self_iff.mpr hmem, sub_self]
    rw [hzero, sub_zero]
  have hproj_le :
      ‖Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid witnessTheta0)‖ ≤
        ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym‖ := by
    rw [hsub_eq]
    exact (Paper.Ch5Bridge5B.orthComplProj_properties witnessU0).2.2 _
  have hdist_sq :
      ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym‖ ^ 2 ≤
        (1 / 100000 : ℝ) ^ 2 := by
    rw [witness_euclid_norm_sq_eq]
    simp only [PiLp.sub_apply]
    change ((witnessTheta0 0).W 0 0 - (witnessThetaSym 0).W 0 0) ^ 2 +
        ((witnessTheta0 0).W 1 0 - (witnessThetaSym 0).W 1 0) ^ 2 +
        ((witnessTheta0 0).b 0 - (witnessThetaSym 0).b 0) ^ 2 +
        ((witnessTheta0 0).b 1 - (witnessThetaSym 0).b 1) ^ 2 +
        (((witnessTheta0 1).W 0 0 - (witnessThetaSym 1).W 0 0) ^ 2 +
          ((witnessTheta0 1).W 0 1 - (witnessThetaSym 1).W 0 1) ^ 2 +
          ((witnessTheta0 1).W 1 0 - (witnessThetaSym 1).W 1 0) ^ 2 +
          ((witnessTheta0 1).W 1 1 - (witnessThetaSym 1).W 1 1) ^ 2 +
          ((witnessTheta0 1).b 0 - (witnessThetaSym 1).b 0) ^ 2 +
          ((witnessTheta0 1).b 1 - (witnessThetaSym 1).b 1) ^ 2) ≤ (1 / 100000 : ℝ) ^ 2
    dsimp [witnessTheta0, witnessThetaSym]
    norm_num
  exact hproj_le.trans (le_of_sq_le_sq hdist_sq (by norm_num))

lemma witness_step_stays_in_larger_ball
    (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10) :
    ‖vanillaParamsToEuclid (vanillaCESGDStep witnessSetting B θ) -
      vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 5 := by
  have hg_bd := (witness_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
  have hstep_eq :
      vanillaParamsToEuclid (vanillaCESGDStep witnessSetting B θ) =
        vanillaParamsToEuclid θ -
          witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) := by
    ext ⟨i, s⟩; cases s <;> rfl
  rw [hstep_eq, sub_right_comm]
  calc ‖(vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0) -
        witnessSetting.opt.η •
          vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖
      ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ +
          ‖witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ :=
        norm_sub_le _ _
    _ ≤ 1 / 10 + witnessSetting.opt.η * 10 := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by dsimp [witnessSetting, witnessOpt]; norm_num)]
        exact add_le_add hball (mul_le_mul_of_nonneg_left hg_bd
          (by dsimp [witnessSetting, witnessOpt]; norm_num))
    _ ≤ 1 / 5 := by dsimp [witnessSetting, witnessOpt]; norm_num

lemma witness_step_margin_lower_bound
    (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10) :
    ∀ u : Fin 2,
      witnessTrueMargin θ u + 2 * witnessSetting.opt.η * witnessQ θ (B 0) ≤
        witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) u := by
  intro u
  set θ' := vanillaCESGDStep witnessSetting B θ
  set uB := B 0
  set η := witnessSetting.opt.η
  have hη_pos : 0 < η := by dsimp [η, witnessSetting, witnessOpt]; norm_num
  have hp := witness_ball_bounds θ (hball.trans (by norm_num))
  have hp' := witness_ball_bounds θ' (witness_step_stays_in_larger_ball θ B hball)
  rw [hp.htrue_eq u, hp'.htrue_eq u]
  have hq_nn : 0 ≤ witnessQ θ uB := by linarith [(hp.hq_bd uB).1]
  have hd_nn : ∀ j : Fin 2, 0 ≤ witnessReadoutDiff θ j := fun j => by linarith [(hp.hd_bd j).1]
  have hz_nn : ∀ j v : Fin 2, 0 ≤ witnessZ0 θ j v := fun j v => by linarith [(hp.hz0_bd j v).1]
  have hx_nn : ∀ v : Fin 2, 0 ≤ witnessX v 0 := fun v => by
    fin_cases v <;> dsimp [witnessX] <;> norm_num
  have hstep_coord : ∀ j : Fin 2,
      (θ' 0).W j 0 = (θ 0).W j 0 + η * witnessQ θ uB * witnessReadoutDiff θ j * witnessX uB 0 ∧
      (θ' 0).b j = (θ 0).b j + η * witnessQ θ uB * witnessReadoutDiff θ j ∧
      (θ' 1).W 0 j = (θ 1).W 0 j + η * witnessQ θ uB * witnessZ0 θ j uB ∧
      (θ' 1).W 1 j = (θ 1).W 1 j - η * witnessQ θ uB * witnessZ0 θ j uB := by
    intro j
    have hg0 := witness_mb_0W B θ j
    have hgb0 := witness_mb_0b B θ j
    have hg10 := witness_mb_1W B θ 0 j
    have hg11 := witness_mb_1W B θ 1 j
    refine ⟨?_, ?_, ?_, ?_⟩
    · change (θ 0).W j 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 = _
      rw [hg0, hp.hg0_W uB j]; ring
    · change (θ 0).b j - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).b j = _
      rw [hgb0, hp.hg0_b uB j]; ring
    · change (θ 1).W 0 j - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 j = _
      rw [hg10, hp.hg1_W0 uB j]; ring
    · change (θ 1).W 1 j - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 1 j = _
      rw [hg11, hp.hg1_W1 uB j]; ring
  have hstep_b1 :
      (θ' 1).b 0 = (θ 1).b 0 + η * witnessQ θ uB ∧
      (θ' 1).b 1 = (θ 1).b 1 - η * witnessQ θ uB := by
    have hgb10 := witness_mb_1b B θ 0
    have hgb11 := witness_mb_1b B θ 1
    refine ⟨?_, ?_⟩
    · change (θ 1).b 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).b 0 = _
      rw [hgb10, hp.hg1_b0 uB]; ring
    · change (θ 1).b 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).b 1 = _
      rw [hgb11, hp.hg1_b1 uB]
  have hprod_ge : ∀ j : Fin 2,
      witnessReadoutDiff θ j * witnessZ0 θ j u ≤
        witnessReadoutDiff θ' j * witnessZ0 θ' j u := by
    intro j
    obtain ⟨hw0, hb0, hw10, hw11⟩ := hstep_coord j
    have hd_ge : witnessReadoutDiff θ j ≤ witnessReadoutDiff θ' j := by
      dsimp [witnessReadoutDiff]
      rw [hw10, hw11]
      have : 0 ≤ 2 * η * witnessQ θ uB * witnessZ0 θ j uB := by
        have := hz_nn j uB; positivity
      linarith
    have hz_ge : witnessZ0 θ j u ≤ witnessZ0 θ' j u := by
      dsimp [witnessZ0]
      rw [hw0, hb0]
      have : 0 ≤ η * witnessQ θ uB * witnessReadoutDiff θ j * (witnessX uB 0 * witnessX u 0 + 1) := by
        have := hd_nn j; have := hx_nn uB; have := hx_nn u; positivity
      linarith
    exact mul_le_mul hd_ge hz_ge (hz_nn j u) ((hd_nn j).trans hd_ge)
  dsimp [witnessMargin]
  rw [hstep_b1.1, hstep_b1.2]
  have h0 := hprod_ge 0
  have h1 := hprod_ge 1
  linarith

lemma witness_grad_diff_lip
    (θ θ' : VanillaParams witnessSetting.model)
    (B₁ : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (h1 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 5)
    (h2 : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 5) :
    ‖vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
      vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)‖ ≤
      1000 * ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ := by
  set u := B₁ 0
  set r := ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖
  have hr_nn : 0 ≤ r := norm_nonneg _
  have p1 := witness_ball_bounds θ h1
  have p2 := witness_ball_bounds θ' h2
  have hcoord : ∀ idx : VanillaParamIdx witnessSetting.model,
      |(vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ) idx| ≤ r :=
    witnessParam_coord_abs_le le_rfl
  have hw0_diff : ∀ j : Fin 2, |(θ' 0).W j 0 - (θ 0).W j 0| ≤ r := fun j =>
    hcoord ⟨0, Sum.inl (j, 0)⟩
  have hb0_diff : ∀ j : Fin 2, |(θ' 0).b j - (θ 0).b j| ≤ r := fun j =>
    hcoord ⟨0, Sum.inr j⟩
  have hw1_diff : ∀ c j : Fin 2, |(θ' 1).W c j - (θ 1).W c j| ≤ r := fun c j =>
    hcoord ⟨1, Sum.inl (c, j)⟩
  have hb1_diff_c : ∀ c : Fin 2, |(θ' 1).b c - (θ 1).b c| ≤ r := fun c =>
    hcoord ⟨1, Sum.inr c⟩
  have hd_diff : ∀ j : Fin 2, |witnessReadoutDiff θ' j - witnessReadoutDiff θ j| ≤ 2 * r := by
    intro j
    have h0 := abs_le.mp (hw1_diff 0 j)
    have h1j := abs_le.mp (hw1_diff 1 j)
    dsimp [witnessReadoutDiff]
    rw [abs_le]
    constructor <;> linarith
  have hz_diff : ∀ j : Fin 2, |witnessZ0 θ' j u - witnessZ0 θ j u| ≤ 3 * r := by
    intro j
    have hx_pos : 1 ≤ witnessX u 0 ∧ witnessX u 0 ≤ 2 := by
      rcases witness_fin2_cases (B₁ 0) with hB | hB <;> dsimp [u] <;> rw [hB] <;>
        dsimp [witnessX] <;> norm_num
    dsimp [witnessZ0]
    have hx_abs_le : |witnessX u 0| ≤ 2 :=
      abs_le.mpr ⟨by linarith [hx_pos.1], hx_pos.2⟩
    have hmul : |((θ' 0).W j 0 - (θ 0).W j 0) * witnessX u 0| ≤ 2 * r :=
      (witness_abs_mul_le (hw0_diff j) hx_abs_le hr_nn).trans (by ring_nf; exact le_rfl)
    calc |(θ' 0).W j 0 * witnessX u 0 + (θ' 0).b j - ((θ 0).W j 0 * witnessX u 0 + (θ 0).b j)|
        = |((θ' 0).W j 0 - (θ 0).W j 0) * witnessX u 0 + ((θ' 0).b j - (θ 0).b j)| := by ring_nf
      _ ≤ |((θ' 0).W j 0 - (θ 0).W j 0) * witnessX u 0| + |(θ' 0).b j - (θ 0).b j| := abs_add_le _ _
      _ ≤ 2 * r + r := add_le_add hmul (hb0_diff j)
      _ = 3 * r := by ring
  have hprod_lip : ∀ (a' a b' b Ma Mb Ca Cb : ℝ),
      0 ≤ Ca → |a| ≤ Ma → |b'| ≤ Mb → |a' - a| ≤ Ca * r → |b' - b| ≤ Cb * r →
      |a' * b' - a * b| ≤ (Ma * Cb + Mb * Ca) * r := by
    intro a' a b' b Ma Mb Ca Cb hCa ha hb' hda hdb
    calc |a' * b' - a * b|
        = |(a' - a) * b' + a * (b' - b)| := by ring_nf
      _ ≤ |(a' - a) * b'| + |a * (b' - b)| := abs_add_le _ _
      _ = |a' - a| * |b'| + |a| * |b' - b| := by rw [abs_mul, abs_mul]
      _ ≤ (Ca * r) * Mb + Ma * (Cb * r) :=
          add_le_add
            (mul_le_mul hda hb' (abs_nonneg b') (mul_nonneg hCa hr_nn))
            (mul_le_mul ha hdb (abs_nonneg (b' - b)) (ha.trans' (abs_nonneg a)))
      _ = (Ma * Cb + Mb * Ca) * r := by ring
  have hM_diff : |witnessMargin θ' u - witnessMargin θ u| ≤ 22 * r := by
    have hp0 := hprod_lip
      (witnessReadoutDiff θ' 0) (witnessReadoutDiff θ 0)
      (witnessZ0 θ' 0 u) (witnessZ0 θ 0 u) 2 2 2 3 (by norm_num)
      (abs_le.mpr ⟨by linarith [(p1.hd_bd 0).1], by linarith [(p1.hd_bd 0).2]⟩)
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd 0 u).1], by linarith [(p2.hz0_bd 0 u).2]⟩)
      (by simpa using hd_diff 0) (by simpa using hz_diff 0)
    have hp1 := hprod_lip
      (witnessReadoutDiff θ' 1) (witnessReadoutDiff θ 1)
      (witnessZ0 θ' 1 u) (witnessZ0 θ 1 u) 2 2 2 3 (by norm_num)
      (abs_le.mpr ⟨by linarith [(p1.hd_bd 1).1], by linarith [(p1.hd_bd 1).2]⟩)
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd 1 u).1], by linarith [(p2.hz0_bd 1 u).2]⟩)
      (by simpa using hd_diff 1) (by simpa using hz_diff 1)
    have hb1_diff : |((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)| ≤ 2 * r := by
      have ha := abs_le.mp (hb1_diff_c 0)
      have hb := abs_le.mp (hb1_diff_c 1)
      rw [abs_le]; constructor <;> linarith
    calc |witnessMargin θ' u - witnessMargin θ u|
        = |(witnessReadoutDiff θ' 0 * witnessZ0 θ' 0 u - witnessReadoutDiff θ 0 * witnessZ0 θ 0 u) +
            (witnessReadoutDiff θ' 1 * witnessZ0 θ' 1 u - witnessReadoutDiff θ 1 * witnessZ0 θ 1 u) +
            (((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1))| := by
          dsimp [witnessMargin]; ring_nf
      _ ≤ |witnessReadoutDiff θ' 0 * witnessZ0 θ' 0 u - witnessReadoutDiff θ 0 * witnessZ0 θ 0 u| +
            |witnessReadoutDiff θ' 1 * witnessZ0 θ' 1 u - witnessReadoutDiff θ 1 * witnessZ0 θ 1 u| +
            |((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)| :=
          (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
      _ ≤ (2 * 3 + 2 * 2) * r + (2 * 3 + 2 * 2) * r + 2 * r :=
          add_le_add (add_le_add hp0 hp1) hb1_diff
      _ ≤ 22 * r := by linarith
  have hq_diff : |witnessQ θ' u - witnessQ θ u| ≤ 22 * r :=
    (witness_logistic_lipschitz (witnessMargin θ' u) (witnessMargin θ u)).trans hM_diff
  have hq1_abs : |witnessQ θ u| ≤ 1 :=
    abs_le.mpr ⟨by linarith [(p1.hq_bd u).1], (p1.hq_bd u).2⟩
  have hx_abs : |witnessX u 0| ≤ 2 := by
    rcases witness_fin2_cases (B₁ 0) with hB | hB <;> dsimp [u] <;> rw [hB] <;>
      dsimp [witnessX] <;> rw [abs_le] <;> norm_num
  have hmb_sub_0W : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inl (j, 0)⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 0).W j 0 -
          (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 := fun j => by
    rw [PiLp.sub_apply, witness_euclid_mb_0W B₁ θ' j, witness_euclid_mb_0W B₁ θ j]
  have hmb_sub_0b : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inr j⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 0).b j -
          (vanillaSampleCEGrad witnessSetting u θ 0).b j := fun j => by
    rw [PiLp.sub_apply, witness_euclid_mb_0b B₁ θ' j, witness_euclid_mb_0b B₁ θ j]
  have hmb_sub_1W : ∀ c j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inl (c, j)⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 1).W c j -
          (vanillaSampleCEGrad witnessSetting u θ 1).W c j := fun c j => by
    rw [PiLp.sub_apply, witness_euclid_mb_1W B₁ θ' c j, witness_euclid_mb_1W B₁ θ c j]
  have hmb_sub_1b : ∀ c : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inr c⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 1).b c -
          (vanillaSampleCEGrad witnessSetting u θ 1).b c := fun c => by
    rw [PiLp.sub_apply, witness_euclid_mb_1b B₁ θ' c, witness_euclid_mb_1b B₁ θ c]
  have hw0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 0).W j 0 -
        (vanillaSampleCEGrad witnessSetting u θ 0).W j 0) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg0_W u j, p2.hg0_W u j]
    have hqd := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessReadoutDiff θ' j) (witnessReadoutDiff θ j) 1 2 22 2 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hd_bd j).1], by linarith [(p2.hd_bd j).2]⟩)
      hq_diff (hd_diff j)
    have habs :
        |-(witnessQ θ' u) * witnessReadoutDiff θ' j * witnessX u 0 -
          (-(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0)| ≤ 100 * r := by
      rw [show -(witnessQ θ' u) * witnessReadoutDiff θ' j * witnessX u 0 -
            (-(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0) =
            -((witnessQ θ' u * witnessReadoutDiff θ' j -
              witnessQ θ u * witnessReadoutDiff θ j) * witnessX u 0) by ring, abs_neg]
      exact (witness_abs_mul_le hqd hx_abs (by positivity)).trans (by linarith [hr_nn])
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 0).b j -
        (vanillaSampleCEGrad witnessSetting u θ 0).b j) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg0_b u j, p2.hg0_b u j]
    have hqd := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessReadoutDiff θ' j) (witnessReadoutDiff θ j) 1 2 22 2 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hd_bd j).1], by linarith [(p2.hd_bd j).2]⟩)
      hq_diff (hd_diff j)
    have habs :
        |-(witnessQ θ' u) * witnessReadoutDiff θ' j -
          (-(witnessQ θ u) * witnessReadoutDiff θ j)| ≤ 100 * r := by
      calc |-(witnessQ θ' u) * witnessReadoutDiff θ' j -
            (-(witnessQ θ u) * witnessReadoutDiff θ j)|
          = |witnessQ θ' u * witnessReadoutDiff θ' j -
              witnessQ θ u * witnessReadoutDiff θ j| := by
            rw [show -(witnessQ θ' u) * witnessReadoutDiff θ' j -
              (-(witnessQ θ u) * witnessReadoutDiff θ j) =
              -(witnessQ θ' u * witnessReadoutDiff θ' j -
                witnessQ θ u * witnessReadoutDiff θ j) by ring, abs_neg]
        _ ≤ (1 * 2 + 2 * 22) * r := hqd
        _ ≤ 100 * r := by linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hw10_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 1).W 0 j -
        (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg1_W0 u j, p2.hg1_W0 u j]
    have hqz := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessZ0 θ' j u) (witnessZ0 θ j u) 1 2 22 3 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd j u).1], by linarith [(p2.hz0_bd j u).2]⟩)
      hq_diff (hz_diff j)
    have habs :
        |-(witnessQ θ' u) * witnessZ0 θ' j u - (-(witnessQ θ u) * witnessZ0 θ j u)| ≤ 100 * r := by
      calc |-(witnessQ θ' u) * witnessZ0 θ' j u - (-(witnessQ θ u) * witnessZ0 θ j u)|
          = |witnessQ θ' u * witnessZ0 θ' j u - witnessQ θ u * witnessZ0 θ j u| := by
            rw [show -(witnessQ θ' u) * witnessZ0 θ' j u - (-(witnessQ θ u) * witnessZ0 θ j u) =
              -(witnessQ θ' u * witnessZ0 θ' j u - witnessQ θ u * witnessZ0 θ j u) by ring, abs_neg]
        _ ≤ (1 * 3 + 2 * 22) * r := hqz
        _ ≤ 100 * r := by linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hw11_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 1).W 1 j -
        (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg1_W1 u j, p2.hg1_W1 u j]
    have hqz := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessZ0 θ' j u) (witnessZ0 θ j u) 1 2 22 3 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd j u).1], by linarith [(p2.hz0_bd j u).2]⟩)
      hq_diff (hz_diff j)
    have habs : |witnessQ θ' u * witnessZ0 θ' j u - witnessQ θ u * witnessZ0 θ j u| ≤ 100 * r :=
      hqz.trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb10_sq :
      ((vanillaSampleCEGrad witnessSetting u θ' 1).b 0 -
        (vanillaSampleCEGrad witnessSetting u θ 1).b 0) ^ 2 ≤ (100 * r) ^ 2 := by
    rw [p1.hg1_b0 u, p2.hg1_b0 u]
    have habs : |-(witnessQ θ' u) - -(witnessQ θ u)| ≤ 100 * r := by
      calc |-(witnessQ θ' u) - -(witnessQ θ u)| = |witnessQ θ' u - witnessQ θ u| := by
            rw [show -(witnessQ θ' u) - -(witnessQ θ u) = -(witnessQ θ' u - witnessQ θ u) by ring,
              abs_neg]
        _ ≤ 22 * r := hq_diff
        _ ≤ 100 * r := by linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb11_sq :
      ((vanillaSampleCEGrad witnessSetting u θ' 1).b 1 -
        (vanillaSampleCEGrad witnessSetting u θ 1).b 1) ^ 2 ≤ (100 * r) ^ 2 := by
    rw [p1.hg1_b1 u, p2.hg1_b1 u]
    have habs : |witnessQ θ' u - witnessQ θ u| ≤ 100 * r := hq_diff.trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hnorm_sq :
      ‖vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)‖ ^ 2 ≤
        (1000 * r) ^ 2 := by
    rw [witness_euclid_norm_sq_eq, hmb_sub_0W 0, hmb_sub_0W 1, hmb_sub_0b 0, hmb_sub_0b 1,
      hmb_sub_1W 0 0, hmb_sub_1W 0 1, hmb_sub_1W 1 0, hmb_sub_1W 1 1,
      hmb_sub_1b 0, hmb_sub_1b 1]
    have hsum10 :
        10 * (100 * r) ^ 2 ≤ (1000 * r) ^ 2 := by nlinarith [sq_nonneg r]
    linarith [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
      hw10_sq 0, hw10_sq 1, hw11_sq 0, hw11_sq 1, hb10_sq, hb11_sq]
  exact le_of_sq_le_sq hnorm_sq (by positivity)

/-! ## Section 3: Concrete `VanillaStageArchitecture` & Four Standing Assumptions (`A1`–`A4`) -/

/-- Concrete `VanillaStageArchitecture witnessSetting 1` (`K = 1`, `k_copy = 2`, `.relu`). -/
def nonvacuousWitnessArch : VanillaStageArchitecture witnessSetting 1 where
  U := fun s => if s = 0 then witnessU0 else ⊤
  h_nested s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte]
    split_ifs <;> [exact le_rfl; exact le_top]
  p_blk := 1
  k_copy := 2
  hk_copy := by decide
  d_feat := 1
  θ_ref := witnessTheta0
  R_horizon := 1 / 10
  hR_horizon_pos := by norm_num
  r_ball_init := 0
  hr_ball_init_nn := le_rfl
  δ_tube_init := fun _ => 1 / 100000
  hδ_tube_init_nn _ := by norm_num
  r_loc0_max := 3 / 1000000
  hr_loc0_max_nn := by norm_num
  G_step_euclid := 10
  hG_step_euclid_nn := by norm_num
  leak_trans := fun _ => 10
  hleak_trans_nn _ := by norm_num
  δ_tube := fun _ => 1 / 10
  hδ_tube0_pos := by norm_num
  hδ_tube_nn _ := by norm_num
  hδ_tube_mono _ := le_rfl
  ε_split := fun _ => 1 / 1000000
  hε_split_pos _ := by norm_num
  γ₀ := 2 + 5 / 1000000
  hγ₀_pos := by norm_num
  M_obs_max := fun _ => 10
  hM_obs_max_ge _ := by norm_num
  m_init := fun _ => 2
  m_noisy0 := -2
  γ_mem := 0
  hm_noisy0_lt := by norm_num
  hstep_euclid_bd θ B hball :=
    (witness_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
  htube_leak_loc s θ B hball _ := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte]
    have hstep_eq :
        vanillaParamsToEuclid (vanillaCESGDStep witnessSetting B θ) =
          vanillaParamsToEuclid θ -
            witnessSetting.opt.η •
              vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hg_bd := (witness_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
    have hprop := Paper.Ch5Bridge5B.orthComplProj_properties witnessU0
    rw [hstep_eq, hprop.1]
    calc ‖Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid θ) -
            Paper.Ch5Bridge5B.orthComplProj witnessU0
              (witnessSetting.opt.η •
                vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ))‖
        ≤ ‖Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid θ)‖ +
            ‖Paper.Ch5Bridge5B.orthComplProj witnessU0
              (witnessSetting.opt.η •
                vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ))‖ :=
          norm_sub_le _ _
      _ ≤ ‖Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid θ)‖ +
            ‖witnessSetting.opt.η •
              vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ :=
          add_le_add le_rfl (hprop.2.2 _)
      _ ≤ ‖Paper.Ch5Bridge5B.orthComplProj witnessU0 (vanillaParamsToEuclid θ)‖ +
            witnessSetting.opt.η * 10 := by
          rw [norm_smul, Real.norm_eq_abs,
            abs_of_pos (by dsimp [witnessSetting, witnessOpt]; norm_num)]
          exact add_le_add le_rfl
            (mul_le_mul_of_nonneg_left hg_bd (by norm_num))
  r_loc := fun θ => 3 / 1000000 + ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖
  lam_w_loc := fun θ =>
    (3 / 1000000 + ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖) ^ 2
  E0_init_loc := fun θ =>
    (3 / 1000000 + ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖) ^ 6
  S_loc := fun θ =>
    (3 / 1000000 + ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖) ^ 2
  C_lam := 1
  C_E := 1
  C_S := 1
  G_env := 10
  M_unpinched := 1
  C_ov := 0
  r_act := 1 / 1000000
  γ_target := 1 / 2
  γ_warm := 10
  hC_lam_pos := by norm_num
  hC_E_pos := by norm_num
  hC_S_pos := by norm_num
  hG_env_pos := by norm_num
  hM_unpinched_nn := by norm_num
  hC_ov_nn := le_rfl
  hr_act_pos := by norm_num
  hγ_target_pos := by norm_num
  hγ_target_lt1 := by norm_num
  hγ_warm_nn := by norm_num
  hr_loc_nn θ _ := add_nonneg (by norm_num) (norm_nonneg _)
  hr_loc_step θ B hball := by
    have hstep_eq :
        vanillaParamsToEuclid (vanillaCESGDStep witnessSetting B θ) =
          vanillaParamsToEuclid θ -
            witnessSetting.opt.η •
              vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hg_bd := (witness_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
    rw [hstep_eq, sub_right_comm]
    have htri :
        ‖(vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0) -
          witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤
        ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ +
          witnessSetting.opt.η * 10 := by
      calc ‖(vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0) - _‖
          ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ +
              ‖witnessSetting.opt.η •
                vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ :=
            norm_sub_le _ _
        _ ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ +
              witnessSetting.opt.η * 10 := by
            rw [norm_smul, Real.norm_eq_abs,
              abs_of_pos (by dsimp [witnessSetting, witnessOpt]; norm_num)]
            exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hg_bd (by norm_num))
    exact (add_le_add le_rfl htri).trans_eq (by ring)
  hlam_loc_ub θ _ := by change _ ≤ 1 * _ ^ (2 * 1); ring_nf; exact le_rfl
  hE0_loc_ub θ _ := by change _ ≤ 1 * _ ^ (6 * 1); ring_nf; exact le_rfl
  hS_loc_ub θ _ := by change _ ≤ 1 * _ ^ (2 * 1); ring_nf; exact le_rfl
  w_unit := fun j θ => vanillaFirstLayerUnitWeight witnessSetting j θ
  b_coh := EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hb_coh_pos := by
    rw [witness_single_norm, abs_one]
    exact zero_lt_one
  a_gain_loc := fun j θ B => -(vanillaFirstLayerUnitGrad witnessSetting j B θ 0)
  ξ_loc := fun _ _ _ => 0
  hw_unit_step j θ B _ := by
    rw [vanillaFirstLayerUnitWeight_step_eq]
    ext c
    have hc : c = (0 : Fin 1) := @Subsingleton.elim (Fin 1) _ c 0
    subst hc
    simp only [PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, add_zero]
    rw [witness_single_apply_ofLp]
    ring
  a_of := fun _ _ _ _ => 1 / 2
  E₀ := fun _ _ => (10 : ℝ) ^ 25
  lam_w := fun _ => 1
  D_max := fun _ => 10 * witnessSetting.opt.η
  Δ_res := fun _ => 0
  C_T := fun _ => 0
  G_w := fun _ => 0
  hlam_w_pos _ := by norm_num
  hD_max_pos _ := by dsimp [witnessSetting, witnessOpt]; norm_num
  ActiveHolonomyPair := fun _ B₁ B₂ => B₁ ≠ B₂
  InSubEoSRegion := fun _ θ =>
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10
  ha_cc _ _ _ _ := by
    dsimp [Paper.Ch1.IsCCAlloc]
    rw [Fin.sum_univ_two]
    norm_num
  hhol_norm s θ B₁ B₂ _ _ := by
    have hτ : Paper.Ch1.cancellationTension (fun _ : Fin 2 => (1 / 2 : ℝ)) = 1 / 2 := by
      dsimp [Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
      rw [Fin.sum_univ_two]
      norm_num
    rw [Fin.sum_univ_one, hτ]
    have hzero :
        witnessSetting.opt.η ^ 4 * (1 / 2 : ℝ) ^ 2 * (1 / 2 - 1 / ((2 : ℕ) : ℝ)) *
          ((10 : ℝ) ^ 25) = 0 := by norm_num
    rw [hzero]
    exact sq_nonneg _
  u_hol_of := fun _ _ _ => EuclideanSpace.single (0 : Fin 1) ((10 : ℝ) ^ 12 * Real.sqrt 10)
  comm_perp_of := fun _ _ _ _ _ _ => 0
  err_taylor_of := fun _ _ _ _ _ _ => 0
  hsubEoS_disp s θ B hsub := by
    have hg_bd := (witness_ball_bounds θ (hsub.trans (by norm_num))).hgnorm B
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right hg_bd (by dsimp [witnessSetting, witnessOpt]; norm_num)
  hsubEoS_seg_lip s θ B₁ B₂ hsub := by
    let θ' := euclidToVanillaParams
      (vanillaParamsToEuclid θ -
        witnessSetting.opt.η •
          vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ))
    have hθ'_eq : vanillaParamsToEuclid θ' =
        vanillaParamsToEuclid θ -
          witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hθ'_step : θ' = vanillaCESGDStep witnessSetting B₂ θ := by ext i; rfl
    have hball' : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 5 := by
      rw [hθ'_step]
      exact witness_step_stays_in_larger_ball θ B₂ hsub
    have hlip := witness_grad_diff_lip θ θ' B₁ (hsub.trans (by norm_num)) hball'
    rw [hθ'_eq] at hlip
    have hcoef : (1000 : ℝ) ≤ 2 / witnessSetting.opt.η := by
      dsimp [witnessSetting, witnessOpt]; norm_num
    calc ‖vanillaEuclidMiniBatchCEGrad witnessSetting B₁
            (vanillaParamsToEuclid θ -
              witnessSetting.opt.η •
                vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)) -
            vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)‖
        ≤ 1000 *
            ‖(vanillaParamsToEuclid θ -
                witnessSetting.opt.η •
                  vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)) -
              vanillaParamsToEuclid θ‖ := hlip
      _ = 1000 * ‖witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)‖ := by
          congr 1
          rw [sub_sub_cancel_left, norm_neg]
      _ ≤ (2 / witnessSetting.opt.η) *
            ‖witnessSetting.opt.η •
              vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ)‖ :=
          mul_le_mul_of_nonneg_right hcoef (norm_nonneg _)
  hsubEoS_dyn_eos _ _ _ _ := by
    have hτ : Paper.Ch1.cancellationTension (fun _ : Fin 2 => (1 / 2 : ℝ)) = 1 / 2 := by
      dsimp [Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
      rw [Fin.sum_univ_two]
      norm_num
    rw [hτ]
    dsimp [witnessSetting, witnessOpt]
    norm_num
  hsubEoS_taylor s θ B₁ B₂ r _ _ := by
    have hτ : Paper.Ch1.cancellationTension (fun _ : Fin 2 => (1 / 2 : ℝ)) = 1 / 2 := by
      dsimp [Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
      rw [Fin.sum_univ_two]
      norm_num
    have hnorm_u :
        ‖EuclideanSpace.single (0 : Fin 1) ((10 : ℝ) ^ 12 * Real.sqrt 10)‖ =
          Real.sqrt ((10 : ℝ) ^ 25) := by
      rw [witness_single_norm, abs_of_nonneg (by positivity)]
      have hsq : ((10 : ℝ) ^ 12 * Real.sqrt 10) ^ 2 = (10 : ℝ) ^ 25 := by
        rw [mul_pow, ← pow_mul, Real.sq_sqrt (by norm_num)]
        ring
      rw [← hsq, Real.sqrt_sq (by positivity)]
    refine ⟨hnorm_u, ?_, ?_, ?_, ?_⟩
    · simp only [norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
        Finset.sum_const_zero]
      exact sq_nonneg _
    · intro j
      have h_eq :
          (fun _ : Fin 2 =>
              (witnessSetting.opt.η ^ 2 *
                Paper.Ch1.cancellationTension (fun _ : Fin 2 => (1 / 2 : ℝ)) * (1 / 2 : ℝ)) •
                EuclideanSpace.single (0 : Fin 1) ((10 : ℝ) ^ 12 * Real.sqrt 10)) j -
            (1 / ((2 : ℕ) : ℝ)) • ∑ i : Fin 2,
              (witnessSetting.opt.η ^ 2 *
                Paper.Ch1.cancellationTension (fun _ : Fin 2 => (1 / 2 : ℝ)) * (1 / 2 : ℝ)) •
                EuclideanSpace.single (0 : Fin 1) ((10 : ℝ) ^ 12 * Real.sqrt 10) = 0 := by
        rw [Fin.sum_univ_two]
        module
      rw [h_eq, add_zero]
    · simp only [norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
        Finset.sum_const_zero, Real.sqrt_zero, hτ]
      norm_num
    · dsimp only
      norm_num
  R_x := 2
  hR_x_nn := by norm_num
  hX_bd u := by
    have hnorm : ‖vanillaDatasetInputEuclid witnessSetting u‖ = |witnessX u 0| := by
      have hsq : ‖vanillaDatasetInputEuclid witnessSetting u‖ ^ 2 = (witnessX u 0) ^ 2 := by
        rw [witnessEuclid_norm_sq]
        change ∑ i : Fin 1, (vanillaDatasetInputEuclid witnessSetting u).ofLp i ^ 2 = (witnessX u 0) ^ 2
        rw [Fin.sum_univ_one]
        rfl
      have h2 := congrArg Real.sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
      exact h2
    rw [hnorm]
    fin_cases u <;> dsimp [witnessX] <;> norm_num
  w_bar := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  u_coarse := fun _ => (0 : VanillaOutputEuclid witnessSetting)
  v₀ := fun _ => (0 : VanillaOutputEuclid witnessSetting)
  Δv := fun _ => (0 : VanillaOutputEuclid witnessSetting)
  horth_split _ := inner_zero_left _
  r_split := fun _ => 1 / 10
  G_Δ := fun _ => 10
  g_self := fun _ => 1 / 125
  M_buf := fun _ => 1
  κ_pre := fun _ => 0
  hr_split_nn _ := by norm_num
  hG_Δ_nn _ := by norm_num
  hg_self_pos _ := by norm_num
  hM_buf_le _ := by norm_num
  hκ_pre_nn _ := le_rfl
  Δw_of := fun _ θ => vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ
  g_Δw_of := fun _ θ B =>
    (1 / 2 : ℝ) •
      (vanillaFirstLayerUnitGrad witnessSetting 0 B θ -
        vanillaFirstLayerUnitGrad witnessSetting 1 B θ)
  m_self_of := fun _ θ => (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2
  hΔw_step_loc _ θ B _ _ := vanillaFirstLayerPairHalfDiff_step_eq witnessSetting 0 1 B θ
  hΔw_bd_loc s θ htube := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte] at htube
    have hsym : ∀ v ∈ witnessU0, ∀ c : Fin (witnessSetting.model.widths 0),
        (euclidToVanillaParams v 0).W 0 c = (euclidToVanillaParams v 0).W 1 c := fun v hv c => by
      fin_cases c
      exact hv.1
    have hsq := vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl witnessSetting witnessU0 0 1 hsym θ
    have htube' : ‖vanillaParamsToEuclid θ -
        (witnessU0.starProjection (vanillaParamsToEuclid θ) :
          VanillaParamSpace witnessSetting.model)‖ ≤ 1 / 10 := htube
    have h1 : 2 * ‖vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ‖ ^ 2 ≤ (1 / 10 : ℝ) ^ 2 :=
      hsq.trans (pow_le_pow_left₀ (norm_nonneg _) htube' 2)
    have h2 : ‖vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ‖ ^ 2 ≤ (1 / 10 : ℝ) ^ 2 := by
      nlinarith [sq_nonneg ‖vanillaFirstLayerPairHalfDiff witnessSetting 0 1 θ‖]
    exact le_of_sq_le_sq h2 (by norm_num)
  hg_Δw_bd_loc _ θ B hball _ := by
    have hp := witness_ball_bounds θ (hball.trans (by norm_num))
    have hq_bd := hp.hq_bd (B 0)
    have hd_bd := hp.hd_bd
    have hcoord0 :
        ∀ j : Fin 2, vanillaFirstLayerUnitGrad witnessSetting j B θ 0 =
          -(witnessQ θ (B 0)) * witnessReadoutDiff θ j * witnessX (B 0) 0 := by
      intro j
      change (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 = _
      rw [witness_mb_0W B θ j]
      exact hp.hg0_W (B 0) j
    have hnorm :
        ‖(1 / 2 : ℝ) •
          (vanillaFirstLayerUnitGrad witnessSetting 0 B θ -
            vanillaFirstLayerUnitGrad witnessSetting 1 B θ)‖ =
          |(1 / 2 : ℝ) *
            (vanillaFirstLayerUnitGrad witnessSetting 0 B θ 0 -
              vanillaFirstLayerUnitGrad witnessSetting 1 B θ 0)| := by
      have hsq :
          ‖(1 / 2 : ℝ) •
            (vanillaFirstLayerUnitGrad witnessSetting 0 B θ -
              vanillaFirstLayerUnitGrad witnessSetting 1 B θ)‖ ^ 2 =
          ((1 / 2 : ℝ) *
            (vanillaFirstLayerUnitGrad witnessSetting 0 B θ 0 -
              vanillaFirstLayerUnitGrad witnessSetting 1 B θ 0)) ^ 2 := by
        rw [witnessEuclid_norm_sq]
        change ∑ i : Fin 1,
            ((1 / 2 : ℝ) •
              (vanillaFirstLayerUnitGrad witnessSetting 0 B θ -
                vanillaFirstLayerUnitGrad witnessSetting 1 B θ)).ofLp i ^ 2 = _
        rw [Fin.sum_univ_one]
        rfl
      have h2 := congrArg Real.sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
      exact h2
    rw [hnorm, hcoord0 0, hcoord0 1]
    set uB := B 0
    have hx_le : |witnessX uB 0| ≤ 2 := by
      rcases witness_fin2_cases (B 0) with hB | hB <;> dsimp [uB] <;> rw [hB] <;>
        dsimp [witnessX] <;> rw [abs_le] <;> norm_num
    have hq_le : |witnessQ θ uB| ≤ 1 :=
      abs_le.mpr ⟨by linarith [hq_bd.1], hq_bd.2⟩
    have hq_neg_le : |-(witnessQ θ uB)| ≤ 1 := by rwa [abs_neg]
    have hd0_le : |witnessReadoutDiff θ 0| ≤ 2 :=
      abs_le.mpr ⟨by linarith [(hd_bd 0).1], by linarith [(hd_bd 0).2]⟩
    have hd1_le : |witnessReadoutDiff θ 1| ≤ 2 :=
      abs_le.mpr ⟨by linarith [(hd_bd 1).1], by linarith [(hd_bd 1).2]⟩
    have hterm0 : |-(witnessQ θ uB) * witnessReadoutDiff θ 0 * witnessX uB 0| ≤ 4 := by
      have hqd := witness_abs_mul_le hq_neg_le hd0_le (by norm_num)
      exact (witness_abs_mul_le hqd hx_le (by norm_num)).trans_eq (by norm_num)
    have hterm1 : |-(witnessQ θ uB) * witnessReadoutDiff θ 1 * witnessX uB 0| ≤ 4 := by
      have hqd := witness_abs_mul_le hq_neg_le hd1_le (by norm_num)
      exact (witness_abs_mul_le hqd hx_le (by norm_num)).trans_eq (by norm_num)
    calc |(1 / 2 : ℝ) *
          (-(witnessQ θ uB) * witnessReadoutDiff θ 0 * witnessX uB 0 -
            -(witnessQ θ uB) * witnessReadoutDiff θ 1 * witnessX uB 0)|
        = (1 / 2 : ℝ) *
            |-(witnessQ θ uB) * witnessReadoutDiff θ 0 * witnessX uB 0 -
              -(witnessQ θ uB) * witnessReadoutDiff θ 1 * witnessX uB 0| := by
          rw [abs_mul, abs_of_pos (by norm_num)]
      _ ≤ (1 / 2 : ℝ) *
            (|-(witnessQ θ uB) * witnessReadoutDiff θ 0 * witnessX uB 0| +
              |-(witnessQ θ uB) * witnessReadoutDiff θ 1 * witnessX uB 0|) :=
          mul_le_mul_of_nonneg_left (abs_sub _ _) (by norm_num)
      _ ≤ (1 / 2 : ℝ) * (4 + 4) := mul_le_mul_of_nonneg_left (add_le_add hterm0 hterm1) (by norm_num)
      _ ≤ 10 := by norm_num
  hm_self_step_loc s θ B hball _ _ := by
    have h0 := witness_step_margin_lower_bound θ B hball 0
    have h1 := witness_step_margin_lower_bound θ B hball 1
    have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
    have hsimp_pert : ∀ (dw x : VanillaInputEuclid witnessSetting),
        symmetricSplitCoarsePerturb .relu
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting) dw x = 0 := fun _ _ => by
      dsimp [symmetricSplitCoarsePerturb]; exact inner_zero_left _
    simp only [hsimp_pert, Finset.sum_const_zero, zero_div, add_zero]
    have hce := Paper.Ch5Bridge5C.ceProb_pos
      ((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2)
    have hη_pos : 0 < witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    have hstep_avg :
        (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2 +
          witnessSetting.opt.η * (1 / 125 : ℝ) ≤
        (witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
          witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1) / 2 := by
      have h2q : (1 / 125 : ℝ) ≤ 2 * witnessQ θ (B 0) := by linarith [hq.1]
      have hm2 : witnessSetting.opt.η * (1 / 125 : ℝ) ≤
          2 * witnessSetting.opt.η * witnessQ θ (B 0) :=
        (mul_le_mul_of_nonneg_left h2q hη_pos.le).trans_eq (by ring)
      have hsum :
          (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) +
            2 * (witnessSetting.opt.η * (1 / 125 : ℝ)) ≤
          witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
            witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1 :=
        calc (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) +
              2 * (witnessSetting.opt.η * (1 / 125 : ℝ))
            ≤ (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) +
                2 * (2 * witnessSetting.opt.η * witnessQ θ (B 0)) :=
              add_le_add le_rfl (mul_le_mul_of_nonneg_left hm2 (by norm_num))
          _ = (witnessTrueMargin θ 0 + 2 * witnessSetting.opt.η * witnessQ θ (B 0)) +
                (witnessTrueMargin θ 1 + 2 * witnessSetting.opt.η * witnessQ θ (B 0)) := by ring
          _ ≤ witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
                witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1 := add_le_add h0 h1
      calc (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2 +
            witnessSetting.opt.η * (1 / 125 : ℝ)
          = ((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) +
              2 * (witnessSetting.opt.η * (1 / 125 : ℝ))) / 2 := by ring
        _ ≤ _ := div_le_div_of_nonneg_right hsum (by norm_num)
    have hce_bound :
        witnessSetting.opt.η * ((1 / 125 : ℝ) *
          (1 - Paper.Ch5Bridge5C.ceProb ((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2))) ≤
          witnessSetting.opt.η * (1 / 125 : ℝ) := by
      have h1m : 1 - Paper.Ch5Bridge5C.ceProb
          ((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2) ≤ 1 := by linarith
      nlinarith
    linarith
  hm_pre_step_loc _ θ B hball _ := by
    have hsimp_pert : ∀ (dw x : VanillaInputEuclid witnessSetting),
        symmetricSplitCoarsePerturb .relu
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting) dw x = 0 := fun _ _ => by
      dsimp [symmetricSplitCoarsePerturb]; exact inner_zero_left _
    simp only [hsimp_pert, Finset.sum_const_zero, zero_div, add_zero, mul_zero, sub_zero]
    have h0 := witness_step_margin_lower_bound θ B hball 0
    have h1 := witness_step_margin_lower_bound θ B hball 1
    have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    have hnn : 0 ≤ 2 * witnessSetting.opt.η * witnessQ θ (B 0) := by
      have := hq.1; positivity
    linarith
  hm_obs_ub _ θ hball _ := by
    have hsimp_pert : ∀ (dw x : VanillaInputEuclid witnessSetting),
        symmetricSplitCoarsePerturb .relu
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting) dw x = 0 := fun _ _ => by
      dsimp [symmetricSplitCoarsePerturb]; exact inner_zero_left _
    simp only [hsimp_pert, Finset.sum_const_zero, zero_div, add_zero]
    have hp := witness_ball_bounds θ (hball.trans (by norm_num))
    rw [hp.htrue_eq 0, hp.htrue_eq 1]
    linarith [hp.hM_lt5 0, hp.hM_lt5 1]
  C_dir := 1
  hC_dir_pos := by norm_num
  u_dir := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hu_dir_bd _ := by
    rw [witness_single_norm, abs_one]
  G_stage := fun _ => 2
  hG_stage_pos _ := by norm_num
  g_pool := fun _ θ u => EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ u)
  hg_pool_bd _ θ u hball _ := by
    have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd u
    rw [witness_single_norm, abs_of_nonneg (by linarith [hq.1])]
    linarith [hq.2]
  hm_dir_step_loc _ θ B hball _ _ := by
    have hsimp_pert : ∀ (dw x : VanillaInputEuclid witnessSetting),
        symmetricSplitCoarsePerturb .relu
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting) dw x = 0 := fun _ _ => by
      dsimp [symmetricSplitCoarsePerturb]; exact inner_zero_left _
    simp only [hsimp_pert, Finset.sum_const_zero, zero_div, add_zero]
    rw [Fin.sum_univ_one]
    have hinner :
        inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          ((1 / ((1 : ℕ) : ℝ)) •
            EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ (B 0))) =
          2 * witnessQ θ (B 0) := by
      rw [Nat.cast_one, div_one, one_smul, PiLp.inner_apply, Fin.sum_univ_one]
      rw [witness_single_apply_ofLp, witness_single_apply_ofLp]
      change (2 * witnessQ θ (B 0)) * 1 = 2 * witnessQ θ (B 0)
      ring
    rw [hinner]
    have h0 := witness_step_margin_lower_bound θ B hball 0
    have h1 := witness_step_margin_lower_bound θ B hball 1
    calc (witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2 +
          witnessSetting.opt.η * (2 * witnessQ θ (B 0))
        = ((witnessTrueMargin θ 0 + 2 * witnessSetting.opt.η * witnessQ θ (B 0)) +
            (witnessTrueMargin θ 1 + 2 * witnessSetting.opt.η * witnessQ θ (B 0))) / 2 := by ring
      _ ≤ (witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 0 +
            witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) 1) / 2 :=
          div_le_div_of_nonneg_right (add_le_add h0 h1) (by norm_num)
  L_trans := fun _ => 0
  hL_trans_nn _ := le_rfl
  s_pos_of := fun _ θ => (θ 1).W 0 0
  hs_surv_loc _ θ B hball _ := by
    have hp := witness_ball_bounds θ (hball.trans (by norm_num))
    have hq := hp.hq_bd (B 0)
    have hz := hp.hz0_bd 0 (B 0)
    have hg10 : (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 0 =
        -(witnessQ θ (B 0)) * witnessZ0 θ 0 (B 0) := by
      rw [witness_mb_1W B θ 0 0]
      exact hp.hg1_W0 (B 0) 0
    have hstep : (vanillaCESGDStep witnessSetting B θ 1).W 0 0 =
        (θ 1).W 0 0 + witnessSetting.opt.η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      change (θ 1).W 0 0 - witnessSetting.opt.η *
        (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 0 = _
      rw [hg10]; ring
    rw [mul_zero, sub_zero, one_mul, hstep]
    have hnn : 0 ≤ witnessSetting.opt.η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
      have := hq.1; have := hz.1; positivity
    linarith
  m_noisy_of := fun θ => -((witnessTrueMargin θ 0 + witnessTrueMargin θ 1) / 2)
  v_M_of := fun θ c => if c = 0 then vanillaParamsToEuclid θ else 0
  L_M := 1
  hL_M_nn := by norm_num
  hv_M_lip m θ j _ := by
    fin_cases j
    · change ‖(if (0 : Fin 2) = 0 then vanillaParamsToEuclid θ else 0) -
        ((if m = 0 then witnessU0 else ⊤).starProjection
          (if (0 : Fin 2) = 0 then vanillaParamsToEuclid θ else 0) :
          VanillaParamSpace witnessSetting.model)‖ ≤ 1 * _
      simp only [↓reduceIte, one_mul]
      exact le_rfl
    · change ‖(if (1 : Fin 2) = 0 then vanillaParamsToEuclid θ else 0) -
        ((if m = 0 then witnessU0 else ⊤).starProjection
          (if (1 : Fin 2) = 0 then vanillaParamsToEuclid θ else 0) :
          VanillaParamSpace witnessSetting.model)‖ ≤ _
      simp only [Fin.reduceEq, ↓reduceIte, map_zero, sub_self, norm_zero]
      exact mul_nonneg (by norm_num) (norm_nonneg _)

/-- Concrete Standing Assumption (A1): `0 < η = 10⁻¹⁰ < η_cat = 1`. -/
def nonvacuousWitnessA1 : StandingAssumption1_StepSize witnessSetting nonvacuousWitnessArch where
  η_cat := 1
  hη_pos := by dsimp [witnessSetting, witnessOpt]; norm_num
  hη_lt_cat := by dsimp [witnessSetting, witnessOpt]; norm_num
  hcat_subEoS _ := by dsimp [nonvacuousWitnessArch]; norm_num
  hcat_trans _ := by dsimp [nonvacuousWitnessArch]; norm_num
  hM_buf_pos _ := by dsimp [nonvacuousWitnessArch]; norm_num
  hcat_buf s := by
    have hk : nonvacuousWitnessArch.concreteKappaRet s = 0 := by
      dsimp [VanillaStageArchitecture.concreteKappaRet, nonvacuousWitnessArch,
        Paper.Ch5Bridge5C.concreteCrossStageKappaRet]
      rw [inner_zero_left, abs_zero]
      ring
    rw [hk, mul_zero]
    dsimp [nonvacuousWitnessArch]
    norm_num

/-- Concrete Standing Assumption (A2): distinct mini-batches `b₁ 0 ≠ b₂ 0` and holonomy ceiling `E_min = 10^25`. -/
def nonvacuousWitnessA2 :
    StandingAssumption2_DistinctMiniBatch witnessSetting nonvacuousWitnessArch where
  E_min := fun _ => (10 : ℝ) ^ 25
  hE_min_pos _ := by positivity
  hE_min_le _ _ := by dsimp [nonvacuousWitnessArch]; exact le_rfl
  b₁ := fun _ _ => 0
  b₂ := fun _ _ => 1
  hb_distinct _ h := by
    have h0 := congrFun h 0
    exact absurd h0 (by decide)
  hb_active _ h := by
    have h0 := congrFun h 0
    exact absurd h0 (by decide)
  hhol_dom _ := by
    dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]
    norm_num

/-- Concrete Standing Assumption (A3): small asymmetric full-rank initialization `witnessTheta0`. -/
def nonvacuousWitnessA3 :
    StandingAssumption3_SmallFullRankInit witnessSetting nonvacuousWitnessArch witnessTheta0 where
  r_EoS := Real.sqrt (2 / witnessSetting.opt.η)
  hr0_lt_EoS := by
    change 3 / 1000000 + ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖ <
      Real.sqrt (2 / witnessSetting.opt.η)
    rw [sub_self, norm_zero, add_zero]
    refine Real.lt_sqrt_of_sq_lt ?_
    dsimp [witnessSetting, witnessOpt]
    norm_num
  hr0_le_max := by
    change 3 / 1000000 + ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖ ≤
      3 / 1000000
    rw [sub_self, norm_zero, add_zero]
  hEoS_wall := by
    change 1 * (Real.sqrt (2 / witnessSetting.opt.η)) ^ (2 * 1) = 2 / witnessSetting.opt.η
    rw [mul_one, one_mul, Real.sq_sqrt]
    dsimp [witnessSetting, witnessOpt]; norm_num
  hθ0_ball_init := by
    change ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖ ≤ 0
    rw [sub_self, norm_zero]
  hθ0_tube := by
    dsimp [nonvacuousWitnessArch]
    exact witness_theta0_orthCompl_le.trans (by norm_num)
  hθ0_tube_all s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    change ‖Paper.Ch5Bridge5B.orthComplProj
      (if (0 : Fin 1).castSucc = 0 then witnessU0 else ⊤) (vanillaParamsToEuclid witnessTheta0)‖ ≤
      1 / 100000
    simp only [Fin.castSucc_zero, ↓reduceIte]
    exact witness_theta0_orthCompl_le
  hθ0_subEoS _ := by
    change ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10
    rw [sub_self, norm_zero]
    norm_num
  hlam0_pos := by
    change 0 < (3 / 1000000 + ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖) ^ 2
    rw [sub_self, norm_zero, add_zero]
    norm_num
  hE0_init_pos := by
    change 0 < (3 / 1000000 + ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖) ^ 6
    rw [sub_self, norm_zero, add_zero]
    norm_num
  hsmall_eos := by
    change witnessSetting.opt.η *
        (1 * (3 / 1000000 + ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖) ^ (2 * 1)) *
        (1 + 1 / ((2 : ℕ) : ℝ)) < 2
    rw [sub_self, norm_zero, add_zero]
    dsimp [witnessSetting, witnessOpt]
    norm_num
  hsmall_hol := by
    change witnessSetting.opt.η ^ 4 *
        (1 * (3 / 1000000 + ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖) ^ (6 * 1)) *
        (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3 < 4 * (1 / 10 : ℝ) ^ 2
    rw [sub_self, norm_zero, add_zero]
    dsimp [witnessSetting, witnessOpt]
    norm_num
  hw0_bd j := by
    have hnorm :
        ‖vanillaFirstLayerUnitWeight witnessSetting j witnessTheta0‖ = |(witnessTheta0 0).W j 0| := by
      have hsq :
          ‖vanillaFirstLayerUnitWeight witnessSetting j witnessTheta0‖ ^ 2 =
            ((witnessTheta0 0).W j 0) ^ 2 := by
        rw [witnessEuclid_norm_sq]
        change ∑ i : Fin 1, (vanillaFirstLayerUnitWeight witnessSetting j witnessTheta0).ofLp i ^ 2 = _
        rw [Fin.sum_univ_one]
        rfl
      have h2 := congrArg Real.sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
      exact h2
    dsimp [nonvacuousWitnessArch]
    rw [hnorm]
    change _ ≤ 3 / 1000000 + ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessTheta0‖
    rw [sub_self, norm_zero, add_zero]
    have hjlt : j.val < 2 := j.isLt
    change |if (⟨j.val, hjlt⟩ : Fin 2) = 0 then (3 / 1000000 : ℝ) else 1 / 1000000| ≤ 3 / 1000000
    split_ifs <;> norm_num
  δ_init := fun _ => 1
  hδ_init_pos _ := by norm_num
  hseed0 _ := by
    change 1 ≤ (witnessTheta0 1).W 0 0
    dsimp [witnessTheta0]
    norm_num
  hm_stage0 _ := by
    dsimp [VanillaStageArchitecture.stageMarginObs, nonvacuousWitnessArch]
    have hpert : ∀ dw x : VanillaInputEuclid witnessSetting,
        symmetricSplitCoarsePerturb .relu
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting) dw x = 0 := fun _ _ => by
      dsimp [symmetricSplitCoarsePerturb]; exact inner_zero_left _
    simp only [hpert, Finset.sum_const_zero, zero_div, add_zero]
    have hp := witness_ball_bounds witnessTheta0 (by rw [sub_self, norm_zero]; norm_num)
    rw [hp.htrue_eq 0, hp.htrue_eq 1]
    dsimp [witnessMargin, witnessReadoutDiff, witnessZ0, witnessTheta0, witnessX]
    norm_num
  hm_noisy0 := by
    dsimp [nonvacuousWitnessArch]
    have hp := witness_ball_bounds witnessTheta0 (by rw [sub_self, norm_zero]; norm_num)
    rw [hp.htrue_eq 0, hp.htrue_eq 1]
    dsimp [witnessMargin, witnessReadoutDiff, witnessZ0, witnessTheta0, witnessX]
    norm_num

/-- Concrete Standing Assumption (A4): 2-vertex complete graph `W = [[0,1],[1,0]]` with spectral
gap `lam_in = 4`, genuine backprop SNR `β_s = 1/125`, stage budget `N_stage 0 = 30000000`,
and stochastic `1/2` noisy dilution with `δ_noisy = 1/4`. -/
def nonvacuousWitnessA4 :
    StandingAssumption4_DataLaplacian witnessSetting nonvacuousWitnessArch where
  W_graph := Matrix.of ![![0, 1], ![1, 0]]
  hW_sym := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp
  hW_nn i j := by
    fin_cases i <;> fin_cases j <;> norm_num
  lam_in := 4
  hlam_in_pos := by norm_num
  hpoincare_gap v hv := by
    have hv01 : v 0 + v 1 = 0 := by
      dsimp [Paper.Shared.expect, uniformPoolProb] at hv
      rw [Fin.sum_univ_two] at hv
      linarith
    have hv1 : v 1 = -v 0 := by linarith
    have hnorm : Paper.Ch4.l2NormSq (uniformPoolProb 2) v = (v 0) ^ 2 := by
      simp only [Paper.Ch4.l2NormSq, Paper.Ch4.l2Inner, uniformPoolProb, Fin.sum_univ_two]
      rw [hv1]
      ring
    have hinner :
        Paper.Ch4.l2Inner (uniformPoolProb 2) v
          (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb 2) (Matrix.of ![![0, 1], ![1, 0]]) v) =
          4 * (v 0) ^ 2 := by
      simp only [Paper.Ch4.l2Inner, Paper.Ch4.reversibleLaplacianLin, uniformPoolProb,
        LinearMap.coe_mk, AddHom.coe_mk, Fin.sum_univ_two, Matrix.of_apply,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [hv1]
      ring
    rw [hnorm, hinner]
  M_frob_sq := fun _ => 1 / 25000000
  hM_frob_nn _ := by norm_num
  hdirichlet_frob s θ hact := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      nonvacuousWitnessArch] at hact
    have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 := hact.1
    have hd_abs : ∀ j : Fin 2, |witnessReadoutDiff θ j| ≤ 6 / 5 := fun j => by
      have hw0 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (0, j)⟩)
      have hw1 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (1, j)⟩)
      change -(1 / 10) ≤ (θ 1).W 0 j - (witnessTheta0 1).W 0 j ∧
        (θ 1).W 0 j - (witnessTheta0 1).W 0 j ≤ 1 / 10 at hw0
      change -(1 / 10) ≤ (θ 1).W 1 j - (witnessTheta0 1).W 1 j ∧
        (θ 1).W 1 j - (witnessTheta0 1).W 1 j ≤ 1 / 10 at hw1
      dsimp [witnessTheta0] at hw0 hw1
      norm_num at hw0 hw1
      dsimp [witnessReadoutDiff]
      rw [abs_le]; constructor <;> linarith
    have hw0_abs10 : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 5 := fun j => by
      have hw := abs_le.mp (witnessParam_coord_abs_le hball ⟨0, Sum.inl (j, 0)⟩)
      change -(1 / 10) ≤ (θ 0).W j 0 - (witnessTheta0 0).W j 0 ∧
        (θ 0).W j 0 - (witnessTheta0 0).W j 0 ≤ 1 / 10 at hw
      rcases witness_fin2_cases j with rfl | rfl <;>
      · dsimp [witnessTheta0] at hw
        norm_num at hw
        rw [abs_le]; constructor <;> linarith
    have hM_diff : |witnessMargin θ 0 - witnessMargin θ 1| ≤ 1 / 20000 := by
      have h0 := abs_le.mp (hd_abs 0)
      have h1 := abs_le.mp (hd_abs 1)
      have hw0 := abs_le.mp (hw0_abs10 0)
      have hw1 := abs_le.mp (hw0_abs10 1)
      have heq :
          witnessMargin θ 0 - witnessMargin θ 1 =
            -(witnessReadoutDiff θ 0 * (θ 0).W 0 0 + witnessReadoutDiff θ 1 * (θ 0).W 1 0) /
              10000 := by
        dsimp [witnessMargin, witnessZ0, witnessX]
        norm_num
        ring
      rw [heq, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 10000), div_le_iff₀ (by norm_num)]
      have hcomb :
          |-(witnessReadoutDiff θ 0 * (θ 0).W 0 0 + witnessReadoutDiff θ 1 * (θ 0).W 1 0)| ≤
            1 / 2 := by
        rw [abs_neg]
        calc |witnessReadoutDiff θ 0 * (θ 0).W 0 0 + witnessReadoutDiff θ 1 * (θ 0).W 1 0|
            ≤ |witnessReadoutDiff θ 0 * (θ 0).W 0 0| + |witnessReadoutDiff θ 1 * (θ 0).W 1 0| :=
              abs_add_le _ _
          _ = |witnessReadoutDiff θ 0| * |(θ 0).W 0 0| + |witnessReadoutDiff θ 1| * |(θ 0).W 1 0| := by
              rw [abs_mul, abs_mul]
          _ ≤ (6 / 5) * (1 / 5) + (6 / 5) * (1 / 5) :=
              add_le_add
                (mul_le_mul (abs_le.mpr h0) (abs_le.mpr hw0) (abs_nonneg _) (by norm_num))
                (mul_le_mul (abs_le.mpr h1) (abs_le.mpr hw1) (abs_nonneg _) (by norm_num))
          _ ≤ 1 / 2 := by norm_num
      linarith
    have hq_diff : |witnessQ θ 0 - witnessQ θ 1| ≤ 1 / 20000 :=
      (witness_logistic_lipschitz (witnessMargin θ 0) (witnessMargin θ 1)).trans hM_diff
    dsimp [Paper.Ch4.weightedVecDirichlet, nonvacuousWitnessArch]
    rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, zero_mul, add_zero, zero_add, one_mul]
    change (1 / 2 : ℝ) *
        (‖EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0) -
            EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1)‖ ^ 2 +
          ‖EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1) -
            EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0)‖ ^ 2) ≤ 1 / 25000000
    have hnorm_sq :
        ‖EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0) -
          EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1)‖ ^ 2 =
          4 * (witnessQ θ 0 - witnessQ θ 1) ^ 2 := by
      rw [witnessEuclid_norm_sq, Fin.sum_univ_one]
      simp only [PiLp.sub_apply, witness_single_apply_ofLp]
      ring
    have hnorm_sq_sym :
        ‖EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1) -
          EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0)‖ ^ 2 =
          4 * (witnessQ θ 0 - witnessQ θ 1) ^ 2 := by
      rw [norm_sub_rev]
      exact hnorm_sq
    rw [hnorm_sq, hnorm_sq_sym]
    have hsq : (witnessQ θ 0 - witnessQ θ 1) ^ 2 ≤ (1 / 20000 : ℝ) ^ 2 := by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hq_diff 2
    linarith
  a_min := 1 / 400
  ξ_bar := 0
  ha_min_pos := by norm_num
  hξ_bar_nn := le_rfl
  hphase0_snr := by
    have hnorm : ‖nonvacuousWitnessArch.b_coh‖ = 1 := by
      dsimp [nonvacuousWitnessArch]
      rw [witness_single_norm, abs_one]
    rw [hnorm]
    dsimp [nonvacuousWitnessArch]
    norm_num
  ha_gain_lb j θ B hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, nonvacuousWitnessArch] at hball
    have hp := witness_ball_bounds θ (hball.trans (by norm_num))
    have hd_lb : 4 / 5 ≤ witnessReadoutDiff θ j := by
      have hw0 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (0, j)⟩)
      have hw1 := abs_le.mp (witnessParam_coord_abs_le hball ⟨1, Sum.inl (1, j)⟩)
      change -(1 / 10) ≤ (θ 1).W 0 j - (1 : ℝ) ∧ (θ 1).W 0 j - (1 : ℝ) ≤ 1 / 10 at hw0
      change -(1 / 10) ≤ (θ 1).W 1 j - (0 : ℝ) ∧ (θ 1).W 1 j - (0 : ℝ) ≤ 1 / 10 at hw1
      dsimp [witnessReadoutDiff]
      linarith
    have hq_lb : 1 / 250 ≤ witnessQ θ (B 0) := (hp.hq_bd (B 0)).1
    set uB := B 0
    have hx_lb : 1 ≤ witnessX uB 0 := by
      rcases witness_fin2_cases (B 0) with hB | hB <;> dsimp [uB] <;> rw [hB] <;>
        dsimp [witnessX] <;> norm_num
    have hg0 : vanillaFirstLayerUnitGrad witnessSetting j B θ 0 =
        -(witnessQ θ uB) * witnessReadoutDiff θ j * witnessX uB 0 := by
      change (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 = _
      rw [witness_mb_0W B θ j]
      exact hp.hg0_W uB j
    dsimp [nonvacuousWitnessArch]
    rw [hg0]
    have hmul : (1 / 250 : ℝ) * (4 / 5) * 1 ≤
        witnessQ θ (B 0) * witnessReadoutDiff θ j * witnessX (B 0) 0 :=
      mul_le_mul (mul_le_mul hq_lb hd_lb (by norm_num) (by linarith)) hx_lb
        (by norm_num) (by positivity)
    linarith
  hξ_ub _ _ _ _ := by
    dsimp [nonvacuousWitnessArch]
    rw [norm_zero]
  β_s := fun _ => 1 / 125
  hβ_s_pos _ := by norm_num
  hcoh_sig s θ hact _ := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      nonvacuousWitnessArch] at hact
    have hp := witness_ball_bounds θ (hact.1.trans (by norm_num))
    have hq0 := (hp.hq_bd 0).1
    have hq1 := (hp.hq_bd 1).1
    dsimp [nonvacuousWitnessArch, Paper.Shared.vecMean, uniformPoolProb]
    rw [Fin.sum_univ_two]
    change (1 / 125 : ℝ) ≤
      inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
        ((2⁻¹ : ℝ) • EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 0) +
          (2⁻¹ : ℝ) • EuclideanSpace.single (0 : Fin 1) (2 * witnessQ θ 1))
    rw [PiLp.inner_apply, Fin.sum_univ_one]
    simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    rw [witness_single_apply_ofLp, witness_single_apply_ofLp, witness_single_apply_ofLp]
    change 1 / 125 ≤ (2⁻¹ * (2 * witnessQ θ 0) + 2⁻¹ * (2 * witnessQ θ 1)) * 1
    linarith
  hdouble_supp_snr _ := by
    dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]
    have hsq : Real.sqrt ((1 / 25000000 : ℝ) / (4 * 1)) = 1 / 10000 := by
      rw [show (1 / 25000000 : ℝ) / (4 * 1) = (1 / 10000 : ℝ) ^ 2 by norm_num,
        Real.sqrt_sq (by norm_num)]
    rw [Nat.cast_one, hsq]
    norm_num
  hrepair s := by
    have hk : nonvacuousWitnessArch.concreteKappaRet s = 0 := by
      dsimp [VanillaStageArchitecture.concreteKappaRet, nonvacuousWitnessArch,
        Paper.Ch5Bridge5C.concreteCrossStageKappaRet]
      rw [inner_zero_left, abs_zero]
      ring
    rw [hk]
    dsimp [nonvacuousWitnessArch]
    have hlt1 : Paper.Ch5Bridge5C.ceProb 1 < 1 := by
      unfold Paper.Ch5Bridge5C.ceProb
      rw [inv_lt_one_iff₀]
      right
      linarith [Real.exp_pos (-1 : ℝ)]
    exact mul_nonneg (by norm_num) (sub_nonneg.mpr hlt1.le)
  δ_stage := 1 / 4
  hδ_stage_pos := by norm_num
  hδ_stage_le1 := by norm_num
  N_stage := fun _ => 30000000
  hN_drift s := by
    have hs0 : s = 0 := Subsingleton.elim s 0
    subst hs0
    have hfilt : (Finset.univ.filter (fun j : Fin 1 => j.val < (0 : Fin 1).val)) = ∅ := by
      ext j; simp
    simp only [hfilt, Finset.sum_empty, Nat.cast_zero, zero_mul, sub_zero]
    dsimp [Paper.Ch5Bridge5C.discreteStageStepCount, nonvacuousWitnessArch,
      witnessSetting, witnessOpt]
    refine max_le (by norm_num) (Nat.ceil_le.mpr ?_)
    norm_num
  hN_conf s := by
    have hrad :
        nonvacuousWitnessArch.stepSubGaussianRadius s = 2 * witnessSetting.opt.η := by
      dsimp [VanillaStageArchitecture.stepSubGaussianRadius, nonvacuousWitnessArch]
      ring
    rw [hrad]
    have hlog4 : Real.log (1 / (1 / 4 : ℝ)) < 2 := by
      rw [one_div_one_div]
      have hexp1 : (2 : ℝ) < Real.exp 1 := by
        linarith [Real.add_one_lt_exp (one_ne_zero : (1 : ℝ) ≠ 0)]
      have hexp2 : (4 : ℝ) < Real.exp 2 := by
        rw [show (2 : ℝ) = (2 : ℕ) * 1 by norm_num, Real.exp_nat_mul]
        nlinarith
      exact (Real.log_lt_log (by norm_num) hexp2).trans_eq (Real.log_exp 2)
    have hdenom_pos : 0 < (witnessSetting.opt.η * ((1 / 125 : ℝ) / 4)) ^ 2 := by
      dsimp [witnessSetting, witnessOpt]; positivity
    rw [div_le_iff₀ hdenom_pos]
    calc 2 * (2 * witnessSetting.opt.η) ^ 2 * Real.log (1 / (1 / 4 : ℝ))
        ≤ 2 * (2 * witnessSetting.opt.η) ^ 2 * 2 :=
          mul_le_mul_of_nonneg_left hlog4.le (by positivity)
      _ ≤ (30000000 : ℝ) * (witnessSetting.opt.η * ((1 / 125 : ℝ) / 4)) ^ 2 := by
          dsimp [witnessSetting, witnessOpt]; norm_num
  hTwarm_ball_budget := by
    have hnorm : ‖nonvacuousWitnessArch.b_coh‖ = 1 := by
      dsimp [nonvacuousWitnessArch]
      rw [witness_single_norm, abs_one]
    rw [hnorm]
    dsimp [nonvacuousWitnessArch]
    have hTw_le :
        Paper.Ch1.warmupHorizon (3 / 1000000) (1 / 1000000) witnessSetting.opt.η
          (1 / 400) 1 0 (1 / 2) ≤ 24000001 := by
      dsimp [Paper.Ch1.warmupHorizon]
      refine max_le (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1)
        (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1) <;>
      · dsimp [witnessSetting, witnessOpt]; norm_num
    have hTw_real :
        (Paper.Ch1.warmupHorizon (3 / 1000000) (1 / 1000000) witnessSetting.opt.η
          (1 / 400) 1 0 (1 / 2) : ℝ) ≤ 24000001 := by
      exact_mod_cast hTw_le
    calc (0 : ℝ) +
          (Paper.Ch1.warmupHorizon (3 / 1000000) (1 / 1000000) witnessSetting.opt.η
            (1 / 400) 1 0 (1 / 2) : ℝ) * (witnessSetting.opt.η * 10)
        ≤ 0 + 24000001 * (witnessSetting.opt.η * 10) := by
          gcongr
      _ ≤ 1 / 10 := by
          dsimp [witnessSetting, witnessOpt]; norm_num
  hball_horizon_budget := by
    dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]
    rw [Fin.sum_univ_one]
    norm_num
  htube_horizon_budget _ := by
    dsimp [nonvacuousWitnessArch, witnessSetting, witnessOpt]
    rw [Fin.sum_univ_one]
    norm_num
  β_noisy := 1 / 2
  G_priv := 1
  δ_noisy := 1 / 4
  hβ_noisy_pos := by norm_num
  hG_priv_pos := by norm_num
  hδ_noisy_pos := by norm_num
  hδ_noisy_le1 := by norm_num
  Δm_noisy_loc := fun _ _ => 0
  hnoisy_step_loc θ B hball := by
    dsimp [VanillaStageArchitecture.InHorizonBall, nonvacuousWitnessArch] at hball ⊢
    rw [add_zero, neg_le_neg_iff]
    have h0 := witness_step_margin_lower_bound θ B hball 0
    have h1 := witness_step_margin_lower_bound θ B hball 1
    have hq := (witness_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
    have hnn : 0 ≤ 2 * witnessSetting.opt.η * witnessQ θ (B 0) := by
      have := hq.1
      have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
      positivity
    linarith
  hnoisy_step_abs _ _ _ := by
    dsimp [witnessSetting, witnessOpt]
    norm_num
  hnoisy_exp_dilution _ _ := by
    simp only [mul_zero, Finset.sum_const_zero]
    have hη_nn : 0 ≤ witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
    nlinarith
  hnoisy_dilution := by
    dsimp [witnessSetting, witnessData]
    norm_num
  hpool_capacity := by
    dsimp [nonvacuousWitnessArch, witnessSetting, witnessData, witnessOpt]
    rw [Fin.sum_univ_one]
    norm_num
  hnoisy_conf := by
    dsimp only [nonvacuousWitnessArch]
    rw [Fin.sum_univ_one]
    have hexp_bound : ∀ x : ℝ, 3 ≤ x → Real.exp (-x) ≤ 1 / 4 := by
      intro x hx
      rw [Real.exp_neg]
      have hx1 : (4 : ℝ) ≤ 1 + x := by linarith
      have hexp : 1 + x ≤ Real.exp x := by linarith [Real.add_one_le_exp x]
      have h4_le : (4 : ℝ) ≤ Real.exp x := hx1.trans hexp
      exact (inv_anti₀ (by norm_num) h4_le).trans_eq (by norm_num)
    refine hexp_bound _ ?_
    dsimp [witnessSetting, witnessOpt]
    norm_num

/-! ## Section 4: Concrete & Existential Non-Vacuity Theorems -/

open Classical

/-- Polymorphic single-stage `(K = 1)` joint trajectory tube + hitting + non-memorization lower
bound extracted over an abstract `totalSteps` horizon (preventing `Fin.fintype 30000000` WHNF
reduction on concrete witnesses). -/
lemma single_stage_joint_good_prob_ge
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    (arch : VanillaStageArchitecture setting 1)
    (A1 : StandingAssumption1_StepSize setting arch)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch) :
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples
        setting.opt.batchSize) A4.totalSteps
    let jointGood := Finset.univ.filter (fun ω =>
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.InStageActive 0 (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      (∃ (k : ℕ) (hk : k ≤ A4.totalSteps),
        arch.γ₀ ≤ arch.stageMarginObs 0
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
    1 - ((1 : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGood, P_tot ω := by
  intro P_tot jointGood
  let jointGoodFull : Finset (Fin A4.totalSteps →
      Fin setting.opt.batchSize → Fin setting.data.n_samples) :=
    Finset.univ.filter (fun ω =>
      (∀ s : Fin 1,
        (∃ (t_hit : ℕ) (ht : t_hit ≤ A4.totalSteps),
          A4.cumSteps s.val ≤ t_hit ∧
          t_hit ≤ A4.cumSteps (s.val + 1) ∧
          arch.γ₀ ≤ arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
        (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t →
          ∀ (ht_end : t ≤ A4.totalSteps),
            arch.M_buf s - setting.opt.η * arch.concreteKappaRet s ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps) (s : Fin 1),
        arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)))
  have hmaster_joint :
      1 - (((1 : ℕ) : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGoodFull, P_tot ω :=
    (vanilla_coherent_fitting_strict_four_assumptions
      setting θ₀ arch A1 A2 A3 A4).2.2.2.2.2.2.2.1.2.2.2
  have hP_nn : ∀ ω, 0 ≤ P_tot ω := fun ω =>
    prodProb_nonneg (fun B => by dsimp [Paper.Ch5.finitePoolBatchProb]; positivity)
      A4.totalSteps ω
  have hsub : jointGoodFull ⊆ jointGood := by
    intro ω hω
    dsimp only [jointGoodFull] at hω
    dsimp only [jointGood]
    rw [Finset.mem_filter] at hω ⊢
    refine ⟨Finset.mem_univ ω, ?_⟩
    obtain ⟨hstages, hnoisy, hactive⟩ := hω.2
    obtain ⟨⟨k_hit, hk_hit, _, _, hhit_ge⟩, _⟩ := hstages 0
    exact ⟨fun t ht => hactive t ht 0, ⟨k_hit, hk_hit, hhit_ge⟩, hnoisy⟩
  calc 1 - ((1 : ℝ) * A4.δ_stage + A4.δ_noisy)
      = 1 - (((1 : ℕ) : ℝ) * A4.δ_stage + A4.δ_noisy) := by norm_num
    _ ≤ ∑ ω ∈ jointGoodFull, P_tot ω := hmaster_joint
    _ ≤ ∑ ω ∈ jointGood, P_tot ω :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub fun ω _ _ => hP_nn ω

/-- Direct application of `vanilla_coherent_fitting_strict_four_assumptions` to the concrete
2-layer ReLU witness (`witnessSetting`, `witnessTheta0`, `nonvacuousWitnessArch`,
`nonvacuousWitnessA1..A4`). -/
theorem nonvacuous_witness_joint_success :
    1 ≤ witnessSetting.model.depth ∧
    witnessSetting.model.activation = .relu ∧
    2 ≤ nonvacuousWitnessArch.k_copy ∧
    (∀ u : Fin witnessSetting.data.n_samples, vanillaDatasetInputEuclid witnessSetting u ≠ 0) ∧
    witnessSetting.data.X ⟨0, Nat.lt_of_lt_of_le (by decide) witnessSetting.data.hn_samples⟩ ≠
      witnessSetting.data.X ⟨1, witnessSetting.data.hn_samples⟩ ∧
    vanillaEuclidMiniBatchCEGrad witnessSetting (nonvacuousWitnessA2.b₁ 0)
      (vanillaParamsToEuclid witnessTheta0) ≠ 0 ∧
    (∀ θ : VanillaParams witnessSetting.model,
      nonvacuousWitnessArch.stageMarginObs 0 θ =
        (∑ u : Fin witnessSetting.data.n_samples,
          (vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨0, witnessSetting.model.hd_out⟩ -
            vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨1 % witnessSetting.model.widths (Fin.last (witnessSetting.model.depth + 1)),
                Nat.mod_lt 1 witnessSetting.model.hd_out⟩)) /
          (witnessSetting.data.n_samples : ℝ)) ∧
    0 < nonvacuousWitnessA4.β_s 0 ∧
    (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * nonvacuousWitnessA4.δ_stage + nonvacuousWitnessA4.δ_noisy) ∧
    (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb witnessSetting.data.n_samples
        witnessSetting.opt.batchSize) nonvacuousWitnessA4.totalSteps
     let jointGood := Finset.univ.filter (fun ω =>
       (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
         nonvacuousWitnessArch.InStageActive 0
           (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht)) ∧
       (∃ (k : ℕ) (hk : k ≤ nonvacuousWitnessA4.totalSteps),
         nonvacuousWitnessArch.γ₀ ≤ nonvacuousWitnessArch.stageMarginObs 0
           (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω k hk)) ∧
       (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
         nonvacuousWitnessArch.m_noisy_of
           (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht) <
           nonvacuousWitnessArch.γ_mem))
     (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
  -- Joint probability lower bound comes directly from `nonvacuous_witness_master_joint`
  have hx_ne0 : ∀ u : Fin witnessSetting.data.n_samples,
      vanillaDatasetInputEuclid witnessSetting u ≠ 0 := by
    intro u h
    have h0 := congrArg (fun v : VanillaInputEuclid witnessSetting => v 0) h
    fin_cases u <;> dsimp [vanillaDatasetInputEuclid, witnessX] at h0 <;> norm_num at h0
  have hx_distinct : witnessSetting.data.X 0 ≠ witnessSetting.data.X 1 := by
    intro h
    have h0 := congrArg (fun f : Fin 1 → ℝ => f 0) h
    dsimp [witnessX] at h0
    norm_num at h0
  have hgrad_ne0 :
      vanillaEuclidMiniBatchCEGrad witnessSetting (nonvacuousWitnessA2.b₁ 0)
        (vanillaParamsToEuclid witnessTheta0) ≠ 0 := by
    intro h
    have h0 := congrArg (fun v : VanillaParamSpace witnessSetting.model => v ⟨1, Sum.inr 1⟩) h
    have hp := witness_ball_bounds witnessTheta0 (by rw [sub_self, norm_zero]; norm_num)
    have hg1 :
        vanillaEuclidMiniBatchCEGrad witnessSetting (nonvacuousWitnessA2.b₁ 0)
          (vanillaParamsToEuclid witnessTheta0) ⟨1, Sum.inr 1⟩ =
          witnessQ witnessTheta0 0 := by
      rw [witness_euclid_mb_1b (nonvacuousWitnessA2.b₁ 0) witnessTheta0 1]
      exact hp.hg1_b1 0
    have hq_pos : 0 < witnessQ witnessTheta0 0 :=
      lt_of_lt_of_le (by norm_num) (hp.hq_bd 0).1
    rw [hg1, PiLp.zero_apply] at h0
    linarith
  have hmargin_id : ∀ θ : VanillaParams witnessSetting.model,
      nonvacuousWitnessArch.stageMarginObs 0 θ =
        (∑ u : Fin witnessSetting.data.n_samples,
          (vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨0, witnessSetting.model.hd_out⟩ -
            vanillaLogits witnessSetting.model θ (witnessSetting.data.X u)
              ⟨1 % witnessSetting.model.widths (Fin.last (witnessSetting.model.depth + 1)),
                Nat.mod_lt 1 witnessSetting.model.hd_out⟩)) /
          (witnessSetting.data.n_samples : ℝ) := by
    intro θ
    have hpert : ∀ dw x : VanillaInputEuclid witnessSetting,
        symmetricSplitCoarsePerturb .relu
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting)
          (0 : VanillaOutputEuclid witnessSetting) dw x = 0 := fun _ _ => by
      dsimp [symmetricSplitCoarsePerturb]; exact inner_zero_left _
    dsimp [VanillaStageArchitecture.stageMarginObs, nonvacuousWitnessArch]
    simp only [hpert, Finset.sum_const_zero, zero_div, add_zero]
    rw [Fin.sum_univ_two]
    rfl
  have hjoint_prob :
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb witnessSetting.data.n_samples
          witnessSetting.opt.batchSize) nonvacuousWitnessA4.totalSteps
       let jointGood := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
           nonvacuousWitnessArch.InStageActive 0
             (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht)) ∧
         (∃ (k : ℕ) (hk : k ≤ nonvacuousWitnessA4.totalSteps),
           nonvacuousWitnessArch.γ₀ ≤ nonvacuousWitnessArch.stageMarginObs 0
             (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω k hk)) ∧
         (∀ (t : ℕ) (ht : t ≤ nonvacuousWitnessA4.totalSteps),
           nonvacuousWitnessArch.m_noisy_of
             (prefixStochTraj (vanillaStochStep witnessSetting) witnessTheta0 ω t ht) <
             nonvacuousWitnessArch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) := by
    have hlower :
        (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * nonvacuousWitnessA4.δ_stage + nonvacuousWitnessA4.δ_noisy) := by
      dsimp [nonvacuousWitnessA4]; norm_num
    exact hlower.trans
      (single_stage_joint_good_prob_ge witnessSetting witnessTheta0 nonvacuousWitnessArch
        nonvacuousWitnessA1 nonvacuousWitnessA2 nonvacuousWitnessA3 nonvacuousWitnessA4)
  refine ⟨le_rfl, rfl, le_rfl, hx_ne0, hx_distinct, hgrad_ne0, hmargin_id, ?_, ?_, hjoint_prob⟩
  · dsimp [nonvacuousWitnessA4]; norm_num
  · dsimp [nonvacuousWitnessA4]; norm_num

/-- Existential Non-Vacuity Witness Theorem for `vanilla_coherent_fitting_strict_four_assumptions`:
all hypotheses of the strictly 4-assumption theorem are jointly satisfied on a genuine
2-layer ReLU MLP (`depth ≥ 1`, `k_copy ≥ 2`, non-zero distinct data, non-zero CE gradient at
`θ₀`, true empirical logit margin observable `stageMarginObs`, positive SNR `β_s 0 > 0`, and
joint trajectory tube + hitting + non-memorization probability `≥ 1/2`). -/
theorem four_assumptions_nonvacuous_witness :
    ∃ (setting : VanillaSetting)
      (θ₀ : VanillaParams setting.model)
      (arch : VanillaStageArchitecture setting 1)
      (A1 : StandingAssumption1_StepSize setting arch)
      (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
      (A3 : StandingAssumption3_SmallFullRankInit setting arch θ₀)
      (A4 : StandingAssumption4_DataLaplacian setting arch),
      1 ≤ setting.model.depth ∧
      setting.model.activation = .relu ∧
      2 ≤ arch.k_copy ∧
      (∀ u : Fin setting.data.n_samples, vanillaDatasetInputEuclid setting u ≠ 0) ∧
      setting.data.X ⟨0, Nat.lt_of_lt_of_le (by decide) setting.data.hn_samples⟩ ≠
        setting.data.X ⟨1, setting.data.hn_samples⟩ ∧
      vanillaEuclidMiniBatchCEGrad setting (A2.b₁ 0) (vanillaParamsToEuclid θ₀) ≠ 0 ∧
      (∀ θ : VanillaParams setting.model,
        arch.stageMarginObs 0 θ =
          (∑ u : Fin setting.data.n_samples,
            (vanillaLogits setting.model θ (setting.data.X u) ⟨0, setting.model.hd_out⟩ -
              vanillaLogits setting.model θ (setting.data.X u)
                ⟨1 % setting.model.widths (Fin.last (setting.model.depth + 1)),
                  Nat.mod_lt 1 setting.model.hd_out⟩)) /
            (setting.data.n_samples : ℝ)) ∧
      0 < A4.β_s 0 ∧
      (1 / 2 : ℝ) ≤ 1 - ((1 : ℝ) * A4.δ_stage + A4.δ_noisy) ∧
      (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples
          setting.opt.batchSize) A4.totalSteps
       let jointGood := Finset.univ.filter (fun ω =>
         (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
           arch.InStageActive 0 (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
         (∃ (k : ℕ) (hk : k ≤ A4.totalSteps),
           arch.γ₀ ≤ arch.stageMarginObs 0
             (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)) ∧
         (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
           arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
       (1 / 2 : ℝ) ≤ ∑ ω ∈ jointGood, P_tot ω) :=
  ⟨witnessSetting, witnessTheta0, nonvacuousWitnessArch,
    nonvacuousWitnessA1, nonvacuousWitnessA2, nonvacuousWitnessA3, nonvacuousWitnessA4,
    nonvacuous_witness_joint_success⟩

end
end
end Paper.Ch5Bridge5D
