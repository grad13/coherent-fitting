module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.Setup — Witness 2 Model, Dataset, Optimizer, Initial Point, Subspace & Forward/Backward Helpers
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false
/-! ## Section 5: Richer Non-Uniform `a_of` & Mixed/Noisy-Label Non-Vacuity Witness (`C_out = 3`) -/

/-- Concrete 2-layer (`depth = 1`, `1 → 2 → 3`, `.relu`) network configuration for the
non-uniform allocation + mixed/noisy-label witness. -/
abbrev witness2Model : VanillaModelConfig where
  depth := 1
  widths := fun i : Fin 3 => if i.val = 0 then 1 else if i.val = 1 then 2 else 3
  activation := .relu
  hd_in := by decide
  hd_out := by decide

/-- Non-zero distinct 4-sample input vectors (`x₀ = 21/5`, `x₁ = 21/5 + 10⁻⁴`,
`x₂ = 21/5 + 2·10⁻⁴`, `x₃ = 21/5`). -/
abbrev witness2X (u : Fin 4) : Fin 1 → ℝ :=
  fun _ =>
    if u = 0 then (21 / 5 : ℝ)
    else if u = 1 then (21 / 5 + 1 / 10000 : ℝ)
    else if u = 2 then (21 / 5 + 2 / 10000 : ℝ)
    else (21 / 5 : ℝ)

/-- Mixed/noisy 4-sample labels (`Y 0 = Y 1 = Y 2 = 0` clean; `Y 3 = 2` noisy/mislabeled). -/
abbrev witness2Y (u : Fin 4) : Fin 3 :=
  if u = 3 then 2 else 0

/-- Concrete mixed-label 4-sample dataset (`widths 0 = 1`, `widths 2 = 3`). -/
abbrev witness2Data :
    VanillaDataset (witness2Model.widths 0)
      (witness2Model.widths (Fin.last (witness2Model.depth + 1))) where
  n_samples := 4
  hn_samples := by decide
  X := witness2X
  Y := witness2Y

/-- Concrete plain vanilla mini-batch CE-SGD optimizer (`η = 1 / (4 · 10⁹)`, `batchSize = 1`). -/
abbrev witness2Opt : VanillaOptimizerConfig witness2Data.n_samples where
  η := (1 : ℝ) / (4 * 10 ^ 9)
  batchSize := 1
  hbatchSize := by decide
  batches := fun t _ => ⟨t % 4, Nat.mod_lt t (by decide)⟩

/-- Canonical `VanillaSetting` for the richer 3-class mixed-label ReLU witness. -/
abbrev witness2Setting : VanillaSetting where
  model := witness2Model
  data := witness2Data
  opt := witness2Opt

/-- Asymmetric small first-layer full-rank initialization `witness2Theta0` with asymmetric
class-2 readout `(53/50, 1)`. -/
def witness2Theta0 : VanillaParams witness2Setting.model := fun i =>
  if i.val = 0 then
    { W := Matrix.of fun j _ => if j = 0 then (3 / 10 ^ 9 : ℝ) else (1 / 10 ^ 9 : ℝ)
      b := fun _ => (3 / 10 : ℝ) }
  else
    { W := Matrix.of fun c j =>
        if c = 0 then (1 : ℝ)
        else if c = 1 then (if j = 0 then (1 / 20 : ℝ) else -(1 / 20 : ℝ))
        else if j = 0 then (129 / 125 + 1 / (6 * 10 ^ 13) : ℝ) else (129 / 125 : ℝ)
      b := fun c =>
        if c = 0 then (2 / 5 : ℝ) else if c = 1 then (-3 : ℝ) else (-1637 / 625 : ℝ) }

/-- Hidden-unit swap-invariant parameter subspace `witness2U0 ≤ VanillaParamSpace witness2Model`. -/
def witness2U0 : Submodule ℝ (VanillaParamSpace witness2Setting.model) where
  carrier := { v |
    v ⟨0, Sum.inl (0, 0)⟩ = v ⟨0, Sum.inl (1, 0)⟩ ∧
    v ⟨0, Sum.inr 0⟩ = v ⟨0, Sum.inr 1⟩ ∧
    (∀ c : Fin 3, v ⟨1, Sum.inl (c, 0)⟩ = v ⟨1, Sum.inl (c, 1)⟩) }
  zero_mem' := by
    simp only [Set.mem_ofPred_eq, PiLp.zero_apply]
    exact ⟨trivial, trivial, fun _ => trivial⟩
  add_mem' {a b} ha hb := by
    simp only [Set.mem_ofPred_eq] at ha hb ⊢
    simp only [PiLp.add_apply]
    exact ⟨by rw [ha.1, hb.1], by rw [ha.2.1, hb.2.1],
      fun c => by rw [ha.2.2 c, hb.2.2 c]⟩
  smul_mem' r {a} ha := by
    simp only [Set.mem_ofPred_eq] at ha ⊢
    simp only [PiLp.smul_apply, smul_eq_mul]
    exact ⟨by rw [ha.1], by rw [ha.2.1], fun c => by rw [ha.2.2 c]⟩

lemma witness2_euclid_norm_sq_eq (v : VanillaParamSpace witness2Setting.model) :
    ‖v‖ ^ 2 =
      (v ⟨0, Sum.inl (0, 0)⟩ ^ 2 + v ⟨0, Sum.inl (1, 0)⟩ ^ 2 +
        v ⟨0, Sum.inr 0⟩ ^ 2 + v ⟨0, Sum.inr 1⟩ ^ 2) +
      (v ⟨1, Sum.inl (0, 0)⟩ ^ 2 + v ⟨1, Sum.inl (0, 1)⟩ ^ 2 +
        v ⟨1, Sum.inl (1, 0)⟩ ^ 2 + v ⟨1, Sum.inl (1, 1)⟩ ^ 2 +
        v ⟨1, Sum.inl (2, 0)⟩ ^ 2 + v ⟨1, Sum.inl (2, 1)⟩ ^ 2 +
        v ⟨1, Sum.inr 0⟩ ^ 2 + v ⟨1, Sum.inr 1⟩ ^ 2 + v ⟨1, Sum.inr 2⟩ ^ 2) := by
  rw [witnessEuclid_norm_sq, Fintype.sum_sigma, Fin.sum_univ_two]
  dsimp only
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  dsimp [witness2Setting, witness2Model]
  simp only [Fin.sum_univ_three, Fin.sum_univ_two, Fin.sum_univ_one]
  ring

lemma witness2_fin4_cases (u : Fin 4) : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 := by
  fin_cases u <;> simp

lemma witness2_fin3_cases (c : Fin 3) : c = 0 ∨ c = 1 ∨ c = 2 := by
  fin_cases c <;> simp

lemma witness2Param_coord_abs_le {θ θ' : VanillaParams witness2Setting.model} {r : ℝ}
    (hdist : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ'‖ ≤ r)
    (idx : VanillaParamIdx witness2Setting.model) :
    |(vanillaParamsToEuclid θ - vanillaParamsToEuclid θ') idx| ≤ r :=
  (witnessEuclid_abs_apply_le _ idx).trans hdist

lemma witness2_exp_bounds :
    (1 / 58 : ℝ) ≤ Real.exp (-4.05 : ℝ) ∧
    Real.exp (-3.95 : ℝ) ≤ (1 / 51 : ℝ) ∧
    (1 / 22 : ℝ) ≤ Real.exp (-3.05 : ℝ) ∧
    Real.exp (-2.95 : ℝ) ≤ (1 / 19 : ℝ) := by
  have hexp_tw : Real.exp (1 / 20 : ℝ) ≤ 20 / 19 := by
    have h1 := Real.add_one_le_exp (-1 / 20 : ℝ)
    rw [show (-1 / 20 : ℝ) = -(1 / 20 : ℝ) by ring, Real.exp_neg] at h1
    have hle : (19 / 20 : ℝ) ≤ (Real.exp (1 / 20 : ℝ))⁻¹ := by linarith
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 19 / 20) hle
    rw [inv_inv] at hinv
    exact hinv.trans_eq (by norm_num)
  have hexp_mtw : (19 / 20 : ℝ) ≤ Real.exp (-1 / 20 : ℝ) := by
    linarith [Real.add_one_le_exp (-1 / 20 : ℝ)]
  have hexp1_le : Real.exp 1 ≤ 272 / 100 := by
    have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 6) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp1_ge : (2718 / 1000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 7
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  have hexp_405_le : Real.exp (4.05 : ℝ) ≤ 58 := by
    rw [show (4.05 : ℝ) = (4 : ℕ) * (1 : ℝ) + (1 / 20 : ℝ) by norm_num,
      Real.exp_add, Real.exp_nat_mul]
    have h4 : Real.exp 1 ^ 4 ≤ (272 / 100 : ℝ) ^ 4 :=
      pow_le_pow_left₀ (Real.exp_pos 1).le hexp1_le 4
    calc Real.exp 1 ^ 4 * Real.exp (1 / 20 : ℝ)
        ≤ (272 / 100 : ℝ) ^ 4 * (20 / 19 : ℝ) :=
          mul_le_mul h4 hexp_tw (Real.exp_pos _).le (by positivity)
      _ ≤ 58 := by norm_num
  have hexp_305_le : Real.exp (3.05 : ℝ) ≤ 22 := by
    rw [show (3.05 : ℝ) = (3 : ℕ) * (1 : ℝ) + (1 / 20 : ℝ) by norm_num,
      Real.exp_add, Real.exp_nat_mul]
    have h3 : Real.exp 1 ^ 3 ≤ (272 / 100 : ℝ) ^ 3 :=
      pow_le_pow_left₀ (Real.exp_pos 1).le hexp1_le 3
    calc Real.exp 1 ^ 3 * Real.exp (1 / 20 : ℝ)
        ≤ (272 / 100 : ℝ) ^ 3 * (20 / 19 : ℝ) :=
          mul_le_mul h3 hexp_tw (Real.exp_pos _).le (by positivity)
      _ ≤ 22 := by norm_num
  have hexp_395_ge : (51 : ℝ) ≤ Real.exp (3.95 : ℝ) := by
    rw [show (3.95 : ℝ) = (4 : ℕ) * (1 : ℝ) + (-1 / 20 : ℝ) by norm_num,
      Real.exp_add, Real.exp_nat_mul]
    have h4 : (2718 / 1000 : ℝ) ^ 4 ≤ Real.exp 1 ^ 4 :=
      pow_le_pow_left₀ (by norm_num) hexp1_ge 4
    calc (51 : ℝ) ≤ (2718 / 1000 : ℝ) ^ 4 * (19 / 20 : ℝ) := by norm_num
      _ ≤ Real.exp 1 ^ 4 * Real.exp (-1 / 20 : ℝ) :=
          mul_le_mul h4 hexp_mtw (by norm_num) (by positivity)
  have hexp_295_ge : (19 : ℝ) ≤ Real.exp (2.95 : ℝ) := by
    rw [show (2.95 : ℝ) = (3 : ℕ) * (1 : ℝ) + (-1 / 20 : ℝ) by norm_num,
      Real.exp_add, Real.exp_nat_mul]
    have h3 : (2718 / 1000 : ℝ) ^ 3 ≤ Real.exp 1 ^ 3 :=
      pow_le_pow_left₀ (by norm_num) hexp1_ge 3
    calc (19 : ℝ) ≤ (2718 / 1000 : ℝ) ^ 3 * (19 / 20 : ℝ) := by norm_num
      _ ≤ Real.exp 1 ^ 3 * Real.exp (-1 / 20 : ℝ) :=
          mul_le_mul h3 hexp_mtw (by norm_num) (by positivity)
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [show (-4.05 : ℝ) = -(4.05 : ℝ) by ring, Real.exp_neg]
    exact (by norm_num : (1 / 58 : ℝ) = (58 : ℝ)⁻¹).trans_le
      (inv_anti₀ (Real.exp_pos _) hexp_405_le)
  · rw [show (-3.95 : ℝ) = -(3.95 : ℝ) by ring, Real.exp_neg]
    exact (inv_anti₀ (by norm_num) hexp_395_ge).trans_eq (by norm_num)
  · rw [show (-3.05 : ℝ) = -(3.05 : ℝ) by ring, Real.exp_neg]
    exact (by norm_num : (1 / 22 : ℝ) = (22 : ℝ)⁻¹).trans_le
      (inv_anti₀ (Real.exp_pos _) hexp_305_le)
  · rw [show (-2.95 : ℝ) = -(2.95 : ℝ) by ring, Real.exp_neg]
    exact (inv_anti₀ (by norm_num) hexp_295_ge).trans_eq (by norm_num)

lemma witness2_exp_lipschitz_le (U : ℝ) {M : ℝ} (_hM : 0 ≤ M) {a b : ℝ} (ha : a ≤ U) (hb : b ≤ U)
    (hexpM : ∀ t : ℝ, t ≤ U → Real.exp t ≤ M) :
    |Real.exp a - Real.exp b| ≤ M * |a - b| := by
  have hderiv : ∀ t ∈ Set.Iic U, HasDerivWithinAt Real.exp (Real.exp t) (Set.Iic U) t :=
    fun t _ => (Real.hasDerivAt_exp t).hasDerivWithinAt
  have hbd : ∀ t ∈ Set.Iic U, ‖Real.exp t‖ ≤ M := fun t ht => by
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos t)]
    exact hexpM t ht
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hderiv hbd (convex_Iic U) hb ha
  simpa only [Real.norm_eq_abs] using hmv

lemma witness2_exp_lipschitz {M : ℝ} (_hM : 0 ≤ M) {a b : ℝ} (ha : a ≤ -2.9) (hb : b ≤ -2.9)
    (hexpM : ∀ t : ℝ, t ≤ -2.9 → Real.exp t ≤ M) :
    |Real.exp a - Real.exp b| ≤ M * |a - b| := by
  have hderiv : ∀ t ∈ Set.Iic (-2.9 : ℝ), HasDerivWithinAt Real.exp (Real.exp t) (Set.Iic (-2.9 : ℝ)) t :=
    fun t _ => (Real.hasDerivAt_exp t).hasDerivWithinAt
  have hbd : ∀ t ∈ Set.Iic (-2.9 : ℝ), ‖Real.exp t‖ ≤ M := fun t ht => by
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos t)]
    exact hexpM t ht
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hderiv hbd (convex_Iic (-2.9 : ℝ)) hb ha
  simpa only [Real.norm_eq_abs] using hmv

lemma witness2X_bounds (u : Fin 4) :
    21 / 5 ≤ witness2X u 0 ∧ witness2X u 0 ≤ 21 / 5 + 2 / 10000 := by
  fin_cases u <;> dsimp [witness2X] <;> norm_num

lemma witness2X_abs_le_5 (u : Fin 4) : |witness2X u 0| ≤ 5 := by
  obtain ⟨ha, hb⟩ := witness2X_bounds u
  rw [abs_le]
  constructor <;> linarith

lemma witness2Theta0_1_W_abs_le (c : Fin 3) (j : Fin 2) :
    |(witness2Theta0 1).W c j| ≤ 53 / 50 := by
  fin_cases c <;> rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witness2Theta0]; norm_num

/-- Hidden preactivation `z_{0,j}(θ, x_u)` for `witness2Model`. -/
def witness2Z0 (θ : VanillaParams witness2Setting.model) (j : Fin 2) (u : Fin 4) : ℝ :=
  (θ 0).W j 0 * (witness2X u 0) + (θ 0).b j

/-- Average clean correct-class logit margin `((z₀ - z₁)(x₀) + (z₀ - z₁)(x₁) + (z₀ - z₁)(x₂)) / 3`. -/
def witness2CleanMargin (θ : VanillaParams witness2Setting.model) : ℝ :=
  ((vanillaLogits witness2Setting.model θ (witness2X 0) 0 -
      vanillaLogits witness2Setting.model θ (witness2X 0) 1) +
    (vanillaLogits witness2Setting.model θ (witness2X 1) 0 -
      vanillaLogits witness2Setting.model θ (witness2X 1) 1) +
    (vanillaLogits witness2Setting.model θ (witness2X 2) 0 -
      vanillaLogits witness2Setting.model θ (witness2X 2) 1)) / 3

/-- Noisy-label logit margin `(z₂ - z₀)(x₃)` on the mislabeled sample `u = 3` (`Y 3 = 2`). -/
def witness2NoisyMargin (θ : VanillaParams witness2Setting.model) : ℝ :=
  vanillaLogits witness2Setting.model θ (witness2X 3) 2 -
    vanillaLogits witness2Setting.model θ (witness2X 3) 0

lemma witness2_subset_margin_clean (θ : VanillaParams witness2Setting.model) :
    vanillaSubsetMargin witness2Setting {0, 1, 2} 0 1 θ = witness2CleanMargin θ := by
  dsimp [vanillaSubsetMargin, witness2CleanMargin]
  rw [Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_singleton,
    show ({0, 1, 2} : Finset (Fin 4)).card = 3 by decide]
  dsimp [witness2Setting, witness2Data]
  norm_num
  ring

lemma witness2_subset_margin_noisy (θ : VanillaParams witness2Setting.model) :
    vanillaSubsetMargin witness2Setting {3} 2 0 θ = witness2NoisyMargin θ := by
  dsimp [vanillaSubsetMargin, witness2NoisyMargin]
  simp

lemma witness2_activations_0
    (θ : VanillaParams witness2Setting.model) (x : Fin 1 → ℝ) (c : Fin 1) :
    vanillaActivations witness2Setting.model θ x 0 c = x c := by
  simp only [vanillaActivations, Fin.induction_zero]

lemma witness2_activations_1
    (θ : VanillaParams witness2Setting.model) (x : Fin 1 → ℝ) (j : Fin 2) :
    vanillaActivations witness2Setting.model θ x 1 j =
      witness2Setting.model.activation.eval (((θ 0).W j ⬝ᵥ x) + (θ 0).b j) := by
  have h :
      vanillaActivations witness2Setting.model θ x (0 : Fin 2).succ j =
        let aff := ((θ 0).W j ⬝ᵥ vanillaActivations witness2Setting.model θ x 0) + (θ 0).b j
        if (0 : Fin 2).val < 1 then witness2Setting.model.activation.eval aff else aff := by
    unfold vanillaActivations
    rw [Fin.induction_succ]
    split_ifs <;> rfl
  have hlt : (0 : Fin 2).val < 1 := by decide
  simp only [hlt, ↓reduceIte] at h
  change vanillaActivations witness2Setting.model θ x (0 : Fin 2).succ j = _
  rw [h]
  rfl

lemma witness2_activations_2
    (θ : VanillaParams witness2Setting.model) (x : Fin 1 → ℝ) (c : Fin 3) :
    vanillaLogits witness2Setting.model θ x c =
      ((θ 1).W c ⬝ᵥ vanillaActivations witness2Setting.model θ x 1) + (θ 1).b c := by
  have h :
      vanillaActivations witness2Setting.model θ x (1 : Fin 2).succ c =
        let aff := ((θ 1).W c ⬝ᵥ vanillaActivations witness2Setting.model θ x 1) + (θ 1).b c
        if (1 : Fin 2).val < 1 then witness2Setting.model.activation.eval aff else aff := by
    unfold vanillaActivations
    rw [Fin.induction_succ]
    split_ifs <;> rfl
  have hnot : ¬ ((1 : Fin 2).val < 1) := by decide
  simp only [hnot, ↓reduceIte] at h
  exact h

lemma witness2_backprop_1
    (θ : VanillaParams witness2Setting.model) (x : Fin 1 → ℝ) (δ_out : Fin 3 → ℝ) (c : Fin 3) :
    vanillaBackpropSensitivities witness2Setting.model θ x δ_out 1 c = δ_out c := by
  change vanillaBackpropSensitivities witness2Setting.model θ x δ_out (Fin.last 1) c = δ_out c
  unfold vanillaBackpropSensitivities
  rw [Fin.reverseInduction_last]

lemma witness2_backprop_0
    (θ : VanillaParams witness2Setting.model) (x : Fin 1 → ℝ) (δ_out : Fin 3 → ℝ) (j : Fin 2) :
    vanillaBackpropSensitivities witness2Setting.model θ x δ_out 0 j =
      witness2Setting.model.activation.deriv
          (vanillaPreactivations witness2Setting.model θ x 0 j) *
        (((θ 1).Wᵀ *ᵥ vanillaBackpropSensitivities witness2Setting.model θ x δ_out 1) j) := by
  change vanillaBackpropSensitivities witness2Setting.model θ x δ_out (0 : Fin 1).castSucc j = _
  unfold vanillaBackpropSensitivities
  rw [Fin.reverseInduction_castSucc]
  rfl

lemma witness2_mb_0W (B : Fin 1 → Fin 4) (θ : VanillaParams witness2Setting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad witness2Setting B θ 0).W j 0 =
      (vanillaSampleCEGrad witness2Setting (B 0) θ 0).W j 0 := by
  dsimp [vanillaMiniBatchCEGrad]; rw [Fin.sum_univ_one]; simp

lemma witness2_mb_0b (B : Fin 1 → Fin 4) (θ : VanillaParams witness2Setting.model) (j : Fin 2) :
    (vanillaMiniBatchCEGrad witness2Setting B θ 0).b j =
      (vanillaSampleCEGrad witness2Setting (B 0) θ 0).b j := by
  dsimp [vanillaMiniBatchCEGrad]; rw [Fin.sum_univ_one]; simp

lemma witness2_mb_1W (B : Fin 1 → Fin 4) (θ : VanillaParams witness2Setting.model)
    (c : Fin 3) (j : Fin 2) :
    (vanillaMiniBatchCEGrad witness2Setting B θ 1).W c j =
      (vanillaSampleCEGrad witness2Setting (B 0) θ 1).W c j := by
  dsimp [vanillaMiniBatchCEGrad]; rw [Fin.sum_univ_one]; simp

lemma witness2_mb_1b (B : Fin 1 → Fin 4) (θ : VanillaParams witness2Setting.model) (c : Fin 3) :
    (vanillaMiniBatchCEGrad witness2Setting B θ 1).b c =
      (vanillaSampleCEGrad witness2Setting (B 0) θ 1).b c := by
  dsimp [vanillaMiniBatchCEGrad]; rw [Fin.sum_univ_one]; simp

end
end
end Paper.CoherentFitting
