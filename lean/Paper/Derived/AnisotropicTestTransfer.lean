module

public import Paper.Math.VanillaBounds.LipschitzBounds
import Mathlib.Tactic

/-! # Paper.Derived.AnisotropicTestTransfer — Anisotropic Valley Test-Margin Transfer & Memorization Spike Converse -/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Canonical Activation & Layerwise Forward-Difference Primitives -/

/-- Both canonical activations (`.relu` and `.tanh`) satisfy `act.eval 0 = 0`. -/
lemma vanillaActivation_eval_zero (act : VanillaActivation) : act.eval 0 = 0 := by
  cases act with | relu => unfold VanillaActivation.eval Paper.Vanilla.relu; exact max_self 0 | tanh => exact Real.tanh_zero

/-- Input-layer base case `vanillaActivations cfg θ x 0 = x`. -/
lemma vanillaActivations_zero (cfg : VanillaModelConfig) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    vanillaActivations cfg θ x 0 = x := by unfold vanillaActivations; exact Fin.induction_zero _ _

/-- Single-layer forward recurrence for `vanillaActivations` at layer `i.succ`. -/
lemma vanillaActivations_succ (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    vanillaActivations cfg θ x i.succ r =
      if i.val < cfg.depth then cfg.activation.eval (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r)
      else ((θ i).W r ⬝ᵥ vanillaActivations cfg θ x i.castSucc) + biasFactor cfg * (θ i).b r := by
  unfold vanillaActivations; rw [Fin.induction_succ]; split_ifs <;> rfl

/-- Universal 1-step forward-difference contraction across `.relu`/`.tanh` and with/without bias. -/
lemma vanillaActivations_succ_abs_sub_le (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x₁ x₂ : Fin (cfg.widths 0) → ℝ) (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    |vanillaActivations cfg θ x₁ i.succ r - vanillaActivations cfg θ x₂ i.succ r| ≤
      |∑ col : Fin (cfg.widths i.castSucc), (θ i).W r col *
        (vanillaActivations cfg θ x₁ i.castSucc col - vanillaActivations cfg θ x₂ i.castSucc col)| := by
  have haff : (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x₁ i.castSucc) + biasFactor cfg * (θ i).b r) -
      (((θ i).W r ⬝ᵥ vanillaActivations cfg θ x₂ i.castSucc) + biasFactor cfg * (θ i).b r) =
      ∑ col : Fin (cfg.widths i.castSucc), (θ i).W r col *
        (vanillaActivations cfg θ x₁ i.castSucc col - vanillaActivations cfg θ x₂ i.castSucc col) := by
    dsimp [dotProduct]; simp_rw [mul_sub, Finset.sum_sub_distrib]; ring
  rw [vanillaActivations_succ, vanillaActivations_succ]; split_ifs
  · exact (vanillaActivation_eval_one_lipschitz cfg.activation _ _).trans (le_of_eq (congrArg abs haff))
  · exact le_of_eq (congrArg abs haff)

/-- First-layer activation difference contraction `|h₁(x₁)_j - h₁(x₂)_j| ≤ |∑ col, W₀[j, col] (x₁ - x₂)_col|`. -/
lemma vanillaActivations_one_abs_sub_le (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x₁ x₂ : Fin (cfg.widths 0) → ℝ) (j : Fin (cfg.widths 1)) :
    |vanillaActivations cfg θ x₁ 1 j - vanillaActivations cfg θ x₂ 1 j| ≤
      |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x₁ col - x₂ col)| := by
  have h0 := vanillaActivations_succ_abs_sub_le cfg θ x₁ x₂ 0 j
  have hz1 : vanillaActivations cfg θ x₁ (0 : Fin (cfg.depth + 1)).castSucc = x₁ := vanillaActivations_zero cfg θ x₁
  have hz2 : vanillaActivations cfg θ x₂ (0 : Fin (cfg.depth + 1)).castSucc = x₂ := vanillaActivations_zero cfg θ x₂
  rw [hz1, hz2] at h0; exact h0

/-! ## Section 2: Two-Layer Anisotropic Valley Logit & Test-Margin Transfer -/

/-- Readout weight `W₂[c, j]` of a 2-layer (`cfg.depth = 1`) network (definitionally `(θ 1).W c j`). -/
abbrev twoLayerReadoutW (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1) (θ : VanillaParams cfg)
    (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) (j : Fin (cfg.widths 1)) : ℝ :=
  (θ (Fin.last cfg.depth)).W c (Fin.cast (congrArg cfg.widths (Fin.ext (by simp [hdepth]))) j)

/-- Componentwise 2-layer logit transfer bound (`.relu` and `.tanh`, `useBias = true` and `false`):
all biases `(θ 0).b`, `(θ 1).b` and valley-aligned components `(θ 0).W x_tr` cancel identically. -/
theorem anisotropic_twoLayer_valley_test_logit_transfer
    (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1) (θ : VanillaParams cfg)
    (x_tr x_test : Fin (cfg.widths 0) → ℝ) (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    |vanillaLogits cfg θ x_test c - vanillaLogits cfg θ x_tr c| ≤
      ∑ j : Fin (cfg.widths 1), |twoLayerReadoutW cfg hdepth θ c j| *
        |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)| := by
  revert θ x_tr x_test c
  rcases cfg with ⟨d, widths, act, hd_in, hd_out, useBias⟩; dsimp only at hdepth; subst hdepth
  intro θ x_tr x_test c
  let cfg1 : VanillaModelConfig := ⟨1, widths, act, hd_in, hd_out, useBias⟩
  have hout : vanillaLogits cfg1 θ x_test c - vanillaLogits cfg1 θ x_tr c =
      ∑ j : Fin (widths 1), (θ 1).W c j *
        (vanillaActivations cfg1 θ x_test 1 j - vanillaActivations cfg1 θ x_tr 1 j) := by
    change vanillaActivations cfg1 θ x_test (1 : Fin 2).succ c -
        vanillaActivations cfg1 θ x_tr (1 : Fin 2).succ c = _
    rw [vanillaActivations_succ, vanillaActivations_succ]
    dsimp only [cfg1, dotProduct]
    simp only [show ¬ ((1 : Fin 2).val < 1) by decide, ↓reduceIte]
    change (∑ j : Fin (widths 1), (θ 1).W c j * vanillaActivations cfg1 θ x_test 1 j + biasFactor cfg1 * (θ 1).b c) -
        (∑ j : Fin (widths 1), (θ 1).W c j * vanillaActivations cfg1 θ x_tr 1 j + biasFactor cfg1 * (θ 1).b c) = _
    simp_rw [mul_sub, Finset.sum_sub_distrib]; ring
  rw [hout]; refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [abs_mul]; exact mul_le_mul_of_nonneg_left (vanillaActivations_one_abs_sub_le cfg1 θ x_test x_tr j) (abs_nonneg _)

/-- **Two-Layer Anisotropic Valley Test-Margin Lower Bound (`anisotropic_twoLayer_valley_test_margin_lb`)**:
Training margin `γ₀` transfers to test margin `≥ γ₀ - 2 * Δ_perp` (`> 0` when `2 * Δ_perp < γ₀`). -/
theorem anisotropic_twoLayer_valley_test_margin_lb
    (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1) (θ : VanillaParams cfg)
    (x_tr x_test : Fin (cfg.widths 0) → ℝ)
    (y : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) {γ₀ Δ_perp : ℝ}
    (hmargin : ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), c ≠ y →
      γ₀ ≤ vanillaLogits cfg θ x_tr y - vanillaLogits cfg θ x_tr c)
    (hperp : ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
      ∑ j : Fin (cfg.widths 1), |twoLayerReadoutW cfg hdepth θ c j| *
        |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)| ≤ Δ_perp) :
    ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), c ≠ y →
      γ₀ - 2 * Δ_perp ≤ vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c ∧
      (2 * Δ_perp < γ₀ → 0 < vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c) := by
  intro c hcy
  have hy := abs_sub_le_iff.mp ((anisotropic_twoLayer_valley_test_logit_transfer cfg hdepth θ x_tr x_test y).trans (hperp y))
  have hc := abs_sub_le_iff.mp ((anisotropic_twoLayer_valley_test_logit_transfer cfg hdepth θ x_tr x_test c).trans (hperp c))
  have hlb : γ₀ - 2 * Δ_perp ≤ vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c := by
    linarith [hy.2, hc.1, hmargin c hcy]
  exact ⟨hlb, fun _ => by linarith⟩

/-- **Two-Layer Anisotropic Valley Test-Margin Transfer (`anisotropic_twoLayer_valley_test_margin_transfer`)**:
Unites (a) componentwise logit transfer and (b) multiclass test-margin transfer across `.relu`/`.tanh`
and with/without bias. -/
theorem anisotropic_twoLayer_valley_test_margin_transfer
    (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1) (θ : VanillaParams cfg)
    (x_tr x_test : Fin (cfg.widths 0) → ℝ) :
    (∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
      |vanillaLogits cfg θ x_test c - vanillaLogits cfg θ x_tr c| ≤
        ∑ j : Fin (cfg.widths 1), |twoLayerReadoutW cfg hdepth θ c j| *
          |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)|) ∧
    (∀ (y : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) {γ₀ Δ_perp : ℝ},
      (∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), c ≠ y →
        γ₀ ≤ vanillaLogits cfg θ x_tr y - vanillaLogits cfg θ x_tr c) →
      (∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
        ∑ j : Fin (cfg.widths 1), |twoLayerReadoutW cfg hdepth θ c j| *
          |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)| ≤ Δ_perp) →
      ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), c ≠ y →
        γ₀ - 2 * Δ_perp ≤ vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c ∧
        (2 * Δ_perp < γ₀ → 0 < vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c)) :=
  ⟨anisotropic_twoLayer_valley_test_logit_transfer cfg hdepth θ x_tr x_test,
    fun y _ _ hm hp => anisotropic_twoLayer_valley_test_margin_lb cfg hdepth θ x_tr x_test y hm hp⟩

/-! ## Section 3: Arbitrary-Depth First-Layer Anisotropic Test Transfer -/

/-- Matrix `ℓ₁ → ℓ₁` operator norm `max_{col} ∑_r |W_{r, col}|` (`0` when `d_in = 0`). -/
def matrixColL1Norm {d_out d_in : ℕ} (W : Matrix (Fin d_out) (Fin d_in) ℝ) : ℝ :=
  Finset.univ.fold max 0 (fun col : Fin d_in => ∑ r : Fin d_out, |W r col|)

private lemma fold_max_zero_nonneg_and_le {α : Type*} [DecidableEq α] (S : Finset α) (f : α → ℝ) :
    0 ≤ S.fold max 0 f ∧ ∀ x ∈ S, f x ≤ S.fold max 0 f := by
  induction S using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.fold_insert ha]; refine ⟨le_max_of_le_right ih.1, fun x hx => ?_⟩
    rcases Finset.mem_insert.mp hx with rfl | hxs
    · exact le_max_left (f x) _
    · exact (ih.2 x hxs).trans (le_max_right (f a) _)

lemma matrixColL1Norm_nonneg {d_out d_in : ℕ} (W : Matrix (Fin d_out) (Fin d_in) ℝ) :
    0 ≤ matrixColL1Norm W := (fold_max_zero_nonneg_and_le Finset.univ _).1

lemma matrixColL1Norm_col_le {d_out d_in : ℕ} (W : Matrix (Fin d_out) (Fin d_in) ℝ) (col : Fin d_in) :
    (∑ r : Fin d_out, |W r col|) ≤ matrixColL1Norm W :=
  (fold_max_zero_nonneg_and_le Finset.univ (fun c : Fin d_in => ∑ r : Fin d_out, |W r c|)).2 col (Finset.mem_univ col)

lemma matrixColL1Norm_mulVec_l1_le {d_out d_in : ℕ} (W : Matrix (Fin d_out) (Fin d_in) ℝ) (δ : Fin d_in → ℝ) :
    ∑ r : Fin d_out, |∑ col : Fin d_in, W r col * δ col| ≤ matrixColL1Norm W * ∑ col : Fin d_in, |δ col| := by
  calc ∑ r : Fin d_out, |∑ col : Fin d_in, W r col * δ col|
      ≤ ∑ r : Fin d_out, ∑ col : Fin d_in, |W r col| * |δ col| :=
        Finset.sum_le_sum fun r _ => (Finset.abs_sum_le_sum_abs _ _).trans
          (le_of_eq (Finset.sum_congr rfl fun col _ => abs_mul (W r col) (δ col)))
    _ = ∑ col : Fin d_in, (∑ r : Fin d_out, |W r col|) * |δ col| := by
        rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun col _ => (Finset.sum_mul _ _ _).symm
    _ ≤ ∑ col : Fin d_in, matrixColL1Norm W * |δ col| := Finset.sum_le_sum fun col _ =>
        mul_le_mul_of_nonneg_right (matrixColL1Norm_col_le W col) (abs_nonneg _)
    _ = matrixColL1Norm W * ∑ col : Fin d_in, |δ col| := (Finset.mul_sum _ _ _).symm

/-- Upper-layer `ℓ₁` gain `C_head(θ) := ∏_{k : Fin cfg.depth} ‖(θ k.succ).W‖_{1 → 1}`,
depending strictly on upper-layer weights `(θ k.succ).W` and independent of `(θ 0).W` and biases. -/
def upperLayerL1Gain (cfg : VanillaModelConfig) (θ : VanillaParams cfg) : ℝ :=
  ∏ k : Fin cfg.depth, matrixColL1Norm (θ k.succ).W

lemma upperLayerL1Gain_nonneg (cfg : VanillaModelConfig) (θ : VanillaParams cfg) :
    0 ≤ upperLayerL1Gain cfg θ :=
  Finset.prod_nonneg fun k _ => matrixColL1Norm_nonneg (θ k.succ).W

lemma upperLayerL1Gain_congr_upper_weights (cfg : VanillaModelConfig) (θ₁ θ₂ : VanillaParams cfg)
    (hupper : ∀ k : Fin cfg.depth, (θ₁ k.succ).W = (θ₂ k.succ).W) :
    upperLayerL1Gain cfg θ₁ = upperLayerL1Gain cfg θ₂ := by
  unfold upperLayerL1Gain; exact Finset.prod_congr rfl fun k _ => by rw [hupper k]

/-- Arbitrary-depth output `ℓ₁` logit transfer bound factoring through first-layer transverse response. -/
theorem arbitraryDepth_logits_l1_sub_le (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x_tr x_test : Fin (cfg.widths 0) → ℝ) :
    ∑ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
        |vanillaLogits cfg θ x_test c - vanillaLogits cfg θ x_tr c| ≤
      upperLayerL1Gain cfg θ *
        ∑ j : Fin (cfg.widths 1), |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)| := by
  let S₀ : ℝ := ∑ j : Fin (cfg.widths 1),
    |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)|
  have hlayer : ∀ m : Fin (cfg.depth + 1),
      ∑ r : Fin (cfg.widths m.succ),
          |vanillaActivations cfg θ x_test m.succ r - vanillaActivations cfg θ x_tr m.succ r| ≤
        (∏ k ∈ Finset.univ.filter (fun k : Fin cfg.depth => k.val < m.val),
          matrixColL1Norm (θ k.succ).W) * S₀ := by
    intro m; induction m using Fin.induction with
    | zero =>
      rw [show Finset.univ.filter (fun k : Fin cfg.depth => k.val < (0 : Fin (cfg.depth + 1)).val) = ∅
        by ext k; simp, Finset.prod_empty, one_mul]
      exact Finset.sum_le_sum fun j _ => vanillaActivations_one_abs_sub_le cfg θ x_test x_tr j
    | succ k ih =>
      have hstep := (Finset.sum_le_sum fun r _ =>
        vanillaActivations_succ_abs_sub_le cfg θ x_test x_tr k.succ r).trans
        (matrixColL1Norm_mulVec_l1_le (θ k.succ).W _)
      have hfilt : Finset.univ.filter (fun q : Fin cfg.depth => q.val < (k.succ).val) =
          insert k (Finset.univ.filter (fun q : Fin cfg.depth => q.val < (k.castSucc).val)) := by
        ext q; simp only [Finset.mem_filter, Finset.mem_univ, Finset.mem_insert, true_and,
          Fin.ext_iff, Fin.val_succ, Fin.val_castSucc]; omega
      rw [hfilt, Finset.prod_insert (by simp)]
      exact (hstep.trans (mul_le_mul_of_nonneg_left ih (matrixColL1Norm_nonneg _))).trans_eq (by ring)
  have hlast := hlayer (Fin.last cfg.depth)
  rwa [show Finset.univ.filter (fun k : Fin cfg.depth => k.val < (Fin.last cfg.depth).val) =
    Finset.univ by ext k; simp] at hlast

/-- **Arbitrary-Depth First-Layer Kernel Invariance (`arbitraryDepth_firstLayer_kernel_invariance`)**:
If `x_test - x_tr ∈ ker((θ 0).W)`, then `vanillaLogits cfg θ x_test = vanillaLogits cfg θ x_tr`. -/
theorem arbitraryDepth_firstLayer_kernel_invariance (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x_tr x_test : Fin (cfg.widths 0) → ℝ)
    (hker : ∀ j : Fin (cfg.widths 1), ∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col) = 0) :
    vanillaLogits cfg θ x_test = vanillaLogits cfg θ x_tr := by
  funext c
  have hS0 : ∑ j : Fin (cfg.widths 1), |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)| = 0 :=
    Finset.sum_eq_zero fun j _ => by rw [hker j, abs_zero]
  have hsum := arbitraryDepth_logits_l1_sub_le cfg θ x_tr x_test; rw [hS0, mul_zero] at hsum
  exact sub_eq_zero.mp (abs_nonpos_iff.mp ((Finset.single_le_sum (fun _ _ => abs_nonneg _) (Finset.mem_univ c)).trans hsum))

/-- **Arbitrary-Depth Anisotropic First-Layer Test Transfer (`arbitraryDepth_anisotropic_firstLayer_test_transfer`)**:
For any depth, `.relu` or `.tanh`, with or without bias: (a) exact kernel invariance and
(b) quantitative logit transfer via `upperLayerL1Gain cfg θ` (independent of `(θ 0).W` and biases). -/
theorem arbitraryDepth_anisotropic_firstLayer_test_transfer
    (cfg : VanillaModelConfig) (θ : VanillaParams cfg) (x_tr x_test : Fin (cfg.widths 0) → ℝ) :
    ((∀ j : Fin (cfg.widths 1), ∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col) = 0) →
      vanillaLogits cfg θ x_test = vanillaLogits cfg θ x_tr) ∧
    (0 ≤ upperLayerL1Gain cfg θ ∧
      ∀ θ' : VanillaParams cfg, (∀ k : Fin cfg.depth, (θ' k.succ).W = (θ k.succ).W) →
        upperLayerL1Gain cfg θ' = upperLayerL1Gain cfg θ) ∧
    (∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
      |vanillaLogits cfg θ x_test c - vanillaLogits cfg θ x_tr c| ≤
        upperLayerL1Gain cfg θ *
          ∑ j : Fin (cfg.widths 1), |∑ col : Fin (cfg.widths 0), (θ 0).W j col * (x_test col - x_tr col)|) :=
  ⟨arbitraryDepth_firstLayer_kernel_invariance cfg θ x_tr x_test,
    ⟨upperLayerL1Gain_nonneg cfg θ, fun θ' h' => upperLayerL1Gain_congr_upper_weights cfg θ' θ h'⟩,
    fun c => (Finset.single_le_sum (fun _ _ => abs_nonneg _) (Finset.mem_univ c)).trans
      (arbitraryDepth_logits_l1_sub_le cfg θ x_tr x_test)⟩

/-! ## Section 4: Converse — Idiosyncratic Memorization Spike Fails Unseen Test Transfer -/

private lemma twoLayer_biasFree_vanillaLogits_eq (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hbias : cfg.useBias = false) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    vanillaLogits cfg θ x c =
      ∑ j : Fin (cfg.widths 1), twoLayerReadoutW cfg hdepth θ c j *
        cfg.activation.eval (∑ col : Fin (cfg.widths 0), (θ 0).W j col * x col) := by
  revert θ x c
  rcases cfg with ⟨d, widths, act, hd_in, hd_out, useBias⟩
  dsimp only at hdepth hbias; subst hdepth hbias; intro θ x c
  let cfg1 : VanillaModelConfig := ⟨1, widths, act, hd_in, hd_out, false⟩
  have hb0 : biasFactor cfg1 = 0 := by simp [cfg1, biasFactor]
  change vanillaActivations cfg1 θ x (1 : Fin 2).succ c = _
  rw [vanillaActivations_succ, hb0, zero_mul, add_zero]
  dsimp only [cfg1, dotProduct]; simp only [show ¬ ((1 : Fin 2).val < 1) by decide, ↓reduceIte]
  refine Finset.sum_congr rfl fun j _ => ?_; congr 1
  change vanillaActivations cfg1 θ x (0 : Fin 2).succ j = _
  rw [vanillaActivations_succ, hb0, zero_mul, add_zero]
  dsimp only [cfg1, dotProduct]; simp only [show (0 : Fin 2).val < 1 by decide, ↓reduceIte]
  change act.eval (∑ col : Fin (widths 0), (θ 0).W j col * vanillaActivations cfg1 θ x 0 col) = _
  simp only [vanillaActivations_zero]

/-- **Memorization Spike Converse (`memorization_spike_fails_unseen_test_transfer`)**:
In a bias-free (`cfg.useBias = false`) 2-layer (`cfg.depth = 1`) `.relu` or `.tanh` model
(`cfg.activation.eval 0 = 0`), if `x_tr = μ + ξ_tr` achieves margin `γ₀ > 0` purely via `ξ_tr`
(`(θ 0).W μ = 0`), then any unseen test draw `x_test = μ + ξ_test` with `(θ 0).W ξ_test = 0` has
`vanillaLogits cfg θ x_test = 0` and margin `0 < γ₀` (complete failure of positive margin transfer). -/
theorem memorization_spike_fails_unseen_test_transfer
    (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1) (hbias : cfg.useBias = false)
    (θ : VanillaParams cfg) (μ ξ_tr ξ_test : Fin (cfg.widths 0) → ℝ)
    (y : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) {γ₀ : ℝ} (hγ₀ : 0 < γ₀)
    (hmargin_tr : ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), c ≠ y →
      γ₀ ≤ vanillaLogits cfg θ (fun col => μ col + ξ_tr col) y -
        vanillaLogits cfg θ (fun col => μ col + ξ_tr col) c)
    (hμ : ∀ j : Fin (cfg.widths 1), ∑ col : Fin (cfg.widths 0), (θ 0).W j col * μ col = 0)
    (hξ_test : ∀ j : Fin (cfg.widths 1), ∑ col : Fin (cfg.widths 0), (θ 0).W j col * ξ_test col = 0) :
    let x_tr : Fin (cfg.widths 0) → ℝ := fun col => μ col + ξ_tr col
    let x_test : Fin (cfg.widths 0) → ℝ := fun col => μ col + ξ_test col
    cfg.activation.eval 0 = 0 ∧
    (∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
      vanillaLogits cfg θ x_tr c =
        ∑ j : Fin (cfg.widths 1), twoLayerReadoutW cfg hdepth θ c j *
          cfg.activation.eval (∑ col : Fin (cfg.widths 0), (θ 0).W j col * ξ_tr col)) ∧
    (∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), vanillaLogits cfg θ x_test c = 0) ∧
    (∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), c ≠ y →
      vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c = 0 ∧
      vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c < γ₀ ∧
      γ₀ ≤ (vanillaLogits cfg θ x_tr y - vanillaLogits cfg θ x_tr c) -
        (vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c)) := by
  intro x_tr x_test
  have hlin : ∀ (ξ : Fin (cfg.widths 0) → ℝ) (j : Fin (cfg.widths 1)),
      ∑ col : Fin (cfg.widths 0), (θ 0).W j col * (μ col + ξ col) =
        ∑ col : Fin (cfg.widths 0), (θ 0).W j col * ξ col := fun ξ j => by
    simp_rw [mul_add, Finset.sum_add_distrib, hμ j, zero_add]
  have htest_zero : ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))), vanillaLogits cfg θ x_test c = 0 := fun c => by
    rw [twoLayer_biasFree_vanillaLogits_eq cfg hdepth hbias θ x_test c]
    refine Finset.sum_eq_zero fun j _ => ?_; dsimp [x_test]; rw [hlin ξ_test j, hξ_test j, vanillaActivation_eval_zero, mul_zero]
  have htr_eq : ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
      vanillaLogits cfg θ x_tr c = ∑ j : Fin (cfg.widths 1), twoLayerReadoutW cfg hdepth θ c j *
        cfg.activation.eval (∑ col : Fin (cfg.widths 0), (θ 0).W j col * ξ_tr col) := fun c => by
    rw [twoLayer_biasFree_vanillaLogits_eq cfg hdepth hbias θ x_tr c]
    refine Finset.sum_congr rfl fun j _ => ?_; dsimp [x_tr]; rw [hlin ξ_tr j]
  refine ⟨vanillaActivation_eval_zero cfg.activation, htr_eq, htest_zero, fun c hcy => ?_⟩
  have hdiff0 : vanillaLogits cfg θ x_test y - vanillaLogits cfg θ x_test c = 0 := by
    rw [htest_zero y, htest_zero c, sub_zero]
  exact ⟨hdiff0, by rw [hdiff0]; exact hγ₀, by rw [hdiff0, sub_zero]; exact hmargin_tr c hcy⟩

end
end
end Paper.CoherentFitting
