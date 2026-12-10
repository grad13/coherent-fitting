module

public import Paper.Vanilla.Optimizer
public import Paper.Math.Core.Primitives
public import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.UnitSlices — CE Logit Sensitivity, Activation Bounds & First-Layer Unit Slices

Provides concrete, assumption-free microscopic lemmas directly on `VanillaSetting` and
`VanillaParams setting.model`:
1. `vanillaCELogitGrad_abs_le_one`, `vanillaCELogitGrad_l1_le_two`, and
   `vanillaCELogitGrad_sq_sum_le_two`: uniform `L^∞`, `L^1`, and `L^2` bounds on the multiclass
   cross-entropy logit gradient from `vanillaCELoss_properties`;
2. `vanillaActivation_abs_eval_le` & `vanillaActivation_abs_deriv_le_one`: uniform `|σ(z)| ≤ |z|`
   and `|σ'(z)| ≤ 1` bounds across both `.relu` and `.tanh`;
3. `vanillaFirstLayerUnitWeight`, `vanillaFirstLayerUnitBias`, `vanillaFirstLayerUnitGrad`,
   `vanillaFirstLayerUnitBiasGrad`, `vanillaFirstLayerPairHalfDiff`, and their 1-step
   `vanillaCESGDStep` laws and `orthCompl` split-energy bound.
-/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma euclidSpace_norm_sq_eq_sum {ι : Type*} [Fintype ι] (u : EuclideanSpace ℝ ι) :
    ‖u‖ ^ 2 = ∑ i : ι, (u i) ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  change u i * u i = (u i) ^ 2
  exact (sq (u i)).symm

/-- Uniform bounded logit sensitivity `|∂ L_CE(z, y) / ∂ z_c| ≤ 1` for multiclass cross-entropy,
derived directly from `vanillaCELoss_properties` (`0 < vanillaSoftmax z c` and `∑ k, p_k = 1`). -/
theorem vanillaCELogitGrad_abs_le_one {C : ℕ} (z : Fin C → ℝ) (y c : Fin C) :
    |vanillaCELogitGrad z y c| ≤ 1 := by
  obtain ⟨_, ⟨hsm_pos, hsm_sum⟩, _⟩ := vanillaCELoss_properties z y
  have hpos : 0 < vanillaSoftmax z c := hsm_pos c
  have hle1 : vanillaSoftmax z c ≤ 1 := by
    calc vanillaSoftmax z c
        ≤ ∑ k : Fin C, vanillaSoftmax z k :=
          Finset.single_le_sum (fun k _ => (hsm_pos k).le) (Finset.mem_univ c)
      _ = 1 := hsm_sum
  unfold vanillaCELogitGrad
  split_ifs <;> rw [abs_le] <;> constructor <;> linarith

/-- Class-count-independent `L^1` bound `∑ c, |vanillaCELogitGrad z y c| ≤ 2` for multiclass
cross-entropy, derived directly from `vanillaCELoss_properties`. -/
theorem vanillaCELogitGrad_l1_le_two {C : ℕ} (z : Fin C → ℝ) (y : Fin C) :
    ∑ c : Fin C, |vanillaCELogitGrad z y c| ≤ 2 := by
  obtain ⟨_, ⟨hsm_pos, hsm_sum⟩, _⟩ := vanillaCELoss_properties z y
  have hpy_le1 : vanillaSoftmax z y ≤ 1 := by
    calc vanillaSoftmax z y
        ≤ ∑ k : Fin C, vanillaSoftmax z k :=
          Finset.single_le_sum (fun k _ => (hsm_pos k).le) (Finset.mem_univ y)
      _ = 1 := hsm_sum
  have herase : ∑ c ∈ Finset.univ.erase y, |vanillaCELogitGrad z y c| = 1 - vanillaSoftmax z y := by
    have hpt : ∀ c ∈ Finset.univ.erase y, |vanillaCELogitGrad z y c| = vanillaSoftmax z c := by
      intro c hc
      have hne : c ≠ y := (Finset.mem_erase.mp hc).1
      unfold vanillaCELogitGrad
      simp only [hne, ↓reduceIte, sub_zero]
      exact abs_of_pos (hsm_pos c)
    rw [Finset.sum_congr rfl hpt]
    have hsplit := Finset.add_sum_erase Finset.univ (vanillaSoftmax z) (Finset.mem_univ y)
    linarith
  have hy_abs : |vanillaCELogitGrad z y y| = 1 - vanillaSoftmax z y := by
    unfold vanillaCELogitGrad
    simp only [↓reduceIte]
    rw [abs_of_nonpos (sub_nonpos.mpr hpy_le1)]
    ring
  rw [← Finset.add_sum_erase Finset.univ (fun c => |vanillaCELogitGrad z y c|) (Finset.mem_univ y),
    hy_abs, herase]
  linarith [(hsm_pos y).le]

/-- Class-count-independent `L^2` bound `∑ c, (vanillaCELogitGrad z y c)^2 ≤ 2` for multiclass
cross-entropy. -/
theorem vanillaCELogitGrad_sq_sum_le_two {C : ℕ} (z : Fin C → ℝ) (y : Fin C) :
    ∑ c : Fin C, (vanillaCELogitGrad z y c) ^ 2 ≤ 2 := by
  have hpt : ∀ c : Fin C, (vanillaCELogitGrad z y c) ^ 2 ≤ |vanillaCELogitGrad z y c| := by
    intro c
    have h1 : |vanillaCELogitGrad z y c| ≤ 1 := vanillaCELogitGrad_abs_le_one z y c
    have h0 : 0 ≤ |vanillaCELogitGrad z y c| := abs_nonneg _
    calc (vanillaCELogitGrad z y c) ^ 2
        = |vanillaCELogitGrad z y c| ^ 2 := (sq_abs _).symm
      _ ≤ |vanillaCELogitGrad z y c| * 1 := by nlinarith
      _ = |vanillaCELogitGrad z y c| := mul_one _
  exact (Finset.sum_le_sum fun c _ => hpt c).trans (vanillaCELogitGrad_l1_le_two z y)

/-- Uniform `|act.eval z| ≤ |z|` bound across both `VanillaActivation.relu` and `.tanh`. -/
theorem vanillaActivation_abs_eval_le (act : VanillaActivation) (z : ℝ) :
    |act.eval z| ≤ |z| := by
  cases act with
  | relu =>
    change |Paper.Vanilla.relu z| ≤ |z|
    unfold Paper.Vanilla.relu
    rcases le_total 0 z with hz | hz
    · rw [max_eq_left hz]
    · rw [max_eq_right hz, abs_zero]
      exact abs_nonneg z
  | tanh =>
    change |Real.tanh z| ≤ |z|
    have hderiv : ∀ t ∈ (Set.univ : Set ℝ),
        HasDerivWithinAt Real.tanh (1 - (Real.tanh t) ^ 2) Set.univ t := by
      intro t _
      exact (vanillaActivation_deriv_spec.1 t).hasDerivWithinAt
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
      hderiv hbound convex_univ (Set.mem_univ (0 : ℝ)) (Set.mem_univ z)
    simpa [Real.tanh_zero, Real.norm_eq_abs, one_mul] using hmv

/-- Uniform derivative bound `|act.deriv z| ≤ 1` across both `VanillaActivation.relu` and `.tanh`. -/
theorem vanillaActivation_abs_deriv_le_one (act : VanillaActivation) (z : ℝ) :
    |act.deriv z| ≤ 1 := by
  cases act with
  | relu =>
    change |if 0 < z then (1 : ℝ) else 0| ≤ 1
    split_ifs <;> norm_num
  | tanh =>
    change |1 - (Real.tanh z) ^ 2| ≤ 1
    have hpos : 0 < 1 - (Real.tanh z) ^ 2 := by
      have hdef : 1 - (Real.tanh z) ^ 2 = 1 / (Real.cosh z) ^ 2 := by
        have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
        rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]
        congr 1
        linarith [Real.cosh_sq_sub_sinh_sq z]
      rw [hdef]
      exact div_pos one_pos (sq_pos_of_pos (Real.cosh_pos z))
    rw [abs_of_pos hpos]
    linarith [sq_nonneg (Real.tanh z)]

/-- Concrete first-layer unit weight vector: row `j` of `(θ 0).W` in `ℝ^{widths 0}`. -/
def vanillaFirstLayerUnitWeight (setting : VanillaSetting)
    (j : Fin (setting.model.widths 1)) (θ : VanillaParams setting.model) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  WithLp.toLp 2 (fun c => (θ 0).W j c)

/-- Concrete first-layer unit mini-batch gradient: row `j` of `(vanillaMiniBatchCEGrad ... 0).W`. -/
def vanillaFirstLayerUnitGrad (setting : VanillaSetting)
    (j : Fin (setting.model.widths 1))
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  WithLp.toLp 2 (fun c => (vanillaMiniBatchCEGrad setting B θ 0).W j c)

/-- Concrete first-layer unit bias `(θ 0).b j`. -/
def vanillaFirstLayerUnitBias (setting : VanillaSetting)
    (j : Fin (setting.model.widths 1)) (θ : VanillaParams setting.model) : ℝ :=
  (θ 0).b j

/-- Concrete first-layer unit mini-batch bias gradient `(vanillaMiniBatchCEGrad ... 0).b j`. -/
def vanillaFirstLayerUnitBiasGrad (setting : VanillaSetting)
    (j : Fin (setting.model.widths 1))
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) : ℝ :=
  (vanillaMiniBatchCEGrad setting B θ 0).b j

/-- Exact 1-step vanilla CE-SGD update law on row `j` of the first-layer weight matrix `(θ 0).W`. -/
theorem vanillaFirstLayerUnitWeight_step_eq (setting : VanillaSetting)
    (j : Fin (setting.model.widths 1))
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    vanillaFirstLayerUnitWeight setting j (vanillaCESGDStep setting B θ) =
      vanillaFirstLayerUnitWeight setting j θ -
        setting.opt.η • vanillaFirstLayerUnitGrad setting j B θ := by
  ext c
  rfl

/-- Symmetric half-difference `(1 / 2) • (w_{j₁} - w_{j₂})` between two rows of `(θ 0).W`. -/
def vanillaFirstLayerPairHalfDiff (setting : VanillaSetting)
    (j₁ j₂ : Fin (setting.model.widths 1)) (θ : VanillaParams setting.model) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  (1 / 2 : ℝ) •
    (vanillaFirstLayerUnitWeight setting j₁ θ - vanillaFirstLayerUnitWeight setting j₂ θ)

/-- Exact 1-step linear CE-SGD update law for the first-layer row half-difference `Δw`. -/
theorem vanillaFirstLayerPairHalfDiff_step_eq (setting : VanillaSetting)
    (j₁ j₂ : Fin (setting.model.widths 1))
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    vanillaFirstLayerPairHalfDiff setting j₁ j₂ (vanillaCESGDStep setting B θ) =
      vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ -
        setting.opt.η •
          ((1 / 2 : ℝ) •
            (vanillaFirstLayerUnitGrad setting j₁ B θ -
              vanillaFirstLayerUnitGrad setting j₂ B θ)) := by
  unfold vanillaFirstLayerPairHalfDiff
  rw [vanillaFirstLayerUnitWeight_step_eq, vanillaFirstLayerUnitWeight_step_eq]
  module

/-- For any subspace `U` of `VanillaParamSpace setting.model` whose vectors equate rows `j₁` and `j₂`
of the first-layer weight matrix, the split energy `2 * ‖Δw(θ)‖^2` is bounded above by the squared
orthogonal-complement distance `‖θ_E - P_U θ_E‖^2` in full parameter space. -/
theorem vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl
    (setting : VanillaSetting)
    (U : Submodule ℝ (VanillaParamSpace setting.model))
    [U.HasOrthogonalProjection]
    (j₁ j₂ : Fin (setting.model.widths 1))
    (hU_sym : ∀ v ∈ U, ∀ c : Fin (setting.model.widths 0),
      (euclidToVanillaParams v 0).W j₁ c = (euclidToVanillaParams v 0).W j₂ c)
    (θ : VanillaParams setting.model) :
    2 * ‖vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ‖ ^ 2 ≤
      ‖vanillaParamsToEuclid θ -
        (U.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace setting.model)‖ ^ 2 := by
  by_cases hjeq : j₁ = j₂
  · subst hjeq
    have hzero : vanillaFirstLayerPairHalfDiff setting j₁ j₁ θ = 0 := by
      ext c
      simp [vanillaFirstLayerPairHalfDiff]
    rw [hzero, norm_zero]
    simp
  · let θ_E : VanillaParamSpace setting.model := vanillaParamsToEuclid θ
    let p : VanillaParamSpace setting.model := (U.starProjection θ_E : VanillaParamSpace setting.model)
    let idx1 : Fin (setting.model.widths 0) → VanillaParamIdx setting.model :=
      fun c => ⟨0, Sum.inl (j₁, c)⟩
    let idx2 : Fin (setting.model.widths 0) → VanillaParamIdx setting.model :=
      fun c => ⟨0, Sum.inl (j₂, c)⟩
    have hinj1 : Function.Injective idx1 := by
      intro c₁ c₂ h
      have h' := eq_of_heq (Sigma.mk.inj h).2
      exact (Prod.ext_iff.mp (Sum.inl.inj h')).2
    have hinj2 : Function.Injective idx2 := by
      intro c₁ c₂ h
      have h' := eq_of_heq (Sigma.mk.inj h).2
      exact (Prod.ext_iff.mp (Sum.inl.inj h')).2
    let S₁ : Finset (VanillaParamIdx setting.model) := Finset.univ.image idx1
    let S₂ : Finset (VanillaParamIdx setting.model) := Finset.univ.image idx2
    have hdisj : Disjoint S₁ S₂ := by
      rw [Finset.disjoint_left]
      intro x hx1 hx2
      rcases Finset.mem_image.mp hx1 with ⟨c₁, _, rfl⟩
      rcases Finset.mem_image.mp hx2 with ⟨c₂, _, h_eq⟩
      have h' := eq_of_heq (Sigma.mk.inj h_eq).2
      exact hjeq (Prod.ext_iff.mp (Sum.inl.inj h')).1.symm
    have hp_mem : p ∈ U := U.starProjection_apply_mem θ_E
    have hcoord_eq : ∀ c : Fin (setting.model.widths 0), p (idx1 c) = p (idx2 c) := fun c =>
      hU_sym p hp_mem c
    have hlhs :
        2 * ‖vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ‖ ^ 2 =
          ∑ c : Fin (setting.model.widths 0),
            2 * (((θ 0).W j₁ c - (θ 0).W j₂ c) / 2) ^ 2 := by
      rw [euclidSpace_norm_sq_eq_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      change 2 * ((1 / 2 : ℝ) * ((θ 0).W j₁ c - (θ 0).W j₂ c)) ^ 2 = _
      ring
    have hrhs_sub :
        ∑ c : Fin (setting.model.widths 0),
            ((θ_E - p) (idx1 c) ^ 2 + (θ_E - p) (idx2 c) ^ 2) ≤
          ‖θ_E - p‖ ^ 2 := by
      rw [euclidSpace_norm_sq_eq_sum]
      have hsum1 : (∑ c : Fin (setting.model.widths 0), (θ_E - p) (idx1 c) ^ 2) =
          ∑ idx ∈ S₁, (θ_E - p) idx ^ 2 := by
        symm
        exact Finset.sum_image (fun c₁ _ c₂ _ h => hinj1 h)
      have hsum2 : (∑ c : Fin (setting.model.widths 0), (θ_E - p) (idx2 c) ^ 2) =
          ∑ idx ∈ S₂, (θ_E - p) idx ^ 2 := by
        symm
        exact Finset.sum_image (fun c₁ _ c₂ _ h => hinj2 h)
      rw [Finset.sum_add_distrib, hsum1, hsum2, ← Finset.sum_union hdisj]
      exact Finset.sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _
    have hpt : ∀ c : Fin (setting.model.widths 0),
        2 * (((θ 0).W j₁ c - (θ 0).W j₂ c) / 2) ^ 2 ≤
          (θ_E - p) (idx1 c) ^ 2 + (θ_E - p) (idx2 c) ^ 2 := by
      intro c
      have h1 : (θ_E - p) (idx1 c) = (θ 0).W j₁ c - p (idx1 c) := rfl
      have h2 : (θ_E - p) (idx2 c) = (θ 0).W j₂ c - p (idx1 c) := by
        change θ_E (idx2 c) - p (idx2 c) = (θ 0).W j₂ c - p (idx1 c)
        rw [hcoord_eq c]
        rfl
      rw [h1, h2]
      linarith [sq_nonneg ((θ 0).W j₁ c + (θ 0).W j₂ c - 2 * p (idx1 c))]
    calc 2 * ‖vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ‖ ^ 2
        = ∑ c : Fin (setting.model.widths 0),
            2 * (((θ 0).W j₁ c - (θ 0).W j₂ c) / 2) ^ 2 := hlhs
      _ ≤ ∑ c : Fin (setting.model.widths 0),
            ((θ_E - p) (idx1 c) ^ 2 + (θ_E - p) (idx2 c) ^ 2) :=
          Finset.sum_le_sum fun c _ => hpt c
      _ ≤ ‖θ_E - p‖ ^ 2 := hrhs_sub

end
end
end Paper.Vanilla
