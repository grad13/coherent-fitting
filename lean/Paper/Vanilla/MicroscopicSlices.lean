module

public import Paper.Vanilla.Optimizer
public import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Tactic

/-!
# Paper.Vanilla.MicroscopicSlices — Bounded CE Logit Sensitivity & First-Layer Matrix-Row Slices

Provides concrete, assumption-free microscopic lemmas directly on `VanillaSetting` and
`VanillaParams setting.model`:
1. `vanillaCELogitGrad_abs_le_one`: uniform `L^∞` bound `|vanillaCELogitGrad z y c| ≤ 1`
   on the multiclass cross-entropy logit gradient from `vanillaCELoss_properties`;
2. `vanillaFirstLayerUnitWeight` & `vanillaFirstLayerUnitGrad`: concrete extraction of row `j`
   of the first-layer weight matrix `(θ 0).W` and mini-batch gradient `(vanillaMiniBatchCEGrad ... 0).W`;
3. `vanillaFirstLayerUnitWeight_step_eq`: exact 1-step `vanillaCESGDStep` law on `(θ 0).W j`;
4. `vanillaFirstLayerPairHalfDiff` & `vanillaFirstLayerPairHalfDiff_step_eq`: symmetric half-difference
   `Δw = (1/2) • (w_{j₁} - w_{j₂})` and its exact linear `vanillaCESGDStep` law;
5. `vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl`: deterministic coordinate-projection bound
   `2 * ‖Δw(θ)‖^2 ≤ ‖θ_E - P_U θ_E‖^2` for any subspace `U` invariant under swapping rows `j₁, j₂`
   of the first-layer weight matrix.
-/

namespace Paper.Shared

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma euclidSpace_norm_sq_eq_sum {ι : Type*} [Fintype ι] (u : EuclideanSpace ℝ ι) :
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
end Paper.Shared
