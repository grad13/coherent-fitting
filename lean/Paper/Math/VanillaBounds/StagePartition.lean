module

public import Paper.Math.VanillaBounds.PermEquivariance
public import Paper.Math.VanillaBounds.SubsetMarginAndSlices
public import Paper.Math.DynamicEoS.SubspaceTubeProjection
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.StagePartition — Finite Dataset `R_x` & Combinatorial Stage Partition Chains

Provides:
- `VanillaInputEuclid`, `VanillaOutputEuclid`, `vanillaDatasetInputEuclid`
- Computed dataset input norm cap `VanillaSetting.R_x` with `R_x_nonneg` and `dataset_input_norm_le_R_x`
- `HiddenPermFamily`, `permFixedSubspace`, `permFixedSubspace_antitone`, and `StagePartitionChain`
- Unconditional permutation-equivariance theorems for `vanillaLogits`, `vanillaSampleCEGrad`,
  `vanillaEuclidMiniBatchCEGrad`, `orthComplProj`, `vanillaLogitJacobianCol`, and layer-0 rows.
-/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Euclidean Input/Output Spaces and Computed Dataset Norm Bound `R_x` -/

/-- First-layer input Euclidean space `ℝ^{d_in}` of `setting.model`. -/
abbrev VanillaInputEuclid (setting : VanillaSetting) : Type :=
  EuclideanSpace ℝ (Fin (setting.model.widths 0))

/-- Output logit Euclidean space `ℝ^{d_out}` of `setting.model`. -/
abbrev VanillaOutputEuclid (setting : VanillaSetting) : Type :=
  EuclideanSpace ℝ (Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))

/-- Finite dataset inputs `setting.data.X` lifted to `VanillaInputEuclid setting`. -/
def vanillaDatasetInputEuclid (setting : VanillaSetting)
    (u : Fin setting.data.n_samples) : VanillaInputEuclid setting :=
  WithLp.toLp 2 (setting.data.X u)

/-- Computed dataset input Euclidean norm ceiling `R_x = max_u ‖X u‖₂`, using
`setting.data.hn_samples : 2 ≤ setting.data.n_samples`. -/
def VanillaSetting.R_x (setting : VanillaSetting) : ℝ :=
  Finset.univ.sup'
    ⟨⟨0, by have := setting.data.hn_samples; omega⟩, Finset.mem_univ _⟩
    (fun u => ‖vanillaDatasetInputEuclid setting u‖)

lemma VanillaSetting.dataset_input_norm_le_R_x (setting : VanillaSetting)
    (u : Fin setting.data.n_samples) :
    ‖vanillaDatasetInputEuclid setting u‖ ≤ setting.R_x :=
  Finset.le_sup' (f := fun u => ‖vanillaDatasetInputEuclid setting u‖) (Finset.mem_univ u)

lemma VanillaSetting.R_x_nonneg (setting : VanillaSetting) :
    0 ≤ setting.R_x :=
  (norm_nonneg _).trans
    (setting.dataset_input_norm_le_R_x ⟨0, by have := setting.data.hn_samples; omega⟩)

/-! ## Hidden-Unit Permutation Families & Combinatorial Stage Partition Chains -/

/-- A family of hidden-layer neuron permutations for `cfg : VanillaModelConfig`, matching the
exact permutation tuple type in `PermEquivariance.lean`. -/
abbrev HiddenPermFamily (cfg : VanillaModelConfig) : Type :=
  Set (∀ m : Fin cfg.depth, Equiv.Perm (Fin (cfg.widths m.succ.castSucc)))

/-- Fixed-point linear subspace `Fix(P) = {v | ∀ π ∈ P, paramPermEquiv π v = v}` of a hidden-unit
permutation family `P`. -/
def permFixedSubspace {cfg : VanillaModelConfig} (P : HiddenPermFamily cfg) :
    Submodule ℝ (VanillaParamSpace cfg) where
  carrier := {v | ∀ π ∈ P, paramPermEquiv π v = v}
  zero_mem' := by
    intro π _
    exact map_zero (paramPermEquiv π)
  add_mem' := by
    intro u v hu hv π hπ
    rw [map_add, hu π hπ, hv π hπ]
  smul_mem' := by
    intro c v hv π hπ
    rw [map_smul, hv π hπ]

@[simp]
lemma mem_permFixedSubspace {cfg : VanillaModelConfig} {P : HiddenPermFamily cfg}
    {v : VanillaParamSpace cfg} :
    v ∈ permFixedSubspace P ↔ ∀ π ∈ P, paramPermEquiv π v = v :=
  Iff.rfl

lemma permFixedSubspace_antitone {cfg : VanillaModelConfig} {P₁ P₂ : HiddenPermFamily cfg}
    (h : P₂ ⊆ P₁) :
    permFixedSubspace P₁ ≤ permFixedSubspace P₂ :=
  fun _ hv π hπ => hv π (h hπ)

/-- Combinatorial chain of hidden-unit permutation families `perms 0 ⊇ perms 1 ⊇ ... ⊇ perms K`,
generating nested Kronecker symmetry subspaces `U 0 ≤ U 1 ≤ ... ≤ U K`. -/
structure StagePartitionChain (cfg : VanillaModelConfig) (K : ℕ) where
  perms : Fin (K + 1) → HiddenPermFamily cfg
  h_antitone : ∀ s : Fin K, perms s.succ ⊆ perms s.castSucc

/-- Stage-`m` symmetry subspace `U m = Fix(perms m)` derived from `chain`. -/
def StagePartitionChain.U {cfg : VanillaModelConfig} {K : ℕ}
    (chain : StagePartitionChain cfg K) (m : Fin (K + 1)) :
    Submodule ℝ (VanillaParamSpace cfg) :=
  permFixedSubspace (chain.perms m)

/-- Nesting `U s.castSucc ≤ U s.succ` derived directly from `chain.h_antitone`. -/
lemma StagePartitionChain.h_nested {cfg : VanillaModelConfig} {K : ℕ}
    (chain : StagePartitionChain cfg K) (s : Fin K) :
    chain.U s.castSucc ≤ chain.U s.succ :=
  permFixedSubspace_antitone (chain.h_antitone s)

/-! ## Unconditional Permutation Equivariance & Subspace Invariance -/

private lemma vanillaParamsToEuclid_euclid_roundtrip {cfg : VanillaModelConfig}
    (v : VanillaParamSpace cfg) :
    vanillaParamsToEuclid (euclidToVanillaParams v) = v := by
  ext ⟨i, ⟨r, c⟩ | r⟩ <;> rfl

private lemma euclid_vanillaParamsToEuclid_roundtrip {cfg : VanillaModelConfig}
    (θ : VanillaParams cfg) :
    euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by
  funext i
  dsimp [euclidToVanillaParams, vanillaParamsToEuclid]
  rfl

/-- Output logits are invariant under any hidden-layer neuron permutation `π`. -/
lemma vanillaLogits_perm_invariant {cfg : VanillaModelConfig}
    (π : ∀ m : Fin cfg.depth, Equiv.Perm (Fin (cfg.widths m.succ.castSucc)))
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    vanillaLogits cfg
        (euclidToVanillaParams (paramPermEquiv π (vanillaParamsToEuclid θ))) x =
      vanillaLogits cfg θ x := by
  funext c
  change vanillaActivations cfg
      (euclidToVanillaParams (paramPermEquiv π (vanillaParamsToEuclid θ))) x
      (Fin.last (cfg.depth + 1)) c =
    vanillaActivations cfg θ x (Fin.last (cfg.depth + 1)) c
  rw [vanillaActivations_perm_equivariant, hiddenLayerPerm_last]
  rfl

/-- Per-sample cross-entropy gradient is equivariant under any hidden-layer permutation `π`. -/
theorem vanillaSampleCEGrad_perm_equivariant (setting : VanillaSetting)
    (π : ∀ m : Fin setting.model.depth, Equiv.Perm (Fin (setting.model.widths m.succ.castSucc)))
    (u : Fin setting.data.n_samples) (θ : VanillaParams setting.model) :
    vanillaParamsToEuclid
        (vanillaSampleCEGrad setting u
          (euclidToVanillaParams (paramPermEquiv π (vanillaParamsToEuclid θ)))) =
      paramPermEquiv π (vanillaParamsToEuclid (vanillaSampleCEGrad setting u θ)) := by
  unfold vanillaSampleCEGrad
  rw [vanillaLogits_perm_invariant]
  exact vanillaBackpropGrad_perm_equivariant setting.model π θ (setting.data.X u)
    (vanillaCELogitGrad (vanillaLogits setting.model θ (setting.data.X u)) (setting.data.Y u))

/-- Per-sample cross-entropy gradient at any point in `permFixedSubspace P` stays in
`permFixedSubspace P`. -/
theorem vanillaSampleCEGrad_mem_permFixedSubspace (setting : VanillaSetting)
    (P : HiddenPermFamily setting.model) (u : Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (hθ : vanillaParamsToEuclid θ ∈ permFixedSubspace P) :
    vanillaParamsToEuclid (vanillaSampleCEGrad setting u θ) ∈ permFixedSubspace P := by
  intro π hπ
  have hfix : paramPermEquiv π (vanillaParamsToEuclid θ) = vanillaParamsToEuclid θ := hθ π hπ
  have heq := vanillaSampleCEGrad_perm_equivariant setting π u θ
  rw [hfix, euclid_vanillaParamsToEuclid_roundtrip] at heq
  exact heq.symm

/-- Mini-batch Euclidean cross-entropy gradient at any point in `permFixedSubspace P` stays in
`permFixedSubspace P`. -/
theorem vanillaEuclidMiniBatchCEGrad_mem_permFixedSubspace (setting : VanillaSetting)
    (P : HiddenPermFamily setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (v : VanillaParamSpace setting.model)
    (hv : v ∈ permFixedSubspace P) :
    vanillaEuclidMiniBatchCEGrad setting B v ∈ permFixedSubspace P := by
  have hdecomp :
      vanillaEuclidMiniBatchCEGrad setting B v =
        (setting.opt.batchSize : ℝ)⁻¹ •
          ∑ m : Fin setting.opt.batchSize,
            vanillaParamsToEuclid
              (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v)) := by
    ext ⟨i, s⟩
    cases s with
    | inl rc =>
      rcases rc with ⟨r, c⟩
      change (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ m : Fin setting.opt.batchSize,
            (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v) i).W r c =
        ((setting.opt.batchSize : ℝ)⁻¹ •
          ∑ m : Fin setting.opt.batchSize,
            vanillaParamsToEuclid
              (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v))) ⟨i, Sum.inl (r, c)⟩
      simp [WithLp.ofLp_sum, vanillaParamsToEuclid]
    | inr r =>
      change (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ m : Fin setting.opt.batchSize,
            (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v) i).b r =
        ((setting.opt.batchSize : ℝ)⁻¹ •
          ∑ m : Fin setting.opt.batchSize,
            vanillaParamsToEuclid
              (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v))) ⟨i, Sum.inr r⟩
      simp [WithLp.ofLp_sum, vanillaParamsToEuclid]
  rw [hdecomp]
  refine (permFixedSubspace P).smul_mem _ ((permFixedSubspace P).sum_mem fun m _ => ?_)
  refine vanillaSampleCEGrad_mem_permFixedSubspace setting P (B m) (euclidToVanillaParams v) ?_
  rwa [vanillaParamsToEuclid_euclid_roundtrip]

/-- Unconditional vanishing of the transverse mini-batch CE gradient on `permFixedSubspace P`:
`P_{Fix(P)}^⊥ g(P_{Fix(P)} v) = 0`. -/
theorem orthComplProj_vanillaEuclidMiniBatchCEGrad_proj_eq_zero (setting : VanillaSetting)
    (P : HiddenPermFamily setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (v : VanillaParamSpace setting.model) :
    Paper.Math.DynamicEoS.orthComplProj (permFixedSubspace P)
      (vanillaEuclidMiniBatchCEGrad setting B ((permFixedSubspace P).starProjection v)) = 0 := by
  have hg :
      vanillaEuclidMiniBatchCEGrad setting B ((permFixedSubspace P).starProjection v) ∈
        permFixedSubspace P :=
    vanillaEuclidMiniBatchCEGrad_mem_permFixedSubspace setting P B _
      ((permFixedSubspace P).starProjection_apply_mem v)
  have hle :
      ‖Paper.Math.DynamicEoS.orthComplProj (permFixedSubspace P)
          (vanillaEuclidMiniBatchCEGrad setting B ((permFixedSubspace P).starProjection v))‖ ≤
        ‖vanillaEuclidMiniBatchCEGrad setting B ((permFixedSubspace P).starProjection v) -
          vanillaEuclidMiniBatchCEGrad setting B ((permFixedSubspace P).starProjection v)‖ :=
    starProjection_nearest_mem (permFixedSubspace P) _ _ hg
  rw [sub_self, norm_zero] at hle
  exact norm_eq_zero.mp (le_antisymm hle (norm_nonneg _))

/-- Logit-Jacobian column evaluated at any point in `permFixedSubspace P` stays in
`permFixedSubspace P`. -/
theorem vanillaLogitJacobianCol_mem_permFixedSubspace (setting : VanillaSetting)
    (P : HiddenPermFamily setting.model)
    (θ : VanillaParams setting.model)
    (hθ : vanillaParamsToEuclid θ ∈ permFixedSubspace P)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    vanillaLogitJacobianCol setting θ j ∈ permFixedSubspace P := by
  intro π hπ
  have hfix : paramPermEquiv π (vanillaParamsToEuclid θ) = vanillaParamsToEuclid θ := hθ π hπ
  have heq := vanillaLogitJacobianCol_perm_equivariant setting π θ j
  rw [hfix, euclid_vanillaParamsToEuclid_roundtrip] at heq
  exact heq.symm

/-- Logit-Jacobian column evaluated at the orthogonal projection `P_{Fix(P)} v` stays in
`permFixedSubspace P`. -/
theorem vanillaLogitJacobianCol_proj_mem_permFixedSubspace (setting : VanillaSetting)
    (P : HiddenPermFamily setting.model)
    (v : VanillaParamSpace setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    vanillaLogitJacobianCol setting
        (euclidToVanillaParams ((permFixedSubspace P).starProjection v)) j ∈
      permFixedSubspace P := by
  refine vanillaLogitJacobianCol_mem_permFixedSubspace setting P _ ?_ j
  rw [vanillaParamsToEuclid_euclid_roundtrip]
  exact (permFixedSubspace P).starProjection_apply_mem v

/-! ## Layer-0 Row Equality on `permFixedSubspace` -/

/-- If `v ∈ permFixedSubspace P` and some `π ∈ P` maps layer-0 row `j₁` to `j₂` under
`hiddenLayerPerm π 1`, then rows `j₁` and `j₂` of `(euclidToVanillaParams v 0).W` agree
entrywise. -/
lemma layer0_row_eq_of_mem_permFixedSubspace {cfg : VanillaModelConfig}
    {P : HiddenPermFamily cfg} {v : VanillaParamSpace cfg}
    (hv : v ∈ permFixedSubspace P)
    {j₁ j₂ : Fin (cfg.widths 1)}
    (hπ : ∃ π ∈ P, hiddenLayerPerm π 1 j₁ = j₂)
    (c : Fin (cfg.widths 0)) :
    (euclidToVanillaParams v 0).W j₁ c = (euclidToVanillaParams v 0).W j₂ c := by
  rcases hπ with ⟨π, hπP, hmap⟩
  have hfix := congr_arg (fun w : VanillaParamSpace cfg => w ⟨0, Sum.inl (j₂, c)⟩) (hv π hπP)
  have hsymm : (hiddenLayerPerm π (0 : Fin (cfg.depth + 1)).succ).symm j₂ = j₁ := by
    change (hiddenLayerPerm π 1).symm j₂ = j₁
    exact (hiddenLayerPerm π 1).symm_apply_eq.mpr hmap.symm
  have h0 : (hiddenLayerPerm π (0 : Fin (cfg.depth + 1)).castSucc).symm c = c := by
    change (hiddenLayerPerm π 0).symm c = c
    rw [hiddenLayerPerm_zero]
    rfl
  change v ⟨0, Sum.inl ((hiddenLayerPerm π (0 : Fin (cfg.depth + 1)).succ).symm j₂,
      (hiddenLayerPerm π (0 : Fin (cfg.depth + 1)).castSucc).symm c)⟩ =
    v ⟨0, Sum.inl (j₂, c)⟩ at hfix
  rw [hsymm, h0] at hfix
  exact hfix

/-- Euclidean row-slice version of `layer0_row_eq_of_mem_permFixedSubspace`. -/
lemma euclidLayerRowSlice_layer0_eq_of_mem_permFixedSubspace {cfg : VanillaModelConfig}
    {P : HiddenPermFamily cfg} {v : VanillaParamSpace cfg}
    (hv : v ∈ permFixedSubspace P)
    {j₁ j₂ : Fin (cfg.widths 1)}
    (hπ : ∃ π ∈ P, hiddenLayerPerm π 1 j₁ = j₂) :
    euclidLayerRowSlice cfg 0 j₁ v = euclidLayerRowSlice cfg 0 j₂ v := by
  ext c
  exact layer0_row_eq_of_mem_permFixedSubspace hv hπ c

end
end
end Paper.Vanilla
