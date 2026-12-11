module

public import Paper.Witnesses.TwoClassReLU.Setting.InitialWeights
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Validate.Corridor.StageArchitecture — Static Architecture & Initial Corridor

Constructs the concrete `VanillaStageArchitecture witnessSetting 1` (`nonvacuousWitnessArch`),
bijective parameter-to-feature isometry `witnessParamToFeat : VanillaParamSpace →ₗ[ℝ] ℝ^{10}`
(`featProj = (19 / 10) • witnessParamToFeat`), proves `nonvacuousWitnessArch.R_x = 3 / 4`,
`nonvacuousWitnessArch.U 0 = witnessU0`, and verifies initial corridor residence
`∀ s, nonvacuousWitnessArch.StageCorridor s witnessTheta0`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Parameter-to-Feature Isometry (`d_feat = 10`) -/

/-- Inverse of `witnessConeIdx : Fin 10 → VanillaParamIdx witnessSetting.model`. -/
def witnessParamIdxToFin (idx : VanillaParamIdx witnessSetting.model) : Fin 10 :=
  if idx.1.val = 0 then
    match idx.2 with
    | Sum.inl (r, _) => if r.val = 0 then 0 else 1
    | Sum.inr r => if r.val = 0 then 2 else 3
  else
    match idx.2 with
    | Sum.inl (c, j) =>
        if c.val = 0 then (if j.val = 0 then 4 else 5)
        else (if j.val = 0 then 6 else 7)
    | Sum.inr c => if c.val = 0 then 8 else 9

/-- Bijection between `VanillaParamIdx witnessSetting.model` and `Fin 10`. -/
def witnessParamIdxEquiv : VanillaParamIdx witnessSetting.model ≃ Fin 10 where
  toFun := witnessParamIdxToFin
  invFun := witnessConeIdx
  left_inv idx := by
    rcases idx with ⟨i, ⟨r, c⟩ | r⟩
    · fin_cases i <;> fin_cases r <;> fin_cases c <;> rfl
    · fin_cases i <;> fin_cases r <;> rfl
  right_inv k := by
    fin_cases k <;> rfl

/-- Linear isometric embedding `VanillaParamSpace witnessSetting.model →ₗ[ℝ] ℝ^{10}`. -/
def witnessParamToFeat :
    VanillaParamSpace witnessSetting.model →ₗ[ℝ] EuclideanSpace ℝ (Fin 10) where
  toFun v := WithLp.toLp 2 (fun k => v (witnessConeIdx k))
  map_add' _ _ := by ext k; rfl
  map_smul' _ _ := by ext k; rfl

lemma witnessParamToFeat_inner (u v : VanillaParamSpace witnessSetting.model) :
    inner ℝ (witnessParamToFeat u) (witnessParamToFeat v) = inner ℝ u v := by
  rw [PiLp.inner_apply, PiLp.inner_apply]
  exact Fintype.sum_equiv witnessParamIdxEquiv.symm _ _ fun _ => rfl

lemma witnessParamToFeat_norm (v : VanillaParamSpace witnessSetting.model) :
    ‖witnessParamToFeat v‖ = ‖v‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, witnessParamToFeat_inner]

lemma witness_euclid_norm_sq_eq (v : VanillaParamSpace witnessSetting.model) :
    ‖v‖ ^ 2 = ∑ k : Fin 10, (v (witnessConeIdx k)) ^ 2 := by
  rw [← witnessParamToFeat_norm, witnessEuclid_norm_sq]
  rfl

/-! ## Section 2: Swap Permutation Chain & `nonvacuousWitnessArch` -/

private lemma witness_fin_cast_val {a b : ℕ} (hab : a = b) (h : Fin a = Fin b) (x : Fin a) :
    (Equiv.cast h x).val = x.val := by
  subst hab; rfl

private lemma witness_hiddenLayerPerm_refl
    (j : Fin (witnessSetting.model.widths 1)) :
    hiddenLayerPerm (fun _ : Fin witnessSetting.model.depth => Equiv.refl _) 1 j = j := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (witnessSetting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (witnessSetting.model.depth + 2)).val < witnessSetting.model.depth + 1 := by
    decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply, Equiv.refl_apply]
  apply Fin.ext
  rw [witness_fin_cast_val (by rfl), witness_fin_cast_val (by rfl)]

private lemma witness_hiddenLayerPerm_swap
    (j : Fin (witnessSetting.model.widths 1)) :
    hiddenLayerPerm (twoLayer_swapPerm witnessSetting.model rfl rfl) 1 j =
      if j.val = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩ := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (witnessSetting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (witnessSetting.model.depth + 2)).val < witnessSetting.model.depth + 1 := by
    decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply]
  apply Fin.ext
  let idx : Fin witnessSetting.model.depth := ⟨(1 : Fin 3).val - 1, by omega⟩
  have hidx : idx.succ.castSucc = 1 := by ext; simp [idx]
  have hweq : witnessSetting.model.widths idx.succ.castSucc = witnessSetting.model.widths 1 := by
    rw [hidx]
  rw [witness_fin_cast_val hweq _ _]
  have hlhs :
      Equiv.cast (congrArg Fin hweq.symm) j = ⟨j.val, by rw [hweq]; exact j.isLt⟩ :=
    Fin.ext (witness_fin_cast_val hweq.symm _ j)
  rw [hlhs]
  dsimp [twoLayer_swapPerm]
  have hjlt : j.val < 2 := j.isLt
  rcases (by omega : j.val = 0 ∨ j.val = 1) with hj0 | hj1
  · have h0 : (⟨j.val, by rw [hweq]; exact j.isLt⟩ : Fin (witnessSetting.model.widths idx.succ.castSucc)) =
        ⟨0, by rw [hweq]; exact (by decide : 0 < witnessSetting.model.widths 1)⟩ := Fin.ext hj0
    erw [h0, Equiv.swap_apply_left]
    simp [hj0]
  · have h1 : (⟨j.val, by rw [hweq]; exact j.isLt⟩ : Fin (witnessSetting.model.widths idx.succ.castSucc)) =
        ⟨1, by rw [hweq]; exact (by decide : 1 < witnessSetting.model.widths 1)⟩ := Fin.ext hj1
    erw [h1, Equiv.swap_apply_right]
    simp [hj1]

/-- Combinatorial stage permutation chain (`perms 0 = S₂`, `perms 1 = ∅`). -/
def witnessChain : StagePartitionChain witnessSetting.model 1 where
  perms m :=
    if m = 0 then { fun _ => Equiv.refl _, twoLayer_swapPerm witnessSetting.model rfl rfl }
    else ∅
  h_antitone s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    intro π hπ
    have hne : (0 : Fin 1).succ ≠ (0 : Fin 2) := by decide
    simp only [hne, ↓reduceIte] at hπ
    exact False.elim hπ

/-- Concrete `VanillaStageArchitecture witnessSetting 1` (`K = 1`, `k_copy = 2`, `.relu`,
`R_par = 10`, `δ_tube = 1/100`, `ε_split = 1/200`, `γ₀ = 71/100`, `γ_mem = 0`, 20-inequality
linear box cone `witnessInBoxCone`, `featProj = (19/10) • witnessParamToFeat`). -/
def nonvacuousWitnessArch : VanillaStageArchitecture witnessSetting 1 where
  chain := witnessChain
  p_blk := 1
  hp_blk := by decide
  k_copy := 2
  hk_copy := by decide
  d_feat := 10
  featProj := fun _ => (19 / 10 : ℝ) • witnessParamToFeat
  R_par := 10
  hR_par_pos := by norm_num
  InForwardCone := fun _ => witnessInBoxCone
  δ_tube := fun _ => 1 / 100
  hδ_tube0_pos := by norm_num
  hδ_tube_nn _ := by norm_num
  hδ_tube_mono _ := le_rfl
  ε_split := fun _ => 1 / 200
  hε_split_pos _ := by norm_num
  γ₀ := 71 / 100
  hγ₀_pos := by norm_num
  γ_mem := 0
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := ⟨fun j => ⟨j.val, j.isLt⟩, fun _ _ h => Fin.ext (Fin.mk.inj h)⟩
  b_coh := EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hb_coh_pos := by
    rw [witness_single_norm, abs_one]
    exact zero_lt_one
  layout := twoLayer_k2_layout witnessSetting.model rfl
  hlayout_ℓ0 := twoLayer_k2_layout_ℓ0 witnessSetting.model rfl
  hlayout_perm s r j₁ j₂ := by
    have hs : s = 0 := Subsingleton.elim s 0
    have hr : r = 0 := Subsingleton.elim r 0
    subst hs hr
    by_cases hj : j₁ = j₂
    · subst hj
      refine ⟨fun _ => Equiv.refl _, ?_, witness_hiddenLayerPerm_refl _⟩
      dsimp [witnessChain]
      exact Or.inl rfl
    · refine ⟨twoLayer_swapPerm witnessSetting.model rfl rfl, ?_, ?_⟩
      · dsimp [witnessChain]
        exact Or.inr rfl
      · rw [witness_hiddenLayerPerm_swap]
        dsimp [StageCopyLayout.layer0CopyIdx, twoLayer_k2_layout, Fin.cast]
        fin_cases j₁ <;> fin_cases j₂
        · exact absurd rfl hj
        · rfl
        · rfl
        · exact absurd rfl hj
  w_bar := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  u_coarse := fun _ => 0
  v₀ := fun _ => 0
  Δv := fun _ => 0
  horth_split _ := inner_zero_left _
  splitPair := fun _ => (0, 1)
  hsplitPair_perm s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    refine ⟨twoLayer_swapPerm witnessSetting.model rfl rfl, ?_, ?_⟩
    · dsimp [witnessChain]; exact Or.inr rfl
    · rw [witness_hiddenLayerPerm_swap]; rfl
  cleanPool := fun _ => witnessCleanPool
  posClass := fun _ => 0
  negClass := fun _ => 1
  noisyPool := witnessNoisyPool
  noisyPosClass := 1
  noisyNegClass := 0

/-! ## Section 3: Subspace Identification, `R_x = 3 / 4` & Initial Corridor Residence -/

lemma witness_arch_U0_eq : nonvacuousWitnessArch.U 0 = witnessU0 := by
  ext v
  change v ∈ permFixedSubspace (witnessChain.perms 0) ↔ v ∈ witnessU0
  rw [mem_permFixedSubspace, twoLayer_swapU0_perm_iff]
  constructor
  · intro hv
    exact hv (twoLayer_swapPerm witnessSetting.model rfl rfl) (by dsimp [witnessChain]; exact Or.inr rfl)
  · intro hv π hπ
    dsimp [witnessChain] at hπ
    rcases hπ with rfl | rfl
    · ext ⟨i, s⟩
      have h0 : ∀ t, hiddenLayerPerm (fun _ : Fin witnessSetting.model.depth => Equiv.refl _) t =
          Equiv.refl _ := fun t => by
        have ht := t.isLt; dsimp [witnessSetting, witnessModel] at ht
        rcases (by omega : t.val = 0 ∨ t.val = 1 ∨ t.val = 2) with ht0 | ht1 | ht2
        · obtain rfl : t = 0 := Fin.ext ht0
          exact hiddenLayerPerm_zero _
        · obtain rfl : t = 1 := Fin.ext ht1
          ext j; exact congrArg Fin.val (witness_hiddenLayerPerm_refl j)
        · obtain rfl : t = Fin.last 2 := Fin.ext ht2
          exact hiddenLayerPerm_last _
      rcases s with ⟨r, c⟩ | r
      · change v ⟨i, Sum.inl ((hiddenLayerPerm _ i.succ).symm r,
            (hiddenLayerPerm _ i.castSucc).symm c)⟩ = v ⟨i, Sum.inl (r, c)⟩
        erw [h0, h0]; rfl
      · change v ⟨i, Sum.inr ((hiddenLayerPerm _ i.succ).symm r)⟩ = v ⟨i, Sum.inr r⟩
        erw [h0]; rfl
    · exact hv

lemma witness_featProj_norm (s : Fin 1) (v : VanillaParamSpace witnessSetting.model) :
    ‖nonvacuousWitnessArch.featProj s v‖ = (19 / 10 : ℝ) * ‖v‖ := by
  change ‖(19 / 10 : ℝ) • witnessParamToFeat v‖ = (19 / 10 : ℝ) * ‖v‖
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num), witnessParamToFeat_norm]

lemma witness_featProj_sub_norm (s : Fin 1) (u v : VanillaParamSpace witnessSetting.model) :
    ‖nonvacuousWitnessArch.featProj s u - nonvacuousWitnessArch.featProj s v‖ =
      (19 / 10 : ℝ) * ‖u - v‖ := by
  rw [← map_sub, witness_featProj_norm]

lemma witness_arch_featProj_inner (s : Fin 1) (u v : VanillaParamSpace witnessSetting.model) :
    inner ℝ (witnessParamToFeat u) (nonvacuousWitnessArch.featProj s v) =
      (19 / 10 : ℝ) * inner ℝ u v := by
  change inner ℝ (witnessParamToFeat u) ((19 / 10 : ℝ) • witnessParamToFeat v) = _
  rw [real_inner_smul_right, witnessParamToFeat_inner]

lemma witness_input_norm_eq (u : Fin 256) :
    ‖vanillaDatasetInputEuclid witnessSetting u‖ = witnessX u 0 := by
  have hsq : ‖vanillaDatasetInputEuclid witnessSetting u‖ ^ 2 = (witnessX u 0) ^ 2 := by
    rw [witnessEuclid_norm_sq]
    change ∑ i : Fin 1, (vanillaDatasetInputEuclid witnessSetting u).ofLp i ^ 2 = (witnessX u 0) ^ 2
    rw [Fin.sum_univ_one]; rfl
  have hpos : 0 ≤ witnessX u 0 := by
    dsimp [witnessX, witnessProtoX]
    split_ifs <;> norm_num
  have h2 := congrArg Real.sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hpos] at h2

lemma witness_R_x_eq : nonvacuousWitnessArch.R_x = 3 / 4 := by
  change witnessSetting.R_x = 3 / 4
  unfold VanillaSetting.R_x
  refine le_antisymm ?_ ?_
  · refine Finset.sup'_le _ _ fun u _ => ?_
    rw [witness_input_norm_eq u]
    dsimp [witnessX, witnessProtoX]
    split_ifs <;> norm_num
  · have h128 : ‖vanillaDatasetInputEuclid witnessSetting ⟨128, by decide⟩‖ = 3 / 4 := by
      rw [witness_input_norm_eq]
      dsimp [witnessX, witnessProto, witnessProtoX]
    rw [← h128]
    exact Finset.le_sup' (f := fun u => ‖vanillaDatasetInputEuclid witnessSetting u‖)
      (Finset.mem_univ _)

private lemma witnessSeedEps_bounds : 0 < witnessSeedEps ∧ witnessSeedEps ≤ 1 / 1000 := by
  dsimp [witnessSeedEps]
  constructor <;> norm_num

lemma witness_theta0_inBoxCone : witnessInBoxCone witnessTheta0 := by
  intro r
  have heps := witnessSeedEps_bounds
  dsimp [witnessConeCoord, witnessConeVec, witnessConeThresh]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
  have hk_box : ∀ k' : Fin 10,
      (witnessBoxBounds k').1 ≤ vanillaParamsToEuclid witnessTheta0 (witnessConeIdx k') ∧
      vanillaParamsToEuclid witnessTheta0 (witnessConeIdx k') ≤ (witnessBoxBounds k').2 := fun k' => by
    fin_cases k' <;>
      dsimp [vanillaParamsToEuclid, witnessBoxBounds, witnessConeIdx, witnessTheta0] <;>
      norm_num <;> constructor <;> linarith [heps.1, heps.2]
  set k : Fin 10 := ⟨r.val / 2, by omega⟩
  have hcap_pos : ∀ k' : Fin 10, 0 < witnessConeGradCap k' := fun k' => by
    fin_cases k' <;> dsimp [witnessConeGradCap] <;> norm_num
  have hk_pos : 0 < witnessConeGradCap k := hcap_pos k
  split_ifs with hmod
  · rw [one_div, inv_mul_eq_div]
    exact div_le_div_of_nonneg_right (hk_box k).1 hk_pos.le
  · rw [neg_div,
      show (-1 / witnessConeGradCap k) * vanillaParamsToEuclid witnessTheta0 (witnessConeIdx k) =
        -(vanillaParamsToEuclid witnessTheta0 (witnessConeIdx k) / witnessConeGradCap k) by ring]
    exact neg_le_neg (div_le_div_of_nonneg_right (hk_box k).2 hk_pos.le)

lemma witness_theta0_inParamBall : nonvacuousWitnessArch.InParamBall witnessTheta0 := by
  dsimp [VanillaStageArchitecture.InParamBall, nonvacuousWitnessArch]
  have heps := witnessSeedEps_bounds
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 10), witness_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 10,
      (vanillaParamsToEuclid witnessTheta0 (witnessConeIdx k)) ^ 2 ≤ 1 / 2 := fun k => by
    fin_cases k <;>
      dsimp [vanillaParamsToEuclid, witnessConeIdx, witnessTheta0] <;>
      norm_num <;> nlinarith [heps.1, heps.2]
  calc ∑ k : Fin 10, (vanillaParamsToEuclid witnessTheta0 (witnessConeIdx k)) ^ 2
      ≤ ∑ _k : Fin 10, (1 / 2 : ℝ) := Finset.sum_le_sum fun k _ => hcoord k
    _ = 5 := by simp; norm_num
    _ ≤ 10 ^ 2 := by norm_num

lemma witness_theta0_inStageTube : nonvacuousWitnessArch.InStageTube 0 witnessTheta0 := by
  dsimp [VanillaStageArchitecture.InStageTube, nonvacuousWitnessArch]
  change ‖Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U 0)
      (vanillaParamsToEuclid witnessTheta0)‖ ≤ 1 / 100
  rw [witness_arch_U0_eq]
  have hsym_mem : vanillaParamsToEuclid witnessThetaSym ∈ witnessU0 :=
    ⟨fun _ => rfl, rfl, fun _ => rfl⟩
  have hnear :
      ‖Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid witnessTheta0)‖ ≤
        ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym‖ :=
    starProjection_nearest_mem witnessU0 (vanillaParamsToEuclid witnessTheta0)
      (vanillaParamsToEuclid witnessThetaSym) hsym_mem
  refine hnear.trans ?_
  have heps := witnessSeedEps_bounds
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 / 100), witness_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 10,
      ((vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym)
          (witnessConeIdx k)) ^ 2 ≤ witnessSeedEps ^ 2 := fun k => by
    fin_cases k <;>
      simp only [PiLp.sub_apply] <;>
      dsimp [vanillaParamsToEuclid, witnessConeIdx, witnessTheta0, witnessThetaSym] <;>
      norm_num <;> nlinarith [heps.1]
  calc ∑ k : Fin 10,
        ((vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym)
          (witnessConeIdx k)) ^ 2
      ≤ ∑ _k : Fin 10, witnessSeedEps ^ 2 := Finset.sum_le_sum fun k _ => hcoord k
    _ = 10 * witnessSeedEps ^ 2 := by simp
    _ ≤ 10 * (1 / 1000 : ℝ) ^ 2 := by nlinarith [heps.1, heps.2]
    _ ≤ (1 / 100 : ℝ) ^ 2 := by norm_num

lemma witness_hθ0_corridor : ∀ s : Fin 1, nonvacuousWitnessArch.StageCorridor s witnessTheta0 := by
  intro s
  have hs : s = 0 := Subsingleton.elim s 0
  subst hs
  exact ⟨witness_theta0_inParamBall, witness_theta0_inStageTube, witness_theta0_inBoxCone⟩

end
end
end Paper.CoherentFitting
