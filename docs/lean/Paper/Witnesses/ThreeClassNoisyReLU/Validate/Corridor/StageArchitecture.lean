module

public import Paper.Witnesses.ThreeClassNoisyReLU.Setting.InitialWeights
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.StageArchitecture — Static Architecture & Initial Corridor

Constructs the concrete `VanillaStageArchitecture witness2Setting 1` (`witness2Arch`), bijective
parameter-to-feature isometry `witness2ParamToFeat : VanillaParamSpace →ₗ[ℝ] ℝ^{13}`
(`featProj = (19 / 10) • witness2ParamToFeat`), proves `witness2_R_x_eq : witness2Setting.R_x = 3 / 4`,
`witness2_arch_U0_eq : witness2Arch.U 0 = witness2U0`, box-coordinate extraction
`witness2_inBoxCone_coord`, and initial corridor residence `witness2_hθ0_corridor`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Parameter-to-Feature Isometry (`d_feat = 13`) -/

/-- Inverse of `witness2ConeIdx : Fin 13 → VanillaParamIdx witness2Setting.model`. -/
def witness2ParamIdxToFin (idx : VanillaParamIdx witness2Setting.model) : Fin 13 :=
  if idx.1.val = 0 then
    match idx.2 with
    | Sum.inl (r, _) => if r.val = 0 then 0 else 1
    | Sum.inr r => if r.val = 0 then 2 else 3
  else
    match idx.2 with
    | Sum.inl (c, j) =>
        if c.val = 0 then (if j.val = 0 then 4 else 5)
        else if c.val = 1 then (if j.val = 0 then 6 else 7)
        else (if j.val = 0 then 8 else 9)
    | Sum.inr c => if c.val = 0 then 10 else if c.val = 1 then 11 else 12

/-- Bijection between `VanillaParamIdx witness2Setting.model` and `Fin 13`. -/
def witness2ParamIdxEquiv : VanillaParamIdx witness2Setting.model ≃ Fin 13 where
  toFun := witness2ParamIdxToFin
  invFun := witness2ConeIdx
  left_inv idx := by
    rcases idx with ⟨i, ⟨r, c⟩ | r⟩
    · fin_cases i <;> fin_cases r <;> fin_cases c <;> rfl
    · fin_cases i <;> fin_cases r <;> rfl
  right_inv k := by fin_cases k <;> rfl

/-- Linear isometric embedding `VanillaParamSpace witness2Setting.model →ₗ[ℝ] ℝ^{13}`. -/
def witness2ParamToFeat :
    VanillaParamSpace witness2Setting.model →ₗ[ℝ] EuclideanSpace ℝ (Fin 13) where
  toFun v := WithLp.toLp 2 (fun k => v (witness2ConeIdx k))
  map_add' _ _ := by ext k; rfl
  map_smul' _ _ := by ext k; rfl

lemma witness2ParamToFeat_inner (u v : VanillaParamSpace witness2Setting.model) :
    inner ℝ (witness2ParamToFeat u) (witness2ParamToFeat v) = inner ℝ u v := by
  rw [PiLp.inner_apply, PiLp.inner_apply]
  exact Fintype.sum_equiv witness2ParamIdxEquiv.symm _ _ fun _ => rfl

lemma witness2ParamToFeat_norm (v : VanillaParamSpace witness2Setting.model) :
    ‖witness2ParamToFeat v‖ = ‖v‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, witness2ParamToFeat_inner]

lemma witness2_euclid_norm_sq_eq (v : VanillaParamSpace witness2Setting.model) :
    ‖v‖ ^ 2 = ∑ k : Fin 13, (v (witness2ConeIdx k)) ^ 2 := by
  rw [← witness2ParamToFeat_norm, witnessEuclid_norm_sq]; rfl

/-! ## Section 2: Swap Permutation Chain & `witness2Arch` -/

private lemma witness2_fin_cast_val {a b : ℕ} (hab : a = b) (h : Fin a = Fin b) (x : Fin a) :
    (Equiv.cast h x).val = x.val := by subst hab; rfl

private lemma witness2_hiddenLayerPerm_refl
    (j : Fin (witness2Setting.model.widths 1)) :
    hiddenLayerPerm (fun _ : Fin witness2Setting.model.depth => Equiv.refl _) 1 j = j := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (witness2Setting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (witness2Setting.model.depth + 2)).val < witness2Setting.model.depth + 1 := by
    decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply, Equiv.refl_apply]
  exact Fin.ext (by rw [witness2_fin_cast_val (by rfl), witness2_fin_cast_val (by rfl)])

private lemma witness2_hiddenLayerPerm_swap
    (j : Fin (witness2Setting.model.widths 1)) :
    hiddenLayerPerm (twoLayer_swapPerm witness2Setting.model rfl rfl) 1 j =
      if j.val = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩ := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (witness2Setting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (witness2Setting.model.depth + 2)).val < witness2Setting.model.depth + 1 := by
    decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply]
  apply Fin.ext
  let idx : Fin witness2Setting.model.depth := ⟨(1 : Fin 3).val - 1, by omega⟩
  have hidx : idx.succ.castSucc = 1 := by ext; simp [idx]
  have hweq : witness2Setting.model.widths idx.succ.castSucc = witness2Setting.model.widths 1 := by
    rw [hidx]
  rw [witness2_fin_cast_val hweq _ _]
  have hlhs :
      Equiv.cast (congrArg Fin hweq.symm) j = ⟨j.val, by rw [hweq]; exact j.isLt⟩ :=
    Fin.ext (witness2_fin_cast_val hweq.symm _ j)
  rw [hlhs]
  dsimp [twoLayer_swapPerm]
  have hjlt : j.val < 2 := j.isLt
  rcases (by omega : j.val = 0 ∨ j.val = 1) with hj0 | hj1
  · have h0 : (⟨j.val, by rw [hweq]; exact j.isLt⟩ : Fin (witness2Setting.model.widths idx.succ.castSucc)) =
        ⟨0, by rw [hweq]; exact (by decide : 0 < witness2Setting.model.widths 1)⟩ := Fin.ext hj0
    erw [h0, Equiv.swap_apply_left]
    simp [hj0]
  · have h1 : (⟨j.val, by rw [hweq]; exact j.isLt⟩ : Fin (witness2Setting.model.widths idx.succ.castSucc)) =
        ⟨1, by rw [hweq]; exact (by decide : 1 < witness2Setting.model.widths 1)⟩ := Fin.ext hj1
    erw [h1, Equiv.swap_apply_right]
    simp [hj1]

/-- Combinatorial stage permutation chain (`perms 0 = S₂`, `perms 1 = ∅`). -/
def witness2Chain : StagePartitionChain witness2Setting.model 1 where
  perms m :=
    if m = 0 then { fun _ => Equiv.refl _, twoLayer_swapPerm witness2Setting.model rfl rfl }
    else ∅
  h_antitone s := by
    have hs : s = 0 := Subsingleton.elim s 0; subst hs; intro π hπ
    have hne : (0 : Fin 1).succ ≠ (0 : Fin 2) := by decide
    simp only [hne, ↓reduceIte] at hπ; exact False.elim hπ

/-- Concrete `VanillaStageArchitecture witness2Setting 1` (`K = 1`, `p_blk = 1`, `k_copy = 2`,
`d_feat = 13`, `.relu`, `R_par = 12`, `δ_tube = 1 / 100`, `ε_split = 1 / 200`, `γ₀ = 3 / 4`,
`γ_mem = 0`, 26-inequality linear box cone `witness2InBoxCone`,
`featProj = (19 / 10) • witness2ParamToFeat`). -/
def witness2Arch : VanillaStageArchitecture witness2Setting 1 where
  chain := witness2Chain
  p_blk := 1
  hp_blk := by decide
  k_copy := 2
  hk_copy := by decide
  d_feat := 13
  featProj := fun _ => (19 / 10 : ℝ) • witness2ParamToFeat
  R_par := 12
  hR_par_pos := by norm_num
  InForwardCone := fun _ => witness2InBoxCone
  δ_tube := fun _ => 1 / 100
  hδ_tube0_pos := by norm_num
  hδ_tube_nn _ := by norm_num
  hδ_tube_mono _ := le_rfl
  ε_split := fun _ => 1 / 200
  hε_split_pos _ := by norm_num
  γ₀ := 3 / 4
  hγ₀_pos := by norm_num
  γ_mem := 0
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := ⟨fun j => ⟨j.val, j.isLt⟩, fun _ _ h => Fin.ext (Fin.mk.inj h)⟩
  b_coh := EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hb_coh_pos := by rw [witness_single_norm, abs_one]; exact zero_lt_one
  layout := twoLayer_k2_layout witness2Setting.model rfl
  hlayout_ℓ0 := twoLayer_k2_layout_ℓ0 witness2Setting.model rfl
  hlayout_perm s r j₁ j₂ := by
    have hs : s = 0 := Subsingleton.elim s 0
    have hr : r = 0 := Subsingleton.elim r 0
    subst hs hr
    by_cases hj : j₁ = j₂
    · subst hj
      refine ⟨fun _ => Equiv.refl _, ?_, witness2_hiddenLayerPerm_refl _⟩
      dsimp [witness2Chain]; exact Or.inl rfl
    · refine ⟨twoLayer_swapPerm witness2Setting.model rfl rfl, ?_, ?_⟩
      · dsimp [witness2Chain]; exact Or.inr rfl
      · rw [witness2_hiddenLayerPerm_swap]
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
    have hs : s = 0 := Subsingleton.elim s 0; subst hs
    refine ⟨twoLayer_swapPerm witness2Setting.model rfl rfl, ?_, ?_⟩
    · dsimp [witness2Chain]; exact Or.inr rfl
    · rw [witness2_hiddenLayerPerm_swap]; rfl
  cleanPool := fun _ => witness2CleanPool
  posClass := fun _ => 0
  negClass := fun _ => 1
  noisyPool := witness2NoisyPool
  noisyPosClass := 2
  noisyNegClass := 0

/-! ## Section 3: Subspace Identification, `R_x`, Box Extraction & Initial Corridor Residence -/

lemma witness2_arch_U0_eq : witness2Arch.U 0 = witness2U0 := by
  ext v
  change v ∈ permFixedSubspace (witness2Chain.perms 0) ↔ v ∈ witness2U0
  rw [mem_permFixedSubspace, twoLayer_swapU0_perm_iff]
  constructor
  · intro hv
    exact hv (twoLayer_swapPerm witness2Setting.model rfl rfl)
      (by dsimp [witness2Chain]; exact Or.inr rfl)
  · intro hv π hπ
    dsimp [witness2Chain] at hπ
    rcases hπ with rfl | rfl
    · ext ⟨i, s⟩
      have h0 : ∀ t, hiddenLayerPerm (fun _ : Fin witness2Setting.model.depth => Equiv.refl _) t =
          Equiv.refl _ := fun t => by
        have ht := t.isLt; dsimp [witness2Setting, witness2Model] at ht
        rcases (by omega : t.val = 0 ∨ t.val = 1 ∨ t.val = 2) with ht0 | ht1 | ht2
        · obtain rfl : t = 0 := Fin.ext ht0; exact hiddenLayerPerm_zero _
        · obtain rfl : t = 1 := Fin.ext ht1
          ext j; exact congrArg Fin.val (witness2_hiddenLayerPerm_refl j)
        · obtain rfl : t = Fin.last 2 := Fin.ext ht2; exact hiddenLayerPerm_last _
      rcases s with ⟨r, c⟩ | r
      · change v ⟨i, Sum.inl ((hiddenLayerPerm _ i.succ).symm r,
            (hiddenLayerPerm _ i.castSucc).symm c)⟩ = v ⟨i, Sum.inl (r, c)⟩
        erw [h0, h0]; rfl
      · change v ⟨i, Sum.inr ((hiddenLayerPerm _ i.succ).symm r)⟩ = v ⟨i, Sum.inr r⟩
        erw [h0]; rfl
    · exact hv

lemma witness2_featProj_norm (s : Fin 1) (v : VanillaParamSpace witness2Setting.model) :
    ‖witness2Arch.featProj s v‖ = (19 / 10 : ℝ) * ‖v‖ := by
  change ‖(19 / 10 : ℝ) • witness2ParamToFeat v‖ = (19 / 10 : ℝ) * ‖v‖
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num), witness2ParamToFeat_norm]

lemma witness2_featProj_sub_norm (s : Fin 1) (u v : VanillaParamSpace witness2Setting.model) :
    ‖witness2Arch.featProj s u - witness2Arch.featProj s v‖ = (19 / 10 : ℝ) * ‖u - v‖ := by
  rw [← map_sub, witness2_featProj_norm]

lemma witness2_featProj_inner (s : Fin 1) (u v : VanillaParamSpace witness2Setting.model) :
    inner ℝ (witness2ParamToFeat u) (witness2Arch.featProj s v) = (19 / 10 : ℝ) * inner ℝ u v := by
  change inner ℝ (witness2ParamToFeat u) ((19 / 10 : ℝ) • witness2ParamToFeat v) = _
  rw [real_inner_smul_right, witness2ParamToFeat_inner]

lemma witness2_input_norm_eq (u : Fin 256) :
    ‖vanillaDatasetInputEuclid witness2Setting u‖ = witness2X u 0 := by
  have hsq : ‖vanillaDatasetInputEuclid witness2Setting u‖ ^ 2 = (witness2X u 0) ^ 2 := by
    rw [witnessEuclid_norm_sq]
    change ∑ i : Fin 1, (vanillaDatasetInputEuclid witness2Setting u).ofLp i ^ 2 =
      (witness2X u 0) ^ 2
    rw [Fin.sum_univ_one]; rfl
  have hpos : 0 ≤ witness2X u 0 := by dsimp [witness2X, witness2ProtoX]; split_ifs <;> norm_num
  have h2 := congrArg Real.sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hpos] at h2

lemma witness2_R_x_eq : witness2Setting.R_x = 3 / 4 := by
  unfold VanillaSetting.R_x
  refine le_antisymm ?_ ?_
  · refine Finset.sup'_le _ _ fun u _ => ?_
    rw [witness2_input_norm_eq u]; dsimp [witness2X, witness2ProtoX]; split_ifs <;> norm_num
  · have h128 : ‖vanillaDatasetInputEuclid witness2Setting ⟨128, by decide⟩‖ = 3 / 4 := by
      rw [witness2_input_norm_eq]; dsimp [witness2X, witness2Proto, witness2ProtoX]
    rw [← h128]
    exact Finset.le_sup' (f := fun u => ‖vanillaDatasetInputEuclid witness2Setting u‖)
      (Finset.mem_univ _)

lemma witness2_arch_R_x_eq : witness2Arch.R_x = 3 / 4 := witness2_R_x_eq

/-- Extract the coordinate box interval `(witness2BoxBounds k).1 ≤ θ_k ≤ (witness2BoxBounds k).2`
from the 26-inequality linear box cone `witness2InBoxCone`. -/
lemma witness2_inBoxCone_coord (θ : VanillaParams witness2Setting.model)
    (hcone : witness2InBoxCone θ) (k : Fin 13) :
    (witness2BoxBounds k).1 ≤ vanillaParamsToEuclid θ (witness2ConeIdx k) ∧
      vanillaParamsToEuclid θ (witness2ConeIdx k) ≤ (witness2BoxBounds k).2 := by
  have hcap_pos : 0 < witness2ConeGradCap k := by
    fin_cases k <;> dsimp [witness2ConeGradCap] <;> norm_num
  have hlo := hcone ⟨2 * k.val, by omega⟩; have hhi := hcone ⟨2 * k.val + 1, by omega⟩
  dsimp [witness2ConeCoord, witness2ConeVec, witness2ConeThresh] at hlo hhi
  rw [show (⟨(2 * k.val) / 2, by omega⟩ : Fin 13) = k from Fin.ext (by simp),
    show (2 * k.val) % 2 = 0 by omega] at hlo
  rw [show (⟨(2 * k.val + 1) / 2, by omega⟩ : Fin 13) = k from Fin.ext (by simp; omega),
    show (2 * k.val + 1) % 2 = 1 by omega] at hhi
  simp only [one_ne_zero, ↓reduceIte] at hlo hhi
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right,
    one_div, inv_mul_eq_div, div_le_div_iff_of_pos_right hcap_pos] at hlo
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right,
    show (-1 / witness2ConeGradCap k) * vanillaParamsToEuclid θ (witness2ConeIdx k) =
      -(vanillaParamsToEuclid θ (witness2ConeIdx k)) / witness2ConeGradCap k by ring,
    div_le_div_iff_of_pos_right hcap_pos] at hhi
  exact ⟨hlo, by linarith⟩

private lemma witness2SeedEps_bounds : 0 < witness2SeedEps ∧ witness2SeedEps ≤ 1 / 1000 := by
  dsimp [witness2SeedEps]; constructor <;> norm_num

lemma witness2_theta0_inBoxCone : witness2InBoxCone witness2Theta0 := by
  intro r
  have heps := witness2SeedEps_bounds
  dsimp [witness2ConeCoord, witness2ConeVec, witness2ConeThresh]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
  have hk_box : ∀ k' : Fin 13,
      (witness2BoxBounds k').1 ≤ vanillaParamsToEuclid witness2Theta0 (witness2ConeIdx k') ∧
      vanillaParamsToEuclid witness2Theta0 (witness2ConeIdx k') ≤ (witness2BoxBounds k').2 := fun k' => by
    fin_cases k' <;>
      dsimp [vanillaParamsToEuclid, witness2BoxBounds, witness2ConeIdx, witness2Theta0] <;>
      norm_num <;> constructor <;> linarith [heps.1, heps.2]
  set k : Fin 13 := ⟨r.val / 2, by omega⟩
  have hcap_pos : ∀ k' : Fin 13, 0 < witness2ConeGradCap k' := fun k' => by
    fin_cases k' <;> dsimp [witness2ConeGradCap] <;> norm_num
  have hk_pos : 0 < witness2ConeGradCap k := hcap_pos k
  split_ifs with hmod
  · rw [one_div, inv_mul_eq_div]
    exact div_le_div_of_nonneg_right (hk_box k).1 hk_pos.le
  · rw [neg_div,
      show (-1 / witness2ConeGradCap k) * vanillaParamsToEuclid witness2Theta0 (witness2ConeIdx k) =
        -(vanillaParamsToEuclid witness2Theta0 (witness2ConeIdx k) / witness2ConeGradCap k) by ring]
    exact neg_le_neg (div_le_div_of_nonneg_right (hk_box k).2 hk_pos.le)

lemma witness2_theta0_inParamBall : witness2Arch.InParamBall witness2Theta0 := by
  dsimp [VanillaStageArchitecture.InParamBall, witness2Arch]
  have heps := witness2SeedEps_bounds
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 12), witness2_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 13,
      (vanillaParamsToEuclid witness2Theta0 (witness2ConeIdx k)) ^ 2 ≤
        if k = (12 : Fin 13) then (1 : ℝ) else 1 / 4 := fun k => by
    fin_cases k <;> dsimp [vanillaParamsToEuclid, witness2ConeIdx, witness2Theta0] <;>
      norm_num <;> nlinarith [heps.1, heps.2]
  have hsum : ∑ k : Fin 13, (if k = (12 : Fin 13) then (1 : ℝ) else 1 / 4) = 4 := by
    rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const,
      show (Finset.univ.filter (fun k : Fin 13 => k = 12)).card = 1 by decide,
      show (Finset.univ.filter (fun k : Fin 13 => ¬ k = 12)).card = 12 by decide]; norm_num
  calc ∑ k : Fin 13, (vanillaParamsToEuclid witness2Theta0 (witness2ConeIdx k)) ^ 2
      ≤ ∑ k : Fin 13, (if k = (12 : Fin 13) then (1 : ℝ) else 1 / 4) :=
        Finset.sum_le_sum fun k _ => hcoord k
    _ = 4 := hsum
    _ ≤ (12 : ℝ) ^ 2 := by norm_num

lemma witness2_theta0_inStageTube : witness2Arch.InStageTube 0 witness2Theta0 := by
  dsimp [VanillaStageArchitecture.InStageTube, witness2Arch]
  change ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U 0)
      (vanillaParamsToEuclid witness2Theta0)‖ ≤ 1 / 100
  rw [witness2_arch_U0_eq]
  have hsym_mem : vanillaParamsToEuclid witness2ThetaSym ∈ witness2U0 := ⟨fun _ => rfl, rfl, fun _ => rfl⟩
  have hnear :
      ‖Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid witness2Theta0)‖ ≤
        ‖vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid witness2ThetaSym‖ :=
    starProjection_nearest_mem witness2U0 (vanillaParamsToEuclid witness2Theta0)
      (vanillaParamsToEuclid witness2ThetaSym) hsym_mem
  refine hnear.trans ?_; have heps := witness2SeedEps_bounds
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 / 100), witness2_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 13,
      ((vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid witness2ThetaSym)
          (witness2ConeIdx k)) ^ 2 ≤ witness2SeedEps ^ 2 := fun k => by
    fin_cases k <;> simp only [PiLp.sub_apply] <;>
      dsimp [vanillaParamsToEuclid, witness2ConeIdx, witness2Theta0, witness2ThetaSym] <;>
      norm_num <;> nlinarith [heps.1]
  calc ∑ k : Fin 13,
        ((vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid witness2ThetaSym)
          (witness2ConeIdx k)) ^ 2
      ≤ ∑ _k : Fin 13, witness2SeedEps ^ 2 := Finset.sum_le_sum fun k _ => hcoord k
    _ = 13 * witness2SeedEps ^ 2 := by simp
    _ ≤ 13 * (1 / 1000 : ℝ) ^ 2 := by nlinarith [heps.1, heps.2]
    _ ≤ (1 / 100 : ℝ) ^ 2 := by norm_num

lemma witness2_hθ0_corridor : ∀ s : Fin 1, witness2Arch.StageCorridor s witness2Theta0 := by
  intro s; have hs : s = 0 := Subsingleton.elim s 0; subst hs
  exact ⟨witness2_theta0_inParamBall, witness2_theta0_inStageTube, witness2_theta0_inBoxCone⟩

end
end
end Paper.CoherentFitting
