module

public import Paper.Witnesses.TwoClassTanh.Setting.InitialWeights
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Corridor.StageArchitecture — Static Architecture & Initial Corridor

Constructs the concrete `VanillaStageArchitecture tanhSetting 1` (`tanhArch`),
bijective parameter-to-feature isometry `tanhParamToFeat : VanillaParamSpace →ₗ[ℝ] ℝ^{12}`
(`featProj = (57 / 20) • tanhParamToFeat`), proves `tanh_R_x_le : tanhSetting.R_x ≤ 63 / 50`,
`tanh_arch_U0_eq : tanhArch.U 0 = tanhU0`, box-coordinate extraction `tanh_boxBounds_of_inBoxCone`,
and initial corridor residence `tanh_hθ0_corridor : ∀ s, tanhArch.StageCorridor s tanhTheta0`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Parameter-to-Feature Isometry (`d_feat = 12`) -/

/-- Inverse of `tanhConeIdx : Fin 12 → VanillaParamIdx tanhSetting.model`. -/
def tanhParamIdxToFin (idx : VanillaParamIdx tanhSetting.model) : Fin 12 :=
  if idx.1.val = 0 then
    match idx.2 with
    | Sum.inl (j, c) => if c.val = 0 then (if j.val = 0 then 0 else 1) else (if j.val = 0 then 2 else 3)
    | Sum.inr j => if j.val = 0 then 4 else 5
  else
    match idx.2 with
    | Sum.inl (c, j) => if c.val = 0 then (if j.val = 0 then 6 else 7) else (if j.val = 0 then 8 else 9)
    | Sum.inr c => if c.val = 0 then 10 else 11

/-- Bijection between `VanillaParamIdx tanhSetting.model` and `Fin 12`. -/
def tanhParamIdxEquiv : VanillaParamIdx tanhSetting.model ≃ Fin 12 where
  toFun := tanhParamIdxToFin
  invFun := tanhConeIdx
  left_inv idx := by
    rcases idx with ⟨i, ⟨r, c⟩ | r⟩
    · fin_cases i <;> fin_cases r <;> fin_cases c <;> rfl
    · fin_cases i <;> fin_cases r <;> rfl
  right_inv k := by fin_cases k <;> rfl

/-- Linear isometric embedding `VanillaParamSpace tanhSetting.model →ₗ[ℝ] ℝ^{12}`. -/
def tanhParamToFeat : VanillaParamSpace tanhSetting.model →ₗ[ℝ] EuclideanSpace ℝ (Fin 12) where
  toFun v := WithLp.toLp 2 (fun k => v (tanhConeIdx k))
  map_add' _ _ := by ext k; rfl
  map_smul' _ _ := by ext k; rfl

lemma tanhParamToFeat_inner (u v : VanillaParamSpace tanhSetting.model) :
    inner ℝ (tanhParamToFeat u) (tanhParamToFeat v) = inner ℝ u v := by
  rw [PiLp.inner_apply, PiLp.inner_apply]
  exact Fintype.sum_equiv tanhParamIdxEquiv.symm _ _ fun _ => rfl

lemma tanhParamToFeat_norm (v : VanillaParamSpace tanhSetting.model) :
    ‖tanhParamToFeat v‖ = ‖v‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, tanhParamToFeat_inner]

lemma tanh_euclid_norm_sq_eq (v : VanillaParamSpace tanhSetting.model) :
    ‖v‖ ^ 2 = ∑ k : Fin 12, (v (tanhConeIdx k)) ^ 2 := by
  rw [← tanhParamToFeat_norm, witnessEuclid_norm_sq]; rfl

/-! ## Section 2: Swap Permutation Chain & `tanhArch` -/

private lemma tanh_fin_cast_val {a b : ℕ} (hab : a = b) (h : Fin a = Fin b) (x : Fin a) :
    (Equiv.cast h x).val = x.val := by subst hab; rfl

private lemma tanh_hiddenLayerPerm_refl (j : Fin (tanhSetting.model.widths 1)) :
    hiddenLayerPerm (fun _ : Fin tanhSetting.model.depth => Equiv.refl _) 1 j = j := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (tanhSetting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (tanhSetting.model.depth + 2)).val < tanhSetting.model.depth + 1 := by decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply, Equiv.refl_apply]
  exact Fin.ext (by rw [tanh_fin_cast_val (by rfl), tanh_fin_cast_val (by rfl)])

private lemma tanh_hiddenLayerPerm_swap (j : Fin (tanhSetting.model.widths 1)) :
    hiddenLayerPerm (twoLayer_swapPerm tanhSetting.model rfl rfl) 1 j =
      if j.val = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩ := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (tanhSetting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (tanhSetting.model.depth + 2)).val < tanhSetting.model.depth + 1 := by decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply]
  apply Fin.ext
  let idx : Fin tanhSetting.model.depth := ⟨(1 : Fin 3).val - 1, by omega⟩
  have hidx : idx.succ.castSucc = 1 := by ext; simp [idx]
  have hweq : tanhSetting.model.widths idx.succ.castSucc = tanhSetting.model.widths 1 := by rw [hidx]
  rw [tanh_fin_cast_val hweq _ _]
  have hjlt : j.val < 2 := j.isLt
  have hlhs :
      Equiv.cast (congrArg Fin hweq.symm) j =
        ⟨j.val, by dsimp [tanhSetting, tanhModel]; exact hjlt⟩ :=
    Fin.ext (tanh_fin_cast_val hweq.symm _ j)
  rw [hlhs]; dsimp [twoLayer_swapPerm]
  rcases witness_fin2_cases j with rfl | rfl <;> decide

/-- Combinatorial stage permutation chain (`perms 0 = S₂`, `perms 1 = ∅`). -/
def tanhChain : StagePartitionChain tanhSetting.model 1 where
  perms m := if m = 0 then { fun _ => Equiv.refl _, twoLayer_swapPerm tanhSetting.model rfl rfl } else ∅
  h_antitone s := by
    have hs : s = 0 := Subsingleton.elim s 0; subst hs; intro π hπ
    have hne : (0 : Fin 1).succ ≠ (0 : Fin 2) := by decide
    simp only [hne, ↓reduceIte] at hπ; exact False.elim hπ

/-- Concrete `VanillaStageArchitecture tanhSetting 1` (`K = 1`, `k_copy = 2`, `.tanh`,
`R_par = 4`, `δ_tube = 1/100`, `ε_split = 1/200`, `γ₀ = 1/2`, `γ_mem = 0`, 25-inequality
linear box cone `tanhInBoxCone`, `featProj = (57/20) • tanhParamToFeat`). -/
def tanhArch : VanillaStageArchitecture tanhSetting 1 where
  chain := tanhChain
  p_blk := 1
  hp_blk := by decide
  k_copy := 2
  hk_copy := by decide
  d_feat := 12
  featProj := fun _ => (57 / 20 : ℝ) • tanhParamToFeat
  R_par := 4
  hR_par_pos := by norm_num
  InForwardCone := fun _ => tanhInBoxCone
  δ_tube := fun _ => 1 / 100
  hδ_tube0_pos := by norm_num
  hδ_tube_nn _ := by norm_num
  hδ_tube_mono _ := le_rfl
  ε_split := fun _ => 1 / 200
  hε_split_pos _ := by norm_num
  γ₀ := 1 / 2
  hγ₀_pos := by norm_num
  γ_mem := 0
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := ⟨fun j => j, fun _ _ h => h⟩
  b_coh := WithLp.toLp 2 ![(1 : ℝ), (0 : ℝ)]
  hb_coh_pos := by
    rw [norm_pos_iff]; intro h
    have h0 := congrArg (fun v : VanillaInputEuclid tanhSetting => v 0) h
    change ![(1 : ℝ), (0 : ℝ)] 0 = (0 : ℝ) at h0
    simp only [Matrix.cons_val_zero] at h0; norm_num at h0
  layout := twoLayer_k2_layout tanhSetting.model rfl
  hlayout_ℓ0 := twoLayer_k2_layout_ℓ0 tanhSetting.model rfl
  hlayout_perm s r j₁ j₂ := by
    have hs : s = 0 := Subsingleton.elim s 0; have hr : r = 0 := Subsingleton.elim r 0; subst hs hr
    by_cases hj : j₁ = j₂
    · subst hj; exact ⟨fun _ => Equiv.refl _, Or.inl rfl, tanh_hiddenLayerPerm_refl _⟩
    · refine ⟨twoLayer_swapPerm tanhSetting.model rfl rfl, Or.inr rfl, ?_⟩
      rw [tanh_hiddenLayerPerm_swap]
      dsimp [StageCopyLayout.layer0CopyIdx, twoLayer_k2_layout, Fin.cast]
      fin_cases j₁ <;> fin_cases j₂
      · exact absurd rfl hj
      · rfl
      · rfl
      · exact absurd rfl hj
  w_bar := fun _ => WithLp.toLp 2 ![(1 : ℝ), (0 : ℝ)]
  u_coarse := fun _ => 0
  v₀ := fun _ => 0
  Δv := fun _ => 0
  horth_split _ := inner_zero_left _
  splitPair := fun _ => (0, 1)
  hsplitPair_perm s := by
    have hs : s = 0 := Subsingleton.elim s 0; subst hs
    refine ⟨twoLayer_swapPerm tanhSetting.model rfl rfl, Or.inr rfl, ?_⟩
    rw [tanh_hiddenLayerPerm_swap]; rfl
  cleanPool := fun _ => tanhCleanPool
  posClass := fun _ => 0
  negClass := fun _ => 1
  noisyPool := tanhNoisyPool
  noisyPosClass := 1
  noisyNegClass := 0

/-! ## Section 3: Subspace Identification, `R_x ≤ 63 / 50` & Box-Cone Extraction -/

lemma tanh_arch_U0_eq : tanhArch.U 0 = tanhU0 := by
  ext v; change v ∈ permFixedSubspace (tanhChain.perms 0) ↔ v ∈ tanhU0
  rw [mem_permFixedSubspace, twoLayer_swapU0_perm_iff]
  constructor
  · intro hv; exact hv (twoLayer_swapPerm tanhSetting.model rfl rfl) (Or.inr rfl)
  · intro hv π hπ; dsimp [tanhChain] at hπ; rcases hπ with rfl | rfl
    · ext ⟨i, s⟩
      have h0 : ∀ t, hiddenLayerPerm (fun _ : Fin tanhSetting.model.depth => Equiv.refl _) t =
          Equiv.refl _ := fun t => by
        have ht : t.val < 3 := t.isLt
        rcases (by omega : t.val = 0 ∨ t.val = 1 ∨ t.val = 2) with ht0 | ht1 | ht2
        · obtain rfl : t = 0 := Fin.ext ht0; exact hiddenLayerPerm_zero _
        · obtain rfl : t = 1 := Fin.ext ht1; ext j; exact congrArg Fin.val (tanh_hiddenLayerPerm_refl j)
        · obtain rfl : t = Fin.last 2 := Fin.ext ht2; exact hiddenLayerPerm_last _
      rcases s with ⟨r, c⟩ | r
      · change v ⟨i, Sum.inl ((hiddenLayerPerm _ i.succ).symm r,
            (hiddenLayerPerm _ i.castSucc).symm c)⟩ = v ⟨i, Sum.inl (r, c)⟩
        rw [h0, h0]; rfl
      · change v ⟨i, Sum.inr ((hiddenLayerPerm _ i.succ).symm r)⟩ = v ⟨i, Sum.inr r⟩
        rw [h0]; rfl
    · exact hv

lemma tanh_featProj_norm (s : Fin 1) (v : VanillaParamSpace tanhSetting.model) :
    ‖tanhArch.featProj s v‖ = (57 / 20 : ℝ) * ‖v‖ := by
  change ‖(57 / 20 : ℝ) • tanhParamToFeat v‖ = (57 / 20 : ℝ) * ‖v‖
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num), tanhParamToFeat_norm]

lemma tanh_featProj_sub_norm (s : Fin 1) (u v : VanillaParamSpace tanhSetting.model) :
    ‖tanhArch.featProj s u - tanhArch.featProj s v‖ = (57 / 20 : ℝ) * ‖u - v‖ := by
  rw [← map_sub, tanh_featProj_norm]

lemma tanh_featProj_inner (s : Fin 1) (u v : VanillaParamSpace tanhSetting.model) :
    inner ℝ (tanhParamToFeat u) (tanhArch.featProj s v) = (57 / 20 : ℝ) * inner ℝ u v := by
  change inner ℝ (tanhParamToFeat u) ((57 / 20 : ℝ) • tanhParamToFeat v) = _
  rw [real_inner_smul_right, tanhParamToFeat_inner]

lemma tanh_input_norm_le (u : Fin 256) :
    ‖vanillaDatasetInputEuclid tanhSetting u‖ ≤ 63 / 50 := by
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 63 / 50), witnessEuclid_norm_sq, Fin.sum_univ_two]
  change (tanhX u 0) ^ 2 + (tanhX u 1) ^ 2 ≤ (63 / 50 : ℝ) ^ 2
  dsimp [tanhX, tanhProtoX]
  split_ifs <;> simp only [Matrix.cons_val_zero, Matrix.cons_val_one] <;> norm_num

lemma tanh_R_x_le : tanhSetting.R_x ≤ 63 / 50 := by
  unfold VanillaSetting.R_x
  exact Finset.sup'_le _ _ fun u _ => tanh_input_norm_le u

/-- Explicit 12-coordinate box intervals and bias-difference wall unpacked from `tanhInBoxCone`. -/
structure TanhBoxBounds (θ : VanillaParams tanhSetting.model) : Prop where
  hW0_0 : ∀ j : Fin 2, 3 / 128 ≤ (θ 0).W j 0 ∧ (θ 0).W j 0 ≤ 183 / 256
  hW0_1 : ∀ j : Fin 2, -1 / 64 ≤ (θ 0).W j 1 ∧ (θ 0).W j 1 ≤ 1 / 64
  hb0 : ∀ j : Fin 2, 5 / 64 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 185 / 256
  hW1_0 : ∀ j : Fin 2, 15 / 32 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 101 / 128
  hW1_1 : ∀ j : Fin 2, -101 / 128 ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ -15 / 32
  hb1_0 : -1 / 32 ≤ (θ 1).b 0 ∧ (θ 1).b 0 ≤ 111 / 256
  hb1_1 : -111 / 256 ≤ (θ 1).b 1 ∧ (θ 1).b 1 ≤ 1 / 32
  hb1_diff : -1 / 16 ≤ (θ 1).b 0 - (θ 1).b 1

lemma tanh_inBoxCone_coord (θ : VanillaParams tanhSetting.model)
    (hcone : tanhInBoxCone θ) (k : Fin 12) :
    (tanhBoxBounds k).1 ≤ vanillaParamsToEuclid θ (tanhConeIdx k) ∧
      vanillaParamsToEuclid θ (tanhConeIdx k) ≤ (tanhBoxBounds k).2 := by
  have hcap_pos : 0 < tanhConeGradCap k := by fin_cases k <;> dsimp [tanhConeGradCap] <;> norm_num
  have hlo := hcone ⟨2 * k.val, by omega⟩; have hhi := hcone ⟨2 * k.val + 1, by omega⟩
  have hr0 : (⟨2 * k.val, by omega⟩ : Fin 25).val < 24 := by dsimp; omega
  have hr1 : (⟨2 * k.val + 1, by omega⟩ : Fin 25).val < 24 := by dsimp; omega
  dsimp [tanhConeCoord, tanhConeVec, tanhConeThresh] at hlo hhi
  simp only [hr0, ↓reduceDIte] at hlo; simp only [hr1, ↓reduceDIte] at hhi
  rw [show (⟨(2 * k.val) / 2, by omega⟩ : Fin 12) = k from Fin.ext (by simp), show (2 * k.val) % 2 = 0 by omega] at hlo
  rw [show (⟨(2 * k.val + 1) / 2, by omega⟩ : Fin 12) = k from Fin.ext (by simp; omega), show (2 * k.val + 1) % 2 = 1 by omega] at hhi
  simp only [one_ne_zero, ↓reduceIte] at hlo hhi
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right,
    one_div, inv_mul_eq_div, div_le_div_iff_of_pos_right hcap_pos] at hlo
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right,
    show (-1 / tanhConeGradCap k) * vanillaParamsToEuclid θ (tanhConeIdx k) =
      -(vanillaParamsToEuclid θ (tanhConeIdx k)) / tanhConeGradCap k by ring,
    div_le_div_iff_of_pos_right hcap_pos] at hhi
  exact ⟨hlo, by linarith⟩

lemma tanh_inBoxCone_b1_diff (θ : VanillaParams tanhSetting.model) (hcone : tanhInBoxCone θ) :
    (-1 / 16 : ℝ) ≤ (θ 1).b 0 - (θ 1).b 1 := by
  have h24 := hcone ⟨24, by decide⟩
  have hcap_pos : (0 : ℝ) < tanhConeDiffGradCap := by dsimp [tanhConeDiffGradCap]; norm_num
  dsimp [tanhConeCoord, tanhConeVec, tanhConeThresh] at h24
  rw [real_inner_smul_left, inner_sub_left,
    real_inner_comm, witness_inner_single_right,
    real_inner_comm, witness_inner_single_right,
    one_div, inv_mul_eq_div, div_le_div_iff_of_pos_right hcap_pos] at h24
  exact h24

lemma tanh_boxBounds_of_inBoxCone {θ : VanillaParams tanhSetting.model}
    (hcone : tanhInBoxCone θ) : TanhBoxBounds θ := by
  have hc := tanh_inBoxCone_coord θ hcone
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, hc 10, hc 11,
    tanh_inBoxCone_b1_diff θ hcone⟩ <;>
    fin_cases j <;> [exact hc 0; exact hc 1; exact hc 2; exact hc 3;
      exact hc 4; exact hc 5; exact hc 6; exact hc 7; exact hc 8; exact hc 9]

/-! ## Section 4: Initial Corridor Residence (`tanhTheta0`) -/

private lemma tanhSeedEps_bounds : 0 < tanhSeedEps ∧ tanhSeedEps ≤ 1 / 1000 := by
  dsimp [tanhSeedEps]; constructor <;> norm_num

private lemma tanh_theta0_box_in_bounds (k : Fin 12) :
    (tanhBoxBounds k).1 ≤ vanillaParamsToEuclid tanhTheta0 (tanhConeIdx k) ∧
      vanillaParamsToEuclid tanhTheta0 (tanhConeIdx k) ≤ (tanhBoxBounds k).2 := by
  have heps := tanhSeedEps_bounds
  fin_cases k <;> dsimp [vanillaParamsToEuclid, tanhBoxBounds, tanhConeIdx, tanhTheta0] <;>
    norm_num <;> constructor <;> linarith [heps.1, heps.2]

private lemma tanh_coneGradCap_pos (k : Fin 12) : 0 < tanhConeGradCap k := by
  fin_cases k <;> dsimp [tanhConeGradCap] <;> norm_num

lemma tanh_theta0_inBoxCone : tanhInBoxCone tanhTheta0 := by
  intro r
  by_cases hr : r.val < 24
  · dsimp [tanhConeCoord, tanhConeVec, tanhConeThresh]; simp only [hr, ↓reduceDIte]
    rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
    set k : Fin 12 := ⟨r.val / 2, by omega⟩
    have hk_pos : 0 < tanhConeGradCap k := tanh_coneGradCap_pos k
    have hbd := tanh_theta0_box_in_bounds k
    split_ifs with hmod
    · rw [one_div, inv_mul_eq_div]
      exact div_le_div_of_nonneg_right hbd.1 hk_pos.le
    · rw [show (-1 / tanhConeGradCap k) * vanillaParamsToEuclid tanhTheta0 (tanhConeIdx k) =
          (-(vanillaParamsToEuclid tanhTheta0 (tanhConeIdx k))) / tanhConeGradCap k by ring]
      exact div_le_div_of_nonneg_right (neg_le_neg hbd.2) hk_pos.le
  · have hrlt : r.val < 25 := r.isLt
    have hr24 : r = ⟨24, by decide⟩ := Fin.ext (show r.val = 24 by omega)
    subst hr24
    dsimp [tanhConeCoord, tanhConeVec, tanhConeThresh]
    rw [real_inner_smul_left, inner_sub_left,
      real_inner_comm, witness_inner_single_right,
      real_inner_comm, witness_inner_single_right]
    dsimp [tanhConeDiffGradCap, vanillaParamsToEuclid, tanhTheta0]; norm_num

lemma tanh_theta0_inParamBall : tanhArch.InParamBall tanhTheta0 := by
  dsimp [VanillaStageArchitecture.InParamBall, tanhArch]; have heps := tanhSeedEps_bounds
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 4), tanh_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 12, (vanillaParamsToEuclid tanhTheta0 (tanhConeIdx k)) ^ 2 ≤ 1 / 2 := fun k => by
    fin_cases k <;> dsimp [vanillaParamsToEuclid, tanhConeIdx, tanhTheta0] <;> norm_num <;> nlinarith [heps.1, heps.2]
  calc ∑ k : Fin 12, (vanillaParamsToEuclid tanhTheta0 (tanhConeIdx k)) ^ 2
      ≤ ∑ _k : Fin 12, (1 / 2 : ℝ) := Finset.sum_le_sum fun k _ => hcoord k
    _ = 6 := by simp; norm_num
    _ ≤ 4 ^ 2 := by norm_num

lemma tanh_theta0_inStageTube : tanhArch.InStageTube 0 tanhTheta0 := by
  dsimp [VanillaStageArchitecture.InStageTube, tanhArch]
  change ‖Paper.Math.DynamicEoS.orthComplProj (tanhArch.U 0) (vanillaParamsToEuclid tanhTheta0)‖ ≤ 1 / 100
  rw [tanh_arch_U0_eq]
  have hsym_mem : vanillaParamsToEuclid tanhThetaSym ∈ tanhU0 := ⟨fun _ => rfl, rfl, fun _ => rfl⟩
  refine (starProjection_nearest_mem tanhU0 (vanillaParamsToEuclid tanhTheta0)
    (vanillaParamsToEuclid tanhThetaSym) hsym_mem).trans ?_
  have heps := tanhSeedEps_bounds
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 / 100), tanh_euclid_norm_sq_eq]
  have hcoord : ∀ k : Fin 12,
      ((vanillaParamsToEuclid tanhTheta0 - vanillaParamsToEuclid tanhThetaSym)
          (tanhConeIdx k)) ^ 2 ≤ tanhSeedEps ^ 2 := fun k => by
    fin_cases k <;> simp only [PiLp.sub_apply] <;>
      dsimp [vanillaParamsToEuclid, tanhConeIdx, tanhTheta0, tanhThetaSym] <;> norm_num <;> nlinarith [heps.1]
  calc ∑ k : Fin 12, ((vanillaParamsToEuclid tanhTheta0 - vanillaParamsToEuclid tanhThetaSym) (tanhConeIdx k)) ^ 2
      ≤ ∑ _k : Fin 12, tanhSeedEps ^ 2 := Finset.sum_le_sum fun k _ => hcoord k
    _ = 12 * tanhSeedEps ^ 2 := by simp
    _ ≤ 12 * (1 / 1000 : ℝ) ^ 2 := by nlinarith [heps.1, heps.2]
    _ ≤ (1 / 100 : ℝ) ^ 2 := by norm_num

lemma tanh_hθ0_corridor : ∀ s : Fin 1, tanhArch.StageCorridor s tanhTheta0 := by
  intro s; have hs : s = 0 := Subsingleton.elim s 0; subst hs
  exact ⟨tanh_theta0_inParamBall, tanh_theta0_inStageTube, tanh_theta0_inBoxCone⟩

end
end
end Paper.CoherentFitting
