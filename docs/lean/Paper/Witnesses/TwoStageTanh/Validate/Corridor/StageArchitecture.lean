module

public import Paper.Witnesses.TwoStageTanh.Setting.InitialWeights
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Corridor.StageArchitecture — Static 2-Stage Architecture & Initial Corridor

Constructs `tsArch : VanillaStageArchitecture tsSetting 2`, `tsParamToFeat : VanillaParamSpace →ₗ[ℝ] ℝ^{27}`,
2-stage permutation chain `tsChain` (`perms 0 = {id, (01), (23), (01)(23)}`, `perms 1 = {id, (23)}`,
`perms 2 = ∅`), `ts_R_x_le`, `ts_U_strict_chain`, `TsBoxBounds`, `ts_inParamBall_of_inBoxCone`,
`ts_theta0_norms`, and `ts_hθ0_corridor`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Parameter-to-Feature Isometry (`d_feat = 27`) -/

/-- Inverse of `tsConeIdx : Fin 27 → VanillaParamIdx tsSetting.model`. -/
def tsParamIdxToFin (idx : VanillaParamIdx tsSetting.model) : Fin 27 :=
  match idx with
  | ⟨⟨0, _⟩, Sum.inl (j, c)⟩ => ⟨2 * j.val + c.val, by have hj := j.isLt; have hc := c.isLt; dsimp [tsSetting, tsModel] at hj hc; omega⟩
  | ⟨⟨1, _⟩, Sum.inl (c, j)⟩ => ⟨12 + 4 * c.val + j.val, by have hc := c.isLt; have hj := j.isLt; dsimp [tsSetting, tsModel] at hc hj; omega⟩
  | ⟨⟨0, _⟩, Sum.inr j⟩ => ⟨8 + j.val, by have hj := j.isLt; dsimp [tsSetting, tsModel] at hj; omega⟩
  | ⟨⟨1, _⟩, Sum.inr c⟩ => ⟨24 + c.val, by have hc := c.isLt; dsimp [tsSetting, tsModel] at hc; omega⟩
  | ⟨⟨n + 2, hlt⟩, _⟩ => absurd hlt (by dsimp [tsSetting, tsModel]; omega)

/-- Bijection between `VanillaParamIdx tsSetting.model` and `Fin 27`. -/
def tsParamIdxEquiv : VanillaParamIdx tsSetting.model ≃ Fin 27 where
  toFun := tsParamIdxToFin
  invFun := tsConeIdx
  left_inv idx := by
    rcases idx with ⟨i, ⟨r, c⟩ | r⟩ <;> rcases witness_fin2_cases i with rfl | rfl
    · fin_cases r <;> fin_cases c <;> rfl
    · fin_cases r <;> fin_cases c <;> rfl
    · fin_cases r <;> rfl
    · fin_cases r <;> rfl
  right_inv k := by fin_cases k <;> rfl

/-- Linear isometric embedding `VanillaParamSpace tsSetting.model →ₗ[ℝ] ℝ^{27}`. -/
def tsParamToFeat : VanillaParamSpace tsSetting.model →ₗ[ℝ] EuclideanSpace ℝ (Fin 27) where
  toFun v := WithLp.toLp 2 (fun k => v (tsConeIdx k))
  map_add' _ _ := by ext k; rfl
  map_smul' _ _ := by ext k; rfl

lemma tsParamToFeat_inner (u v : VanillaParamSpace tsSetting.model) :
    inner ℝ (tsParamToFeat u) (tsParamToFeat v) = inner ℝ u v := by
  rw [PiLp.inner_apply, PiLp.inner_apply]; exact Fintype.sum_equiv tsParamIdxEquiv.symm _ _ fun _ => rfl

lemma tsParamToFeat_norm (v : VanillaParamSpace tsSetting.model) : ‖tsParamToFeat v‖ = ‖v‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, tsParamToFeat_inner]

lemma ts_euclid_norm_sq_eq (v : VanillaParamSpace tsSetting.model) :
    ‖v‖ ^ 2 = ∑ k : Fin 27, (v (tsConeIdx k)) ^ 2 := by
  rw [← tsParamToFeat_norm, witnessEuclid_norm_sq]; rfl

/-! ## Section 2: 2-Stage Swap Permutation Chain & `tsArch` -/

/-- Type of hidden-layer neuron permutation families for `cfg : VanillaModelConfig`. -/
abbrev LayerHiddenPerms (cfg : VanillaModelConfig) : Type :=
  ∀ m : Fin cfg.depth, Equiv.Perm (Fin (cfg.widths m.succ.castSucc))

def tsPerm01 : Equiv.Perm (Fin 4) := Equiv.swap 0 1
def tsPerm23 : Equiv.Perm (Fin 4) := Equiv.swap 2 3
def tsPermBoth : Equiv.Perm (Fin 4) := Equiv.swap 0 1 * Equiv.swap 2 3

/-- Lift `p : Equiv.Perm (Fin 4)` to `LayerHiddenPerms tsSetting.model`. -/
def tsLiftHiddenPerm (p : Equiv.Perm (Fin 4)) : LayerHiddenPerms tsSetting.model :=
  fun m =>
    have hw : tsSetting.model.widths m.succ.castSucc = 4 := by fin_cases m; rfl
    (Equiv.cast (congrArg Fin hw)).trans (p.trans (Equiv.cast (congrArg Fin hw.symm)))

def tsSwap01Perm : LayerHiddenPerms tsSetting.model := tsLiftHiddenPerm tsPerm01
def tsSwap23Perm : LayerHiddenPerms tsSetting.model := tsLiftHiddenPerm tsPerm23
def tsSwapBothPerm : LayerHiddenPerms tsSetting.model := tsLiftHiddenPerm tsPermBoth

private lemma ts_fin_cast_val {a b : ℕ} (hab : a = b) (h : Fin a = Fin b) (x : Fin a) :
    (Equiv.cast h x).val = x.val := by subst hab; rfl

private lemma ts_hiddenLayerPerm_refl (j : Fin (tsSetting.model.widths 1)) :
    hiddenLayerPerm (fun _ : Fin tsSetting.model.depth => Equiv.refl _) 1 j = j := by
  unfold hiddenLayerPerm
  simp only [show (1 : Fin 3).val ≠ 0 by decide, ↓reduceDIte, show (1 : Fin 3).val < 2 by decide,
    Equiv.trans_apply, Equiv.refl_apply]
  exact Fin.ext (by rw [ts_fin_cast_val (by rfl), ts_fin_cast_val (by rfl)])

private lemma ts_hiddenLayerPerm_lift (p : Equiv.Perm (Fin 4)) (j : Fin (tsSetting.model.widths 1)) :
    (hiddenLayerPerm (tsLiftHiddenPerm p) 1 j).val = (p ⟨j.val, j.isLt⟩).val := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (tsSetting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (tsSetting.model.depth + 2)).val < tsSetting.model.depth + 1 := by decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply]
  let idx : Fin tsSetting.model.depth := ⟨(1 : Fin 3).val - 1, by dsimp [tsSetting, tsModel]; omega⟩
  have hidx : idx.succ.castSucc = 1 := by ext; simp [idx]
  have hweq : tsSetting.model.widths idx.succ.castSucc = tsSetting.model.widths 1 := by rw [hidx]
  rw [ts_fin_cast_val hweq _ _]
  have hlift : ∀ x : Fin (tsSetting.model.widths idx.succ.castSucc),
      (tsLiftHiddenPerm p idx x).val = (p ⟨x.val, by fin_cases idx; exact x.isLt⟩).val := by
    intro x; dsimp [tsLiftHiddenPerm]
    have hw4 : tsSetting.model.widths idx.succ.castSucc = 4 := by fin_cases idx; rfl
    change (Equiv.cast (congrArg Fin hw4.symm) (p (Equiv.cast (congrArg Fin hw4) x))).val = _
    rw [ts_fin_cast_val hw4.symm _ _]
    exact congrArg (fun z => (p z).val) (Fin.ext (ts_fin_cast_val hw4 _ x))
  rw [hlift]
  exact congrArg (fun z => (p z).val) (Fin.ext (ts_fin_cast_val hweq.symm (congrArg Fin hweq.symm) j))

private lemma ts_hiddenLayerPerm_lift_symm (p : Equiv.Perm (Fin 4)) (j : Fin (tsSetting.model.widths 1)) :
    ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm j).val = (p.symm ⟨j.val, j.isLt⟩).val := by
  have h : hiddenLayerPerm (tsLiftHiddenPerm p) 1 ⟨(p.symm ⟨j.val, j.isLt⟩).val, (p.symm ⟨j.val, j.isLt⟩).isLt⟩ = j := by
    apply Fin.ext; rw [ts_hiddenLayerPerm_lift]; exact congrArg Fin.val (Equiv.apply_symm_apply p ⟨j.val, j.isLt⟩)
  exact congrArg Fin.val ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm_apply_eq.mpr h.symm)

private lemma ts_hiddenLayerPerm_swap01 (j : Fin (tsSetting.model.widths 1)) :
    hiddenLayerPerm tsSwap01Perm 1 j = if j.val = 0 then ⟨1, by decide⟩ else if j.val = 1 then ⟨0, by decide⟩ else j := by
  apply Fin.ext; dsimp [tsSwap01Perm]; rw [ts_hiddenLayerPerm_lift]; fin_cases j <;> decide

private lemma ts_hiddenLayerPerm_swap23 (j : Fin (tsSetting.model.widths 1)) :
    hiddenLayerPerm tsSwap23Perm 1 j = if j.val = 2 then ⟨3, by decide⟩ else if j.val = 3 then ⟨2, by decide⟩ else j := by
  apply Fin.ext; dsimp [tsSwap23Perm]; rw [ts_hiddenLayerPerm_lift]; fin_cases j <;> decide

/-- 2-stage permutation chain: `perms 0 = {id, (01), (23), (01)(23)}`, `perms 1 = {id, (23)}`, `perms 2 = ∅`. -/
def tsChain : StagePartitionChain tsSetting.model 2 where
  perms m := if m.val = 0 then {fun _ => Equiv.refl _, tsSwap01Perm, tsSwap23Perm, tsSwapBothPerm}
    else if m.val = 1 then {fun _ => Equiv.refl _, tsSwap23Perm} else ∅
  h_antitone s := by
    fin_cases s
    · intro π hπ; simp only [Fin.val_succ, zero_add, one_ne_zero, ↓reduceIte] at hπ ⊢
      rcases hπ with rfl | rfl; exact Or.inl rfl; exact Or.inr (Or.inr (Or.inl rfl))
    · intro π hπ; simp only [Fin.val_succ] at hπ; exact False.elim hπ

private lemma ts_b_coh_norm_eq_one_aux :
    ‖(WithLp.toLp 2 ![(1 : ℝ), (0 : ℝ)] : VanillaInputEuclid tsSetting)‖ = 1 := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (by norm_num), witnessEuclid_norm_sq]
  erw [Fin.sum_univ_two]; simp only [Matrix.cons_val_zero, Matrix.cons_val_one]; norm_num

/-- Concrete `VanillaStageArchitecture tsSetting 2` (`K = 2`, `p_blk = 1`, `k_copy = 2`, `d_feat = 27`,
`R_par = 24`, `δ_tube = ![1/100, 1/100, 1/50]`, `ε_split = 1/200`, `γ₀ = 39/40`). -/
def tsArch : VanillaStageArchitecture tsSetting 2 where
  chain := tsChain
  p_blk := 1
  hp_blk := by decide
  k_copy := 2
  hk_copy := by decide
  d_feat := 27
  featProj := fun _ => (1473 / 500 : ℝ) • tsParamToFeat
  R_par := 24
  hR_par_pos := by norm_num
  InForwardCone := fun _ => tsInBoxCone
  δ_tube := fun m => if m.val = 0 then 1 / 100 else if m.val = 1 then 1 / 100 else 1 / 50
  hδ_tube0_pos := by norm_num
  hδ_tube_nn m := by fin_cases m <;> norm_num
  hδ_tube_mono s := by fin_cases s <;> norm_num
  ε_split := fun _ => 1 / 200
  hε_split_pos _ := by norm_num
  γ₀ := 39 / 40
  hγ₀_pos := by norm_num
  γ_mem := 0
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := ⟨fun j : Fin 2 => ⟨j.val, by dsimp [tsSetting, tsModel]; omega⟩,
    fun _ _ h => Fin.ext (congrArg (Fin.val : Fin (tsSetting.model.widths 1) → ℕ) h)⟩
  b_coh := WithLp.toLp 2 ![(1 : ℝ), (0 : ℝ)]
  hb_coh_pos := by rw [ts_b_coh_norm_eq_one_aux]; norm_num
  layout :=
    { ℓ := fun _ => ⟨0, by decide⟩
      copyIdx := fun s _ j => ⟨2 * s.val + j.val, by dsimp [tsSetting, tsModel]; omega⟩
      hinj := fun s p q hpq => by
        have hv := congrArg Fin.val hpq; dsimp at hv
        exact Prod.ext (Subsingleton.elim _ _) (Fin.ext (by omega)) }
  hlayout_ℓ0 := fun _ => rfl
  hlayout_perm s r j₁ j₂ := by
    have hr : r = 0 := Subsingleton.elim r 0; subst hr; fin_cases s
    · by_cases hj : j₁ = j₂
      · subst hj; exact ⟨fun _ => Equiv.refl _, Or.inl rfl, ts_hiddenLayerPerm_refl _⟩
      · refine ⟨tsSwap01Perm, Or.inr (Or.inl rfl), ?_⟩
        rw [ts_hiddenLayerPerm_swap01]; dsimp [StageCopyLayout.layer0CopyIdx, Fin.cast]
        fin_cases j₁ <;> fin_cases j₂ <;> (first | exact absurd rfl hj | rfl)
    · by_cases hj : j₁ = j₂
      · subst hj; exact ⟨fun _ => Equiv.refl _, Or.inl rfl, ts_hiddenLayerPerm_refl _⟩
      · refine ⟨tsSwap23Perm, Or.inr rfl, ?_⟩
        rw [ts_hiddenLayerPerm_swap23]; dsimp [StageCopyLayout.layer0CopyIdx, Fin.cast]
        fin_cases j₁ <;> fin_cases j₂ <;> (first | exact absurd rfl hj | rfl)
  w_bar := fun s => if s.val = 0 then WithLp.toLp 2 ![(3 / 16 : ℝ), (3 / 16 : ℝ)] else 0
  u_coarse := fun s => if s.val = 0 then WithLp.toLp 2 ![(1 : ℝ), (1 : ℝ), (-2 : ℝ)] else 0
  v₀ := fun s => if s.val = 0 then WithLp.toLp 2 ![(1 / 32 : ℝ), (1 / 32 : ℝ), (-1 / 16 : ℝ)] else 0
  Δv := fun s => if s.val = 0 then WithLp.toLp 2 ![(1 : ℝ), (-1 : ℝ), (0 : ℝ)] else 0
  horth_split s := by
    fin_cases s
    · rw [PiLp.inner_apply]; erw [Fin.sum_univ_three]
      simp only [↓reduceIte, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
        RCLike.inner_apply, conj_trivial]; norm_num
    · simp only [one_ne_zero, ↓reduceIte, inner_zero_left]
  splitPair := fun s => if s.val = 0 then (⟨0, by decide⟩, ⟨1, by decide⟩) else (⟨2, by decide⟩, ⟨3, by decide⟩)
  hsplitPair_perm s := by
    fin_cases s
    · exact ⟨tsSwap01Perm, Or.inr (Or.inl rfl), by rw [ts_hiddenLayerPerm_swap01]; rfl⟩
    · exact ⟨tsSwap23Perm, Or.inr rfl, by rw [ts_hiddenLayerPerm_swap23]; rfl⟩
  cleanPool := fun _ => tsCleanPool
  posClass := fun _ => 0
  negClass := fun s => if s.val = 0 then 2 else 1
  noisyPool := tsNoisyPool
  noisyPosClass := 2
  noisyNegClass := 0

/-! ## Section 3: Architecture Properties, Strict Subspace Chain & Box-Cone Extraction -/

lemma ts_b_coh_norm_eq_one : ‖tsArch.b_coh‖ = 1 := ts_b_coh_norm_eq_one_aux

lemma ts_featProj_norm (s : Fin 2) (v : VanillaParamSpace tsSetting.model) :
    ‖tsArch.featProj s v‖ = (1473 / 500 : ℝ) * ‖v‖ := by
  change ‖(1473 / 500 : ℝ) • tsParamToFeat v‖ = (1473 / 500 : ℝ) * ‖v‖
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num), tsParamToFeat_norm]

lemma ts_featProj_sub_norm (s : Fin 2) (u v : VanillaParamSpace tsSetting.model) :
    ‖tsArch.featProj s u - tsArch.featProj s v‖ = (1473 / 500 : ℝ) * ‖u - v‖ := by rw [← map_sub, ts_featProj_norm]

lemma ts_featProj_inner (s : Fin 2) (u v : VanillaParamSpace tsSetting.model) :
    inner ℝ (tsParamToFeat u) (tsArch.featProj s v) = (1473 / 500 : ℝ) * inner ℝ u v := by
  change inner ℝ (tsParamToFeat u) ((1473 / 500 : ℝ) • tsParamToFeat v) = _
  rw [real_inner_smul_right, tsParamToFeat_inner]

private lemma ts_input_norm_le (u : Fin 1024) : ‖vanillaDatasetInputEuclid tsSetting u‖ ≤ 12501 / 10000 := by
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 12501 / 10000), witnessEuclid_norm_sq]
  erw [Fin.sum_univ_two]; change (tsX u 0) ^ 2 + (tsX u 1) ^ 2 ≤ (12501 / 10000 : ℝ) ^ 2
  dsimp [tsX, tsProtoX]; split_ifs <;> simp only [Matrix.cons_val_zero, Matrix.cons_val_one] <;> norm_num

lemma ts_R_x_le : tsSetting.R_x ≤ 12501 / 10000 := Finset.sup'_le _ _ fun u _ => ts_input_norm_le u

private lemma ts_hidden_0_symm (σ : LayerHiddenPerms tsSetting.model) (c : Fin (tsSetting.model.widths 0)) :
    (hiddenLayerPerm σ 0).symm c = c := by rw [hiddenLayerPerm_zero]; rfl

private lemma ts_hidden_2_symm (σ : LayerHiddenPerms tsSetting.model) (r : Fin (tsSetting.model.widths 2)) :
    (hiddenLayerPerm σ 2).symm r = r := by change (hiddenLayerPerm σ (Fin.last 2)).symm r = r; rw [hiddenLayerPerm_last]; rfl

private lemma ts_paramPerm_refl (v : VanillaParamSpace tsSetting.model) :
    paramPermEquiv (fun _ : Fin tsSetting.model.depth => Equiv.refl _) v = v := by
  ext ⟨i, ⟨r, c⟩ | r⟩ <;> rcases witness_fin2_cases i with rfl | rfl
  · change v ⟨0, Sum.inl ((hiddenLayerPerm _ 1).symm r, (hiddenLayerPerm _ 0).symm c)⟩ = _
    rw [ts_hidden_0_symm, show (hiddenLayerPerm _ 1).symm r = r from (Equiv.symm_apply_eq _).mpr (ts_hiddenLayerPerm_refl r).symm]
  · change v ⟨1, Sum.inl ((hiddenLayerPerm _ 2).symm r, (hiddenLayerPerm _ 1).symm c)⟩ = _
    rw [ts_hidden_2_symm, show (hiddenLayerPerm _ 1).symm c = c from (Equiv.symm_apply_eq _).mpr (ts_hiddenLayerPerm_refl c).symm]
  · change v ⟨0, Sum.inr ((hiddenLayerPerm _ 1).symm r)⟩ = _
    rw [show (hiddenLayerPerm _ 1).symm r = r from (Equiv.symm_apply_eq _).mpr (ts_hiddenLayerPerm_refl r).symm]
  · change v ⟨1, Sum.inr ((hiddenLayerPerm _ 2).symm r)⟩ = _; rw [ts_hidden_2_symm]

private lemma ts_mem_lift_of_sym (p : Equiv.Perm (Fin 4)) (v : VanillaParamSpace tsSetting.model)
    (hW0 : ∀ r c, v ⟨0, Sum.inl (⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩, c)⟩ = v ⟨0, Sum.inl (r, c)⟩)
    (hb0 : ∀ r, v ⟨0, Sum.inr ⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩⟩ = v ⟨0, Sum.inr r⟩)
    (hW1 : ∀ c r, v ⟨1, Sum.inl (c, ⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩)⟩ = v ⟨1, Sum.inl (c, r)⟩) :
    paramPermEquiv (tsLiftHiddenPerm p) v = v := by
  have hs : ∀ r : Fin (tsSetting.model.widths 1), (hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm r =
      ⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩ := fun r => Fin.ext (ts_hiddenLayerPerm_lift_symm p r)
  ext ⟨i, ⟨r, c⟩ | r⟩ <;> rcases witness_fin2_cases i with rfl | rfl
  · change v ⟨0, Sum.inl ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm r, (hiddenLayerPerm (tsLiftHiddenPerm p) 0).symm c)⟩ = _
    rw [ts_hidden_0_symm, hs]; exact hW0 r c
  · change v ⟨1, Sum.inl ((hiddenLayerPerm (tsLiftHiddenPerm p) 2).symm r, (hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm c)⟩ = _
    rw [ts_hidden_2_symm, hs]; exact hW1 r c
  · change v ⟨0, Sum.inr ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm r)⟩ = _; rw [hs]; exact hb0 r
  · change v ⟨1, Sum.inr ((hiddenLayerPerm (tsLiftHiddenPerm p) 2).symm r)⟩ = _; rw [ts_hidden_2_symm]

private lemma ts_mem_U0_of_sym (v : VanillaParamSpace tsSetting.model)
    (hW0_01 : ∀ c, v ⟨0, Sum.inl (⟨0, by decide⟩, c)⟩ = v ⟨0, Sum.inl (⟨1, by decide⟩, c)⟩)
    (hW0_23 : ∀ c, v ⟨0, Sum.inl (⟨2, by decide⟩, c)⟩ = v ⟨0, Sum.inl (⟨3, by decide⟩, c)⟩)
    (hb0_01 : v ⟨0, Sum.inr ⟨0, by decide⟩⟩ = v ⟨0, Sum.inr ⟨1, by decide⟩⟩)
    (hb0_23 : v ⟨0, Sum.inr ⟨2, by decide⟩⟩ = v ⟨0, Sum.inr ⟨3, by decide⟩⟩)
    (hW1_01 : ∀ c, v ⟨1, Sum.inl (c, ⟨0, by decide⟩)⟩ = v ⟨1, Sum.inl (c, ⟨1, by decide⟩)⟩)
    (hW1_23 : ∀ c, v ⟨1, Sum.inl (c, ⟨2, by decide⟩)⟩ = v ⟨1, Sum.inl (c, ⟨3, by decide⟩)⟩) : v ∈ tsArch.U 0 := by
  intro π hπ; dsimp [tsChain] at hπ; rcases hπ with rfl | rfl | rfl | rfl
  · exact ts_paramPerm_refl v
  · exact ts_mem_lift_of_sym tsPerm01 v (fun r c => by fin_cases r <;> first | rfl | exact hW0_01 c | exact (hW0_01 c).symm)
      (fun r => by fin_cases r <;> first | rfl | exact hb0_01 | exact hb0_01.symm) (fun c r => by fin_cases r <;> first | rfl | exact hW1_01 c | exact (hW1_01 c).symm)
  · exact ts_mem_lift_of_sym tsPerm23 v (fun r c => by fin_cases r <;> first | rfl | exact hW0_23 c | exact (hW0_23 c).symm)
      (fun r => by fin_cases r <;> first | rfl | exact hb0_23 | exact hb0_23.symm) (fun c r => by fin_cases r <;> first | rfl | exact hW1_23 c | exact (hW1_23 c).symm)
  · exact ts_mem_lift_of_sym tsPermBoth v (fun r c => by fin_cases r <;> first | exact (hW0_01 c).symm | exact hW0_01 c | exact (hW0_23 c).symm | exact hW0_23 c)
      (fun r => by fin_cases r <;> first | exact hb0_01.symm | exact hb0_01 | exact hb0_23.symm | exact hb0_23)
      (fun c r => by fin_cases r <;> first | exact (hW1_01 c).symm | exact hW1_01 c | exact (hW1_23 c).symm | exact hW1_23 c)

private lemma ts_mem_U1_of_sym (v : VanillaParamSpace tsSetting.model)
    (hW0_23 : ∀ c, v ⟨0, Sum.inl (⟨2, by decide⟩, c)⟩ = v ⟨0, Sum.inl (⟨3, by decide⟩, c)⟩)
    (hb0_23 : v ⟨0, Sum.inr ⟨2, by decide⟩⟩ = v ⟨0, Sum.inr ⟨3, by decide⟩⟩)
    (hW1_23 : ∀ c, v ⟨1, Sum.inl (c, ⟨2, by decide⟩)⟩ = v ⟨1, Sum.inl (c, ⟨3, by decide⟩)⟩) : v ∈ tsArch.U 1 := by
  intro π hπ; dsimp [tsChain] at hπ; rcases hπ with rfl | rfl
  · exact ts_paramPerm_refl v
  · exact ts_mem_lift_of_sym tsPerm23 v (fun r c => by fin_cases r <;> first | rfl | exact hW0_23 c | exact (hW0_23 c).symm)
      (fun r => by fin_cases r <;> first | rfl | exact hb0_23 | exact hb0_23.symm) (fun c r => by fin_cases r <;> first | rfl | exact hW1_23 c | exact (hW1_23 c).symm)

private lemma ts_paramPerm_single_b0 (σ : LayerHiddenPerms tsSetting.model) (j k : Fin (tsSetting.model.widths 1)) :
    paramPermEquiv σ (EuclideanSpace.single (⟨0, Sum.inr j⟩ : VanillaParamIdx tsSetting.model) (1 : ℝ))
        (⟨0, Sum.inr k⟩ : VanillaParamIdx tsSetting.model) = if (hiddenLayerPerm σ 1).symm k = j then 1 else 0 := by
  change (EuclideanSpace.single (⟨0, Sum.inr j⟩ : VanillaParamIdx tsSetting.model) (1 : ℝ))
      (⟨0, Sum.inr ((hiddenLayerPerm σ 1).symm k)⟩ : VanillaParamIdx tsSetting.model) = _
  rw [witness_single_coord_apply]; split_ifs with h1 h2 h2
  · rfl
  · exfalso; exact h2 (eq_of_heq (Sigma.mk.inj_iff.mp h1).2 |> Sum.inr.inj)
  · exfalso; exact h1 (by rw [h2])
  · rfl

lemma ts_U_strict_chain : tsArch.U 0 < tsArch.U 1 ∧ tsArch.U 1 < tsArch.U 2 ∧ tsArch.U 2 = ⊤ := by
  have hU2 : tsArch.U 2 = ⊤ := by
    ext v; simp only [VanillaStageArchitecture.U, StagePartitionChain.U, mem_permFixedSubspace, Submodule.mem_top, iff_true]
    intro π hπ; dsimp [tsChain] at hπ; exact False.elim hπ
  have h01 : tsArch.U 0 ≠ tsArch.U 1 := by
    intro heq; let j0 : Fin (tsSetting.model.widths 1) := ⟨0, by decide⟩
    let v : VanillaParamSpace tsSetting.model := EuclideanSpace.single (⟨0, Sum.inr j0⟩ : VanillaParamIdx tsSetting.model) (1 : ℝ)
    have hv1 : v ∈ tsArch.U 1 := ts_mem_U1_of_sym v
      (fun c => by simp only [v, witness_single_coord_apply, Sigma.mk.inj_iff, heq_eq_eq, true_and, reduceCtorEq, ↓reduceIte])
      (by simp only [v, j0, witness_single_coord_apply, Sigma.mk.inj_iff, heq_eq_eq, true_and, Sum.inr.injEq, Fin.ext_iff]; norm_num)
      (fun c => by simp only [v, witness_single_coord_apply]; rw [ite_eq_right (fun h => by cases (Sigma.mk.inj_iff.mp h).1), ite_eq_right (fun h => by cases (Sigma.mk.inj_iff.mp h).1)])
    have hfix := congrArg (fun w : VanillaParamSpace tsSetting.model => w (⟨0, Sum.inr j0⟩ : VanillaParamIdx tsSetting.model)) ((heq.symm ▸ hv1) tsSwap01Perm (Or.inr (Or.inl rfl)))
    rw [show v = EuclideanSpace.single (⟨0, Sum.inr j0⟩ : VanillaParamIdx tsSetting.model) 1 from rfl, ts_paramPerm_single_b0, witness_single_coord_apply,
      show (hiddenLayerPerm tsSwap01Perm 1).symm j0 = ⟨1, by decide⟩ from (hiddenLayerPerm tsSwap01Perm 1).symm_apply_eq.mpr (by rw [ts_hiddenLayerPerm_swap01]; rfl)] at hfix
    have hval : (if (⟨1, by decide⟩ : Fin (tsSetting.model.widths 1)) = j0 then (1 : ℝ) else 0) = 1 := hfix
    rw [ite_eq_right (fun h => by have := congrArg Fin.val h; dsimp [j0] at this; omega)] at hval; norm_num at hval
  have h12 : tsArch.U 1 ≠ tsArch.U 2 := by
    intro heq; let j2 : Fin (tsSetting.model.widths 1) := ⟨2, by decide⟩
    let v : VanillaParamSpace tsSetting.model := EuclideanSpace.single (⟨0, Sum.inr j2⟩ : VanillaParamIdx tsSetting.model) (1 : ℝ)
    have hfix := congrArg (fun w : VanillaParamSpace tsSetting.model => w (⟨0, Sum.inr j2⟩ : VanillaParamIdx tsSetting.model)) ((heq ▸ (hU2 ▸ Submodule.mem_top) : v ∈ tsArch.U 1) tsSwap23Perm (Or.inr rfl))
    rw [show v = EuclideanSpace.single (⟨0, Sum.inr j2⟩ : VanillaParamIdx tsSetting.model) 1 from rfl, ts_paramPerm_single_b0, witness_single_coord_apply,
      show (hiddenLayerPerm tsSwap23Perm 1).symm j2 = ⟨3, by decide⟩ from (hiddenLayerPerm tsSwap23Perm 1).symm_apply_eq.mpr (by rw [ts_hiddenLayerPerm_swap23]; rfl)] at hfix
    have hval : (if (⟨3, by decide⟩ : Fin (tsSetting.model.widths 1)) = j2 then (1 : ℝ) else 0) = 1 := hfix
    rw [ite_eq_right (fun h => by have := congrArg Fin.val h; dsimp [j2] at this; omega)] at hval; norm_num at hval
  exact ⟨lt_of_le_of_ne (tsArch.h_nested 0) h01, lt_of_le_of_ne (tsArch.h_nested 1) h12, hU2⟩

/-- Explicit 27-coordinate box intervals unpacked from `tsInBoxCone`. -/
structure TsBoxBounds (θ : VanillaParams tsSetting.model) : Prop where
  hW0_01_0 : ∀ j : Fin 4, j.val < 2 → 635 / 4096 ≤ (θ 0).W j 0 ∧ (θ 0).W j 0 ≤ 745 / 512
  hW0_01_1 : ∀ j : Fin 4, j.val < 2 → 191 / 1024 ≤ (θ 0).W j 1 ∧ (θ 0).W j 1 ≤ 835 / 4096
  hW0_23_0 : ∀ j : Fin 4, 2 ≤ j.val → 731 / 4096 ≤ (θ 0).W j 0 ∧ (θ 0).W j 0 ≤ 687 / 2048
  hW0_23_1 : ∀ j : Fin 4, 2 ≤ j.val → -771 / 4096 ≤ (θ 0).W j 1 ∧ (θ 0).W j 1 ≤ -379 / 2048
  hb0_01 : ∀ j : Fin 4, j.val < 2 → -113 / 4096 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 1037 / 1024
  hb0_23 : ∀ j : Fin 4, 2 ≤ j.val → -31 / 4096 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 485 / 4096
  hW1_0_01 : ∀ j : Fin 4, j.val < 2 → 1781 / 1024 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 4403 / 2048
  hW1_0_23 : ∀ j : Fin 4, 2 ≤ j.val → -5 / 1024 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 395 / 2048
  hW1_1_01 : ∀ j : Fin 4, j.val < 2 → -379 / 1024 ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ -469 / 4096
  hW1_1_23 : ∀ j : Fin 4, 2 ≤ j.val → -121 / 1024 ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ 21 / 4096
  hW1_2_01 : ∀ j : Fin 4, j.val < 2 → -1517 / 4096 ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ -235 / 2048
  hW1_2_23 : ∀ j : Fin 4, 2 ≤ j.val → -485 / 4096 ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ 5 / 1024
  hb1_0 : -39 / 4096 ≤ (θ 1).b 0 ∧ (θ 1).b 0 ≤ 411 / 1024
  hb1_1 : -1011 / 4096 ≤ (θ 1).b 1 ∧ (θ 1).b 1 ≤ 39 / 4096
  hb1_2 : -1007 / 4096 ≤ (θ 1).b 2 ∧ (θ 1).b 2 ≤ 39 / 4096

private lemma ts_coneGradCap_pos (k : Fin 27) : 0 < tsConeGradCap k := by fin_cases k <;> dsimp [tsConeGradCap] <;> norm_num

lemma ts_inBoxCone_coord (θ : VanillaParams tsSetting.model) (hcone : tsInBoxCone θ) (k : Fin 27) :
    (tsBoxBounds k).1 ≤ vanillaParamsToEuclid θ (tsConeIdx k) ∧ vanillaParamsToEuclid θ (tsConeIdx k) ≤ (tsBoxBounds k).2 := by
  have hcap_pos := ts_coneGradCap_pos k; have hlo := hcone ⟨2 * k.val, by omega⟩; have hhi := hcone ⟨2 * k.val + 1, by omega⟩
  dsimp [tsConeCoord, tsConeVec, tsConeThresh] at hlo hhi
  rw [show (⟨(2 * k.val) / 2, by omega⟩ : Fin 27) = k from Fin.ext (by simp), show (2 * k.val) % 2 = 0 by omega] at hlo
  rw [show (⟨(2 * k.val + 1) / 2, by omega⟩ : Fin 27) = k from Fin.ext (by simp; omega), show (2 * k.val + 1) % 2 = 1 by omega] at hhi
  simp only [↓reduceIte, one_ne_zero] at hlo hhi
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right, one_div, inv_mul_eq_div, div_le_div_iff_of_pos_right hcap_pos] at hlo
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right, show (-1 / tsConeGradCap k) * vanillaParamsToEuclid θ (tsConeIdx k) =
    -(vanillaParamsToEuclid θ (tsConeIdx k)) / tsConeGradCap k by ring, div_le_div_iff_of_pos_right hcap_pos] at hhi
  exact ⟨hlo, by linarith⟩

lemma ts_boxBounds_of_inBoxCone {θ : VanillaParams tsSetting.model} (hcone : tsInBoxCone θ) : TsBoxBounds θ := by
  have hc := ts_inBoxCone_coord θ hcone
  have hj01 : ∀ j : Fin 4, j.val < 2 → j = 0 ∨ j = 1 := fun j hj => by fin_cases j <;> simp_all
  have hj23 : ∀ j : Fin 4, 2 ≤ j.val → j = 2 ∨ j = 3 := fun j hj => by fin_cases j <;> simp_all
  exact ⟨fun j hj => by rcases hj01 j hj with rfl | rfl; exact hc 0; exact hc 2, fun j hj => by rcases hj01 j hj with rfl | rfl; exact hc 1; exact hc 3,
    fun j hj => by rcases hj23 j hj with rfl | rfl; exact hc 4; exact hc 6, fun j hj => by rcases hj23 j hj with rfl | rfl; exact hc 5; exact hc 7,
    fun j hj => by rcases hj01 j hj with rfl | rfl; exact hc 8; exact hc 9, fun j hj => by rcases hj23 j hj with rfl | rfl; exact hc 10; exact hc 11,
    fun j hj => by rcases hj01 j hj with rfl | rfl; exact hc 12; exact hc 13, fun j hj => by rcases hj23 j hj with rfl | rfl; exact hc 14; exact hc 15,
    fun j hj => by rcases hj01 j hj with rfl | rfl; exact hc 16; exact hc 17, fun j hj => by rcases hj23 j hj with rfl | rfl; exact hc 18; exact hc 19,
    fun j hj => by rcases hj01 j hj with rfl | rfl; exact hc 20; exact hc 21, fun j hj => by rcases hj23 j hj with rfl | rfl; exact hc 22; exact hc 23,
    hc 24, hc 25, hc 26⟩

lemma ts_inParamBall_of_inBoxCone {θ : VanillaParams tsSetting.model} (hcone : tsInBoxCone θ) : tsArch.InParamBall θ := by
  dsimp [VanillaStageArchitecture.InParamBall, tsArch]
  have hnorm_ub : ‖vanillaParamsToEuclid θ‖ ≤ 10277 / 2500 := by
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 10277 / 2500), ts_euclid_norm_sq_eq]
    have hcoord : ∀ k : Fin 27, (vanillaParamsToEuclid θ (tsConeIdx k)) ^ 2 ≤ max ((tsBoxBounds k).1 ^ 2) ((tsBoxBounds k).2 ^ 2) := fun k => by
      have hbd := ts_inBoxCone_coord θ hcone k
      by_cases hx : 0 ≤ vanillaParamsToEuclid θ (tsConeIdx k)
      · exact le_max_of_le_right (by nlinarith [hbd.2])
      · exact le_max_of_le_left (by nlinarith [hbd.1])
    have hsum : ∑ k : Fin 27, max ((tsBoxBounds k).1 ^ 2) ((tsBoxBounds k).2 ^ 2) ≤ (10277 / 2500 : ℝ) ^ 2 := by
      simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]; dsimp [tsBoxBounds]; norm_num
    exact (Finset.sum_le_sum fun k _ => hcoord k).trans hsum
  exact hnorm_ub.trans (by norm_num)

/-! ## Section 4: Initial Norms, Pairwise-Averaging Projections & Corridor Residence (`tsTheta0`) -/

private lemma tsSeedEps_bounds : 0 < tsSeedEps ∧ tsSeedEps ≤ 1 / 1000000 := by dsimp [tsSeedEps]; constructor <;> norm_num

private lemma ts_starProjection_eq_of_orth (U : Submodule ℝ (VanillaParamSpace tsSetting.model))
    (x y : VanillaParamSpace tsSetting.model) (hy : y ∈ U) (horth : ∀ u ∈ U, inner ℝ (x - y) u = 0) :
    (U.starProjection x : VanillaParamSpace tsSetting.model) = y := by
  set p := (U.starProjection x : VanillaParamSpace tsSetting.model); have hpy : p - y ∈ U := U.sub_mem (U.starProjection_apply_mem x) hy
  have h1 := horth (p - y) hpy; have h2 := U.starProjection_inner_eq_zero x (p - y) hpy
  have h3 : inner ℝ (p - y) (p - y) = 0 := by
    have hsub : p - y = (x - y) - (x - p) := by abel
    nth_rw 1 [hsub]; rw [inner_sub_left, h1, h2, sub_zero]
  rw [real_inner_self_eq_norm_sq, sq_eq_zero_iff, norm_eq_zero] at h3; exact sub_eq_zero.mp h3

private lemma ts_paramToFeat_apply (w : VanillaParamSpace tsSetting.model) (k : Fin 27) : (tsParamToFeat w).ofLp k = w (tsConeIdx k) := rfl

private lemma ts_theta0_sub_sym0_apply (k : Fin 27) :
    (vanillaParamsToEuclid tsTheta0 - vanillaParamsToEuclid tsThetaSym0) (tsConeIdx k) =
      if k.val = 0 ∨ k.val = 1 ∨ k.val = 4 ∨ k.val = 7 then tsSeedEps else if k.val = 2 ∨ k.val = 3 ∨ k.val = 5 ∨ k.val = 6 then -tsSeedEps else 0 := by
  fin_cases k <;> simp only [PiLp.sub_apply] <;> dsimp [vanillaParamsToEuclid, tsConeIdx, tsTheta0, tsThetaSym0] <;> (norm_num; try ring)

private lemma ts_theta0_sub_sym1_apply (k : Fin 27) :
    (vanillaParamsToEuclid tsTheta0 - vanillaParamsToEuclid tsThetaSym1) (tsConeIdx k) =
      if k.val = 4 ∨ k.val = 7 then tsSeedEps else if k.val = 5 ∨ k.val = 6 then -tsSeedEps else 0 := by
  fin_cases k <;> simp only [PiLp.sub_apply] <;> dsimp [vanillaParamsToEuclid, tsConeIdx, tsTheta0, tsThetaSym1] <;> (norm_num; try ring)

private lemma ts_layer0_row_eq_of_perm {u : VanillaParamSpace tsSetting.model} {σ : LayerHiddenPerms tsSetting.model} (hu : paramPermEquiv σ u = u)
    (j₁ j₂ : Fin (tsSetting.model.widths 1)) (hmap : hiddenLayerPerm σ 1 j₁ = j₂) (c : Fin 2) :
    u ⟨0, Sum.inl (j₁, ⟨c.val, by dsimp [tsSetting, tsModel]; omega⟩)⟩ = u ⟨0, Sum.inl (j₂, ⟨c.val, by dsimp [tsSetting, tsModel]; omega⟩)⟩ := by
  have h := congrArg (fun w : VanillaParamSpace tsSetting.model => w ⟨0, Sum.inl (j₂, ⟨c.val, by dsimp [tsSetting, tsModel]; omega⟩)⟩) hu
  change u ⟨0, Sum.inl ((hiddenLayerPerm σ 1).symm j₂, (hiddenLayerPerm σ 0).symm _)⟩ = _ at h
  rwa [hiddenLayerPerm_zero, Equiv.refl_symm, Equiv.refl_apply, (hiddenLayerPerm σ 1).symm_apply_eq.mpr hmap.symm] at h

private lemma ts_orthComplProj_U0_theta0 :
    Paper.Math.DynamicEoS.orthComplProj (tsArch.U 0) (vanillaParamsToEuclid tsTheta0) =
      vanillaParamsToEuclid tsTheta0 - vanillaParamsToEuclid tsThetaSym0 := by
  have hsym : vanillaParamsToEuclid tsThetaSym0 ∈ tsArch.U 0 :=
    ts_mem_U0_of_sym _ (fun c => by fin_cases c <;> rfl) (fun c => by fin_cases c <;> rfl) rfl rfl (fun c => by fin_cases c <;> rfl) (fun c => by fin_cases c <;> rfl)
  rw [Paper.Math.DynamicEoS.orthComplProj, ts_starProjection_eq_of_orth _ _ _ hsym fun u hu => ?_]
  have h01 := ts_layer0_row_eq_of_perm (hu tsSwap01Perm (Or.inr (Or.inl rfl))) ⟨0, by decide⟩ ⟨1, by decide⟩ (by rw [ts_hiddenLayerPerm_swap01]; rfl)
  have h23 := ts_layer0_row_eq_of_perm (hu tsSwap23Perm (Or.inr (Or.inr (Or.inl rfl)))) ⟨2, by decide⟩ ⟨3, by decide⟩ (by rw [ts_hiddenLayerPerm_swap23]; rfl)
  rw [← tsParamToFeat_inner, PiLp.inner_apply, Fin.sum_univ_succ]
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, ts_paramToFeat_apply, RCLike.inner_apply, conj_trivial, ts_theta0_sub_sym0_apply]
  dsimp [tsConeIdx]; norm_num; have e0 := h01 0; have e1 := h01 1; have e2 := h23 0; have e3 := h23 1; dsimp at e0 e1 e2 e3; rw [e0, e1, e2, e3]; ring

private lemma ts_orthComplProj_U1_theta0 :
    Paper.Math.DynamicEoS.orthComplProj (tsArch.U 1) (vanillaParamsToEuclid tsTheta0) =
      vanillaParamsToEuclid tsTheta0 - vanillaParamsToEuclid tsThetaSym1 := by
  have hsym : vanillaParamsToEuclid tsThetaSym1 ∈ tsArch.U 1 :=
    ts_mem_U1_of_sym _ (fun c => by fin_cases c <;> rfl) rfl (fun c => by fin_cases c <;> rfl)
  rw [Paper.Math.DynamicEoS.orthComplProj, ts_starProjection_eq_of_orth _ _ _ hsym fun u hu => ?_]
  have h23 := ts_layer0_row_eq_of_perm (hu tsSwap23Perm (Or.inr rfl)) ⟨2, by decide⟩ ⟨3, by decide⟩ (by rw [ts_hiddenLayerPerm_swap23]; rfl)
  rw [← tsParamToFeat_inner, PiLp.inner_apply, Fin.sum_univ_succ]
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, ts_paramToFeat_apply, RCLike.inner_apply, conj_trivial, ts_theta0_sub_sym1_apply]
  dsimp [tsConeIdx]; norm_num; have e2 := h23 0; have e3 := h23 1; dsimp at e2 e3; rw [e2, e3]; ring

lemma ts_theta0_norms :
    ‖vanillaParamsToEuclid tsTheta0‖ ≤ 1271687 / 500000 ∧ tsArch.r_loc tsTheta0 ≤ 530331 / 1000000 ∧
    ((125607 / 50000000000000000000 : ℝ) ≤ ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U 0) (vanillaParamsToEuclid tsTheta0)‖ ∧
      ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U 0) (vanillaParamsToEuclid tsTheta0)‖ ≤ 50243 / 20000000000000000000) ∧
    ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U 1) (vanillaParamsToEuclid tsTheta0)‖ = 2 * tsSeedEps := by
  refine ⟨?_, ?_, ⟨?_, ?_⟩, ?_⟩
  · rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), ts_euclid_norm_sq_eq]; simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]; dsimp [vanillaParamsToEuclid, tsConeIdx, tsTheta0, tsSeedEps]; norm_num
  · dsimp [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm, tsArch]; rw [Finset.sum_singleton]; refine Real.sqrt_le_iff.mpr ⟨by norm_num, ?_⟩; erw [Fin.sum_univ_four, Fin.sum_univ_two]; dsimp [tsTheta0, tsSeedEps]; norm_num
  · rw [ts_orthComplProj_U0_theta0, ← sq_le_sq₀ (by norm_num) (norm_nonneg _), ts_euclid_norm_sq_eq]; simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, ts_theta0_sub_sym0_apply]; dsimp [tsSeedEps]; norm_num
  · rw [ts_orthComplProj_U0_theta0, ← sq_le_sq₀ (norm_nonneg _) (by norm_num), ts_euclid_norm_sq_eq]; simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, ts_theta0_sub_sym0_apply]; dsimp [tsSeedEps]; norm_num
  · have h2eps_nn : 0 ≤ 2 * tsSeedEps := by linarith [tsSeedEps_bounds.1]
    rw [ts_orthComplProj_U1_theta0, ← sq_eq_sq₀ (norm_nonneg _) h2eps_nn, ts_euclid_norm_sq_eq]; simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, ts_theta0_sub_sym1_apply]; dsimp [tsSeedEps]; norm_num

private lemma ts_theta0_box_in_bounds (k : Fin 27) :
    (tsBoxBounds k).1 ≤ vanillaParamsToEuclid tsTheta0 (tsConeIdx k) ∧ vanillaParamsToEuclid tsTheta0 (tsConeIdx k) ≤ (tsBoxBounds k).2 := by
  have heps := tsSeedEps_bounds; fin_cases k <;> dsimp [vanillaParamsToEuclid, tsBoxBounds, tsConeIdx, tsTheta0] <;> norm_num <;> constructor <;> linarith [heps.1, heps.2]

lemma ts_hθ0_inBoxCone : tsInBoxCone tsTheta0 := by
  intro r; set k : Fin 27 := ⟨r.val / 2, by omega⟩; have hk_pos := ts_coneGradCap_pos k; have hbd := ts_theta0_box_in_bounds k
  dsimp [tsConeCoord, tsConeVec, tsConeThresh]; rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]; split_ifs with hmod
  · rw [one_div, inv_mul_eq_div]; exact div_le_div_of_nonneg_right hbd.1 hk_pos.le
  · rw [show (-1 / tsConeGradCap k) * vanillaParamsToEuclid tsTheta0 (tsConeIdx k) = (-(vanillaParamsToEuclid tsTheta0 (tsConeIdx k))) / tsConeGradCap k by ring]
    exact div_le_div_of_nonneg_right (neg_le_neg hbd.2) hk_pos.le

lemma ts_hθ0_corridor : ∀ s : Fin 2, tsArch.StageCorridor s tsTheta0 := by
  intro s; refine ⟨ts_inParamBall_of_inBoxCone ts_hθ0_inBoxCone, ?_, ts_hθ0_inBoxCone⟩
  dsimp [VanillaStageArchitecture.InStageTube, tsArch]; rcases witness_fin2_cases s with rfl | rfl
  · exact ts_theta0_norms.2.2.1.2.trans (by norm_num)
  · change ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U 1) (vanillaParamsToEuclid tsTheta0)‖ ≤ 1 / 100; rw [ts_theta0_norms.2.2.2]; dsimp [tsSeedEps]; norm_num

end
end
end Paper.CoherentFitting
