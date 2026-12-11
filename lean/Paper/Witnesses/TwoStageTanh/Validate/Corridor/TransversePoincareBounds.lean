module

public import Paper.Witnesses.TwoStageTanh.Validate.Corridor.CorridorAnalyticBounds
public import Paper.Witnesses.Common.Smoothness.TransverseBounds
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Corridor.TransversePoincareBounds — Transverse & Poincaré Caps

Proves the 2-stage transverse projection Lipschitz bounds (`ts_orthCompl_grad_mul_bound`,
`ts_hL_trans_bdd`, `ts_L_trans_sup_0_le`, `ts_L_trans_sup_1_le`, `ts_L_trans_sup_le`) and
complete-graph Poincaré double-suppression bounds (`ts_M_frob_sq_sup_le`, `ts_double_supp_cap`)
for `tsArch` on `Fin 1024` (`m_b = 512`, `lam_in = 1048576`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: 2-Stage Swap Symmetry & Tube Pairwise Geometry -/

private def TsPairSym (j0 j1 : Fin 4) (v : VanillaParamSpace tsSetting.model) : Prop :=
  (∀ c : Fin 2, v ⟨0, Sum.inl (j0, c)⟩ = v ⟨0, Sum.inl (j1, c)⟩) ∧ v ⟨0, Sum.inr j0⟩ = v ⟨0, Sum.inr j1⟩ ∧
  (∀ c : Fin 3, v ⟨1, Sum.inl (c, j0)⟩ = v ⟨1, Sum.inl (c, j1)⟩)

private lemma ts_tpb_fin_cast_val {a b : ℕ} (hab : a = b) (h : Fin a = Fin b) (x : Fin a) : (Equiv.cast h x).val = x.val := by subst hab; rfl

private lemma ts_tpb_hidden0 (σ : LayerHiddenPerms tsSetting.model) (c : Fin (tsSetting.model.widths 0)) :
    (hiddenLayerPerm σ 0).symm c = c := by rw [hiddenLayerPerm_zero]; rfl

private lemma ts_tpb_hidden2 (σ : LayerHiddenPerms tsSetting.model) (r : Fin (tsSetting.model.widths 2)) :
    (hiddenLayerPerm σ 2).symm r = r := by change (hiddenLayerPerm σ (Fin.last 2)).symm r = r; rw [hiddenLayerPerm_last]; rfl

private lemma ts_tpb_hlp_lift (p : Equiv.Perm (Fin 4)) (j : Fin (tsSetting.model.widths 1)) :
    (hiddenLayerPerm (tsLiftHiddenPerm p) 1 j).val = (p ⟨j.val, j.isLt⟩).val := by
  unfold hiddenLayerPerm
  have hne0 : (1 : Fin (tsSetting.model.depth + 2)).val ≠ 0 := by decide
  have hlt : (1 : Fin (tsSetting.model.depth + 2)).val < tsSetting.model.depth + 1 := by decide
  simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply]
  let idx : Fin tsSetting.model.depth := ⟨(1 : Fin 3).val - 1, by dsimp [tsSetting, tsModel]; omega⟩
  have hidx : idx.succ.castSucc = 1 := by ext; simp [idx]
  have hweq : tsSetting.model.widths idx.succ.castSucc = tsSetting.model.widths 1 := by rw [hidx]
  rw [ts_tpb_fin_cast_val hweq _ _]
  have hlift : ∀ x : Fin (tsSetting.model.widths idx.succ.castSucc),
      (tsLiftHiddenPerm p idx x).val = (p ⟨x.val, by fin_cases idx; exact x.isLt⟩).val := fun x => by
    dsimp [tsLiftHiddenPerm]; have hw4 : tsSetting.model.widths idx.succ.castSucc = 4 := by fin_cases idx; rfl
    change (Equiv.cast (congrArg Fin hw4.symm) (p (Equiv.cast (congrArg Fin hw4) x))).val = _
    rw [ts_tpb_fin_cast_val hw4.symm _ _]; exact congrArg (fun z => (p z).val) (Fin.ext (ts_tpb_fin_cast_val hw4 _ x))
  rw [hlift]; exact congrArg (fun z => (p z).val) (Fin.ext (ts_tpb_fin_cast_val hweq.symm (congrArg Fin hweq.symm) j))

private lemma ts_tpb_hlp_lift_symm (p : Equiv.Perm (Fin 4)) (j : Fin (tsSetting.model.widths 1)) :
    ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm j).val = (p.symm ⟨j.val, j.isLt⟩).val := by
  have h : hiddenLayerPerm (tsLiftHiddenPerm p) 1 ⟨(p.symm ⟨j.val, j.isLt⟩).val, (p.symm ⟨j.val, j.isLt⟩).isLt⟩ = j := by
    apply Fin.ext; rw [ts_tpb_hlp_lift]; exact congrArg Fin.val (Equiv.apply_symm_apply p ⟨j.val, j.isLt⟩)
  exact congrArg Fin.val ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm_apply_eq.mpr h.symm)

private lemma ts_tpb_mem_lift (p : Equiv.Perm (Fin 4)) (v : VanillaParamSpace tsSetting.model)
    (hW0 : ∀ r c, v ⟨0, Sum.inl (⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩, c)⟩ = v ⟨0, Sum.inl (r, c)⟩)
    (hb0 : ∀ r, v ⟨0, Sum.inr ⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩⟩ = v ⟨0, Sum.inr r⟩)
    (hW1 : ∀ c r, v ⟨1, Sum.inl (c, ⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩)⟩ = v ⟨1, Sum.inl (c, r)⟩) :
    paramPermEquiv (tsLiftHiddenPerm p) v = v := by
  have hs : ∀ r : Fin (tsSetting.model.widths 1), (hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm r =
      ⟨(p.symm ⟨r.val, r.isLt⟩).val, (p.symm ⟨r.val, r.isLt⟩).isLt⟩ := fun r => Fin.ext (ts_tpb_hlp_lift_symm p r)
  ext ⟨i, ⟨r, c⟩ | r⟩ <;> rcases witness_fin2_cases i with rfl | rfl
  · change v ⟨0, Sum.inl ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm r, (hiddenLayerPerm (tsLiftHiddenPerm p) 0).symm c)⟩ = _
    rw [ts_tpb_hidden0, hs]; exact hW0 r c
  · change v ⟨1, Sum.inl ((hiddenLayerPerm (tsLiftHiddenPerm p) 2).symm r, (hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm c)⟩ = _
    rw [ts_tpb_hidden2, hs]; exact hW1 r c
  · change v ⟨0, Sum.inr ((hiddenLayerPerm (tsLiftHiddenPerm p) 1).symm r)⟩ = _; rw [hs]; exact hb0 r
  · change v ⟨1, Sum.inr ((hiddenLayerPerm (tsLiftHiddenPerm p) 2).symm r)⟩ = _; rw [ts_tpb_hidden2]

private lemma ts_mem_U_of_pairSym (s : Fin 2) (v : VanillaParamSpace tsSetting.model)
    (h01 : s = 0 → TsPairSym 0 1 v) (h23 : TsPairSym 2 3 v) : v ∈ tsArch.U s.castSucc := by
  have hrefl : paramPermEquiv (fun _ : Fin tsSetting.model.depth => Equiv.refl _) v = v := by
    have h1 : ∀ j : Fin (tsSetting.model.widths 1), hiddenLayerPerm (fun _ : Fin tsSetting.model.depth => Equiv.refl _) 1 j = j := fun j => by
      unfold hiddenLayerPerm; simp only [show (1 : Fin 3).val ≠ 0 by decide, ↓reduceDIte, show (1 : Fin 3).val < 2 by decide, Equiv.trans_apply, Equiv.refl_apply]
      exact Fin.ext (by rw [ts_tpb_fin_cast_val (by rfl), ts_tpb_fin_cast_val (by rfl)])
    ext ⟨i, ⟨r, c⟩ | r⟩ <;> rcases witness_fin2_cases i with rfl | rfl
    · change v ⟨0, Sum.inl ((hiddenLayerPerm (fun _ => Equiv.refl _) 1).symm r, (hiddenLayerPerm (fun _ => Equiv.refl _) 0).symm c)⟩ = _
      rw [ts_tpb_hidden0, (Equiv.symm_apply_eq _).mpr (h1 r)]
    · change v ⟨1, Sum.inl ((hiddenLayerPerm (fun _ => Equiv.refl _) 2).symm r, (hiddenLayerPerm (fun _ => Equiv.refl _) 1).symm c)⟩ = _
      rw [ts_tpb_hidden2, (Equiv.symm_apply_eq _).mpr (h1 c)]
    · change v ⟨0, Sum.inr ((hiddenLayerPerm (fun _ => Equiv.refl _) 1).symm r)⟩ = _; rw [(Equiv.symm_apply_eq _).mpr (h1 r)]
    · change v ⟨1, Sum.inr ((hiddenLayerPerm (fun _ => Equiv.refl _) 2).symm r)⟩ = _; rw [ts_tpb_hidden2]
  have hsw23 : paramPermEquiv tsSwap23Perm v = v := ts_tpb_mem_lift tsPerm23 v (fun r c => by fin_cases r <;> first | rfl | exact h23.1 c | exact (h23.1 c).symm)
    (fun r => by fin_cases r <;> first | rfl | exact h23.2.1 | exact h23.2.1.symm) (fun c r => by fin_cases r <;> first | rfl | exact h23.2.2 c | exact (h23.2.2 c).symm)
  rcases witness_fin2_cases s with rfl | rfl
  · intro π hπ; dsimp [tsArch, tsChain] at hπ; rcases hπ with rfl | rfl | rfl | rfl
    · exact hrefl
    · have h := h01 rfl; exact ts_tpb_mem_lift tsPerm01 v (fun r c => by fin_cases r <;> first | rfl | exact h.1 c | exact (h.1 c).symm)
        (fun r => by fin_cases r <;> first | rfl | exact h.2.1 | exact h.2.1.symm) (fun c r => by fin_cases r <;> first | rfl | exact h.2.2 c | exact (h.2.2 c).symm)
    · exact hsw23
    · have h := h01 rfl; exact ts_tpb_mem_lift tsPermBoth v
        (fun r c => by fin_cases r <;> first | exact (h.1 c).symm | exact h.1 c | exact (h23.1 c).symm | exact h23.1 c)
        (fun r => by fin_cases r <;> first | exact h.2.1.symm | exact h.2.1 | exact h23.2.1.symm | exact h23.2.1)
        (fun c r => by fin_cases r <;> first | exact (h.2.2 c).symm | exact h.2.2 c | exact (h23.2.2 c).symm | exact h23.2.2 c)
  · intro π hπ; dsimp [tsArch, tsChain] at hπ; rcases hπ with rfl | rfl; exact hrefl; exact hsw23

private lemma ts_pairSym_of_perm {P : VanillaParamSpace tsSetting.model} {σ : LayerHiddenPerms tsSetting.model}
    (hP : paramPermEquiv σ P = P) {j0 j1 : Fin 4} (hj : (hiddenLayerPerm σ 1).symm j1 = j0) : TsPairSym j0 j1 P := by
  refine ⟨fun c => ?_, ?_, fun c => ?_⟩
  · have h := congrArg (fun w : VanillaParamSpace tsSetting.model => w ⟨0, Sum.inl (j1, c)⟩) hP
    change P ⟨0, Sum.inl ((hiddenLayerPerm σ 1).symm j1, (hiddenLayerPerm σ 0).symm c)⟩ = _ at h; rwa [ts_tpb_hidden0, hj] at h
  · have h := congrArg (fun w : VanillaParamSpace tsSetting.model => w ⟨0, Sum.inr j1⟩) hP
    change P ⟨0, Sum.inr ((hiddenLayerPerm σ 1).symm j1)⟩ = _ at h; rwa [hj] at h
  · have h := congrArg (fun w : VanillaParamSpace tsSetting.model => w ⟨1, Sum.inl (c, j1)⟩) hP
    change P ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm c, (hiddenLayerPerm σ 1).symm j1)⟩ = _ at h; rwa [ts_tpb_hidden2, hj] at h

private noncomputable def tsPairR0Sq (θ : VanillaParams tsSetting.model) (j0 j1 : Fin 4) : ℝ :=
  (((θ 0).W j0 0 - (θ 0).W j1 0) / 2) ^ 2 + (((θ 0).W j0 1 - (θ 0).W j1 1) / 2) ^ 2 + (((θ 0).b j0 - (θ 0).b j1) / 2) ^ 2

private noncomputable def tsPairR1Sq (θ : VanillaParams tsSetting.model) (j0 j1 : Fin 4) : ℝ :=
  ∑ c : Fin 3, (((θ 1).W c j0 - (θ 1).W c j1) / 2) ^ 2

private lemma ts_euclid_norm_sq_sigma (v : VanillaParamSpace tsSetting.model) :
    ‖v‖ ^ 2 = (∑ j : Fin 4, ∑ c : Fin 2, (v ⟨0, Sum.inl (j, c)⟩) ^ 2) + (∑ j : Fin 4, (v ⟨0, Sum.inr j⟩) ^ 2) +
      (∑ c : Fin 3, ∑ j : Fin 4, (v ⟨1, Sum.inl (c, j)⟩) ^ 2) + (∑ c : Fin 3, (v ⟨1, Sum.inr c⟩) ^ 2) := by
  rw [ts_euclid_norm_sq_eq]
  trans (∑ x : VanillaParamIdx tsSetting.model, (v x) ^ 2)
  · exact Fintype.sum_equiv tsParamIdxEquiv.symm _ _ fun _ => rfl
  · rw [Fintype.sum_sigma, Fin.sum_univ_two]; simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]; rw [← add_assoc]; rfl

private lemma ts_tube_z_diff_sq_le (s : Fin 2) (θ : VanillaParams tsSetting.model) (p : Fin 4) :
    let Δ := Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaParamsToEuclid θ)
    (s = 0 → 2 * (tsPairR0Sq θ 0 1 + tsPairR1Sq θ 0 1 + tsPairR0Sq θ 2 3 + tsPairR1Sq θ 2 3) ≤ ‖Δ‖ ^ 2) ∧
    2 * (tsPairR0Sq θ 2 3 + tsPairR1Sq θ 2 3) ≤ ‖Δ‖ ^ 2 ∧
    (tsProtoZ0 θ 0 p - tsProtoZ0 θ 1 p) ^ 2 ≤ 4 * (1 + (tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2) * tsPairR0Sq θ 0 1 ∧
    (tsProtoZ0 θ 2 p - tsProtoZ0 θ 3 p) ^ 2 ≤ 4 * (1 + (tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2) * tsPairR0Sq θ 2 3 := by
  intro Δ; set P := ((tsArch.U s.castSucc).starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace tsSetting.model)
  have hP := (tsArch.U s.castSucc).starProjection_apply_mem (vanillaParamsToEuclid θ)
  have hP1 : P ∈ tsArch.U 1 := by rcases witness_fin2_cases s with rfl | rfl; exact tsArch.h_nested 0 hP; exact hP
  have h23 : TsPairSym 2 3 P := ts_pairSym_of_perm (hP1 tsSwap23Perm (Or.inr rfl)) (j0 := 2) (j1 := 3)
    (Fin.ext (by dsimp [tsSwap23Perm]; rw [ts_tpb_hlp_lift_symm tsPerm23 3]; decide))
  have h2ab : ∀ a b : ℝ, 2 * ((a - b) / 2) ^ 2 ≤ a ^ 2 + b ^ 2 := fun a b => by nlinarith [sq_nonneg (a + b)]
  have hdiv : ∀ {j0 j1 : Fin 4}, TsPairSym j0 j1 P → 2 * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1) ≤
      ((Δ ⟨0, Sum.inl (j0, 0)⟩) ^ 2 + (Δ ⟨0, Sum.inl (j1, 0)⟩) ^ 2) + ((Δ ⟨0, Sum.inl (j0, 1)⟩) ^ 2 + (Δ ⟨0, Sum.inl (j1, 1)⟩) ^ 2) +
      ((Δ ⟨0, Sum.inr j0⟩) ^ 2 + (Δ ⟨0, Sum.inr j1⟩) ^ 2) + ∑ c : Fin 3, ((Δ ⟨1, Sum.inl (c, j0)⟩) ^ 2 + (Δ ⟨1, Sum.inl (c, j1)⟩) ^ 2) := fun {j0 j1} hs => by
    have eW0 : ∀ c : Fin 2, ((θ 0).W j0 c - (θ 0).W j1 c) / 2 = (Δ ⟨0, Sum.inl (j0, c)⟩ - Δ ⟨0, Sum.inl (j1, c)⟩) / 2 := fun c => by
      change _ = ((θ 0).W j0 c - P ⟨0, Sum.inl (j0, c)⟩ - ((θ 0).W j1 c - P ⟨0, Sum.inl (j1, c)⟩)) / 2; rw [hs.1 c]; ring
    have eb : ((θ 0).b j0 - (θ 0).b j1) / 2 = (Δ ⟨0, Sum.inr j0⟩ - Δ ⟨0, Sum.inr j1⟩) / 2 := by
      change _ = ((θ 0).b j0 - P ⟨0, Sum.inr j0⟩ - ((θ 0).b j1 - P ⟨0, Sum.inr j1⟩)) / 2; rw [hs.2.1]; ring
    have ew1 : ∀ c : Fin 3, ((θ 1).W c j0 - (θ 1).W c j1) / 2 = (Δ ⟨1, Sum.inl (c, j0)⟩ - Δ ⟨1, Sum.inl (c, j1)⟩) / 2 := fun c => by
      change _ = ((θ 1).W c j0 - P ⟨1, Sum.inl (c, j0)⟩ - ((θ 1).W c j1 - P ⟨1, Sum.inl (c, j1)⟩)) / 2; rw [hs.2.2 c]; ring
    dsimp [tsPairR0Sq, tsPairR1Sq]; simp only [Fin.sum_univ_three]; rw [eW0 0, eW0 1, eb, ew1 0, ew1 1, ew1 2]; simp only [mul_add]
    exact add_le_add (add_le_add (add_le_add (h2ab _ _) (h2ab _ _)) (h2ab _ _)) (add_le_add (add_le_add (h2ab _ _) (h2ab _ _)) (h2ab _ _))
  have hz_pair : ∀ j0 j1 : Fin 4, (tsProtoZ0 θ j0 p - tsProtoZ0 θ j1 p) ^ 2 ≤ 4 * (1 + (tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2) * tsPairR0Sq θ j0 j1 := fun j0 j1 => by
    set a := ((θ 0).W j0 0 - (θ 0).W j1 0) / 2; set b := ((θ 0).W j0 1 - (θ 0).W j1 1) / 2; set c := ((θ 0).b j0 - (θ 0).b j1) / 2
    rw [show tsProtoZ0 θ j0 p - tsProtoZ0 θ j1 p = 2 * (a * tsProtoX p 0 + b * tsProtoX p 1 + c) by dsimp [tsProtoZ0, a, b, c]; ring]
    rw [show tsPairR0Sq θ j0 j1 = a ^ 2 + b ^ 2 + c ^ 2 from rfl]
    nlinarith [sq_nonneg (a * tsProtoX p 1 - b * tsProtoX p 0), sq_nonneg (a - c * tsProtoX p 0), sq_nonneg (b - c * tsProtoX p 1)]
  refine ⟨fun hs0 => ?_, ?_, hz_pair 0 1, hz_pair 2 3⟩
  · subst hs0; have h01 := hdiv (ts_pairSym_of_perm (hP tsSwap01Perm (Or.inr (Or.inl rfl))) (j0 := 0) (j1 := 1)
      (Fin.ext (by dsimp [tsSwap01Perm]; rw [ts_tpb_hlp_lift_symm tsPerm01 1]; decide)))
    have h23b := hdiv h23; have hb1_nn : 0 ≤ ∑ c : Fin 3, (Δ ⟨1, Sum.inr c⟩) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    rw [ts_euclid_norm_sq_sigma]; simp only [Fin.sum_univ_four, Fin.sum_univ_two, Fin.sum_univ_three] at h01 h23b hb1_nn ⊢; linarith
  · have h23b := hdiv h23; have hnn : ∀ idx : VanillaParamIdx tsSetting.model, 0 ≤ (Δ idx) ^ 2 := fun _ => sq_nonneg _
    rw [ts_euclid_norm_sq_sigma]; simp only [Fin.sum_univ_four, Fin.sum_univ_two, Fin.sum_univ_three] at h23b ⊢
    linarith [hnn ⟨0, Sum.inl (0, 0)⟩, hnn ⟨0, Sum.inl (0, 1)⟩, hnn ⟨0, Sum.inl (1, 0)⟩, hnn ⟨0, Sum.inl (1, 1)⟩, hnn ⟨0, Sum.inr 0⟩,
      hnn ⟨0, Sum.inr 1⟩, hnn ⟨1, Sum.inl (0, 0)⟩, hnn ⟨1, Sum.inl (0, 1)⟩, hnn ⟨1, Sum.inl (1, 0)⟩, hnn ⟨1, Sum.inl (1, 1)⟩,
      hnn ⟨1, Sum.inl (2, 0)⟩, hnn ⟨1, Sum.inl (2, 1)⟩, hnn ⟨1, Sum.inr 0⟩, hnn ⟨1, Sum.inr 1⟩, hnn ⟨1, Sum.inr 2⟩]

/-! ## Section 2: Simplex Bounds, `sech²` Lipschitz & Transverse Ratio `L_trans_sup` -/

private lemma ts_sech2_lip (a b : ℝ) : |(1 - Real.tanh a ^ 2) - (1 - Real.tanh b ^ 2)| ≤ (77 / 100 : ℝ) * |a - b| := by
  let f : ℝ → ℝ := fun z => 1 - Real.tanh z ^ 2; let f' : ℝ → ℝ := fun z => -2 * Real.tanh z * (1 - Real.tanh z ^ 2)
  have hf_deriv : ∀ z ∈ Set.univ, HasDerivWithinAt f (f' z) Set.univ z := fun z _ => by
    have ht : HasDerivAt Real.tanh (1 - Real.tanh z ^ 2) z := vanillaActivation_deriv_spec.1 z
    exact (((hasDerivAt_const z (1 : ℝ)).sub (ht.pow 2)).congr_deriv (by dsimp only [f']; ring)).hasDerivWithinAt
  have hf_bd : ∀ z ∈ Set.univ, ‖f' z‖ ≤ (77 / 100 : ℝ) := fun z _ => by
    rw [Real.norm_eq_abs, ← sq_le_sq₀ (abs_nonneg _) (by norm_num), sq_abs]; have hlt := abs_lt.mp (witness_tanh_abs_lt_one z)
    have hnonneg : 0 ≤ 4 * (1 - 3 * Real.tanh z ^ 2) ^ 2 * (4 - 3 * Real.tanh z ^ 2) := mul_nonneg (mul_nonneg (by norm_num) (sq_nonneg _)) (by nlinarith [hlt.1, hlt.2])
    have hpoly : 4 * (Real.tanh z ^ 2) * (1 - Real.tanh z ^ 2) ^ 2 ≤ 16 / 27 := by
      linarith [show 16 - 27 * (4 * (Real.tanh z ^ 2) * (1 - Real.tanh z ^ 2) ^ 2) = 4 * (1 - 3 * Real.tanh z ^ 2) ^ 2 * (4 - 3 * Real.tanh z ^ 2) by ring]
    calc (f' z) ^ 2 = 4 * (Real.tanh z ^ 2) * (1 - Real.tanh z ^ 2) ^ 2 := by dsimp [f']; ring
      _ ≤ 16 / 27 := hpoly
      _ ≤ (77 / 100 : ℝ) ^ 2 := by norm_num
  simpa only [Real.norm_eq_abs] using Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hf_deriv hf_bd convex_univ (Set.mem_univ b) (Set.mem_univ a)

private lemma ts_ceOutGrad_sq_sum_le (θ : VanillaParams tsSetting.model) (p : Fin 4) : ∑ c : Fin 3, (tsProtoCEOutGrad θ p c) ^ 2 ≤ 2 := by
  have hsim : ∀ {a b c : ℝ}, 0 ≤ b → 0 ≤ c → a + b + c = 1 → (a - 1) ^ 2 + b ^ 2 + c ^ 2 ≤ 2 * (1 - a) ^ 2 := fun {a b c} hb hc hs => by
    rw [show a - 1 = -(b + c) by linarith, show 1 - a = b + c by linarith]; nlinarith [mul_nonneg hb hc]
  rw [Fin.sum_univ_three]; dsimp [tsProtoCEOutGrad]; fin_cases p <;> dsimp [tsProtoY] <;> norm_num
  · have hp0 := ts_protoSoftmax_pos_lt_one θ 0 0; have hp1 := ts_protoSoftmax_pos_lt_one θ 1 0
    have hp2 := ts_protoSoftmax_pos_lt_one θ 2 0; have hsum := ts_protoSoftmax_sum_one θ 0
    exact (hsim hp1.1.le hp2.1.le hsum).trans (by nlinarith [hp0.1, hp0.2])
  · have hp0 := ts_protoSoftmax_pos_lt_one θ 0 1; have hp1 := ts_protoSoftmax_pos_lt_one θ 1 1
    have hp2 := ts_protoSoftmax_pos_lt_one θ 2 1; have hsum := ts_protoSoftmax_sum_one θ 1
    have h := hsim hp0.1.le hp2.1.le (by linarith : tsProtoSoftmax θ 1 1 + tsProtoSoftmax θ 0 1 + tsProtoSoftmax θ 2 1 = 1); nlinarith [hp1.1, hp1.2]
  · have hp0 := ts_protoSoftmax_pos_lt_one θ 0 2; have hp1 := ts_protoSoftmax_pos_lt_one θ 1 2
    have hp2 := ts_protoSoftmax_pos_lt_one θ 2 2; have hsum := ts_protoSoftmax_sum_one θ 2
    have h := hsim hp0.1.le hp1.1.le (by linarith : tsProtoSoftmax θ 2 2 + tsProtoSoftmax θ 0 2 + tsProtoSoftmax θ 1 2 = 1); nlinarith [hp2.1, hp2.2]
  · have hp0 := ts_protoSoftmax_pos_lt_one θ 0 3; have hp1 := ts_protoSoftmax_pos_lt_one θ 1 3
    have hp2 := ts_protoSoftmax_pos_lt_one θ 2 3; have hsum := ts_protoSoftmax_sum_one θ 3
    have h := hsim hp0.1.le hp1.1.le (by linarith : tsProtoSoftmax θ 2 3 + tsProtoSoftmax θ 0 3 + tsProtoSoftmax θ 1 3 = 1); nlinarith [hp2.1, hp2.2]

private lemma ts_dz_abs_le {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (p j : Fin 4) :
    |∑ q : Fin 3, tsProtoCEOutGrad θ p q * (θ 1).W q j| ≤ if j.val < 2 then (10323 / 4096 : ℝ) else 1275 / 4096 := by
  have hp0 := ts_protoSoftmax_pos_lt_one θ 0 p; have hp1 := ts_protoSoftmax_pos_lt_one θ 1 p
  have hp2 := ts_protoSoftmax_pos_lt_one θ 2 p; have hsum := ts_protoSoftmax_sum_one θ p
  have hconv : ∀ {w0 w1 w2 lo hi wy : ℝ}, (lo ≤ w0 ∧ w0 ≤ hi) → (lo ≤ w1 ∧ w1 ≤ hi) → (lo ≤ w2 ∧ w2 ≤ hi) → (lo ≤ wy ∧ wy ≤ hi) →
      |(tsProtoSoftmax θ 0 p * w0 + tsProtoSoftmax θ 1 p * w1 + tsProtoSoftmax θ 2 p * w2) - wy| ≤ hi - lo := fun {w0 w1 w2 lo hi wy} hw0 hw1 hw2 hwy => by
    have hlo := add_le_add (add_le_add (mul_le_mul_of_nonneg_left hw0.1 hp0.1.le) (mul_le_mul_of_nonneg_left hw1.1 hp1.1.le)) (mul_le_mul_of_nonneg_left hw2.1 hp2.1.le)
    have hhi := add_le_add (add_le_add (mul_le_mul_of_nonneg_left hw0.2 hp0.1.le) (mul_le_mul_of_nonneg_left hw1.2 hp1.1.le)) (mul_le_mul_of_nonneg_left hw2.2 hp2.1.le)
    rw [abs_le]; constructor <;> linarith [show tsProtoSoftmax θ 0 p * lo + tsProtoSoftmax θ 1 p * lo + tsProtoSoftmax θ 2 p * lo = lo by rw [← add_mul, ← add_mul, hsum, one_mul],
      show tsProtoSoftmax θ 0 p * hi + tsProtoSoftmax θ 1 p * hi + tsProtoSoftmax θ 2 p * hi = hi by rw [← add_mul, ← add_mul, hsum, one_mul]]
  rw [show ∑ q : Fin 3, tsProtoCEOutGrad θ p q * (θ 1).W q j = (tsProtoSoftmax θ 0 p * (θ 1).W 0 j + tsProtoSoftmax θ 1 p * (θ 1).W 1 j +
      tsProtoSoftmax θ 2 p * (θ 1).W 2 j) - (θ 1).W (tsProtoY p) j by rw [Fin.sum_univ_three]; dsimp [tsProtoCEOutGrad]; fin_cases p <;> dsimp [tsProtoY] <;> norm_num <;> ring]
  by_cases hj : j.val < 2 <;> simp only [hj, ↓reduceIte]
  · have hw0 : (-1517 / 4096 : ℝ) ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 4403 / 2048 := ⟨by linarith [(hb.hW1_0_01 j hj).1], (hb.hW1_0_01 j hj).2⟩
    have hw1 : (-1517 / 4096 : ℝ) ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ 4403 / 2048 := ⟨by linarith [(hb.hW1_1_01 j hj).1], by linarith [(hb.hW1_1_01 j hj).2]⟩
    have hw2 : (-1517 / 4096 : ℝ) ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ 4403 / 2048 := ⟨(hb.hW1_2_01 j hj).1, by linarith [(hb.hW1_2_01 j hj).2]⟩
    exact (hconv hw0 hw1 hw2 (by fin_cases p <;> dsimp [tsProtoY] <;> first | exact hw0 | exact hw1 | exact hw2)).trans_eq (by norm_num)
  · have hj' : 2 ≤ j.val := by omega
    have hw0 : (-485 / 4096 : ℝ) ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 395 / 2048 := ⟨by linarith [(hb.hW1_0_23 j hj').1], (hb.hW1_0_23 j hj').2⟩
    have hw1 : (-485 / 4096 : ℝ) ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ 395 / 2048 := ⟨by linarith [(hb.hW1_1_23 j hj').1], by linarith [(hb.hW1_1_23 j hj').2]⟩
    have hw2 : (-485 / 4096 : ℝ) ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ 395 / 2048 := ⟨(hb.hW1_2_23 j hj').1, by linarith [(hb.hW1_2_23 j hj').2]⟩
    exact (hconv hw0 hw1 hw2 (by fin_cases p <;> dsimp [tsProtoY] <;> first | exact hw0 | exact hw1 | exact hw2)).trans_eq (by norm_num)

private noncomputable def tsPairSens (θ : VanillaParams tsSetting.model) (p j : Fin 4) : ℝ :=
  (∑ q : Fin 3, tsProtoCEOutGrad θ p q * (θ 1).W q j) * tsProtoS0 θ j p

private noncomputable def tsPairAvg (s : Fin 2) (f : Fin 4 → ℝ) (j : Fin 4) : ℝ :=
  if s.val = 0 ∧ j.val < 2 then (f 0 + f 1) / 2 else if 2 ≤ j.val then (f 2 + f 3) / 2 else f j

private noncomputable def tsSymGradApprox (s : Fin 2) (θ : VanillaParams tsSetting.model) (p : Fin 4) : VanillaParamSpace tsSetting.model :=
  WithLp.toLp 2 fun ⟨i, idx⟩ =>
    if hi0 : i.val = 0 then have hi : i = 0 := Fin.ext hi0
      match idx with
      | Sum.inl (j, c) => tsPairAvg s (tsPairSens θ p) ⟨j.val, by subst hi; exact j.isLt⟩ * tsProtoX p ⟨c.val, by subst hi; exact c.isLt⟩
      | Sum.inr j => tsPairAvg s (tsPairSens θ p) ⟨j.val, by subst hi; exact j.isLt⟩
    else have hi1 : i.val = 1 := by have h := i.isLt; dsimp [tsSetting, tsModel] at h; omega
      have hi : i = 1 := Fin.ext hi1
      match idx with
      | Sum.inl (c, j) => tsProtoCEOutGrad θ p ⟨c.val, by subst hi; exact c.isLt⟩ * tsPairAvg s (fun k => tsProtoH0 θ k p) ⟨j.val, by subst hi; exact j.isLt⟩
      | Sum.inr c => tsProtoCEOutGrad θ p ⟨c.val, by subst hi; exact c.isLt⟩

private noncomputable def tsPairDiffSq (θ : VanillaParams tsSetting.model) (p j0 j1 : Fin 4) : ℝ :=
  (1 / 2 : ℝ) * (1 + (tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2) * (tsPairSens θ p j0 - tsPairSens θ p j1) ^ 2 +
    (1 / 2 : ℝ) * (∑ c : Fin 3, (tsProtoCEOutGrad θ p c) ^ 2) * (tsProtoH0 θ j0 p - tsProtoH0 θ j1 p) ^ 2

private lemma ts_pairDiffSq_le {θ : VanillaParams tsSetting.model} (p j0 j1 : Fin 4) {dz_hi cap : ℝ} (hdz_pos : 0 < dz_hi)
    (hdz_le : ∀ j ∈ ({j0, j1} : Finset (Fin 4)), |∑ q : Fin 3, tsProtoCEOutGrad θ p q * (θ 1).W q j| ≤ dz_hi)
    (hz_le : (tsProtoZ0 θ j0 p - tsProtoZ0 θ j1 p) ^ 2 ≤ 4 * (1 + (tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2) * tsPairR0Sq θ j0 j1)
    (hcap : (1 / 4 : ℝ) * (10497 / 4096 : ℝ) * (dz_hi ^ 2 * (77 / 100 : ℝ) ^ 2 * 4 * (10497 / 4096 : ℝ) + 16) ≤ cap) :
    tsPairDiffSq θ p j0 j1 ≤ cap * (2 * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1)) := by
  set xsq := 1 + (tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2; have hx_pos : 0 < xsq := by positivity
  have hx_le : xsq ≤ 10497 / 4096 := by dsimp [xsq, tsProtoX]; split_ifs <;> norm_num
  have hh_sq : (tsProtoH0 θ j0 p - tsProtoH0 θ j1 p) ^ 2 ≤ 4 * xsq * tsPairR0Sq θ j0 j1 := by
    have h1 := pow_le_pow_left₀ (abs_nonneg _) (witness_tanh_one_lip (tsProtoZ0 θ j0 p) (tsProtoZ0 θ j1 p)) 2
    dsimp [tsProtoH0]; rw [sq_abs, sq_abs] at h1; exact h1.trans hz_le
  set dz0 := ∑ q : Fin 3, tsProtoCEOutGrad θ p q * (θ 1).W q j0; set dz1 := ∑ q : Fin 3, tsProtoCEOutGrad θ p q * (θ 1).W q j1
  have hr1_nn : 0 ≤ tsPairR1Sq θ j0 j1 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hX2 : ((dz0 - dz1) * tsProtoS0 θ j0 p) ^ 2 ≤ 8 * tsPairR1Sq θ j0 j1 := by
    have hdz_diff : (dz0 - dz1) ^ 2 ≤ 4 * (∑ q : Fin 3, (tsProtoCEOutGrad θ p q) ^ 2) * tsPairR1Sq θ j0 j1 := by
      rw [show dz0 - dz1 = 2 * (tsProtoCEOutGrad θ p 0 * (((θ 1).W 0 j0 - (θ 1).W 0 j1) / 2) + tsProtoCEOutGrad θ p 1 * (((θ 1).W 1 j0 - (θ 1).W 1 j1) / 2) +
          tsProtoCEOutGrad θ p 2 * (((θ 1).W 2 j0 - (θ 1).W 2 j1) / 2)) by simp only [dz0, dz1, Fin.sum_univ_three]; ring]
      dsimp [tsPairR1Sq]; simp only [Fin.sum_univ_three]; set r0 := tsProtoCEOutGrad θ p 0; set r1 := tsProtoCEOutGrad θ p 1; set r2 := tsProtoCEOutGrad θ p 2
      set d0 := ((θ 1).W 0 j0 - (θ 1).W 0 j1) / 2; set d1 := ((θ 1).W 1 j0 - (θ 1).W 1 j1) / 2; set d2 := ((θ 1).W 2 j0 - (θ 1).W 2 j1) / 2
      nlinarith [sq_nonneg (r0 * d1 - r1 * d0), sq_nonneg (r0 * d2 - r2 * d0), sq_nonneg (r1 * d2 - r2 * d1)]
    have hs0_sq : (tsProtoS0 θ j0 p) ^ 2 ≤ 1 := by have hs0 := witness_tanh_deriv_range (tsProtoZ0 θ j0 p); dsimp [tsProtoS0, tsProtoH0]; nlinarith
    have hrsq := ts_ceOutGrad_sq_sum_le θ p; rw [mul_pow]; exact (mul_le_mul hdz_diff hs0_sq (sq_nonneg _) (by positivity)).trans (by nlinarith)
  have hY2 : (dz1 * (tsProtoS0 θ j0 p - tsProtoS0 θ j1 p)) ^ 2 ≤ (dz_hi ^ 2 * (77 / 100 : ℝ) ^ 2 * 4 * xsq) * tsPairR0Sq θ j0 j1 := by
    have hdz1_sq : dz1 ^ 2 ≤ dz_hi ^ 2 := by rw [← sq_abs dz1]; exact pow_le_pow_left₀ (abs_nonneg _) (hdz_le j1 (by simp)) 2
    have h1 := pow_le_pow_left₀ (abs_nonneg _) (ts_sech2_lip (tsProtoZ0 θ j0 p) (tsProtoZ0 θ j1 p)) 2; rw [mul_pow, sq_abs, sq_abs] at h1
    change (tsProtoS0 θ j0 p - tsProtoS0 θ j1 p) ^ 2 ≤ _ at h1; rw [mul_pow]
    exact (mul_le_mul hdz1_sq (h1.trans (mul_le_mul_of_nonneg_left hz_le (by norm_num))) (sq_nonneg _) (by positivity)).trans_eq (by ring)
  set α : ℝ := dz_hi ^ 2 * (77 / 100 : ℝ) ^ 2 * 4 * xsq; have hα_pos : 0 < α := by positivity
  set X := (dz0 - dz1) * tsProtoS0 θ j0 p; set Y := dz1 * (tsProtoS0 θ j0 p - tsProtoS0 θ j1 p)
  have hds_sq : (tsPairSens θ p j0 - tsPairSens θ p j1) ^ 2 ≤ (α + 8) * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1) := by
    rw [show tsPairSens θ p j0 - tsPairSens θ p j1 = X + Y by dsimp [tsPairSens, X, Y, dz0, dz1]; ring]
    have hsum_xy := (add_le_add (mul_le_mul_of_nonneg_left hY2 (by norm_num)) (mul_le_mul_of_nonneg_left hX2 hα_pos.le)).trans_eq
      (by ring : 8 * (dz_hi ^ 2 * (77 / 100 : ℝ) ^ 2 * 4 * xsq * tsPairR0Sq θ j0 j1) + α * (8 * tsPairR1Sq θ j0 j1) = α * 8 * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1))
    have hstep1 : α * 8 * (X + Y) ^ 2 ≤ (α + 8) * (8 * Y ^ 2 + α * X ^ 2) := by
      linarith [sq_nonneg (8 * Y - α * X), show α * 8 * (X + Y) ^ 2 + (8 * Y - α * X) ^ 2 = (α + 8) * (8 * Y ^ 2 + α * X ^ 2) by ring]
    exact le_of_mul_le_mul_left (hstep1.trans ((mul_le_mul_of_nonneg_left hsum_xy (by positivity)).trans_eq (by ring))) (mul_pos hα_pos (by norm_num))
  have hh_step : (1 / 2 : ℝ) * (∑ c : Fin 3, (tsProtoCEOutGrad θ p c) ^ 2) * (tsProtoH0 θ j0 p - tsProtoH0 θ j1 p) ^ 2 ≤ 4 * xsq * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1) :=
    (mul_le_mul (mul_le_mul_of_nonneg_left (ts_ceOutGrad_sq_sum_le θ p) (by norm_num)) hh_sq (sq_nonneg _) (by norm_num)).trans (by nlinarith)
  have hds_step := mul_le_mul_of_nonneg_left hds_sq (by positivity : (0 : ℝ) ≤ (1 / 2 : ℝ) * xsq)
  have hcomb : tsPairDiffSq θ p j0 j1 ≤ (1 / 4 : ℝ) * xsq * (α + 16) * (2 * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1)) := by
    dsimp [tsPairDiffSq]; linarith [show (1 / 2 : ℝ) * xsq * ((α + 8) * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1)) +
        4 * xsq * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1) = (1 / 4 : ℝ) * xsq * (α + 16) * (2 * (tsPairR0Sq θ j0 j1 + tsPairR1Sq θ j0 j1)) by ring]
  have hα_bd : α ≤ dz_hi ^ 2 * (77 / 100 : ℝ) ^ 2 * 4 * (10497 / 4096 : ℝ) := mul_le_mul_of_nonneg_left hx_le (by positivity)
  have hα16 : α + 16 ≤ dz_hi ^ 2 * (77 / 100 : ℝ) ^ 2 * 4 * (10497 / 4096 : ℝ) + 16 := by linarith [hα_bd]
  have hcoef : (1 / 4 : ℝ) * xsq * (α + 16) ≤ cap := by
    have h1 : (1 / 4 : ℝ) * xsq * (α + 16) ≤ (1 / 4 : ℝ) * (10497 / 4096) * (dz_hi ^ 2 * (77 / 100 : ℝ) ^ 2 * 4 * (10497 / 4096) + 16) :=
      mul_le_mul (mul_le_mul_of_nonneg_left hx_le (by norm_num)) hα16 (by positivity) (by norm_num)
    exact h1.trans hcap
  exact hcomb.trans (mul_le_mul_of_nonneg_right hcoef (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (add_nonneg (by dsimp [tsPairR0Sq]; positivity) hr1_nn)))

private lemma ts_orthCompl_sample_bound (s : Fin 2) {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (u : Fin 1024) :
    ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))‖ ≤
      (if s.val = 0 then (3771 / 625 : ℝ) else 36463 / 10000) * ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaParamsToEuclid θ)‖ := by
  set p := tsProto u
  have hw_mem : tsSymGradApprox s θ p ∈ tsArch.U s.castSucc := ts_mem_U_of_pairSym s (tsSymGradApprox s θ p)
    (fun hs0 => by subst hs0; refine ⟨fun c => ?_, ?_, fun c => ?_⟩ <;> simp [tsSymGradApprox, tsPairAvg])
    (by refine ⟨fun c => ?_, ?_, fun c => ?_⟩ <;> simp [tsSymGradApprox, tsPairAvg])
  have hnear := starProjection_nearest_mem (tsArch.U s.castSucc) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) (tsSymGradApprox s θ p) hw_mem
  have hW0 : ∀ (j : Fin 4) (c : Fin 2), tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨0, Sum.inl (j, c)⟩ - tsSymGradApprox s θ p ⟨0, Sum.inl (j, c)⟩ =
      (tsPairSens θ p j - tsPairAvg s (tsPairSens θ p) j) * tsProtoX p c := fun j c => by dsimp [tsProtoComboGrad, tsSymGradApprox, tsPairSens]; ring
  have hb0 : ∀ j : Fin 4, tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨0, Sum.inr j⟩ - tsSymGradApprox s θ p ⟨0, Sum.inr j⟩ =
      tsPairSens θ p j - tsPairAvg s (tsPairSens θ p) j := fun j => by dsimp [tsProtoComboGrad, tsSymGradApprox, tsPairSens]
  have hW1 : ∀ (c : Fin 3) (j : Fin 4), tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨1, Sum.inl (c, j)⟩ - tsSymGradApprox s θ p ⟨1, Sum.inl (c, j)⟩ =
      tsProtoCEOutGrad θ p c * (tsProtoH0 θ j p - tsPairAvg s (fun k => tsProtoH0 θ k p) j) := fun c j => by dsimp [tsProtoComboGrad, tsSymGradApprox]; ring
  have hb1 : ∀ c : Fin 3, tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨1, Sum.inr c⟩ - tsSymGradApprox s θ p ⟨1, Sum.inr c⟩ = 0 := fun c => by dsimp [tsProtoComboGrad, tsSymGradApprox]; ring
  have hdist_sq : ‖vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) - tsSymGradApprox s θ p‖ ^ 2 = (if s.val = 0 then tsPairDiffSq θ p 0 1 else 0) + tsPairDiffSq θ p 2 3 := by
    rw [ts_sampleCEGrad_eq, ts_euclid_norm_sq_sigma]; simp only [PiLp.sub_apply]
    rw [show tsProtoComboGrad θ (tsProto u) (tsProtoCEOutGrad θ (tsProto u)) = tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) from rfl]
    simp only [hW0, hb0, hW1, hb1, Fin.sum_univ_four, Fin.sum_univ_two, Fin.sum_univ_three]
    rcases witness_fin2_cases s with rfl | rfl <;> simp only [tsPairAvg, tsPairDiffSq, Fin.sum_univ_three, Fin.isValue, Nat.reduceLeDiff,
      ↓reduceIte, true_and, Fin.val_zero, Fin.val_one] <;> norm_num <;> ring
  have hzd := ts_tube_z_diff_sq_le s θ p; dsimp only at hzd
  have h01 := ts_pairDiffSq_le p 0 1 (dz_hi := 10323 / 4096) (cap := (3771 / 625 : ℝ) ^ 2) (by norm_num)
    (fun j hj => by have hj2 : j.val < 2 := by rcases Finset.mem_insert.mp hj with rfl | hj'; decide; rw [Finset.mem_singleton.mp hj']; decide
                    simpa [hj2] using ts_dz_abs_le hb p j) hzd.2.2.1 (by norm_num)
  have h23 := ts_pairDiffSq_le p 2 3 (dz_hi := 1275 / 4096) (cap := (36463 / 10000 : ℝ) ^ 2) (by norm_num)
    (fun j hj => by have hj2 : ¬j.val < 2 := by rcases Finset.mem_insert.mp hj with rfl | hj'; decide; rw [Finset.mem_singleton.mp hj']; decide
                    simpa [hj2] using ts_dz_abs_le hb p j) hzd.2.2.2 (by norm_num)
  rw [← sq_le_sq₀ (norm_nonneg _) (mul_nonneg (by split_ifs <;> norm_num) (norm_nonneg _)), mul_pow]
  refine (pow_le_pow_left₀ (norm_nonneg _) hnear 2).trans (hdist_sq.trans_le ?_); rcases witness_fin2_cases s with rfl | rfl <;> norm_num
  · have hzd1 : 2 * (tsPairR0Sq θ 0 1 + tsPairR1Sq θ 0 1 + tsPairR0Sq θ 2 3 + tsPairR1Sq θ 2 3) ≤
        ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U 0) (vanillaParamsToEuclid θ)‖ ^ 2 := hzd.1 rfl
    have h23' := h23.trans (mul_le_mul_of_nonneg_right (by norm_num : (36463 / 10000 : ℝ) ^ 2 ≤ (3771 / 625) ^ 2)
      (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (add_nonneg (by dsimp [tsPairR0Sq]; positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _))))
    linarith [h01, h23', hzd1]
  · have hzd2 : 2 * (tsPairR0Sq θ 2 3 + tsPairR1Sq θ 2 3) ≤
        ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U 1) (vanillaParamsToEuclid θ)‖ ^ 2 := hzd.2.1
    exact h23.trans ((mul_le_mul_of_nonneg_left hzd2 (by norm_num : (0 : ℝ) ≤ (36463 / 10000) ^ 2)).trans_eq (by norm_num))

lemma ts_orthCompl_grad_mul_bound (s : Fin 2) :
    ∀ θ B, tsArch.StageCorridor s θ → 0 < tsArch.s_pos_of s θ →
      ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))‖ ≤
        (if s.val = 0 then (3771 / 625 : ℝ) else 36463 / 10000) * tsArch.s_pos_of s θ := by
  intro θ B hcorr _; have hb := ts_boxBounds_of_inBoxCone hcorr.2.2
  change _ ≤ _ * ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaParamsToEuclid θ)‖
  let w_avg : VanillaParamSpace tsSetting.model := (512 : ℝ)⁻¹ • ∑ m : Fin 512,
    ((tsArch.U s.castSucc).starProjection (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting (B m) θ)) : VanillaParamSpace tsSetting.model)
  refine (starProjection_nearest_mem (tsArch.U s.castSucc) _ w_avg ((tsArch.U s.castSucc).smul_mem _ ((tsArch.U s.castSucc).sum_mem fun m _ => (tsArch.U s.castSucc).starProjection_apply_mem _))).trans ?_
  rw [show vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) - w_avg = (512 : ℝ)⁻¹ • ∑ m : Fin 512,
      Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting (B m) θ)) by
    rw [ts_euclidMiniBatchCEGrad_eq_avg]; dsimp [w_avg, Paper.Math.DynamicEoS.orthComplProj]; rw [← smul_sub, ← Finset.sum_sub_distrib]]
  convert ts_avg_euclid_norm_le
    (fun u => Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))) B (ts_orthCompl_sample_bound s hb)

lemma ts_hL_trans_bdd :
    ∀ s : Fin 2, BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, tsArch.StageCorridor s θ ∧ 0 < tsArch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (tsArch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))‖ / tsArch.s_pos_of s θ} :=
  fun s => tsArch.L_trans_sup_bddAbove_of_bound s (by split_ifs <;> norm_num) (ts_orthCompl_grad_mul_bound s)
lemma ts_L_trans_sup_0_le : tsArch.L_trans_sup 0 ≤ 3771 / 625 := tsArch.L_trans_sup_le_of_mul 0 (by norm_num) fun θ B hc hs => by simpa using ts_orthCompl_grad_mul_bound 0 θ B hc hs
lemma ts_L_trans_sup_1_le : tsArch.L_trans_sup 1 ≤ 36463 / 10000 := tsArch.L_trans_sup_le_of_mul 1 (by norm_num) fun θ B hc hs => by simpa using ts_orthCompl_grad_mul_bound 1 θ B hc hs
lemma ts_L_trans_sup_le : tsArch.L_trans_sup 0 ≤ 3771 / 625 ∧ tsArch.L_trans_sup 1 ≤ 36463 / 10000 := ⟨ts_L_trans_sup_0_le, ts_L_trans_sup_1_le⟩

/-! ## Section 3: Complete-Graph Poincaré Double-Suppression Caps (`ts_double_supp_cap`) -/

private lemma ts_comboGrad0_norm_sq_eq (θ : VanillaParams tsSetting.model) (r : Fin 3 → ℝ) :
    ‖tsProtoComboGrad θ 0 r‖ ^ 2 = (10497 / 4096 : ℝ) * ∑ j : Fin 4, ((∑ k : Fin 3, r k * (θ 1).W k j) * tsProtoS0 θ j 0) ^ 2 +
      (∑ c : Fin 3, (r c) ^ 2) * (1 + ∑ j : Fin 4, (tsProtoH0 θ j 0) ^ 2) := by
  have hW0 : ∀ (j : Fin 4) (c : Fin 2), (tsProtoComboGrad θ 0 r ⟨0, Sum.inl (j, c)⟩) ^ 2 =
      ((∑ k : Fin 3, r k * (θ 1).W k j) * tsProtoS0 θ j 0) ^ 2 * (tsProtoX 0 c) ^ 2 := fun j c => by dsimp [tsProtoComboGrad]; rw [mul_pow]
  have hb0 : ∀ j : Fin 4, (tsProtoComboGrad θ 0 r ⟨0, Sum.inr j⟩) ^ 2 = ((∑ k : Fin 3, r k * (θ 1).W k j) * tsProtoS0 θ j 0) ^ 2 := fun j => by dsimp [tsProtoComboGrad]
  have hW1 : ∀ (c : Fin 3) (j : Fin 4), (tsProtoComboGrad θ 0 r ⟨1, Sum.inl (c, j)⟩) ^ 2 = (r c) ^ 2 * (tsProtoH0 θ j 0) ^ 2 := fun c j => by dsimp [tsProtoComboGrad]; rw [mul_pow]
  have hb1 : ∀ c : Fin 3, (tsProtoComboGrad θ 0 r ⟨1, Sum.inr c⟩) ^ 2 = (r c) ^ 2 := fun c => by dsimp [tsProtoComboGrad]
  rw [ts_euclid_norm_sq_sigma]; simp only [hW0, hb0, hW1, hb1, Fin.sum_univ_four, Fin.sum_univ_two, Fin.sum_univ_three]; dsimp [tsProtoX]; norm_num; ring

private lemma ts_protoH0_sq_sum_le {θ : VanillaParams tsSetting.model} (hs : TsBoxHS θ) :
    1 + ∑ j : Fin 4, (tsProtoH0 θ j 0) ^ 2 ≤ 1 + 2 * (9931243 / 10000000 : ℝ) ^ 2 + 2 * (611329 / 1250000 : ℝ) ^ 2 := by
  have hh01 : ∀ j : Fin 4, j.val < 2 → (tsProtoH0 θ j 0) ^ 2 ≤ (9931243 / 10000000 : ℝ) ^ 2 := fun j hj => by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_le.mpr ⟨by linarith [(hs.hh01_0 j hj).1], by linarith [(hs.hh01_0 j hj).2]⟩) 2
  have hh23 : ∀ j : Fin 4, 2 ≤ j.val → (tsProtoH0 θ j 0) ^ 2 ≤ (611329 / 1250000 : ℝ) ^ 2 := fun j hj => by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_le.mpr ⟨by linarith [(hs.hh23_0 j hj).1], by linarith [(hs.hh23_0 j hj).2]⟩) 2
  rw [Fin.sum_univ_four]; linarith [hh01 0 (by decide), hh01 1 (by decide), hh23 2 (by decide), hh23 3 (by decide)]

private lemma ts_comboGrad_0_norm_le {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ) :
    ‖tsProtoComboGrad θ 0 (tsProtoCEOutGrad θ 0)‖ ≤ 33 / 10 := by
  have hr := ts_box_ceOutGrad hp
  have hr0 : |tsProtoCEOutGrad θ 0 0| ≤ 131291 / 250000 := abs_le.mpr ⟨by linarith [hr.1.1.1], by linarith [hr.1.1.2]⟩
  have hr1 : |tsProtoCEOutGrad θ 0 1| ≤ 310463 / 1000000 := abs_le.mpr ⟨by linarith [hr.1.2.1.1], hr.1.2.1.2⟩
  have hr2 : |tsProtoCEOutGrad θ 0 2| ≤ 77597 / 250000 := abs_le.mpr ⟨by linarith [hr.1.2.2.1], hr.1.2.2.2⟩
  have hrsq : ∑ c : Fin 3, (tsProtoCEOutGrad θ 0 c) ^ 2 ≤ (131291 / 250000 : ℝ) ^ 2 + (310463 / 1000000) ^ 2 + (77597 / 250000) ^ 2 := by
    rw [Fin.sum_univ_three, ← sq_abs (tsProtoCEOutGrad θ 0 0), ← sq_abs (tsProtoCEOutGrad θ 0 1), ← sq_abs (tsProtoCEOutGrad θ 0 2)]
    exact add_le_add (add_le_add (pow_le_pow_left₀ (abs_nonneg _) hr0 2) (pow_le_pow_left₀ (abs_nonneg _) hr1 2)) (pow_le_pow_left₀ (abs_nonneg _) hr2 2)
  have hsum3 : ∀ {a0 a1 a2 w0 w1 w2 A0 A1 A2 W0 W1 W2 : ℝ}, |a0| ≤ A0 → |a1| ≤ A1 → |a2| ≤ A2 → |w0| ≤ W0 → |w1| ≤ W1 → |w2| ≤ W2 →
      |a0 * w0 + a1 * w1 + a2 * w2| ≤ A0 * W0 + A1 * W1 + A2 * W2 := fun ha0 ha1 ha2 hw0 hw1 hw2 =>
    (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (by rw [abs_mul]; exact mul_le_mul ha0 hw0 (abs_nonneg _) (le_trans (abs_nonneg _) ha0))
      (by rw [abs_mul]; exact mul_le_mul ha1 hw1 (abs_nonneg _) (le_trans (abs_nonneg _) ha1)))) (by rw [abs_mul]; exact mul_le_mul ha2 hw2 (abs_nonneg _) (le_trans (abs_nonneg _) ha2)))
  have hds01 : ∀ j : Fin 4, j.val < 2 → ((∑ q : Fin 3, tsProtoCEOutGrad θ 0 q * (θ 1).W q j) * tsProtoS0 θ j 0) ^ 2 ≤
      (((131291 / 250000 : ℝ) * (4403 / 2048) + (310463 / 1000000) * (379 / 1024) + (77597 / 250000) * (1517 / 4096)) * (4859687 / 5000000)) ^ 2 := fun j hj => by
    have hs_nn : 0 ≤ tsProtoS0 θ j 0 := (witness_tanh_deriv_range _).1.le; rw [Fin.sum_univ_three, ← sq_abs (_ * _), abs_mul, abs_of_nonneg hs_nn]
    exact pow_le_pow_left₀ (by positivity) (mul_le_mul (hsum3 hr0 hr1 hr2 (abs_le.mpr ⟨by linarith [(hb.hW1_0_01 j hj).1], (hb.hW1_0_01 j hj).2⟩)
      (abs_le.mpr ⟨by linarith [(hb.hW1_1_01 j hj).1], by linarith [(hb.hW1_1_01 j hj).2]⟩) (abs_le.mpr ⟨by linarith [(hb.hW1_2_01 j hj).1], by linarith [(hb.hW1_2_01 j hj).2]⟩)) (hs.hs01_0 j hj).2 hs_nn (by norm_num)) 2
  have hds23 : ∀ j : Fin 4, 2 ≤ j.val → ((∑ q : Fin 3, tsProtoCEOutGrad θ 0 q * (θ 1).W q j) * tsProtoS0 θ j 0) ^ 2 ≤
      (((131291 / 250000 : ℝ) * (395 / 2048) + (310463 / 1000000) * (121 / 1024) + (77597 / 250000) * (485 / 4096)) * (2390349 / 2500000)) ^ 2 := fun j hj => by
    have hs_nn : 0 ≤ tsProtoS0 θ j 0 := (witness_tanh_deriv_range _).1.le; rw [Fin.sum_univ_three, ← sq_abs (_ * _), abs_mul, abs_of_nonneg hs_nn]
    exact pow_le_pow_left₀ (by positivity) (mul_le_mul (hsum3 hr0 hr1 hr2 (abs_le.mpr ⟨by linarith [(hb.hW1_0_23 j hj).1], (hb.hW1_0_23 j hj).2⟩)
      (abs_le.mpr ⟨by linarith [(hb.hW1_1_23 j hj).1], by linarith [(hb.hW1_1_23 j hj).2]⟩) (abs_le.mpr ⟨by linarith [(hb.hW1_2_23 j hj).1], by linarith [(hb.hW1_2_23 j hj).2]⟩)) (hs.hs23_0 j hj).2 hs_nn (by norm_num)) 2
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), ts_comboGrad0_norm_sq_eq, Fin.sum_univ_four]
  have hprod := mul_le_mul hrsq (ts_protoH0_sq_sum_le hs) (by positivity) (by norm_num); norm_num at hprod
  have ha := hds01 0 (by decide); have hb' := hds01 1 (by decide); have hc := hds23 2 (by decide); have hd := hds23 3 (by decide)
  norm_num at ha hb' hc hd; linarith

private lemma ts_comboGrad_3_sub_0_eq (θ : VanillaParams tsSetting.model) :
    tsProtoComboGrad θ 3 (tsProtoCEOutGrad θ 3) - tsProtoComboGrad θ 0 (tsProtoCEOutGrad θ 0) = tsProtoMarginGrad θ 0 2 0 := by
  have hs30 : ∀ k, tsProtoSoftmax θ k 3 = tsProtoSoftmax θ k 0 := fun _ => rfl
  have hh30 : ∀ j, tsProtoH0 θ j 3 = tsProtoH0 θ j 0 := fun _ => rfl
  have hss30 : ∀ j, tsProtoS0 θ j 3 = tsProtoS0 θ j 0 := fun _ => rfl
  have hx30 : ∀ c, tsProtoX 3 c = tsProtoX 0 c := fun _ => rfl
  ext ⟨i, idx⟩; rw [PiLp.sub_apply]; rcases witness_fin2_cases i with rfl | rfl
  · rcases idx with ⟨j, c⟩ | j <;>
    · dsimp [tsProtoComboGrad, tsProtoMarginGrad, tsReadoutDiff, tsProtoCEOutGrad, tsProtoY]
      simp only [Fin.sum_univ_three, hs30, hss30, hx30, Fin.isValue, show (0 : Fin 3) ≠ 2 by decide,
        show (1 : Fin 3) ≠ 2 by decide, show (1 : Fin 3) ≠ 0 by decide, show (2 : Fin 3) ≠ 0 by decide, ↓reduceIte]; ring
  · rcases idx with ⟨c, j⟩ | c
    · dsimp [tsProtoComboGrad, tsProtoMarginGrad, tsProtoCEOutGrad, tsProtoY]
      fin_cases c <;> simp [hs30, hh30] <;> ring
    · dsimp [tsProtoComboGrad, tsProtoMarginGrad, tsProtoCEOutGrad, tsProtoY]
      fin_cases c <;> simp [hs30]

private lemma ts_marginGrad02_norm_le {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hs : TsBoxHS θ) : ‖tsProtoMarginGrad θ 0 2 0‖ ≤ 62 / 10 := by
  let r : Fin 3 → ℝ := fun c => (if c = 0 then 1 else 0) - if c = 2 then 1 else 0
  have hr012 : r 0 = 1 ∧ r 1 = 0 ∧ r 2 = -1 := by dsimp [r]; norm_num [Fin.isValue, Fin.ext_iff]
  have hmeq : tsProtoMarginGrad θ 0 2 0 = tsProtoComboGrad θ 0 r := by
    ext ⟨i, idx⟩; rcases witness_fin2_cases i with rfl | rfl
    · rcases idx with ⟨j, c⟩ | j <;>
      · dsimp [tsProtoMarginGrad, tsProtoComboGrad, tsReadoutDiff]
        rw [Fin.sum_univ_three, hr012.1, hr012.2.1, hr012.2.2]; ring
    · rcases idx with ⟨c, j⟩ | c <;> dsimp [tsProtoMarginGrad, tsProtoComboGrad, r]
  have hds_eq : ∀ j : Fin 4, ∑ k : Fin 3, r k * (θ 1).W k j = tsReadoutDiff θ 0 2 j := fun j => by
    dsimp [tsReadoutDiff]; rw [Fin.sum_univ_three, hr012.1, hr012.2.1, hr012.2.2]; ring
  have hd01 : ∀ j : Fin 4, j.val < 2 → ((∑ k : Fin 3, r k * (θ 1).W k j) * tsProtoS0 θ j 0) ^ 2 ≤ ((10323 / 4096 : ℝ) * (4859687 / 5000000)) ^ 2 := fun j hj => by
    have hs_nn : 0 ≤ tsProtoS0 θ j 0 := (witness_tanh_deriv_range _).1.le; have h1 := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at h1
    rw [hds_eq, ← sq_abs (_ * _), abs_mul, abs_of_nonneg hs_nn]; exact pow_le_pow_left₀ (by positivity) (mul_le_mul (abs_le.mpr ⟨by linarith [h1.2.1.1], by linarith [h1.2.1.2]⟩) (hs.hs01_0 j hj).2 hs_nn (by norm_num)) 2
  have hd23 : ∀ j : Fin 4, 2 ≤ j.val → ((∑ k : Fin 3, r k * (θ 1).W k j) * tsProtoS0 θ j 0) ^ 2 ≤ ((1275 / 4096 : ℝ) * (2390349 / 2500000)) ^ 2 := fun j hj => by
    have hs_nn : 0 ≤ tsProtoS0 θ j 0 := (witness_tanh_deriv_range _).1.le; have h1 := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at h1
    rw [hds_eq, ← sq_abs (_ * _), abs_mul, abs_of_nonneg hs_nn]; exact pow_le_pow_left₀ (by positivity) (mul_le_mul (abs_le.mpr ⟨by linarith [h1.2.1.1], by linarith [h1.2.1.2]⟩) (hs.hs23_0 j hj).2 hs_nn (by norm_num)) 2
  have hrsq : ∑ c : Fin 3, (r c) ^ 2 = 2 := by dsimp [r]; simp only [Fin.sum_univ_three]; norm_num [Fin.isValue, Fin.ext_iff]
  rw [hmeq, ← sq_le_sq₀ (norm_nonneg _) (by norm_num), ts_comboGrad0_norm_sq_eq, Fin.sum_univ_four, hrsq]
  have ha := hd01 0 (by decide); have hb' := hd01 1 (by decide); have hc := hd23 2 (by decide); have hd := hd23 3 (by decide)
  have hh := ts_protoH0_sq_sum_le hs; norm_num at ha hb' hc hd hh; linarith

lemma ts_M_frob_sq_sup_le (s : Fin 2) : tsArch.M_frob_sq_sup (completeGraphMatrix 1024) s ≤ 20996358847 / 10000 := by
  let g_proto : VanillaParams tsSetting.model → Fin 4 → EuclideanSpace ℝ (Fin tsArch.d_feat) :=
    fun θ p => (1473 / 500 : ℝ) • tsParamToFeat (-(tsProtoComboGrad θ p (tsProtoCEOutGrad θ p)))
  let D : Fin 4 → Fin 4 → ℝ := fun p q => if (p.val = 0 ∧ q.val = 3) ∨ (p.val = 3 ∧ q.val = 0) then (1473 / 500 : ℝ) * (62 / 10)
    else if p.val = 0 ∨ q.val = 0 then (1473 / 500 : ℝ) * (33 / 10 + 63 / 10) else (1473 / 500 : ℝ) * (63 / 10 + 63 / 10)
  have hle := witness_M_frob_sq_sup_completeGraph_le_of_proto_diff tsArch s tsProto g_proto
    (fun θ u _ => by dsimp [VanillaStageArchitecture.g_pool_of, tsArch, g_proto]; rw [ts_sampleCEGrad_eq]) D
    (fun θ p q hcorr hpq => by
      have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
      have hgp : ∀ r : Fin 4, ‖g_proto θ r‖ ≤ (1473 / 500 : ℝ) * (if r.val = 0 then (33 / 10 : ℝ) else 63 / 10) := fun r => by
        have hnz : ∀ (u : Fin 1024) {k : Fin 4}, tsProto u = k → ‖tsProtoComboGrad θ k (tsProtoCEOutGrad θ k)‖ ≤ 63 / 10 := fun u {k} hu => by
          have h := (ts_box_sampleGrad_norm_le hb hs hp u).trans (by norm_num : (6251573 / 1000000 : ℝ) ≤ 63 / 10); rwa [ts_sampleCEGrad_eq, hu] at h
        have hbd : ‖(1473 / 500 : ℝ) • tsParamToFeat (-(tsProtoComboGrad θ r (tsProtoCEOutGrad θ r)))‖ ≤
            (1473 / 500 : ℝ) * (if r.val = 0 then (33 / 10 : ℝ) else 63 / 10) := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1473 / 500), tsParamToFeat_norm, norm_neg]
          refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
          fin_cases r
          · simpa using ts_comboGrad_0_norm_le hb hs hp
          · simpa using hnz ⟨1021, by decide⟩ ((ts_proto_1_iff ⟨1021, by decide⟩).mpr rfl)
          · simpa using hnz ⟨1022, by decide⟩ ((ts_proto_2_iff ⟨1022, by decide⟩).mpr rfl)
          · simpa using hnz ⟨1023, by decide⟩ ((ts_proto_3_iff ⟨1023, by decide⟩).mpr rfl)
        exact hbd
      dsimp [D]; split_ifs with h03 h0
      · change ‖(1473 / 500 : ℝ) • tsParamToFeat (-(tsProtoComboGrad θ p (tsProtoCEOutGrad θ p))) -
            (1473 / 500 : ℝ) • tsParamToFeat (-(tsProtoComboGrad θ q (tsProtoCEOutGrad θ q)))‖ ≤ _
        rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1473 / 500), ← map_sub, tsParamToFeat_norm, neg_sub_neg]
        refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
        rcases h03 with ⟨hp0, hq3⟩ | ⟨hp3, hq0⟩
        · obtain rfl : p = 0 := Fin.ext hp0; obtain rfl : q = 3 := Fin.ext hq3; rw [ts_comboGrad_3_sub_0_eq]; exact ts_marginGrad02_norm_le hb hs
        · obtain rfl : p = 3 := Fin.ext hp3; obtain rfl : q = 0 := Fin.ext hq0; rw [norm_sub_rev, ts_comboGrad_3_sub_0_eq]; exact ts_marginGrad02_norm_le hb hs
      · have hp' := hgp p; have hq' := hgp q
        rcases h0 with hp0 | hq0
        · obtain rfl : p = 0 := Fin.ext hp0; have hqnz : q.val ≠ 0 := fun h => hpq (Fin.ext h.symm)
          simp only [Fin.val_zero, ↓reduceIte, hqnz] at hp' hq'; exact (norm_sub_le _ _).trans (by linarith)
        · obtain rfl : q = 0 := Fin.ext hq0; have hpnz : p.val ≠ 0 := fun h => hpq (Fin.ext h)
          simp only [Fin.val_zero, ↓reduceIte, hpnz] at hp' hq'; exact (norm_sub_le _ _).trans (by linarith)
      · push Not at h0; have hp' := hgp p; have hq' := hgp q; simp only [h0.1, h0.2, ↓reduceIte] at hp' hq'; exact (norm_sub_le _ _).trans (by linarith))
  refine hle.trans ?_; rw [Fin.sum_univ_four]
  simp only [Fin.sum_univ_four, ts_clusterCount_eq.1, ts_clusterCount_eq.2.1, ts_clusterCount_eq.2.2.1, ts_clusterCount_eq.2.2.2]; dsimp [D]; norm_num [Fin.isValue]

lemma ts_double_supp_cap (s : Fin 2) :
    ∃ M_cap : ℝ, tsArch.M_frob_sq_sup (completeGraphMatrix 1024) s ≤ M_cap ∧
      2 * Real.sqrt (M_cap / ((1024 : ℝ) ^ 2 * 512)) ≤ if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000 := by
  refine ⟨20996358847 / 10000, ts_M_frob_sq_sup_le s, ?_⟩
  have hsqrt : 2 * Real.sqrt ((20996358847 / 10000 : ℝ) / ((1024 : ℝ) ^ 2 * 512)) ≤ 1 / 4 := by
    rw [show (1 / 4 : ℝ) = 2 * (1 / 8) by norm_num]; exact mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩) (by norm_num)
  split_ifs <;> linarith

end
end
end Paper.CoherentFitting
