module

public import Paper.Witnesses.Common.TwoLayer.BackpropIdentities
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry — Hidden-Unit Swap Subspace, Projection & `k_copy = 2` Layout

Shared 2-hidden-unit swap symmetry subspace, orthogonal projection formulas, Jacobian-column
Lipschitz bound, and `k_copy = 2` layout helpers for `TwoClassReLU` and `ThreeClassNoisyReLU`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma tl_single_coord_apply {ι : Type*} [Fintype ι] [DecidableEq ι] (i j : ι) (a : ℝ) :
    (EuclideanSpace.single i a : EuclideanSpace ℝ ι) j = if j = i then a else 0 := by
  change (Pi.single i a : ι → ℝ) j = if j = i then a else 0
  simp only [Pi.single_apply]

private lemma tl_inner_single_one {ι : Type*} [Fintype ι] [DecidableEq ι]
    (x : EuclideanSpace ℝ ι) (i : ι) :
    inner ℝ x (EuclideanSpace.single i (1 : ℝ)) = x i := by
  rw [PiLp.inner_apply, Finset.sum_eq_single i]
  · rw [tl_single_coord_apply, ite_eq_left rfl]
    simp only [RCLike.inner_apply, conj_trivial, one_mul]
  · intro j _ hj
    rw [tl_single_coord_apply, ite_eq_right hj]
    simp only [RCLike.inner_apply, conj_trivial, zero_mul]
  · intro hi; exact absurd (Finset.mem_univ i) hi

private lemma tl_fin_equiv_cast_val {a b : ℕ} (hab : a = b) (h : Fin a = Fin b) (x : Fin a) :
    (Equiv.cast h x).val = x.val := by subst hab; rfl

private lemma tl_add_single_apply {ι : Type*} [Fintype ι] [DecidableEq ι] (a b x : ι) :
    (EuclideanSpace.single a (1 : ℝ) + EuclideanSpace.single b (1 : ℝ) : EuclideanSpace ℝ ι) x =
      (if x = a then (1 : ℝ) else 0) + (if x = b then (1 : ℝ) else 0) := by
  rw [PiLp.add_apply, tl_single_coord_apply, tl_single_coord_apply]

lemma tl_w1_lt (cfg : VanillaModelConfig)
    (hw1 : cfg.widths ⟨1, by omega⟩ = 2) {k : ℕ} (hk : k < 2) :
    k < cfg.widths (0 : Fin (cfg.depth + 1)).succ := by
  rw [show (0 : Fin (cfg.depth + 1)).succ = ⟨1, by omega⟩ from Fin.ext (by simp), hw1]; exact hk

lemma tl_wlast_lt (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (hw1 : cfg.widths ⟨1, by omega⟩ = 2) {k : ℕ} (hk : k < 2) :
    k < cfg.widths (Fin.last cfg.depth).castSucc := by
  rw [show (Fin.last cfg.depth).castSucc = ⟨1, by omega⟩ from Fin.ext (by simp [hdepth]), hw1]
  exact hk

/-! ## Hidden-Unit Swap Subspace & Permutation Equivariance -/

def twoLayer_swapPerm (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hw1 : cfg.widths ⟨1, by omega⟩ = 2) :
    (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc)) :=
  fun m =>
    have hm : m.succ.castSucc = ⟨1, by omega⟩ := Fin.ext (by simp; omega)
    have hwidth : cfg.widths m.succ.castSucc = 2 := by rw [hm, hw1]
    Equiv.swap ⟨0, by omega⟩ ⟨1, by omega⟩

def twoLayer_swapU0 (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hw1 : cfg.widths ⟨1, by omega⟩ = 2) :
    Submodule ℝ (VanillaParamSpace cfg) where
  carrier := { v |
    (∀ c : Fin (cfg.widths 0),
      v ⟨0, Sum.inl (⟨0, tl_w1_lt cfg hw1 Nat.zero_lt_two⟩, c)⟩ =
      v ⟨0, Sum.inl (⟨1, tl_w1_lt cfg hw1 Nat.one_lt_two⟩, c)⟩) ∧
    v ⟨0, Sum.inr ⟨0, tl_w1_lt cfg hw1 Nat.zero_lt_two⟩⟩ =
      v ⟨0, Sum.inr ⟨1, tl_w1_lt cfg hw1 Nat.one_lt_two⟩⟩ ∧
    (∀ c : Fin (cfg.widths (Fin.last cfg.depth).succ),
      v ⟨Fin.last cfg.depth, Sum.inl (c, ⟨0, tl_wlast_lt cfg hdepth hw1 Nat.zero_lt_two⟩)⟩ =
      v ⟨Fin.last cfg.depth, Sum.inl (c, ⟨1, tl_wlast_lt cfg hdepth hw1 Nat.one_lt_two⟩)⟩) }
  zero_mem' := by
    simp only [Set.mem_ofPred_eq, PiLp.zero_apply]
    exact ⟨fun _ => trivial, trivial, fun _ => trivial⟩
  add_mem' {a b} ha hb := by
    simp only [Set.mem_ofPred_eq] at ha hb ⊢
    simp only [PiLp.add_apply]
    exact ⟨fun c => by rw [ha.1 c, hb.1 c], by rw [ha.2.1, hb.2.1],
      fun c => by rw [ha.2.2 c, hb.2.2 c]⟩
  smul_mem' s {a} ha := by
    simp only [Set.mem_ofPred_eq] at ha ⊢
    simp only [PiLp.smul_apply, smul_eq_mul]
    exact ⟨fun c => by rw [ha.1 c], by rw [ha.2.1], fun c => by rw [ha.2.2 c]⟩

private lemma tl_swap_symm_flip (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hw1 : cfg.widths ⟨1, by omega⟩ = 2)
    {t : Fin (cfg.depth + 2)} (ht : t.val = 1) (hwt : cfg.widths t = 2) :
    (hiddenLayerPerm (twoLayer_swapPerm cfg hdepth hw1) t).symm
        ⟨0, hwt ▸ Nat.zero_lt_two⟩ = ⟨1, hwt ▸ Nat.one_lt_two⟩ ∧
    (hiddenLayerPerm (twoLayer_swapPerm cfg hdepth hw1) t).symm
        ⟨1, hwt ▸ Nat.one_lt_two⟩ = ⟨0, hwt ▸ Nat.zero_lt_two⟩ := by
  have hval : ∀ x : Fin (cfg.widths t),
      (hiddenLayerPerm (twoLayer_swapPerm cfg hdepth hw1) t x).val =
        if x.val = 0 then 1 else 0 := by
    intro x
    unfold hiddenLayerPerm
    have hne0 : t.val ≠ 0 := by omega
    have hlt : t.val < cfg.depth + 1 := by omega
    simp only [hne0, ↓reduceDIte, hlt, Equiv.trans_apply]
    let idx : Fin cfg.depth := ⟨t.val - 1, by omega⟩
    have hidx : idx.succ.castSucc = t := by ext; simp [idx]; omega
    have hweq : cfg.widths idx.succ.castSucc = cfg.widths t := by rw [hidx]
    rw [tl_fin_equiv_cast_val hweq _ _]
    have hlhs :
        Equiv.cast (congrArg Fin hweq.symm) x =
          ⟨x.val, by rw [hweq]; exact x.isLt⟩ :=
      Fin.ext (tl_fin_equiv_cast_val hweq.symm _ x)
    rw [hlhs]
    dsimp [twoLayer_swapPerm]
    rcases (by omega : x.val = 0 ∨ x.val = 1) with hx0 | hx1
    · have h0 : (⟨x.val, by rw [hweq]; exact x.isLt⟩ : Fin (cfg.widths idx.succ.castSucc)) =
          ⟨0, by rw [hweq, hwt]; omega⟩ := Fin.ext hx0
      rw [h0, Equiv.swap_apply_left]; simp [hx0]
    · have h1 : (⟨x.val, by rw [hweq]; exact x.isLt⟩ : Fin (cfg.widths idx.succ.castSucc)) =
          ⟨1, by rw [hweq, hwt]; omega⟩ := Fin.ext hx1
      rw [h1, Equiv.swap_apply_right]; simp [hx1]
  constructor <;> rw [Equiv.symm_apply_eq] <;> apply Fin.ext <;> simp [hval]

lemma twoLayer_swapU0_perm_iff (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hw1 : cfg.widths ⟨1, by omega⟩ = 2)
    (v : VanillaParamSpace cfg) :
    v ∈ twoLayer_swapU0 cfg hdepth hw1 ↔
      paramPermEquiv (twoLayer_swapPerm cfg hdepth hw1) v = v := by
  let σ := twoLayer_swapPerm cfg hdepth hw1
  have h1_eq : (⟨1, by omega⟩ : Fin (cfg.depth + 2)) = (0 : Fin (cfg.depth + 1)).succ := by
    ext; simp
  have hw1_succ : cfg.widths (0 : Fin (cfg.depth + 1)).succ = 2 := by rw [← h1_eq, hw1]
  have hw1_last : cfg.widths (Fin.last cfg.depth).castSucc = 2 := by
    have hm : (Fin.last cfg.depth).castSucc = ⟨1, by omega⟩ := Fin.ext (by simp [hdepth])
    rw [hm, hw1]
  have hhidden0_cast : ∀ x : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc),
      (hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).castSucc).symm x = x := fun x => by
    have h : hiddenLayerPerm σ 0 = Equiv.refl _ := hiddenLayerPerm_zero σ
    change (hiddenLayerPerm σ 0).symm x = x; rw [h]; rfl
  have hhidden0_zero : ∀ x : Fin (cfg.widths 0),
      (hiddenLayerPerm σ 0).symm x = x := fun x => by
    rw [hiddenLayerPerm_zero σ]; rfl
  have hhidden2_succ : ∀ x : Fin (cfg.widths (Fin.last cfg.depth).succ),
      (hiddenLayerPerm σ (Fin.last cfg.depth).succ).symm x = x := fun x => by
    have h : hiddenLayerPerm σ (Fin.last (cfg.depth + 1)) = Equiv.refl _ := hiddenLayerPerm_last σ
    change (hiddenLayerPerm σ (Fin.last (cfg.depth + 1))).symm x = x; rw [h]; rfl
  have hs_succ :
      (hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).succ).symm ⟨0, hw1_succ ▸ Nat.zero_lt_two⟩ =
        ⟨1, hw1_succ ▸ Nat.one_lt_two⟩ ∧
      (hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).succ).symm ⟨1, hw1_succ ▸ Nat.one_lt_two⟩ =
        ⟨0, hw1_succ ▸ Nat.zero_lt_two⟩ :=
    tl_swap_symm_flip cfg hdepth hw1 (t := (0 : Fin (cfg.depth + 1)).succ) (by simp) hw1_succ
  have hs_last :
      (hiddenLayerPerm σ (Fin.last cfg.depth).castSucc).symm ⟨0, hw1_last ▸ Nat.zero_lt_two⟩ =
        ⟨1, hw1_last ▸ Nat.one_lt_two⟩ ∧
      (hiddenLayerPerm σ (Fin.last cfg.depth).castSucc).symm ⟨1, hw1_last ▸ Nat.one_lt_two⟩ =
        ⟨0, hw1_last ▸ Nat.zero_lt_two⟩ :=
    tl_swap_symm_flip cfg hdepth hw1 (t := (Fin.last cfg.depth).castSucc) (by simp [hdepth]) hw1_last
  constructor
  · intro hv
    ext ⟨i, idx⟩
    rcases (by have := i.isLt; omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · obtain rfl : i = 0 := Fin.ext hi0
      rcases idx with ⟨r, c⟩ | r
      · change v ⟨0, Sum.inl ((hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).succ).symm r,
            (hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).castSucc).symm c)⟩ = _
        rw [hhidden0_cast]
        rcases (by omega : r.val = 0 ∨ r.val = 1) with hr0 | hr1
        · obtain rfl : r = ⟨0, hw1_succ ▸ Nat.zero_lt_two⟩ := Fin.ext hr0
          rw [hs_succ.1]; exact (hv.1 c).symm
        · obtain rfl : r = ⟨1, hw1_succ ▸ Nat.one_lt_two⟩ := Fin.ext hr1
          rw [hs_succ.2]; exact hv.1 c
      · change v ⟨0, Sum.inr ((hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).succ).symm r)⟩ = _
        rcases (by omega : r.val = 0 ∨ r.val = 1) with hr0 | hr1
        · obtain rfl : r = ⟨0, hw1_succ ▸ Nat.zero_lt_two⟩ := Fin.ext hr0
          rw [hs_succ.1]; exact hv.2.1.symm
        · obtain rfl : r = ⟨1, hw1_succ ▸ Nat.one_lt_two⟩ := Fin.ext hr1
          rw [hs_succ.2]; exact hv.2.1
    · obtain rfl : i = Fin.last cfg.depth := Fin.ext (by simp [hdepth, hi1])
      rcases idx with ⟨r, c⟩ | r
      · change v ⟨Fin.last cfg.depth, Sum.inl
            ((hiddenLayerPerm σ (Fin.last cfg.depth).succ).symm r,
             (hiddenLayerPerm σ (Fin.last cfg.depth).castSucc).symm c)⟩ = _
        rw [hhidden2_succ]
        rcases (by omega : c.val = 0 ∨ c.val = 1) with hc0 | hc1
        · obtain rfl : c = ⟨0, hw1_last ▸ Nat.zero_lt_two⟩ := Fin.ext hc0
          rw [hs_last.1]; exact (hv.2.2 r).symm
        · obtain rfl : c = ⟨1, hw1_last ▸ Nat.one_lt_two⟩ := Fin.ext hc1
          rw [hs_last.2]; exact hv.2.2 r
      · change v ⟨Fin.last cfg.depth, Sum.inr
            ((hiddenLayerPerm σ (Fin.last cfg.depth).succ).symm r)⟩ = _
        rw [hhidden2_succ]
  · intro hv
    refine ⟨fun c => ?_, ?_, fun c => ?_⟩
    · have h0 := congrArg (fun u : VanillaParamSpace cfg =>
          u ⟨0, Sum.inl (⟨0, hw1_succ ▸ Nat.zero_lt_two⟩, c)⟩) hv
      change v ⟨0, Sum.inl ((hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).succ).symm _,
          (hiddenLayerPerm σ 0).symm c)⟩ = _ at h0
      rw [hhidden0_zero, hs_succ.1] at h0
      exact h0.symm
    · have h0 := congrArg (fun u : VanillaParamSpace cfg =>
          u ⟨0, Sum.inr ⟨0, hw1_succ ▸ Nat.zero_lt_two⟩⟩) hv
      change v ⟨0, Sum.inr ((hiddenLayerPerm σ (0 : Fin (cfg.depth + 1)).succ).symm _)⟩ = _ at h0
      rw [hs_succ.1] at h0
      exact h0.symm
    · have h0 := congrArg (fun u : VanillaParamSpace cfg =>
          u ⟨Fin.last cfg.depth, Sum.inl (c, ⟨0, hw1_last ▸ Nat.zero_lt_two⟩)⟩) hv
      change v ⟨Fin.last cfg.depth, Sum.inl
          ((hiddenLayerPerm σ (Fin.last cfg.depth).succ).symm c,
           (hiddenLayerPerm σ (Fin.last cfg.depth).castSucc).symm _)⟩ = _ at h0
      rw [hhidden2_succ, hs_last.1] at h0
      exact h0.symm

lemma twoLayer_swapU0_proj_layer0 (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hw1 : cfg.widths ⟨1, by omega⟩ = 2)
    (θ : VanillaParams cfg) :
    let θp := euclidToVanillaParams
      ((twoLayer_swapU0 cfg hdepth hw1).starProjection (vanillaParamsToEuclid θ) :
        VanillaParamSpace cfg)
    let j0 : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ) := ⟨0, tl_w1_lt cfg hw1 Nat.zero_lt_two⟩
    let j1 : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ) := ⟨1, tl_w1_lt cfg hw1 Nat.one_lt_two⟩
    (∀ (j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ)) (c : Fin (cfg.widths 0)),
      (θp 0).W j c = ((θ 0).W j0 c + (θ 0).W j1 c) / 2) ∧
    (∀ j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
      (θp 0).b j = ((θ 0).b j0 + (θ 0).b j1) / 2) := by
  intro θp j0 j1
  set U0 := twoLayer_swapU0 cfg hdepth hw1
  set p := (U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace cfg)
  have hp_mem : p ∈ U0 := U0.starProjection_apply_mem _
  have hlast_ne0 : (Fin.last cfg.depth).val ≠ 0 := by simp [hdepth]
  have hw1_succ : cfg.widths (0 : Fin (cfg.depth + 1)).succ = 2 := by
    rw [show (0 : Fin (cfg.depth + 1)).succ = ⟨1, by omega⟩ from Fin.ext (by simp), hw1]
  have heW_mem : ∀ c : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc),
      (EuclideanSpace.single (⟨0, Sum.inl (j0, c)⟩ : VanillaParamIdx cfg) (1 : ℝ) +
        EuclideanSpace.single (⟨0, Sum.inl (j1, c)⟩ : VanillaParamIdx cfg) (1 : ℝ)) ∈ U0 := by
    intro c
    refine ⟨fun c' => ?_, ?_, fun c' => ?_⟩ <;> rw [tl_add_single_apply, tl_add_single_apply]
    · change (if (⟨0, Sum.inl (j0, c')⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inl (j0, c)⟩ then (1 : ℝ) else 0) +
          (if (⟨0, Sum.inl (j0, c')⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inl (j1, c)⟩ then 1 else 0) =
          (if (⟨0, Sum.inl (j1, c')⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inl (j0, c)⟩ then 1 else 0) +
          (if (⟨0, Sum.inl (j1, c')⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inl (j1, c)⟩ then 1 else 0)
      have hc_eq : ∀ (k : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ)),
          ((⟨0, Sum.inl (k, c')⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inl (k, c)⟩) ↔ c'.val = c.val := fun k =>
        ⟨fun h => congrArg (fun q : VanillaParamIdx cfg => match q.2 with | Sum.inl (_, x) => x.val | Sum.inr _ => 0) h,
         fun hc => Sigma.ext rfl (heq_of_eq (congrArg Sum.inl (Prod.ext rfl (Fin.ext hc))))⟩
      have h01 : (⟨0, Sum.inl (j0, c')⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inl (j1, c)⟩ := fun h => by
        have := congrArg (fun q : VanillaParamIdx cfg => match q.2 with | Sum.inl (k, _) => k.val | Sum.inr _ => 0) h
        simp [j0, j1] at this
      have h10 : (⟨0, Sum.inl (j1, c')⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inl (j0, c)⟩ := fun h => by
        have := congrArg (fun q : VanillaParamIdx cfg => match q.2 with | Sum.inl (k, _) => k.val | Sum.inr _ => 0) h
        simp [j0, j1] at this
      simp only [hc_eq j0, hc_eq j1, h01, h10, ↓reduceIte, add_zero, zero_add]
    · have hne : ∀ a k, (⟨0, Sum.inr a⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inl (k, c)⟩ :=
        fun _ _ h => by cases eq_of_heq (Sigma.mk.inj_iff.mp h).2
      simp only [hne, ↓reduceIte]
    · have hne : ∀ a k, (⟨Fin.last cfg.depth, Sum.inl (c', a)⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inl (k, c)⟩ :=
        fun _ _ h => hlast_ne0 (congrArg (fun q : VanillaParamIdx cfg => q.1.val) h)
      simp only [hne, ↓reduceIte]
  have heb_mem :
      (EuclideanSpace.single (⟨0, Sum.inr j0⟩ : VanillaParamIdx cfg) (1 : ℝ) +
        EuclideanSpace.single (⟨0, Sum.inr j1⟩ : VanillaParamIdx cfg) (1 : ℝ)) ∈ U0 := by
    refine ⟨fun c' => ?_, ?_, fun c' => ?_⟩ <;> rw [tl_add_single_apply, tl_add_single_apply]
    · have hne : ∀ a k, (⟨0, Sum.inl (a, c')⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inr k⟩ :=
        fun _ _ h => by cases eq_of_heq (Sigma.mk.inj_iff.mp h).2
      simp only [hne, ↓reduceIte]
    · change (if (⟨0, Sum.inr j0⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inr j0⟩ then (1 : ℝ) else 0) +
          (if (⟨0, Sum.inr j0⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inr j1⟩ then 1 else 0) =
          (if (⟨0, Sum.inr j1⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inr j0⟩ then 1 else 0) +
          (if (⟨0, Sum.inr j1⟩ : VanillaParamIdx cfg) = ⟨0, Sum.inr j1⟩ then 1 else 0)
      have h01 : (⟨0, Sum.inr j0⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inr j1⟩ := fun h => by
        have := congrArg (fun q : VanillaParamIdx cfg => match q.2 with | Sum.inr k => k.val | Sum.inl _ => 0) h
        simp [j0, j1] at this
      have h10 : (⟨0, Sum.inr j1⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inr j0⟩ := h01.symm
      simp only [h01, h10, ↓reduceIte]; ring
    · have hne : ∀ a k, (⟨Fin.last cfg.depth, Sum.inl (c', a)⟩ : VanillaParamIdx cfg) ≠ ⟨0, Sum.inr k⟩ :=
        fun _ _ h => hlast_ne0 (congrArg (fun q : VanillaParamIdx cfg => q.1.val) h)
      simp only [hne, ↓reduceIte]
  have hW_sum : ∀ c : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc),
      p ⟨0, Sum.inl (j0, c)⟩ + p ⟨0, Sum.inl (j1, c)⟩ = (θ 0).W j0 c + (θ 0).W j1 c := by
    intro c
    have h_orth := U0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) _ (heW_mem c)
    have h1 : inner ℝ (vanillaParamsToEuclid θ - p)
        (EuclideanSpace.single (⟨0, Sum.inl (j0, c)⟩ : VanillaParamIdx cfg) (1 : ℝ) +
          EuclideanSpace.single (⟨0, Sum.inl (j1, c)⟩ : VanillaParamIdx cfg) (1 : ℝ)) =
        ((θ 0).W j0 c - p ⟨0, Sum.inl (j0, c)⟩) + ((θ 0).W j1 c - p ⟨0, Sum.inl (j1, c)⟩) := by
      rw [inner_add_right, tl_inner_single_one, tl_inner_single_one]
      erw [PiLp.sub_apply, PiLp.sub_apply]; rfl
    linarith [h_orth, h1]
  have hb_sum : p ⟨0, Sum.inr j0⟩ + p ⟨0, Sum.inr j1⟩ = (θ 0).b j0 + (θ 0).b j1 := by
    have h_orth := U0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) _ heb_mem
    have h1 : inner ℝ (vanillaParamsToEuclid θ - p)
        (EuclideanSpace.single (⟨0, Sum.inr j0⟩ : VanillaParamIdx cfg) (1 : ℝ) +
          EuclideanSpace.single (⟨0, Sum.inr j1⟩ : VanillaParamIdx cfg) (1 : ℝ)) =
        ((θ 0).b j0 - p ⟨0, Sum.inr j0⟩) + ((θ 0).b j1 - p ⟨0, Sum.inr j1⟩) := by
      rw [inner_add_right, tl_inner_single_one, tl_inner_single_one]
      erw [PiLp.sub_apply, PiLp.sub_apply]; rfl
    linarith [h_orth, h1]
  refine ⟨fun j c => ?_, fun j => ?_⟩
  · have hsum : p ⟨0, Sum.inl (j0, c)⟩ + p ⟨0, Sum.inl (j1, c)⟩ = (θ 0).W j0 c + (θ 0).W j1 c := hW_sum c
    have heq : p ⟨0, Sum.inl (j0, c)⟩ = p ⟨0, Sum.inl (j1, c)⟩ := hp_mem.1 c
    have hj_lt : j.val < 2 := by rw [← hw1_succ]; exact j.isLt
    rcases (by omega : j.val = 0 ∨ j.val = 1) with hj0 | hj1
    · obtain rfl : j = j0 := Fin.ext hj0; change p ⟨0, Sum.inl (j0, c)⟩ = _; linarith
    · obtain rfl : j = j1 := Fin.ext hj1; change p ⟨0, Sum.inl (j1, c)⟩ = _; linarith
  · have heq : p ⟨0, Sum.inr j0⟩ = p ⟨0, Sum.inr j1⟩ := hp_mem.2.1
    have hj_lt : j.val < 2 := by rw [← hw1_succ]; exact j.isLt
    rcases (by omega : j.val = 0 ∨ j.val = 1) with hj0 | hj1
    · obtain rfl : j = j0 := Fin.ext hj0; change p ⟨0, Sum.inr j0⟩ = _; linarith
    · obtain rfl : j = j1 := Fin.ext hj1; change p ⟨0, Sum.inr j1⟩ = _; linarith

/-! ## Cross-Hessian / Logit-Jacobian Lipschitz & `k_copy = 2` Copy Layout -/

lemma twoLayer_hv_M_lip
    (setting : VanillaSetting)
    (hdepth : setting.model.depth = 1)
    (hact : setting.model.activation = .relu)
    (hw1 : setting.model.widths ⟨1, by omega⟩ = 2)
    {R_x C_lip : ℝ} (hRx : 0 ≤ R_x)
    (hX : ∀ u : Fin setting.data.n_samples,
      ‖(WithLp.toLp 2 (setting.data.X u) :
        EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ R_x)
    (hC_lip : Real.sqrt (1 + R_x ^ 2) ≤ C_lip)
    (m : Fin (setting.model.depth + 1))
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (hz_θ : ∀ (u : Fin setting.data.n_samples)
      (k : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ)),
      0 < vanillaPreactivations setting.model θ (setting.data.X u) 0 k) :
    ‖vanillaLogitJacobianCol setting θ j -
        ((if m = 0 then twoLayer_swapU0 setting.model hdepth hw1 else ⊤).starProjection
          (vanillaLogitJacobianCol setting θ j) :
          VanillaParamSpace setting.model)‖ ≤
      C_lip * ‖Paper.Math.DynamicEoS.orthComplProj
        (if m = 0 then twoLayer_swapU0 setting.model hdepth hw1 else ⊤)
        (vanillaParamsToEuclid θ)‖ := by
  have hC_nn : 0 ≤ C_lip := (Real.sqrt_nonneg _).trans hC_lip
  by_cases hm : m = 0
  · subst hm
    simp only [↓reduceIte]
    set U0 := twoLayer_swapU0 setting.model hdepth hw1
    set θp := euclidToVanillaParams
      ((U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace setting.model))
    have hθp_eu : vanillaParamsToEuclid θp =
        (U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace setting.model) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hmem_v : vanillaLogitJacobianCol setting θp j ∈ U0 := by
      rw [twoLayer_swapU0_perm_iff setting.model hdepth hw1]
      have hperm_θp : paramPermEquiv (twoLayer_swapPerm setting.model hdepth hw1)
          (vanillaParamsToEuclid θp) = vanillaParamsToEuclid θp := by
        rw [← twoLayer_swapU0_perm_iff setting.model hdepth hw1, hθp_eu]
        exact U0.starProjection_apply_mem _
      have hperm_eq := vanillaLogitJacobianCol_perm_equivariant setting
        (twoLayer_swapPerm setting.model hdepth hw1) θp j
      have hrt : euclidToVanillaParams (vanillaParamsToEuclid θp) = θp := by ext i; rfl
      rw [hperm_θp, hrt] at hperm_eq
      exact hperm_eq.symm
    have hnear := starProjection_nearest_mem U0
      (vanillaLogitJacobianCol setting θ j) (vanillaLogitJacobianCol setting θp j) hmem_v
    have hproj0 := twoLayer_swapU0_proj_layer0 setting.model hdepth hw1 θ
    have hz_θp : ∀ (u : Fin setting.data.n_samples)
        (k : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ)),
        0 < vanillaPreactivations setting.model θp (setting.data.X u) 0 k := by
      intro u k
      let j0 : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ) :=
        ⟨0, tl_w1_lt setting.model hw1 Nat.zero_lt_two⟩
      let j1 : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ) :=
        ⟨1, tl_w1_lt setting.model hw1 Nat.one_lt_two⟩
      have hpre_eq : ∀ (ϑ : VanillaParams setting.model)
          (r : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ)),
          vanillaPreactivations setting.model ϑ (setting.data.X u) 0 r =
            (∑ c, (ϑ 0).W r c * setting.data.X u c) + (ϑ 0).b r := fun ϑ r => by
        dsimp [vanillaPreactivations, dotProduct]; simp [twoLayer_activations_0]
      have hsum_avg : vanillaPreactivations setting.model θp (setting.data.X u) 0 k =
          (vanillaPreactivations setting.model θ (setting.data.X u) 0 j0 +
            vanillaPreactivations setting.model θ (setting.data.X u) 0 j1) / 2 := by
        rw [hpre_eq θp k, hpre_eq θ j0, hpre_eq θ j1]
        have hpt : ∀ c : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).castSucc),
            (θp 0).W k c * setting.data.X u c =
              ((θ 0).W j0 c * setting.data.X u c + (θ 0).W j1 c * setting.data.X u c) / 2 := by
          intro c; rw [show (θp 0).W k c = ((θ 0).W j0 c + (θ 0).W j1 c) / 2 from hproj0.1 k c]; ring
        rw [Finset.sum_congr rfl fun c _ => hpt c, ← Finset.sum_div, Finset.sum_add_distrib,
          hproj0.2 k]; ring
      rw [hsum_avg]; linarith [hz_θ u j0, hz_θ u j1]
    have hlip := vanillaLogitJacobianCol_lipschitz_depth1_active_relu setting hdepth hact
      hRx hX θ θp hz_θ hz_θp j
    have hsub_eq : vanillaParamsToEuclid θ - vanillaParamsToEuclid θp =
        Paper.Math.DynamicEoS.orthComplProj U0 (vanillaParamsToEuclid θ) := by rw [hθp_eu]; rfl
    calc ‖vanillaLogitJacobianCol setting θ j -
            (U0.starProjection (vanillaLogitJacobianCol setting θ j) :
              VanillaParamSpace setting.model)‖
        ≤ ‖vanillaLogitJacobianCol setting θ j - vanillaLogitJacobianCol setting θp j‖ := hnear
      _ ≤ Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖ := hlip
      _ ≤ C_lip * ‖Paper.Math.DynamicEoS.orthComplProj U0 (vanillaParamsToEuclid θ)‖ := by
          rw [hsub_eq]; exact mul_le_mul_of_nonneg_right hC_lip (norm_nonneg _)
  · simp only [hm, ↓reduceIte,
      Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top, sub_self, norm_zero]
    exact mul_nonneg hC_nn (norm_nonneg _)

def twoLayer_k2_layout (cfg : VanillaModelConfig)
    (hw1 : cfg.widths (0 : Fin (cfg.depth + 1)).succ = 2)
    (hpos : 0 < cfg.depth := by decide) :
    StageCopyLayout cfg 1 1 2 where
  ℓ _ := ⟨0, hpos⟩
  copyIdx _ _ j := ⟨j.val, by
    rw [show (⟨0, hpos⟩ : Fin cfg.depth).succ.castSucc = (0 : Fin (cfg.depth + 1)).succ from
      Fin.ext (by simp), hw1]
    exact j.isLt⟩
  hinj _ _ _ h := by
    have hv := congrArg Fin.val h
    exact Prod.ext (Subsingleton.elim _ _) (Fin.ext hv)

lemma twoLayer_k2_layout_ℓ0 (cfg : VanillaModelConfig)
    (hw1 : cfg.widths (0 : Fin (cfg.depth + 1)).succ = 2)
    (hpos : 0 < cfg.depth := by decide) :
    ∀ s : Fin 1, ((twoLayer_k2_layout cfg hw1 hpos).ℓ s).val = 0 := fun _ => rfl

lemma twoLayer_k2_hlayout_U_sym (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hw1 : cfg.widths ⟨1, by omega⟩ = 2)
    (s : Fin 1) (v : VanillaParamSpace cfg) (hv : v ∈ twoLayer_swapU0 cfg hdepth hw1)
    (r : Fin 1) (j₁ j₂ : Fin 2) :
    euclidLayerRowSlice cfg 0
        ((twoLayer_k2_layout cfg hw1 (by omega)).layer0CopyIdx
          (twoLayer_k2_layout_ℓ0 cfg hw1 (by omega)) s r j₁) v =
      euclidLayerRowSlice cfg 0
        ((twoLayer_k2_layout cfg hw1 (by omega)).layer0CopyIdx
          (twoLayer_k2_layout_ℓ0 cfg hw1 (by omega)) s r j₂) v := by
  ext c
  dsimp [euclidLayerRowSlice, StageCopyLayout.layer0CopyIdx, twoLayer_k2_layout, Fin.cast]
  fin_cases j₁ <;> fin_cases j₂ <;> first | rfl | exact hv.1 c | exact (hv.1 c).symm

lemma twoLayer_k2_hsplitPair_sym (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hw1 : cfg.widths ⟨1, by omega⟩ = 2)
    (v : VanillaParamSpace cfg) (hv : v ∈ twoLayer_swapU0 cfg hdepth hw1)
    (c : Fin (cfg.widths 0)) :
    (euclidToVanillaParams v 0).W
        ⟨0, by rw [show (0 : Fin (cfg.depth + 1)).succ = ⟨1, by omega⟩ from Fin.ext (by simp), hw1]; omega⟩ c =
      (euclidToVanillaParams v 0).W
        ⟨1, by rw [show (0 : Fin (cfg.depth + 1)).succ = ⟨1, by omega⟩ from Fin.ext (by simp), hw1]; omega⟩ c :=
  hv.1 c

end
end
end Paper.CoherentFitting
