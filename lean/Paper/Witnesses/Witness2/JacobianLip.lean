module

public import Paper.Witnesses.Witness2.SetupAndBall
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.JacobianLip — Witness 2 Cross-Hessian Lipschitz, Orthogonal Projection & Step Grad Cap
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false
private def witness2SwapPerm :
    (m : Fin witness2Setting.model.depth) →
      Equiv.Perm (Fin (witness2Setting.model.widths m.succ.castSucc))
  | ⟨0, _⟩ => Equiv.swap 0 1

private lemma witness2_u0_perm_iff (v : VanillaParamSpace witness2Setting.model) :
    v ∈ witness2U0 ↔ paramPermEquiv witness2SwapPerm v = v := by
  let σ := witness2SwapPerm
  have hhidden0 : hiddenLayerPerm σ 0 = Equiv.refl _ := hiddenLayerPerm_zero σ
  have hhidden2 : hiddenLayerPerm σ 2 = Equiv.refl _ := hiddenLayerPerm_last σ
  have hhidden1 : ∀ j : Fin 2, hiddenLayerPerm σ 1 j = Equiv.swap (0 : Fin 2) 1 j := by
    intro j
    unfold hiddenLayerPerm
    have h10 : (1 : Fin 3).val ≠ 0 := by decide
    have h12 : (1 : Fin 3).val < 1 + 1 := by decide
    simp only [h10, ↓reduceDIte, h12]
    rfl
  have hs0 : (hiddenLayerPerm σ 1).symm 0 = 1 := by
    rw [Equiv.symm_apply_eq]; exact (hhidden1 1).symm
  have hs1 : (hiddenLayerPerm σ 1).symm 1 = 0 := by
    rw [Equiv.symm_apply_eq]; exact (hhidden1 0).symm
  constructor
  · intro hv
    ext ⟨i, idx⟩
    fin_cases i
    · rcases idx with ⟨r, c⟩ | r
      · fin_cases r <;> fin_cases c
        · change v ⟨0, Sum.inl ((hiddenLayerPerm σ 1).symm 0, (hiddenLayerPerm σ 0).symm 0)⟩ = _
          rw [hhidden0]; erw [hs0]; exact hv.1.symm
        · change v ⟨0, Sum.inl ((hiddenLayerPerm σ 1).symm 1, (hiddenLayerPerm σ 0).symm 0)⟩ = _
          rw [hhidden0]; erw [hs1]; exact hv.1
      · fin_cases r
        · change v ⟨0, Sum.inr ((hiddenLayerPerm σ 1).symm 0)⟩ = _
          erw [hs0]; exact hv.2.1.symm
        · change v ⟨0, Sum.inr ((hiddenLayerPerm σ 1).symm 1)⟩ = _
          erw [hs1]; exact hv.2.1
    · rcases idx with ⟨r, c⟩ | r
      · fin_cases r <;> fin_cases c
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 0, (hiddenLayerPerm σ 1).symm 0)⟩ = _
          rw [hhidden2]; erw [hs0]; exact (hv.2.2 0).symm
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 0, (hiddenLayerPerm σ 1).symm 1)⟩ = _
          rw [hhidden2]; erw [hs1]; exact hv.2.2 0
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 1, (hiddenLayerPerm σ 1).symm 0)⟩ = _
          rw [hhidden2]; erw [hs0]; exact (hv.2.2 1).symm
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 1, (hiddenLayerPerm σ 1).symm 1)⟩ = _
          rw [hhidden2]; erw [hs1]; exact hv.2.2 1
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 2, (hiddenLayerPerm σ 1).symm 0)⟩ = _
          rw [hhidden2]; erw [hs0]; exact (hv.2.2 2).symm
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 2, (hiddenLayerPerm σ 1).symm 1)⟩ = _
          rw [hhidden2]; erw [hs1]; exact hv.2.2 2
      · fin_cases r <;> change v ⟨1, Sum.inr ((hiddenLayerPerm σ 2).symm _)⟩ = _ <;> rw [hhidden2] <;> rfl
  · intro hv
    have h0W := congrArg (fun u : VanillaParamSpace witness2Setting.model => u ⟨0, Sum.inl (0, 0)⟩) hv
    have h0b := congrArg (fun u : VanillaParamSpace witness2Setting.model => u ⟨0, Sum.inr 0⟩) hv
    have h1W0 := congrArg (fun u : VanillaParamSpace witness2Setting.model => u ⟨1, Sum.inl (0, 0)⟩) hv
    have h1W1 := congrArg (fun u : VanillaParamSpace witness2Setting.model => u ⟨1, Sum.inl (1, 0)⟩) hv
    have h1W2 := congrArg (fun u : VanillaParamSpace witness2Setting.model => u ⟨1, Sum.inl (2, 0)⟩) hv
    change v ⟨0, Sum.inl ((hiddenLayerPerm σ 1).symm 0, (hiddenLayerPerm σ 0).symm 0)⟩ =
      v ⟨0, Sum.inl (0, 0)⟩ at h0W
    change v ⟨0, Sum.inr ((hiddenLayerPerm σ 1).symm 0)⟩ = v ⟨0, Sum.inr 0⟩ at h0b
    change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 0, (hiddenLayerPerm σ 1).symm 0)⟩ =
      v ⟨1, Sum.inl (0, 0)⟩ at h1W0
    change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 1, (hiddenLayerPerm σ 1).symm 0)⟩ =
      v ⟨1, Sum.inl (1, 0)⟩ at h1W1
    change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 2, (hiddenLayerPerm σ 1).symm 0)⟩ =
      v ⟨1, Sum.inl (2, 0)⟩ at h1W2
    rw [hhidden0] at h0W
    rw [hhidden2] at h1W0 h1W1 h1W2
    have hs1 : (hiddenLayerPerm σ 1).symm 0 = 1 := hs0
    rw [hs1] at h0W h0b h1W0 h1W1 h1W2
    refine ⟨h0W.symm, h0b.symm, fun c => by fin_cases c <;> [exact h1W0.symm; exact h1W1.symm; exact h1W2.symm]⟩

private lemma witness2_u0_proj_layer0 (θ : VanillaParams witness2Setting.model) :
    let θp := euclidToVanillaParams
      ((witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model))
    ∀ j : Fin 2,
      (θp 0).W j 0 = ((θ 0).W 0 0 + (θ 0).W 1 0) / 2 ∧
      (θp 0).b j = ((θ 0).b 0 + (θ 0).b 1) / 2 := by
  intro θp j
  set p := (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model)
  have hp_mem : p ∈ witness2U0 := witness2U0.starProjection_apply_mem _
  let eW : VanillaParamSpace witness2Setting.model :=
    EuclideanSpace.single (⟨0, Sum.inl (0, 0)⟩ : VanillaParamIdx witness2Setting.model) (1 : ℝ) +
      EuclideanSpace.single (⟨0, Sum.inl (1, 0)⟩ : VanillaParamIdx witness2Setting.model) (1 : ℝ)
  let eb : VanillaParamSpace witness2Setting.model :=
    EuclideanSpace.single (⟨0, Sum.inr 0⟩ : VanillaParamIdx witness2Setting.model) (1 : ℝ) +
      EuclideanSpace.single (⟨0, Sum.inr 1⟩ : VanillaParamIdx witness2Setting.model) (1 : ℝ)
  have heW_apply : ∀ idx, eW idx =
      (if idx = ⟨0, Sum.inl (0, 0)⟩ then (1 : ℝ) else 0) +
        (if idx = ⟨0, Sum.inl (1, 0)⟩ then (1 : ℝ) else 0) := fun idx => by
    dsimp [eW]; erw [PiLp.add_apply, witness_single_coord_apply, witness_single_coord_apply]
    split_ifs <;> rfl
  have heb_apply : ∀ idx, eb idx =
      (if idx = ⟨0, Sum.inr 0⟩ then (1 : ℝ) else 0) +
        (if idx = ⟨0, Sum.inr 1⟩ then (1 : ℝ) else 0) := fun idx => by
    dsimp [eb]; erw [PiLp.add_apply, witness_single_coord_apply, witness_single_coord_apply]
    split_ifs <;> rfl
  have heW_mem : eW ∈ witness2U0 := by
    refine ⟨?_, ?_, fun c => by
      fin_cases c <;>
        rw [heW_apply, heW_apply, ite_eq_right (by decide), ite_eq_right (by decide),
          ite_eq_right (by decide), ite_eq_right (by decide)]⟩
    · rw [heW_apply, heW_apply, ite_eq_left rfl, ite_eq_right (by decide),
        ite_eq_right (by decide), ite_eq_left rfl]
      norm_num
    · rw [heW_apply, heW_apply, ite_eq_right (by decide), ite_eq_right (by decide),
        ite_eq_right (by decide), ite_eq_right (by decide)]
  have heb_mem : eb ∈ witness2U0 := by
    refine ⟨?_, ?_, fun c => by
      fin_cases c <;>
        rw [heb_apply, heb_apply, ite_eq_right (by decide), ite_eq_right (by decide),
          ite_eq_right (by decide), ite_eq_right (by decide)]⟩
    · rw [heb_apply, heb_apply, ite_eq_right (by decide), ite_eq_right (by decide),
        ite_eq_right (by decide), ite_eq_right (by decide)]
    · rw [heb_apply, heb_apply, ite_eq_left rfl, ite_eq_right (by decide),
        ite_eq_right (by decide), ite_eq_left rfl]
      norm_num
  have hW_orth := witness2U0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) eW heW_mem
  have hb_orth := witness2U0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) eb heb_mem
  have hW_sum : p ⟨0, Sum.inl (0, 0)⟩ + p ⟨0, Sum.inl (1, 0)⟩ =
      (θ 0).W 0 0 + (θ 0).W 1 0 := by
    have h1 : inner ℝ (vanillaParamsToEuclid θ - p) eW =
        ((θ 0).W 0 0 - p ⟨0, Sum.inl (0, 0)⟩) + ((θ 0).W 1 0 - p ⟨0, Sum.inl (1, 0)⟩) := by
      dsimp [eW]
      erw [inner_add_right, witness_inner_single_right, witness_inner_single_right]
      erw [PiLp.sub_apply, PiLp.sub_apply]
      rfl
    linarith [hW_orth, h1]
  have hb_sum : p ⟨0, Sum.inr 0⟩ + p ⟨0, Sum.inr 1⟩ = (θ 0).b 0 + (θ 0).b 1 := by
    have h1 : inner ℝ (vanillaParamsToEuclid θ - p) eb =
        ((θ 0).b 0 - p ⟨0, Sum.inr 0⟩) + ((θ 0).b 1 - p ⟨0, Sum.inr 1⟩) := by
      dsimp [eb]
      erw [inner_add_right, witness_inner_single_right, witness_inner_single_right]
      erw [PiLp.sub_apply, PiLp.sub_apply]
      rfl
    linarith [hb_orth, h1]
  have hpW_eq : p ⟨0, Sum.inl (0, 0)⟩ = p ⟨0, Sum.inl (1, 0)⟩ := hp_mem.1
  have hpb_eq : p ⟨0, Sum.inr 0⟩ = p ⟨0, Sum.inr 1⟩ := hp_mem.2.1
  fin_cases j
  · constructor <;> [change p ⟨0, Sum.inl (0, 0)⟩ = _; change p ⟨0, Sum.inr 0⟩ = _] <;> linarith
  · constructor <;> [change p ⟨0, Sum.inl (1, 0)⟩ = _; change p ⟨0, Sum.inr 1⟩ = _] <;> linarith

lemma witness2_hv_M_lip
    (m : Fin 2) (θ : VanillaParams witness2Setting.model) (j : Fin 3)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000) :
    ‖vanillaLogitJacobianCol witness2Setting θ j -
        ((if m = 0 then witness2U0 else ⊤).starProjection
          (vanillaLogitJacobianCol witness2Setting θ j) :
          VanillaParamSpace witness2Setting.model)‖ ≤
      10 * ‖Paper.Math.DynamicEoS.orthComplProj
        (if m = 0 then witness2U0 else ⊤) (vanillaParamsToEuclid θ)‖ := by
  rcases witness_fin2_cases m with rfl | rfl
  · simp only [↓reduceIte]
    set θp := euclidToVanillaParams
      ((witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model))
    have hθp_eu : vanillaParamsToEuclid θp =
        (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hmem_v : vanillaLogitJacobianCol witness2Setting θp j ∈ witness2U0 := by
      rw [witness2_u0_perm_iff]
      have hperm_θp :
          paramPermEquiv witness2SwapPerm (vanillaParamsToEuclid θp) =
            vanillaParamsToEuclid θp := by
        rw [← witness2_u0_perm_iff, hθp_eu]
        exact witness2U0.starProjection_apply_mem _
      have hperm_eq := vanillaLogitJacobianCol_perm_equivariant witness2Setting
        witness2SwapPerm θp j
      have hrt : euclidToVanillaParams (vanillaParamsToEuclid θp) = θp := by ext i; rfl
      rw [hperm_θp, hrt] at hperm_eq
      exact hperm_eq.symm
    have hnear := starProjection_nearest_mem witness2U0
      (vanillaLogitJacobianCol witness2Setting θ j)
      (vanillaLogitJacobianCol witness2Setting θp j) hmem_v
    have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
    have hproj0 := witness2_u0_proj_layer0 θ
    have hz_θ : ∀ (u : Fin 4) (k : Fin 2),
        0 < vanillaPreactivations witness2Setting.model θ (witness2X u) 0 k := by
      intro u k
      have hpre : vanillaPreactivations witness2Setting.model θ (witness2X u) 0 k = witness2Z0 θ k u := by
        dsimp [vanillaPreactivations, witness2Z0]
        change ∑ i : Fin 1, (θ 0).W k i * vanillaActivations witness2Setting.model θ (witness2X u) 0 i +
          (θ 0).b k = _
        rw [Fin.sum_univ_one, witness2_activations_0]
      rw [hpre]
      linarith [(hp.hz0_bd k u).1]
    have hz_θp : ∀ (u : Fin 4) (k : Fin 2),
        0 < vanillaPreactivations witness2Setting.model θp (witness2X u) 0 k := by
      intro u k
      have hpre : vanillaPreactivations witness2Setting.model θp (witness2X u) 0 k = witness2Z0 θp k u := by
        dsimp [vanillaPreactivations, witness2Z0]
        change ∑ i : Fin 1, (θp 0).W k i * vanillaActivations witness2Setting.model θp (witness2X u) 0 i +
          (θp 0).b k = _
        rw [Fin.sum_univ_one, witness2_activations_0]
      rw [hpre]
      dsimp [witness2Z0]
      rw [(hproj0 k).1, (hproj0 k).2]
      have hw0 := abs_le.mp (hp.hw0_abs 0)
      have hw1 := abs_le.mp (hp.hw0_abs 1)
      have hb0 := hp.hb0_bd 0
      have hb1 := hp.hb0_bd 1
      have hx_bd := witness2X_bounds u
      nlinarith
    have hX_bd : ∀ u : Fin 4,
        ‖(WithLp.toLp 2 (witness2Setting.data.X u) : EuclideanSpace ℝ (Fin 1))‖ ≤ (5 : ℝ) := by
      intro u
      rw [← Real.sqrt_sq (norm_nonneg _), witnessEuclid_norm_sq, Fin.sum_univ_one]
      rw [Real.sqrt_le_iff]
      refine ⟨by norm_num, ?_⟩
      have hx := witness2X_abs_le_5 u
      simpa only [sq_abs] using (pow_le_pow_left₀ (abs_nonneg _) hx 2).trans_eq (by norm_num)
    have hlip := vanillaLogitJacobianCol_lipschitz_depth1_active_relu witness2Setting rfl rfl
      (by norm_num : (0 : ℝ) ≤ 5) hX_bd θ θp hz_θ hz_θp j
    have hsqrt_le : Real.sqrt (1 + (5 : ℝ) ^ 2) ≤ 10 := by
      rw [Real.sqrt_le_iff]; norm_num
    have hsub_eq : vanillaParamsToEuclid θ - vanillaParamsToEuclid θp =
        Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ) := by
      rw [hθp_eu]; rfl
    calc ‖vanillaLogitJacobianCol witness2Setting θ j -
            (witness2U0.starProjection (vanillaLogitJacobianCol witness2Setting θ j) :
              VanillaParamSpace witness2Setting.model)‖
        ≤ ‖vanillaLogitJacobianCol witness2Setting θ j -
            vanillaLogitJacobianCol witness2Setting θp j‖ := hnear
      _ ≤ Real.sqrt (1 + (5 : ℝ) ^ 2) * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖ := hlip
      _ ≤ 10 * ‖Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)‖ := by
          rw [hsub_eq]
          exact mul_le_mul_of_nonneg_right hsqrt_le (norm_nonneg _)
  · simp only [Fin.reduceEq, ↓reduceIte,
      Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top, sub_self, norm_zero]
    exact mul_nonneg (by norm_num) (norm_nonneg _)

/-- Concrete initial orthogonal projection norm bound for `witness2Theta0` onto `witness2U0⊥`. -/
lemma witness2_theta0_orthCompl_le :
    ‖Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid witness2Theta0)‖ ≤ 8 / 100 := by
  let qParams : VanillaParams witness2Setting.model := fun i =>
    if i.val = 0 then
      { W := Matrix.of fun _ _ => (2 / 10 ^ 9 : ℝ)
        b := fun _ => (3 / 10 : ℝ) }
    else
      { W := Matrix.of fun c _ =>
          if c = 0 then (1 : ℝ) else if c = 1 then (0 : ℝ) else (129 / 125 : ℝ)
        b := fun c =>
          if c = 0 then (2 / 5 : ℝ) else if c = 1 then (-3 : ℝ) else (-1637 / 625 : ℝ) }
  have hq_mem : vanillaParamsToEuclid qParams ∈ witness2U0 := by
    refine ⟨rfl, rfl, fun c => by fin_cases c <;> rfl⟩
  have hsq : ‖vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid qParams‖ ^ 2 ≤ (8 / 100 : ℝ) ^ 2 := by
    rw [witness2_euclid_norm_sq_eq]
    change
      (((3 / 10 ^ 9 : ℝ) - 2 / 10 ^ 9) ^ 2 + ((1 / 10 ^ 9 : ℝ) - 2 / 10 ^ 9) ^ 2 +
        ((3 / 10 : ℝ) - 3 / 10) ^ 2 + ((3 / 10 : ℝ) - 3 / 10) ^ 2) +
      (((1 : ℝ) - 1) ^ 2 + ((1 : ℝ) - 1) ^ 2 + ((1 / 20 : ℝ) - 0) ^ 2 + ((-(1 / 20) : ℝ) - 0) ^ 2 +
        (((129 / 125 + 1 / (6 * 10 ^ 13) : ℝ)) - 129 / 125) ^ 2 + ((129 / 125 : ℝ) - 129 / 125) ^ 2 +
        ((2 / 5 : ℝ) - 2 / 5) ^ 2 + ((-3 : ℝ) - (-3)) ^ 2 + ((-1637 / 625 : ℝ) - (-1637 / 625)) ^ 2) ≤ (8 / 100 : ℝ) ^ 2
    norm_num
  have hnorm : ‖vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid qParams‖ ≤ 8 / 100 :=
    le_of_sq_le_sq hsq (by norm_num)
  have hzero : Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid qParams) = 0 := by
    unfold Paper.Math.DynamicEoS.orthComplProj
    rw [Submodule.starProjection_eq_self_iff.mpr hq_mem, sub_self]
  have hdiff :
      Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid witness2Theta0) =
        Paper.Math.DynamicEoS.orthComplProj witness2U0
          (vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid qParams) := by
    rw [(Paper.Math.DynamicEoS.orthComplProj_properties witness2U0).1, hzero, sub_zero]
  rw [hdiff]
  exact ((Paper.Math.DynamicEoS.orthComplProj_properties witness2U0).2.2 _).trans hnorm

/-- Derived ball gradient bound `vanillaBallGradBound` on `(witness2Theta0, 1/2000, 5)` is `≤ 88`. -/
lemma witness2_derivedStepGradCap_le_88 :
    vanillaBallGradBound witness2Setting witness2Theta0 (1 / 2000) 5 ≤ 88 := by
  have hθ0_sq : ‖vanillaParamsToEuclid witness2Theta0‖ ^ 2 ≤ (5 : ℝ) ^ 2 := by
    rw [witness2_euclid_norm_sq_eq]
    change
      ((3 / 10 ^ 9 : ℝ) ^ 2 + (1 / 10 ^ 9 : ℝ) ^ 2 + (3 / 10 : ℝ) ^ 2 + (3 / 10 : ℝ) ^ 2) +
      ((1 : ℝ) ^ 2 + (1 : ℝ) ^ 2 + (1 / 20 : ℝ) ^ 2 + (-(1 / 20) : ℝ) ^ 2 +
        (129 / 125 + 1 / (6 * 10 ^ 13) : ℝ) ^ 2 + (129 / 125 : ℝ) ^ 2 +
        (2 / 5 : ℝ) ^ 2 + (-3 : ℝ) ^ 2 + (-1637 / 625 : ℝ) ^ 2) ≤ (5 : ℝ) ^ 2
    norm_num
  have hθ0_le : ‖vanillaParamsToEuclid witness2Theta0‖ ≤ 5 :=
    (abs_le_of_sq_le_sq' hθ0_sq (by norm_num)).2
  set R_par : ℝ := ‖vanillaParamsToEuclid witness2Theta0‖ + (1 / 2000 : ℝ)
  have hR_par_nn : 0 ≤ R_par := add_nonneg (norm_nonneg _) (by norm_num)
  have hR_par_le : R_par ≤ 5 + 1 / 2000 := by dsimp [R_par]; linarith
  have hR_par_sq : R_par ^ 2 ≤ (5 + 1 / 2000 : ℝ) ^ 2 :=
    pow_le_pow_left₀ hR_par_nn hR_par_le 2
  have hfwd0 : vanillaFwdSqBound R_par 5 0 = 25 := by
    dsimp [vanillaFwdSqBound]; norm_num
  have hbwd0 : vanillaBwdSqBound R_par 0 = 2 := rfl
  unfold vanillaBallGradBound
  dsimp [witness2Setting, witness2Model]
  rw [Fin.sum_univ_two]
  simp only [Fin.val_zero, Fin.val_one, Nat.sub_zero, Nat.sub_self]
  rw [Real.sqrt_le_iff]
  refine ⟨by norm_num, ?_⟩
  have hfwd1 : vanillaFwdSqBound R_par 5 1 ≤ 52 * (5 + 1 / 2000 : ℝ) ^ 2 := by
    change 2 * R_par ^ 2 * vanillaFwdSqBound R_par 5 0 + 2 * R_par ^ 2 ≤ _
    rw [hfwd0]; linarith
  have hbwd1 : vanillaBwdSqBound R_par 1 ≤ 2 * (5 + 1 / 2000 : ℝ) ^ 2 := by
    change R_par ^ 2 * vanillaBwdSqBound R_par 0 ≤ _
    rw [hbwd0]; linarith
  have hterm0 : vanillaBwdSqBound R_par 1 * (vanillaFwdSqBound R_par 5 0 + 1) ≤
      52 * (5 + 1 / 2000 : ℝ) ^ 2 := by
    rw [hfwd0]; linarith
  have hterm1 : vanillaBwdSqBound R_par 0 * (vanillaFwdSqBound R_par 5 1 + 1) ≤
      2 * (52 * (5 + 1 / 2000 : ℝ) ^ 2 + 1) := by
    rw [hbwd0]; linarith
  linarith

end
end
end Paper.CoherentFitting
