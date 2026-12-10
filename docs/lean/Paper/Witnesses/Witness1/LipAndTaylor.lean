module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.Witness1.SetupAndBall
public import Paper.Witnesses.Witness1.Commutator
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness1.LipAndTaylor — Witness 1 Cross-Hessian Lipschitz & Sub-EoS Taylor Bounds

Proves `witness_hv_M_lip` and `witness_subEoS_taylor_proof`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private def witnessSwapPerm :
    (m : Fin witnessSetting.model.depth) →
      Equiv.Perm (Fin (witnessSetting.model.widths m.succ.castSucc))
  | ⟨0, _⟩ => Equiv.swap 0 1

private lemma witness_u0_perm_iff (v : VanillaParamSpace witnessSetting.model) :
    v ∈ witnessU0 ↔ paramPermEquiv witnessSwapPerm v = v := by
  let σ := witnessSwapPerm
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
          rw [hhidden2]; erw [hs0]; exact hv.2.2.1.symm
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 0, (hiddenLayerPerm σ 1).symm 1)⟩ = _
          rw [hhidden2]; erw [hs1]; exact hv.2.2.1
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 1, (hiddenLayerPerm σ 1).symm 0)⟩ = _
          rw [hhidden2]; erw [hs0]; exact hv.2.2.2.symm
        · change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 1, (hiddenLayerPerm σ 1).symm 1)⟩ = _
          rw [hhidden2]; erw [hs1]; exact hv.2.2.2
      · fin_cases r <;> change v ⟨1, Sum.inr ((hiddenLayerPerm σ 2).symm _)⟩ = _ <;> rw [hhidden2] <;> rfl
  · intro hv
    have h0W := congrArg (fun u : VanillaParamSpace witnessSetting.model => u ⟨0, Sum.inl (0, 0)⟩) hv
    have h0b := congrArg (fun u : VanillaParamSpace witnessSetting.model => u ⟨0, Sum.inr 0⟩) hv
    have h1W0 := congrArg (fun u : VanillaParamSpace witnessSetting.model => u ⟨1, Sum.inl (0, 0)⟩) hv
    have h1W1 := congrArg (fun u : VanillaParamSpace witnessSetting.model => u ⟨1, Sum.inl (1, 0)⟩) hv
    change v ⟨0, Sum.inl ((hiddenLayerPerm σ 1).symm 0, (hiddenLayerPerm σ 0).symm 0)⟩ =
      v ⟨0, Sum.inl (0, 0)⟩ at h0W
    change v ⟨0, Sum.inr ((hiddenLayerPerm σ 1).symm 0)⟩ = v ⟨0, Sum.inr 0⟩ at h0b
    change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 0, (hiddenLayerPerm σ 1).symm 0)⟩ =
      v ⟨1, Sum.inl (0, 0)⟩ at h1W0
    change v ⟨1, Sum.inl ((hiddenLayerPerm σ 2).symm 1, (hiddenLayerPerm σ 1).symm 0)⟩ =
      v ⟨1, Sum.inl (1, 0)⟩ at h1W1
    rw [hhidden0] at h0W
    rw [hhidden2] at h1W0 h1W1
    have hs1 : (hiddenLayerPerm σ 1).symm 0 = 1 := hs0
    rw [hs1] at h0W h0b h1W0 h1W1
    exact ⟨h0W.symm, h0b.symm, h1W0.symm, h1W1.symm⟩

private lemma witness_u0_proj_layer0 (θ : VanillaParams witnessSetting.model) :
    let θp := euclidToVanillaParams
      ((witnessU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model))
    ∀ j : Fin 2,
      (θp 0).W j 0 = ((θ 0).W 0 0 + (θ 0).W 1 0) / 2 ∧
      (θp 0).b j = ((θ 0).b 0 + (θ 0).b 1) / 2 := by
  intro θp j
  set p := (witnessU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model)
  have hp_mem : p ∈ witnessU0 := witnessU0.starProjection_apply_mem _
  let eW : VanillaParamSpace witnessSetting.model :=
    EuclideanSpace.single (⟨0, Sum.inl (0, 0)⟩ : VanillaParamIdx witnessSetting.model) (1 : ℝ) +
      EuclideanSpace.single (⟨0, Sum.inl (1, 0)⟩ : VanillaParamIdx witnessSetting.model) (1 : ℝ)
  let eb : VanillaParamSpace witnessSetting.model :=
    EuclideanSpace.single (⟨0, Sum.inr 0⟩ : VanillaParamIdx witnessSetting.model) (1 : ℝ) +
      EuclideanSpace.single (⟨0, Sum.inr 1⟩ : VanillaParamIdx witnessSetting.model) (1 : ℝ)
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
  have heW_mem : eW ∈ witnessU0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [heW_apply, heW_apply, ite_eq_left rfl, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_left rfl]
      norm_num
    · rw [heW_apply, heW_apply, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide)]
    · rw [heW_apply, heW_apply, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide)]
    · rw [heW_apply, heW_apply, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide)]
  have heb_mem : eb ∈ witnessU0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [heb_apply, heb_apply, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide)]
    · rw [heb_apply, heb_apply, ite_eq_left rfl, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_left rfl]
      norm_num
    · rw [heb_apply, heb_apply, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide)]
    · rw [heb_apply, heb_apply, ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide)]
  have hW_orth := witnessU0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) eW heW_mem
  have hb_orth := witnessU0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) eb heb_mem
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

lemma witness_hv_M_lip
    (m : Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10) :
    ‖vanillaLogitJacobianCol witnessSetting θ j -
        ((if m = 0 then witnessU0 else ⊤).starProjection
          (vanillaLogitJacobianCol witnessSetting θ j) :
          VanillaParamSpace witnessSetting.model)‖ ≤
      10 * ‖Paper.Math.DynamicEoS.orthComplProj
        (if m = 0 then witnessU0 else ⊤) (vanillaParamsToEuclid θ)‖ := by
  rcases witness_fin2_cases m with rfl | rfl
  · simp only [↓reduceIte]
    set θp := euclidToVanillaParams
      ((witnessU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model))
    have hθp_eu : vanillaParamsToEuclid θp =
        (witnessU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hmem_v : vanillaLogitJacobianCol witnessSetting θp j ∈ witnessU0 := by
      rw [witness_u0_perm_iff]
      have hperm_θp :
          paramPermEquiv witnessSwapPerm (vanillaParamsToEuclid θp) =
            vanillaParamsToEuclid θp := by
        rw [← witness_u0_perm_iff, hθp_eu]
        exact witnessU0.starProjection_apply_mem _
      have hperm_eq := vanillaLogitJacobianCol_perm_equivariant witnessSetting
        witnessSwapPerm θp j
      have hrt : euclidToVanillaParams (vanillaParamsToEuclid θp) = θp := by ext i; rfl
      rw [hperm_θp, hrt] at hperm_eq
      exact hperm_eq.symm
    have hnear := starProjection_nearest_mem witnessU0
      (vanillaLogitJacobianCol witnessSetting θ j)
      (vanillaLogitJacobianCol witnessSetting θp j) hmem_v
    have hp := witness_ball_bounds θ (hball.trans (by norm_num))
    have hproj0 := witness_u0_proj_layer0 θ
    have hz_θ : ∀ (u : Fin 2) (k : Fin 2),
        0 < vanillaPreactivations witnessSetting.model θ (witnessX u) 0 k := by
      intro u k
      have hpre : vanillaPreactivations witnessSetting.model θ (witnessX u) 0 k = witnessZ0 θ k u := by
        dsimp [vanillaPreactivations, witnessZ0]
        change ∑ i : Fin 1, (θ 0).W k i * vanillaActivations witnessSetting.model θ (witnessX u) 0 i +
          (θ 0).b k = _
        rw [Fin.sum_univ_one, witness_activations_0]
      rw [hpre]
      linarith [(hp.hz0_bd k u).1]
    have hz_θp : ∀ (u : Fin 2) (k : Fin 2),
        0 < vanillaPreactivations witnessSetting.model θp (witnessX u) 0 k := by
      intro u k
      have hpre : vanillaPreactivations witnessSetting.model θp (witnessX u) 0 k = witnessZ0 θp k u := by
        dsimp [vanillaPreactivations, witnessZ0]
        change ∑ i : Fin 1, (θp 0).W k i * vanillaActivations witnessSetting.model θp (witnessX u) 0 i +
          (θp 0).b k = _
        rw [Fin.sum_univ_one, witness_activations_0]
      rw [hpre]
      dsimp [witnessZ0]
      rw [(hproj0 k).1, (hproj0 k).2]
      have hw0 := abs_le.mp (hp.hw0_abs 0)
      have hw1 := abs_le.mp (hp.hw0_abs 1)
      have hb0 := hp.hb0_bd 0
      have hb1 := hp.hb0_bd 1
      have hx_bd : 1 ≤ witnessX u 0 ∧ witnessX u 0 ≤ 10001 / 10000 := by
        fin_cases u <;> dsimp [witnessX] <;> norm_num
      nlinarith
    have hX_bd : ∀ u : Fin 2,
        ‖(WithLp.toLp 2 (witnessSetting.data.X u) : EuclideanSpace ℝ (Fin 1))‖ ≤ (2 : ℝ) := by
      intro u
      rw [← Real.sqrt_sq (norm_nonneg _), witnessEuclid_norm_sq, Fin.sum_univ_one]
      rw [Real.sqrt_le_iff]
      refine ⟨by norm_num, ?_⟩
      fin_cases u <;> dsimp [witnessSetting, witnessData, witnessX] <;> norm_num
    have hlip := vanillaLogitJacobianCol_lipschitz_depth1_active_relu witnessSetting rfl rfl
      (by norm_num : (0 : ℝ) ≤ 2) hX_bd θ θp hz_θ hz_θp j
    have hsqrt_le : Real.sqrt (1 + (2 : ℝ) ^ 2) ≤ 10 := by
      rw [Real.sqrt_le_iff]; norm_num
    have hsub_eq : vanillaParamsToEuclid θ - vanillaParamsToEuclid θp =
        Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid θ) := by
      rw [hθp_eu]; rfl
    calc ‖vanillaLogitJacobianCol witnessSetting θ j -
            (witnessU0.starProjection (vanillaLogitJacobianCol witnessSetting θ j) :
              VanillaParamSpace witnessSetting.model)‖
        ≤ ‖vanillaLogitJacobianCol witnessSetting θ j -
            vanillaLogitJacobianCol witnessSetting θp j‖ := hnear
      _ ≤ Real.sqrt (1 + (2 : ℝ) ^ 2) * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖ := hlip
      _ ≤ 10 * ‖Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid θ)‖ := by
          rw [hsub_eq]
          exact mul_le_mul_of_nonneg_right hsqrt_le (norm_nonneg _)
  · simp only [Fin.reduceEq, ↓reduceIte,
      Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top, sub_self, norm_zero]
    exact mul_nonneg (by norm_num) (norm_nonneg _)

lemma witness_subEoS_taylor_proof
    (θ : VanillaParams witnessSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let u_hol : EuclideanSpace ℝ (Fin (witnessSetting.model.widths 0)) :=
      EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12)
    let a := vanillaCCAlloc witnessSetting witnessLayout 0 θ 0
    let err := vanillaErrTaylor witnessSetting (vanillaCCAlloc witnessSetting witnessLayout)
      (fun _ _ _ => u_hol)
      (vanillaCommPerp witnessSetting (witnessLayout.layer0CopyIdx witnessLayout_ℓ0)) 0 θ B₁ B₂ 0
    Real.sqrt (∑ j : Fin 2, ‖err j‖ ^ 2) ≤
      witnessSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        Real.sqrt (Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ)) *
        ((1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 12) +
          0 * witnessSetting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) ∧
    (1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 12) +
      0 * witnessSetting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2 ≤
      (1 / 2 : ℝ) * Real.sqrt (16 * (10 : ℝ) ^ 24) := by
  intro u_hol a err
  have hbd := witness_comm_perp_bounds θ B₁ B₂ hsub hact
  dsimp only at hbd
  set p := vanillaCommPerp witnessSetting (witnessLayout.layer0CopyIdx witnessLayout_ℓ0) 0 θ B₁ B₂ 0
  have ha_sum := vanillaCCAlloc_sum_eq_one witnessSetting (by decide) witnessLayout 0 θ 0
  have ha_sum' : a 0 + a 1 = 1 := by rwa [Fin.sum_univ_two] at ha_sum
  have hτ_eq : Paper.Ch1.cancellationTension a = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 := by
    dsimp [Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
    rw [Fin.sum_univ_two]
    linarith [show a 0 ^ 2 + a 1 ^ 2 = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 by
      rw [show a 1 = 1 - a 0 by linarith]; ring]
  have hsqrt_E0 : Real.sqrt (16 * (10 : ℝ) ^ 24) = 4 * (10 : ℝ) ^ 12 := by
    have hsq : (4 * (10 : ℝ) ^ 12) ^ 2 = 16 * (10 : ℝ) ^ 24 := by ring
    rw [← hsq, Real.sqrt_sq (by positivity)]
  refine ⟨?_, by rw [hsqrt_E0]; norm_num⟩
  have hcoord_eq := witness_errTaylor_k2_coord witnessSetting
    (vanillaCCAlloc witnessSetting witnessLayout)
    (fun _ _ _ => u_hol)
    (vanillaCommPerp witnessSetting (witnessLayout.layer0CopyIdx witnessLayout_ℓ0))
    θ B₁ B₂ 0 ha_sum'
  have hp_sym := witness_commPerp_k2_sum_zero witnessSetting
    (witnessLayout.layer0CopyIdx witnessLayout_ℓ0) θ B₁ B₂ 0
  have herr_sym : err 1 0 = -err 0 0 := by
    dsimp only [err]
    rw [hcoord_eq.1, hcoord_eq.2, hp_sym]
    ring
  have herr0_eq :
      err 0 0 = p 0 0 - witnessSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) := by
    dsimp only [err, p, Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
    rw [Fin.sum_univ_two, hcoord_eq.1]
    dsimp only [u_hol]
    rw [witness_single_coord_apply, ite_eq_left rfl]
  have hcg0_bd :
      (105 / 10 ^ 9 : ℝ) * witnessSetting.opt.η ^ 2 ≤
        witnessSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) ∧
      witnessSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) ≤
        (117 / 10 ^ 9 : ℝ) * witnessSetting.opt.η ^ 2 := by
    have hτ_lo : 1 / 2 ≤ Paper.Ch1.cancellationTension a := by
      rw [hτ_eq]; linarith [sq_nonneg (a 0 - 1 / 2)]
    have hτ_hi : Paper.Ch1.cancellationTension a ≤ 51 / 100 := by
      rw [hτ_eq]
      have : (a 0 - 1 / 2) ^ 2 ≤ (57 / 10 ^ 21 : ℝ) ^ 2 := by
        have := hbd.1; have := hbd.2.1; nlinarith
      linarith
    constructor <;> nlinarith [hbd.1, hbd.2.1, sq_nonneg witnessSetting.opt.η]
  have herr0_abs : |err 0 0| ≤ (25 / 10 ^ 9 : ℝ) * witnessSetting.opt.η ^ 2 := by
    rw [herr0_eq, abs_le]
    constructor <;> linarith [hbd.2.2.1, hbd.2.2.2, hcg0_bd.1, hcg0_bd.2]
  have herr_sq :
      ∑ j : Fin 2, ‖err j‖ ^ 2 ≤ 2 * ((25 / 10 ^ 9 : ℝ) * witnessSetting.opt.η ^ 2) ^ 2 := by
    rw [Fin.sum_univ_two, witnessEuclid_norm_sq, witnessEuclid_norm_sq]
    change (∑ i : Fin 1, (err 0).ofLp i ^ 2) + (∑ i : Fin 1, (err 1).ofLp i ^ 2) ≤ _
    rw [Fin.sum_univ_one, Fin.sum_univ_one, herr_sym]
    have hsq : err 0 0 ^ 2 ≤ ((25 / 10 ^ 9 : ℝ) * witnessSetting.opt.η ^ 2) ^ 2 := by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) herr0_abs 2
    linarith
  have hτ_diff : Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ) = 2 * (a 0 - 1 / 2) ^ 2 := by
    rw [hτ_eq]; norm_num
  have hdiff_nn : 0 ≤ Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ) := by
    rw [hτ_diff]; positivity
  have hrhs_sq :
      2 * ((25 / 10 ^ 9 : ℝ) * witnessSetting.opt.η ^ 2) ^ 2 ≤
        (witnessSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          Real.sqrt (Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ)) *
          ((1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 12) +
            0 * witnessSetting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2)) ^ 2 := by
    have hτ_lo : 1 / 2 ≤ Paper.Ch1.cancellationTension a := by
      rw [hτ_eq]; linarith [sq_nonneg (a 0 - 1 / 2)]
    rw [show ((1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 12) +
        0 * witnessSetting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) =
      2 * (10 : ℝ) ^ 12 by ring]
    rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt hdiff_nn, hτ_diff]
    have h1 : (54 / 10 ^ 21 : ℝ) ^ 2 ≤ (a 0 - 1 / 2) ^ 2 := by
      have := hbd.1; nlinarith
    have h2 : (1 / 4 : ℝ) ≤ (Paper.Ch1.cancellationTension a) ^ 2 := by nlinarith
    have h3 : (1 / 4 : ℝ) * (2 * (54 / 10 ^ 21 : ℝ) ^ 2) * (2 * (10 : ℝ) ^ 12) ^ 2 ≥
        2 * (25 / 10 ^ 9 : ℝ) ^ 2 := by norm_num
    have h4 : (2 * (25 / 10 ^ 9 : ℝ) ^ 2) * (witnessSetting.opt.η ^ 2) ^ 2 ≤
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) *
          (2 * (10 : ℝ) ^ 12) ^ 2 * (witnessSetting.opt.η ^ 2) ^ 2 := by
      have h5 : 2 * (25 / 10 ^ 9 : ℝ) ^ 2 ≤
          (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) * (2 * (10 : ℝ) ^ 12) ^ 2 := by
        nlinarith
      exact mul_le_mul_of_nonneg_right h5 (sq_nonneg _)
    linarith [show 2 * ((25 / 10 ^ 9 : ℝ) * witnessSetting.opt.η ^ 2) ^ 2 =
        (2 * (25 / 10 ^ 9 : ℝ) ^ 2) * (witnessSetting.opt.η ^ 2) ^ 2 by ring,
      show (witnessSetting.opt.η ^ 2) ^ 2 * Paper.Ch1.cancellationTension a ^ 2 *
          (2 * (a 0 - 1 / 2) ^ 2) * (2 * (10 : ℝ) ^ 12) ^ 2 =
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) *
          (2 * (10 : ℝ) ^ 12) ^ 2 * (witnessSetting.opt.η ^ 2) ^ 2 by ring]
  exact (Real.sqrt_le_sqrt herr_sq).trans ((Real.sqrt_le_sqrt hrhs_sq).trans_eq
    (Real.sqrt_sq (by
      have hτ_nn : 0 ≤ Paper.Ch1.cancellationTension a := by
        rw [hτ_eq]; linarith [sq_nonneg (a 0 - 1 / 2)]
      positivity)))

end
end
end Paper.CoherentFitting
