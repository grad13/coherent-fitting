module

public import Paper.Witnesses.ThreeClassNoisyReLU.BallBounds
public import Paper.Witnesses.ThreeClassNoisyReLU.Comm2
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.LipAndTaylor — Jacobian Lipschitz, Sub-EoS Taylor & Coarse Perturbation

Derives `witness2_hv_M_lip` (via `twoLayer_hv_M_lip`), initial orthogonal projection bound
`witness2_theta0_orthCompl_le`, `witness2_derivedStepGradCap_le_88`, `witness2_subEoS_taylor_proof`,
and `witness2_coarse_perturb_zero_on_ball`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness2_hv_M_lip
    (m : Fin 2) (θ : VanillaParams witness2Setting.model) (j : Fin 3)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000) :
    ‖vanillaLogitJacobianCol witness2Setting θ j -
        ((if m = 0 then witness2U0 else ⊤).starProjection
          (vanillaLogitJacobianCol witness2Setting θ j) :
          VanillaParamSpace witness2Setting.model)‖ ≤
      10 * ‖Paper.Math.DynamicEoS.orthComplProj
        (if m = 0 then witness2U0 else ⊤) (vanillaParamsToEuclid θ)‖ := by
  have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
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
  have hX_bd : ∀ u : Fin 4,
      ‖(WithLp.toLp 2 (witness2Setting.data.X u) : EuclideanSpace ℝ (Fin 1))‖ ≤ (5 : ℝ) := by
    intro u
    rw [← Real.sqrt_sq (norm_nonneg _), witnessEuclid_norm_sq, Fin.sum_univ_one, Real.sqrt_le_iff]
    refine ⟨by norm_num, ?_⟩
    simpa only [sq_abs] using (pow_le_pow_left₀ (abs_nonneg _) (witness2X_abs_le_5 u) 2).trans_eq (by norm_num)
  have hsqrt_le : Real.sqrt (1 + (5 : ℝ) ^ 2) ≤ 10 := by
    rw [Real.sqrt_le_iff]; norm_num
  exact twoLayer_hv_M_lip witness2Setting rfl rfl rfl (by norm_num : (0 : ℝ) ≤ 5) hX_bd hsqrt_le m θ j hz_θ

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
  have hq_mem : vanillaParamsToEuclid qParams ∈ witness2U0 :=
    ⟨fun c => by fin_cases c; rfl, rfl, fun c => by fin_cases c <;> rfl⟩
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
  have hR_par_sq : R_par ^ 2 ≤ (5 + 1 / 2000 : ℝ) ^ 2 :=
    pow_le_pow_left₀ hR_par_nn (by dsimp [R_par]; linarith) 2
  have hfwd0 : vanillaFwdSqBound R_par 5 0 = 25 := by dsimp [vanillaFwdSqBound]; norm_num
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

lemma witness2_subEoS_taylor_proof
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3) :
    let u_hol : EuclideanSpace ℝ (Fin (witness2Setting.model.widths 0)) :=
      EuclideanSpace.single (0 : Fin 1) (-4 * (10 : ℝ) ^ 11)
    let a := vanillaCCAlloc witness2Setting witness2Layout 0 θ 0
    let err := vanillaErrTaylor witness2Setting (vanillaCCAlloc witness2Setting witness2Layout)
      (fun _ _ _ => u_hol)
      (vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0)) 0 θ B₁ B₂ 0
    Real.sqrt (∑ j : Fin 2, ‖err j‖ ^ 2) ≤
      witness2Setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        Real.sqrt (Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ)) *
        ((1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 11) +
          0 * witness2Setting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) ∧
    (1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 11) +
      0 * witness2Setting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2 ≤
      (1 / 2 : ℝ) * Real.sqrt (16 * (10 : ℝ) ^ 22) := by
  intro u_hol a err
  have hbd := witness2_comm_perp_bounds θ B₁ B₂ hsub hact
  dsimp only at hbd
  set p := vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) 0 θ B₁ B₂ 0
  have ha_sum := vanillaCCAlloc_sum_eq_one witness2Setting (by decide) witness2Layout 0 θ 0
  have ha_sum' : a 0 + a 1 = 1 := by rwa [Fin.sum_univ_two] at ha_sum
  have hτ_eq : Paper.Ch1.cancellationTension a = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 := by
    dsimp [Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
    rw [Fin.sum_univ_two]
    linarith [show a 0 ^ 2 + a 1 ^ 2 = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 by
      rw [show a 1 = 1 - a 0 by linarith]; ring]
  have hsqrt_E0 : Real.sqrt (16 * (10 : ℝ) ^ 22) = 4 * (10 : ℝ) ^ 11 := by
    rw [← show (4 * (10 : ℝ) ^ 11) ^ 2 = 16 * (10 : ℝ) ^ 22 by ring, Real.sqrt_sq (by positivity)]
  refine ⟨?_, by rw [hsqrt_E0]; norm_num⟩
  have hcoord_eq := witness_errTaylor_k2_coord witness2Setting
    (vanillaCCAlloc witness2Setting witness2Layout)
    (fun _ _ _ => u_hol)
    (vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0))
    θ B₁ B₂ 0 ha_sum'
  have hp_sym := witness_commPerp_k2_sum_zero witness2Setting
    (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) θ B₁ B₂ 0
  have herr_sym : err 1 0 = -err 0 0 := by
    dsimp only [err]; rw [hcoord_eq.1, hcoord_eq.2, hp_sym]; ring
  have herr0_eq :
      err 0 0 = p 0 0 + witness2Setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 11) := by
    dsimp only [err, p, Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
    rw [Fin.sum_univ_two, hcoord_eq.1]
    dsimp only [u_hol]
    simp only [witness_single_coord_apply, ↓reduceIte]; ring
  have hcg0_bd :
      (414 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2 ≤
        witness2Setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 11) ∧
      witness2Setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 11) ≤
        (419 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2 := by
    have hτ_lo : 1 / 2 ≤ Paper.Ch1.cancellationTension a := by
      rw [hτ_eq]; linarith [sq_nonneg (a 0 - 1 / 2)]
    have hτ_hi : Paper.Ch1.cancellationTension a ≤ 501 / 1000 := by
      rw [hτ_eq]
      have : (a 0 - 1 / 2) ^ 2 ≤ (209 / 10 ^ 17 : ℝ) ^ 2 := by have := hbd.1; have := hbd.2.1; nlinarith
      linarith
    constructor <;> nlinarith [hbd.1, hbd.2.1, sq_nonneg witness2Setting.opt.η]
  have herr0_abs : |err 0 0| ≤ (45 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2 := by
    rw [herr0_eq, abs_le]
    constructor <;> linarith [hbd.2.2.1, hbd.2.2.2, hcg0_bd.1, hcg0_bd.2]
  have herr_sq :
      ∑ j : Fin 2, ‖err j‖ ^ 2 ≤ 2 * ((45 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2) ^ 2 := by
    rw [Fin.sum_univ_two, witnessEuclid_norm_sq, witnessEuclid_norm_sq]
    change (∑ i : Fin 1, (err 0).ofLp i ^ 2) + (∑ i : Fin 1, (err 1).ofLp i ^ 2) ≤ _
    rw [Fin.sum_univ_one, Fin.sum_univ_one, herr_sym]
    have hsq : err 0 0 ^ 2 ≤ ((45 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2) ^ 2 := by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) herr0_abs 2
    linarith
  have hτ_diff : Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ) = 2 * (a 0 - 1 / 2) ^ 2 := by
    rw [hτ_eq]; norm_num
  have hdiff_nn : 0 ≤ Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ) := by
    rw [hτ_diff]; positivity
  have hrhs_sq :
      2 * ((45 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2) ^ 2 ≤
        (witness2Setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          Real.sqrt (Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ)) *
          ((1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 11) +
            0 * witness2Setting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2)) ^ 2 := by
    have hτ_lo : 1 / 2 ≤ Paper.Ch1.cancellationTension a := by
      rw [hτ_eq]; linarith [sq_nonneg (a 0 - 1 / 2)]
    rw [show ((1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 11) +
        0 * witness2Setting.opt.η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) =
      2 * (10 : ℝ) ^ 11 by ring]
    rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt hdiff_nn, hτ_diff]
    have h1 : (207 / 10 ^ 17 : ℝ) ^ 2 ≤ (a 0 - 1 / 2) ^ 2 := by have := hbd.1; nlinarith
    have h2 : (1 / 4 : ℝ) ≤ (Paper.Ch1.cancellationTension a) ^ 2 := by nlinarith
    have h3 : (1 / 4 : ℝ) * (2 * (207 / 10 ^ 17 : ℝ) ^ 2) * (2 * (10 : ℝ) ^ 11) ^ 2 ≥
        2 * (45 / 10 ^ 6 : ℝ) ^ 2 := by norm_num
    have h5 : 2 * (45 / 10 ^ 6 : ℝ) ^ 2 ≤
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) * (2 * (10 : ℝ) ^ 11) ^ 2 := by
      nlinarith
    have h4 := mul_le_mul_of_nonneg_right h5 (sq_nonneg (witness2Setting.opt.η ^ 2))
    linarith [show 2 * ((45 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2) ^ 2 =
        2 * (45 / 10 ^ 6 : ℝ) ^ 2 * (witness2Setting.opt.η ^ 2) ^ 2 by ring,
      show (witness2Setting.opt.η ^ 2) ^ 2 * Paper.Ch1.cancellationTension a ^ 2 *
          (2 * (a 0 - 1 / 2) ^ 2) * (2 * (10 : ℝ) ^ 11) ^ 2 =
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) *
          (2 * (10 : ℝ) ^ 11) ^ 2 * (witness2Setting.opt.η ^ 2) ^ 2 by ring]
  exact (Real.sqrt_le_sqrt herr_sq).trans ((Real.sqrt_le_sqrt hrhs_sq).trans_eq
    (Real.sqrt_sq (by
      have hτ_nn : 0 ≤ Paper.Ch1.cancellationTension a := by
        rw [hτ_eq]; linarith [sq_nonneg (a 0 - 1 / 2)]
      positivity)))

/-- On the `1/1000`-ball around `witness2Theta0`, the nonlinear symmetric-split coarse-logit
perturbation vanishes identically across all 4 dataset samples by the ReLU kink-slab theorem. -/
lemma witness2_coarse_perturb_zero_on_ball
    (ϑ : VanillaParams witness2Setting.model)
    (hball : ‖vanillaParamsToEuclid ϑ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000)
    (u : Fin 4) :
    symmetricSplitCoarsePerturb .relu
      (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
      (EuclideanSpace.single (0 : Fin 3) (1 : ℝ))
      (EuclideanSpace.single (0 : Fin 3) (1 / 2000 : ℝ))
      (EuclideanSpace.single (1 : Fin 3) (1 : ℝ))
      (vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ)
      (vanillaDatasetInputEuclid witness2Setting u) = 0 := by
  have hp := witness2_ball_bounds ϑ hball
  have horth :
      inner ℝ (EuclideanSpace.single (0 : Fin 3) (1 : ℝ))
        (EuclideanSpace.single (1 : Fin 3) (1 : ℝ)) = 0 := by
    rw [witness_inner_single_right, witness_single_coord_apply]; norm_num
  have hbound :=
    (Paper.Math.Splitting.Multistage.relu_symmetric_split_coarse_interference_bound
      (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
      (vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ)
      (vanillaDatasetInputEuclid witness2Setting u)
      (EuclideanSpace.single (0 : Fin 3) (1 : ℝ))
      (EuclideanSpace.single (0 : Fin 3) (1 / 2000 : ℝ))
      (EuclideanSpace.single (1 : Fin 3) (1 : ℝ))
      horth).1
  have hΔw_coord : |(vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ) 0| ≤ 1 / 500 := by
    change |(1 / 2 : ℝ) * ((ϑ 0).W 0 0 - (ϑ 0).W 1 0)| ≤ 1 / 500
    rw [abs_mul, abs_of_pos (by norm_num)]
    have h01 := add_le_add (hp.hw0_abs 0) (hp.hw0_abs 1)
    linarith [abs_sub ((ϑ 0).W 0 0) ((ϑ 0).W 1 0)]
  have hinner_dw :
      |inner ℝ (vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ)
        (vanillaDatasetInputEuclid witness2Setting u)| ≤ 1 / 100 := by
    rw [PiLp.inner_apply]; erw [Fin.sum_univ_one]
    simp only [RCLike.inner_apply, conj_trivial]
    change |witness2X u 0 * (vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ) 0| ≤ 1 / 100
    rw [abs_mul]
    calc |witness2X u 0| * |(vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ) 0|
        ≤ 5 * (1 / 500) := mul_le_mul (witness2X_abs_le_5 u) hΔw_coord (abs_nonneg _) (by norm_num)
      _ = 1 / 100 := by norm_num
  have hinner_wbar :
      (21 / 5 : ℝ) ≤
        |inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (vanillaDatasetInputEuclid witness2Setting u)| := by
    rw [real_inner_comm, witness_inner_single_right]
    change (21 / 5 : ℝ) ≤ |witness2X u 0|
    exact (witness2X_bounds u).1.trans (le_abs_self _)
  dsimp only [symmetricSplitCoarsePerturb, VanillaActivation.eval]
  exact hbound (hinner_dw.trans (by linarith))

end
end
end Paper.CoherentFitting
