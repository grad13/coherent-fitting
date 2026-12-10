module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassReLU.Setup
public import Paper.Witnesses.TwoClassReLU.BallBounds
public import Paper.Witnesses.TwoClassReLU.CommutatorSetup
public import Paper.Witnesses.TwoClassReLU.Commutator
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.LipAndTaylor — Cross-Hessian Lipschitz & Sub-EoS Taylor Bounds

Proves `witness_hv_M_lip` (via `twoLayer_hv_M_lip`) and `witness_subEoS_taylor_proof`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness_hv_M_lip
    (m : Fin 2) (θ : VanillaParams witnessSetting.model) (j : Fin 2)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10) :
    ‖vanillaLogitJacobianCol witnessSetting θ j -
        ((if m = 0 then witnessU0 else ⊤).starProjection
          (vanillaLogitJacobianCol witnessSetting θ j) :
          VanillaParamSpace witnessSetting.model)‖ ≤
      10 * ‖Paper.Math.DynamicEoS.orthComplProj
        (if m = 0 then witnessU0 else ⊤) (vanillaParamsToEuclid θ)‖ := by
  have hp := witness_ball_bounds θ (hball.trans (by norm_num))
  have hz_θ : ∀ (u k : Fin 2),
      0 < vanillaPreactivations witnessSetting.model θ (witnessSetting.data.X u) 0 k := by
    intro u k
    have hpre : vanillaPreactivations witnessSetting.model θ (witnessX u) 0 k = witnessZ0 θ k u := by
      dsimp [vanillaPreactivations, witnessZ0]
      change ∑ i : Fin 1, (θ 0).W k i * vanillaActivations witnessSetting.model θ (witnessX u) 0 i +
        (θ 0).b k = _
      rw [Fin.sum_univ_one, witness_activations_0]
    change 0 < vanillaPreactivations witnessSetting.model θ (witnessX u) 0 k
    rw [hpre]
    linarith [(hp.hz0_bd k u).1]
  have hX_bd : ∀ u : Fin 2,
      ‖(WithLp.toLp 2 (witnessSetting.data.X u) : EuclideanSpace ℝ (Fin 1))‖ ≤ (2 : ℝ) := by
    intro u
    rw [← Real.sqrt_sq (norm_nonneg _), witnessEuclid_norm_sq, Fin.sum_univ_one, Real.sqrt_le_iff]
    refine ⟨by norm_num, ?_⟩
    fin_cases u <;> dsimp [witnessSetting, witnessData, witnessX] <;> norm_num
  have hC_lip : Real.sqrt (1 + (2 : ℝ) ^ 2) ≤ 10 := by rw [Real.sqrt_le_iff]; norm_num
  exact twoLayer_hv_M_lip witnessSetting rfl rfl rfl (by norm_num : (0 : ℝ) ≤ 2) hX_bd hC_lip m θ j hz_θ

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
    (vanillaCCAlloc witnessSetting witnessLayout) (fun _ _ _ => u_hol)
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
