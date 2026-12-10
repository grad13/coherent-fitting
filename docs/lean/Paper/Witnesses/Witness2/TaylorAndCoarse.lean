module

public import Paper.Witnesses.Witness2.SetupAndBall
public import Paper.Witnesses.Witness2.LayoutAndComm1
public import Paper.Witnesses.Witness2.Comm2
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.TaylorAndCoarse — Witness 2 Sub-EoS Taylor Error & Coarse-Perturbation Vanishing
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false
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
    have hsq : (4 * (10 : ℝ) ^ 11) ^ 2 = 16 * (10 : ℝ) ^ 22 := by ring
    rw [← hsq, Real.sqrt_sq (by positivity)]
  refine ⟨?_, by rw [hsqrt_E0]; norm_num⟩
  have hcoord_eq := witness_errTaylor_k2_coord witness2Setting
    (vanillaCCAlloc witness2Setting witness2Layout)
    (fun _ _ _ => u_hol)
    (vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0))
    θ B₁ B₂ 0 ha_sum'
  have hp_sym := witness_commPerp_k2_sum_zero witness2Setting
    (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) θ B₁ B₂ 0
  have herr_sym : err 1 0 = -err 0 0 := by
    dsimp only [err]
    rw [hcoord_eq.1, hcoord_eq.2, hp_sym]
    ring
  have herr0_eq :
      err 0 0 = p 0 0 + witness2Setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 11) := by
    dsimp only [err, p, Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
    rw [Fin.sum_univ_two, hcoord_eq.1]
    dsimp only [u_hol]
    simp only [witness_single_coord_apply, ↓reduceIte]
    ring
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
      have : (a 0 - 1 / 2) ^ 2 ≤ (209 / 10 ^ 17 : ℝ) ^ 2 := by
        have := hbd.1; have := hbd.2.1; nlinarith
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
    have h1 : (207 / 10 ^ 17 : ℝ) ^ 2 ≤ (a 0 - 1 / 2) ^ 2 := by
      have := hbd.1; nlinarith
    have h2 : (1 / 4 : ℝ) ≤ (Paper.Ch1.cancellationTension a) ^ 2 := by nlinarith
    have h3 : (1 / 4 : ℝ) * (2 * (207 / 10 ^ 17 : ℝ) ^ 2) * (2 * (10 : ℝ) ^ 11) ^ 2 ≥
        2 * (45 / 10 ^ 6 : ℝ) ^ 2 := by norm_num
    have h4 : (2 * (45 / 10 ^ 6 : ℝ) ^ 2) * (witness2Setting.opt.η ^ 2) ^ 2 ≤
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) *
          (2 * (10 : ℝ) ^ 11) ^ 2 * (witness2Setting.opt.η ^ 2) ^ 2 := by
      have h5 : 2 * (45 / 10 ^ 6 : ℝ) ^ 2 ≤
          (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) * (2 * (10 : ℝ) ^ 11) ^ 2 := by
        nlinarith
      exact mul_le_mul_of_nonneg_right h5 (sq_nonneg _)
    linarith [show 2 * ((45 / 10 ^ 6 : ℝ) * witness2Setting.opt.η ^ 2) ^ 2 =
        (2 * (45 / 10 ^ 6 : ℝ) ^ 2) * (witness2Setting.opt.η ^ 2) ^ 2 by ring,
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
    rw [witness_inner_single_right, witness_single_coord_apply]
    norm_num
  have hbound :=
    (Paper.Math.Splitting.Multistage.relu_symmetric_split_coarse_interference_bound
      (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
      (vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ)
      (vanillaDatasetInputEuclid witness2Setting u)
      (EuclideanSpace.single (0 : Fin 3) (1 : ℝ))
      (EuclideanSpace.single (0 : Fin 3) (1 / 2000 : ℝ))
      (EuclideanSpace.single (1 : Fin 3) (1 : ℝ))
      horth).1
  have hΔw_coord :
      |(vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ) 0| ≤ 1 / 500 := by
    change |(1 / 2 : ℝ) * ((ϑ 0).W 0 0 - (ϑ 0).W 1 0)| ≤ 1 / 500
    rw [abs_mul, abs_of_pos (by norm_num)]
    have h01 := add_le_add (hp.hw0_abs 0) (hp.hw0_abs 1)
    have hsub : |(ϑ 0).W 0 0 - (ϑ 0).W 1 0| ≤ |(ϑ 0).W 0 0| + |(ϑ 0).W 1 0| := abs_sub _ _
    linarith
  have hinner_dw :
      |inner ℝ (vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ)
        (vanillaDatasetInputEuclid witness2Setting u)| ≤ 1 / 100 := by
    rw [PiLp.inner_apply]
    erw [Fin.sum_univ_one]
    simp only [RCLike.inner_apply, conj_trivial]
    change |witness2X u 0 * (vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ) 0| ≤ 1 / 100
    rw [abs_mul]
    have hx := witness2X_abs_le_5 u
    calc |witness2X u 0| * |(vanillaFirstLayerPairHalfDiff witness2Setting 0 1 ϑ) 0|
        ≤ 5 * (1 / 500) := mul_le_mul hx hΔw_coord (abs_nonneg _) (by norm_num)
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
