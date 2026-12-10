module

public import Paper.Witnesses.Witness2.InstanceData
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.A4Helpers — Witness 2 Standing Assumption (A4) Proof Helpers

Heavy point-local bounds (`witness2_theta0_euclid_norm_bounds`, `witness2_derivedStepGradCap_ge_3`,
`witness2_derivedNoisyStepLip_bounds`, `witness2_concreteCrossStageKappaRet_eq`) and extracted
field proofs for `witness2A4`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness2_concreteCrossStageKappaRet_eq :
    Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet witness2Setting.model.activation
      (witness2Arch.w_bar 0) (vanillaDatasetInputEuclid witness2Setting)
      (inner ℝ (witness2Arch.u_coarse 0) (witness2Arch.v₀ 0))
      (witness2Arch.r_split 0) 3 witness2Arch.R_x = 3 / 800 := by
  dsimp [witness2Arch, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
  have hc_uv :
      inner ℝ (EuclideanSpace.single (0 : Fin 3) (1 : ℝ))
        (EuclideanSpace.single (0 : Fin 3) (1 / 2000 : ℝ)) = (1 / 2000 : ℝ) := by
    rw [real_inner_comm, witness_inner_single_right, witness_single_coord_apply]
    norm_num
  have hfilt :
      Finset.univ.filter (fun u : Fin 4 =>
        |inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (vanillaDatasetInputEuclid witness2Setting u)| < 1 * 5) = Finset.univ := by
    ext u
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
    rw [real_inner_comm, witness_inner_single_right]
    change |witness2X u 0| < 1 * 5
    fin_cases u <;> dsimp [witness2X] <;> norm_num
  rw [hc_uv, hfilt, Finset.card_univ, Fintype.card_fin]
  norm_num

lemma witness2_theta0_euclid_norm_bounds :
    3 ≤ ‖vanillaParamsToEuclid witness2Theta0‖ ∧
    ‖vanillaParamsToEuclid witness2Theta0‖ ≤ 5 := by
  have hsq_ge : (3 : ℝ) ^ 2 ≤ ‖vanillaParamsToEuclid witness2Theta0‖ ^ 2 := by
    rw [witness2_euclid_norm_sq_eq]
    change (3 : ℝ) ^ 2 ≤
      ((3 / 10 ^ 9 : ℝ) ^ 2 + (1 / 10 ^ 9 : ℝ) ^ 2 + (3 / 10 : ℝ) ^ 2 + (3 / 10 : ℝ) ^ 2) +
      ((1 : ℝ) ^ 2 + (1 : ℝ) ^ 2 + (1 / 20 : ℝ) ^ 2 + (-(1 / 20) : ℝ) ^ 2 +
        (129 / 125 + 1 / (6 * 10 ^ 13) : ℝ) ^ 2 + (129 / 125 : ℝ) ^ 2 +
        (2 / 5 : ℝ) ^ 2 + (-3 : ℝ) ^ 2 + (-1637 / 625 : ℝ) ^ 2)
    norm_num
  have hsq_le : ‖vanillaParamsToEuclid witness2Theta0‖ ^ 2 ≤ (5 : ℝ) ^ 2 := by
    rw [witness2_euclid_norm_sq_eq]
    change
      ((3 / 10 ^ 9 : ℝ) ^ 2 + (1 / 10 ^ 9 : ℝ) ^ 2 + (3 / 10 : ℝ) ^ 2 + (3 / 10 : ℝ) ^ 2) +
      ((1 : ℝ) ^ 2 + (1 : ℝ) ^ 2 + (1 / 20 : ℝ) ^ 2 + (-(1 / 20) : ℝ) ^ 2 +
        (129 / 125 + 1 / (6 * 10 ^ 13) : ℝ) ^ 2 + (129 / 125 : ℝ) ^ 2 +
        (2 / 5 : ℝ) ^ 2 + (-3 : ℝ) ^ 2 + (-1637 / 625 : ℝ) ^ 2) ≤ (5 : ℝ) ^ 2
    norm_num
  exact ⟨le_of_sq_le_sq hsq_ge (norm_nonneg _), le_of_sq_le_sq hsq_le (by norm_num)⟩

lemma witness2_derivedStepGradCap_ge_3 :
    3 ≤ witness2Arch.derivedStepGradCap := by
  dsimp [VanillaStageArchitecture.derivedStepGradCap, witness2Arch, vanillaBallGradBound]
  dsimp [witness2Setting, witness2Model]
  rw [Fin.sum_univ_two]
  simp only [Fin.val_zero, Fin.val_one, Nat.sub_zero, Nat.sub_self]
  calc (3 : ℝ) = Real.sqrt ((3 : ℝ) ^ 2) := (Real.sqrt_sq (by norm_num)).symm
    _ ≤ Real.sqrt _ := by
        refine Real.sqrt_le_sqrt ?_
        set R_par : ℝ := ‖vanillaParamsToEuclid witness2Theta0‖ + (1 / 2000 : ℝ)
        have hR_par_ge : 3 ≤ R_par := by
          dsimp [R_par]; linarith [witness2_theta0_euclid_norm_bounds.1]
        have hR_par_sq : (9 : ℝ) ≤ R_par ^ 2 := by nlinarith
        have hfwd0 : vanillaFwdSqBound R_par 5 0 = 25 := by
          dsimp [vanillaFwdSqBound]; norm_num
        have hbwd0 : vanillaBwdSqBound R_par 0 = 2 := rfl
        have hbwd1 : vanillaBwdSqBound R_par 1 = 2 * R_par ^ 2 := by
          dsimp [vanillaBwdSqBound]; ring
        have hfwd1_nn : 0 ≤ vanillaFwdSqBound R_par 5 1 := vanillaFwdSqBound_nonneg R_par 5 1
        rw [hfwd0, hbwd0, hbwd1]
        nlinarith

lemma witness2_derivedNoisyStepLip_bounds :
    5 ≤ witness2Arch.derivedNoisyStepLip ∧ witness2Arch.derivedNoisyStepLip ≤ 15000 := by
  have hcap_ge : 3 ≤ witness2Arch.derivedStepGradCap := witness2_derivedStepGradCap_ge_3
  have hcap_le : witness2Arch.derivedStepGradCap ≤ 88 := witness2_derivedStepGradCap_le_88
  have hcap_nn : 0 ≤ witness2Arch.derivedStepGradCap := witness2Arch.derivedStepGradCap_nn
  have hθ0_le : ‖vanillaParamsToEuclid witness2Theta0‖ ≤ 5 :=
    witness2_theta0_euclid_norm_bounds.2
  have hθref : witness2Arch.θ_ref = witness2Theta0 := rfl
  have hRhor : witness2Arch.R_horizon = 1 / 2000 := rfl
  have hRx : witness2Arch.R_x = 5 := rfl
  dsimp only [VanillaStageArchitecture.derivedNoisyStepLip]
  rw [hθref, hRhor, hRx]
  set R_step : ℝ :=
    ‖vanillaParamsToEuclid witness2Theta0‖ + (1 / 2000 : ℝ) +
      witness2Setting.opt.η * witness2Arch.derivedStepGradCap
  have hR_step_nn : 0 ≤ R_step := by
    have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    dsimp [R_step]
    positivity
  have hR_step_le : R_step ≤ 5 + 1 / 1000 := by
    dsimp [R_step]
    linarith
  have hlip_eq :
      vanillaLogitLipBound witness2Setting.model R_step 5 =
        R_step * Real.sqrt (25 + 1) + Real.sqrt (vanillaFwdSqBound R_step 5 1 + 1) := by
    dsimp [vanillaLogitLipBound, witness2Setting, witness2Model, vanillaActLipCoeff,
      vanillaFwdSqBound]
    norm_num
  have hfwd1_le : vanillaFwdSqBound R_step 5 1 ≤ 1301 := by
    have hfwd0 : vanillaFwdSqBound R_step 5 0 = 25 := by dsimp [vanillaFwdSqBound]; norm_num
    have hR_sq : R_step ^ 2 ≤ (5 + 1 / 1000 : ℝ) ^ 2 :=
      pow_le_pow_left₀ hR_step_nn hR_step_le 2
    change 2 * R_step ^ 2 * vanillaFwdSqBound R_step 5 0 + 2 * R_step ^ 2 ≤ 1301
    rw [hfwd0]
    linarith
  have hfwd1_nn : 0 ≤ vanillaFwdSqBound R_step 5 1 := vanillaFwdSqBound_nonneg R_step 5 1
  have hlip_ge : 1 ≤ vanillaLogitLipBound witness2Setting.model R_step 5 := by
    rw [hlip_eq]
    have hrt26_nn : 0 ≤ Real.sqrt (25 + 1) := Real.sqrt_nonneg _
    have hrt1_ge : 1 ≤ Real.sqrt (vanillaFwdSqBound R_step 5 1 + 1) := by
      calc (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
        _ ≤ Real.sqrt (vanillaFwdSqBound R_step 5 1 + 1) :=
            Real.sqrt_le_sqrt (by linarith)
    nlinarith
  have hlip_le : vanillaLogitLipBound witness2Setting.model R_step 5 ≤ 68 := by
    rw [hlip_eq]
    have hrt26_le : Real.sqrt (25 + 1) ≤ 6 :=
      Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
    have hrt26_nn : 0 ≤ Real.sqrt (25 + 1) := Real.sqrt_nonneg _
    have hrt_fwd1_le : Real.sqrt (vanillaFwdSqBound R_step 5 1 + 1) ≤ 37 :=
      Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith⟩
    have hprod : R_step * Real.sqrt (25 + 1) ≤ (5 + 1 / 1000 : ℝ) * 6 :=
      mul_le_mul hR_step_le hrt26_le hrt26_nn (by norm_num)
    calc R_step * Real.sqrt (25 + 1) + Real.sqrt (vanillaFwdSqBound R_step 5 1 + 1)
        ≤ (5 + 1 / 1000 : ℝ) * 6 + 37 := add_le_add hprod hrt_fwd1_le
      _ ≤ 68 := by norm_num
  have hprod_ge : 5 ≤ 2 * vanillaLogitLipBound witness2Setting.model R_step 5 *
      witness2Arch.derivedStepGradCap := by
    have hmul : 1 * 3 ≤ vanillaLogitLipBound witness2Setting.model R_step 5 *
        witness2Arch.derivedStepGradCap :=
      mul_le_mul hlip_ge hcap_ge (by norm_num) (by linarith)
    nlinarith
  have hprod_le : 2 * vanillaLogitLipBound witness2Setting.model R_step 5 *
      witness2Arch.derivedStepGradCap ≤ 15000 := by
    have hmul : vanillaLogitLipBound witness2Setting.model R_step 5 *
        witness2Arch.derivedStepGradCap ≤ 68 * 88 :=
      mul_le_mul hlip_le hcap_le hcap_nn (by norm_num)
    linarith
  exact ⟨le_max_of_le_right hprod_ge, max_le (by norm_num) hprod_le⟩

lemma witness2_a4_ha_gain_lb
    (j : Fin witness2Arch.k_copy) (θ : VanillaParams witness2Setting.model)
    (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples)
    (hball : witness2Arch.InHorizonBall θ) :
    (1 / 100 : ℝ) ≤ witness2Arch.a_gain_loc j θ B := by
  dsimp [VanillaStageArchitecture.InHorizonBall, witness2Arch] at hball
  have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
  set uB := B 0
  let j2 : Fin 2 := ⟨j.val, j.isLt⟩
  have hd0_lb : 12 / 1000 ≤
      -(Matrix.mulVec (Matrix.transpose (θ 1).W)
        (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X uB))
          (witness2Y uB)) j2) := by
    have h := hp.hd0_neg_bd uB j2
    dsimp only at h
    by_cases hu3 : uB = 3
    · rw [hu3] at h ⊢
      simp only [↓reduceIte] at h
      rcases witness_fin2_cases j2 with hj | hj
      · rw [hj] at h ⊢; simp only [↓reduceIte] at h; linarith
      · rw [hj] at h ⊢; simp only [Fin.reduceEq, ↓reduceIte] at h; linarith
    · have hy : witness2Y uB = 0 := by dsimp [witness2Y]; simp [hu3]
      simp only [hu3, ↓reduceIte] at h
      rw [hy] at h ⊢
      rcases witness_fin2_cases j2 with hj | hj
      · rw [hj] at h ⊢; simp only [↓reduceIte] at h; linarith
      · rw [hj] at h ⊢; simp only [Fin.reduceEq, ↓reduceIte] at h; linarith
  have hx_lb : 21 / 5 ≤ witness2X uB 0 := (witness2X_bounds uB).1
  have hg0 : vanillaFirstLayerUnitGrad witness2Setting j2 B θ 0 =
      (Matrix.mulVec (Matrix.transpose (θ 1).W)
        (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X uB))
          (witness2Y uB)) j2) * witness2X uB 0 := by
    change (vanillaMiniBatchCEGrad witness2Setting B θ 0).W j2 0 = _
    rw [witness2_mb_0W B θ j2]
    exact ((hp.hg_eq uB).1 j2).1
  have hunit_eq :
      vanillaFirstLayerUnitGrad witness2Setting ⟨j.val, j.isLt⟩ B θ 0 =
        vanillaFirstLayerUnitGrad witness2Setting j2 B θ 0 := rfl
  dsimp [VanillaStageArchitecture.a_gain_loc, vanillaAGainLoc, witness2Arch]
  rw [witness_single_norm, abs_one, one_pow, div_one]
  erw [witness_inner_single_right]
  change (1 / 100 : ℝ) ≤ -(vanillaFirstLayerUnitGrad witness2Setting ⟨j.val, j.isLt⟩ B θ 0)
  rw [hunit_eq, hg0]
  have hmul : (12 / 1000 : ℝ) * (21 / 5) ≤
      (-(Matrix.mulVec (Matrix.transpose (θ 1).W)
        (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X uB))
          (witness2Y uB)) j2)) * witness2X uB 0 :=
    mul_le_mul hd0_lb hx_lb (by norm_num) (by linarith)
  linarith

lemma witness2_a4_hg_Δw_bd_loc
    (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples)
    (hact : witness2Arch.InStageActive s θ) :
    ‖witness2Arch.g_Δw_of s θ B‖ ≤ 3 := by
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      witness2Arch] at hact
    exact hact.1
  have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
  have hg0 := hp.hg_eq (B 0)
  have hd0_abs : ∀ j : Fin 2,
      |(Matrix.mulVec (Matrix.transpose (θ 1).W)
        (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
          (witness2Y (B 0)))) j| ≤ 1 / 5 := fun j =>
    (hp.δ0_abs (B 0) j).trans (by split_ifs <;> norm_num)
  have hx_le : |witness2X (B 0) 0| ≤ 5 := witness2X_abs_le_5 (B 0)
  have hcoord0 : ∀ j : Fin 2, |vanillaFirstLayerUnitGrad witness2Setting j B θ 0| ≤ 1 := fun j => by
    change |(vanillaMiniBatchCEGrad witness2Setting B θ 0).W j 0| ≤ 1
    rw [witness2_mb_0W B θ j, (hg0.1 j).1]
    exact (witness_abs_mul_le (hd0_abs j) hx_le (by norm_num)).trans (by norm_num)
  have hnorm :
      ‖(1 / 2 : ℝ) •
        (vanillaFirstLayerUnitGrad witness2Setting 0 B θ -
          vanillaFirstLayerUnitGrad witness2Setting 1 B θ)‖ =
        |(1 / 2 : ℝ) *
          (vanillaFirstLayerUnitGrad witness2Setting 0 B θ 0 -
            vanillaFirstLayerUnitGrad witness2Setting 1 B θ 0)| := by
    have hsq :
        ‖(1 / 2 : ℝ) •
          (vanillaFirstLayerUnitGrad witness2Setting 0 B θ -
            vanillaFirstLayerUnitGrad witness2Setting 1 B θ)‖ ^ 2 =
        ((1 / 2 : ℝ) *
          (vanillaFirstLayerUnitGrad witness2Setting 0 B θ 0 -
            vanillaFirstLayerUnitGrad witness2Setting 1 B θ 0)) ^ 2 := by
      rw [witnessEuclid_norm_sq]
      change ∑ i : Fin 1,
          ((1 / 2 : ℝ) •
            (vanillaFirstLayerUnitGrad witness2Setting 0 B θ -
              vanillaFirstLayerUnitGrad witness2Setting 1 B θ)).ofLp i ^ 2 = _
      rw [Fin.sum_univ_one]
      rfl
    have h2 := congrArg Real.sqrt hsq
    rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
    exact h2
  dsimp only [VanillaStageArchitecture.g_Δw_of, witness2Arch]
  rw [hnorm, abs_mul, abs_of_pos (by norm_num)]
  calc (1 / 2 : ℝ) * |vanillaFirstLayerUnitGrad witness2Setting 0 B θ 0 -
          vanillaFirstLayerUnitGrad witness2Setting 1 B θ 0|
      ≤ (1 / 2 : ℝ) * (|vanillaFirstLayerUnitGrad witness2Setting 0 B θ 0| +
          |vanillaFirstLayerUnitGrad witness2Setting 1 B θ 0|) :=
        mul_le_mul_of_nonneg_left (abs_sub _ _) (by norm_num)
    _ ≤ (1 / 2 : ℝ) * (1 + 1) := mul_le_mul_of_nonneg_left (add_le_add (hcoord0 0) (hcoord0 1)) (by norm_num)
    _ ≤ 3 := by norm_num

lemma witness2_a4_hdirichlet_frob
    (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (hact : witness2Arch.InStageActive s θ) :
    Paper.Ch4.weightedVecDirichlet
      (Matrix.of (fun i j : Fin 4 => if i = j then (0 : ℝ) else 1))
      (fun u : Fin 4 => (EuclideanSpace.single (0 : Fin 1)
        ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => u) θ) -
          witness2CleanMargin θ) / witness2Setting.opt.η) : EuclideanSpace ℝ (Fin 1))) ≤
      3 / 5 := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    witness2Arch] at hact
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := hact.1
  set g : Fin 4 → ℝ := fun u =>
    (witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => u) θ) -
      witness2CleanMargin θ) / witness2Setting.opt.η
  have hg_bd : ∀ u : Fin 4,
      (if u = 3 then (45 / 100 : ℝ) ≤ g u ∧ g u ≤ 90 / 100
       else (58 / 100 : ℝ) ≤ g u ∧ g u ≤ 80 / 100) := by
    intro u
    have hstep := witness2_step_margin_bounds θ (fun _ => u) hball
    have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    dsimp only at hstep
    dsimp only [g]
    split_ifs at hstep ⊢ with hu3
    · exact ⟨(le_div_iff₀ hη_pos).mpr (by linarith [hstep.1]),
        (div_le_iff₀ hη_pos).mpr (by linarith [hstep.2.1])⟩
    · exact ⟨(le_div_iff₀ hη_pos).mpr (by linarith [hstep.1]),
        (div_le_iff₀ hη_pos).mpr (by linarith [hstep.2.1])⟩
  have hdiff_sq : ∀ i j : Fin 4,
      ‖EuclideanSpace.single (0 : Fin 1) (g i) -
          EuclideanSpace.single (0 : Fin 1) (g j)‖ ^ 2 = (g i - g j) ^ 2 := by
    intro i j
    have hsub_single :
        EuclideanSpace.single (0 : Fin 1) (g i) - EuclideanSpace.single (0 : Fin 1) (g j) =
          EuclideanSpace.single (0 : Fin 1) (g i - g j) := by
      ext r
      have hr : r = (0 : Fin 1) := Subsingleton.elim r 0
      subst hr
      simp only [PiLp.sub_apply]
      rw [witness_single_apply_ofLp, witness_single_apply_ofLp, witness_single_apply_ofLp]
    rw [hsub_single, witness_single_norm, sq_abs]
  have hclean_pair : ∀ i j : Fin 4, i ≠ 3 → j ≠ 3 → (g i - g j) ^ 2 ≤ (22 / 100 : ℝ) ^ 2 := by
    intro i j hi hj
    have hgi := hg_bd i; have hgj := hg_bd j
    simp only [hi, hj, ↓reduceIte] at hgi hgj
    have habs : |g i - g j| ≤ 22 / 100 := by rw [abs_le]; constructor <;> linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hmix_pair : ∀ i : Fin 4, i ≠ 3 → (g i - g 3) ^ 2 ≤ (35 / 100 : ℝ) ^ 2 := by
    intro i hi
    have hgi := hg_bd i; have hg3 := hg_bd 3
    simp only [hi, ↓reduceIte] at hgi hg3
    have habs : |g i - g 3| ≤ 35 / 100 := by rw [abs_le]; constructor <;> linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  change Paper.Ch4.weightedVecDirichlet _
      (fun u : Fin 4 => (EuclideanSpace.single (0 : Fin 1) (g u) : EuclideanSpace ℝ (Fin 1))) ≤ _
  dsimp [Paper.Ch4.weightedVecDirichlet]
  rw [Fin.sum_univ_four]
  simp only [Fin.sum_univ_four, Fin.reduceEq, ↓reduceIte]
  simp only [hdiff_sq]
  have h01 := hclean_pair 0 1 (by decide) (by decide)
  have h02 := hclean_pair 0 2 (by decide) (by decide)
  have h12 := hclean_pair 1 2 (by decide) (by decide)
  have h03 := hmix_pair 0 (by decide)
  have h13 := hmix_pair 1 (by decide)
  have h23 := hmix_pair 2 (by decide)
  have hsym_sq : ∀ a b : ℝ, (a - b) ^ 2 = (b - a) ^ 2 := fun a b => by ring
  rw [hsym_sq (g 1) (g 0), hsym_sq (g 2) (g 0), hsym_sq (g 2) (g 1),
    hsym_sq (g 3) (g 0), hsym_sq (g 3) (g 1), hsym_sq (g 3) (g 2)]
  linarith

lemma witness2_a4_hm_dir_step_loc
    (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples)
    (hact : witness2Arch.InStageActive s θ)
    (_ : witness2Arch.stageMarginObs s θ < witness2Arch.γ₀) :
    witness2Arch.stageMarginObs s θ +
      witness2Setting.opt.η *
        inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          ((1 / (witness2Setting.opt.batchSize : ℝ)) •
            ∑ r : Fin witness2Setting.opt.batchSize,
              (EuclideanSpace.single (0 : Fin 1)
                ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => B r) θ) -
                  witness2CleanMargin θ) / witness2Setting.opt.η) : EuclideanSpace ℝ (Fin 1))) ≤
      witness2Arch.stageMarginObs s (vanillaCESGDStep witness2Setting B θ) := by
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      witness2Arch] at hact
    exact hact.1
  dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, witness2Arch]
  erw [witness2_subset_margin_clean θ, witness2_subset_margin_clean (vanillaCESGDStep witness2Setting B θ)]
  have hsimp_cur :=
    witness2_coarse_perturb_zero_on_ball θ (hball.trans (by norm_num))
  have hsimp_next :=
    witness2_coarse_perturb_zero_on_ball (vanillaCESGDStep witness2Setting B θ)
      (witness2_step_stays_in_larger_ball θ B hball)
  simp only [hsimp_cur, hsimp_next, Finset.sum_const_zero, zero_div, add_zero]
  change witness2CleanMargin θ +
      (1 / (4 * 10 ^ 9) : ℝ) *
        inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          ((1 / ((1 : ℕ) : ℝ)) •
            ∑ r : Fin 1,
              (EuclideanSpace.single (0 : Fin 1)
                ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => B r) θ) -
                    witness2CleanMargin θ) / (1 / (4 * 10 ^ 9))) : EuclideanSpace ℝ (Fin 1))) ≤
    witness2CleanMargin (vanillaCESGDStep witness2Setting B θ)
  rw [Fin.sum_univ_one]
  have hB_eq : (fun _ : Fin 1 => B 0) = B := by ext r; fin_cases r; rfl
  have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  rw [Nat.cast_one, div_one, one_smul, PiLp.inner_apply, Fin.sum_univ_one]
  rw [witness_single_apply_ofLp, witness_single_apply_ofLp]
  change witness2CleanMargin θ +
      witness2Setting.opt.η *
        (((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => B 0) θ) -
            witness2CleanMargin θ) / witness2Setting.opt.η) * 1) ≤
    witness2CleanMargin (vanillaCESGDStep witness2Setting B θ)
  rw [hB_eq, mul_one, mul_div_cancel₀ _ hη_pos.ne']
  linarith

lemma witness2_a4_hcoh_sig
    (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (hact : witness2Arch.InStageActive s θ)
    (_ : witness2Arch.stageMarginObs s θ < witness2Arch.γ₀) :
    (1 / 2 : ℝ) ≤
      inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
        (vecMean (uniformPoolProb witness2Setting.data.n_samples) (fun u =>
          (EuclideanSpace.single (0 : Fin 1)
            ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => u) θ) -
              witness2CleanMargin θ) / witness2Setting.opt.η) : EuclideanSpace ℝ (Fin 1)))) := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    witness2Arch] at hact
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := hact.1
  have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  have hg_lb : ∀ u : Fin 4,
      (if u = 3 then (45 / 100 : ℝ) else (58 / 100 : ℝ)) ≤
        (witness2CleanMargin (vanillaCESGDStep witness2Setting (fun _ => u) θ) -
          witness2CleanMargin θ) / witness2Setting.opt.η := by
    intro u
    have hstep := witness2_step_margin_bounds θ (fun _ => u) hball
    dsimp only at hstep
    split_ifs at hstep ⊢ <;> exact (le_div_iff₀ hη_pos).mpr (by linarith [hstep.1])
  dsimp only [Paper.Vanilla.vecMean, uniformPoolProb]
  rw [Fin.sum_univ_four, PiLp.inner_apply, Fin.sum_univ_one]
  simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
  rw [witness_single_apply_ofLp, witness_single_apply_ofLp, witness_single_apply_ofLp,
    witness_single_apply_ofLp, witness_single_apply_ofLp]
  change (1 / 2 : ℝ) ≤
    ((↑4)⁻¹ *
        ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun x => 0) θ) -
            witness2CleanMargin θ) / (1 / (4 * 10 ^ 9))) +
      (↑4)⁻¹ *
        ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun x => 1) θ) -
            witness2CleanMargin θ) / (1 / (4 * 10 ^ 9))) +
      (↑4)⁻¹ *
        ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun x => 2) θ) -
            witness2CleanMargin θ) / (1 / (4 * 10 ^ 9))) +
      (↑4)⁻¹ *
        ((witness2CleanMargin (vanillaCESGDStep witness2Setting (fun x => 3) θ) -
            witness2CleanMargin θ) / (1 / (4 * 10 ^ 9)))) * 1
  have h0 := hg_lb 0; have h1 := hg_lb 1; have h2 := hg_lb 2; have h3 := hg_lb 3
  dsimp only [witness2Setting, witness2Opt] at h0 h1 h2 h3
  simp only [Fin.reduceEq, ↓reduceIte] at h0 h1 h2 h3
  linarith only [h0, h1, h2, h3]

lemma witness2_a4_hs_surv_loc
    (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples)
    (hact : witness2Arch.InStageActive s θ) :
    (1 - witness2Setting.opt.η * (1 : ℝ)) * witness2A3.s_pos_of s θ ≤
      witness2A3.s_pos_of s (vanillaCESGDStep witness2Setting B θ) := by
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000 := by
    dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
      witness2Arch] at hact
    exact hact.1
  dsimp only [witness2A3]
  have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
  have hg := hp.hg_eq (B 0)
  have hz := hp.hz0_bd 0 (B 0)
  have hw := abs_le.mp (hp.hw1_bd 0 0)
  have hw_val : (witness2Theta0 1).W 0 0 = 1 := rfl
  rw [hw_val] at hw
  have hdout_le1 :
      vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
        (witness2Y (B 0)) 0 ≤ 1 :=
    (abs_le.mp (vanillaCELogitGrad_abs_le_one _ _ 0)).2
  have hstep :
      (vanillaCESGDStep witness2Setting B θ 1).W 0 0 =
        (θ 1).W 0 0 -
          witness2Setting.opt.η *
            (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
              (witness2Y (B 0)) 0 * witness2Z0 θ 0 (B 0)) := by
    change (θ 1).W 0 0 - witness2Setting.opt.η *
      (vanillaMiniBatchCEGrad witness2Setting B θ 1).W 0 0 = _
    rw [witness2_mb_1W B θ 0 0, hg.2.1 0 0]
  have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  rw [hstep]
  have hprod_le :
      vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
        (witness2Y (B 0)) 0 * witness2Z0 θ 0 (B 0) ≤ (θ 1).W 0 0 := by
    nlinarith [hz.1, hz.2, hw.1, hdout_le1]
  have hmul :
      witness2Setting.opt.η *
        (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
          (witness2Y (B 0)) 0 * witness2Z0 θ 0 (B 0)) ≤
        witness2Setting.opt.η * (θ 1).W 0 0 :=
    mul_le_mul_of_nonneg_left hprod_le hη_nn
  linarith

lemma witness2_a4_hTwarm_ball_budget :
    let T_warm_max : ℕ :=
      Paper.Ch1.warmupHorizon (witness2Arch.r_loc witness2Theta0)
        witness2A3.r_act witness2Setting.opt.η
        (1 / 100) ‖witness2Arch.b_coh‖ 0 witness2A3.γ_target
    ‖vanillaParamsToEuclid witness2Theta0 - vanillaParamsToEuclid witness2Arch.θ_ref‖ +
      (T_warm_max : ℝ) * (witness2Setting.opt.η * witness2Arch.derivedStepGradCap) ≤
      witness2Arch.R_horizon := by
  have hcap : witness2Arch.derivedStepGradCap ≤ 88 := witness2_derivedStepGradCap_le_88
  have hnorm : ‖witness2Arch.b_coh‖ = 1 := by
    dsimp [witness2Arch]; rw [witness_single_norm, abs_one]
  have hθref : witness2Arch.θ_ref = witness2Theta0 := rfl
  have hRhor : witness2Arch.R_horizon = 1 / 2000 := rfl
  dsimp only
  rw [hnorm, hθref, sub_self, norm_zero, hRhor]
  have hr0 : witness2Arch.r_loc witness2Theta0 ≤ 32 / 10 ^ 10 := witness2_theta0_r_loc_le
  have hTw_le :
      Paper.Ch1.warmupHorizon (witness2Arch.r_loc witness2Theta0)
        witness2A3.r_act witness2Setting.opt.η
        (1 / 100) 1 0 witness2A3.γ_target ≤ 2561 := by
    dsimp [Paper.Ch1.warmupHorizon, witness2A3]
    refine max_le (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1)
      (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1)
    · have hpos : (0 : ℝ) < witness2Setting.opt.η * ((1 / 100 : ℝ) * 1 - 0) := by
        dsimp [witness2Setting, witness2Opt]; norm_num
      calc (1 / 10 ^ 9 + witness2Arch.r_loc witness2Theta0) /
            (witness2Setting.opt.η * ((1 / 100 : ℝ) * 1 - 0))
          ≤ (1 / 10 ^ 9 + 32 / 10 ^ 10) /
            (witness2Setting.opt.η * ((1 / 100 : ℝ) * 1 - 0)) :=
            div_le_div_of_nonneg_right (by linarith) hpos.le
        _ ≤ (2560 : ℝ) := by dsimp [witness2Setting, witness2Opt]; norm_num
    · have hpos : (0 : ℝ) < witness2Setting.opt.η * ((1 / 2 : ℝ) * (1 / 100) * 1 - 0) := by
        dsimp [witness2Setting, witness2Opt]; norm_num
      calc witness2Arch.r_loc witness2Theta0 /
            (witness2Setting.opt.η * ((1 / 2 : ℝ) * (1 / 100) * 1 - 0))
          ≤ (32 / 10 ^ 10) /
            (witness2Setting.opt.η * ((1 / 2 : ℝ) * (1 / 100) * 1 - 0)) :=
            div_le_div_of_nonneg_right hr0 hpos.le
        _ ≤ (2560 : ℝ) := by dsimp [witness2Setting, witness2Opt]; norm_num
  have hTw_real :
      (Paper.Ch1.warmupHorizon (witness2Arch.r_loc witness2Theta0)
        witness2A3.r_act witness2Setting.opt.η
        (1 / 100) 1 0 witness2A3.γ_target : ℝ) ≤ 2561 := by
    exact_mod_cast hTw_le
  have hcap_nn : 0 ≤ witness2Arch.derivedStepGradCap := witness2Arch.derivedStepGradCap_nn
  have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  calc (0 : ℝ) +
        (Paper.Ch1.warmupHorizon (witness2Arch.r_loc witness2Theta0)
          witness2A3.r_act witness2Setting.opt.η
          (1 / 100) 1 0 witness2A3.γ_target : ℝ) *
          (witness2Setting.opt.η * witness2Arch.derivedStepGradCap)
      ≤ 0 + 2561 * (witness2Setting.opt.η * 88) := by
        gcongr
    _ ≤ (1 / 2000 : ℝ) := by
        dsimp [witness2Setting, witness2Opt]; norm_num

lemma witness2_canonicalCumSteps_ge_1 :
    1 ≤ canonicalCumSteps witness2Arch witness2Theta0
      (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 := by
  dsimp only [canonicalCumSteps, Paper.Math.Splitting.Multistage.discreteStageStepCount]
  rw [dite_eq_left (by decide : 0 < 1)]
  exact Nat.le_add_left_of_le (le_max_of_le_left (le_max_left _ _))

lemma witness2_canonicalCumSteps_le :
    canonicalCumSteps witness2Arch witness2Theta0
      (fun _ => 1) (fun _ => 1 / 2) (fun _ => 0) (1 / 4) 1 ≤ 200 := by
  dsimp only [canonicalCumSteps]
  rw [dite_eq_left (by decide : 0 < 1), Nat.zero_add]
  refine max_le ?_ ?_
  · dsimp only [Paper.Math.Splitting.Multistage.discreteStageStepCount]
    rw [Nat.cast_zero, zero_mul, sub_zero]
    refine max_le (by norm_num) (Nat.ceil_le.mpr ?_)
    have hγ : witness2Arch.γ₀ = 4 + 1 / 10 ^ 10 := rfl
    rw [hγ]
    dsimp [witness2Setting, witness2Opt]
    have hm0 : 4 ≤ witness2Arch.stageMarginObs ⟨0, by decide⟩ witness2Theta0 :=
      witness2_stageMarginObs0_ge
    have hnum : (4 + 1 / 10 ^ 10 : ℝ) -
        witness2Arch.stageMarginObs ⟨0, by decide⟩ witness2Theta0 ≤ 1 / 10 ^ 10 := by
      linarith
    have hden_pos : (0 : ℝ) < (1 / (4 * 10 ^ 9 : ℝ)) * ((1 / 2 : ℝ) / 4) := by norm_num
    calc ((4 + 1 / 10 ^ 10 : ℝ) -
            witness2Arch.stageMarginObs ⟨0, by decide⟩ witness2Theta0) /
          ((1 / (4 * 10 ^ 9 : ℝ)) * ((1 / 2 : ℝ) / 4))
        ≤ (1 / 10 ^ 10 : ℝ) / ((1 / (4 * 10 ^ 9 : ℝ)) * ((1 / 2 : ℝ) / 4)) :=
          div_le_div_of_nonneg_right hnum hden_pos.le
      _ ≤ (200 : ℝ) := by norm_num
  · refine Nat.ceil_le.mpr ?_
    have hlog4 : Real.log (1 / (1 / 4 : ℝ)) < 3 / 2 := by
      rw [one_div_one_div]
      have hexp1 : (65 / 24 : ℝ) ≤ Real.exp 1 := by
        have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 5
        rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
          Finset.sum_range_succ, Finset.sum_range_one] at hs
        norm_num [Nat.factorial] at hs
        exact hs
      have hexp_half : (13 / 8 : ℝ) ≤ Real.exp (1 / 2 : ℝ) := by
        have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) 3
        rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one] at hs
        norm_num [Nat.factorial] at hs
        exact hs
      have hexp32 : (4 : ℝ) < Real.exp (3 / 2 : ℝ) := by
        rw [show (3 / 2 : ℝ) = (1 : ℝ) + (1 / 2 : ℝ) by norm_num, Real.exp_add]
        nlinarith
      exact (Real.log_lt_log (by norm_num) hexp32).trans_eq (Real.log_exp (3 / 2 : ℝ))
    have hdenom_pos : 0 < (witness2Setting.opt.η * ((1 / 2 : ℝ) / 4)) ^ 2 := by
      dsimp [witness2Setting, witness2Opt]; positivity
    rw [div_le_iff₀ hdenom_pos]
    calc 2 * (witness2Setting.opt.η * 1) ^ 2 * Real.log (1 / (1 / 4 : ℝ))
        ≤ 2 * (witness2Setting.opt.η * 1) ^ 2 * (3 / 2 : ℝ) :=
          mul_le_mul_of_nonneg_left hlog4.le (by positivity)
      _ ≤ (200 : ℝ) * (witness2Setting.opt.η * ((1 / 2 : ℝ) / 4)) ^ 2 := by
          dsimp [witness2Setting, witness2Opt]; norm_num

end
end
end Paper.CoherentFitting
