module

public import Paper.Witnesses.TwoClassTanh.InstanceData
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.A4Helpers — `.tanh` Witness A4 Analytical Obligations

Proves the 1-step A4 bounds (`tanh_a4_g_delta_w_bd`, `tanh_a4_m_self_step`,
`tanh_a4_dirichlet_frob`, `tanh_a4_m_dir_step`, `tanh_a4_noisy_step_bd`) and horizon budgets
(`tanh_a4_Twarm_budget`, `tanh_canonicalCumSteps_le`, `tanh_a4_delta_noisy_bound`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma tanh_a4_g_delta_w_bd
    (_s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples)
    (hact : tanhWitnessArch.InStageActive _s θ) :
    ‖tanhWitnessArch.g_Δw_of _s θ B‖ ≤ 10 := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    VanillaStageArchitecture.g_Δw_of, tanhWitnessArch] at hact ⊢
  have hp := tanh_ball_bounds θ (hact.1.trans (by norm_num))
  have hq_bd := hp.hq_bd (B 0)
  have hd_bd := hp.hd_bd
  have hs_bd := hp.hs0_bd
  have hcoord0 : ∀ j : Fin 2, vanillaFirstLayerUnitGrad tanhSetting j B θ 0 =
      -(tanhQ θ (B 0)) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) * tanhX (B 0) 0 := fun j => by
    change (vanillaMiniBatchCEGrad tanhSetting B θ 0).W j 0 = _
    rw [tanh_mb_0W B θ j]; exact hp.hg0_W (B 0) j
  have hnorm :
      ‖(1 / 2 : ℝ) • (vanillaFirstLayerUnitGrad tanhSetting 0 B θ -
          vanillaFirstLayerUnitGrad tanhSetting 1 B θ)‖ =
        |(1 / 2 : ℝ) * (vanillaFirstLayerUnitGrad tanhSetting 0 B θ 0 -
            vanillaFirstLayerUnitGrad tanhSetting 1 B θ 0)| := by
    have hsq :
        ‖(1 / 2 : ℝ) • (vanillaFirstLayerUnitGrad tanhSetting 0 B θ -
            vanillaFirstLayerUnitGrad tanhSetting 1 B θ)‖ ^ 2 =
        ((1 / 2 : ℝ) * (vanillaFirstLayerUnitGrad tanhSetting 0 B θ 0 -
            vanillaFirstLayerUnitGrad tanhSetting 1 B θ 0)) ^ 2 := by
      rw [witnessEuclid_norm_sq]
      change ∑ i : Fin 1, ((1 / 2 : ℝ) • (vanillaFirstLayerUnitGrad tanhSetting 0 B θ -
          vanillaFirstLayerUnitGrad tanhSetting 1 B θ)).ofLp i ^ 2 = _
      rw [Fin.sum_univ_one]; rfl
    have h2 := congrArg Real.sqrt hsq
    rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
    exact h2
  rw [hnorm, hcoord0 0, hcoord0 1]
  set uB := B 0
  have hx_le : |tanhX uB 0| ≤ 2 := by
    rcases witness_fin2_cases (B 0) with hB | hB <;> dsimp [uB] <;> rw [hB] <;>
      dsimp [tanhX] <;> rw [abs_le] <;> norm_num
  have hq_neg_le : |-(tanhQ θ uB)| ≤ 1 := by
    rw [abs_neg]; exact abs_le.mpr ⟨by linarith only [hq_bd.1], hq_bd.2⟩
  have hterm : ∀ j : Fin 2, |-(tanhQ θ uB) * tanhReadoutDiff θ j * tanhS0 θ j uB * tanhX uB 0| ≤ 4 := fun j => by
    have hd_le : |tanhReadoutDiff θ j| ≤ 2 :=
      abs_le.mpr ⟨by linarith only [(hd_bd j).1], by linarith only [(hd_bd j).2]⟩
    have hs_le : |tanhS0 θ j uB| ≤ 1 :=
      abs_le.mpr ⟨by linarith only [(hs_bd j uB).1], (hs_bd j uB).2⟩
    have hqd := witness_abs_mul_le hq_neg_le hd_le (by norm_num)
    have hqds := witness_abs_mul_le hqd hs_le (by norm_num)
    exact (witness_abs_mul_le hqds hx_le (by norm_num)).trans_eq (by norm_num)
  calc |(1 / 2 : ℝ) * (-(tanhQ θ uB) * tanhReadoutDiff θ 0 * tanhS0 θ 0 uB * tanhX uB 0 -
        -(tanhQ θ uB) * tanhReadoutDiff θ 1 * tanhS0 θ 1 uB * tanhX uB 0)|
      = (1 / 2 : ℝ) * |-(tanhQ θ uB) * tanhReadoutDiff θ 0 * tanhS0 θ 0 uB * tanhX uB 0 -
          -(tanhQ θ uB) * tanhReadoutDiff θ 1 * tanhS0 θ 1 uB * tanhX uB 0| := by
        rw [abs_mul, abs_of_pos (by norm_num)]
    _ ≤ (1 / 2 : ℝ) * (4 + 4) :=
        mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add (hterm 0) (hterm 1))) (by norm_num)
    _ ≤ 10 := by norm_num

lemma tanh_a4_m_self_step
    (s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples)
    (hact : tanhWitnessArch.InStageActive s θ)
    (_ : tanhWitnessArch.InStageTube s (vanillaCESGDStep tanhSetting B θ)) :
    tanhWitnessArch.m_self_of s θ +
      tanhSetting.opt.η *
        ((1 / 50 : ℝ) *
          (1 - Paper.Math.Splitting.Multistage.ceProb (tanhWitnessArch.stageMarginObs s θ))) ≤
      tanhWitnessArch.m_self_of s (vanillaCESGDStep tanhSetting B θ) := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, tanhWitnessArch] at hact ⊢
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 := hact.1.trans (by norm_num)
  erw [tanh_subset_margin_clean θ, tanh_subset_margin_clean (vanillaCESGDStep tanhSetting B θ)]
  have h0 := tanh_step_margin_lower_bound θ B hball 0
  have h1 := tanh_step_margin_lower_bound θ B hball 1
  have hq := (tanh_ball_bounds θ (hball.trans (by norm_num))).hq_bd (B 0)
  have hpert :
      ∑ u : Fin tanhSetting.data.n_samples,
        symmetricSplitCoarsePerturb .tanh (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid tanhSetting) 0 0
          (vanillaFirstLayerPairHalfDiff tanhSetting 0 1 θ)
          (vanillaDatasetInputEuclid tanhSetting u) = 0 :=
    Finset.sum_eq_zero fun u _ => tanh_zero_coarse_perturb _ _
  erw [hpert]
  simp only [zero_div, add_zero]
  have hce := Paper.Math.Splitting.Multistage.ceProb_pos
    ((tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2)
  have hη_pos : 0 < tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
  have hstep_avg :
      (tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2 + tanhSetting.opt.η * (1 / 50 : ℝ) ≤
      (tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 0 +
        tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 1) / 2 := by
    have h2q : (1 / 50 : ℝ) ≤ 2 * tanhQ θ (B 0) := by linarith only [hq.1]
    have hm2 : tanhSetting.opt.η * (1 / 50 : ℝ) ≤ 2 * tanhSetting.opt.η * tanhQ θ (B 0) :=
      (mul_le_mul_of_nonneg_left h2q hη_pos.le).trans_eq (by ring)
    have h0' := (add_le_add_right hm2 (tanhTrueMargin θ 0)).trans h0
    have h1' := (add_le_add_right hm2 (tanhTrueMargin θ 1)).trans h1
    have hsum :
        (tanhTrueMargin θ 0 + tanhTrueMargin θ 1) + 2 * (tanhSetting.opt.η * (1 / 50 : ℝ)) ≤
        tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 0 +
          tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 1 := by
      linarith only [h0', h1']
    linarith only [hsum]
  have hce_bound :
      tanhSetting.opt.η * ((1 / 50 : ℝ) *
        (1 - Paper.Math.Splitting.Multistage.ceProb ((tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2))) ≤
        tanhSetting.opt.η * (1 / 50 : ℝ) := by
    have h1m : 1 - Paper.Math.Splitting.Multistage.ceProb
        ((tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2) ≤ 1 := by linarith only [hce]
    nlinarith only [h1m, hη_pos]
  linarith only [hstep_avg, hce_bound]

lemma tanh_a4_dirichlet_frob
    (_s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (hact : tanhWitnessArch.InStageActive _s θ) :
    Paper.Ch4.weightedVecDirichlet (Matrix.of ![![0, 1], ![1, 0]])
      (fun u : Fin tanhSetting.data.n_samples =>
        (EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ u) :
          EuclideanSpace ℝ (Fin tanhWitnessArch.d_feat))) ≤
      1 / 25000000 := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    tanhWitnessArch] at hact
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 := hact.1.trans (by norm_num)
  have hd_abs : ∀ j : Fin 2, |tanhReadoutDiff θ j| ≤ 5 / 4 := fun j => by
    have hw0 := abs_le.mp (tanhParam_coord_abs_le hball ⟨1, Sum.inl (0, j)⟩)
    have hw1 := abs_le.mp (tanhParam_coord_abs_le hball ⟨1, Sum.inl (1, j)⟩)
    change -(1 / 10) ≤ (θ 1).W 0 j - (tanhTheta0 1).W 0 j ∧
      (θ 1).W 0 j - (tanhTheta0 1).W 0 j ≤ 1 / 10 at hw0
    change -(1 / 10) ≤ (θ 1).W 1 j - (tanhTheta0 1).W 1 j ∧
      (θ 1).W 1 j - (tanhTheta0 1).W 1 j ≤ 1 / 10 at hw1
    rcases witness_fin2_cases j with rfl | rfl <;>
      (dsimp [tanhTheta0] at hw0 hw1; norm_num at hw0 hw1; dsimp [tanhReadoutDiff]
       rw [abs_le]; constructor <;> linarith only [hw0.1, hw0.2, hw1.1, hw1.2])
  have hw0_abs10 : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 5 := fun j => by
    have hw := abs_le.mp (tanhParam_coord_abs_le hball ⟨0, Sum.inl (j, 0)⟩)
    change -(1 / 10) ≤ (θ 0).W j 0 - (tanhTheta0 0).W j 0 ∧
      (θ 0).W j 0 - (tanhTheta0 0).W j 0 ≤ 1 / 10 at hw
    rcases witness_fin2_cases j with rfl | rfl <;>
      (dsimp [tanhTheta0] at hw; norm_num at hw; rw [abs_le]; constructor <;> linarith only [hw.1, hw.2])
  have hh_diff : ∀ j : Fin 2, |tanhH0 θ j 0 - tanhH0 θ j 1| ≤ 1 / 50000 := fun j => by
    refine (vanillaActivation_eval_one_lipschitz .tanh _ _).trans ?_
    have heq : tanhZ0 θ j 0 - tanhZ0 θ j 1 = (θ 0).W j 0 * (-(1 / 10000)) := by
      dsimp [tanhZ0, tanhX]; ring
    rw [heq, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 10000)]
    exact (mul_le_mul_of_nonneg_right (hw0_abs10 j) (by norm_num : (0 : ℝ) ≤ 1 / 10000)).trans (by norm_num)
  have hM_diff : |tanhMargin θ 0 - tanhMargin θ 1| ≤ 1 / 20000 := by
    have hid : tanhMargin θ 0 - tanhMargin θ 1 =
        tanhReadoutDiff θ 0 * (tanhH0 θ 0 0 - tanhH0 θ 0 1) +
        tanhReadoutDiff θ 1 * (tanhH0 θ 1 0 - tanhH0 θ 1 1) := by
      dsimp [tanhMargin]; ring
    rw [hid]
    have ht0 := witness_abs_mul_le (hd_abs 0) (hh_diff 0) (by norm_num)
    have ht1 := witness_abs_mul_le (hd_abs 1) (hh_diff 1) (by norm_num)
    exact (abs_add_le _ _).trans ((add_le_add ht0 ht1).trans (by norm_num))
  have hq_diff : |tanhQ θ 0 - tanhQ θ 1| ≤ 1 / 20000 :=
    (tanh_logistic_lipschitz (tanhMargin θ 0) (tanhMargin θ 1)).trans hM_diff
  dsimp [Paper.Ch4.weightedVecDirichlet, tanhWitnessArch]
  rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, zero_mul, add_zero, zero_add, one_mul]
  change (1 / 2 : ℝ) *
      (‖EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 0) -
          EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 1)‖ ^ 2 +
        ‖EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 1) -
          EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 0)‖ ^ 2) ≤ 1 / 25000000
  have hnorm_sq :
      ‖EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 0) -
        EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 1)‖ ^ 2 =
        4 * (tanhQ θ 0 - tanhQ θ 1) ^ 2 := by
    rw [witnessEuclid_norm_sq, Fin.sum_univ_one]
    simp only [PiLp.sub_apply, witness_single_apply_ofLp]; ring
  have hnorm_sq_sym :
      ‖EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 1) -
        EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ 0)‖ ^ 2 =
        4 * (tanhQ θ 0 - tanhQ θ 1) ^ 2 := by rw [norm_sub_rev]; exact hnorm_sq
  rw [hnorm_sq, hnorm_sq_sym]
  have hsq : (tanhQ θ 0 - tanhQ θ 1) ^ 2 ≤ (1 / 20000 : ℝ) ^ 2 := by
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hq_diff 2
  norm_num at hsq
  linarith only [hsq]

lemma tanh_a4_m_dir_step
    (_s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples)
    (hact : tanhWitnessArch.InStageActive _s θ)
    (_ : tanhWitnessArch.stageMarginObs _s θ < tanhWitnessArch.γ₀) :
    tanhWitnessArch.stageMarginObs _s θ +
      tanhSetting.opt.η *
        inner ℝ
          (EuclideanSpace.single (0 : Fin 1) (1 : ℝ) :
            EuclideanSpace ℝ (Fin tanhWitnessArch.d_feat))
          ((1 / (tanhSetting.opt.batchSize : ℝ)) •
            ∑ r : Fin tanhSetting.opt.batchSize,
              (EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ (B r)) :
                EuclideanSpace ℝ (Fin tanhWitnessArch.d_feat))) ≤
      tanhWitnessArch.stageMarginObs _s (vanillaCESGDStep tanhSetting B θ) := by
  dsimp [VanillaStageArchitecture.InStageActive, VanillaStageArchitecture.InHorizonBall,
    VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, tanhWitnessArch] at hact ⊢
  have hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 := hact.1.trans (by norm_num)
  erw [tanh_subset_margin_clean θ, tanh_subset_margin_clean (vanillaCESGDStep tanhSetting B θ)]
  have hpert :
      ∑ u : Fin tanhSetting.data.n_samples,
        symmetricSplitCoarsePerturb .tanh (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid tanhSetting) 0 0
          (vanillaFirstLayerPairHalfDiff tanhSetting 0 1 θ)
          (vanillaDatasetInputEuclid tanhSetting u) = 0 :=
    Finset.sum_eq_zero fun u _ => tanh_zero_coarse_perturb _ _
  have hpert' :
      ∑ u : Fin tanhSetting.data.n_samples,
        symmetricSplitCoarsePerturb .tanh (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          (0 : VanillaOutputEuclid tanhSetting) 0 0
          (vanillaFirstLayerPairHalfDiff tanhSetting 0 1 (vanillaCESGDStep tanhSetting B θ))
          (vanillaDatasetInputEuclid tanhSetting u) = 0 :=
    Finset.sum_eq_zero fun u _ => tanh_zero_coarse_perturb _ _
  erw [hpert, hpert']
  change (tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2 + 0 / 2 +
      (1 / 10 ^ 32 : ℝ) *
        inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
          ((1 / ((1 : ℕ) : ℝ)) •
            ∑ r : Fin 1, (EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ (B r)) : EuclideanSpace ℝ (Fin 1))) ≤
    (tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 0 +
        tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 1) / 2 + 0 / 2
  simp only [zero_div, add_zero]
  rw [Fin.sum_univ_one]
  have hinner :
      inner ℝ (EuclideanSpace.single (0 : Fin 1) (1 : ℝ))
        ((1 / ((1 : ℕ) : ℝ)) •
          EuclideanSpace.single (0 : Fin 1) (2 * tanhQ θ (B 0))) =
        2 * tanhQ θ (B 0) := by
    rw [Nat.cast_one, div_one, one_smul, PiLp.inner_apply, Fin.sum_univ_one,
      witness_single_apply_ofLp, witness_single_apply_ofLp]
    change (2 * tanhQ θ (B 0)) * 1 = 2 * tanhQ θ (B 0); ring
  rw [hinner]
  have h0 := tanh_step_margin_lower_bound θ B hball 0
  have h1 := tanh_step_margin_lower_bound θ B hball 1
  calc (tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2 + tanhSetting.opt.η * (2 * tanhQ θ (B 0))
      = ((tanhTrueMargin θ 0 + 2 * tanhSetting.opt.η * tanhQ θ (B 0)) +
          (tanhTrueMargin θ 1 + 2 * tanhSetting.opt.η * tanhQ θ (B 0))) / 2 := by ring
    _ ≤ (tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 0 +
          tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) 1) / 2 :=
        div_le_div_of_nonneg_right (add_le_add h0 h1) (by norm_num)

lemma tanh_a4_noisy_step_bd
    (θ : VanillaParams tanhSetting.model)
    (B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples)
    (hball : tanhWitnessArch.InHorizonBall θ) :
    |tanhWitnessArch.noisyMarginStepDiff θ B| ≤ tanhSetting.opt.η * 220 := by
  dsimp [VanillaStageArchitecture.InHorizonBall, tanhWitnessArch] at hball
  set θ' := vanillaCESGDStep tanhSetting B θ
  have hball' : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6 :=
    tanh_step_stays_in_larger_ball θ B (hball.trans (by norm_num))
  have hp := tanh_ball_bounds θ (hball.trans (by norm_num))
  have hp' := tanh_ball_bounds θ' hball'
  have hstep_dist : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ ≤ tanhSetting.opt.η * 10 := by
    have hstep_eq : vanillaParamsToEuclid θ' = vanillaParamsToEuclid θ -
        tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) := by
      ext ⟨i, s⟩; cases s <;> rfl
    rw [hstep_eq, sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs,
      abs_of_pos (by dsimp [tanhSetting, tanhOpt]; norm_num)]
    exact mul_le_mul_of_nonneg_left (hp.hgnorm B) (by dsimp [tanhSetting, tanhOpt]; norm_num)
  have hm0 : |tanhTrueMargin θ' 0 - tanhTrueMargin θ 0| ≤ 220 * tanhSetting.opt.η := by
    rw [hp.htrue_eq 0, hp'.htrue_eq 0]
    exact (tanh_margin_lip θ θ' 0 (hball.trans (by norm_num)) hball').trans
      (by linarith only [hstep_dist])
  have hm1 : |tanhTrueMargin θ' 1 - tanhTrueMargin θ 1| ≤ 220 * tanhSetting.opt.η := by
    rw [hp.htrue_eq 1, hp'.htrue_eq 1]
    exact (tanh_margin_lip θ θ' 1 (hball.trans (by norm_num)) hball').trans
      (by linarith only [hstep_dist])
  dsimp [VanillaStageArchitecture.noisyMarginStepDiff, VanillaStageArchitecture.m_noisy_of, tanhWitnessArch]
  erw [tanh_subset_margin_noisy θ', tanh_subset_margin_noisy θ]
  rw [show -((tanhTrueMargin θ' 0 + tanhTrueMargin θ' 1) / 2) -
        -((tanhTrueMargin θ 0 + tanhTrueMargin θ 1) / 2) =
      -((tanhTrueMargin θ' 0 - tanhTrueMargin θ 0) + (tanhTrueMargin θ' 1 - tanhTrueMargin θ 1)) / 2 by ring,
    abs_div, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hadd := (abs_add_le _ _).trans (add_le_add hm0 hm1)
  have hη : tanhSetting.opt.η = 1 / 10 ^ 32 := rfl
  rw [hη] at hadd
  linarith only [hadd]

lemma tanh_a4_Twarm_budget :
    let T_warm_max : ℕ :=
      Paper.Ch1.warmupHorizon (tanhWitnessArch.r_loc tanhTheta0)
        tanhWitnessA3.r_act tanhSetting.opt.η
        (1 / 600) ‖tanhWitnessArch.b_coh‖ 0 tanhWitnessA3.γ_target
    ‖vanillaParamsToEuclid tanhTheta0 - vanillaParamsToEuclid tanhWitnessArch.θ_ref‖ +
      (T_warm_max : ℝ) * (tanhSetting.opt.η * 10) ≤ tanhWitnessArch.R_horizon := by
  dsimp only
  have hnorm : ‖tanhWitnessArch.b_coh‖ = 1 := by
    dsimp [tanhWitnessArch]; rw [witness_single_norm, abs_one]
  rw [hnorm]
  have hr0_le : tanhWitnessArch.r_loc tanhTheta0 ≤ 32 / 10 ^ 28 := by
    dsimp [VanillaStageArchitecture.r_loc, tanhWitnessArch]; exact tanh_theta0_r_loc_le
  have hTw_le :
      Paper.Ch1.warmupHorizon (tanhWitnessArch.r_loc tanhTheta0)
        (1 / 10 ^ 26) tanhSetting.opt.η (1 / 600) 1 0 (1 / 2) ≤ 800000001 := by
    dsimp [Paper.Ch1.warmupHorizon, tanhSetting, tanhOpt]
    refine max_le (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1)
      (Nat.add_le_add_right (Nat.ceil_le.mpr ?_) 1) <;> [rw [div_le_iff₀ (by norm_num)];
      rw [div_le_iff₀ (by norm_num)]] <;> linarith only [hr0_le]
  have hTw_real :
      (Paper.Ch1.warmupHorizon (tanhWitnessArch.r_loc tanhTheta0)
        tanhWitnessA3.r_act tanhSetting.opt.η
        (1 / 600) 1 0 tanhWitnessA3.γ_target : ℝ) ≤ 800000001 := by
    dsimp only [tanhWitnessA3]
    simpa using (Nat.cast_le (α := ℝ)).mpr hTw_le
  have hdiff0 : ‖vanillaParamsToEuclid tanhTheta0 - vanillaParamsToEuclid tanhWitnessArch.θ_ref‖ = 0 := by
    dsimp [tanhWitnessArch]; rw [sub_self, norm_zero]
  rw [hdiff0, zero_add]
  have hmul : (800000001 : ℝ) * (tanhSetting.opt.η * 10) ≤ tanhWitnessArch.R_horizon := by
    dsimp [tanhWitnessArch, tanhSetting, tanhOpt]; norm_num
  have hη10_nn : 0 ≤ tanhSetting.opt.η * 10 := by dsimp [tanhSetting, tanhOpt]; norm_num
  exact (mul_le_mul_of_nonneg_right hTw_real hη10_nn).trans hmul

lemma tanh_canonicalCumSteps_le :
    canonicalCumSteps tanhWitnessArch tanhTheta0
      (fun _ => (2 : ℝ)) (fun _ => (1 / 50 : ℝ)) (fun _ => (0 : ℝ)) (1 / 4) 1 ≤ 200000000 := by
  dsimp [canonicalCumSteps]
  rw [zero_add]
  have hm0_eq := tanh_stageMarginObs_theta0_eq
  have hγ₀ : tanhWitnessArch.γ₀ =
      (tanhTrueMargin tanhTheta0 0 + tanhTrueMargin tanhTheta0 1) / 2 + 1 / 10 ^ 26 := rfl
  have hdrift :
      Paper.Math.Splitting.Multistage.discreteStageStepCount
        tanhWitnessArch.γ₀ tanhSetting.opt.η
        (tanhWitnessArch.stageMarginObs 0 tanhTheta0 - ((0 : ℕ) : ℝ) * (tanhSetting.opt.η * 0))
        ((1 / 50 : ℝ) / 4) ≤ 200000000 := by
    simp only [Nat.cast_zero, zero_mul, sub_zero]
    dsimp [Paper.Math.Splitting.Multistage.discreteStageStepCount, tanhSetting, tanhOpt]
    rw [hγ₀, hm0_eq]
    refine max_le (by norm_num) (Nat.ceil_le.mpr ?_)
    rw [div_le_iff₀ (by norm_num)]
    linarith only []
  have hconf :
      Nat.ceil (2 * (tanhSetting.opt.η * 2) ^ 2 * Real.log (1 / (1 / 4 : ℝ)) /
          (tanhSetting.opt.η * ((1 / 50 : ℝ) / 4)) ^ 2) ≤ 200000000 := by
    have hlog4 : Real.log (1 / (1 / 4 : ℝ)) < 2 := by
      rw [one_div_one_div]
      have hexp1 : (2 : ℝ) < Real.exp 1 := by linarith only [Real.add_one_lt_exp (one_ne_zero : (1 : ℝ) ≠ 0)]
      have hexp2 : (4 : ℝ) < Real.exp 2 := by
        rw [show (2 : ℝ) = (2 : ℕ) * 1 by norm_num, Real.exp_nat_mul]; nlinarith only [hexp1]
      exact (Real.log_lt_log (by norm_num) hexp2).trans_eq (Real.log_exp 2)
    have hdenom_pos : 0 < (tanhSetting.opt.η * ((1 / 50 : ℝ) / 4)) ^ 2 := by
      dsimp [tanhSetting, tanhOpt]; positivity
    refine Nat.ceil_le.mpr ?_
    rw [div_le_iff₀ hdenom_pos]
    calc 2 * (tanhSetting.opt.η * 2) ^ 2 * Real.log (1 / (1 / 4 : ℝ))
        ≤ 2 * (tanhSetting.opt.η * 2) ^ 2 * 2 := mul_le_mul_of_nonneg_left hlog4.le (by positivity)
      _ ≤ (200000000 : ℝ) * (tanhSetting.opt.η * ((1 / 50 : ℝ) / 4)) ^ 2 := by
          dsimp [tanhSetting, tanhOpt]; norm_num
  exact max_le hdrift hconf

lemma tanh_a4_delta_noisy_bound
    (T : ℕ) (hT_pos : 0 < T) (hT_le : T ≤ 200000000) :
    let β_n : ℝ := (220 : ℝ) / (tanhSetting.data.n_samples : ℝ)
    let Δ_noisy : ℝ :=
      (tanhWitnessArch.γ_mem - tanhWitnessArch.m_noisy_of tanhTheta0) -
        (T : ℝ) * (tanhSetting.opt.η * β_n)
    Real.exp (-(Δ_noisy ^ 2 / (2 * (T : ℝ) * (tanhSetting.opt.η * 220) ^ 2))) ≤ 1 / 4 := by
  have hm0 := tanh_m_noisy_theta0_le
  have hγm : tanhWitnessArch.γ_mem = 0 := rfl
  have hn : (tanhSetting.data.n_samples : ℝ) = 2 := by dsimp [tanhSetting, tanhData]
  have hT_real_pos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT_pos
  have hT_real_le : (T : ℝ) ≤ 200000000 := by exact_mod_cast hT_le
  have hη_pos : 0 < tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
  dsimp only
  rw [hn, hγm]
  have hdrift_le : (T : ℝ) * (tanhSetting.opt.η * (220 / 2)) ≤ 1 / 5 := by
    calc (T : ℝ) * (tanhSetting.opt.η * (220 / 2))
        ≤ 200000000 * (tanhSetting.opt.η * 110) := by gcongr; norm_num
      _ ≤ 1 / 5 := by dsimp [tanhSetting, tanhOpt]; norm_num
  have hΔ_ge : (1 / 2 : ℝ) ≤ (0 - tanhWitnessArch.m_noisy_of tanhTheta0) -
      (T : ℝ) * (tanhSetting.opt.η * (220 / 2)) := by linarith only [hm0, hdrift_le]
  have hΔ_sq : (1 / 4 : ℝ) ≤ ((0 - tanhWitnessArch.m_noisy_of tanhTheta0) -
      (T : ℝ) * (tanhSetting.opt.η * (220 / 2))) ^ 2 := by nlinarith only [hΔ_ge]
  have hdenom_pos : 0 < 2 * (T : ℝ) * (tanhSetting.opt.η * 220) ^ 2 := by positivity
  have hdenom_le : 2 * (T : ℝ) * (tanhSetting.opt.η * 220) ^ 2 ≤ 1 / 12 := by
    calc 2 * (T : ℝ) * (tanhSetting.opt.η * 220) ^ 2
        ≤ 2 * 200000000 * (tanhSetting.opt.η * 220) ^ 2 := by gcongr
      _ ≤ 1 / 12 := by dsimp [tanhSetting, tanhOpt]; norm_num
  refine witness_exp_neg_le_quarter ?_
  rw [le_div_iff₀ hdenom_pos]
  linarith only [hΔ_sq, hdenom_le]

end
end
end Paper.CoherentFitting
