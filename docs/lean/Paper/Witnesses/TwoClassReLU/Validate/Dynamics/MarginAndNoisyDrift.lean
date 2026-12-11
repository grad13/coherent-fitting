module

public import Paper.Witnesses.TwoClassReLU.Validate.Dynamics.ConeAndPhase0Drift
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Validate.Dynamics.MarginAndNoisyDrift — Entry, Stage & Noisy Drift

Proves the clean entry margin floor (`m_entry = 253 / 500`), explicit bilinear 1-step affine
lower bounds for stage progress (`hm_dir_affine_lb`) and barrier retention (`hm_self_affine_lb`,
`M_buf = 71 / 100`, `μ_ret = 1`), and `1 / n_samples` noisy-margin affine dilution
(`hnoisy_affine_ub`, `noisy_support = {⟨255, by decide⟩}`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness_hm_entry (s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (hcorr : nonvacuousWitnessArch.StageCorridor s θ) : (253 / 500 : ℝ) ≤ nonvacuousWitnessArch.stageMarginObs s θ := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2; have hm := witness_box_protoMargin hb
  rw [witness_stageMarginObs_eq θ (fun j p => witness_box_protoZ0_pos hb j p)]; linarith [hm.1.1, hm.2.1.1]

private lemma witness_protoMargin_step_eq (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples) (p : Fin 3) :
    let g := vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)
    let η := witnessSetting.opt.η; let x := witnessProtoX p 0
    witnessProtoMargin (vanillaCESGDStep witnessSetting B θ) p - witnessProtoMargin θ p =
      η * inner ℝ (witnessLinearMarginGrad θ x) (-g) +
      η ^ 2 * ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩) +
        (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩)) := by
  intro g η x
  have hcoord : ∀ idx, vanillaParamsToEuclid (vanillaCESGDStep witnessSetting B θ) idx =
      vanillaParamsToEuclid θ idx - η * g idx := fun idx => by
    rw [witness_euclid_step_eq, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  rw [inner_neg_right, PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]
  dsimp [witnessSetting, witnessModel]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.sum_univ_one]
  dsimp [witnessProtoMargin, witnessReadoutDiff, witnessProtoZ0]
  have hd0 : (vanillaCESGDStep witnessSetting B θ 1).W 0 0 - (vanillaCESGDStep witnessSetting B θ 1).W 1 0 =
      ((θ 1).W 0 0 - (θ 1).W 1 0) - η * (g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) := by
    have h1 : (vanillaCESGDStep witnessSetting B θ 1).W 0 0 = (θ 1).W 0 0 - η * g ⟨1, Sum.inl (0, 0)⟩ := hcoord ⟨1, Sum.inl (0, 0)⟩
    have h2 : (vanillaCESGDStep witnessSetting B θ 1).W 1 0 = (θ 1).W 1 0 - η * g ⟨1, Sum.inl (1, 0)⟩ := hcoord ⟨1, Sum.inl (1, 0)⟩
    linarith
  have hd1 : (vanillaCESGDStep witnessSetting B θ 1).W 0 1 - (vanillaCESGDStep witnessSetting B θ 1).W 1 1 =
      ((θ 1).W 0 1 - (θ 1).W 1 1) - η * (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) := by
    have h1 : (vanillaCESGDStep witnessSetting B θ 1).W 0 1 = (θ 1).W 0 1 - η * g ⟨1, Sum.inl (0, 1)⟩ := hcoord ⟨1, Sum.inl (0, 1)⟩
    have h2 : (vanillaCESGDStep witnessSetting B θ 1).W 1 1 = (θ 1).W 1 1 - η * g ⟨1, Sum.inl (1, 1)⟩ := hcoord ⟨1, Sum.inl (1, 1)⟩
    linarith
  have hz0 : (vanillaCESGDStep witnessSetting B θ 0).W 0 0 * x + (vanillaCESGDStep witnessSetting B θ 0).b 0 =
      ((θ 0).W 0 0 * x + (θ 0).b 0) - η * (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩) := by
    have h1 : (vanillaCESGDStep witnessSetting B θ 0).W 0 0 = (θ 0).W 0 0 - η * g ⟨0, Sum.inl (0, 0)⟩ := hcoord ⟨0, Sum.inl (0, 0)⟩
    have h2 : (vanillaCESGDStep witnessSetting B θ 0).b 0 = (θ 0).b 0 - η * g ⟨0, Sum.inr 0⟩ := hcoord ⟨0, Sum.inr 0⟩
    rw [h1, h2]; ring
  have hz1 : (vanillaCESGDStep witnessSetting B θ 0).W 1 0 * x + (vanillaCESGDStep witnessSetting B θ 0).b 1 =
      ((θ 0).W 1 0 * x + (θ 0).b 1) - η * (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩) := by
    have h1 : (vanillaCESGDStep witnessSetting B θ 0).W 1 0 = (θ 0).W 1 0 - η * g ⟨0, Sum.inl (1, 0)⟩ := hcoord ⟨0, Sum.inl (1, 0)⟩
    have h2 : (vanillaCESGDStep witnessSetting B θ 0).b 1 = (θ 0).b 1 - η * g ⟨0, Sum.inr 1⟩ := hcoord ⟨0, Sum.inr 1⟩
    rw [h1, h2]; ring
  have hb1 : (vanillaCESGDStep witnessSetting B θ 1).b 0 - (vanillaCESGDStep witnessSetting B θ 1).b 1 =
      ((θ 1).b 0 - (θ 1).b 1) - η * (g ⟨1, Sum.inr 0⟩ - g ⟨1, Sum.inr 1⟩) := by
    have h1 : (vanillaCESGDStep witnessSetting B θ 1).b 0 = (θ 1).b 0 - η * g ⟨1, Sum.inr 0⟩ := hcoord ⟨1, Sum.inr 0⟩
    have h2 : (vanillaCESGDStep witnessSetting B θ 1).b 1 = (θ 1).b 1 - η * g ⟨1, Sum.inr 1⟩ := hcoord ⟨1, Sum.inr 1⟩
    linarith
  rw [hd0, hd1, hz0, hz1, hb1]; dsimp [witnessLinearMarginGrad, witnessReadoutDiff]; simp only [starRingEnd_apply, star_trivial, x]; ring

private lemma witness_bilinear_rem_abs_le (g : VanillaParamSpace witnessSetting.model) {x : ℝ} (hx : |x| ≤ 1) :
    |(g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩) +
      (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩)| ≤ ‖g‖ ^ 2 := by
  have hsum : (g ⟨0, Sum.inl (0, 0)⟩) ^ 2 + (g ⟨0, Sum.inl (1, 0)⟩) ^ 2 + (g ⟨0, Sum.inr 0⟩) ^ 2 + (g ⟨0, Sum.inr 1⟩) ^ 2 +
      (g ⟨1, Sum.inl (0, 0)⟩) ^ 2 + (g ⟨1, Sum.inl (0, 1)⟩) ^ 2 + (g ⟨1, Sum.inl (1, 0)⟩) ^ 2 + (g ⟨1, Sum.inl (1, 1)⟩) ^ 2 ≤ ‖g‖ ^ 2 := by
    rw [witness_euclid_norm_sq_eq g, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
      Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_one]
    dsimp [witnessConeIdx]; simp only [← add_assoc]; exact le_trans (le_add_of_nonneg_right (sq_nonneg _)) (le_add_of_nonneg_right (sq_nonneg _))
  have hxsq : x ^ 2 ≤ 1 := by simpa only [sq_abs, one_pow] using pow_le_pow_left₀ (abs_nonneg x) hx 2
  have hx0 : (g ⟨0, Sum.inl (0, 0)⟩ * x) ^ 2 ≤ (g ⟨0, Sum.inl (0, 0)⟩) ^ 2 := by rw [mul_pow]; nlinarith [sq_nonneg (g ⟨0, Sum.inl (0, 0)⟩)]
  have hx1 : (g ⟨0, Sum.inl (1, 0)⟩ * x) ^ 2 ≤ (g ⟨0, Sum.inl (1, 0)⟩) ^ 2 := by rw [mul_pow]; nlinarith [sq_nonneg (g ⟨0, Sum.inl (1, 0)⟩)]
  have hpair : ∀ a b : ℝ, 2 * |a * b| ≤ a ^ 2 + b ^ 2 := fun a b => by rw [abs_mul]; nlinarith [sq_nonneg (|a| - |b|), sq_abs a, sq_abs b]
  have h0 := hpair (g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩)
  have h1 := hpair (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩)
  have htri := abs_add_le
    ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩))
    ((g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩))
  nlinarith [sq_nonneg (g ⟨1, Sum.inl (0, 0)⟩ + g ⟨1, Sum.inl (1, 0)⟩), sq_nonneg (g ⟨0, Sum.inl (0, 0)⟩ * x - g ⟨0, Sum.inr 0⟩),
    sq_nonneg (g ⟨1, Sum.inl (0, 1)⟩ + g ⟨1, Sum.inl (1, 1)⟩), sq_nonneg (g ⟨0, Sum.inl (1, 0)⟩ * x - g ⟨0, Sum.inr 1⟩)]

private lemma witness_mb_avg_inner_eq (θ : VanillaParams witnessSetting.model)
    (v : VanillaParamSpace witnessSetting.model) (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples) :
    ((witnessSetting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witnessSetting.opt.batchSize,
        witnessSetting.opt.η * inner ℝ v (-vanillaEuclidSampleCEGrad witnessSetting (B i) (vanillaParamsToEuclid θ))) =
      witnessSetting.opt.η * inner ℝ v (-vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)) := by
  rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, inner_neg_right, real_inner_smul_right, inner_sum]
  simp_rw [inner_neg_right, mul_neg, Finset.sum_neg_distrib, ← Finset.mul_sum]; ring

private lemma witness_pool_avg_inner_eq (θ : VanillaParams witnessSetting.model) (v : VanillaParamSpace witnessSetting.model) :
    (witnessSetting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witnessSetting.data.n_samples,
        witnessSetting.opt.η * inner ℝ v (-vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ)) =
      witnessSetting.opt.η * inner ℝ v (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)) := by
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  dsimp [vanillaEuclidPoolCEGrad, vanillaEuclidSampleCEGrad]; rw [hθ_rt]
  rw [← Finset.mul_sum, inner_neg_right, real_inner_smul_right, inner_sum]; simp_rw [inner_neg_right, Finset.sum_neg_distrib]; ring

private lemma witness_stageMargin_step_affine (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples) (hcorr : nonvacuousWitnessArch.StageCorridor 0 θ) :
    ((witnessSetting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witnessSetting.opt.batchSize,
        witnessSetting.opt.η * inner ℝ (witnessGradM θ) (-vanillaEuclidSampleCEGrad witnessSetting (B i) (vanillaParamsToEuclid θ))) -
        (1 / 200 : ℝ) ^ 2 * (23 / 10) ^ 2 ≤
      nonvacuousWitnessArch.stageMarginObs 0 (vanillaCESGDStep witnessSetting B θ) - nonvacuousWitnessArch.stageMarginObs 0 θ := by
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2; have hseg := witness_seg_coords hcorr B zero_le_one (le_refl 1)
  have hstep1 : stepSegmentPoint witnessSetting θ B 1 = vanillaCESGDStep witnessSetting B θ := by
    dsimp [stepSegmentPoint]; rw [one_mul, ← witness_euclid_step_eq]; ext i; rfl
  rw [witness_stageMarginObs_eq _ (fun j p => by rw [← hstep1]; linarith [hseg.2.2.2 j p]),
    witness_stageMarginObs_eq θ (fun j p => witness_box_protoZ0_pos hb j p), witness_mb_avg_inner_eq]
  set g := vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)
  have hrem_bd : ‖g‖ ^ 2 ≤ (23 / 10 : ℝ) ^ 2 := pow_le_pow_left₀ (norm_nonneg _)
    ((nonvacuousWitnessArch.le_G_corridor_sup (by decide) θ B ((witness_inAllCorridors_iff θ).mpr hcorr)).trans witness_G_corridor_sup_le) 2
  have hr0 := (abs_le.mp (witness_bilinear_rem_abs_le g (x := witnessProtoX 0 0) (by dsimp [witnessProtoX]; norm_num))).1
  have hr1 := (abs_le.mp (witness_bilinear_rem_abs_le g (x := witnessProtoX 1 0) (by dsimp [witnessProtoX]; norm_num))).1
  have hgrad_split : ((128 : ℝ) / 255) • witnessLinearMarginGrad θ (witnessProtoX 0 0) +
      ((127 : ℝ) / 255) • witnessLinearMarginGrad θ (witnessProtoX 1 0) = witnessGradM θ := by
    ext ⟨i, s⟩
    rw [PiLp.add_apply, PiLp.smul_apply, PiLp.smul_apply, smul_eq_mul, smul_eq_mul]
    rcases witness_fin2_cases i with rfl | rfl
    · rcases s with ⟨j, k⟩ | j
      · change Fin 1 at k; obtain rfl : k = 0 := Subsingleton.elim k 0
        dsimp [witnessGradM, witnessLinearMarginGrad, witnessXBarC, witnessProtoX]; ring
      · dsimp [witnessGradM, witnessLinearMarginGrad]; ring
    · rcases s with ⟨c, j⟩ | c
      · dsimp [witnessGradM, witnessLinearMarginGrad, witnessXBarC, witnessProtoX]; fin_cases c <;> split_ifs <;> ring
      · dsimp [witnessGradM, witnessLinearMarginGrad]; fin_cases c <;> ring
  have hlin_avg : ((128 : ℝ) * inner ℝ (witnessLinearMarginGrad θ (witnessProtoX 0 0)) (-g) +
      127 * inner ℝ (witnessLinearMarginGrad θ (witnessProtoX 1 0)) (-g)) / 255 = inner ℝ (witnessGradM θ) (-g) := by
    rw [← hgrad_split, inner_add_left, real_inner_smul_left, real_inner_smul_left]; ring
  rw [show ((128 : ℝ) * witnessProtoMargin _ 0 + 127 * witnessProtoMargin _ 1) / 255 -
        ((128 : ℝ) * witnessProtoMargin θ 0 + 127 * witnessProtoMargin θ 1) / 255 =
      ((128 : ℝ) * (witnessProtoMargin _ 0 - witnessProtoMargin θ 0) +
        127 * (witnessProtoMargin _ 1 - witnessProtoMargin θ 1)) / 255 by ring,
    witness_protoMargin_step_eq θ B 0, witness_protoMargin_step_eq θ B 1]
  have hcombine : ((128 : ℝ) * (witnessSetting.opt.η * inner ℝ (witnessLinearMarginGrad θ (witnessProtoX 0 0)) (-g) +
        witnessSetting.opt.η ^ 2 * ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witnessProtoX 0 0 + g ⟨0, Sum.inr 0⟩) +
          (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witnessProtoX 0 0 + g ⟨0, Sum.inr 1⟩))) +
        127 * (witnessSetting.opt.η * inner ℝ (witnessLinearMarginGrad θ (witnessProtoX 1 0)) (-g) +
          witnessSetting.opt.η ^ 2 * ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witnessProtoX 1 0 + g ⟨0, Sum.inr 0⟩) +
            (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witnessProtoX 1 0 + g ⟨0, Sum.inr 1⟩)))) / 255 =
      witnessSetting.opt.η * inner ℝ (witnessGradM θ) (-g) + witnessSetting.opt.η ^ 2 * (((128 : ℝ) *
        ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witnessProtoX 0 0 + g ⟨0, Sum.inr 0⟩) +
         (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witnessProtoX 0 0 + g ⟨0, Sum.inr 1⟩)) +
        127 * ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witnessProtoX 1 0 + g ⟨0, Sum.inr 0⟩) +
         (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witnessProtoX 1 0 + g ⟨0, Sum.inr 1⟩))) / 255) := by
    rw [← hlin_avg]; ring
  rw [hcombine, show witnessSetting.opt.η = 1 / 200 from rfl]; nlinarith

private lemma witness_sample_gradM_inner_bd (θ : VanillaParams witnessSetting.model) (u : Fin 256)
    (hcorr : nonvacuousWitnessArch.StageCorridor 0 θ) (hm : nonvacuousWitnessArch.stageMarginObs 0 θ < nonvacuousWitnessArch.γ₀) :
    |witnessSetting.opt.η * inner ℝ (witnessGradM θ) (-vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ))| ≤
      witnessSetting.opt.η * max 1 (nonvacuousWitnessArch.κ_hit_sup 0) := by
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2
  have hη : 0 < witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
  rw [abs_mul, abs_of_pos hη]; refine mul_le_mul_of_nonneg_left ?_ hη.le
  have hstep0 : stepSegmentPoint witnessSetting θ (fun _ => u) 0 = θ := by
    dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
  have hmb_eq : vanillaEuclidMiniBatchCEGrad witnessSetting (fun _ => u) (vanillaParamsToEuclid θ) =
      vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ) := by
    rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, inv_mul_cancel₀ (by dsimp [witnessSetting, witnessOpt]; norm_num), one_smul]
  have hle := nonvacuousWitnessArch.le_κ_hit_sup 0 θ (fun _ => u) 0 hcorr hm (le_refl 0) zero_le_one
  rw [hstep0, witness_corridorStageMarginGrad_eq θ (fun j p => witness_box_protoZ0_pos hb j p), hmb_eq] at hle
  exact hle.trans (le_max_right 1 _)

lemma witness_hm_dir_affine_lb (s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (hcorr : nonvacuousWitnessArch.StageCorridor s θ) (_ : 0 < nonvacuousWitnessArch.s_pos_of s θ)
    (hm : nonvacuousWitnessArch.stageMarginObs s θ < nonvacuousWitnessArch.γ₀) :
    ∃ (X : Fin witnessSetting.data.n_samples → ℝ) (c_curv : ℝ),
      (∀ u : Fin witnessSetting.data.n_samples, |X u| ≤ witnessSetting.opt.η * max 1 (nonvacuousWitnessArch.κ_hit_sup s)) ∧
      witnessSetting.opt.η * inner ℝ (witnessUDir s θ)
          (vecMean (uniformPoolProb witnessSetting.data.n_samples) (nonvacuousWitnessArch.g_pool_of s θ)) ≤
        ((witnessSetting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witnessSetting.data.n_samples, X u) - c_curv ∧
      ∀ B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples,
        ((witnessSetting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witnessSetting.opt.batchSize, X (B i)) - c_curv ≤
          nonvacuousWitnessArch.stageMarginObs s (vanillaCESGDStep witnessSetting B θ) - nonvacuousWitnessArch.stageMarginObs s θ := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2
  have hnorm_ge2 : (2 : ℝ) ≤ ‖witnessGradM θ‖ := le_of_sq_le_sq (by linarith [(witness_gradM_norm_sq_bounds hb).1]) (norm_nonneg _)
  have hD_lb := witness_gradM_pool_inner_lb hb hm
  refine ⟨fun u => witnessSetting.opt.η * inner ℝ (witnessGradM θ) (-vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ)),
    (1 / 200 : ℝ) ^ 2 * (23 / 10) ^ 2, fun u => witness_sample_gradM_inner_bd θ u hcorr hm, ?_,
    fun B => witness_stageMargin_step_affine θ B hcorr⟩
  have hfeat : nonvacuousWitnessArch.featProj 0 (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)) =
      (19 / 10 : ℝ) • witnessParamToFeat (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)) := rfl
  rw [witness_pool_avg_inner_eq, witness_vecMean_g_pool_eq, hfeat]
  change witnessSetting.opt.η * inner ℝ (‖witnessGradM θ‖⁻¹ • witnessParamToFeat (witnessGradM θ))
      ((19 / 10 : ℝ) • witnessParamToFeat (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ))) ≤ _
  rw [real_inner_smul_left, real_inner_smul_right, witnessParamToFeat_inner]
  have hratio : ‖witnessGradM θ‖⁻¹ * (19 / 10 : ℝ) ≤ 19 / 20 := by rw [← div_eq_inv_mul, div_le_iff₀ (by linarith)]; linarith
  rw [show witnessSetting.opt.η = 1 / 200 from rfl]; nlinarith

lemma witness_hm_self_affine_lb (s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (hcorr : nonvacuousWitnessArch.StageCorridor s θ) (hm : nonvacuousWitnessArch.stageMarginObs s θ < 71 / 100) :
    ∃ (X : Fin witnessSetting.data.n_samples → ℝ) (c_curv : ℝ),
      (∀ u : Fin witnessSetting.data.n_samples, |X u| ≤ witnessSetting.opt.η * max 1 (nonvacuousWitnessArch.κ_hit_sup s)) ∧
      witnessSetting.opt.η * 1 ≤
        ((witnessSetting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witnessSetting.data.n_samples, X u) - c_curv ∧
      ∀ B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples,
        ((witnessSetting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witnessSetting.opt.batchSize, X (B i)) - c_curv ≤
          nonvacuousWitnessArch.stageMarginObs s (vanillaCESGDStep witnessSetting B θ) - nonvacuousWitnessArch.stageMarginObs s θ := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs
  have hD_lb := witness_gradM_pool_inner_lb (witness_boxBounds_of_inBoxCone hcorr.2.2) hm
  refine ⟨fun u => witnessSetting.opt.η * inner ℝ (witnessGradM θ) (-vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ)),
    (1 / 200 : ℝ) ^ 2 * (23 / 10) ^ 2, fun u => witness_sample_gradM_inner_bd θ u hcorr hm, ?_,
    fun B => witness_stageMargin_step_affine θ B hcorr⟩
  rw [witness_pool_avg_inner_eq, show witnessSetting.opt.η = 1 / 200 from rfl]; linarith

lemma witness_hnoisy_affine_ub (θ : VanillaParams witnessSetting.model) (hcorr : nonvacuousWitnessArch.InAllCorridors θ) :
    ∃ X : Fin witnessSetting.data.n_samples → ℝ,
      (∀ u : Fin witnessSetting.data.n_samples, |X u| ≤ witnessSetting.opt.η * max 1 nonvacuousWitnessArch.L_noisy_sup) ∧
      (∀ u : Fin witnessSetting.data.n_samples, u ∉ ({⟨255, by decide⟩} : Finset (Fin 256)) → X u ≤ 0) ∧
      ∀ B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples,
        nonvacuousWitnessArch.m_noisy_of (vanillaCESGDStep witnessSetting B θ) - nonvacuousWitnessArch.m_noisy_of θ ≤
          ((witnessSetting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witnessSetting.opt.batchSize, X (B i)) +
            witnessSetting.opt.η * ((1 / 200 : ℝ) * (23 / 10) ^ 2) := by
  have hb := witness_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hd0 := witness_box_readoutDiff hb 0; have hd1 := witness_box_readoutDiff hb 1
  have hη : 0 < witnessSetting.opt.η := by dsimp [witnessSetting, witnessOpt]; norm_num
  refine ⟨fun u => witnessSetting.opt.η * inner ℝ (witnessGradMNoisy θ)
      (-vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ)), ?_, ?_, ?_⟩
  · intro u; rw [abs_mul, abs_of_pos hη]; refine mul_le_mul_of_nonneg_left ?_ hη.le
    have hstep0 : stepSegmentPoint witnessSetting θ (fun _ => u) 0 = θ := by
      dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
    have hmb_eq : vanillaEuclidMiniBatchCEGrad witnessSetting (fun _ => u) (vanillaParamsToEuclid θ) =
        vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ) := by
      rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, inv_mul_cancel₀ (by dsimp [witnessSetting, witnessOpt]; norm_num), one_smul]
    have hle := nonvacuousWitnessArch.le_L_noisy_sup (by decide) θ (fun _ => u) 0 hcorr (le_refl 0) zero_le_one
    rw [hstep0] at hle
    change |inner ℝ (corridorSubsetMarginGrad witnessSetting witnessNoisyPool 1 0 θ)
        (-vanillaEuclidMiniBatchCEGrad witnessSetting (fun _ => u) (vanillaParamsToEuclid θ))| ≤ _ at hle
    rw [witness_corridorSubsetMarginGrad_noisy_eq θ (fun j => witness_box_protoZ0_pos hb j 2), hmb_eq] at hle
    exact hle.trans (le_max_right 1 _)
  · intro u hu; have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
    have hp_ne2 : witnessProto u ≠ 2 := fun h => hu (Finset.mem_singleton.mpr (Fin.ext ((witness_proto_2_iff u).mp h)))
    have hsq_neg : witnessProtoSignedQ θ (witnessProto u) = -witnessProtoQ θ (witnessProto u) := by
      dsimp [witnessProtoSignedQ]; simp [show (witnessProto u).val ≠ 2 from fun h => hp_ne2 (Fin.ext h)]
    dsimp [vanillaEuclidSampleCEGrad, witnessGradMNoisy]
    rw [hθ_rt, witness_sampleCEGrad_eq_smul_protoGrad θ u (fun j => witness_box_protoZ0_pos hb j (witnessProto u)),
      hsq_neg, inner_neg_left, inner_neg_right, neg_neg, neg_smul, inner_neg_right, real_inner_smul_right,
      witness_inner_linearMarginGrad]
    have hq_pos : 0 < witnessProtoQ θ (witnessProto u) := (witness_q_pos_lt_one θ (witnessProto u)).1.1
    have hzp : ∀ j : Fin 2, 0 < (θ 0).W j 0 * (1 / 2) + (θ 0).b j ∧
        0 < (θ 0).W j 0 * witnessProtoX (witnessProto u) 0 + (θ 0).b j := fun j =>
      ⟨by have hz := witness_box_protoZ0 hb j; dsimp [witnessProtoZ0, witnessProtoX] at hz; linarith [hz.1.1],
       witness_box_protoZ0_pos hb j (witnessProto u)⟩
    have hx_nn : 0 ≤ (1 / 2 : ℝ) * witnessProtoX (witnessProto u) 0 + 1 := by dsimp [witnessProtoX]; split_ifs <;> norm_num
    have h0 := hzp 0; have h1 := hzp 1
    have hD2 : 0 ≤ witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2 := by positivity
    have hD2x : 0 ≤ (witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2) * (1 / 2 * witnessProtoX (witnessProto u) 0 + 1) :=
      mul_nonneg hD2 hx_nn
    have hprod0 : 0 < ((θ 0).W 0 0 * (1 / 2) + (θ 0).b 0) * ((θ 0).W 0 0 * witnessProtoX (witnessProto u) 0 + (θ 0).b 0) :=
      mul_pos h0.1 h0.2
    have hprod1 : 0 < ((θ 0).W 1 0 * (1 / 2) + (θ 0).b 1) * ((θ 0).W 1 0 * witnessProtoX (witnessProto u) 0 + (θ 0).b 1) :=
      mul_pos h1.1 h1.2
    have hpos : 0 < witnessProtoQ θ (witnessProto u) *
        ((witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2) * (1 / 2 * witnessProtoX (witnessProto u) 0 + 1) +
          2 * (((θ 0).W 0 0 * (1 / 2) + (θ 0).b 0) * ((θ 0).W 0 0 * witnessProtoX (witnessProto u) 0 + (θ 0).b 0) +
            ((θ 0).W 1 0 * (1 / 2) + (θ 0).b 1) * ((θ 0).W 1 0 * witnessProtoX (witnessProto u) 0 + (θ 0).b 1)) + 2) :=
      mul_pos hq_pos (by linarith)
    nlinarith
  · intro B; have hseg := witness_seg_coords (hcorr 0) B zero_le_one (le_refl 1)
    have hstep1 : stepSegmentPoint witnessSetting θ B 1 = vanillaCESGDStep witnessSetting B θ := by
      dsimp [stepSegmentPoint]; rw [one_mul, ← witness_euclid_step_eq]; ext i; rfl
    rw [witness_m_noisy_eq _ (fun j => by rw [← hstep1]; linarith [hseg.2.2.2 j 2]),
      witness_m_noisy_eq θ (fun j => witness_box_protoZ0_pos hb j 2), witness_mb_avg_inner_eq]
    set g := vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)
    have hrem_bd : ‖g‖ ^ 2 ≤ (23 / 10 : ℝ) ^ 2 := pow_le_pow_left₀ (norm_nonneg _)
      ((nonvacuousWitnessArch.le_G_corridor_sup (by decide) θ B hcorr).trans witness_G_corridor_sup_le) 2
    have hp0 := witness_protoMargin_step_eq θ B 0
    have hr0 := (abs_le.mp (witness_bilinear_rem_abs_le g (x := witnessProtoX 0 0) (by dsimp [witnessProtoX]; norm_num))).1
    have hgrad_noisy : inner ℝ (witnessGradMNoisy θ) (-g) = -inner ℝ (witnessLinearMarginGrad θ (witnessProtoX 0 0)) (-g) := by
      dsimp [witnessGradMNoisy, witnessProtoX]; rw [inner_neg_left]
    rw [hgrad_noisy]; dsimp only [g] at hr0 hrem_bd ⊢; dsimp [witnessProtoX] at hp0 hr0 ⊢; simp only [mul_neg]; linarith

end
end
end Paper.CoherentFitting
