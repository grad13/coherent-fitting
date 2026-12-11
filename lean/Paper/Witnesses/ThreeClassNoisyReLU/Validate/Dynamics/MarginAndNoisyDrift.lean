module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.ConeAndPhase0Drift
public import Paper.Derived.CorridorSupBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.MarginAndNoisyDrift — Entry, Stage & Noisy Drift

Proves the clean entry margin floor (`m_entry = 5663 / 10000`), explicit bilinear 1-step affine
lower bounds for stage progress (`witness2_hm_dir_affine_lb`) and barrier retention
(`witness2_hm_self_affine_lb`, `M_buf = 3 / 4`, `μ_ret = 1269 / 1000`), and `1 / n_samples`
noisy-margin affine dilution (`witness2_hnoisy_affine_ub`, `noisy_support = {⟨255, by decide⟩}`,
`c_curv_noisy = 51 / 10000`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness2_hm_entry (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (hcorr : witness2Arch.StageCorridor s θ) :
    (5663 / 10000 : ℝ) ≤ witness2Arch.stageMarginObs s θ := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs
  have hb := witness2_cone_box_bounds hcorr.2.2; have hm := witness2_cone_protoMargin hb
  rw [witness2_stageMarginObs_eq θ (witness2_cone_protoZ0_pos hb)]; linarith [hm.1.1, hm.2.1.1]

private lemma witness2_mb_avg_coords_bd {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (B : Fin 64 → Fin 256) :
    let g := vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)
    (∀ j : Fin 2, |g ⟨0, Sum.inl (j, 0)⟩| ≤ 2967 / 10000) ∧
    (∀ j : Fin 2, |g ⟨0, Sum.inr j⟩| ≤ 2067 / 5000) ∧
    (∀ j : Fin 2, |g ⟨1, Sum.inl (0, j)⟩| ≤ 933 / 2500) ∧
    (∀ j : Fin 2, |g ⟨1, Sum.inl (1, j)⟩| ≤ 251 / 1250) ∧
    (∀ j : Fin 2, |g ⟨1, Sum.inl (2, j)⟩ - g ⟨1, Sum.inl (0, j)⟩| ≤ 87 / 100) ∧
    (∀ j : Fin 2, |g ⟨0, Sum.inl (j, 0)⟩ * (1 / 2 : ℝ) + g ⟨0, Sum.inr j⟩| ≤ 55 / 100) := by
  intro g
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have havg : ∀ {f : VanillaParamSpace witness2Setting.model → ℝ} {C : ℝ},
      (∀ u : Fin 256, |f (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ))| ≤ C) →
      (∀ x y : VanillaParamSpace witness2Setting.model, f (x + y) = f x + f y) →
      (∀ (a : ℝ) (x : VanillaParamSpace witness2Setting.model), f (a • x) = a * f x) →
      |f g| ≤ C := fun {f C} hf hadd hsmul => by
    have hg_eq : g = (64 : ℝ)⁻¹ • ∑ m : Fin 64,
        vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ) := by
      dsimp [g]; rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample]
      refine congrArg₂ (· • ·) (by dsimp [witness2Setting, witness2Opt])
        (Finset.sum_congr rfl fun m _ => ?_)
      change vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m)
        (euclidToVanillaParams (vanillaParamsToEuclid θ))) = _
      rw [hθ_rt]
    have hsum_map : ∀ (S : Finset (Fin 64))
        (h : Fin 64 → VanillaParamSpace witness2Setting.model),
        f (∑ m ∈ S, h m) = ∑ m ∈ S, f (h m) := fun S h => by
      classical
      induction S using Finset.induction_on with
      | empty =>
        have h0 : f 0 = 0 := by have := hsmul 0 0; simpa using this
        simpa using h0
      | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, hadd, ih]
    rw [hg_eq, hsmul, hsum_map, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 64⁻¹)]
    calc (64 : ℝ)⁻¹ * |∑ m : Fin 64, f _|
        ≤ (64 : ℝ)⁻¹ * ∑ m : Fin 64, |f _| := mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
      _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
      _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num; ring
  have hcoord : ∀ (idx : VanillaParamIdx witness2Setting.model) {C : ℝ},
      (∀ u : Fin 256, |vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) idx| ≤ C) →
      |g idx| ≤ C := fun idx {C} hf => havg (f := fun v => v idx) hf (fun _ _ => rfl) (fun _ _ => rfl)
  refine ⟨fun j => hcoord _ fun u => (witness2_box_sampleGrad_coords_tight hb u).1 j,
    fun j => hcoord _ fun u => (witness2_box_sampleGrad_coords_tight hb u).2.1 j,
    fun j => hcoord _ fun u => (witness2_box_sampleGrad_coords_tight hb u).2.2.1 j,
    fun j => hcoord _ fun u => (witness2_box_sampleGrad_coords_tight hb u).2.2.2.1 j,
    fun j => havg (f := fun v => v ⟨1, Sum.inl (2, j)⟩ - v ⟨1, Sum.inl (0, j)⟩)
      (fun u => (witness2_box_sampleGrad_coords_tight hb u).2.2.2.2.2.2.2.2.1 j)
      (fun x y => by simp only [PiLp.add_apply]; ring) (fun a x => by simp only [PiLp.smul_apply, smul_eq_mul]; ring),
    fun j => havg (f := fun v => v ⟨0, Sum.inl (j, 0)⟩ * (1 / 2 : ℝ) + v ⟨0, Sum.inr j⟩)
      (fun u => (witness2_box_sampleGrad_coords_tight hb u).2.2.2.2.2.2.2.2.2 j)
      (fun x y => by simp only [PiLp.add_apply]; ring) (fun a x => by simp only [PiLp.smul_apply, smul_eq_mul]; ring)⟩

private lemma witness2_step_protoZ0_pos {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (B : Fin 64 → Fin 256) (j : Fin 2) (p : Fin 3) :
    0 < witness2ProtoZ0 (vanillaCESGDStep witness2Setting B θ) j p := by
  have hg := witness2_mb_avg_coords_bd hb B
  have hcoord : ∀ idx, vanillaParamsToEuclid (vanillaCESGDStep witness2Setting B θ) idx =
      vanillaParamsToEuclid θ idx - (1 / 200 : ℝ) *
        vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) idx := fun idx => by
    rw [witness_euclid_step_eq, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  have hW : (6 / 25 : ℝ) ≤ (vanillaCESGDStep witness2Setting B θ 0).W j 0 := by
    have h1 := hcoord ⟨0, Sum.inl (j, 0)⟩; have hg1 := (abs_le.mp (hg.1 j)).2
    change (vanillaCESGDStep witness2Setting B θ 0).W j 0 =
      (θ 0).W j 0 - (1 / 200 : ℝ) * _ at h1
    linarith [(hb.hW0 j).1]
  have hb0 : (6 / 25 : ℝ) ≤ (vanillaCESGDStep witness2Setting B θ 0).b j := by
    have h1 := hcoord ⟨0, Sum.inr j⟩; have hg1 := (abs_le.mp (hg.2.1 j)).2
    change (vanillaCESGDStep witness2Setting B θ 0).b j =
      (θ 0).b j - (1 / 200 : ℝ) * _ at h1
    linarith [(hb.hb0 j).1]
  dsimp [witness2ProtoZ0, witness2ProtoX]; split_ifs <;> linarith

private lemma witness2_sum_fin13_m (f : Fin 13 → ℝ) :
    ∑ k : Fin 13, f k = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 + f 12 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.isValue]; norm_num; ring

private lemma witness2_protoMargin_step_eq (θ : VanillaParams witness2Setting.model)
    (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples) (c₁ c₂ p : Fin 3) :
    let g := vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)
    let η := witness2Setting.opt.η; let x := witness2ProtoX p 0
    witness2ProtoMargin (vanillaCESGDStep witness2Setting B θ) c₁ c₂ p - witness2ProtoMargin θ c₁ c₂ p =
      η * inner ℝ (witness2LinearMarginGrad θ c₁ c₂ x) (-g) +
      η ^ 2 *
        ((g ⟨1, Sum.inl (c₁, 0)⟩ - g ⟨1, Sum.inl (c₂, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩) +
         (g ⟨1, Sum.inl (c₁, 1)⟩ - g ⟨1, Sum.inl (c₂, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩)) := by
  intro g η x
  have hcoord : ∀ idx, vanillaParamsToEuclid (vanillaCESGDStep witness2Setting B θ) idx =
      vanillaParamsToEuclid θ idx - η * g idx := fun idx => by
    rw [witness_euclid_step_eq, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  rw [inner_neg_right, ← witness2ParamToFeat_inner, PiLp.inner_apply, witness2_sum_fin13_m]
  dsimp [witness2ProtoMargin, witness2ReadoutDiff, witness2ProtoZ0, witness2ParamToFeat]
  have hd0 : (vanillaCESGDStep witness2Setting B θ 1).W c₁ 0 - (vanillaCESGDStep witness2Setting B θ 1).W c₂ 0 =
      ((θ 1).W c₁ 0 - (θ 1).W c₂ 0) - η * (g ⟨1, Sum.inl (c₁, 0)⟩ - g ⟨1, Sum.inl (c₂, 0)⟩) := by
    have h1 := hcoord ⟨1, Sum.inl (c₁, 0)⟩; have h2 := hcoord ⟨1, Sum.inl (c₂, 0)⟩
    change (vanillaCESGDStep witness2Setting B θ 1).W c₁ 0 = (θ 1).W c₁ 0 - η * g ⟨1, Sum.inl (c₁, 0)⟩ at h1
    change (vanillaCESGDStep witness2Setting B θ 1).W c₂ 0 = (θ 1).W c₂ 0 - η * g ⟨1, Sum.inl (c₂, 0)⟩ at h2
    linarith
  have hd1 : (vanillaCESGDStep witness2Setting B θ 1).W c₁ 1 - (vanillaCESGDStep witness2Setting B θ 1).W c₂ 1 =
      ((θ 1).W c₁ 1 - (θ 1).W c₂ 1) - η * (g ⟨1, Sum.inl (c₁, 1)⟩ - g ⟨1, Sum.inl (c₂, 1)⟩) := by
    have h1 := hcoord ⟨1, Sum.inl (c₁, 1)⟩; have h2 := hcoord ⟨1, Sum.inl (c₂, 1)⟩
    change (vanillaCESGDStep witness2Setting B θ 1).W c₁ 1 = (θ 1).W c₁ 1 - η * g ⟨1, Sum.inl (c₁, 1)⟩ at h1
    change (vanillaCESGDStep witness2Setting B θ 1).W c₂ 1 = (θ 1).W c₂ 1 - η * g ⟨1, Sum.inl (c₂, 1)⟩ at h2
    linarith
  have hz0 : (vanillaCESGDStep witness2Setting B θ 0).W 0 0 * x + (vanillaCESGDStep witness2Setting B θ 0).b 0 =
      ((θ 0).W 0 0 * x + (θ 0).b 0) - η * (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩) := by
    have h1 := hcoord ⟨0, Sum.inl (0, 0)⟩; have h2 := hcoord ⟨0, Sum.inr 0⟩
    change (vanillaCESGDStep witness2Setting B θ 0).W 0 0 = (θ 0).W 0 0 - η * g ⟨0, Sum.inl (0, 0)⟩ at h1
    change (vanillaCESGDStep witness2Setting B θ 0).b 0 = (θ 0).b 0 - η * g ⟨0, Sum.inr 0⟩ at h2
    linear_combination x * h1 + h2
  have hz1 : (vanillaCESGDStep witness2Setting B θ 0).W 1 0 * x + (vanillaCESGDStep witness2Setting B θ 0).b 1 =
      ((θ 0).W 1 0 * x + (θ 0).b 1) - η * (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩) := by
    have h1 := hcoord ⟨0, Sum.inl (1, 0)⟩; have h2 := hcoord ⟨0, Sum.inr 1⟩
    change (vanillaCESGDStep witness2Setting B θ 0).W 1 0 = (θ 0).W 1 0 - η * g ⟨0, Sum.inl (1, 0)⟩ at h1
    change (vanillaCESGDStep witness2Setting B θ 0).b 1 = (θ 0).b 1 - η * g ⟨0, Sum.inr 1⟩ at h2
    linear_combination x * h1 + h2
  have hb1 : (vanillaCESGDStep witness2Setting B θ 1).b c₁ - (vanillaCESGDStep witness2Setting B θ 1).b c₂ =
      ((θ 1).b c₁ - (θ 1).b c₂) - η * (g ⟨1, Sum.inr c₁⟩ - g ⟨1, Sum.inr c₂⟩) := by
    have h1 := hcoord ⟨1, Sum.inr c₁⟩; have h2 := hcoord ⟨1, Sum.inr c₂⟩
    change (vanillaCESGDStep witness2Setting B θ 1).b c₁ = (θ 1).b c₁ - η * g ⟨1, Sum.inr c₁⟩ at h1
    change (vanillaCESGDStep witness2Setting B θ 1).b c₂ = (θ 1).b c₂ - η * g ⟨1, Sum.inr c₂⟩ at h2
    linarith
  rw [hd0, hd1, hz0, hz1, hb1]
  fin_cases c₁ <;> fin_cases c₂ <;> simp [witness2ConeIdx, witness2LinearMarginGrad, witness2ReadoutDiff] <;> ring

private lemma witness2_bilinear_rem_01_le {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (B : Fin 64 → Fin 256) {x : ℝ} (hx : |x| ≤ 1) :
    let g := vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)
    |(g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * x + g ⟨0, Sum.inr 0⟩) +
      (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * x + g ⟨0, Sum.inr 1⟩)| ≤ 1 := by
  intro g; have hg := witness2_mb_avg_coords_bd hb B
  have hd : ∀ j : Fin 2, |g ⟨1, Sum.inl (0, j)⟩ - g ⟨1, Sum.inl (1, j)⟩| ≤ 58 / 100 := fun j =>
    (abs_sub _ _).trans (by linarith [hg.2.2.1 j, hg.2.2.2.1 j])
  have hz : ∀ j : Fin 2, |g ⟨0, Sum.inl (j, 0)⟩ * x + g ⟨0, Sum.inr j⟩| ≤ 72 / 100 := fun j =>
    (abs_add_le _ _).trans (by
      rw [abs_mul]; linarith [mul_le_mul (hg.1 j) hx (abs_nonneg x) (by norm_num), hg.2.1 j])
  have hprod : ∀ j : Fin 2,
      |(g ⟨1, Sum.inl (0, j)⟩ - g ⟨1, Sum.inl (1, j)⟩) * (g ⟨0, Sum.inl (j, 0)⟩ * x + g ⟨0, Sum.inr j⟩)| ≤
        (58 / 100 : ℝ) * (72 / 100) := fun j => by
    rw [abs_mul]; exact mul_le_mul (hd j) (hz j) (abs_nonneg _) (by norm_num)
  exact (abs_add_le _ _).trans ((add_le_add (hprod 0) (hprod 1)).trans (by norm_num))

private lemma witness2_mb_avg_inner_eq (θ : VanillaParams witness2Setting.model)
    (v : VanillaParamSpace witness2Setting.model)
    (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples) :
    ((witness2Setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witness2Setting.opt.batchSize,
        witness2Setting.opt.η * inner ℝ v (-vanillaEuclidSampleCEGrad witness2Setting (B i) (vanillaParamsToEuclid θ))) =
      witness2Setting.opt.η * inner ℝ v (-vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)) := by
  rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, inner_neg_right, real_inner_smul_right, inner_sum]
  simp_rw [inner_neg_right, mul_neg, Finset.sum_neg_distrib, ← Finset.mul_sum]; ring

private lemma witness2_pool_avg_inner_eq (θ : VanillaParams witness2Setting.model)
    (v : VanillaParamSpace witness2Setting.model) :
    (witness2Setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witness2Setting.data.n_samples,
        witness2Setting.opt.η * inner ℝ v (-vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ)) =
      witness2Setting.opt.η * inner ℝ v (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) := by
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  dsimp [vanillaEuclidPoolCEGrad, vanillaEuclidSampleCEGrad]; rw [hθ_rt]
  rw [← Finset.mul_sum, inner_neg_right, real_inner_smul_right, inner_sum]
  simp_rw [inner_neg_right, Finset.sum_neg_distrib]; ring

private lemma witness2_stageMargin_step_affine (θ : VanillaParams witness2Setting.model)
    (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples)
    (hcorr : witness2Arch.StageCorridor 0 θ) :
    ((witness2Setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witness2Setting.opt.batchSize,
        witness2Setting.opt.η * inner ℝ (witness2GradM θ)
          (-vanillaEuclidSampleCEGrad witness2Setting (B i) (vanillaParamsToEuclid θ))) -
        (1 / 200 : ℝ) ^ 2 * 1 ≤
      witness2Arch.stageMarginObs 0 (vanillaCESGDStep witness2Setting B θ) - witness2Arch.stageMarginObs 0 θ := by
  have hb := witness2_cone_box_bounds hcorr.2.2
  rw [witness2_stageMarginObs_eq _ (witness2_step_protoZ0_pos hb B),
    witness2_stageMarginObs_eq θ (witness2_cone_protoZ0_pos hb), witness2_mb_avg_inner_eq]
  set g := vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)
  have hr0 := (abs_le.mp (witness2_bilinear_rem_01_le hb B (x := witness2ProtoX 0 0)
    (by dsimp [witness2ProtoX]; norm_num))).1
  have hr1 := (abs_le.mp (witness2_bilinear_rem_01_le hb B (x := witness2ProtoX 1 0)
    (by dsimp [witness2ProtoX]; norm_num))).1
  have hgrad_split : ((128 : ℝ) / 255) • witness2LinearMarginGrad θ 0 1 (witness2ProtoX 0 0) +
      ((127 : ℝ) / 255) • witness2LinearMarginGrad θ 0 1 (witness2ProtoX 1 0) = witness2GradM θ := by
    ext ⟨i, s⟩
    rw [PiLp.add_apply, PiLp.smul_apply, PiLp.smul_apply, smul_eq_mul, smul_eq_mul]
    have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
    rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
      · change Fin 1 at k; obtain rfl : k = 0 := Subsingleton.elim k 0
        dsimp [witness2GradM, witness2LinearMarginGrad, witness2XBarC, witness2ProtoX]; ring
      · dsimp [witness2GradM, witness2LinearMarginGrad]; ring
    · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
      · dsimp [witness2GradM, witness2LinearMarginGrad, witness2XBarC, witness2ProtoX]
        fin_cases c <;> dsimp <;> simp; all_goals norm_num; all_goals ring
      · dsimp [witness2GradM, witness2LinearMarginGrad]; fin_cases c <;> dsimp <;> simp; all_goals norm_num
  have hlin_avg : ((128 : ℝ) * inner ℝ (witness2LinearMarginGrad θ 0 1 (witness2ProtoX 0 0)) (-g) +
      127 * inner ℝ (witness2LinearMarginGrad θ 0 1 (witness2ProtoX 1 0)) (-g)) / 255 =
      inner ℝ (witness2GradM θ) (-g) := by
    rw [← hgrad_split, inner_add_left, real_inner_smul_left, real_inner_smul_left]; ring
  rw [show ((128 : ℝ) * witness2ProtoMargin _ 0 1 0 + 127 * witness2ProtoMargin _ 0 1 1) / 255 -
        ((128 : ℝ) * witness2ProtoMargin θ 0 1 0 + 127 * witness2ProtoMargin θ 0 1 1) / 255 =
      ((128 : ℝ) * (witness2ProtoMargin _ 0 1 0 - witness2ProtoMargin θ 0 1 0) +
        127 * (witness2ProtoMargin _ 0 1 1 - witness2ProtoMargin θ 0 1 1)) / 255 by ring,
    witness2_protoMargin_step_eq θ B 0 1 0, witness2_protoMargin_step_eq θ B 0 1 1]
  have hcombine : ((128 : ℝ) * (witness2Setting.opt.η *
          inner ℝ (witness2LinearMarginGrad θ 0 1 (witness2ProtoX 0 0)) (-g) +
          witness2Setting.opt.η ^ 2 *
            ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witness2ProtoX 0 0 + g ⟨0, Sum.inr 0⟩) +
             (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witness2ProtoX 0 0 + g ⟨0, Sum.inr 1⟩))) +
        127 * (witness2Setting.opt.η *
          inner ℝ (witness2LinearMarginGrad θ 0 1 (witness2ProtoX 1 0)) (-g) +
          witness2Setting.opt.η ^ 2 *
            ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witness2ProtoX 1 0 + g ⟨0, Sum.inr 0⟩) +
             (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witness2ProtoX 1 0 + g ⟨0, Sum.inr 1⟩)))) / 255 =
      witness2Setting.opt.η * inner ℝ (witness2GradM θ) (-g) + witness2Setting.opt.η ^ 2 * (((128 : ℝ) *
        ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witness2ProtoX 0 0 + g ⟨0, Sum.inr 0⟩) +
         (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witness2ProtoX 0 0 + g ⟨0, Sum.inr 1⟩)) +
        127 * ((g ⟨1, Sum.inl (0, 0)⟩ - g ⟨1, Sum.inl (1, 0)⟩) * (g ⟨0, Sum.inl (0, 0)⟩ * witness2ProtoX 1 0 + g ⟨0, Sum.inr 0⟩) +
         (g ⟨1, Sum.inl (0, 1)⟩ - g ⟨1, Sum.inl (1, 1)⟩) * (g ⟨0, Sum.inl (1, 0)⟩ * witness2ProtoX 1 0 + g ⟨0, Sum.inr 1⟩))) / 255) := by
    rw [← hlin_avg]; ring
  rw [hcombine, show witness2Setting.opt.η = 1 / 200 from rfl]; nlinarith

private lemma witness2_sample_gradM_inner_bd (θ : VanillaParams witness2Setting.model) (u : Fin 256)
    (hcorr : witness2Arch.StageCorridor 0 θ) (hm : witness2Arch.stageMarginObs 0 θ < witness2Arch.γ₀) :
    |witness2Setting.opt.η * inner ℝ (witness2GradM θ)
        (-vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ))| ≤
      witness2Setting.opt.η * max 1 (witness2Arch.κ_hit_sup 0) := by
  have hb := witness2_cone_box_bounds hcorr.2.2
  have hη : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  rw [abs_mul, abs_of_pos hη]; refine mul_le_mul_of_nonneg_left ?_ hη.le
  have hstep0 : stepSegmentPoint witness2Setting θ (fun _ => u) 0 = θ := by
    dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
  have hmb_eq : vanillaEuclidMiniBatchCEGrad witness2Setting (fun _ => u) (vanillaParamsToEuclid θ) =
      vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ) := by
    rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
      inv_mul_cancel₀ (by dsimp [witness2Setting, witness2Opt]; norm_num), one_smul]
  have hle := witness2Arch.le_κ_hit_sup 0 θ (fun _ => u) 0 hcorr hm (le_refl 0) zero_le_one
  rw [hstep0, witness2_corridorStageMarginGrad_eq θ (witness2_cone_protoZ0_pos hb), hmb_eq] at hle
  exact hle.trans (le_max_right 1 _)

lemma witness2_hm_dir_affine_lb (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (hcorr : witness2Arch.StageCorridor s θ) (_ : 0 < witness2Arch.s_pos_of s θ)
    (hm : witness2Arch.stageMarginObs s θ < witness2Arch.γ₀) :
    ∃ (X : Fin witness2Setting.data.n_samples → ℝ) (c_curv : ℝ),
      (∀ u : Fin witness2Setting.data.n_samples, |X u| ≤ witness2Setting.opt.η * max 1 (witness2Arch.κ_hit_sup s)) ∧
      witness2Setting.opt.η * inner ℝ (witness2UDir s θ)
          (vecMean (uniformPoolProb witness2Setting.data.n_samples) (witness2Arch.g_pool_of s θ)) ≤
        ((witness2Setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witness2Setting.data.n_samples, X u) - c_curv ∧
      ∀ B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples,
        ((witness2Setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witness2Setting.opt.batchSize, X (B i)) - c_curv ≤
          witness2Arch.stageMarginObs s (vanillaCESGDStep witness2Setting B θ) - witness2Arch.stageMarginObs s θ := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs
  have hb := witness2_cone_box_bounds hcorr.2.2
  have hnorm_ge : (2034 / 1000 : ℝ) ≤ ‖witness2GradM θ‖ :=
    le_of_sq_le_sq (by linarith [(witness2_gradM_norm_sq_bounds hb).1]) (norm_nonneg _)
  have hD_lb := witness2_gradM_pool_inner_lb hb hm
  refine ⟨fun u => witness2Setting.opt.η * inner ℝ (witness2GradM θ)
      (-vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ)),
    (1 / 200 : ℝ) ^ 2 * 1, fun u => witness2_sample_gradM_inner_bd θ u hcorr hm, ?_,
    fun B => witness2_stageMargin_step_affine θ B hcorr⟩
  have hfeat : witness2Arch.featProj 0 (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) =
      (19 / 10 : ℝ) • witness2ParamToFeat (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) := rfl
  rw [witness2_pool_avg_inner_eq, witness2_vecMean_g_pool_eq, hfeat]
  change witness2Setting.opt.η * inner ℝ (‖witness2GradM θ‖⁻¹ • witness2ParamToFeat (witness2GradM θ))
      ((19 / 10 : ℝ) • witness2ParamToFeat (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ))) ≤ _
  rw [real_inner_smul_left, real_inner_smul_right, witness2ParamToFeat_inner]
  have hratio : ‖witness2GradM θ‖⁻¹ * (19 / 10 : ℝ) ≤ 1900 / 2034 := by
    rw [← div_eq_inv_mul, div_le_iff₀ (by linarith)]; linarith
  rw [show witness2Setting.opt.η = 1 / 200 from rfl]; nlinarith

lemma witness2_hm_self_affine_lb (s : Fin 1) (θ : VanillaParams witness2Setting.model)
    (hcorr : witness2Arch.StageCorridor s θ) (hm : witness2Arch.stageMarginObs s θ < (3 / 4 : ℝ)) :
    ∃ (X : Fin witness2Setting.data.n_samples → ℝ) (c_curv : ℝ),
      (∀ u : Fin witness2Setting.data.n_samples, |X u| ≤ witness2Setting.opt.η * max 1 (witness2Arch.κ_hit_sup s)) ∧
      witness2Setting.opt.η * (1269 / 1000 : ℝ) ≤
        ((witness2Setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witness2Setting.data.n_samples, X u) - c_curv ∧
      ∀ B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples,
        ((witness2Setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witness2Setting.opt.batchSize, X (B i)) - c_curv ≤
          witness2Arch.stageMarginObs s (vanillaCESGDStep witness2Setting B θ) - witness2Arch.stageMarginObs s θ := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs
  have hD_lb := witness2_gradM_pool_inner_lb (witness2_cone_box_bounds hcorr.2.2) hm
  refine ⟨fun u => witness2Setting.opt.η * inner ℝ (witness2GradM θ)
      (-vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ)),
    (1 / 200 : ℝ) ^ 2 * 1, fun u => witness2_sample_gradM_inner_bd θ u hcorr hm, ?_,
    fun B => witness2_stageMargin_step_affine θ B hcorr⟩
  rw [witness2_pool_avg_inner_eq, show witness2Setting.opt.η = 1 / 200 from rfl]; linarith

lemma witness2_hnoisy_affine_ub (θ : VanillaParams witness2Setting.model) (hcorr : witness2Arch.InAllCorridors θ) :
    ∃ X : Fin witness2Setting.data.n_samples → ℝ,
      (∀ u : Fin witness2Setting.data.n_samples, |X u| ≤ witness2Setting.opt.η * max 1 witness2Arch.L_noisy_sup) ∧
      (∀ u : Fin witness2Setting.data.n_samples, u ∉ ({⟨255, by decide⟩} : Finset (Fin 256)) → X u ≤ 0) ∧
      ∀ B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples,
        witness2Arch.m_noisy_of (vanillaCESGDStep witness2Setting B θ) - witness2Arch.m_noisy_of θ ≤
          ((witness2Setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witness2Setting.opt.batchSize, X (B i)) +
            witness2Setting.opt.η * (51 / 10000 : ℝ) := by
  have hb := witness2_cone_box_bounds (hcorr 0).2.2
  have hd0 := witness2_cone_readoutDiff hb 0; have hd1 := witness2_cone_readoutDiff hb 1
  have hη : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  refine ⟨fun u => witness2Setting.opt.η * inner ℝ (witness2GradMNoisy θ)
      (-vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ)), ?_, ?_, ?_⟩
  · intro u; rw [abs_mul, abs_of_pos hη]; refine mul_le_mul_of_nonneg_left ?_ hη.le
    have hstep0 : stepSegmentPoint witness2Setting θ (fun _ => u) 0 = θ := by
      dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
    have hmb_eq : vanillaEuclidMiniBatchCEGrad witness2Setting (fun _ => u) (vanillaParamsToEuclid θ) =
        vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ) := by
      rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
        inv_mul_cancel₀ (by dsimp [witness2Setting, witness2Opt]; norm_num), one_smul]
    have hle := witness2Arch.le_L_noisy_sup (by decide) θ (fun _ => u) 0 hcorr (le_refl 0) zero_le_one
    rw [hstep0] at hle
    change |inner ℝ (corridorSubsetMarginGrad witness2Setting witness2NoisyPool 2 0 θ)
        (-vanillaEuclidMiniBatchCEGrad witness2Setting (fun _ => u) (vanillaParamsToEuclid θ))| ≤ _ at hle
    rw [witness2_corridorSubsetMarginGrad_noisy_eq θ (fun j => witness2_cone_protoZ0_pos hb j 2), hmb_eq] at hle
    exact hle.trans (le_max_right 1 _)
  · intro u hu; have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
    have hp_ne2 : (witness2Proto u).val ≠ 2 := fun h =>
      hu (Finset.mem_singleton.mpr (Fin.ext ((witness2_proto_2_iff u).mp (Fin.ext h))))
    have hgrad_neg : witness2LinearMarginGrad θ 2 0 (1 / 2) = -witness2LinearMarginGrad θ 0 2 (1 / 2) := by
      ext ⟨i, s⟩; rw [PiLp.neg_apply]
      have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
      rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
      · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j <;>
          · dsimp [witness2LinearMarginGrad, witness2ReadoutDiff]; simp; try ring
      · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c <;>
          · dsimp [witness2LinearMarginGrad]; fin_cases c <;> dsimp <;> simp
    dsimp [vanillaEuclidSampleCEGrad, witness2GradMNoisy]
    have hcomm : inner ℝ (witness2LinearMarginGrad θ 0 2 (1 / 2))
          (witness2LinearMarginGrad θ 0 1 (witness2ProtoX (witness2Proto u) 0)) =
        inner ℝ (witness2LinearMarginGrad θ 0 1 (witness2ProtoX (witness2Proto u) 0))
          (witness2LinearMarginGrad θ 0 2 (1 / 2)) := real_inner_comm _ _
    rw [hθ_rt, witness2_sampleCEGrad_eq θ u (fun j => witness2_cone_protoZ0_pos hb j (witness2Proto u)),
      witness2_linearCombo_proto_eq θ (witness2Proto u), ite_eq_right hp_ne2, neg_neg, hgrad_neg, inner_neg_left,
      inner_add_right, real_inner_smul_right, real_inner_smul_right, hcomm,
      (witness2_inner_linearMarginGrad_01 θ (witness2ProtoX (witness2Proto u) 0) (1 / 2)).2.1,
      witness2_inner_linearMarginGrad_02_02]
    have hp1_pos : 0 < witness2ProtoProb θ 1 (witness2Proto u) := (witness2_prob_pos_lt_one θ _).1 1 |>.1
    have hp2_pos : 0 < witness2ProtoProb θ 2 (witness2Proto u) := (witness2_prob_pos_lt_one θ _).1 2 |>.1
    have hzp : ∀ j : Fin 2, 0 < (θ 0).W j 0 * (1 / 2) + (θ 0).b j ∧
        0 < (θ 0).W j 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b j := fun j =>
      ⟨by have hz := witness2_cone_protoZ0 hb j; dsimp [witness2ProtoZ0, witness2ProtoX] at hz; linarith [hz.1.1],
       witness2_cone_protoZ0_pos hb j (witness2Proto u)⟩
    have hx_nn : 0 ≤ witness2ProtoX (witness2Proto u) 0 * (1 / 2) + 1 := by dsimp [witness2ProtoX]; split_ifs <;> norm_num
    have h0 := hzp 0; have h1 := hzp 1
    have hprod01 : 0 ≤ witness2ReadoutDiff θ 0 1 0 * witness2ReadoutDiff θ 0 2 0 +
        witness2ReadoutDiff θ 0 1 1 * witness2ReadoutDiff θ 0 2 1 := by
      nlinarith [hd0.1.1, hd0.2.1.1, hd1.1.1, hd1.2.1.1]
    have hip1 : 0 ≤ (witness2ReadoutDiff θ 0 1 0 * witness2ReadoutDiff θ 0 2 0 +
        witness2ReadoutDiff θ 0 1 1 * witness2ReadoutDiff θ 0 2 1) *
        (witness2ProtoX (witness2Proto u) 0 * (1 / 2) + 1) +
        (((θ 0).W 0 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b 0) * ((θ 0).W 0 0 * (1 / 2) + (θ 0).b 0) +
         ((θ 0).W 1 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b 1) * ((θ 0).W 1 0 * (1 / 2) + (θ 0).b 1) + 1) := by
      nlinarith [hprod01, hx_nn, h0.1, h0.2, h1.1, h1.2]
    have hip2 : 0 ≤ (witness2ReadoutDiff θ 0 2 0 ^ 2 + witness2ReadoutDiff θ 0 2 1 ^ 2) * ((1 / 2 : ℝ) *
        witness2ProtoX (witness2Proto u) 0 + 1) +
        2 * (((θ 0).W 0 0 * (1 / 2) + (θ 0).b 0) * ((θ 0).W 0 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b 0) +
          ((θ 0).W 1 0 * (1 / 2) + (θ 0).b 1) * ((θ 0).W 1 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b 1) + 1) := by
      nlinarith [sq_nonneg (witness2ReadoutDiff θ 0 2 0), sq_nonneg (witness2ReadoutDiff θ 0 2 1),
        hx_nn, h0.1, h0.2, h1.1, h1.2]
    nlinarith
  · intro B; have hg := witness2_mb_avg_coords_bd hb B
    rw [witness2_m_noisy_eq _ (fun j => witness2_step_protoZ0_pos hb B j 2),
      witness2_m_noisy_eq θ (fun j => witness2_cone_protoZ0_pos hb j 2), witness2_mb_avg_inner_eq]
    have hflip : ∀ θ' : VanillaParams witness2Setting.model, -witness2ProtoMargin θ' 0 2 0 = witness2ProtoMargin θ' 2 0 0 :=
      fun _ => by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
    rw [hflip, hflip, witness2_protoMargin_step_eq θ B 2 0 0]
    set g := vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)
    have hx0 : witness2ProtoX 0 0 = 1 / 2 := by dsimp [witness2ProtoX]
    rw [hx0]
    have hrem : |((g ⟨1, Sum.inl (2, 0)⟩ - g ⟨1, Sum.inl (0, 0)⟩) *
          (g ⟨0, Sum.inl (0, 0)⟩ * (1 / 2 : ℝ) + g ⟨0, Sum.inr 0⟩) +
        (g ⟨1, Sum.inl (2, 1)⟩ - g ⟨1, Sum.inl (0, 1)⟩) *
          (g ⟨0, Sum.inl (1, 0)⟩ * (1 / 2 : ℝ) + g ⟨0, Sum.inr 1⟩))| ≤ 957 / 1000 := by
      have h0 : |(g ⟨1, Sum.inl (2, 0)⟩ - g ⟨1, Sum.inl (0, 0)⟩) *
          (g ⟨0, Sum.inl (0, 0)⟩ * (1 / 2 : ℝ) + g ⟨0, Sum.inr 0⟩)| ≤ (87 / 100 : ℝ) * (55 / 100) := by
        rw [abs_mul]; exact mul_le_mul (hg.2.2.2.2.1 0) (hg.2.2.2.2.2 0) (abs_nonneg _) (by norm_num)
      have h1 : |(g ⟨1, Sum.inl (2, 1)⟩ - g ⟨1, Sum.inl (0, 1)⟩) *
          (g ⟨0, Sum.inl (1, 0)⟩ * (1 / 2 : ℝ) + g ⟨0, Sum.inr 1⟩)| ≤ (87 / 100 : ℝ) * (55 / 100) := by
        rw [abs_mul]; exact mul_le_mul (hg.2.2.2.2.1 1) (hg.2.2.2.2.2 1) (abs_nonneg _) (by norm_num)
      exact (abs_add_le _ _).trans (by linarith)
    have hr_ub := (abs_le.mp hrem).2
    dsimp only [witness2GradMNoisy]
    linarith

end
end
end Paper.CoherentFitting
