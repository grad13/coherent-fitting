module

public import Paper.Witnesses.TwoClassTanh.Validate.Corridor.TransversePoincareBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Corridor.SupremumBounds — Tight Corridor Supremum Bounds

Proves the exact `spec_twoclass_tanh.py` corridor supremum bounds for `tanhArch`:
`G_corridor_sup ≤ 3772317/1000000`, `κ_hit_sup 0 ≤ 27291/2000`, `κ_pre_sup 0 ≤ 153229/10000`,
`L_noisy_sup ≤ 5871/400`, `BddAbove` and `L_trans_sup 0 ≤ 1523/250`, and `M_frob_sq_sup`
double-suppression SNR cap `≤ 1559/1250`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: `G_corridor_sup` & Kernel Inner-Product Bounds -/

lemma tanh_G_corridor_sup_le : tanhArch.G_corridor_sup ≤ 3772317 / 1000000 :=
  tanhArch.G_corridor_sup_le (by norm_num) fun θ B hcorr => by
    have ha := tanh_box_analytic (tanh_boxBounds_of_inBoxCone (hcorr 0).2.2)
    rw [tanh_euclidMiniBatchCEGrad_eq_avg]
    exact tanh_avg_euclid_norm_le (fun u => vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ)) B
      fun u => by rw [tanh_sampleCEGrad_eq_smul_protoGrad]; exact tanh_box_protoGrad_norm_le ha _

private lemma tanh_kernel_inner_le {θ₁ θ₂ : VanillaParams tanhSetting.model}
    (hs1 : TanhSegAnalytic θ₁) (ha2 : TanhBoxAnalytic θ₂) (p₁ p₂ : Fin 3)
    {h1_u h2_u : ℝ} (hh1 : ∀ j, tanhProtoH0 θ₁ j p₁ ≤ h1_u)
    (hh2 : ∀ j, tanhProtoH0 θ₂ j p₂ ≤ h2_u) :
    |inner ℝ (tanhProtoMarginGrad θ₁ p₁) (tanhProtoMarginGrad θ₂ p₂)| ≤
      2 + 4 * h1_u * h2_u +
        (1 + (tanhProtoX p₁ 0 * tanhProtoX p₂ 0 + tanhProtoX p₁ 1 * tanhProtoX p₂ 1)) * 2 *
          (39671 / 25000) * (101 / 64) *
          (if p₁.val = 1 then (9919381 / 10000000 : ℝ) else 9926273 / 10000000) *
          (if p₂.val = 1 then (49430017 / 50000000 : ℝ) else 24745111 / 25000000) := by
  rw [tanh_protoMarginGrad_inner_eq]
  have hdot : 0 ≤ 1 + (tanhProtoX p₁ 0 * tanhProtoX p₂ 0 + tanhProtoX p₁ 1 * tanhProtoX p₂ 1) := by
    rcases tanh_fin3_cases p₁ with rfl | rfl | rfl <;>
      rcases tanh_fin3_cases p₂ with rfl | rfl | rfl <;>
      dsimp [tanhProtoX] <;> norm_num
  have h1 : 0 ≤ 2 + 2 * (tanhProtoH0 θ₁ 0 p₁ * tanhProtoH0 θ₂ 0 p₂ + tanhProtoH0 θ₁ 1 p₁ * tanhProtoH0 θ₂ 1 p₂) +
      (1 + (tanhProtoX p₁ 0 * tanhProtoX p₂ 0 + tanhProtoX p₁ 1 * tanhProtoX p₂ 1)) *
        (tanhReadoutDiff θ₁ 0 * tanhReadoutDiff θ₂ 0 * tanhProtoS0 θ₁ 0 p₁ * tanhProtoS0 θ₂ 0 p₂ +
          tanhReadoutDiff θ₁ 1 * tanhReadoutDiff θ₂ 1 * tanhProtoS0 θ₁ 1 p₁ * tanhProtoS0 θ₂ 1 p₂) := by
    have hq0 := mul_nonneg (mul_nonneg (mul_nonneg (hs1.hd_pos 0).le (ha2.hd_pos 0).le) (hs1.hs_nn 0 p₁)) (ha2.hs_nn 0 p₂)
    have hq1 := mul_nonneg (mul_nonneg (mul_nonneg (hs1.hd_pos 1).le (ha2.hd_pos 1).le) (hs1.hs_nn 1 p₁)) (ha2.hs_nn 1 p₂)
    linarith [mul_nonneg (hs1.hh_nn 0 p₁) (ha2.hh_nn 0 p₂),
      mul_nonneg (hs1.hh_nn 1 p₁) (ha2.hh_nn 1 p₂), mul_nonneg hdot (add_nonneg hq0 hq1)]
  rw [abs_of_nonneg h1]
  have hh0 := mul_le_mul (hh1 0) (hh2 0) (ha2.hh_nn 0 p₂) (by linarith [hs1.hh_nn 0 p₁, hh1 0])
  have hh1' := mul_le_mul (hh1 1) (hh2 1) (ha2.hh_nn 1 p₂) (by linarith [hs1.hh_nn 1 p₁, hh1 1])
  have hds : ∀ j, tanhReadoutDiff θ₁ j * tanhReadoutDiff θ₂ j * tanhProtoS0 θ₁ j p₁ * tanhProtoS0 θ₂ j p₂ ≤
      (39671 / 25000 : ℝ) * (101 / 64) *
        (if p₁.val = 1 then (9919381 / 10000000 : ℝ) else 9926273 / 10000000) *
        (if p₂.val = 1 then (49430017 / 50000000 : ℝ) else 24745111 / 25000000) := fun j =>
    mul_le_mul (mul_le_mul (mul_le_mul (hs1.hd_le j) (ha2.hd_le j) (ha2.hd_pos j).le (by norm_num))
      (hs1.hs_le j p₁) (hs1.hs_nn j p₁) (by norm_num)) (ha2.hs_le j p₂) (ha2.hs_nn j p₂) (by split_ifs <;> norm_num)
  nlinarith [hds 0, hds 1]

private lemma tanh_avg_inner_grad_le (v : VanillaParamSpace tanhSetting.model)
    (θ : VanillaParams tanhSetting.model) (B : Fin 64 → Fin 256) {C : ℝ}
    (hsamp : ∀ u : Fin 256, |inner ℝ v (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ))| ≤ C) :
    |inner ℝ v (-vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))| ≤ C := by
  rw [inner_neg_right, abs_neg, tanh_euclidMiniBatchCEGrad_eq_avg, real_inner_smul_right, inner_sum]
  exact tanh_avg_abs_le (fun u => inner ℝ v (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ))) B hsamp

private lemma tanh_clean_kernel_sample_le {θ θt : VanillaParams tanhSetting.model}
    (hs : TanhSegAnalytic θt) (ha : TanhBoxAnalytic θ)
    {h0t h1t h0b h1b h2b C : ℝ}
    (hh0t : ∀ j, tanhProtoH0 θt j 0 ≤ h0t) (hh1t : ∀ j, tanhProtoH0 θt j 1 ≤ h1t)
    (hhb : ∀ (j : Fin 2) (p : Fin 3),
      tanhProtoH0 θ j p ≤ if p.val = 0 then h0b else if p.val = 1 then h1b else h2b)
    (hC0 : (46833631 / 100000000 : ℝ) *
      ((128 / 255 : ℝ) * (2 + 4 * h0t * h0b + (8193 / 4096) * 2 * (39671 / 25000) * (101 / 64) *
        (9926273 / 10000000) * (24745111 / 25000000)) +
       (127 / 255 : ℝ) * (2 + 4 * h1t * h0b + (9215 / 4096) * 2 * (39671 / 25000) * (101 / 64) *
        (9919381 / 10000000) * (24745111 / 25000000))) ≤ C)
    (hC1 : (11640781 / 25000000 : ℝ) *
      ((128 / 255 : ℝ) * (2 + 4 * h0t * h1b + (9215 / 4096) * 2 * (39671 / 25000) * (101 / 64) *
        (9926273 / 10000000) * (49430017 / 50000000)) +
       (127 / 255 : ℝ) * (2 + 4 * h1t * h1b + (10497 / 4096) * 2 * (39671 / 25000) * (101 / 64) *
        (9919381 / 10000000) * (49430017 / 50000000))) ≤ C)
    (hC2 : (97555271 / 100000000 : ℝ) *
      ((128 / 255 : ℝ) * (2 + 4 * h0t * h2b + (8193 / 4096) * 2 * (39671 / 25000) * (101 / 64) *
        (9926273 / 10000000) * (24745111 / 25000000)) +
       (127 / 255 : ℝ) * (2 + 4 * h1t * h2b + (9215 / 4096) * 2 * (39671 / 25000) * (101 / 64) *
        (9919381 / 10000000) * (24745111 / 25000000))) ≤ C)
    (u : Fin 256) :
    |inner ℝ (tanhGradM θt) (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ))| ≤ C := by
  rw [tanh_sampleCEGrad_eq_smul_protoGrad, real_inner_smul_right, inner_add_left,
    real_inner_smul_left, real_inner_smul_left, abs_mul]
  generalize tanhProto u = p
  have h0 := tanh_kernel_inner_le hs ha 0 p hh0t (fun j => hhb j p)
  have h1 := tanh_kernel_inner_le hs ha 1 p hh1t (fun j => hhb j p)
  have htri : |(128 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θt 0) (tanhProtoMarginGrad θ p) +
      (127 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θt 1) (tanhProtoMarginGrad θ p)| ≤
      (128 / 255 : ℝ) * |inner ℝ (tanhProtoMarginGrad θt 0) (tanhProtoMarginGrad θ p)| +
      (127 / 255 : ℝ) * |inner ℝ (tanhProtoMarginGrad θt 1) (tanhProtoMarginGrad θ p)| :=
    (abs_add_le _ _).trans (by
      rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 128 / 255),
        abs_of_pos (by norm_num : (0 : ℝ) < 127 / 255)])
  have hmul := mul_le_mul (ha.hq_abs p)
    (htri.trans (add_le_add (mul_le_mul_of_nonneg_left h0 (by norm_num))
      (mul_le_mul_of_nonneg_left h1 (by norm_num))))
    (abs_nonneg _) (by split_ifs <;> norm_num)
  rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
    dsimp [tanhProtoX] at hmul <;> norm_num at hmul <;>
    [linarith [hmul, hC0]; linarith [hmul, hC1]; linarith [hmul, hC2]]

/-! ## Section 2: `κ_pre_sup`, `L_noisy_sup`, `κ_hit_sup`, `L_trans_sup` & Poincaré Cap -/

lemma tanh_kappa_pre_sup_le : tanhArch.κ_pre_sup 0 ≤ 153229 / 10000 := by
  refine tanhArch.κ_pre_sup_le 0 (by norm_num) fun θ B t hcorr ht0 ht1 => ?_
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2; have ha := tanh_box_analytic hb
  set θt := stepSegmentPoint tanhSetting θ B t; rw [tanh_corridorStageMarginGrad_eq θt]
  exact tanh_avg_inner_grad_le (tanhGradM θt) θ B
    (tanh_clean_kernel_sample_le (tanh_seg_analytic hb ha B ht0 ht1).1 ha
      (h0t := 4481409 / 5000000) (h1t := 144777 / 156250)
      (h0b := 8932427 / 10000000) (h1b := 92410827 / 100000000) (h2b := 8932427 / 10000000)
      (fun j => by have h := (tanh_seg_analytic hb ha B ht0 ht1).1.hh_le j 0; norm_num at h; exact h)
      (fun j => by have h := (tanh_seg_analytic hb ha B ht0 ht1).1.hh_le j 1; norm_num at h; exact h)
      (fun j p => by
        have h := ha.hh_le j p
        rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num at h ⊢ <;> exact h)
      (by norm_num) (by norm_num) (by norm_num))

lemma tanh_L_noisy_sup_le : tanhArch.L_noisy_sup ≤ 5871 / 400 := by
  refine tanhArch.L_noisy_sup_le (by norm_num) fun θ B t hcorr ht0 ht1 => ?_
  have hb := tanh_boxBounds_of_inBoxCone (hcorr 0).2.2; have ha := tanh_box_analytic hb
  set θt := stepSegmentPoint tanhSetting θ B t
  have hs := (tanh_seg_analytic hb ha B ht0 ht1).1
  change |inner ℝ (corridorSubsetMarginGrad tanhSetting tanhNoisyPool 1 0 θt)
    (-vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))| ≤ _
  rw [tanh_corridorSubsetMarginGrad_noisy_eq θt]
  refine tanh_avg_inner_grad_le (tanhGradMNoisy θt) θ B fun u => ?_
  rw [tanh_sampleCEGrad_eq_smul_protoGrad, real_inner_smul_right, inner_neg_left, mul_neg, abs_neg, abs_mul]
  generalize tanhProto u = p
  have hmul := mul_le_mul (ha.hq_abs p)
    (tanh_kernel_inner_le hs ha 2 p (fun j => hs.hh_le j 2) (fun j => ha.hh_le j p))
    (abs_nonneg _) (by split_ifs <;> norm_num)
  rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
    dsimp [tanhProtoX] at hmul <;> norm_num at hmul <;> linarith

lemma tanh_kappa_hit_sup_le : tanhArch.κ_hit_sup 0 ≤ 27291 / 2000 := by
  refine tanhArch.κ_hit_sup_le 0 (by norm_num) fun θ B t hcorr hm_lt ht0 ht1 => ?_
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2; have ha := tanh_box_analytic hb
  have htube : ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)‖ ≤ 1 / 100 := by
    have ht := hcorr.2.1
    change ‖Paper.Math.DynamicEoS.orthComplProj (tanhArch.U 0) (vanillaParamsToEuclid θ)‖ ≤ 1 / 100 at ht
    rwa [tanh_arch_U0_eq] at ht
  have heps_h : ∀ (j : Fin 2) (p : Fin 3), |tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p| ≤ 11374533 / 500000000 :=
    fun _ p => by
      refine (witness_tanh_one_lip _ _).trans ?_
      rw [← sq_le_sq₀ (abs_nonneg _) (by norm_num), sq_abs]
      have hzd := tanh_tube_z_diff_sq_le θ p
      have hx_le : 1 + (tanhProtoX p 0) ^ 2 + (tanhProtoX p 1) ^ 2 ≤ 1 + (63 / 50 : ℝ) ^ 2 := by
        rcases tanh_fin3_cases p with rfl | rfl | rfl <;> dsimp [tanhProtoX] <;> norm_num
      have hr0 : (((θ 0).W 0 0 - (θ 0).W 1 0) / 2) ^ 2 + (((θ 0).W 0 1 - (θ 0).W 1 1) / 2) ^ 2 +
          (((θ 0).b 0 - (θ 0).b 1) / 2) ^ 2 ≤ (1 / 2 : ℝ) * (1 / 100 : ℝ) ^ 2 := by
        nlinarith [hzd.1, pow_le_pow_left₀ (norm_nonneg _) htube 2,
          sq_nonneg (((θ 1).W 0 0 - (θ 1).W 0 1) / 2), sq_nonneg (((θ 1).W 1 0 - (θ 1).W 1 1) / 2)]
      exact (hzd.2.trans (mul_le_mul (mul_le_mul_of_nonneg_left hx_le (by norm_num)) hr0
        (by positivity) (by norm_num))).trans (by norm_num)
  have hm_eq := tanh_stageMarginObs_eq θ; have hm_box := tanh_box_protoMargin hb
  have hm0_lt : tanhProtoMargin θ 0 < 1 / 2 := by
    have hγ : tanhArch.γ₀ = 1 / 2 := rfl; nlinarith [hm_box.2.2.1]
  have hm1_lt : tanhProtoMargin θ 1 < 8761139 / 10000000 := by
    have hγ : tanhArch.γ₀ = 1 / 2 := rfl; linarith [ha.hm0_lo]
  have hh0_sat : ∀ j, tanhProtoH0 θ j 0 ≤ 1556873 / 5000000 := fun j => by
    have hsum : (15 / 16 : ℝ) * (tanhProtoH0 θ 0 0 + tanhProtoH0 θ 1 0) - 1 / 16 ≤ tanhProtoMargin θ 0 := by
      dsimp [tanhProtoMargin]
      nlinarith [(tanh_box_readoutDiff hb 0).1, (tanh_box_readoutDiff hb 1).1,
        ha.hh_nn 0 0, ha.hh_nn 1 0, hb.hb1_diff]
    have hdiff := abs_le.mp (heps_h j 0); rcases witness_fin2_cases j with rfl | rfl <;> linarith
  have hh1_sat : ∀ j, tanhProtoH0 θ j 1 ≤ 5119687 / 10000000 := fun j => by
    have hsum : (15 / 16 : ℝ) * (tanhProtoH0 θ 0 1 + tanhProtoH0 θ 1 1) - 1 / 16 ≤ tanhProtoMargin θ 1 := by
      dsimp [tanhProtoMargin]
      nlinarith [(tanh_box_readoutDiff hb 0).1, (tanh_box_readoutDiff hb 1).1,
        ha.hh_nn 0 1, ha.hh_nn 1 1, hb.hb1_diff]
    have hdiff := abs_le.mp (heps_h j 1); rcases witness_fin2_cases j with rfl | rfl <;> linarith
  set θt := stepSegmentPoint tanhSetting θ B t
  have hseg := tanh_seg_analytic hb ha B ht0 ht1
  rw [tanh_corridorStageMarginGrad_eq θt]
  exact tanh_avg_inner_grad_le (tanhGradM θt) θ B
    (tanh_clean_kernel_sample_le hseg.1 ha
      (h0t := 1556873 / 5000000 + 30481734375 / 2000000000000)
      (h1t := 5119687 / 10000000 + 34291484375 / 2000000000000)
      (h0b := 1556873 / 5000000) (h1b := 5119687 / 10000000) (h2b := 8932427 / 10000000)
      (fun j => by
        have h := (abs_le.mp ((witness_tanh_one_lip (tanhProtoZ0 θt j 0) (tanhProtoZ0 θ j 0)).trans (hseg.2 j).1)).2
        change tanhProtoH0 θt j 0 - tanhProtoH0 θ j 0 ≤ _ at h
        linarith [h, hh0_sat j])
      (fun j => by
        have h := (abs_le.mp ((witness_tanh_one_lip (tanhProtoZ0 θt j 1) (tanhProtoZ0 θ j 1)).trans (hseg.2 j).2)).2
        change tanhProtoH0 θt j 1 - tanhProtoH0 θ j 1 ≤ _ at h
        linarith [h, hh1_sat j])
      (fun j p => by
        rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num
        · exact hh0_sat j
        · exact hh1_sat j
        · have h := ha.hh_le j 2; norm_num at h; exact h)
      (by norm_num) (by norm_num) (by norm_num))

lemma tanh_hL_trans_bdd :
    ∀ s : Fin 1, BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, tanhArch.StageCorridor s θ ∧ 0 < tanhArch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (tanhArch.U s.castSucc)
            (vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))‖ /
          tanhArch.s_pos_of s θ} := fun s => by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  exact tanhArch.L_trans_sup_bddAbove_of_bound 0 (by norm_num) tanh_orthCompl_grad_mul_bound

lemma tanh_L_trans_sup_le : tanhArch.L_trans_sup 0 ≤ 1523 / 250 :=
  tanhArch.L_trans_sup_le_of_mul 0 (by norm_num) tanh_orthCompl_grad_mul_bound

lemma tanh_double_supp_cap :
    ∃ M_cap : ℝ, tanhArch.M_frob_sq_sup (completeGraphMatrix 256) 0 ≤ M_cap ∧
      2 * Real.sqrt (M_cap / ((256 : ℝ) ^ 2 * 64)) ≤ 1559 / 1250 := by
  refine ⟨500000, ?_, ?_⟩
  · let g_proto : VanillaParams tanhSetting.model → Fin 3 → EuclideanSpace ℝ (Fin tanhArch.d_feat) := fun θ p =>
      (57 / 20 : ℝ) • tanhParamToFeat (-(tanhProtoSignedQ θ p • tanhProtoMarginGrad θ p))
    let D : Fin 3 → Fin 3 → ℝ := fun p q =>
      if (p.val = 0 ∧ q.val = 1) ∨ (p.val = 1 ∧ q.val = 0) then (57 / 20 : ℝ) * (5 / 3)
      else (57 / 20 : ℝ) * (3772317 / 500000)
    have hle := witness_M_frob_sq_sup_completeGraph_le_of_proto_diff tanhArch 0 tanhProto g_proto
      (fun θ u _ => by dsimp [VanillaStageArchitecture.g_pool_of, tanhArch, g_proto]; rw [tanh_sampleCEGrad_eq_smul_protoGrad]) D
      (fun θ p q hcorr _ => by
        have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2; have ha := tanh_box_analytic hb
        have hgp : ∀ r : Fin 3, ‖g_proto θ r‖ ≤ (57 / 20 : ℝ) * (3772317 / 1000000) := fun r => by
          have hnorm : ‖(57 / 20 : ℝ) • tanhParamToFeat (-(tanhProtoSignedQ θ r • tanhProtoMarginGrad θ r))‖ ≤
              (57 / 20 : ℝ) * (3772317 / 1000000) := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 57 / 20),
              tanhParamToFeat_norm, norm_neg]
            exact mul_le_mul_of_nonneg_left (tanh_box_protoGrad_norm_le ha r) (by norm_num)
          exact hnorm
        dsimp [D]; split_ifs with h01_case
        · change ‖(57 / 20 : ℝ) • tanhParamToFeat (-(tanhProtoSignedQ θ p • tanhProtoMarginGrad θ p)) -
              (57 / 20 : ℝ) • tanhParamToFeat (-(tanhProtoSignedQ θ q • tanhProtoMarginGrad θ q))‖ ≤ _
          rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 57 / 20),
            ← map_sub, tanhParamToFeat_norm, neg_sub_neg]
          refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
          rcases h01_case with ⟨hp0, hq1⟩ | ⟨hp1, hq0⟩
          · obtain rfl : p = 0 := Fin.ext hp0; obtain rfl : q = 1 := Fin.ext hq1
            rw [norm_sub_rev]; exact tanh_proto01_grad_diff_le θ hb ha
          · obtain rfl : p = 1 := Fin.ext hp1; obtain rfl : q = 0 := Fin.ext hq0
            exact tanh_proto01_grad_diff_le θ hb ha
        · exact (norm_sub_le _ _).trans (by linarith [hgp p, hgp q]))
    refine hle.trans ?_
    rw [Fin.sum_univ_three, Fin.sum_univ_three]
    simp only [Fin.sum_univ_three, tanh_clusterCount_eq.1, tanh_clusterCount_eq.2.1, tanh_clusterCount_eq.2.2]
    dsimp [D]; norm_num
  · rw [show (1559 / 1250 : ℝ) = 2 * (1559 / 2500) by norm_num]
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩) (by norm_num)

end
end
end Paper.CoherentFitting
