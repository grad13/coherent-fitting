module

public import Paper.Witnesses.TwoClassTanh.Validate.Dynamics.ConeAndPhase0Drift
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Dynamics.PoincareSignal

Proves `tanh_hm_entry`, constructs the 2-way normalized Poincaré dual direction `tanhUDir`
(`‖tanhUDir s θ‖ ≤ 1`), proves `tanh_gradM_norm_sat_le`, `tanh_protoMarginGrad_inner_eq`,
`tanh_gradM_pool_inner_lb`, `tanh_vecMean_g_pool_eq`, and `tanh_hcoh_sig` (`β_s = 1559 / 1250`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma tanh_hm_entry (s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.StageCorridor s θ) :
    (1322187 / 10000000 : ℝ) ≤ tanhArch.stageMarginObs s θ := by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  have hm := tanh_box_protoMargin_tight (tanh_boxBounds_of_inBoxCone hcorr.2.2)
  rw [tanh_stageMarginObs_eq]; linarith [hm.1.1, hm.2.1.1]

/-- Normalized dual direction `u_dir` with 2-way readout-norm scaling (`D ≤ 33/10` vs `33/10 < D`),
clamped unconditionally so `‖tanhUDir s θ‖ ≤ 1` while remaining linear on `stageMarginObs 0 θ < 1 / 2`. -/
def tanhUDir (_ : Fin 1) (θ : VanillaParams tanhSetting.model) : EuclideanSpace ℝ (Fin 12) :=
  let raw := tanhParamToFeat (tanhGradM θ)
  let scale : ℝ :=
    if tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 33 / 10 then 5 / 16 else 10000 / 37033
  if ‖raw‖ ≤ 1 / scale then scale • raw else ‖raw‖⁻¹ • raw

lemma tanh_uDir_norm_le (s : Fin 1) (θ : VanillaParams tanhSetting.model) :
    ‖tanhUDir s θ‖ ≤ 1 := by
  dsimp [tanhUDir]
  set raw := tanhParamToFeat (tanhGradM θ)
  set scale : ℝ :=
    if tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 33 / 10 then 5 / 16 else 10000 / 37033
  have hscale_pos : 0 < scale := by dsimp [scale]; split_ifs <;> norm_num
  split_ifs with hraw
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos hscale_pos]
    calc scale * ‖raw‖ ≤ scale * (1 / scale) := mul_le_mul_of_nonneg_left hraw hscale_pos.le
      _ = 1 := mul_one_div_cancel hscale_pos.ne'
  · have hpos : 0 < ‖raw‖ := lt_of_le_of_lt (by positivity) (lt_of_not_ge hraw)
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos), inv_mul_cancel₀ hpos.ne']

lemma tanh_vecMean_g_pool_eq (θ : VanillaParams tanhSetting.model) :
    vecMean (uniformPoolProb 256) (tanhArch.g_pool_of 0 θ) =
      (57 / 20 : ℝ) •
        tanhParamToFeat (-vanillaEuclidPoolCEGrad tanhSetting (vanillaParamsToEuclid θ)) := by
  dsimp [vecMean, uniformPoolProb, VanillaStageArchitecture.g_pool_of, tanhArch, vanillaEuclidPoolCEGrad]
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have hpt : ∀ u : Fin 256,
      (256 : ℝ)⁻¹ •
        ((57 / 20 : ℝ) • tanhParamToFeat (-vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ))) =
        (-((256 : ℝ)⁻¹ * (57 / 20 : ℝ))) •
          tanhParamToFeat (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ)) := fun u => by
    rw [map_neg, smul_neg, smul_neg, smul_smul, neg_smul]
  simp_rw [hpt, ← Finset.smul_sum]
  rw [hrt, map_neg, map_smul, map_sum, smul_neg, smul_smul, ← neg_smul, mul_comm]

private def tanhGradMCoord (θ : VanillaParams tanhSetting.model) : Fin 12 → ℝ :=
  ![tanhReadoutDiff θ 0 * ((128 / 255 : ℝ) * tanhProtoS0 θ 0 0 + (127 / 255) * tanhProtoS0 θ 0 1 * (5 / 4)),
    tanhReadoutDiff θ 1 * ((128 / 255 : ℝ) * tanhProtoS0 θ 1 0 + (127 / 255) * tanhProtoS0 θ 1 1 * (5 / 4)),
    (128 / 255 : ℝ) * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 0 * (1 / 64)) +
      (127 / 255) * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 1 * (-1 / 64)),
    (128 / 255 : ℝ) * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 0 * (1 / 64)) +
      (127 / 255) * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 1 * (-1 / 64)),
    tanhReadoutDiff θ 0 * ((128 / 255 : ℝ) * tanhProtoS0 θ 0 0 + (127 / 255) * tanhProtoS0 θ 0 1),
    tanhReadoutDiff θ 1 * ((128 / 255 : ℝ) * tanhProtoS0 θ 1 0 + (127 / 255) * tanhProtoS0 θ 1 1),
    (128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1,
    (128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1,
    -((128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1),
    -((128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1),
    1,
    -1]

private lemma tanh_gradM_coord (θ : VanillaParams tanhSetting.model) (k : Fin 12) :
    (tanhGradM θ) (tanhConeIdx k) = tanhGradMCoord θ k := by
  fin_cases k <;>
    dsimp [tanhGradM, tanhConeIdx, tanhProtoMarginGrad, tanhProtoX, tanhGradMCoord] <;>
    norm_num <;> ring

private lemma tanh_gradM_norm_sq_eq (θ : VanillaParams tanhSetting.model) :
    ‖tanhParamToFeat (tanhGradM θ)‖ ^ 2 =
      tanhReadoutDiff θ 0 ^ 2 * (128 / 255 * tanhProtoS0 θ 0 0 + 127 / 255 * tanhProtoS0 θ 0 1 * (5 / 4)) ^ 2 +
        tanhReadoutDiff θ 1 ^ 2 * (128 / 255 * tanhProtoS0 θ 1 0 + 127 / 255 * tanhProtoS0 θ 1 1 * (5 / 4)) ^ 2 +
        (128 / 255 * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 0 * (1 / 64)) +
            -(127 / 255 * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 1 * (1 / 64)))) ^ 2 +
        (128 / 255 * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 0 * (1 / 64)) +
            -(127 / 255 * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 1 * (1 / 64)))) ^ 2 +
        tanhReadoutDiff θ 0 ^ 2 * (128 / 255 * tanhProtoS0 θ 0 0 + 127 / 255 * tanhProtoS0 θ 0 1) ^ 2 +
        tanhReadoutDiff θ 1 ^ 2 * (128 / 255 * tanhProtoS0 θ 1 0 + 127 / 255 * tanhProtoS0 θ 1 1) ^ 2 +
        2 * (128 / 255 * tanhProtoH0 θ 0 0 + 127 / 255 * tanhProtoH0 θ 0 1) ^ 2 +
        2 * (128 / 255 * tanhProtoH0 θ 1 0 + 127 / 255 * tanhProtoH0 θ 1 1) ^ 2 + 2 := by
  rw [tanhParamToFeat_norm, tanh_euclid_norm_sq_eq, tanh_sum_fin12]
  simp_rw [tanh_gradM_coord]
  dsimp [tanhGradMCoord]
  simp only [mul_pow, neg_sq]
  norm_num; ring

lemma tanh_gradM_norm_sat_le {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ) (hm : tanhArch.stageMarginObs 0 θ < 1 / 2) :
    ‖tanhParamToFeat (tanhGradM θ)‖ ≤
      if tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 33 / 10 then (16 / 5 : ℝ)
      else 37033 / 10000 := by
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2
  have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
  have hs0 := tanh_box_protoS0_bounds hb 0; have hs1 := tanh_box_protoS0_bounds hb 1
  have hsat := tanh_sat_proto_bounds hcorr hm
  have hh_pos : ∀ j p, 0 ≤ tanhProtoH0 θ j p := fun j p => by
    have hh := tanh_box_protoH0_bounds hb j
    rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
      [linarith [hh.1.1]; linarith [hh.2.1.1]; (rw [hh.2.2]; linarith [hh.1.1])]
  have hs_avg0 : 0 ≤ (128 / 255 : ℝ) * tanhProtoS0 θ 0 0 + (127 / 255) * tanhProtoS0 θ 0 1 ∧
      (128 / 255 : ℝ) * tanhProtoS0 θ 0 0 + (127 / 255) * tanhProtoS0 θ 0 1 ≤ 98922 / 100000 := by
    constructor <;> linarith [hs0.1.1, hs0.1.2, hs0.2.1.1, hs0.2.1.2]
  have hs_avg1 : 0 ≤ (128 / 255 : ℝ) * tanhProtoS0 θ 1 0 + (127 / 255) * tanhProtoS0 θ 1 1 ∧
      (128 / 255 : ℝ) * tanhProtoS0 θ 1 0 + (127 / 255) * tanhProtoS0 θ 1 1 ≤ 98922 / 100000 := by
    constructor <;> linarith [hs1.1.1, hs1.1.2, hs1.2.1.1, hs1.2.1.2]
  have hsx0 : 0 ≤ (128 / 255 : ℝ) * tanhProtoS0 θ 0 0 * 1 + (127 / 255) * tanhProtoS0 θ 0 1 * (5 / 4) ∧
      (128 / 255 : ℝ) * tanhProtoS0 θ 0 0 * 1 + (127 / 255) * tanhProtoS0 θ 0 1 * (5 / 4) ≤ 1113 / 1000 := by
    constructor <;> linarith [hs0.1.1, hs0.1.2, hs0.2.1.1, hs0.2.1.2]
  have hsx1 : 0 ≤ (128 / 255 : ℝ) * tanhProtoS0 θ 1 0 * 1 + (127 / 255) * tanhProtoS0 θ 1 1 * (5 / 4) ∧
      (128 / 255 : ℝ) * tanhProtoS0 θ 1 0 * 1 + (127 / 255) * tanhProtoS0 θ 1 1 * (5 / 4) ≤ 1113 / 1000 := by
    constructor <;> linarith [hs1.1.1, hs1.1.2, hs1.2.1.1, hs1.2.1.2]
  have hsy : ∀ j : Fin 2,
      ((128 / 255 : ℝ) * (tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * (1 / 64)) +
        (127 / 255) * (tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * (-1 / 64))) ^ 2 ≤
        tanhReadoutDiff θ j ^ 2 * (16 / 1000 : ℝ) ^ 2 := fun j => by
    have hsj := tanh_box_protoS0_bounds hb j
    have hab : |(128 / 255 : ℝ) * tanhProtoS0 θ j 0 * (1 / 64) +
        (127 / 255) * tanhProtoS0 θ j 1 * (-1 / 64)| ≤ 16 / 1000 := by
      rw [abs_le]; constructor <;> linarith [hsj.1.1, hsj.1.2, hsj.2.1.1, hsj.2.1.2]
    have hsq := pow_le_pow_left₀ (abs_nonneg _) hab 2; rw [sq_abs] at hsq
    have hfac : ((128 / 255 : ℝ) * (tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * (1 / 64)) +
        (127 / 255) * (tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * (-1 / 64))) ^ 2 =
        tanhReadoutDiff θ j ^ 2 * ((128 / 255 : ℝ) * tanhProtoS0 θ j 0 * (1 / 64) +
          (127 / 255) * tanhProtoS0 θ j 1 * (-1 / 64)) ^ 2 := by ring
    rw [hfac]; exact mul_le_mul_of_nonneg_left hsq (sq_nonneg _)
  have hh_avg0 : 1 / 10 ≤ (128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1 ∧
      (128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1 ≤ 4304 / 10000 := by
    have hh0 := tanh_box_protoH0_bounds hb 0
    constructor <;> [linarith [hh0.1.1, hh0.2.1.1]; linarith [(hsat.2.2.1 0).1, (hsat.2.2.1 0).2]]
  have hh_avg1 : 1 / 10 ≤ (128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1 ∧
      (128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1 ≤ 4304 / 10000 := by
    have hh1 := tanh_box_protoH0_bounds hb 1
    constructor <;> [linarith [hh1.1.1, hh1.2.1.1]; linarith [(hsat.2.2.1 1).1, (hsat.2.2.1 1).2]]
  have hh_sum_le : ((128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1) +
      ((128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1) ≤ 3 / 5 := by
    rw [tanh_stageMarginObs_eq] at hm
    dsimp [tanhProtoMargin] at hm
    have hbd : (15 / 16 : ℝ) *
        (((128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1) +
         ((128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1)) ≤
        tanhReadoutDiff θ 0 * ((128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1) +
        tanhReadoutDiff θ 1 * ((128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1) := by
      nlinarith only [hd0.1, hd1.1, hh_avg0.1, hh_avg1.1]
    linarith only [hb.hb1_diff, hbd, hm]
  have hh_sum_sq : ((128 / 255 : ℝ) * tanhProtoH0 θ 0 0 + (127 / 255) * tanhProtoH0 θ 0 1) ^ 2 +
      ((128 / 255 : ℝ) * tanhProtoH0 θ 1 0 + (127 / 255) * tanhProtoH0 θ 1 1) ^ 2 ≤ 26 / 100 := by
    nlinarith only [hh_avg0.1, hh_avg1.1, hh_sum_le,
      mul_nonneg (sub_nonneg.mpr hh_avg0.1) (sub_nonneg.mpr hh_avg1.1)]
  have hD_ub : tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 2 * (101 / 64 : ℝ) ^ 2 := by
    nlinarith only [hd0.1, hd0.2, hd1.1, hd1.2]
  have hsy0 : (128 / 255 * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 0 * (1 / 64)) +
        -(127 / 255 * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 1 * (1 / 64)))) ^ 2 ≤
      tanhReadoutDiff θ 0 ^ 2 * (16 / 1000 : ℝ) ^ 2 := by
    have heq : (128 / 255 * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 0 * (1 / 64)) +
          -(127 / 255 * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 1 * (1 / 64)))) ^ 2 =
        (128 / 255 * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 0 * (1 / 64)) +
          (127 / 255) * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 1 * (-1 / 64))) ^ 2 := by ring
    rw [heq]; exact hsy 0
  have hsy1 : (128 / 255 * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 0 * (1 / 64)) +
        -(127 / 255 * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 1 * (1 / 64)))) ^ 2 ≤
      tanhReadoutDiff θ 1 ^ 2 * (16 / 1000 : ℝ) ^ 2 := by
    have heq : (128 / 255 * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 0 * (1 / 64)) +
          -(127 / 255 * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 1 * (1 / 64)))) ^ 2 =
        (128 / 255 * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 0 * (1 / 64)) +
          (127 / 255) * (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 1 * (-1 / 64))) ^ 2 := by ring
    rw [heq]; exact hsy 1
  have hx0_sq : tanhReadoutDiff θ 0 ^ 2 * (128 / 255 * tanhProtoS0 θ 0 0 + 127 / 255 * tanhProtoS0 θ 0 1 * (5 / 4)) ^ 2 ≤
      tanhReadoutDiff θ 0 ^ 2 * (1113 / 1000 : ℝ) ^ 2 := by
    have hmul : (128 / 255 * tanhProtoS0 θ 0 0 * 1 + 127 / 255 * tanhProtoS0 θ 0 1 * (5 / 4)) ^ 2 ≤
        (1113 / 1000 : ℝ) ^ 2 := pow_le_pow_left₀ hsx0.1 hsx0.2 2
    rw [mul_one] at hmul
    exact mul_le_mul_of_nonneg_left hmul (sq_nonneg (tanhReadoutDiff θ 0))
  have hx1_sq : tanhReadoutDiff θ 1 ^ 2 * (128 / 255 * tanhProtoS0 θ 1 0 + 127 / 255 * tanhProtoS0 θ 1 1 * (5 / 4)) ^ 2 ≤
      tanhReadoutDiff θ 1 ^ 2 * (1113 / 1000 : ℝ) ^ 2 := by
    have hmul : (128 / 255 * tanhProtoS0 θ 1 0 * 1 + 127 / 255 * tanhProtoS0 θ 1 1 * (5 / 4)) ^ 2 ≤
        (1113 / 1000 : ℝ) ^ 2 := pow_le_pow_left₀ hsx1.1 hsx1.2 2
    rw [mul_one] at hmul
    exact mul_le_mul_of_nonneg_left hmul (sq_nonneg (tanhReadoutDiff θ 1))
  have hs0_sq := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hs_avg0.1 hs_avg0.2 2) (sq_nonneg (tanhReadoutDiff θ 0))
  have hs1_sq := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hs_avg1.1 hs_avg1.2 2) (sq_nonneg (tanhReadoutDiff θ 1))
  have hh2 := mul_le_mul_of_nonneg_left hh_sum_sq (by norm_num : (0 : ℝ) ≤ 2)
  have hsum_bd :
      ‖tanhParamToFeat (tanhGradM θ)‖ ^ 2 ≤
        (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) *
            ((1113 / 1000 : ℝ) ^ 2 + (16 / 1000) ^ 2 + (98922 / 100000) ^ 2) +
          2 * (26 / 100) + 2 := by
    rw [tanh_gradM_norm_sq_eq, mul_add] at *
    have hadd := add_le_add (add_le_add (add_le_add (add_le_add (add_le_add (add_le_add (add_le_add
      hx0_sq hx1_sq) hsy0) hsy1) hs0_sq) hs1_sq) hh2) (le_refl (2 : ℝ))
    rw [← add_assoc (tanhReadoutDiff θ 0 ^ 2 * _ + _ + _ + _ + _ + _) (2 * _) (2 * _)] at hadd
    exact hadd.trans (le_of_eq (by ring))
  rw [← sq_le_sq₀ (norm_nonneg _) (by split_ifs <;> norm_num)]
  split_ifs with hD
  · have hmul := mul_le_mul_of_nonneg_right hD (by norm_num : (0 : ℝ) ≤ (1113 / 1000 : ℝ) ^ 2 + (16 / 1000) ^ 2 + (98922 / 100000) ^ 2)
    exact (hsum_bd.trans (add_le_add (add_le_add hmul (le_refl (2 * (26 / 100)))) (le_refl 2))).trans (by norm_num)
  · have hmul := mul_le_mul_of_nonneg_right hD_ub (by norm_num : (0 : ℝ) ≤ (1113 / 1000 : ℝ) ^ 2 + (16 / 1000) ^ 2 + (98922 / 100000) ^ 2)
    exact (hsum_bd.trans (add_le_add (add_le_add hmul (le_refl (2 * (26 / 100)))) (le_refl 2))).trans (by norm_num)

private lemma tanh_pmg_inner_lb {θ : VanillaParams tanhSetting.model}
    (hb : TanhBoxBounds θ)
    (hsat_s : ∀ j : Fin 2, 89083 / 100000 ≤ tanhProtoS0 θ j 0 ∧ 76923 / 100000 ≤ tanhProtoS0 θ j 1)
    (p₁ p₂ : Fin 2) :
    let s_lo : Fin 2 → ℝ := fun p => if p.val = 0 then 89083 / 100000 else 76923 / 100000
    let h_lo : Fin 2 → ℝ := fun p => if p.val = 0 then 10097 / 100000 else 2669 / 25000
    let dot_x : ℝ := 1 + tanhProtoX p₁.castSucc 0 * tanhProtoX p₂.castSucc 0 +
      tanhProtoX p₁.castSucc 1 * tanhProtoX p₂.castSucc 1
    2 + 4 * (h_lo p₁ * h_lo p₂) +
      dot_x * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (s_lo p₁ * s_lo p₂) ≤
    inner ℝ (tanhProtoMarginGrad θ p₁.castSucc) (tanhProtoMarginGrad θ p₂.castSucc) := by
  intro s_lo h_lo dot_x
  rw [tanh_protoMarginGrad_inner_eq]
  have hdot_nn : 0 ≤ dot_x := by
    fin_cases p₁ <;> fin_cases p₂ <;> dsimp [dot_x, tanhProtoX] <;> norm_num
  have hh_prod : ∀ j : Fin 2, h_lo p₁ * h_lo p₂ ≤
      tanhProtoH0 θ j p₁.castSucc * tanhProtoH0 θ j p₂.castSucc := fun j => by
    have hh := tanh_box_protoH0_bounds hb j
    fin_cases p₁ <;> fin_cases p₂ <;> dsimp [h_lo] <;> nlinarith only [hh.1.1, hh.2.1.1]
  have hs_prod : ∀ j : Fin 2, s_lo p₁ * s_lo p₂ ≤
      tanhProtoS0 θ j p₁.castSucc * tanhProtoS0 θ j p₂.castSucc := fun j => by
    fin_cases p₁ <;> fin_cases p₂ <;> dsimp [s_lo] <;>
      nlinarith only [(hsat_s j).1, (hsat_s j).2]
  have hs0 := mul_le_mul_of_nonneg_left (hs_prod 0) (sq_nonneg (tanhReadoutDiff θ 0))
  have hs1 := mul_le_mul_of_nonneg_left (hs_prod 1) (sq_nonneg (tanhReadoutDiff θ 1))
  have hdot_s : dot_x * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (s_lo p₁ * s_lo p₂) ≤
      (1 + (tanhProtoX p₁.castSucc 0 * tanhProtoX p₂.castSucc 0 +
        tanhProtoX p₁.castSucc 1 * tanhProtoX p₂.castSucc 1)) *
      (tanhReadoutDiff θ 0 * tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p₁.castSucc * tanhProtoS0 θ 0 p₂.castSucc +
        tanhReadoutDiff θ 1 * tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p₁.castSucc * tanhProtoS0 θ 1 p₂.castSucc) := by
    have h1 : dot_x * ((tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (s_lo p₁ * s_lo p₂)) ≤
        dot_x * (tanhReadoutDiff θ 0 ^ 2 * (tanhProtoS0 θ 0 p₁.castSucc * tanhProtoS0 θ 0 p₂.castSucc) +
          tanhReadoutDiff θ 1 ^ 2 * (tanhProtoS0 θ 1 p₁.castSucc * tanhProtoS0 θ 1 p₂.castSucc)) :=
      mul_le_mul_of_nonneg_left (by linarith only [hs0, hs1]) hdot_nn
    dsimp [dot_x] at h1 ⊢; linarith only [h1]
  linarith only [hh_prod 0, hh_prod 1, hdot_s]

private lemma tanh_pmg_inner_ub2 {θ : VanillaParams tanhSetting.model}
    (hb : TanhBoxBounds θ) (p₁ : Fin 2) :
    let h_hi : Fin 2 → ℝ := fun p => if p.val = 0 then 3573 / 4000 else 92411 / 100000
    let s_hi : Fin 2 → ℝ := fun p => if p.val = 0 then 98981 / 100000 else 98861 / 100000
    let dot_x : ℝ := 1 + tanhProtoX p₁.castSucc 0 * tanhProtoX 2 0 +
      tanhProtoX p₁.castSucc 1 * tanhProtoX 2 1
    inner ℝ (tanhProtoMarginGrad θ p₁.castSucc) (tanhProtoMarginGrad θ 2) ≤
      2 + 4 * (h_hi p₁ * (3573 / 4000)) +
        dot_x * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (s_hi p₁ * (98981 / 100000)) := by
  intro h_hi s_hi dot_x
  rw [tanh_protoMarginGrad_inner_eq]
  have hdot_nn : 0 ≤ dot_x := by
    fin_cases p₁ <;> dsimp [dot_x, tanhProtoX] <;> norm_num
  have hh_prod : ∀ j : Fin 2,
      tanhProtoH0 θ j p₁.castSucc * tanhProtoH0 θ j 2 ≤ h_hi p₁ * (3573 / 4000) := fun j => by
    have hh := tanh_box_protoH0_bounds hb j; rw [hh.2.2]
    fin_cases p₁ <;> dsimp [h_hi] <;> nlinarith only [hh.1.1, hh.1.2, hh.2.1.1, hh.2.1.2]
  have hs_prod : ∀ j : Fin 2,
      tanhProtoS0 θ j p₁.castSucc * tanhProtoS0 θ j 2 ≤ s_hi p₁ * (98981 / 100000) := fun j => by
    have hs := tanh_box_protoS0_bounds hb j; rw [hs.2.2]
    fin_cases p₁ <;> dsimp [s_hi] <;> nlinarith only [hs.1.1, hs.1.2, hs.2.1.1, hs.2.1.2]
  have hs0 := mul_le_mul_of_nonneg_left (hs_prod 0) (sq_nonneg (tanhReadoutDiff θ 0))
  have hs1 := mul_le_mul_of_nonneg_left (hs_prod 1) (sq_nonneg (tanhReadoutDiff θ 1))
  have hdot_s : (1 + (tanhProtoX p₁.castSucc 0 * tanhProtoX 2 0 +
        tanhProtoX p₁.castSucc 1 * tanhProtoX 2 1)) *
      (tanhReadoutDiff θ 0 * tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p₁.castSucc * tanhProtoS0 θ 0 2 +
        tanhReadoutDiff θ 1 * tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p₁.castSucc * tanhProtoS0 θ 1 2) ≤
      dot_x * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (s_hi p₁ * (98981 / 100000)) := by
    have h1 : dot_x * (tanhReadoutDiff θ 0 ^ 2 * (tanhProtoS0 θ 0 p₁.castSucc * tanhProtoS0 θ 0 2) +
          tanhReadoutDiff θ 1 ^ 2 * (tanhProtoS0 θ 1 p₁.castSucc * tanhProtoS0 θ 1 2)) ≤
        dot_x * ((tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (s_hi p₁ * (98981 / 100000))) :=
      mul_le_mul_of_nonneg_left (by linarith only [hs0, hs1]) hdot_nn
    dsimp [dot_x] at h1 ⊢; linarith only [h1]
  linarith only [hh_prod 0, hh_prod 1, hdot_s]

lemma tanh_gradM_pool_inner_lb {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ) (hm : tanhArch.stageMarginObs 0 θ < 1 / 2) :
    (if tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 33 / 10 then (1596 / 1000 : ℝ)
      else 2405 / 1000) ≤
      inner ℝ (tanhGradM θ) (-vanillaEuclidPoolCEGrad tanhSetting (vanillaParamsToEuclid θ)) := by
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2
  have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
  have hq := tanh_box_protoQ_bounds hb
  have hsat := tanh_sat_proto_bounds hcorr hm
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have hpool_eq :
      inner ℝ (tanhGradM θ) (-vanillaEuclidPoolCEGrad tanhSetting (vanillaParamsToEuclid θ)) =
        (256 : ℝ)⁻¹ *
          (128 * (tanhProtoQ θ 0 * inner ℝ (tanhGradM θ) (tanhProtoMarginGrad θ 0)) +
           127 * (tanhProtoQ θ 1 * inner ℝ (tanhGradM θ) (tanhProtoMarginGrad θ 1)) -
           1 * (tanhProtoQ θ 2 * inner ℝ (tanhGradM θ) (tanhProtoMarginGrad θ 2))) := by
    dsimp [vanillaEuclidPoolCEGrad]
    rw [inner_neg_right, real_inner_smul_right, inner_sum]
    have hpt : ∀ u : Fin 256,
        inner ℝ (tanhGradM θ) (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u (euclidToVanillaParams (vanillaParamsToEuclid θ)))) =
          tanhProtoSignedQ θ (tanhProto u) * inner ℝ (tanhGradM θ) (tanhProtoMarginGrad θ (tanhProto u)) := fun u => by
      rw [hrt, tanh_sampleCEGrad_eq_smul_protoGrad, real_inner_smul_right]
    simp_rw [hpt]
    rw [sum_comp_proto tanhProto (fun p => tanhProtoSignedQ θ p * inner ℝ (tanhGradM θ) (tanhProtoMarginGrad θ p)),
      Fin.sum_univ_three]
    have hc := tanh_clusterCount_eq; dsimp [clusterCount] at hc
    rw [hc.1, hc.2.1, hc.2.2]; dsimp [tanhProtoSignedQ]; norm_num; ring
  have hgradM_split : ∀ pB : Fin 3,
      inner ℝ (tanhGradM θ) (tanhProtoMarginGrad θ pB) =
        (128 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θ 0) (tanhProtoMarginGrad θ pB) +
        (127 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θ 1) (tanhProtoMarginGrad θ pB) := fun pB => by
    dsimp [tanhGradM]; rw [inner_add_left, real_inner_smul_left, real_inner_smul_left]
  have hk00 := tanh_pmg_inner_lb hb hsat.2.2.2 0 0
  have hk01 := tanh_pmg_inner_lb hb hsat.2.2.2 0 1
  have hk10 := tanh_pmg_inner_lb hb hsat.2.2.2 1 0
  have hk11 := tanh_pmg_inner_lb hb hsat.2.2.2 1 1
  have hk02 := tanh_pmg_inner_ub2 hb 0
  have hk12 := tanh_pmg_inner_ub2 hb 1
  dsimp [tanhProtoX] at hk00 hk01 hk10 hk11 hk02 hk12
  norm_num [Fin.castSucc_zero, Fin.castSucc_one] at hk00 hk01 hk10 hk11 hk02 hk12
  have hD_lo : 2 * (15 / 16 : ℝ) ^ 2 ≤ tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 := by
    nlinarith only [hd0.1, hd1.1]
  have hD_ub : tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 2 * (101 / 64 : ℝ) ^ 2 := by
    nlinarith only [hd0.1, hd0.2, hd1.1, hd1.2]
  have hm2_nn : 0 ≤ inner ℝ (tanhGradM θ) (tanhProtoMarginGrad θ 2) := by
    rw [hgradM_split]
    have h02 : 0 ≤ inner ℝ (tanhProtoMarginGrad θ 0) (tanhProtoMarginGrad θ 2) := by
      rw [tanh_protoMarginGrad_inner_eq]
      have hh0_b := tanh_box_protoH0_bounds hb 0; have hh1_b := tanh_box_protoH0_bounds hb 1
      have hs0_b := tanh_box_protoS0_bounds hb 0; have hs1_b := tanh_box_protoS0_bounds hb 1
      have hdot : 0 ≤ 1 + (tanhProtoX 0 0 * tanhProtoX 2 0 + tanhProtoX 0 1 * tanhProtoX 2 1) := by
        dsimp [tanhProtoX]; norm_num
      rw [hh0_b.2.2, hh1_b.2.2, hs0_b.2.2, hs1_b.2.2]
      exact add_nonneg (add_nonneg (by norm_num) (mul_nonneg (by norm_num) (add_nonneg (mul_self_nonneg _) (mul_self_nonneg _))))
        (mul_nonneg hdot (add_nonneg (mul_nonneg (mul_nonneg (mul_self_nonneg _) (by linarith only [hs0_b.1.1])) (by linarith only [hs0_b.1.1]))
          (mul_nonneg (mul_nonneg (mul_self_nonneg _) (by linarith only [hs1_b.1.1])) (by linarith only [hs1_b.1.1]))))
    have h12 : 0 ≤ inner ℝ (tanhProtoMarginGrad θ 1) (tanhProtoMarginGrad θ 2) := by
      rw [tanh_protoMarginGrad_inner_eq]
      have hh0_b := tanh_box_protoH0_bounds hb 0; have hh1_b := tanh_box_protoH0_bounds hb 1
      have hs0_b := tanh_box_protoS0_bounds hb 0; have hs1_b := tanh_box_protoS0_bounds hb 1
      have hdot : 0 ≤ 1 + (tanhProtoX 1 0 * tanhProtoX 2 0 + tanhProtoX 1 1 * tanhProtoX 2 1) := by
        dsimp [tanhProtoX]; norm_num
      rw [hh0_b.2.2, hh1_b.2.2, hs0_b.2.2, hs1_b.2.2]
      exact add_nonneg (add_nonneg (by norm_num) (mul_nonneg (by norm_num)
          (add_nonneg (mul_nonneg (by linarith only [hh0_b.2.1.1]) (by linarith only [hh0_b.1.1]))
            (mul_nonneg (by linarith only [hh1_b.2.1.1]) (by linarith only [hh1_b.1.1])))))
        (mul_nonneg hdot (add_nonneg (mul_nonneg (mul_nonneg (mul_self_nonneg _) (by linarith only [hs0_b.2.1.1])) (by linarith only [hs0_b.1.1]))
          (mul_nonneg (mul_nonneg (mul_self_nonneg _) (by linarith only [hs1_b.2.1.1])) (by linarith only [hs1_b.1.1]))))
    linarith only [h02, h12]
  rw [hpool_eq, hgradM_split 0, hgradM_split 1, hgradM_split 2]
  simp only [real_inner_self_eq_norm_sq]
  have h0_lb :
      128 / 255 * (5101949409 / 2500000000 +
        8193 / 4096 * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (7935780889 / 10000000000)) +
      127 / 255 * (1276948893 / 625000000 +
        9215 / 4096 * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (6852531609 / 10000000000)) ≤
      (128 / 255 : ℝ) * ‖tanhProtoMarginGrad θ 0‖ ^ 2 +
        (127 / 255) * inner ℝ (tanhProtoMarginGrad θ 1) (tanhProtoMarginGrad θ 0) := by
    linarith only [hk00, hk10]
  have h1_lb :
      128 / 255 * (1276948893 / 625000000 +
        9215 / 4096 * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (6852531609 / 10000000000)) +
      127 / 255 * (319623561 / 156250000 +
        10497 / 4096 * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (5917147929 / 10000000000)) ≤
      (128 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θ 0) (tanhProtoMarginGrad θ 1) +
        (127 / 255) * ‖tanhProtoMarginGrad θ 1‖ ^ 2 := by
    linarith only [hk01, hk11]
  have h2_ub :
      (128 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θ 0) (tanhProtoMarginGrad θ 2) +
        (127 / 255) * inner ℝ (tanhProtoMarginGrad θ 1) (tanhProtoMarginGrad θ 2) ≤
      128 / 255 * (20766329 / 4000000 +
        8193 / 4096 * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (9797238361 / 10000000000)) +
      127 / 255 * (530184503 / 100000000 +
        9215 / 4096 * (tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2) * (9785360641 / 10000000000)) := by
    linarith only [hk02, hk12]
  have hq0_p := mul_le_mul hsat.1 h0_lb (by linarith only [hD_lo]) (by linarith only [hsat.1])
  have hq1_p := mul_le_mul hsat.2.1 h1_lb (by linarith only [hD_lo]) (by linarith only [hsat.2.1])
  have hq2_p := mul_le_mul hq.2.2.2 h2_ub (by rw [← hgradM_split 2]; exact hm2_nn) (by norm_num)
  split_ifs with hD <;> linarith only [hq0_p, hq1_p, hq2_p, hD_lo, hD_ub, hD]

lemma tanh_hcoh_sig (s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.StageCorridor s θ) (_hs_pos : 0 < tanhArch.s_pos_of s θ)
    (hm : tanhArch.stageMarginObs s θ < tanhArch.γ₀) :
    (1559 / 1250 : ℝ) ≤
      inner ℝ (tanhUDir s θ) (vecMean (uniformPoolProb 256) (tanhArch.g_pool_of s θ)) := by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  have hgn := tanh_gradM_norm_sat_le hcorr hm
  have hlb := tanh_gradM_pool_inner_lb hcorr hm
  erw [tanh_vecMean_g_pool_eq]
  by_cases hD : tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 33 / 10
  · simp only [hD, ↓reduceIte] at hgn hlb
    have hnorm : ‖tanhParamToFeat (tanhGradM θ)‖ ≤ 1 / (5 / 16 : ℝ) := hgn.trans (by norm_num)
    have hu : tanhUDir 0 θ = (5 / 16 : ℝ) • tanhParamToFeat (tanhGradM θ) := by
      dsimp [tanhUDir]; simp only [hD, ↓reduceIte, hnorm]
    rw [hu, real_inner_smul_left, real_inner_smul_right, tanhParamToFeat_inner]
    linarith
  · simp only [hD, ↓reduceIte] at hgn hlb
    have hnorm : ‖tanhParamToFeat (tanhGradM θ)‖ ≤ 1 / (10000 / 37033 : ℝ) := hgn.trans (by norm_num)
    have hu : tanhUDir 0 θ = (10000 / 37033 : ℝ) • tanhParamToFeat (tanhGradM θ) := by
      dsimp [tanhUDir]; simp only [hD, ↓reduceIte, hnorm]
    rw [hu, real_inner_smul_left, real_inner_smul_right, tanhParamToFeat_inner]
    linarith

end
end
end Paper.CoherentFitting
