module

public import Paper.Witnesses.TwoClassTanh.Validate.Dynamics.CorridorBoxBounds
public import Paper.Witnesses.Common.TwoLayer.LinearConeDrift
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Dynamics.ConeAndPhase0Drift

Proves `tanhArch.stageMarginObs 0 θ < 1 / 2` saturation bounds (`tanh_sat_proto_bounds`),
`Phase0SNR` (`a_min = 36 / 125`, `ξ_bar = 229 / 40000` with `b_coh = ![1, 0]`), and the
25-wall linear box-cone step & affine drift bounds (`G_cone = 1`, `tanhConeDrift`, `tanhConeDelta`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma tanh_sat_proto_bounds {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ) (hm : tanhArch.stageMarginObs 0 θ < 1 / 2) :
    37754 / 100000 ≤ tanhProtoQ θ 0 ∧ 31410 / 100000 ≤ tanhProtoQ θ 1 ∧
    (∀ j : Fin 2, tanhProtoH0 θ j 0 ≤ 3304 / 10000 ∧ tanhProtoH0 θ j 1 ≤ 5311 / 10000) ∧
    (∀ j : Fin 2, 89083 / 100000 ≤ tanhProtoS0 θ j 0 ∧ 76923 / 100000 ≤ tanhProtoS0 θ j 1) := by
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2
  have hm_box := tanh_box_protoMargin hb
  have hm_obs := tanh_stageMarginObs_eq θ
  have hm0_lt : tanhProtoMargin θ 0 < 1 / 2 := by rw [hm_obs] at hm; linarith [hm_box.2.2.1]
  have hm1_diff : tanhProtoMargin θ 1 - tanhProtoMargin θ 0 ≤ 55984 / 100000 := by
    have hz_diff : ∀ j : Fin 2, 0 ≤ tanhProtoZ0 θ j 1 - tanhProtoZ0 θ j 0 ∧
        tanhProtoZ0 θ j 1 - tanhProtoZ0 θ j 0 ≤ 4591 / 25600 := fun j => by
      have hw0 := hb.hW0_0 j; have hw1 := hb.hW0_1 j
      dsimp [tanhProtoZ0, tanhProtoX]; norm_num
      constructor <;> linarith
    have he_zm := (tanh_exp_div8_bounds (x := 2 * (415 / 4096 + 1 / 12 : ℝ)) (by norm_num) (by norm_num)
      (lo := 1446 / 1000) (hi := 2) (by norm_num) (by norm_num)).1
    have hh_lip : ∀ j : Fin 2, tanhProtoH0 θ j 1 - tanhProtoH0 θ j 0 ≤ 177176 / 1000000 := fun j => by
      have hz0_lo := (tanh_box_protoZ0 hb j).1.1
      have hzd0 := (hz_diff j).1; have hzd1 := (hz_diff j).2
      have hbd_base : ∀ z, tanhProtoZ0 θ j 0 ≤ z → 1 - Real.tanh z ^ 2 ≤ 98981 / 100000 := fun z hz => by
        have hh_lo : (10097 / 100000 : ℝ) ≤ Real.tanh z :=
          (tanh_box_protoH0_bounds hb j).1.1.trans (witness_tanh_mono hz)
        nlinarith
      by_cases hdz : tanhProtoZ0 θ j 1 - tanhProtoZ0 θ j 0 ≤ 179 / 1000
      · have h1 := witness_tanh_deriv_mvt_ub (d := 98981 / 100000)
          (by linarith : tanhProtoZ0 θ j 0 ≤ tanhProtoZ0 θ j 1)
          fun z hz => hbd_base z hz.1
        dsimp [tanhProtoH0]; nlinarith
      · set zm : ℝ := tanhProtoZ0 θ j 0 + 1 / 12
        have h1 := witness_tanh_deriv_mvt_ub (d := 98981 / 100000)
          (by dsimp [zm]; linarith : tanhProtoZ0 θ j 0 ≤ zm)
          fun z hz => hbd_base z hz.1
        have h2 := witness_tanh_deriv_mvt_ub (d := 241719 / 250000)
          (by dsimp [zm]; linarith : zm ≤ tanhProtoZ0 θ j 1)
          fun z hz => by
            have hth : (91 / 500 : ℝ) ≤ Real.tanh z := by
              have hle : 415 / 4096 + 1 / 12 ≤ z := by dsimp [zm] at hz; linarith [hz.1, hz0_lo]
              exact ((by norm_num : (91 / 500 : ℝ) ≤ ((1446 / 1000 : ℝ) - 1) / ((1446 / 1000 : ℝ) + 1)).trans
                (le_tanh_of_le_exp (by norm_num) (he_zm.trans (Real.exp_le_exp.mpr (by linarith)))))
            nlinarith [hth]
        dsimp [tanhProtoH0]; dsimp [zm] at h1 h2; linarith
    have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
    have h0 := hh_lip 0; have h1 := hh_lip 1
    dsimp [tanhProtoMargin]
    have hp0 : tanhReadoutDiff θ 0 * (tanhProtoH0 θ 0 1 - tanhProtoH0 θ 0 0) ≤
        (101 / 64) * (177176 / 1000000) := by
      have hnn : 0 ≤ tanhProtoH0 θ 0 1 - tanhProtoH0 θ 0 0 :=
        sub_nonneg.mpr (witness_tanh_mono (by linarith [(hz_diff 0).1]))
      nlinarith
    have hp1 : tanhReadoutDiff θ 1 * (tanhProtoH0 θ 1 1 - tanhProtoH0 θ 1 0) ≤
        (101 / 64) * (177176 / 1000000) := by
      have hnn : 0 ≤ tanhProtoH0 θ 1 1 - tanhProtoH0 θ 1 0 :=
        sub_nonneg.mpr (witness_tanh_mono (by linarith [(hz_diff 1).1]))
      nlinarith
    linarith
  have hm1_lt : tanhProtoMargin θ 1 ≤ 78102 / 100000 := by rw [hm_obs] at hm; linarith
  have he_half := (tanh_exp_div8_bounds (x := 1 / 2) (by norm_num) (by norm_num)
    (lo := 1) (hi := 1648722 / 1000000) (by norm_num) (by norm_num)).2
  have he_m1 := (tanh_exp_div8_bounds (x := 78102 / 100000) (by norm_num) (by norm_num)
    (lo := 1) (hi := 2183699 / 1000000) (by norm_num) (by norm_num)).2
  have hq0 : 37754 / 100000 ≤ tanhProtoQ θ 0 := by
    dsimp [tanhProtoQ, tanhProtoY]
    have hden : 1 + Real.exp (tanhProtoMargin θ 0) ≤ 1 + 1648722 / 1000000 := by
      linarith [(Real.exp_le_exp.mpr hm0_lt.le).trans he_half]
    exact (by norm_num : (37754 / 100000 : ℝ) ≤ (1 + 1648722 / 1000000)⁻¹).trans
      (inv_anti₀ (by positivity) hden)
  have hq1 : 31410 / 100000 ≤ tanhProtoQ θ 1 := by
    dsimp [tanhProtoQ, tanhProtoY]
    have hden : 1 + Real.exp (tanhProtoMargin θ 1) ≤ 1 + 2183699 / 1000000 := by
      linarith [(Real.exp_le_exp.mpr hm1_lt).trans he_m1]
    exact (by norm_num : (31410 / 100000 : ℝ) ≤ (1 + 2183699 / 1000000)⁻¹).trans
      (inv_anti₀ (by positivity) hden)
  have ht0 := abs_le.mp (tanh_tube_readout_diff_prod_le hcorr 0)
  have ht1 := abs_le.mp (tanh_tube_readout_diff_prod_le hcorr 1)
  have hpos0 : ∀ j : Fin 2, 0 ≤ tanhProtoH0 θ j 0 := fun j =>
    (tanh_box_protoH0_bounds hb j).1.1.trans' (by norm_num)
  have hpos1 : ∀ j : Fin 2, 0 ≤ tanhProtoH0 θ j 1 := fun j =>
    (tanh_box_protoH0_bounds hb j).2.1.1.trans' (by norm_num)
  have hh0_ub : ∀ j : Fin 2, tanhProtoH0 θ j 0 ≤ 3304 / 10000 := fun j => by
    have hdj := tanh_box_readoutDiff hb j
    dsimp [tanhProtoMargin] at hm0_lt
    have hp : tanhReadoutDiff θ j * tanhProtoH0 θ j 0 ≤ 30975 / 100000 := by
      rcases witness_fin2_cases j with rfl | rfl <;> linarith [hb.hb1_diff, ht0.1, ht0.2]
    nlinarith [hdj.1, hpos0 j]
  have hh1_tight : ∀ j : Fin 2, tanhProtoH0 θ j 1 ≤ 4803 / 10000 := fun j => by
    have hdj := tanh_box_readoutDiff hb j
    dsimp [tanhProtoMargin] at hm1_lt
    have hp : tanhReadoutDiff θ j * tanhProtoH0 θ j 1 ≤ 45026 / 100000 := by
      rcases witness_fin2_cases j with rfl | rfl <;> linarith [hb.hb1_diff, ht1.1, ht1.2]
    nlinarith [hdj.1, hpos1 j]
  have hh_ub : ∀ j : Fin 2, tanhProtoH0 θ j 0 ≤ 3304 / 10000 ∧ tanhProtoH0 θ j 1 ≤ 5311 / 10000 :=
    fun j => ⟨hh0_ub j, (hh1_tight j).trans (by norm_num)⟩
  refine ⟨hq0, hq1, hh_ub, fun j => ?_⟩
  dsimp [tanhProtoS0]
  constructor <;> nlinarith [hh0_ub j, hh1_tight j, hpos0 j, hpos1 j]

/-! ## Section 3: `Phase0SNR` (`a_min = 36 / 125`, `ξ_bar = 229 / 40000`, `b_coh = ![1, 0]`) -/

lemma tanh_b_coh_norm_eq_one : ‖tanhArch.b_coh‖ = 1 := by
  rw [← sq_eq_sq₀ (norm_nonneg _) zero_le_one, witnessEuclid_norm_sq, Fin.sum_univ_two]
  change (1 : ℝ) ^ 2 + (0 : ℝ) ^ 2 = 1 ^ 2; norm_num

private lemma tanh_poolGrad_coord_eq (θ : VanillaParams tanhSetting.model) (j : Fin 2) (c : Fin 2) :
    (-vanillaFirstLayerUnitPoolGrad tanhSetting (tanhArch.unitIdx j) θ) c =
      (256 : ℝ)⁻¹ *
        (128 * (tanhProtoQ θ 0 * tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * tanhProtoX 0 c) +
         127 * (tanhProtoQ θ 1 * tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * tanhProtoX 1 c) -
         1 * (tanhProtoQ θ 2 * tanhReadoutDiff θ j * tanhProtoS0 θ j 2 * tanhProtoX 2 c)) := by
  have hj : tanhArch.unitIdx j = j := Fin.ext rfl
  rw [hj]; dsimp only [vanillaFirstLayerUnitPoolGrad, tanhSetting]
  rw [PiLp.neg_apply, PiLp.smul_apply, smul_eq_mul, euclid_sum_apply]
  have hpt : ∀ u : Fin 256,
      (WithLp.toLp 2 (fun c' => (vanillaSampleCEGrad tanhSetting u θ 0).W j c') :
        VanillaInputEuclid tanhSetting) c =
      tanhProtoSignedQ θ (tanhProto u) * tanhReadoutDiff θ j *
        tanhProtoS0 θ j (tanhProto u) * tanhProtoX (tanhProto u) c := fun u => by
    change (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ)) ⟨0, Sum.inl (j, c)⟩ = _
    rw [tanh_sampleCEGrad_eq_smul_protoGrad]; dsimp [tanhProtoMarginGrad]; ring
  rw [Finset.sum_congr rfl fun u _ => hpt u]
  rw [sum_comp_proto tanhProto (fun p => tanhProtoSignedQ θ p * tanhReadoutDiff θ j *
    tanhProtoS0 θ j p * tanhProtoX p c)]
  have hc := tanh_clusterCount_eq
  dsimp [clusterCount] at hc
  rw [Fin.sum_univ_three, hc.1, hc.2.1, hc.2.2]
  dsimp [tanhProtoSignedQ]
  norm_num; ring

lemma tanh_ha_gain_lb (j : Fin 2) (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.InAllCorridors θ) (hm : ∀ s : Fin 1, tanhArch.stageMarginObs s θ < tanhArch.γ₀) :
    (36 / 125 : ℝ) ≤ poolAGainLoc tanhSetting tanhArch.unitIdx tanhArch.b_coh j θ := by
  have hb := tanh_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hd := tanh_box_readoutDiff hb j
  have hsat := tanh_sat_proto_bounds (hcorr 0) (hm 0)
  have hq := tanh_box_protoQ_bounds hb
  have hs := tanh_box_protoS0_bounds hb j
  have hinner : poolAGainLoc tanhSetting tanhArch.unitIdx tanhArch.b_coh j θ =
      (-vanillaFirstLayerUnitPoolGrad tanhSetting (tanhArch.unitIdx j) θ) 0 := by
    dsimp [poolAGainLoc]; rw [tanh_b_coh_norm_eq_one, one_pow, div_one]
    have hbc : tanhArch.b_coh = EuclideanSpace.single (0 : Fin 2) (1 : ℝ) := by
      ext c; fin_cases c <;> simp [tanhArch]
    rw [hbc, witness_inner_single_right, PiLp.neg_apply]
  rw [hinner, tanh_poolGrad_coord_eq]
  dsimp [tanhProtoX]; norm_num
  have hp0 : (37754 / 100000 : ℝ) * (15 / 16) * (89083 / 100000) ≤
      tanhProtoQ θ 0 * tanhReadoutDiff θ j * tanhProtoS0 θ j 0 :=
    mul_le_mul (mul_le_mul hsat.1 hd.1 (by norm_num) (by linarith [hsat.1]))
      (hsat.2.2.2 j).1 (by norm_num) (mul_nonneg (by linarith [hsat.1]) (by linarith [hd.1]))
  have hp1 : (31410 / 100000 : ℝ) * (15 / 16) * (76923 / 100000) ≤
      tanhProtoQ θ 1 * tanhReadoutDiff θ j * tanhProtoS0 θ j 1 :=
    mul_le_mul (mul_le_mul hsat.2.1 hd.1 (by norm_num) (by linarith [hsat.2.1]))
      (hsat.2.2.2 j).2 (by norm_num) (mul_nonneg (by linarith [hsat.2.1]) (by linarith [hd.1]))
  have hp2 : tanhProtoQ θ 2 * tanhReadoutDiff θ j * tanhProtoS0 θ j 2 ≤
      (24389 / 25000) * (101 / 64) * (98981 / 100000) := by
    rw [hs.2.2]
    have hq2p : 0 ≤ tanhProtoQ θ 2 := hq.2.2.1.trans' (by norm_num)
    have hs2p : 0 ≤ tanhProtoS0 θ j 0 := hs.1.1.trans' (by norm_num)
    exact mul_le_mul (mul_le_mul hq.2.2.2 hd.2 (by linarith [hd.1]) (by norm_num))
      hs.1.2 hs2p (by norm_num)
  linarith

lemma tanh_hξ_ub (j : Fin 2) (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.InAllCorridors θ) :
    ‖poolXiLoc tanhSetting tanhArch.unitIdx tanhArch.b_coh j θ‖ ≤ 229 / 40000 := by
  have hb := tanh_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hd := tanh_box_readoutDiff hb j
  have hq := tanh_box_protoQ_bounds hb
  have hs := tanh_box_protoS0_bounds hb j
  have h0 : poolXiLoc tanhSetting tanhArch.unitIdx tanhArch.b_coh j θ 0 = 0 := by
    dsimp [poolXiLoc, poolAGainLoc]
    rw [tanh_b_coh_norm_eq_one, one_pow, div_one]
    have hbc : tanhArch.b_coh = EuclideanSpace.single (0 : Fin 2) (1 : ℝ) := by
      ext c; fin_cases c <;> simp [tanhArch]
    rw [hbc, witness_inner_single_right, witness_single_coord_apply]
    simp only [↓reduceIte, PiLp.neg_apply]; ring
  have h1 : poolXiLoc tanhSetting tanhArch.unitIdx tanhArch.b_coh j θ 1 =
      (-vanillaFirstLayerUnitPoolGrad tanhSetting (tanhArch.unitIdx j) θ) 1 := by
    dsimp [poolXiLoc]
    have hb1 : tanhArch.b_coh 1 = 0 := rfl
    rw [hb1, mul_zero, sub_zero]
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), witnessEuclid_norm_sq, Fin.sum_univ_two, h0, h1,
    zero_pow (by norm_num), zero_add, ← sq_abs ((-vanillaFirstLayerUnitPoolGrad tanhSetting (tanhArch.unitIdx j) θ) 1),
    sq_le_sq₀ (abs_nonneg _) (by norm_num)]
  rw [tanh_poolGrad_coord_eq]
  dsimp [tanhProtoX]; norm_num
  have ht0 : 0 ≤ tanhProtoQ θ 0 * tanhReadoutDiff θ j * tanhProtoS0 θ j 0 ∧
      tanhProtoQ θ 0 * tanhReadoutDiff θ j * tanhProtoS0 θ j 0 ≤
        (23417 / 50000) * (101 / 64) * (98981 / 100000) := by
    have hq0p : 0 ≤ tanhProtoQ θ 0 := hq.1.1.trans' (by norm_num)
    have hs0p : 0 ≤ tanhProtoS0 θ j 0 := hs.1.1.trans' (by norm_num)
    exact ⟨mul_nonneg (mul_nonneg hq0p (by linarith [hd.1])) hs0p,
      mul_le_mul (mul_le_mul hq.1.2 hd.2 (by linarith [hd.1]) (by norm_num)) hs.1.2 hs0p (by norm_num)⟩
  have ht1 : 0 ≤ tanhProtoQ θ 1 * tanhReadoutDiff θ j * tanhProtoS0 θ j 1 ∧
      tanhProtoQ θ 1 * tanhReadoutDiff θ j * tanhProtoS0 θ j 1 ≤
        (11641 / 25000) * (101 / 64) * (98861 / 100000) := by
    have hq1p : 0 ≤ tanhProtoQ θ 1 := hq.2.1.1.trans' (by norm_num)
    have hs1p : 0 ≤ tanhProtoS0 θ j 1 := hs.2.1.1.trans' (by norm_num)
    exact ⟨mul_nonneg (mul_nonneg hq1p (by linarith [hd.1])) hs1p,
      mul_le_mul (mul_le_mul hq.2.1.2 hd.2 (by linarith [hd.1]) (by norm_num)) hs.2.1.2 hs1p (by norm_num)⟩
  have ht2 : 0 ≤ tanhProtoQ θ 2 * tanhReadoutDiff θ j * tanhProtoS0 θ j 2 ∧
      tanhProtoQ θ 2 * tanhReadoutDiff θ j * tanhProtoS0 θ j 2 ≤
        (24389 / 25000) * (101 / 64) * (98981 / 100000) := by
    rw [hs.2.2]
    have hq2p : 0 ≤ tanhProtoQ θ 2 := hq.2.2.1.trans' (by norm_num)
    have hs2p : 0 ≤ tanhProtoS0 θ j 0 := hs.1.1.trans' (by norm_num)
    exact ⟨mul_nonneg (mul_nonneg hq2p (by linarith [hd.1])) hs2p,
      mul_le_mul (mul_le_mul hq.2.2.2 hd.2 (by linarith [hd.1]) (by norm_num)) hs.1.2 hs2p (by norm_num)⟩
  have hdiv : |128 * (tanhProtoQ θ 0 * tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * (1 / 64)) +
        -(127 * (tanhProtoQ θ 1 * tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * (1 / 64))) -
      tanhProtoQ θ 2 * tanhReadoutDiff θ j * tanhProtoS0 θ j 2 * (1 / 64)| ≤ 229 / 40000 * 256 := by
    rw [abs_le]; constructor <;> linarith [ht0.1, ht0.2, ht1.1, ht1.2, ht2.1, ht2.2]
  linarith

/-! ## Section 4: Linear Box-Cone Step & Affine Drift Bounds (`G_cone = 1`) -/

def tanhConeDrift (r : Fin 25) : ℝ :=
  if r.val < 24 then
    let k : ℕ := r.val / 2
    if k = 0 ∨ k = 1 then (if r.val % 2 = 0 then 3 / 2500 else 2677 / 5000)
    else if k = 2 ∨ k = 3 then (if r.val % 2 = 0 then 119 / 500 else 2379 / 10000)
    else if k = 4 ∨ k = 5 then (if r.val % 2 = 0 then 7 / 5000 else 4763 / 10000)
    else if k = 6 ∨ k = 7 then (if r.val % 2 = 0 then 3 / 2500 else 303 / 625)
    else if k = 8 ∨ k = 9 then (if r.val % 2 = 0 then 303 / 625 else 3 / 2500)
    else if k = 10 then (if r.val % 2 = 0 then 0 else 4747 / 10000)
    else (if r.val % 2 = 0 then 4747 / 10000 else 0)
  else 0

def tanhConeDelta (r : Fin 25) : ℝ :=
  if r.val < 24 then
    let k : ℕ := r.val / 2
    if k = 0 ∨ k = 1 then (if r.val % 2 = 0 then 1 / 40 else 42 / 100)
    else if k = 2 ∨ k = 3 then (if r.val % 2 = 0 then 65 / 100 else 65 / 100)
    else if k = 4 ∨ k = 5 then (if r.val % 2 = 0 then 3 / 100 else 39 / 100)
    else if k = 6 ∨ k = 7 then (if r.val % 2 = 0 then 35 / 1000 else 33 / 100)
    else if k = 8 ∨ k = 9 then (if r.val % 2 = 0 then 33 / 100 else 35 / 1000)
    else if k = 10 then (if r.val % 2 = 0 then 32 / 1000 else 44 / 100)
    else (if r.val % 2 = 0 then 44 / 100 else 32 / 1000)
  else 32 / 1000

lemma tanh_coneDrift_nn (r : Fin 25) : 0 ≤ tanhConeDrift r := by
  fin_cases r <;> dsimp [tanhConeDrift] <;> norm_num

lemma tanh_hcone_init (r : Fin 25) :
    tanhConeThresh r + tanhConeDelta r ≤ tanhConeCoord r tanhTheta0 := by
  have heps : 0 < tanhSeedEps ∧ tanhSeedEps ≤ 1 / 10 ^ 12 := by
    dsimp [tanhSeedEps]; constructor <;> norm_num
  have hW0 : ∀ j c : Fin 2, (tanhTheta0 0).W j c =
      if c.val = 0 then (1 / 16 : ℝ) + (if j.val = 0 then tanhSeedEps else -tanhSeedEps) else 0 :=
    fun _ _ => rfl
  have hb0 : ∀ j : Fin 2, (tanhTheta0 0).b j = 1 / 8 := fun _ => rfl
  have hW1 : ∀ c j : Fin 2, (tanhTheta0 1).W c j =
      if c.val = 0 then (1 / 2 : ℝ) else -1 / 2 := fun _ _ => rfl
  have hb1 : ∀ c : Fin 2, (tanhTheta0 1).b c = 0 := fun _ => rfl
  by_cases hr : r.val < 24
  · dsimp [tanhConeCoord, tanhConeVec]; simp only [hr, ↓reduceDIte]
    rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
    fin_cases r <;> (try (dsimp at hr; omega)) <;>
      dsimp [tanhConeThresh, tanhConeDelta, tanhConeIdx, tanhBoxBounds, tanhConeGradCap,
        vanillaParamsToEuclid] <;>
      norm_num [hW0, hb0, hW1, hb1] <;> linarith [heps.1, heps.2]
  · dsimp [tanhConeCoord, tanhConeVec]; simp only [hr, ↓reduceDIte]
    obtain rfl : r = 24 := Fin.ext (by have := r.isLt; omega)
    rw [real_inner_smul_left, inner_sub_left, real_inner_comm, witness_inner_single_right,
      real_inner_comm, witness_inner_single_right]
    dsimp [tanhConeThresh, tanhConeDelta, tanhConeDiffGradCap, vanillaParamsToEuclid]
    change _ ≤ _ * ((tanhTheta0 1).b 0 - (tanhTheta0 1).b 1)
    rw [hb1, hb1]; norm_num

lemma tanh_hcone_drift_budget (r : Fin 25) :
    (1 / 42 : ℝ) + (118 : ℝ) * (tanhSetting.opt.η * tanhConeDrift r) ≤ tanhConeDelta r := by
  fin_cases r <;> dsimp [tanhConeDrift, tanhConeDelta, tanhSetting, tanhOpt] <;> norm_num

private lemma tanh_drift_pair {d_even d_odd cap val : ℝ}
    (hcap : 0 < cap) (hlo : -d_even * cap ≤ val) (hhi : val ≤ d_odd * cap) (ev : Bool) :
    -(if ev = true then d_even else d_odd) ≤ ((if ev = true then (1 : ℝ) else -1) / cap) * val := by
  cases ev
  · simp only [Bool.false_eq_true, ↓reduceIte]
    rw [neg_div, neg_mul, neg_le_neg_iff, one_div, inv_mul_le_iff₀ hcap]; linarith
  · simp only [↓reduceIte]
    rw [one_div, le_inv_mul_iff₀ hcap]; linarith

private lemma tanh_coneGradCap_pos (k : Fin 12) : 0 < tanhConeGradCap k := by
  fin_cases k <;> dsimp [tanhConeGradCap] <;> norm_num

private lemma tanh_mul_iv {a b lo_a hi_a lo_b hi_b : ℝ} (ha0 : 0 ≤ lo_a) (ha1 : lo_a ≤ a)
    (ha2 : a ≤ hi_a) (hb0 : 0 ≤ lo_b) (hb1 : lo_b ≤ b) (hb2 : b ≤ hi_b) :
    lo_a * lo_b ≤ a * b ∧ a * b ≤ hi_a * hi_b :=
  ⟨mul_le_mul ha1 hb1 hb0 (ha0.trans ha1),
   mul_le_mul ha2 hb2 (hb0.trans hb1) ((ha0.trans ha1).trans ha2)⟩

private lemma tanh_fin12_cases (k : Fin 12) :
    k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨
      k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 := by
  have hk := k.isLt
  rcases (by omega : k.val = 0 ∨ k.val = 1 ∨ k.val = 2 ∨ k.val = 3 ∨ k.val = 4 ∨ k.val = 5 ∨
      k.val = 6 ∨ k.val = 7 ∨ k.val = 8 ∨ k.val = 9 ∨ k.val = 10 ∨ k.val = 11) with
    h | h | h | h | h | h | h | h | h | h | h | h <;> [
      exact Or.inl (Fin.ext h); exact Or.inr (Or.inl (Fin.ext h));
      exact Or.inr (Or.inr (Or.inl (Fin.ext h))); exact Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h)))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h))))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h)))))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h))))))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h)))))))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h))))))))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h)))))))))));
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Fin.ext h)))))))))))]

private lemma tanh_cone_proto_coord_le {θ : VanillaParams tanhSetting.model}
    (hb : TanhBoxBounds θ) (p : Fin 3) (k : Fin 12) :
    |tanhProtoSignedQ θ p| * |tanhProtoMarginGrad θ p (tanhConeIdx k)| ≤ tanhConeGradCap k := by
  have hq := tanh_box_protoQ_bounds hb
  have hd := tanh_box_readoutDiff hb
  have hs := tanh_box_protoS0_bounds hb
  have hh := tanh_box_protoH0_bounds hb
  have hq_max : |tanhProtoSignedQ θ p| ≤ 24389 / 25000 := by
    dsimp [tanhProtoSignedQ]; rcases tanh_fin3_cases p with rfl | rfl | rfl <;> rw [abs_le] <;> norm_num <;>
      constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
  have hq_x0 : |tanhProtoSignedQ θ p| * |tanhProtoX p 0| ≤ 24389 / 25000 := by
    dsimp [tanhProtoSignedQ, tanhProtoX]; rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num
    · rw [abs_of_pos (by linarith [hq.1.1])]; linarith [hq.1.2]
    · rw [abs_of_pos (by linarith [hq.2.1.1])]; linarith [hq.2.1.2]
    · rw [abs_of_pos (by linarith [hq.2.2.1])]; linarith [hq.2.2.2]
  have hq_x1 : |tanhProtoSignedQ θ p| * |tanhProtoX p 1| ≤ 24389 / 1600000 := by
    have hx1 : |tanhProtoX p 1| ≤ 1 / 64 := by rcases tanh_fin3_cases p with rfl | rfl | rfl <;> dsimp [tanhProtoX] <;> norm_num
    nlinarith [hq_max, hx1, abs_nonneg (tanhProtoSignedQ θ p), abs_nonneg (tanhProtoX p 1)]
  have hdp : ∀ j : Fin 2, |tanhReadoutDiff θ j * tanhProtoS0 θ j p| ≤ (101 / 64) * (98981 / 100000) := fun j => by
    have hdj : |tanhReadoutDiff θ j| ≤ 101 / 64 := abs_le.mpr ⟨by linarith [(hd j).1], (hd j).2⟩
    have hsj : |tanhProtoS0 θ j p| ≤ 98981 / 100000 := by
      rcases tanh_fin3_cases p with rfl | rfl | rfl <;> rw [abs_le] <;> constructor <;>
        linarith [(hs j).1.1, (hs j).1.2, (hs j).2.1.1, (hs j).2.1.2, (hs j).2.2]
    rw [abs_mul]; exact mul_le_mul hdj hsj (abs_nonneg _) (by norm_num)
  have hq_h : ∀ j : Fin 2, |tanhProtoSignedQ θ p| * |tanhProtoH0 θ j p| ≤ 1743 / 2000 := fun j => by
    have hqb : |tanhProtoSignedQ θ p| ≤ if p.val = 0 then (23417 / 50000 : ℝ) else if p.val = 1 then 11641 / 25000 else 24389 / 25000 := by
      dsimp [tanhProtoSignedQ]; rcases tanh_fin3_cases p with rfl | rfl | rfl <;> rw [abs_le] <;> norm_num <;>
        constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
    have hhb : |tanhProtoH0 θ j p| ≤ if p.val = 1 then (92411 / 100000 : ℝ) else 3573 / 4000 := by
      rcases tanh_fin3_cases p with rfl | rfl | rfl <;> rw [abs_le] <;> norm_num <;> constructor <;>
        linarith [(hh j).1.1, (hh j).1.2, (hh j).2.1.1, (hh j).2.1.2, (hh j).2.2]
    rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num at hqb hhb <;>
      exact (mul_le_mul hqb hhb (abs_nonneg _) (by norm_num)).trans (by norm_num)
  have hnum0 : (24389 / 25000 : ℝ) * ((101 / 64) * (98981 / 100000)) ≤ 15239 / 10000 := by norm_num
  have hnum1 : (24389 / 1600000 : ℝ) * ((101 / 64) * (98981 / 100000)) ≤ 239 / 10000 := by norm_num
  rcases tanh_fin12_cases k with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · change |tanhProtoSignedQ θ p| * |tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p * tanhProtoX p 0| ≤ 15239 / 10000
    rw [abs_mul, mul_comm (|tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p|), ← mul_assoc]
    exact (mul_le_mul hq_x0 (hdp 0) (abs_nonneg _) (by norm_num)).trans hnum0
  · change |tanhProtoSignedQ θ p| * |tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p * tanhProtoX p 0| ≤ 15239 / 10000
    rw [abs_mul, mul_comm (|tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p|), ← mul_assoc]
    exact (mul_le_mul hq_x0 (hdp 1) (abs_nonneg _) (by norm_num)).trans hnum0
  · change |tanhProtoSignedQ θ p| * |tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p * tanhProtoX p 1| ≤ 239 / 10000
    rw [abs_mul, mul_comm (|tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p|), ← mul_assoc]
    exact (mul_le_mul hq_x1 (hdp 0) (abs_nonneg _) (by norm_num)).trans hnum1
  · change |tanhProtoSignedQ θ p| * |tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p * tanhProtoX p 1| ≤ 239 / 10000
    rw [abs_mul, mul_comm (|tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p|), ← mul_assoc]
    exact (mul_le_mul hq_x1 (hdp 1) (abs_nonneg _) (by norm_num)).trans hnum1
  · change |tanhProtoSignedQ θ p| * |tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p| ≤ 15239 / 10000
    exact (mul_le_mul hq_max (hdp 0) (abs_nonneg _) (by norm_num)).trans hnum0
  · change |tanhProtoSignedQ θ p| * |tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p| ≤ 15239 / 10000
    exact (mul_le_mul hq_max (hdp 1) (abs_nonneg _) (by norm_num)).trans hnum0
  · change |tanhProtoSignedQ θ p| * |tanhProtoH0 θ 0 p| ≤ 1743 / 2000; exact hq_h 0
  · change |tanhProtoSignedQ θ p| * |tanhProtoH0 θ 1 p| ≤ 1743 / 2000; exact hq_h 1
  · change |tanhProtoSignedQ θ p| * |-tanhProtoH0 θ 0 p| ≤ 1743 / 2000; rw [abs_neg]; exact hq_h 0
  · change |tanhProtoSignedQ θ p| * |-tanhProtoH0 θ 1 p| ≤ 1743 / 2000; rw [abs_neg]; exact hq_h 1
  · change |tanhProtoSignedQ θ p| * |(1 : ℝ)| ≤ 2439 / 2500; rw [abs_one, mul_one]; exact hq_max.trans (by norm_num)
  · change |tanhProtoSignedQ θ p| * |(-1 : ℝ)| ≤ 2439 / 2500; rw [abs_neg, abs_one, mul_one]; exact hq_max.trans (by norm_num)

private lemma tanh_cone_sample_grad_abs_le (r : Fin 25) (θ : VanillaParams tanhSetting.model)
    (u : Fin 256) (hcorr : tanhArch.InAllCorridors θ) :
    |inner ℝ (tanhConeVec r) (vanillaEuclidSampleCEGrad tanhSetting u (vanillaParamsToEuclid θ))| ≤ 1 := by
  have hb := tanh_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  dsimp [vanillaEuclidSampleCEGrad]; rw [hrt, tanh_sampleCEGrad_eq_smul_protoGrad]
  generalize tanhProto u = p
  by_cases hr : r.val < 24
  · dsimp [tanhConeVec]; simp only [hr, ↓reduceDIte]
    generalize (⟨r.val / 2, by omega⟩ : Fin 12) = k
    rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right, abs_mul]
    have hsmul : (tanhProtoSignedQ θ p • tanhProtoMarginGrad θ p) (tanhConeIdx k) =
        tanhProtoSignedQ θ p * tanhProtoMarginGrad θ p (tanhConeIdx k) := rfl
    rw [hsmul, abs_mul]
    have hcap_pos := tanh_coneGradCap_pos k
    have hsgn : |(if r.val % 2 = 0 then (1 : ℝ) else -1) / tanhConeGradCap k| = (tanhConeGradCap k)⁻¹ := by
      rw [abs_div, abs_of_pos hcap_pos, show |(if r.val % 2 = 0 then (1 : ℝ) else -1)| = 1 by split_ifs <;> norm_num, one_div]
    rw [hsgn, inv_mul_le_one₀ hcap_pos]
    exact tanh_cone_proto_coord_le hb p k
  · dsimp [tanhConeVec]; simp only [hr, ↓reduceDIte]
    obtain rfl : r = 24 := Fin.ext (by have := r.isLt; omega)
    rw [real_inner_smul_left, inner_sub_left, real_inner_comm, witness_inner_single_right,
      real_inner_comm, witness_inner_single_right, abs_mul]
    have hval : (tanhProtoSignedQ θ p • tanhProtoMarginGrad θ p) ⟨1, Sum.inr 0⟩ -
        (tanhProtoSignedQ θ p • tanhProtoMarginGrad θ p) ⟨1, Sum.inr 1⟩ = 2 * tanhProtoSignedQ θ p := by
      simp only [PiLp.smul_apply, smul_eq_mul]; dsimp [tanhProtoMarginGrad]; ring
    have hq := tanh_box_protoQ_bounds hb
    have hq_max : |tanhProtoSignedQ θ p| ≤ 24389 / 25000 := by
      dsimp [tanhProtoSignedQ]; rcases tanh_fin3_cases p with rfl | rfl | rfl <;> rw [abs_le] <;> norm_num <;>
        constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
    rw [hval, abs_mul, abs_of_pos (by dsimp [tanhConeDiffGradCap]; norm_num : (0 : ℝ) < 1 / tanhConeDiffGradCap)]
    dsimp [tanhConeDiffGradCap]; norm_num at hq_max ⊢; linarith

lemma tanh_hcone_step_bd (r : Fin 25) (θ : VanillaParams tanhSetting.model)
    (B : Fin 64 → Fin 256) (hcorr : tanhArch.InAllCorridors θ) :
    |tanhConeCoord r (vanillaCESGDStep tanhSetting B θ) - tanhConeCoord r θ| ≤
      tanhSetting.opt.η * 1 :=
  linear_cone_hcone_step_bd_of_eq tanhArch tanhConeCoord tanhConeVec (fun _ _ => rfl)
    (by dsimp [tanhSetting, tanhOpt]; norm_num) tanh_cone_sample_grad_abs_le r θ B hcorr

lemma tanh_hcone_affine_lb (r : Fin 25) (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.InAllCorridors θ) :
    ∃ (X : Fin 256 → ℝ) (c_curv : ℝ),
      (∀ u : Fin 256, |X u| ≤ tanhSetting.opt.η * 1) ∧
      -(tanhSetting.opt.η * tanhConeDrift r) ≤
        ((256 : ℝ)⁻¹ * ∑ u : Fin 256, X u) - c_curv ∧
      ∀ B : Fin 64 → Fin 256,
        ((64 : ℝ)⁻¹ * ∑ i : Fin 64, X (B i)) - c_curv ≤
          tanhConeCoord r (vanillaCESGDStep tanhSetting B θ) - tanhConeCoord r θ := by
  refine linear_cone_hcone_affine_lb_of_eq tanhArch tanhConeCoord tanhConeVec (fun _ _ => rfl)
    (by dsimp [tanhSetting, tanhOpt]; norm_num) tanh_cone_sample_grad_abs_le ?_ r θ hcorr
  intro r' θ' hc'
  have hb := tanh_boxBounds_of_inBoxCone (hc' 0).2.2
  have hq := tanh_box_protoQ_bounds hb
  have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
  have hs0 := tanh_box_protoS0_bounds hb 0; have hs1 := tanh_box_protoS0_bounds hb 1
  have hh0 := tanh_box_protoH0_bounds hb 0; have hh1 := tanh_box_protoH0_bounds hb 1
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ') = θ' := by ext i; rfl
  have hpool : ∀ f : Fin 3 → ℝ,
      ((256 : ℝ)⁻¹ * ∑ u : Fin 256, f (tanhProto u)) =
        (128 * f 0 + 127 * f 1 + 1 * f 2) / 256 := fun f => by
    rw [sum_comp_proto tanhProto f, Fin.sum_univ_three]
    have hc := tanh_clusterCount_eq; dsimp [clusterCount] at hc
    rw [hc.1, hc.2.1, hc.2.2]; norm_num; ring
  have hpool_vec : ∀ w : VanillaParamSpace tanhSetting.model,
      -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
          inner ℝ w (vanillaEuclidSampleCEGrad tanhSetting u (vanillaParamsToEuclid θ'))) =
        (128 * (tanhProtoQ θ' 0 * inner ℝ w (tanhProtoMarginGrad θ' 0)) +
         127 * (tanhProtoQ θ' 1 * inner ℝ w (tanhProtoMarginGrad θ' 1)) -
         1 * (tanhProtoQ θ' 2 * inner ℝ w (tanhProtoMarginGrad θ' 2))) / 256 := fun w => by
    have hpt : ∀ u : Fin 256,
        inner ℝ w (vanillaEuclidSampleCEGrad tanhSetting u (vanillaParamsToEuclid θ')) =
          tanhProtoSignedQ θ' (tanhProto u) * inner ℝ w (tanhProtoMarginGrad θ' (tanhProto u)) := fun u => by
      dsimp [vanillaEuclidSampleCEGrad]; rw [hrt, tanh_sampleCEGrad_eq_smul_protoGrad, real_inner_smul_right]
    simp_rw [hpt]
    rw [hpool (fun p => tanhProtoSignedQ θ' p * inner ℝ w (tanhProtoMarginGrad θ' p))]
    dsimp [tanhProtoSignedQ]; norm_num; ring
  change -tanhConeDrift r' ≤ -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
    inner ℝ (tanhConeVec r') (vanillaEuclidSampleCEGrad tanhSetting u (vanillaParamsToEuclid θ')))
  rw [hpool_vec]
  by_cases hr : r'.val < 24
  · dsimp [tanhConeVec]; simp only [hr, ↓reduceDIte]
    have hin : ∀ p, inner ℝ (((if r'.val % 2 = 0 then (1 : ℝ) else -1) /
          tanhConeGradCap ⟨r'.val / 2, by omega⟩) •
          EuclideanSpace.single (tanhConeIdx ⟨r'.val / 2, by omega⟩) (1 : ℝ))
          (tanhProtoMarginGrad θ' p) =
        ((if r'.val % 2 = 0 then (1 : ℝ) else -1) / tanhConeGradCap ⟨r'.val / 2, by omega⟩) *
          (tanhProtoMarginGrad θ' p (tanhConeIdx ⟨r'.val / 2, by omega⟩)) := fun p => by
      rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
    simp_rw [hin]
    have hqds0 : ∀ j : Fin 2, (611 / 25000 : ℝ) * (15 / 16 * (2021 / 10000)) ≤
          tanhProtoQ θ' 0 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 0) ∧
        tanhProtoQ θ' 0 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 0) ≤
          (23417 / 50000 : ℝ) * (101 / 64 * (98981 / 100000)) := fun j => by
      rcases witness_fin2_cases j with rfl | rfl <;>
        [have hds := tanh_mul_iv (by norm_num) hd0.1 hd0.2 (by norm_num) hs0.1.1 hs0.1.2;
         have hds := tanh_mul_iv (by norm_num) hd1.1 hd1.2 (by norm_num) hs1.1.1 hs1.1.2] <;>
        exact tanh_mul_iv (by norm_num) hq.1.1 hq.1.2 (by norm_num) hds.1 hds.2
    have hqds1 : ∀ j : Fin 2, (1111 / 50000 : ℝ) * (15 / 16 * (7301 / 50000)) ≤
          tanhProtoQ θ' 1 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 1) ∧
        tanhProtoQ θ' 1 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 1) ≤
          (11641 / 25000 : ℝ) * (101 / 64 * (98861 / 100000)) := fun j => by
      rcases witness_fin2_cases j with rfl | rfl <;>
        [have hds := tanh_mul_iv (by norm_num) hd0.1 hd0.2 (by norm_num) hs0.2.1.1 hs0.2.1.2;
         have hds := tanh_mul_iv (by norm_num) hd1.1 hd1.2 (by norm_num) hs1.2.1.1 hs1.2.1.2] <;>
        exact tanh_mul_iv (by norm_num) hq.2.1.1 hq.2.1.2 (by norm_num) hds.1 hds.2
    have hqds2 : ∀ j : Fin 2, (26583 / 50000 : ℝ) * (15 / 16 * (2021 / 10000)) ≤
          tanhProtoQ θ' 2 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 2) ∧
        tanhProtoQ θ' 2 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 2) ≤
          (24389 / 25000 : ℝ) * (101 / 64 * (98981 / 100000)) := fun j => by
      rcases witness_fin2_cases j with rfl | rfl <;>
        [(rw [hs0.2.2]; have hds := tanh_mul_iv (by norm_num) hd0.1 hd0.2 (by norm_num) hs0.1.1 hs0.1.2);
         (rw [hs1.2.2]; have hds := tanh_mul_iv (by norm_num) hd1.1 hd1.2 (by norm_num) hs1.1.1 hs1.1.2)] <;>
        exact tanh_mul_iv (by norm_num) hq.2.2.1 hq.2.2.2 (by norm_num) hds.1 hds.2
    have hqh0 : ∀ j : Fin 2, (611 / 25000 : ℝ) * (10097 / 100000) ≤ tanhProtoQ θ' 0 * tanhProtoH0 θ' j 0 ∧
        tanhProtoQ θ' 0 * tanhProtoH0 θ' j 0 ≤ (23417 / 50000 : ℝ) * (3573 / 4000) := fun j => by
      rcases witness_fin2_cases j with rfl | rfl <;>
        [exact tanh_mul_iv (by norm_num) hq.1.1 hq.1.2 (by norm_num) hh0.1.1 hh0.1.2;
         exact tanh_mul_iv (by norm_num) hq.1.1 hq.1.2 (by norm_num) hh1.1.1 hh1.1.2]
    have hqh1 : ∀ j : Fin 2, (1111 / 50000 : ℝ) * (2669 / 25000) ≤ tanhProtoQ θ' 1 * tanhProtoH0 θ' j 1 ∧
        tanhProtoQ θ' 1 * tanhProtoH0 θ' j 1 ≤ (11641 / 25000 : ℝ) * (92411 / 100000) := fun j => by
      rcases witness_fin2_cases j with rfl | rfl <;>
        [exact tanh_mul_iv (by norm_num) hq.2.1.1 hq.2.1.2 (by norm_num) hh0.2.1.1 hh0.2.1.2;
         exact tanh_mul_iv (by norm_num) hq.2.1.1 hq.2.1.2 (by norm_num) hh1.2.1.1 hh1.2.1.2]
    have hqh2 : ∀ j : Fin 2, (26583 / 50000 : ℝ) * (10097 / 100000) ≤ tanhProtoQ θ' 2 * tanhProtoH0 θ' j 2 ∧
        tanhProtoQ θ' 2 * tanhProtoH0 θ' j 2 ≤ (24389 / 25000 : ℝ) * (3573 / 4000) := fun j => by
      rcases witness_fin2_cases j with rfl | rfl <;>
        [(rw [hh0.2.2]; exact tanh_mul_iv (by norm_num) hq.2.2.1 hq.2.2.2 (by norm_num) hh0.1.1 hh0.1.2);
         (rw [hh1.2.2]; exact tanh_mul_iv (by norm_num) hq.2.2.1 hq.2.2.2 (by norm_num) hh1.1.1 hh1.1.2)]
    have hx0 : tanhProtoX 0 0 = 1 ∧ tanhProtoX 1 0 = 5 / 4 ∧ tanhProtoX 2 0 = 1 := by
      dsimp [tanhProtoX]; refine ⟨by norm_num, by norm_num, by norm_num⟩
    have hx1 : tanhProtoX 0 1 = 1 / 64 ∧ tanhProtoX 1 1 = -1 / 64 ∧ tanhProtoX 2 1 = 1 / 64 := by
      dsimp [tanhProtoX]; refine ⟨by norm_num, by norm_num, by norm_num⟩
    have hm1_x0 : ∀ j : Fin 2, tanhProtoQ θ' 1 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 1 * (5 / 4)) =
        5 / 4 * (tanhProtoQ θ' 1 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 1)) := fun _ => by ring
    have hm_p64 : ∀ p : Fin 3, ∀ j : Fin 2, tanhProtoQ θ' p * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j p * (1 / 64)) =
        1 / 64 * (tanhProtoQ θ' p * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j p)) := fun _ _ => by ring
    have hm_n64 : ∀ j : Fin 2, tanhProtoQ θ' 1 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 1 * (-1 / 64)) =
        -1 / 64 * (tanhProtoQ θ' 1 * (tanhReadoutDiff θ' j * tanhProtoS0 θ' j 1)) := fun _ => by ring
    set ev : Bool := decide (r'.val % 2 = 0)
    have hev_ite : ∀ x y : ℝ, (if r'.val % 2 = 0 then x else y) = (if ev = true then x else y) := fun _ _ => by
      dsimp [ev]; split_ifs <;> simp_all
    generalize hk : (⟨r'.val / 2, by omega⟩ : Fin 12) = k
    have hk_val : r'.val / 2 = k.val := congrArg Fin.val hk
    have hfac : ∀ c : ℝ, (128 * (tanhProtoQ θ' 0 * (c * tanhProtoMarginGrad θ' 0 (tanhConeIdx k))) +
         127 * (tanhProtoQ θ' 1 * (c * tanhProtoMarginGrad θ' 1 (tanhConeIdx k))) -
         1 * (tanhProtoQ θ' 2 * (c * tanhProtoMarginGrad θ' 2 (tanhConeIdx k)))) / 256 =
        c * ((128 * (tanhProtoQ θ' 0 * tanhProtoMarginGrad θ' 0 (tanhConeIdx k)) +
              127 * (tanhProtoQ θ' 1 * tanhProtoMarginGrad θ' 1 (tanhConeIdx k)) -
              1 * (tanhProtoQ θ' 2 * tanhProtoMarginGrad θ' 2 (tanhConeIdx k))) / 256) := fun _ => by ring
    have hdr_eq : tanhConeDrift r' =
        if k.val = 0 ∨ k.val = 1 then (if ev = true then 3 / 2500 else 2677 / 5000)
        else if k.val = 2 ∨ k.val = 3 then (if ev = true then 119 / 500 else 2379 / 10000)
        else if k.val = 4 ∨ k.val = 5 then (if ev = true then 7 / 5000 else 4763 / 10000)
        else if k.val = 6 ∨ k.val = 7 then (if ev = true then 3 / 2500 else 303 / 625)
        else if k.val = 8 ∨ k.val = 9 then (if ev = true then 303 / 625 else 3 / 2500)
        else if k.val = 10 then (if ev = true then 0 else 4747 / 10000)
        else (if ev = true then 4747 / 10000 else 0) := by
      dsimp [tanhConeDrift]; simp only [hr, ↓reduceIte, hev_ite, hk_val]
    rw [hdr_eq]; simp_rw [hev_ite, hfac]
    have h_cell : ∀ (d_ev d_od cap : ℝ) (k₀ : Fin 12) (f : Fin 3 → ℝ),
        0 < cap → (∀ p, tanhProtoMarginGrad θ' p (tanhConeIdx k₀) = f p) → tanhConeGradCap k₀ = cap →
        -d_ev * cap ≤ (128 * (tanhProtoQ θ' 0 * f 0) + 127 * (tanhProtoQ θ' 1 * f 1) - 1 * (tanhProtoQ θ' 2 * f 2)) / 256 →
        (128 * (tanhProtoQ θ' 0 * f 0) + 127 * (tanhProtoQ θ' 1 * f 1) - 1 * (tanhProtoQ θ' 2 * f 2)) / 256 ≤ d_od * cap →
        -(if ev = true then d_ev else d_od) ≤ ((if ev = true then (1 : ℝ) else -1) / tanhConeGradCap k₀) *
            ((128 * (tanhProtoQ θ' 0 * tanhProtoMarginGrad θ' 0 (tanhConeIdx k₀)) +
              127 * (tanhProtoQ θ' 1 * tanhProtoMarginGrad θ' 1 (tanhConeIdx k₀)) -
              1 * (tanhProtoQ θ' 2 * tanhProtoMarginGrad θ' 2 (tanhConeIdx k₀))) / 256) := fun d_ev d_od cap k₀ f hcap hmg heq hlo hhi => by
      rw [heq]; simp_rw [hmg]; exact tanh_drift_pair hcap hlo hhi ev
    clear hdr_eq hev_ite hfac hk_val hk
    rcases tanh_fin12_cases k with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      (conv_lhs => norm_num)
    · refine h_cell (3 / 2500) (2677 / 5000) (15239 / 10000) 0 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; rw [hx0.1, hx0.2.1, hx0.2.2, hm1_x0]; linarith [(hqds0 0).1, (hqds0 0).2, (hqds1 0).1, (hqds1 0).2, (hqds2 0).1, (hqds2 0).2])
    · refine h_cell (3 / 2500) (2677 / 5000) (15239 / 10000) 1 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; rw [hx0.1, hx0.2.1, hx0.2.2, hm1_x0]; linarith [(hqds0 1).1, (hqds0 1).2, (hqds1 1).1, (hqds1 1).2, (hqds2 1).1, (hqds2 1).2])
    · refine h_cell (119 / 500) (2379 / 10000) (239 / 10000) 2 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; rw [hx1.1, hx1.2.1, hx1.2.2, hm_p64, hm_n64, hm_p64]; linarith [(hqds0 0).1, (hqds0 0).2, (hqds1 0).1, (hqds1 0).2, (hqds2 0).1, (hqds2 0).2])
    · refine h_cell (119 / 500) (2379 / 10000) (239 / 10000) 3 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; rw [hx1.1, hx1.2.1, hx1.2.2, hm_p64, hm_n64, hm_p64]; linarith [(hqds0 1).1, (hqds0 1).2, (hqds1 1).1, (hqds1 1).2, (hqds2 1).1, (hqds2 1).2])
    · refine h_cell (7 / 5000) (4763 / 10000) (15239 / 10000) 4 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; linarith [(hqds0 0).1, (hqds0 0).2, (hqds1 0).1, (hqds1 0).2, (hqds2 0).1, (hqds2 0).2])
    · refine h_cell (7 / 5000) (4763 / 10000) (15239 / 10000) 5 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; linarith [(hqds0 1).1, (hqds0 1).2, (hqds1 1).1, (hqds1 1).2, (hqds2 1).1, (hqds2 1).2])
    · refine h_cell (3 / 2500) (303 / 625) (1743 / 2000) 6 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; linarith [(hqh0 0).1, (hqh0 0).2, (hqh1 0).1, (hqh1 0).2, (hqh2 0).1, (hqh2 0).2])
    · refine h_cell (3 / 2500) (303 / 625) (1743 / 2000) 7 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; linarith [(hqh0 1).1, (hqh0 1).2, (hqh1 1).1, (hqh1 1).2, (hqh2 1).1, (hqh2 1).2])
    · refine h_cell (303 / 625) (3 / 2500) (1743 / 2000) 8 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; linarith [(hqh0 0).1, (hqh0 0).2, (hqh1 0).1, (hqh1 0).2, (hqh2 0).1, (hqh2 0).2])
    · refine h_cell (303 / 625) (3 / 2500) (1743 / 2000) 9 _ (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> (dsimp [tanhProtoMarginGrad, tanhConeIdx]; linarith [(hqh0 1).1, (hqh0 1).2, (hqh1 1).1, (hqh1 1).2, (hqh2 1).1, (hqh2 1).2])
    · refine h_cell 0 (4747 / 10000) (2439 / 2500) 10 (fun _ => 1) (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
    · refine h_cell (4747 / 10000) 0 (2439 / 2500) 11 (fun _ => -1) (by norm_num) (fun _ => rfl) rfl ?_ ?_ <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
  · dsimp [tanhConeVec, tanhConeDrift]; simp only [hr, ↓reduceDIte]
    obtain rfl : r' = 24 := Fin.ext (by have := r'.isLt; omega)
    have hin24 : ∀ p, inner ℝ ((1 / tanhConeDiffGradCap) •
          (EuclideanSpace.single (⟨1, Sum.inr 0⟩ : VanillaParamIdx tanhSetting.model) (1 : ℝ) -
            EuclideanSpace.single (⟨1, Sum.inr 1⟩ : VanillaParamIdx tanhSetting.model) (1 : ℝ)))
          (tanhProtoMarginGrad θ' p) = 2 / tanhConeDiffGradCap := fun p => by
      rw [real_inner_smul_left, inner_sub_left, real_inner_comm, witness_inner_single_right,
        real_inner_comm, witness_inner_single_right]
      dsimp [tanhProtoMarginGrad]; ring
    simp_rw [hin24]; dsimp [tanhConeDiffGradCap]
    linarith [hq.1.1, hq.2.1.1, hq.2.2.2]

end
end
end Paper.CoherentFitting
