module

public import Paper.Witnesses.TwoStageTanh.Validate.Dynamics.CorridorBoxBounds
public import Paper.Witnesses.Common.TwoLayer.LinearConeDrift
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Dynamics.ConeAndPhase0Drift

Proves `Phase0SNR` (`a_min = 106 / 125`, `ξ_bar = 207 / 10000`, `b_coh = ![1, 0]`) and the
54-wall linear box-cone step & affine drift bounds (`G_cone = 1`, `tsConeDrift`, `tsConeDelta`,
`ts_cone_budget_136`) factored over the 15 parameter groups of `tsModel` (`2 → 4 → 3`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Factored Interval Arithmetic & Box Gradient Bounds -/

private lemma ts_mul_const_iv {a x x₀ x₁ lo hi : ℝ} (hx : x₀ ≤ x ∧ x ≤ x₁)
    (h0 : lo ≤ a * x₀ ∧ a * x₀ ≤ hi) (h1 : lo ≤ a * x₁ ∧ a * x₁ ≤ hi) :
    lo ≤ a * x ∧ a * x ≤ hi := by
  by_cases ha : 0 ≤ a
  · exact ⟨h0.1.trans (mul_le_mul_of_nonneg_left hx.1 ha), (mul_le_mul_of_nonneg_left hx.2 ha).trans h1.2⟩
  · have ha' : a ≤ 0 := le_of_not_ge ha
    exact ⟨h1.1.trans (mul_le_mul_of_nonpos_left hx.2 ha'), (mul_le_mul_of_nonpos_left hx.1 ha').trans h0.2⟩

private lemma ts_mul_iv {x y x₀ x₁ y₀ y₁ lo hi : ℝ}
    (hx : x₀ ≤ x ∧ x ≤ x₁) (hy : y₀ ≤ y ∧ y ≤ y₁)
    (h00 : lo ≤ x₀ * y₀ ∧ x₀ * y₀ ≤ hi := by norm_num) (h01 : lo ≤ x₀ * y₁ ∧ x₀ * y₁ ≤ hi := by norm_num)
    (h10 : lo ≤ x₁ * y₀ ∧ x₁ * y₀ ≤ hi := by norm_num) (h11 : lo ≤ x₁ * y₁ ∧ x₁ * y₁ ≤ hi := by norm_num) :
    lo ≤ x * y ∧ x * y ≤ hi :=
  ts_mul_const_iv hy
    (by simpa [mul_comm] using ts_mul_const_iv hx (by simpa [mul_comm] using h00) (by simpa [mul_comm] using h10))
    (by simpa [mul_comm] using ts_mul_const_iv hx (by simpa [mul_comm] using h01) (by simpa [mul_comm] using h11))

private lemma ts_mul_minmax {x y x₀ x₁ y₀ y₁ : ℝ}
    (hx : x₀ ≤ x ∧ x ≤ x₁) (hy : y₀ ≤ y ∧ y ≤ y₁) :
    min (min (x₀ * y₀) (x₀ * y₁)) (min (x₁ * y₀) (x₁ * y₁)) ≤ x * y ∧
    x * y ≤ max (max (x₀ * y₀) (x₀ * y₁)) (max (x₁ * y₀) (x₁ * y₁)) :=
  ts_mul_iv hx hy
    ⟨(min_le_left _ _).trans (min_le_left _ _), (le_max_left _ _).trans (le_max_left _ _)⟩
    ⟨(min_le_left _ _).trans (min_le_right _ _), (le_max_right _ _).trans (le_max_left _ _)⟩
    ⟨(min_le_right _ _).trans (min_le_left _ _), (le_max_left _ _).trans (le_max_right _ _)⟩
    ⟨(min_le_right _ _).trans (min_le_right _ _), (le_max_right _ _).trans (le_max_right _ _)⟩

private lemma ts_ceOutGrad_iv {θ : VanillaParams tsSetting.model} (hp : TsBoxProbs θ) :
    (((-131291 / 250000 : ℝ) ≤ tsProtoCEOutGrad θ 0 0 ∧ tsProtoCEOutGrad θ 0 0 ≤ -1029 / 200000) ∧
     ((1281 / 500000 : ℝ) ≤ tsProtoCEOutGrad θ 0 1 ∧ tsProtoCEOutGrad θ 0 1 ≤ 310463 / 1000000) ∧
     ((2563 / 1000000 : ℝ) ≤ tsProtoCEOutGrad θ 0 2 ∧ tsProtoCEOutGrad θ 0 2 ≤ 77597 / 250000)) ∧
    (((46933 / 100000 : ℝ) ≤ tsProtoCEOutGrad θ 1 0 ∧ tsProtoCEOutGrad θ 1 0 ≤ 994867 / 1000000) ∧
     ((-249361 / 250000 : ℝ) ≤ tsProtoCEOutGrad θ 1 1 ∧ tsProtoCEOutGrad θ 1 1 ≤ -17141 / 25000) ∧
     ((2557 / 1000000 : ℝ) ≤ tsProtoCEOutGrad θ 1 2 ∧ tsProtoCEOutGrad θ 1 2 ≤ 62857 / 200000)) ∧
    (((1573 / 500000 : ℝ) ≤ tsProtoCEOutGrad θ 2 0 ∧ tsProtoCEOutGrad θ 2 0 ≤ 483249 / 500000) ∧
     ((16381 / 1000000 : ℝ) ≤ tsProtoCEOutGrad θ 2 1 ∧ tsProtoCEOutGrad θ 2 1 ≤ 347741 / 500000) ∧
     ((-196721 / 200000 : ℝ) ≤ tsProtoCEOutGrad θ 2 2 ∧ tsProtoCEOutGrad θ 2 2 ≤ -304037 / 1000000)) ∧
    (((118709 / 250000 : ℝ) ≤ tsProtoCEOutGrad θ 3 0 ∧ tsProtoCEOutGrad θ 3 0 ≤ 198971 / 200000) ∧
     ((1281 / 500000 : ℝ) ≤ tsProtoCEOutGrad θ 3 1 ∧ tsProtoCEOutGrad θ 3 1 ≤ 310463 / 1000000) ∧
     ((-997437 / 1000000 : ℝ) ≤ tsProtoCEOutGrad θ 3 2 ∧ tsProtoCEOutGrad θ 3 2 ≤ -172403 / 250000)) := by
  dsimp [tsProtoCEOutGrad, tsProtoY]; have h3 := fun c => hp.hp3 c
  refine ⟨⟨⟨by linarith [hp.hp0.1.1], by linarith [hp.hp0.1.2]⟩, ⟨by linarith [hp.hp0.2.1.1], by linarith [hp.hp0.2.1.2]⟩, ⟨by linarith [hp.hp0.2.2.1], by linarith [hp.hp0.2.2.2]⟩⟩,
    ⟨⟨by linarith [hp.hp1.1.1], by linarith [hp.hp1.1.2]⟩, ⟨by linarith [hp.hp1.2.1.1], by linarith [hp.hp1.2.1.2]⟩, ⟨by linarith [hp.hp1.2.2.1], by linarith [hp.hp1.2.2.2]⟩⟩,
    ⟨⟨by linarith [hp.hp2.1.1], by linarith [hp.hp2.1.2]⟩, ⟨by linarith [hp.hp2.2.1.1], by linarith [hp.hp2.2.1.2]⟩, ⟨by linarith [hp.hp2.2.2.1], by linarith [hp.hp2.2.2.2]⟩⟩,
    ⟨⟨by linarith [hp.hp0.1.1, h3 0], by linarith [hp.hp0.1.2, h3 0]⟩, ⟨by linarith [hp.hp0.2.1.1, h3 1], by linarith [hp.hp0.2.1.2, h3 1]⟩, ⟨by linarith [hp.hp0.2.2.1, h3 2], by linarith [hp.hp0.2.2.2, h3 2]⟩⟩⟩

private def tsDZ (θ : VanillaParams tsSetting.model) (j : Fin 4) (p : Fin 4) : ℝ :=
  ∑ q : Fin 3, tsProtoCEOutGrad θ p q * (θ 1).W q j

private def tsDS (θ : VanillaParams tsSetting.model) (j : Fin 4) (p : Fin 4) : ℝ :=
  tsDZ θ j p * tsProtoS0 θ j p

private lemma ts_dz_cell (r0 r1 r2 : ℝ) {r0l r0h r1l r1h r2l r2h w0 w1 w2 w0l w0h w1l w1h w2l w2h lo hi : ℝ}
    (hr0 : r0l ≤ r0 ∧ r0 ≤ r0h) (hr1 : r1l ≤ r1 ∧ r1 ≤ r1h) (hr2 : r2l ≤ r2 ∧ r2 ≤ r2h)
    (hw0 : w0l ≤ w0 ∧ w0 ≤ w0h) (hw1 : w1l ≤ w1 ∧ w1 ≤ w1h) (hw2 : w2l ≤ w2 ∧ w2 ≤ w2h)
    (hlo : lo ≤ min (min (r0l*w0l) (r0l*w0h)) (min (r0h*w0l) (r0h*w0h)) +
      min (min (r1l*w1l) (r1l*w1h)) (min (r1h*w1l) (r1h*w1h)) +
      min (min (r2l*w2l) (r2l*w2h)) (min (r2h*w2l) (r2h*w2h)) := by norm_num)
    (hhi : max (max (r0l*w0l) (r0l*w0h)) (max (r0h*w0l) (r0h*w0h)) +
      max (max (r1l*w1l) (r1l*w1h)) (max (r1h*w1l) (r1h*w1h)) +
      max (max (r2l*w2l) (r2l*w2h)) (max (r2h*w2l) (r2h*w2h)) ≤ hi := by norm_num) :
    lo ≤ r0 * w0 + r1 * w1 + r2 * w2 ∧ r0 * w0 + r1 * w1 + r2 * w2 ≤ hi := by
  have p0 := ts_mul_minmax hr0 hw0; have p1 := ts_mul_minmax hr1 hw1; have p2 := ts_mul_minmax hr2 hw2
  exact ⟨by linarith, by linarith⟩

private lemma ts_dz_bounds {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hp : TsBoxProbs θ) :
    (∀ j : Fin 4, j.val < 2 →
      (-339729 / 250000 ≤ tsDZ θ j 0 ∧ tsDZ θ j 0 ≤ -1907 / 200000) ∧
      (97299 / 125000 ≤ tsDZ θ j 1 ∧ tsDZ θ j 1 ≤ 1253873 / 500000) ∧
      (-54263 / 250000 ≤ tsDZ θ j 2 ∧ tsDZ θ j 2 ≤ 610073 / 250000) ∧
      (197521 / 250000 ≤ tsDZ θ j 3 ∧ tsDZ θ j 3 ≤ 1253981 / 500000)) ∧
    (∀ j : Fin 4, 2 ≤ j.val →
      (-21841 / 125000 ≤ tsDZ θ j 0 ∧ tsDZ θ j 0 ≤ 5673 / 1000000) ∧
      (-23593 / 500000 ≤ tsDZ θ j 1 ∧ tsDZ θ j 1 ≤ 3891 / 12500) ∧
      (-11463 / 125000 ≤ tsDZ θ j 2 ∧ tsDZ θ j 2 ≤ 306443 / 1000000) ∧
      (-9283 / 200000 ≤ tsDZ θ j 3 ∧ tsDZ θ j 3 ≤ 38947 / 125000)) := by
  have hr := ts_ceOutGrad_iv hp
  refine ⟨fun j hj => ?_, fun j hj => ?_⟩ <;> dsimp [tsDZ] <;> simp only [Fin.sum_univ_three]
  · exact ⟨ts_dz_cell _ _ _ hr.1.1 hr.1.2.1 hr.1.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj),
      ts_dz_cell _ _ _ hr.2.1.1 hr.2.1.2.1 hr.2.1.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj),
      ts_dz_cell _ _ _ hr.2.2.1.1 hr.2.2.1.2.1 hr.2.2.1.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj),
      ts_dz_cell _ _ _ hr.2.2.2.1 hr.2.2.2.2.1 hr.2.2.2.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj)⟩
  · exact ⟨ts_dz_cell _ _ _ hr.1.1 hr.1.2.1 hr.1.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj),
      ts_dz_cell _ _ _ hr.2.1.1 hr.2.1.2.1 hr.2.1.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj),
      ts_dz_cell _ _ _ hr.2.2.1.1 hr.2.2.1.2.1 hr.2.2.1.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj),
      ts_dz_cell _ _ _ hr.2.2.2.1 hr.2.2.2.2.1 hr.2.2.2.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj)⟩

private lemma ts_ds_bounds {θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ) :
    (∀ j : Fin 4, j.val < 2 →
      (-13207813 / 10000000 ≤ tsDS θ j 0 ∧ tsDS θ j 0 ≤ -653 / 5000000) ∧
      (107971 / 10000000 ≤ tsDS θ j 1 ∧ tsDS θ j 1 ≤ 24422701 / 10000000) ∧
      (-54263 / 250000 ≤ tsDS θ j 2 ∧ tsDS θ j 2 ≤ 610073 / 250000) ∧
      (108273 / 10000000 ≤ tsDS θ j 3 ∧ tsDS θ j 3 ≤ 24375821 / 10000000)) ∧
    (∀ j : Fin 4, 2 ≤ j.val →
      (-417661 / 2500000 ≤ tsDS θ j 0 ∧ tsDS θ j 0 ≤ 27121 / 5000000) ∧
      (-450049 / 10000000 ≤ tsDS θ j 1 ∧ tsDS θ j 1 ≤ 2968913 / 10000000) ∧
      (-453533 / 5000000 ≤ tsDS θ j 2 ∧ tsDS θ j 2 ≤ 1515549 / 5000000) ∧
      (-443793 / 10000000 ≤ tsDS θ j 3 ∧ tsDS θ j 3 ≤ 1489551 / 5000000)) := by
  have hdz := ts_dz_bounds hb hp; have h3 : ∀ j : Fin 4, tsProtoS0 θ j 3 = tsProtoS0 θ j 0 := fun _ => rfl
  refine ⟨fun j hj => ⟨ts_mul_iv (hdz.1 j hj).1 (hs.hs01_0 j hj), ts_mul_iv (hdz.1 j hj).2.1 (hs.hs01_1 j hj),
      ts_mul_iv (hdz.1 j hj).2.2.1 (hs.hs01_2 j hj), ts_mul_iv (hdz.1 j hj).2.2.2 (by rw [h3]; exact hs.hs01_0 j hj)⟩,
    fun j hj => ⟨ts_mul_iv (hdz.2 j hj).1 (hs.hs23_0 j hj), ts_mul_iv (hdz.2 j hj).2.1 (hs.hs23_1 j hj),
      ts_mul_iv (hdz.2 j hj).2.2.1 (hs.hs23_2 j hj), ts_mul_iv (hdz.2 j hj).2.2.2 (by rw [h3]; exact hs.hs23_0 j hj)⟩⟩

/-! ## Section 2: `Phase0SNR` (`ξ_bar = 207 / 10000`, `a_min = 106 / 125`) -/

private lemma ts_b_coh_eq_single : tsArch.b_coh = EuclideanSpace.single (0 : Fin 2) (1 : ℝ) := by
  ext c; fin_cases c <;> simp [tsArch]

private lemma ts_poolGrad_coord_eq (θ : VanillaParams tsSetting.model)
    (j : Fin tsArch.k_copy) (hj2 : j.val < 2) (c : Fin 2) :
    (-vanillaFirstLayerUnitPoolGrad tsSetting (tsArch.unitIdx j) θ) c =
      -(1024 : ℝ)⁻¹ * (1021 * (tsDS θ ⟨j.val, by omega⟩ 0 * tsProtoX 0 c) +
         tsDS θ ⟨j.val, by omega⟩ 1 * tsProtoX 1 c +
         tsDS θ ⟨j.val, by omega⟩ 2 * tsProtoX 2 c +
         tsDS θ ⟨j.val, by omega⟩ 3 * tsProtoX 3 c) := by
  have hj : tsArch.unitIdx j = ⟨j.val, by dsimp [tsSetting, tsModel]; omega⟩ := Fin.ext rfl
  rw [hj]; dsimp only [vanillaFirstLayerUnitPoolGrad]
  rw [PiLp.neg_apply, PiLp.smul_apply, smul_eq_mul, euclid_sum_apply]
  have hpt : ∀ u : Fin 1024, (WithLp.toLp 2 (fun c' => (vanillaSampleCEGrad tsSetting u θ 0).W
      ⟨j.val, by dsimp [tsSetting, tsModel]; omega⟩ c') : VanillaInputEuclid tsSetting) c =
      tsDS θ ⟨j.val, by omega⟩ (tsProto u) * tsProtoX (tsProto u) c := fun u => by
    change vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)
      ⟨0, Sum.inl (⟨j.val, by dsimp [tsSetting, tsModel]; omega⟩, c)⟩ = _
    rw [ts_sampleCEGrad_eq θ u]; rfl
  rw [Finset.sum_congr rfl fun u _ => hpt u,
    ts_sum_comp_proto (fun p => tsDS θ ⟨j.val, by omega⟩ p * tsProtoX p c)]
  ring

lemma ts_hξ_ub (j : Fin tsArch.k_copy) (θ : VanillaParams tsSetting.model)
    (hcorr : tsArch.InAllCorridors θ) :
    ‖poolXiLoc tsSetting tsArch.unitIdx tsArch.b_coh j θ‖ ≤ 207 / 10000 := by
  have hj2 : j.val < 2 := by dsimp [tsArch] at j; exact j.isLt
  have hb := ts_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hs := ts_box_hs hb; have hds := (ts_ds_bounds hb hs (ts_box_probs hb hs)).1 ⟨j.val, by omega⟩ hj2
  have h0 : poolXiLoc tsSetting tsArch.unitIdx tsArch.b_coh j θ 0 = 0 := by
    dsimp [poolXiLoc, poolAGainLoc]
    rw [ts_b_coh_norm_eq_one, one_pow, div_one, ts_b_coh_eq_single, witness_inner_single_right, witness_single_coord_apply]
    simp only [↓reduceIte, PiLp.neg_apply]; ring
  have h1 : poolXiLoc tsSetting tsArch.unitIdx tsArch.b_coh j θ 1 =
      (-vanillaFirstLayerUnitPoolGrad tsSetting (tsArch.unitIdx j) θ) 1 := by
    dsimp [poolXiLoc]; have hb1 : tsArch.b_coh 1 = 0 := rfl; rw [hb1, mul_zero, sub_zero]
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), witnessEuclid_norm_sq,
    Fintype.sum_eq_single (1 : Fin _) (fun i hi => by
      have hi0 : i = 0 := Fin.ext (by
        have hlt : i.val < 2 := by simpa [tsSetting, tsModel] using i.isLt
        have h0v : (0 : Fin (tsSetting.model.widths 0)).val = 0 := rfl
        have h1v : (1 : Fin (tsSetting.model.widths 0)).val = 1 := rfl
        have hne : i.val ≠ 1 := fun h => hi (Fin.ext (h.trans h1v.symm))
        rw [h0v]; omega)
      rw [hi0, h0, zero_pow (by norm_num)]),
    h1, ← sq_abs ((-vanillaFirstLayerUnitPoolGrad tsSetting (tsArch.unitIdx j) θ) 1),
    sq_le_sq₀ (abs_nonneg _) (by norm_num), ts_poolGrad_coord_eq θ j hj2 1]
  norm_num [tsProtoX]; rw [← le_div_iff₀' (by norm_num : (0 : ℝ) < 1 / 1024), abs_le]; constructor <;>
    linarith [hds.1.1, hds.1.2, hds.2.1.1, hds.2.1.2, hds.2.2.2.1, hds.2.2.2.2]

lemma ts_ha_gain_lb (j : Fin tsArch.k_copy) (θ : VanillaParams tsSetting.model)
    (hcorr : tsArch.InAllCorridors θ) (hm : ∀ s : Fin 2, tsArch.stageMarginObs s θ < tsArch.γ₀) :
    (106 / 125 : ℝ) ≤ poolAGainLoc tsSetting tsArch.unitIdx tsArch.b_coh j θ := by
  have hj2 : j.val < 2 := by dsimp [tsArch] at j; exact j.isLt
  have hb := ts_boxBounds_of_inBoxCone (hcorr 0).2.2; have hs := ts_box_hs hb
  let j' : Fin 4 := ⟨j.val, by omega⟩; have hj' : j'.val < 2 := hj2
  have hds := (ts_ds_bounds hb hs (ts_box_probs hb hs)).1 j' hj'
  have hS0 : (860275802791 / 1000000000000 : ℝ) ≤ tsProtoS0 θ j' 0 := by
    have h := (ts_sat_h01_s01_bounds 0 (hcorr 0) (hm 0) j' hj').2.2
    simp only [Fin.val_zero, ↓reduceIte] at h; exact h
  have hm0_obs : tsArch.stageMarginObs 0 θ < 39 / 40 := hm 0
  have hm1_obs : tsArch.stageMarginObs 1 θ < 39 / 40 := hm 1
  have hm1 : tsProtoMargin θ 0 1 0 < 39 / 40 := by rw [← ts_stageMarginObs_1_eq θ]; exact hm1_obs
  have hm2 : tsProtoMargin θ 0 2 0 < 39 / 40 + 3663 / 500000000 := by
    have hobs := abs_le.mp (ts_stageMarginObs_0_sub_abs_le (hcorr 0).2.1); linarith [hobs.1, hm0_obs]
  set e1 : ℝ := Real.exp (-tsProtoMargin θ 0 1 0); set e2 : ℝ := Real.exp (-tsProtoMargin θ 0 2 0)
  have hexp_ub : Real.exp (39 / 40 + 3663 / 500000000) ≤ 662796658381 / 250000000000 :=
    ts_dyn_exp_ub16 (by norm_num) (by norm_num) (mid := 531416485863 / 500000000000) (by norm_num) (by norm_num)
  have he1_lo : (662796658381 / 250000000000 : ℝ)⁻¹ ≤ e1 := by
    dsimp [e1]; rw [Real.exp_neg]; exact inv_anti₀ (Real.exp_pos _) ((Real.exp_le_exp.mpr (by linarith)).trans hexp_ub)
  have he2_lo : (662796658381 / 250000000000 : ℝ)⁻¹ ≤ e2 := by
    dsimp [e2]; rw [Real.exp_neg]; exact inv_anti₀ (Real.exp_pos _) ((Real.exp_le_exp.mpr (by linarith)).trans hexp_ub)
  have hlog1 : tsProtoLogit θ 0 0 + -tsProtoMargin θ 0 1 0 = tsProtoLogit θ 1 0 := by
    dsimp [tsProtoLogit, tsProtoMargin, tsReadoutDiff]; simp only [Fin.sum_univ_four]; ring
  have hlog2 : tsProtoLogit θ 0 0 + -tsProtoMargin θ 0 2 0 = tsProtoLogit θ 2 0 := by
    dsimp [tsProtoLogit, tsProtoMargin, tsReadoutDiff]; simp only [Fin.sum_univ_four]; ring
  have hden_eq : (∑ k : Fin 3, Real.exp (tsProtoLogit θ k 0)) = Real.exp (tsProtoLogit θ 0 0) * (1 + e1 + e2) := by
    rw [Fin.sum_univ_three, mul_add, mul_add, mul_one, ← Real.exp_add, ← Real.exp_add, hlog1, hlog2]
  have hp1 : tsProtoSoftmax θ 1 0 = e1 / (1 + e1 + e2) := by
    dsimp [tsProtoSoftmax]; rw [hden_eq, show Real.exp (tsProtoLogit θ 1 0) = Real.exp (tsProtoLogit θ 0 0) * e1 by rw [← Real.exp_add, hlog1]]
    exact mul_div_mul_left _ _ (by positivity)
  have hp2 : tsProtoSoftmax θ 2 0 = e2 / (1 + e1 + e2) := by
    dsimp [tsProtoSoftmax]; rw [hden_eq, show Real.exp (tsProtoLogit θ 2 0) = Real.exp (tsProtoLogit θ 0 0) * e2 by rw [← Real.exp_add, hlog2]]
    exact mul_div_mul_left _ _ (by positivity)
  have hsm0_sub : tsProtoSoftmax θ 0 0 - 1 = -(e1 / (1 + e1 + e2) + e2 / (1 + e1 + e2)) := by
    linarith [ts_protoSoftmax_sum_one θ 0, hp1, hp2]
  have hce0 : tsProtoCEOutGrad θ 0 0 = tsProtoSoftmax θ 0 0 - 1 := by simp [tsProtoCEOutGrad, tsProtoY]
  have hce1 : tsProtoCEOutGrad θ 0 1 = tsProtoSoftmax θ 1 0 := by simp [tsProtoCEOutGrad, tsProtoY]
  have hce2 : tsProtoCEOutGrad θ 0 2 = tsProtoSoftmax θ 2 0 := by simp [tsProtoCEOutGrad, tsProtoY]
  have hdz_eq : -(∑ q : Fin 3, tsProtoCEOutGrad θ 0 q * (θ 1).W q j') =
      (tsReadoutDiff θ 0 1 j' * e1 + tsReadoutDiff θ 0 2 j' * e2) / (1 + e1 + e2) := by
    rw [Fin.sum_univ_three, hce0, hce1, hce2, hsm0_sub, hp1, hp2]; dsimp [tsReadoutDiff]; ring
  have hd01 : 7593 / 4096 ≤ tsReadoutDiff θ 0 1 j' := by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_01 j' hj', hb.hW1_1_01 j' hj']
  have hd02 : 3797 / 2048 ≤ tsReadoutDiff θ 0 2 j' := by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_01 j' hj', hb.hW1_2_01 j' hj']
  let e_lo : ℝ := (662796658381 / 250000000000 : ℝ)⁻¹
  let dz_lo : ℝ := (7593 / 4096 * e_lo + 3797 / 2048 * e_lo) / (1 + e_lo + e_lo)
  have hdz_lo : dz_lo ≤ -(∑ q : Fin 3, tsProtoCEOutGrad θ 0 q * (θ 1).W q j') := by
    rw [hdz_eq, le_div_iff₀ (by positivity), mul_add, mul_add, mul_one]
    have h1 := mul_le_mul_of_nonneg_left he1_lo (by dsimp [dz_lo, e_lo]; norm_num : 0 ≤ 7593 / 4096 - dz_lo)
    have h2 := mul_le_mul_of_nonneg_left he2_lo (by dsimp [dz_lo, e_lo]; norm_num : 0 ≤ 3797 / 2048 - dz_lo)
    have h3 : dz_lo = (7593 / 4096 - dz_lo) * e_lo + (3797 / 2048 - dz_lo) * e_lo := by dsimp [dz_lo, e_lo]; norm_num
    have h4 := add_le_add (mul_le_mul_of_nonneg_right hd01 (by positivity : 0 ≤ e1))
      (mul_le_mul_of_nonneg_right hd02 (by positivity : 0 ≤ e2))
    simp_rw [sub_mul] at h1 h2 h3; dsimp only [e_lo] at h3
    have hsum := add_le_add h1 h2
    rw [← h3] at hsum
    have h_alg : ∀ (d x y a b : ℝ), d ≤ (a - d * x) + (b - d * y) → d + d * x + d * y ≤ a + b :=
      fun _ _ _ _ _ h => by linarith
    exact (h_alg dz_lo e1 e2 _ _ hsum).trans h4
  have hp0_lo : dz_lo * (860275802791 / 1000000000000) ≤ -tsDS θ j' 0 := by
    rw [show -tsDS θ j' 0 = (-(∑ q : Fin 3, tsProtoCEOutGrad θ 0 q * (θ 1).W q j')) * tsProtoS0 θ j' 0 by dsimp [tsDS, tsDZ]; ring]
    exact mul_le_mul hdz_lo hS0 (by norm_num) (le_trans (by dsimp [dz_lo, e_lo]; norm_num) hdz_lo)
  have hinner : poolAGainLoc tsSetting tsArch.unitIdx tsArch.b_coh j θ = (-vanillaFirstLayerUnitPoolGrad tsSetting (tsArch.unitIdx j) θ) 0 := by
    dsimp [poolAGainLoc]; rw [ts_b_coh_norm_eq_one, one_pow, div_one, ts_b_coh_eq_single, witness_inner_single_right, PiLp.neg_apply]
  rw [hinner, ts_poolGrad_coord_eq θ j hj2 0]; norm_num [tsProtoX]
  dsimp only [dz_lo, e_lo] at hp0_lo; linarith [hp0_lo, hds.2.1.2, hds.2.2.1.1, hds.2.2.2.2]

/-! ## Section 3: 54-Wall Box-Cone Drift, Step & Affine Bounds (`G_cone = 1`) -/

def tsConeGroup (k : Fin 27) : Fin 15 :=
  if k.val = 0 ∨ k.val = 2 then 0 else if k.val = 1 ∨ k.val = 3 then 1
  else if k.val = 4 ∨ k.val = 6 then 2 else if k.val = 5 ∨ k.val = 7 then 3
  else if k.val = 8 ∨ k.val = 9 then 4 else if k.val = 10 ∨ k.val = 11 then 5
  else if k.val = 12 ∨ k.val = 13 then 6 else if k.val = 14 ∨ k.val = 15 then 7
  else if k.val = 16 ∨ k.val = 17 then 8 else if k.val = 18 ∨ k.val = 19 then 9
  else if k.val = 20 ∨ k.val = 21 then 10 else if k.val = 22 ∨ k.val = 23 then 11
  else if k.val = 24 then 12 else if k.val = 25 then 13 else 14

def tsGroupBounds (g : Fin 15) : ℝ × ℝ × ℝ × ℝ :=
  if g.val = 0 then (201 / 100000, 271117 / 500000, 1063 / 100000, 4152 / 10000)
  else if g.val = 1 then (917 / 1000000, 541689 / 1000000, 2556 / 100000, 4282 / 10000)
  else if g.val = 2 then (20267 / 1000000, 138677 / 250000, 2378 / 100000, 38954 / 100000)
  else if g.val = 3 then (9657 / 500000, 560143 / 1000000, 15583 / 100000, 51944 / 100000)
  else if g.val = 4 then (1437 / 500000, 270687 / 500000, 1129 / 100000, 41464 / 100000)
  else if g.val = 5 then (20901 / 1000000, 553961 / 1000000, 249 / 10000, 38962 / 100000)
  else if g.val = 6 then (27 / 15625, 131761 / 250000, 1087 / 100000, 40471 / 100000)
  else if g.val = 7 then (0, 32621 / 62500, 994 / 100000, 39281 / 100000)
  else if g.val = 8 then (3181 / 10000, 329 / 250000, 24744 / 100000, 1059 / 100000)
  else if g.val = 9 then (157239 / 500000, 547 / 1000000, 24002 / 100000, 1041 / 100000)
  else if g.val = 10 then (63683 / 200000, 1199 / 1000000, 24768 / 100000, 1035 / 100000)
  else if g.val = 11 then (318063 / 1000000, 0, 24268 / 100000, 1 / 100)
  else if g.val = 12 then (0, 26269 / 50000, 957 / 100000, 40342 / 100000)
  else if g.val = 13 then (317789 / 1000000, 0, 24744 / 100000, 954 / 100000)
  else (316749 / 1000000, 0, 24646 / 100000, 954 / 100000)

def tsConeDrift (r : Fin 54) : ℝ :=
  let b := tsGroupBounds (tsConeGroup ⟨r.val / 2, by omega⟩)
  if r.val % 2 = 0 then b.1 else b.2.1

def tsConeDelta (r : Fin 54) : ℝ :=
  let b := tsGroupBounds (tsConeGroup ⟨r.val / 2, by omega⟩)
  if r.val % 2 = 0 then b.2.2.1 else b.2.2.2

lemma ts_coneDrift_nn (r : Fin 54) : 0 ≤ tsConeDrift r := by
  dsimp [tsConeDrift]; generalize tsConeGroup ⟨r.val / 2, by omega⟩ = g
  split_ifs <;> fin_cases g <;> norm_num [tsGroupBounds]

lemma ts_cone_budget_136 (r : Fin 54) :
    (1 / 112 : ℝ) + (136 : ℝ) * ((1 / 200 : ℝ) * tsConeDrift r) ≤ tsConeDelta r := by
  dsimp [tsConeDrift, tsConeDelta]; generalize tsConeGroup ⟨r.val / 2, by omega⟩ = g
  split_ifs <;> fin_cases g <;> norm_num [tsGroupBounds]

private lemma ts_coneGradCap_pos (k : Fin 27) : 0 < tsConeGradCap k := by
  fin_cases k <;> dsimp [tsConeGradCap] <;> norm_num

private lemma ts_theta0_cone_box (k : Fin 27) :
    (tsBoxBounds k).1 + (tsGroupBounds (tsConeGroup k)).2.2.1 * tsConeGradCap k ≤ vanillaParamsToEuclid tsTheta0 (tsConeIdx k) ∧
    vanillaParamsToEuclid tsTheta0 (tsConeIdx k) ≤ (tsBoxBounds k).2 - (tsGroupBounds (tsConeGroup k)).2.2.2 * tsConeGradCap k := by
  have heps : 0 < tsSeedEps ∧ tsSeedEps ≤ 1 / 10 ^ 14 := by dsimp [tsSeedEps]; constructor <;> norm_num
  fin_cases k <;> dsimp [vanillaParamsToEuclid, tsBoxBounds, tsConeIdx, tsTheta0, tsConeGroup, tsGroupBounds, tsConeGradCap] <;>
    norm_num <;> constructor <;> linarith [heps.1, heps.2]

lemma ts_hcone_init (r : Fin 54) : tsConeThresh r + tsConeDelta r ≤ tsConeCoord r tsTheta0 := by
  set k : Fin 27 := ⟨r.val / 2, by omega⟩; have hk_pos := ts_coneGradCap_pos k; have hbd := ts_theta0_cone_box k
  dsimp [tsConeCoord, tsConeVec, tsConeThresh, tsConeDelta]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
  split_ifs
  · rw [one_div, inv_mul_eq_div, le_div_iff₀ hk_pos, add_mul, div_mul_cancel₀ _ hk_pos.ne']; exact hbd.1
  · rw [show (-1 / tsConeGradCap k) * vanillaParamsToEuclid tsTheta0 (tsConeIdx k) =
        -(vanillaParamsToEuclid tsTheta0 (tsConeIdx k)) / tsConeGradCap k by ring,
      le_div_iff₀ hk_pos, add_mul, div_mul_cancel₀ _ hk_pos.ne']; linarith [hbd.2]

private lemma ts_grad_cell {f : Fin 4 → ℝ} {lo0 hi0 lo1 hi1 lo2 hi2 lo3 hi3 cap d_lo d_hi : ℝ}
    (h0 : lo0 ≤ f 0 ∧ f 0 ≤ hi0) (h1 : lo1 ≤ f 1 ∧ f 1 ≤ hi1)
    (h2 : lo2 ≤ f 2 ∧ f 2 ≤ hi2) (h3 : lo3 ≤ f 3 ∧ f 3 ≤ hi3)
    (hc0 : -cap ≤ lo0 ∧ hi0 ≤ cap := by norm_num) (hc1 : -cap ≤ lo1 ∧ hi1 ≤ cap := by norm_num)
    (hc2 : -cap ≤ lo2 ∧ hi2 ≤ cap := by norm_num) (hc3 : -cap ≤ lo3 ∧ hi3 ≤ cap := by norm_num)
    (hpm_lo : -d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * lo0 + lo1 + lo2 + lo3) := by norm_num)
    (hpm_hi : (1024 : ℝ)⁻¹ * (1021 * hi0 + hi1 + hi2 + hi3) ≤ d_lo * cap := by norm_num) :
    (∀ p : Fin 4, |f p| ≤ cap) ∧
    (-d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * f 0 + f 1 + f 2 + f 3) ∧
     (1024 : ℝ)⁻¹ * (1021 * f 0 + f 1 + f 2 + f 3) ≤ d_lo * cap) :=
  ⟨fun p => by fin_cases p <;> dsimp <;> rw [abs_le] <;> constructor <;> linarith [h0.1, h0.2, h1.1, h1.2, h2.1, h2.2, h3.1, h3.2],
    ⟨by linarith [h0.1, h1.1, h2.1, h3.1], by linarith [h0.2, h1.2, h2.2, h3.2]⟩⟩

private lemma ts_w0_0_cell {θ : VanillaParams tsSetting.model} {j : Fin 4} {c : Fin 2} (hc : c = 0)
    {l0 h0 l1 h1 l2 h2 l3 h3 cap d_lo d_hi : ℝ}
    (f0 : l0 ≤ tsDS θ j 0 ∧ tsDS θ j 0 ≤ h0) (f1 : l1 ≤ tsDS θ j 1 ∧ tsDS θ j 1 ≤ h1)
    (f2 : l2 ≤ tsDS θ j 2 ∧ tsDS θ j 2 ≤ h2) (f3 : l3 ≤ tsDS θ j 3 ∧ tsDS θ j 3 ≤ h3)
    (hc0 : -cap ≤ l0 * (5 / 4) ∧ h0 * (5 / 4) ≤ cap := by norm_num) (hc1 : -cap ≤ l1 * (5 / 4) ∧ h1 * (5 / 4) ≤ cap := by norm_num)
    (hc2 : -cap ≤ h2 * (-5 / 4) ∧ l2 * (-5 / 4) ≤ cap := by norm_num) (hc3 : -cap ≤ l3 * (5 / 4) ∧ h3 * (5 / 4) ≤ cap := by norm_num)
    (hpm_lo : -d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * (l0 * (5 / 4)) + l1 * (5 / 4) + h2 * (-5 / 4) + l3 * (5 / 4)) := by norm_num)
    (hpm_hi : (1024 : ℝ)⁻¹ * (1021 * (h0 * (5 / 4)) + h1 * (5 / 4) + l2 * (-5 / 4) + h3 * (5 / 4)) ≤ d_lo * cap := by norm_num) :
    (∀ p : Fin 4, |tsDS θ j p * tsProtoX p c| ≤ cap) ∧
    (-d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * (tsDS θ j 0 * tsProtoX 0 c) + tsDS θ j 1 * tsProtoX 1 c + tsDS θ j 2 * tsProtoX 2 c + tsDS θ j 3 * tsProtoX 3 c) ∧
     (1024 : ℝ)⁻¹ * (1021 * (tsDS θ j 0 * tsProtoX 0 c) + tsDS θ j 1 * tsProtoX 1 c + tsDS θ j 2 * tsProtoX 2 c + tsDS θ j 3 * tsProtoX 3 c) ≤ d_lo * cap) :=
  ts_grad_cell (by rw [hc]; dsimp [tsProtoX]; constructor <;> linarith [f0.1, f0.2])
    (by rw [hc]; dsimp [tsProtoX]; constructor <;> linarith [f1.1, f1.2])
    (by rw [hc]; dsimp [tsProtoX]; constructor <;> linarith [f2.1, f2.2]) (by rw [hc]; dsimp [tsProtoX]; constructor <;> linarith [f3.1, f3.2])
    hc0 hc1 hc2 hc3 hpm_lo hpm_hi

private lemma ts_w0_1_cell {θ : VanillaParams tsSetting.model} {j : Fin 4} {c : Fin 2} (hc : c = 1)
    {l0 h0 l1 h1 l3 h3 cap d_lo d_hi : ℝ}
    (f0 : l0 ≤ tsDS θ j 0 ∧ tsDS θ j 0 ≤ h0) (f1 : l1 ≤ tsDS θ j 1 ∧ tsDS θ j 1 ≤ h1) (f3 : l3 ≤ tsDS θ j 3 ∧ tsDS θ j 3 ≤ h3)
    (hc0 : -cap ≤ l0 * (1 / 64) ∧ h0 * (1 / 64) ≤ cap := by norm_num) (hc1 : -cap ≤ h1 * (-1 / 64) ∧ l1 * (-1 / 64) ≤ cap := by norm_num)
    (hc2 : -cap ≤ (0 : ℝ) ∧ (0 : ℝ) ≤ cap := by norm_num) (hc3 : -cap ≤ l3 * (1 / 64) ∧ h3 * (1 / 64) ≤ cap := by norm_num)
    (hpm_lo : -d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * (l0 * (1 / 64)) + h1 * (-1 / 64) + 0 + l3 * (1 / 64)) := by norm_num)
    (hpm_hi : (1024 : ℝ)⁻¹ * (1021 * (h0 * (1 / 64)) + l1 * (-1 / 64) + 0 + h3 * (1 / 64)) ≤ d_lo * cap := by norm_num) :
    (∀ p : Fin 4, |tsDS θ j p * tsProtoX p c| ≤ cap) ∧
    (-d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * (tsDS θ j 0 * tsProtoX 0 c) + tsDS θ j 1 * tsProtoX 1 c + tsDS θ j 2 * tsProtoX 2 c + tsDS θ j 3 * tsProtoX 3 c) ∧
     (1024 : ℝ)⁻¹ * (1021 * (tsDS θ j 0 * tsProtoX 0 c) + tsDS θ j 1 * tsProtoX 1 c + tsDS θ j 2 * tsProtoX 2 c + tsDS θ j 3 * tsProtoX 3 c) ≤ d_lo * cap) :=
  ts_grad_cell (by rw [hc]; dsimp [tsProtoX]; constructor <;> linarith [f0.1, f0.2])
    (by rw [hc]; dsimp [tsProtoX]; constructor <;> linarith [f1.1, f1.2])
    (by rw [hc]; dsimp [tsProtoX]; norm_num) (by rw [hc]; dsimp [tsProtoX]; constructor <;> linarith [f3.1, f3.2])
    hc0 hc1 hc2 hc3 hpm_lo hpm_hi

private lemma ts_w1_cell {θ : VanillaParams tsSetting.model} (c : Fin 3) (j : Fin 4)
    {rl0 rh0 rl1 rh1 rl2 rh2 rl3 rh3 hl0 hh0 hl1 hh1 hl2 hh2 hl3 hh3 cap d_lo d_hi : ℝ}
    (hr0 : rl0 ≤ tsProtoCEOutGrad θ 0 c ∧ tsProtoCEOutGrad θ 0 c ≤ rh0) (hr1 : rl1 ≤ tsProtoCEOutGrad θ 1 c ∧ tsProtoCEOutGrad θ 1 c ≤ rh1)
    (hr2 : rl2 ≤ tsProtoCEOutGrad θ 2 c ∧ tsProtoCEOutGrad θ 2 c ≤ rh2) (hr3 : rl3 ≤ tsProtoCEOutGrad θ 3 c ∧ tsProtoCEOutGrad θ 3 c ≤ rh3)
    (hh0' : hl0 ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ hh0) (hh1' : hl1 ≤ tsProtoH0 θ j 1 ∧ tsProtoH0 θ j 1 ≤ hh1)
    (hh2' : hl2 ≤ tsProtoH0 θ j 2 ∧ tsProtoH0 θ j 2 ≤ hh2) (hh3' : hl3 ≤ tsProtoH0 θ j 3 ∧ tsProtoH0 θ j 3 ≤ hh3)
    (hc0 : -cap ≤ min (min (rl0*hl0) (rl0*hh0)) (min (rh0*hl0) (rh0*hh0)) ∧ max (max (rl0*hl0) (rl0*hh0)) (max (rh0*hl0) (rh0*hh0)) ≤ cap := by norm_num)
    (hc1 : -cap ≤ min (min (rl1*hl1) (rl1*hh1)) (min (rh1*hl1) (rh1*hh1)) ∧ max (max (rl1*hl1) (rl1*hh1)) (max (rh1*hl1) (rh1*hh1)) ≤ cap := by norm_num)
    (hc2 : -cap ≤ min (min (rl2*hl2) (rl2*hh2)) (min (rh2*hl2) (rh2*hh2)) ∧ max (max (rl2*hl2) (rl2*hh2)) (max (rh2*hl2) (rh2*hh2)) ≤ cap := by norm_num)
    (hc3 : -cap ≤ min (min (rl3*hl3) (rl3*hh3)) (min (rh3*hl3) (rh3*hh3)) ∧ max (max (rl3*hl3) (rl3*hh3)) (max (rh3*hl3) (rh3*hh3)) ≤ cap := by norm_num)
    (hpm_lo : -d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * min (min (rl0*hl0) (rl0*hh0)) (min (rh0*hl0) (rh0*hh0)) +
      min (min (rl1*hl1) (rl1*hh1)) (min (rh1*hl1) (rh1*hh1)) + min (min (rl2*hl2) (rl2*hh2)) (min (rh2*hl2) (rh2*hh2)) +
      min (min (rl3*hl3) (rl3*hh3)) (min (rh3*hl3) (rh3*hh3))) := by norm_num)
    (hpm_hi : (1024 : ℝ)⁻¹ * (1021 * max (max (rl0*hl0) (rl0*hh0)) (max (rh0*hl0) (rh0*hh0)) +
      max (max (rl1*hl1) (rl1*hh1)) (max (rh1*hl1) (rh1*hh1)) + max (max (rl2*hl2) (rl2*hh2)) (max (rh2*hl2) (rh2*hh2)) +
      max (max (rl3*hl3) (rl3*hh3)) (max (rh3*hl3) (rh3*hh3))) ≤ d_lo * cap := by norm_num) :
    (∀ p : Fin 4, |tsProtoCEOutGrad θ p c * tsProtoH0 θ j p| ≤ cap) ∧
    (-d_hi * cap ≤ (1024 : ℝ)⁻¹ * (1021 * (tsProtoCEOutGrad θ 0 c * tsProtoH0 θ j 0) + tsProtoCEOutGrad θ 1 c * tsProtoH0 θ j 1 +
        tsProtoCEOutGrad θ 2 c * tsProtoH0 θ j 2 + tsProtoCEOutGrad θ 3 c * tsProtoH0 θ j 3) ∧
     (1024 : ℝ)⁻¹ * (1021 * (tsProtoCEOutGrad θ 0 c * tsProtoH0 θ j 0) + tsProtoCEOutGrad θ 1 c * tsProtoH0 θ j 1 +
        tsProtoCEOutGrad θ 2 c * tsProtoH0 θ j 2 + tsProtoCEOutGrad θ 3 c * tsProtoH0 θ j 3) ≤ d_lo * cap) :=
  ts_grad_cell (ts_mul_minmax hr0 hh0') (ts_mul_minmax hr1 hh1') (ts_mul_minmax hr2 hh2') (ts_mul_minmax hr3 hh3')
    hc0 hc1 hc2 hc3 hpm_lo hpm_hi

private lemma ts_protoComboGrad_tsConeIdx_eq (θ : VanillaParams tsSetting.model) (k : Fin 27) (p : Fin 4) :
    tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) (tsConeIdx k) =
      if hk8 : k.val < 8 then tsDS θ ⟨k.val / 2, by omega⟩ p * tsProtoX p ⟨k.val % 2, by omega⟩
      else if hk12 : k.val < 12 then tsDS θ ⟨k.val - 8, by omega⟩ p
      else if hk24 : k.val < 24 then
        tsProtoCEOutGrad θ p ⟨(k.val - 12) / 4, by omega⟩ * tsProtoH0 θ ⟨(k.val - 12) % 4, by omega⟩ p
      else tsProtoCEOutGrad θ p ⟨k.val - 24, by omega⟩ := by
  fin_cases k <;> rfl

private lemma ts_cone_group_grad_bounds {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (k : Fin 27) :
    (∀ p : Fin 4, |tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) (tsConeIdx k)| ≤ tsConeGradCap k) ∧
    (-(tsGroupBounds (tsConeGroup k)).2.1 * tsConeGradCap k ≤
        (1024 : ℝ)⁻¹ * (1021 * tsProtoComboGrad θ 0 (tsProtoCEOutGrad θ 0) (tsConeIdx k) +
          tsProtoComboGrad θ 1 (tsProtoCEOutGrad θ 1) (tsConeIdx k) +
          tsProtoComboGrad θ 2 (tsProtoCEOutGrad θ 2) (tsConeIdx k) +
          tsProtoComboGrad θ 3 (tsProtoCEOutGrad θ 3) (tsConeIdx k)) ∧
     (1024 : ℝ)⁻¹ * (1021 * tsProtoComboGrad θ 0 (tsProtoCEOutGrad θ 0) (tsConeIdx k) +
          tsProtoComboGrad θ 1 (tsProtoCEOutGrad θ 1) (tsConeIdx k) +
          tsProtoComboGrad θ 2 (tsProtoCEOutGrad θ 2) (tsConeIdx k) +
          tsProtoComboGrad θ 3 (tsProtoCEOutGrad θ 3) (tsConeIdx k)) ≤
        (tsGroupBounds (tsConeGroup k)).1 * tsConeGradCap k) := by
  simp_rw [ts_protoComboGrad_tsConeIdx_eq]
  have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  have hds := ts_ds_bounds hb hs hp; have hr := ts_ceOutGrad_iv hp
  by_cases hk8 : k.val < 8
  · simp only [hk8, ↓reduceDIte]
    set j : Fin 4 := ⟨k.val / 2, by omega⟩ with hj_def; set c : Fin 2 := ⟨k.val % 2, by omega⟩ with hc_def
    have hj_val : j.val = k.val / 2 := congrArg Fin.val hj_def.symm
    have hc_val : c.val = k.val % 2 := congrArg Fin.val hc_def.symm
    by_cases hj : j.val < 2 <;> by_cases hc : c.val = 0
    · have hk' : k.val = 0 ∨ k.val = 2 := by omega
      rw [show tsConeGradCap k = 30529 / 10000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
        show tsConeGroup k = 0 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]
      have h := hds.1 j hj; exact ts_w0_0_cell (Fin.ext hc) h.1 h.2.1 h.2.2.1 h.2.2.2
    · have hk' : k.val = 1 ∨ k.val = 3 := by omega
      rw [show tsConeGradCap k = 191 / 5000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
        show tsConeGroup k = 1 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]
      have h := hds.1 j hj; exact ts_w0_1_cell (Fin.ext (by omega)) h.1 h.2.1 h.2.2.2
    · have hk' : k.val = 4 ∨ k.val = 6 := by omega
      rw [show tsConeGradCap k = 1899 / 5000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
        show tsConeGroup k = 2 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]
      have h := hds.2 j (by omega); exact ts_w0_0_cell (Fin.ext hc) h.1 h.2.1 h.2.2.1 h.2.2.2
    · have hk' : k.val = 5 ∨ k.val = 7 := by omega
      rw [show tsConeGradCap k = 47 / 10000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
        show tsConeGroup k = 3 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]
      have h := hds.2 j (by omega); exact ts_w0_1_cell (Fin.ext (by omega)) h.1 h.2.1 h.2.2.2
  · by_cases hk12 : k.val < 12
    · simp only [hk8, hk12, ↓reduceDIte]
      set j : Fin 4 := ⟨k.val - 8, by omega⟩ with hj_def; have hj_val : j.val = k.val - 8 := congrArg Fin.val hj_def.symm
      by_cases hj : j.val < 2
      · have hk' : k.val = 8 ∨ k.val = 9 := by omega
        rw [show tsConeGradCap k = 24423 / 10000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
          show tsConeGroup k = 4 by rcases hk' with h | h <;> simp [tsConeGroup, h]]
        dsimp [tsGroupBounds]; have h := hds.1 j hj; exact ts_grad_cell h.1 h.2.1 h.2.2.1 h.2.2.2
      · have hk' : k.val = 10 ∨ k.val = 11 := by omega
        rw [show tsConeGradCap k = 3039 / 10000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
          show tsConeGroup k = 5 by rcases hk' with h | h <;> simp [tsConeGroup, h]]
        dsimp [tsGroupBounds]; have h := hds.2 j (by omega); exact ts_grad_cell h.1 h.2.1 h.2.2.1 h.2.2.2
    · by_cases hk24 : k.val < 24
      · simp only [hk8, hk12, hk24, ↓reduceDIte]
        generalize hj_eq : (⟨(k.val - 12) % 4, by omega⟩ : Fin 4) = j
        have h3 : tsProtoH0 θ j 3 = tsProtoH0 θ j 0 := rfl
        have hj_val : (k.val - 12) % 4 = j.val := congrArg Fin.val hj_eq
        rcases (by omega : (k.val - 12) / 4 = 0 ∨ (k.val - 12) / 4 = 1 ∨ (k.val - 12) / 4 = 2) with hc0 | hc1 | hc2 <;>
          by_cases hj : j.val < 2
        · have hk' : k.val = 12 ∨ k.val = 13 := by omega
          rw [show (⟨(k.val - 12) / 4, by omega⟩ : Fin 3) = 0 from Fin.ext hc0,
            show tsConeGradCap k = 9881 / 10000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
            show tsConeGroup k = 6 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]
          exact ts_w1_cell 0 j hr.1.1 hr.2.1.1 hr.2.2.1.1 hr.2.2.2.1 (hs.hh01_0 j hj) (hs.hh01_1 j hj) (hs.hh01_2 j hj) (by rw [h3]; exact hs.hh01_0 j hj)
        · have hk' : k.val = 14 ∨ k.val = 15 := by omega
          rw [show (⟨(k.val - 12) / 4, by omega⟩ : Fin 3) = 0 from Fin.ext hc0,
            show tsConeGradCap k = 491 / 1000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
            show tsConeGroup k = 7 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]; have hj' : 2 ≤ j.val := by omega
          exact ts_w1_cell 0 j hr.1.1 hr.2.1.1 hr.2.2.1.1 hr.2.2.2.1 (hs.hh23_0 j hj') (hs.hh23_1 j hj') (hs.hh23_2 j hj') (by rw [h3]; exact hs.hh23_0 j hj')
        · have hk' : k.val = 16 ∨ k.val = 17 := by omega
          rw [show (⟨(k.val - 12) / 4, by omega⟩ : Fin 3) = 1 from Fin.ext hc1,
            show tsConeGradCap k = 4953 / 5000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
            show tsConeGroup k = 8 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]
          exact ts_w1_cell 1 j hr.1.2.1 hr.2.1.2.1 hr.2.2.1.2.1 hr.2.2.2.2.1 (hs.hh01_0 j hj) (hs.hh01_1 j hj) (hs.hh01_2 j hj) (by rw [h3]; exact hs.hh01_0 j hj)
        · have hk' : k.val = 18 ∨ k.val = 19 := by omega
          rw [show (⟨(k.val - 12) / 4, by omega⟩ : Fin 3) = 1 from Fin.ext hc1,
            show tsConeGradCap k = 4923 / 10000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
            show tsConeGroup k = 9 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]; have hj' : 2 ≤ j.val := by omega
          exact ts_w1_cell 1 j hr.1.2.1 hr.2.1.2.1 hr.2.2.1.2.1 hr.2.2.2.2.1 (hs.hh23_0 j hj') (hs.hh23_1 j hj') (hs.hh23_2 j hj') (by rw [h3]; exact hs.hh23_0 j hj')
        · have hk' : k.val = 20 ∨ k.val = 21 := by omega
          rw [show (⟨(k.val - 12) / 4, by omega⟩ : Fin 3) = 2 from Fin.ext hc2,
            show tsConeGradCap k = 4953 / 5000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
            show tsConeGroup k = 10 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]
          exact ts_w1_cell 2 j hr.1.2.2 hr.2.1.2.2 hr.2.2.1.2.2 hr.2.2.2.2.2 (hs.hh01_0 j hj) (hs.hh01_1 j hj) (hs.hh01_2 j hj) (by rw [h3]; exact hs.hh01_0 j hj)
        · have hk' : k.val = 22 ∨ k.val = 23 := by omega
          rw [show (⟨(k.val - 12) / 4, by omega⟩ : Fin 3) = 2 from Fin.ext hc2,
            show tsConeGradCap k = 4879 / 10000 by rcases hk' with h | h <;> simp [tsConeGradCap, h],
            show tsConeGroup k = 11 by rcases hk' with h | h <;> simp [tsConeGroup, h]]; dsimp [tsGroupBounds]; have hj' : 2 ≤ j.val := by omega
          exact ts_w1_cell 2 j hr.1.2.2 hr.2.1.2.2 hr.2.2.1.2.2 hr.2.2.2.2.2 (hs.hh23_0 j hj') (hs.hh23_1 j hj') (hs.hh23_2 j hj') (by rw [h3]; exact hs.hh23_0 j hj')
      · simp only [hk8, hk12, hk24, ↓reduceDIte]
        rcases (by have := k.isLt; omega : k.val = 24 ∨ k.val = 25 ∨ k.val = 26) with hk24' | hk25 | hk26
        · obtain rfl : k = 24 := Fin.ext hk24'
          dsimp [tsConeGradCap, tsConeGroup, tsGroupBounds]; exact ts_grad_cell hr.1.1 hr.2.1.1 hr.2.2.1.1 hr.2.2.2.1
        · obtain rfl : k = 25 := Fin.ext hk25
          dsimp [tsConeGradCap, tsConeGroup, tsGroupBounds]; exact ts_grad_cell hr.1.2.1 hr.2.1.2.1 hr.2.2.1.2.1 hr.2.2.2.2.1
        · obtain rfl : k = 26 := Fin.ext hk26
          dsimp [tsConeGradCap, tsConeGroup, tsGroupBounds]; exact ts_grad_cell hr.1.2.2 hr.2.1.2.2 hr.2.2.1.2.2 hr.2.2.2.2.2

private lemma ts_cone_sample_grad_abs_le (r : Fin 54) (θ : VanillaParams tsSetting.model)
    (u : Fin 1024) (hcorr : tsArch.InAllCorridors θ) :
    |inner ℝ (tsConeVec r) (vanillaEuclidSampleCEGrad tsSetting u (vanillaParamsToEuclid θ))| ≤ 1 := by
  have hb := ts_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  dsimp [vanillaEuclidSampleCEGrad]; rw [hrt, ts_sampleCEGrad_eq]
  set k : Fin 27 := ⟨r.val / 2, by omega⟩; have hcap_pos := ts_coneGradCap_pos k; dsimp [tsConeVec]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right, abs_mul, abs_div,
    abs_of_pos hcap_pos, show |(if r.val % 2 = 0 then (1 : ℝ) else -1)| = 1 by split_ifs <;> norm_num,
    one_div, inv_mul_le_one₀ hcap_pos]
  exact (ts_cone_group_grad_bounds hb k).1 (tsProto u)

lemma ts_hcone_step_bd (r : Fin 54) (θ : VanillaParams tsSetting.model)
    (B : Fin 512 → Fin 1024) (hcorr : tsArch.InAllCorridors θ) :
    |tsConeCoord r (vanillaCESGDStep tsSetting B θ) - tsConeCoord r θ| ≤ tsSetting.opt.η * 1 :=
  linear_cone_hcone_step_bd_of_eq tsArch tsConeCoord tsConeVec (fun _ _ => rfl)
    (by dsimp [tsSetting, tsOpt]; norm_num) ts_cone_sample_grad_abs_le r θ B hcorr

lemma ts_hcone_affine_lb (r : Fin 54) (θ : VanillaParams tsSetting.model)
    (hcorr : tsArch.InAllCorridors θ) :
    ∃ (X : Fin 1024 → ℝ) (c_curv : ℝ),
      (∀ u : Fin 1024, |X u| ≤ tsSetting.opt.η * 1) ∧
      -(tsSetting.opt.η * tsConeDrift r) ≤ ((1024 : ℝ)⁻¹ * ∑ u : Fin 1024, X u) - c_curv ∧
      ∀ B : Fin 512 → Fin 1024,
        ((512 : ℝ)⁻¹ * ∑ i : Fin 512, X (B i)) - c_curv ≤
          tsConeCoord r (vanillaCESGDStep tsSetting B θ) - tsConeCoord r θ := by
  refine linear_cone_hcone_affine_lb_of_eq tsArch tsConeCoord tsConeVec (fun _ _ => rfl)
    (by dsimp [tsSetting, tsOpt]; norm_num) ts_cone_sample_grad_abs_le ?_ r θ hcorr
  intro r' θ' hc'
  have hb := ts_boxBounds_of_inBoxCone (hc' 0).2.2
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ') = θ' := by ext i; rfl
  set k : Fin 27 := ⟨r'.val / 2, by omega⟩; have hcap_pos := ts_coneGradCap_pos k
  have hpt : ∀ u : Fin 1024,
      inner ℝ (tsConeVec r') (vanillaEuclidSampleCEGrad tsSetting u (vanillaParamsToEuclid θ')) =
        ((if r'.val % 2 = 0 then (1 : ℝ) else -1) / tsConeGradCap k) *
          tsProtoComboGrad θ' (tsProto u) (tsProtoCEOutGrad θ' (tsProto u)) (tsConeIdx k) := fun u => by
    dsimp [vanillaEuclidSampleCEGrad, tsConeVec]
    rw [hrt, ts_sampleCEGrad_eq, real_inner_smul_left, real_inner_comm, witness_inner_single_right]
  simp_rw [hpt, ← Finset.mul_sum]
  rw [ts_sum_comp_proto (fun p => tsProtoComboGrad θ' p (tsProtoCEOutGrad θ' p) (tsConeIdx k))]
  have hbd := (ts_cone_group_grad_bounds hb k).2
  have h_g : tsConeGroup ⟨r'.val / 2, by omega⟩ = tsConeGroup k := rfl
  dsimp [tsConeDrift]; rw [h_g]
  split_ifs
  · rw [neg_le_neg_iff, one_div, mul_left_comm, mul_comm (tsConeGradCap k)⁻¹, ← div_eq_mul_inv, div_le_iff₀ hcap_pos]
    exact hbd.2
  · rw [neg_div, one_div, neg_mul, mul_neg, neg_neg, mul_left_comm, mul_comm (tsConeGradCap k)⁻¹,
      ← div_eq_mul_inv, le_div_iff₀ hcap_pos]
    exact hbd.1

end
end
end Paper.CoherentFitting
