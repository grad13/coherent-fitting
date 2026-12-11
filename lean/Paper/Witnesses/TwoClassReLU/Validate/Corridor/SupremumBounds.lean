module

public import Paper.Witnesses.TwoClassReLU.Validate.Corridor.BackpropUnpacking
public import Paper.Derived.CorridorSupBounds
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
public import Paper.Witnesses.Common.Smoothness.LogitDerivatives
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Validate.Corridor.SupremumBounds — Tight Corridor Supremum Bounds
Proves tight corridor supremum bounds for `nonvacuousWitnessArch` (`G_corridor_sup ≤ 23/10`,
`κ_hit_sup 0 ≤ 5`, `κ_pre_sup 0 ≤ 13/2`, `L_noisy_sup ≤ 61/10`, `L_trans_sup 0 ≤ 3`, and double-suppression cap `≤ 41/50`). -/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Elementary Sum, Exponential & Margin-Gradient Norm Helpers -/

private lemma witness_sum_fin10 (f : Fin 10 → ℝ) :
    ∑ k : Fin 10, f k = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.isValue]; norm_num; ring

private lemma witness_euclidMiniBatchCEGrad_eq_avg (B : Fin 64 → Fin 256) (v : VanillaParamSpace witnessSetting.model) :
    vanillaEuclidMiniBatchCEGrad witnessSetting B v =
      (64 : ℝ)⁻¹ • ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) (euclidToVanillaParams v)) := by
  ext ⟨i, s⟩
  have h1 : vanillaEuclidMiniBatchCEGrad witnessSetting B v ⟨i, s⟩ =
      (64 : ℝ)⁻¹ * ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) (euclidToVanillaParams v)) ⟨i, s⟩ := by
    unfold vanillaEuclidMiniBatchCEGrad vanillaMiniBatchCEGrad; cases s <;> rfl
  rw [h1, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul]

private lemma witness_fin64_avg_norm_le
    (f : Fin 64 → VanillaParamSpace witnessSetting.model) {C : ℝ} (hf : ∀ m : Fin 64, ‖f m‖ ≤ C) :
    ‖(64 : ℝ)⁻¹ • ∑ m : Fin 64, f m‖ ≤ C := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
  have htri : ∀ t : Finset (Fin 64), ‖∑ m ∈ t, f m‖ ≤ ∑ m ∈ t, ‖f m‖ := fun t => by
    induction t using Finset.induction with
    | empty => simp
    | @insert a t ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha]; linarith [norm_add_le (f a) (∑ m ∈ t, f m)]
  have hsum : ∑ m : Fin 64, ‖f m‖ ≤ 64 * C := by
    calc ∑ m : Fin 64, ‖f m‖ ≤ ∑ _m : Fin 64, C := Finset.sum_le_sum fun m _ => hf m
      _ = 64 * C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num
  linarith [htri Finset.univ]

private lemma witness_linearMarginGrad_norm_sq_le
    (θ : VanillaParams witnessSetting.model) (x D Z X : ℝ) (hD_nn : 0 ≤ D) (hx : |x| ≤ X)
    (hd : ∀ j : Fin 2, |witnessReadoutDiff θ j| ≤ D) (hz : ∀ j : Fin 2, |(θ 0).W j 0 * x + (θ 0).b j| ≤ Z) :
    ‖witnessLinearMarginGrad θ x‖ ^ 2 ≤ 2 * (D * X) ^ 2 + 2 * D ^ 2 + 4 * Z ^ 2 + 2 := by
  rw [witness_euclid_norm_sq_eq, witness_sum_fin10]
  have hdx : ∀ j : Fin 2, (witnessReadoutDiff θ j * x) ^ 2 ≤ (D * X) ^ 2 := fun j => by
    rw [← sq_abs (witnessReadoutDiff θ j * x), abs_mul]
    exact pow_le_pow_left₀ (mul_nonneg (abs_nonneg _) (abs_nonneg _)) (mul_le_mul (hd j) hx (abs_nonneg x) hD_nn) 2
  have hd2 : ∀ j : Fin 2, (witnessReadoutDiff θ j) ^ 2 ≤ D ^ 2 := fun j => by rw [← sq_abs _]; exact pow_le_pow_left₀ (abs_nonneg _) (hd j) 2
  have hz2 : ∀ j : Fin 2, ((θ 0).W j 0 * x + (θ 0).b j) ^ 2 ≤ Z ^ 2 := fun j => by rw [← sq_abs _]; exact pow_le_pow_left₀ (abs_nonneg _) (hz j) 2
  dsimp [witnessConeIdx, witnessLinearMarginGrad]
  have hdx0 := hdx 0; have hdx1 := hdx 1; have hd0 := hd2 0; have hd1 := hd2 1; have hz0 := hz2 0; have hz1 := hz2 1
  norm_num at *; linarith

private lemma witness_q2_le_of_exp_le (θ : VanillaParams witnessSetting.model) {E : ℝ}
    (hE : Real.exp (witnessProtoMargin θ 0) ≤ E) :
    |witnessProtoSignedQ θ 2| ≤ 1 - (1 + E)⁻¹ := by
  dsimp [witnessProtoSignedQ, witnessProtoNoisyQ]
  rw [abs_of_pos (inv_pos.mpr (by positivity))]
  have hm2 : witnessProtoMargin θ 2 = witnessProtoMargin θ 0 := rfl
  have hE_pos : 0 < Real.exp (witnessProtoMargin θ 0) := Real.exp_pos _
  rw [hm2, Real.exp_neg, show (1 + (Real.exp (witnessProtoMargin θ 0))⁻¹)⁻¹ =
      1 - (1 + Real.exp (witnessProtoMargin θ 0))⁻¹ by field_simp [hE_pos.ne']; ring]
  linarith [inv_anti₀ (by positivity : (0 : ℝ) < 1 + Real.exp (witnessProtoMargin θ 0))
    (by linarith : 1 + Real.exp (witnessProtoMargin θ 0) ≤ 1 + E)]

private lemma witness_box_lmg_norm_le {θ : VanillaParams witnessSetting.model}
    (hb : WitnessBoxBounds θ) (p : Fin 3) :
    ‖witnessLinearMarginGrad θ (witnessProtoX p 0)‖ ≤ if p.val = 1 then (286 / 100 : ℝ) else 261 / 100 := by
  have hd : ∀ j : Fin 2, |witnessReadoutDiff θ j| ≤ 27 / 25 := fun j =>
    abs_le.mpr ⟨by linarith [witness_box_readoutDiff hb j], by linarith [witness_box_readoutDiff hb j]⟩
  have hrun : ∀ (q : Fin 3) (X Z B : ℝ), 0 ≤ B → |witnessProtoX q 0| ≤ X →
      (∀ j : Fin 2, |(θ 0).W j 0 * witnessProtoX q 0 + (θ 0).b j| ≤ Z) →
      2 * ((27 / 25 : ℝ) * X) ^ 2 + 2 * (27 / 25) ^ 2 + 4 * Z ^ 2 + 2 ≤ B ^ 2 →
      ‖witnessLinearMarginGrad θ (witnessProtoX q 0)‖ ≤ B := fun q X Z B hB hx hz hnum => by
    rw [← sq_le_sq₀ (norm_nonneg _) hB]
    exact (witness_linearMarginGrad_norm_sq_le θ _ (27 / 25) Z X (by norm_num) hx hd hz).trans hnum
  rcases (by omega : p = 0 ∨ p = 1 ∨ p = 2) with rfl | rfl | rfl <;> norm_num
  · refine hrun 0 (1 / 2) (137 / 200) (261 / 100) (by norm_num) (by dsimp [witnessProtoX]; norm_num) (fun j => ?_) (by norm_num)
    have hz := (witness_box_protoZ0 hb j).1; dsimp [witnessProtoZ0, witnessProtoX] at hz ⊢; exact abs_le.mpr ⟨by linarith, by linarith⟩
  · refine hrun 1 (3 / 4) (63 / 80) (143 / 50) (by norm_num) (by dsimp [witnessProtoX]; norm_num) (fun j => ?_) (by norm_num)
    have hz := (witness_box_protoZ0 hb j).2.1; dsimp [witnessProtoZ0, witnessProtoX] at hz ⊢; exact abs_le.mpr ⟨by linarith, by linarith⟩
  · refine hrun 2 (1 / 2) (137 / 200) (261 / 100) (by norm_num) (by dsimp [witnessProtoX]; norm_num) (fun j => ?_) (by norm_num)
    have hz := (witness_box_protoZ0 hb j).1; have hz2 := (witness_box_protoZ0 hb j).2.2
    dsimp [witnessProtoZ0, witnessProtoX] at hz hz2 ⊢; exact abs_le.mpr ⟨by linarith, by linarith⟩

private lemma witness_box_protoGrad_norm_le
    {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ) (p : Fin 3) :
    ‖witnessProtoSignedQ θ p • witnessLinearMarginGrad θ (witnessProtoX p 0)‖ ≤
      if p.val = 2 then (23 / 10 : ℝ) else 5 / 4 := by
  have hm := witness_box_protoMargin hb
  have hlmg := witness_box_lmg_norm_le hb p
  rw [norm_smul, Real.norm_eq_abs]
  fin_cases p <;> norm_num at hlmg ⊢
  · have hq : |witnessProtoSignedQ θ 0| ≤ 2500 / 6161 := by
      dsimp [witnessProtoSignedQ, witnessProtoQ]; rw [abs_neg, abs_of_pos (inv_pos.mpr (by positivity))]
      exact (inv_anti₀ (by norm_num : (0 : ℝ) < 6161 / 2500)
        (by linarith [hm.1.1, Real.add_one_le_exp (witnessProtoMargin θ 0)] : (6161 / 2500 : ℝ) ≤ 1 + Real.exp (witnessProtoMargin θ 0))).trans_eq (by norm_num)
    exact (mul_le_mul hq hlmg (norm_nonneg _) (by norm_num)).trans (by norm_num)
  · have hq : |witnessProtoSignedQ θ 1| ≤ 1000 / 2549 := by
      dsimp [witnessProtoSignedQ, witnessProtoQ]; rw [abs_neg, abs_of_pos (inv_pos.mpr (by positivity))]
      exact (inv_anti₀ (by norm_num : (0 : ℝ) < 2549 / 1000)
        (by linarith [hm.2.1.1, Real.add_one_le_exp (witnessProtoMargin θ 1)] : (2549 / 1000 : ℝ) ≤ 1 + Real.exp (witnessProtoMargin θ 1))).trans_eq (by norm_num)
    exact (mul_le_mul hq hlmg (norm_nonneg _) (by norm_num)).trans (by norm_num)
  · have hexp2 : Real.exp (witnessProtoMargin θ 0) ≤ (2719 / 1000 : ℝ) ^ 2 := by
      calc Real.exp (witnessProtoMargin θ 0)
          ≤ Real.exp ((2 : ℕ) * (1 : ℝ)) := Real.exp_le_exp.mpr (by norm_num; linarith [hm.1.2])
        _ = (Real.exp 1) ^ 2 := Real.exp_nat_mul 1 2
        _ ≤ (2719 / 1000 : ℝ) ^ 2 := pow_le_pow_left₀ (Real.exp_pos 1).le witness_exp1_tight.2 2
    exact (mul_le_mul (witness_q2_le_of_exp_le θ hexp2) hlmg (norm_nonneg _) (by norm_num)).trans (by norm_num)

private lemma witness_box_sampleGrad_norm_le
    {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ) (u : Fin 256) :
    ‖vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ)‖ ≤ 23 / 10 := by
  rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun j => witness_box_protoZ0_pos hb j (witnessProto u))]
  have hle := witness_box_protoGrad_norm_le hb (witnessProto u); split_ifs at hle <;> linarith

private lemma witness_miniBatchCEGrad_norm_le_of_sample
    (θ : VanillaParams witnessSetting.model) (B : Fin 64 → Fin 256) {C : ℝ}
    (hsamp : ∀ u : Fin 256, ‖vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ)‖ ≤ C) :
    ‖vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ C := by
  rw [witness_euclidMiniBatchCEGrad_eq_avg, show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl]
  exact witness_fin64_avg_norm_le (fun m => vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ)) fun m => hsamp (B m)

/-! ## Section 2: `G_corridor_sup`, `κ_hit_sup`, `κ_pre_sup`, `L_noisy_sup` -/

lemma witness_G_corridor_sup_le : nonvacuousWitnessArch.G_corridor_sup ≤ 23 / 10 :=
  nonvacuousWitnessArch.G_corridor_sup_le (by norm_num) fun θ B hcorr =>
    witness_miniBatchCEGrad_norm_le_of_sample θ B (witness_box_sampleGrad_norm_le (witness_boxBounds_of_inBoxCone (hcorr 0).2.2))

private lemma witness_seg_gradM_norm_le
    {θ : VanillaParams witnessSetting.model} (hcorr : nonvacuousWitnessArch.StageCorridor 0 θ)
    (B : Fin 64 → Fin 256) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    ‖corridorStageMarginGrad nonvacuousWitnessArch 0 (stepSegmentPoint witnessSetting θ B t)‖ ≤ 277 / 100 := by
  have hseg := witness_seg_coords hcorr B ht0 ht1
  set θt := stepSegmentPoint witnessSetting θ B t
  rw [witness_corridorStageMarginGrad_eq θt (fun j p => by linarith [hseg.2.2.2 j p])]
  have hd : ∀ j : Fin 2, |witnessReadoutDiff θt j| ≤ 11 / 10 := fun j =>
    abs_le.mpr ⟨by linarith [(hseg.2.2.1 j).1], by linarith [(hseg.2.2.1 j).2]⟩
  have hx : |witnessXBarC| ≤ witnessXBarC := (abs_of_pos (by dsimp [witnessXBarC]; norm_num)).le
  have hz : ∀ j : Fin 2, |(θt 0).W j 0 * witnessXBarC + (θt 0).b j| ≤
      (42 / 100 : ℝ) * witnessXBarC + 49 / 100 := fun j => by
    rw [abs_le]; have hx_nn : (0 : ℝ) ≤ witnessXBarC := by dsimp [witnessXBarC]; norm_num
    constructor <;> nlinarith [(hseg.1 j).1, (hseg.1 j).2, (hseg.2.1 j).1, (hseg.2.1 j).2]
  have hsq := witness_linearMarginGrad_norm_sq_le θt witnessXBarC (11 / 10) ((42 / 100 : ℝ) * witnessXBarC + 49 / 100) witnessXBarC (by norm_num) hx hd hz
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num)]; dsimp [witnessGradM, witnessXBarC] at hsq ⊢; linarith

lemma witness_kappa_pre_sup_le : nonvacuousWitnessArch.κ_pre_sup 0 ≤ 13 / 2 := by
  refine nonvacuousWitnessArch.κ_pre_sup_le 0 (by norm_num) fun θ B t hcorr ht0 ht1 => ?_
  have hg : ‖-vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ 23 / 10 := by
    rw [norm_neg]; exact witness_miniBatchCEGrad_norm_le_of_sample θ B (witness_box_sampleGrad_norm_le (witness_boxBounds_of_inBoxCone hcorr.2.2))
  exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul (witness_seg_gradM_norm_le hcorr B ht0 ht1) hg (norm_nonneg _) (by norm_num)).trans (by norm_num))

lemma witness_kappa_hit_sup_le : nonvacuousWitnessArch.κ_hit_sup 0 ≤ 5 := by
  refine nonvacuousWitnessArch.κ_hit_sup_le 0 (by norm_num) fun θ B t hcorr hm_lt ht0 ht1 => ?_
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2
  have hm_box := witness_box_protoMargin hb
  have hm_eq := witness_stageMarginObs_eq θ (fun j p => witness_box_protoZ0_pos hb j p)
  have hm0_lt : witnessProtoMargin θ 0 < 71 / 100 := by
    have harch_γ : nonvacuousWitnessArch.γ₀ = 71 / 100 := rfl; nlinarith [hm_box.2.2.1]
  have hexp_11 : Real.exp (11 / 100 : ℝ) ≤ 100 / 89 := by
    have h := Real.add_one_le_exp (-11 / 100 : ℝ)
    rw [show (-11 / 100 : ℝ) = -(11 / 100 : ℝ) by ring, Real.exp_neg] at h
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 89 / 100) (by linarith : (89 / 100 : ℝ) ≤ (Real.exp (11 / 100 : ℝ))⁻¹)
    rw [inv_inv] at hinv; exact hinv.trans_eq (by norm_num)
  have hexp_71 : Real.exp (witnessProtoMargin θ 0) ≤ 1823 / 890 := by
    calc Real.exp (witnessProtoMargin θ 0) ≤ Real.exp (71 / 100 : ℝ) := Real.exp_le_exp.mpr hm0_lt.le
      _ = Real.exp (3 / 5 : ℝ) * Real.exp (11 / 100 : ℝ) := by rw [← Real.exp_add]; congr 1; norm_num
      _ ≤ (1823 / 1000 : ℝ) * (100 / 89) := mul_le_mul witness_exp_3_5_bounds.2 hexp_11 (Real.exp_pos _).le (by norm_num)
      _ = 1823 / 890 := by norm_num
  have hsamp : ∀ u : Fin 256,
      ‖vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ)‖ ≤ 180 / 100 := fun u => by
    rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun j => witness_box_protoZ0_pos hb j (witnessProto u))]
    by_cases hp2 : (witnessProto u).val = 2
    · have hp_eq : witnessProto u = 2 := Fin.ext hp2
      rw [norm_smul, Real.norm_eq_abs, hp_eq]
      have hlmg := witness_box_lmg_norm_le hb 2; norm_num at hlmg
      exact (mul_le_mul (witness_q2_le_of_exp_le θ hexp_71) hlmg (norm_nonneg _) (by norm_num)).trans (by norm_num)
    · have hle := witness_box_protoGrad_norm_le hb (witnessProto u); simp only [hp2, ↓reduceIte] at hle; linarith
  have hg : ‖-vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ 180 / 100 := by
    rw [norm_neg]; exact witness_miniBatchCEGrad_norm_le_of_sample θ B hsamp
  exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul (witness_seg_gradM_norm_le hcorr B ht0 ht1) hg (norm_nonneg _) (by norm_num)).trans (by norm_num))

lemma witness_L_noisy_sup_le : nonvacuousWitnessArch.L_noisy_sup ≤ 61 / 10 := by
  refine nonvacuousWitnessArch.L_noisy_sup_le (by norm_num) fun θ B t hcorr ht0 ht1 => ?_
  have hseg := witness_seg_coords (hcorr 0) B ht0 ht1
  set θt := stepSegmentPoint witnessSetting θ B t
  have hm_noisy_eq := witness_corridorSubsetMarginGrad_noisy_eq θt (fun j => by linarith [hseg.2.2.2 j 2])
  change |inner ℝ (corridorSubsetMarginGrad witnessSetting witnessNoisyPool 1 0 θt)
      (-vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ))| ≤ _
  rw [hm_noisy_eq]
  have hm_norm : ‖witnessGradMNoisy θt‖ ≤ 53 / 20 := by
    dsimp [witnessGradMNoisy]; rw [norm_neg, ← sq_le_sq₀ (norm_nonneg _) (by norm_num)]
    have hd : ∀ j : Fin 2, |witnessReadoutDiff θt j| ≤ 11 / 10 := fun j =>
      abs_le.mpr ⟨by linarith [(hseg.2.2.1 j).1], by linarith [(hseg.2.2.1 j).2]⟩
    have hz : ∀ j : Fin 2, |(θt 0).W j 0 * (1 / 2 : ℝ) + (θt 0).b j| ≤ 7 / 10 := fun j => by
      rw [abs_le]; constructor <;> nlinarith [(hseg.1 j).1, (hseg.1 j).2, (hseg.2.1 j).1, (hseg.2.1 j).2]
    exact (witness_linearMarginGrad_norm_sq_le θt (1 / 2) (11 / 10) (7 / 10) (1 / 2) (by norm_num) (by norm_num) hd hz).trans (by norm_num)
  have hg : ‖-vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ 23 / 10 := by
    rw [norm_neg]; exact witness_miniBatchCEGrad_norm_le_of_sample θ B (witness_box_sampleGrad_norm_le (witness_boxBounds_of_inBoxCone (hcorr 0).2.2))
  exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul hm_norm hg (norm_nonneg _) (by norm_num)).trans (by norm_num))

/-! ## Section 3: Transverse Lipschitz `L_trans_sup 0 ≤ 3` & Double-Suppression Poincaré Cap -/

private lemma witness_orthComplProj_U0_eq (v : VanillaParamSpace witnessSetting.model) :
    Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U (0 : Fin 1).castSucc) v =
      Paper.Math.DynamicEoS.orthComplProj witnessU0 v := by
  have hU : nonvacuousWitnessArch.U (0 : Fin 1).castSucc = witnessU0 := witness_arch_U0_eq
  let p₁ : VanillaParamSpace witnessSetting.model := ((nonvacuousWitnessArch.U (0 : Fin 1).castSucc).starProjection v : _)
  let p₂ : VanillaParamSpace witnessSetting.model := (witnessU0.starProjection v : _)
  have hd_mem : p₁ - p₂ ∈ witnessU0 :=
    witnessU0.sub_mem (hU ▸ (nonvacuousWitnessArch.U (0 : Fin 1).castSucc).starProjection_apply_mem v)
      (witnessU0.starProjection_apply_mem v)
  have h1 := (nonvacuousWitnessArch.U (0 : Fin 1).castSucc).starProjection_inner_eq_zero v _ (hU ▸ hd_mem)
  have h2 := witnessU0.starProjection_inner_eq_zero v _ hd_mem
  have hd_sq : ‖p₁ - p₂‖ ^ 2 = 0 := by
    have hinner : inner ℝ (p₁ - p₂) (p₁ - p₂) = inner ℝ ((v - p₂) - (v - p₁)) (p₁ - p₂) :=
      congrArg (inner ℝ · (p₁ - p₂)) (by abel)
    change inner ℝ (v - p₁) (p₁ - p₂) = 0 at h1; change inner ℝ (v - p₂) (p₁ - p₂) = 0 at h2
    rw [← real_inner_self_eq_norm_sq, hinner, inner_sub_left]; linarith
  unfold Paper.Math.DynamicEoS.orthComplProj
  exact congrArg (v - ·) (sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hd_sq)))

private lemma witness_swapU0_proj_coords (θ : VanillaParams witnessSetting.model) :
    let θ_sym := euclidToVanillaParams
      (witnessU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model)
    (∀ j : Fin 2, (θ_sym 0).W j 0 = ((θ 0).W 0 0 + (θ 0).W 1 0) / 2 ∧
      (θ_sym 0).b j = ((θ 0).b 0 + (θ 0).b 1) / 2) ∧
    (∀ c j : Fin 2, (θ_sym 1).W c j = ((θ 1).W c 0 + (θ 1).W c 1) / 2) ∧
    (∀ c : Fin 2, (θ_sym 1).b c = (θ 1).b c) := by
  intro θ_sym
  let v_sym : VanillaParamSpace witnessSetting.model := (witnessU0.starProjection (vanillaParamsToEuclid θ) : _)
  have hp0 := twoLayer_swapU0_proj_layer0 witnessSetting.model rfl rfl θ
  have hp_mem : v_sym ∈ witnessU0 := witnessU0.starProjection_apply_mem _
  have h01 : ∀ x y, (⟨0, x⟩ : VanillaParamIdx witnessSetting.model) ≠ ⟨1, y⟩ := fun _ _ h => by
    have := congrArg Sigma.fst h; simp at this
  have hW_sum : ∀ c : Fin 2, v_sym ⟨1, Sum.inl (c, 0)⟩ + v_sym ⟨1, Sum.inl (c, 1)⟩ = (θ 1).W c 0 + (θ 1).W c 1 := fun c => by
    let idx0 : VanillaParamIdx witnessSetting.model := ⟨1, Sum.inl (c, 0)⟩
    let idx1 : VanillaParamIdx witnessSetting.model := ⟨1, Sum.inl (c, 1)⟩
    let e : VanillaParamSpace witnessSetting.model := EuclideanSpace.single idx0 (1 : ℝ) + EuclideanSpace.single idx1 (1 : ℝ)
    have he_mem : e ∈ witnessU0 := by
      refine ⟨fun c' => ?_, ?_, fun c' => ?_⟩
      · dsimp only [e, idx0, idx1]; rw [PiLp.add_apply, PiLp.add_apply, witness_single_coord_apply, witness_single_coord_apply, witness_single_coord_apply, witness_single_coord_apply]; simp only [h01, ↓reduceIte]
      · dsimp only [e, idx0, idx1]; rw [PiLp.add_apply, PiLp.add_apply, witness_single_coord_apply, witness_single_coord_apply, witness_single_coord_apply, witness_single_coord_apply]; simp only [h01, ↓reduceIte]
      · dsimp only [e, idx0, idx1]; rw [PiLp.add_apply, PiLp.add_apply, witness_single_coord_apply, witness_single_coord_apply, witness_single_coord_apply, witness_single_coord_apply]
        have ha0 : (⟨Fin.last witnessSetting.model.depth, Sum.inl (c', ⟨0, tl_wlast_lt witnessSetting.model rfl rfl Nat.zero_lt_two⟩)⟩ :
            VanillaParamIdx witnessSetting.model) = ⟨1, Sum.inl (c, 0)⟩ ↔ c'.val = c.val :=
          ⟨fun h => by have := congrArg (fun q : VanillaParamIdx witnessSetting.model => match q.2 with | Sum.inl (a, _) => a.val | _ => 0) h; simpa using this,
           fun h => Sigma.ext rfl (heq_of_eq (congrArg Sum.inl (Prod.ext (Fin.ext h) rfl)))⟩
        have hb1 : (⟨Fin.last witnessSetting.model.depth, Sum.inl (c', ⟨1, tl_wlast_lt witnessSetting.model rfl rfl Nat.one_lt_two⟩)⟩ :
            VanillaParamIdx witnessSetting.model) = ⟨1, Sum.inl (c, 1)⟩ ↔ c'.val = c.val :=
          ⟨fun h => by have := congrArg (fun q : VanillaParamIdx witnessSetting.model => match q.2 with | Sum.inl (a, _) => a.val | _ => 0) h; simpa using this,
           fun h => Sigma.ext rfl (heq_of_eq (congrArg Sum.inl (Prod.ext (Fin.ext h) rfl)))⟩
        have ha1 : (⟨Fin.last witnessSetting.model.depth, Sum.inl (c', ⟨0, tl_wlast_lt witnessSetting.model rfl rfl Nat.zero_lt_two⟩)⟩ :
            VanillaParamIdx witnessSetting.model) ≠ ⟨1, Sum.inl (c, 1)⟩ := fun h => by
          have := congrArg (fun q : VanillaParamIdx witnessSetting.model => match q.2 with | Sum.inl (_, x) => x.val | _ => 0) h; simp at this
        have hb0 : (⟨Fin.last witnessSetting.model.depth, Sum.inl (c', ⟨1, tl_wlast_lt witnessSetting.model rfl rfl Nat.one_lt_two⟩)⟩ :
            VanillaParamIdx witnessSetting.model) ≠ ⟨1, Sum.inl (c, 0)⟩ := fun h => by
          have := congrArg (fun q : VanillaParamIdx witnessSetting.model => match q.2 with | Sum.inl (_, x) => x.val | _ => 0) h; simp at this
        simp only [ha0, hb1, ha1, hb0, ↓reduceIte, add_zero, zero_add]
    have h0 := witnessU0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) e he_mem
    have hin : inner ℝ (vanillaParamsToEuclid θ - v_sym) e =
        ((θ 1).W c 0 - v_sym idx0) + ((θ 1).W c 1 - v_sym idx1) := by
      dsimp only [e]; rw [inner_add_right, witness_inner_single_right, witness_inner_single_right]
      erw [PiLp.sub_apply, PiLp.sub_apply]; rfl
    linarith
  refine ⟨fun j => ⟨hp0.1 j 0, hp0.2 j⟩, fun c j => ?_, fun c => ?_⟩
  · have heq : v_sym ⟨1, Sum.inl (c, 0)⟩ = v_sym ⟨1, Sum.inl (c, 1)⟩ := hp_mem.2.2 c
    have hsum := hW_sum c
    rcases witness_fin2_cases j with rfl | rfl <;>
      [change v_sym ⟨1, Sum.inl (c, 0)⟩ = _; change v_sym ⟨1, Sum.inl (c, 1)⟩ = _] <;> linarith
  · let eb : VanillaParamSpace witnessSetting.model :=
      EuclideanSpace.single (⟨1, Sum.inr c⟩ : VanillaParamIdx witnessSetting.model) (1 : ℝ)
    have heb_mem : eb ∈ witnessU0 := by
      have hls : ∀ a b, (⟨Fin.last 1, Sum.inl a⟩ : VanillaParamIdx witnessSetting.model) ≠ ⟨1, Sum.inr b⟩ := fun _ _ h => by
        cases eq_of_heq (Sigma.mk.inj_iff.mp h).2
      refine ⟨fun c' => ?_, ?_, fun c' => ?_⟩ <;>
        · dsimp only [eb]; rw [witness_single_coord_apply, witness_single_coord_apply]; simp only [h01, hls, ↓reduceIte]
    have h0 := witnessU0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) eb heb_mem
    have hin : inner ℝ (vanillaParamsToEuclid θ - v_sym) eb = (θ 1).b c - v_sym ⟨1, Sum.inr c⟩ := by
      dsimp only [eb]; rw [witness_inner_single_right]; erw [PiLp.sub_apply]; rfl
    change v_sym ⟨1, Sum.inr c⟩ = (θ 1).b c; linarith

private lemma witness_orthCompl_norm_sq_eq (θ : VanillaParams witnessSetting.model) :
    let Δ := Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid θ)
    ‖Δ‖ ^ 2 = 2 * ((((θ 0).W 0 0 - (θ 0).W 1 0) / 2) ^ 2 + (((θ 0).b 0 - (θ 0).b 1) / 2) ^ 2 +
      (((θ 1).W 0 0 - (θ 1).W 0 1) / 2) ^ 2 + (((θ 1).W 1 0 - (θ 1).W 1 1) / 2) ^ 2) := by
  intro Δ
  let θ_sym := euclidToVanillaParams (witnessU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model)
  have hp := witness_swapU0_proj_coords θ
  rw [witness_euclid_norm_sq_eq, witness_sum_fin10]
  dsimp [Δ, Paper.Math.DynamicEoS.orthComplProj, witnessConeIdx]
  change (((θ 0).W 0 0 - (θ_sym 0).W 0 0) ^ 2 + ((θ 0).W 1 0 - (θ_sym 0).W 1 0) ^ 2 +
      ((θ 0).b 0 - (θ_sym 0).b 0) ^ 2 + ((θ 0).b 1 - (θ_sym 0).b 1) ^ 2 +
      ((θ 1).W 0 0 - (θ_sym 1).W 0 0) ^ 2 + ((θ 1).W 0 1 - (θ_sym 1).W 0 1) ^ 2 +
      ((θ 1).W 1 0 - (θ_sym 1).W 1 0) ^ 2 + ((θ 1).W 1 1 - (θ_sym 1).W 1 1) ^ 2 +
      ((θ 1).b 0 - (θ_sym 1).b 0) ^ 2 + ((θ 1).b 1 - (θ_sym 1).b 1) ^ 2) = _
  rw [(hp.1 0).1, (hp.1 1).1, (hp.1 0).2, (hp.1 1).2, hp.2.1 0 0, hp.2.1 0 1, hp.2.1 1 0, hp.2.1 1 1,
    hp.2.2 0, hp.2.2 1]; ring

private lemma witness_orthCompl_sample_lip
    {θ : VanillaParams witnessSetting.model} (hcorr : nonvacuousWitnessArch.StageCorridor 0 θ) :
    let θ_sym := euclidToVanillaParams
      (witnessU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model)
    let Δ := Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid θ)
    ∀ u : Fin 256,
      ‖vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ) -
          vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ_sym)‖ ≤ 3 * ‖Δ‖ := by
  intro θ_sym Δ u
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2
  have hp := witness_swapU0_proj_coords θ
  have hz_sym : ∀ (j : Fin 2) (p : Fin 3), 0 < witnessProtoZ0 θ_sym j p := fun j p => by
    dsimp [witnessProtoZ0]; rw [(hp.1 j).1, (hp.1 j).2]
    have h0 := witness_box_protoZ0_pos hb 0 p; have h1 := witness_box_protoZ0_pos hb 1 p
    dsimp [witnessProtoZ0] at h0 h1; linarith
  have hΔ_tube : ‖Δ‖ ≤ 1 / 100 := by
    have ht : ‖Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U (0 : Fin 1).castSucc)
        (vanillaParamsToEuclid θ)‖ ≤ nonvacuousWitnessArch.δ_tube (0 : Fin 1).castSucc := hcorr.2.1
    rwa [witness_orthComplProj_U0_eq] at ht
  let d0W : ℝ := ((θ 0).W 0 0 - (θ 0).W 1 0) / 2
  let d0b : ℝ := ((θ 0).b 0 - (θ 0).b 1) / 2
  let d1W0 : ℝ := ((θ 1).W 0 0 - (θ 1).W 0 1) / 2
  let d1W1 : ℝ := ((θ 1).W 1 0 - (θ 1).W 1 1) / 2
  have hΔ_sq : ‖Δ‖ ^ 2 = 2 * (d0W ^ 2 + d0b ^ 2 + d1W0 ^ 2 + d1W1 ^ 2) := witness_orthCompl_norm_sq_eq θ
  set p := witnessProto u; set x := witnessProtoX p 0
  have hx_sq : x ^ 2 ≤ 9 / 16 := by dsimp [x, witnessProtoX]; split_ifs <;> norm_num
  have hmargin_diff : |witnessProtoMargin θ p - witnessProtoMargin θ_sym p| ≤ ‖Δ‖ ^ 2 := by
    have hdiff_eq : witnessProtoMargin θ p - witnessProtoMargin θ_sym p = 2 * (d1W0 - d1W1) * (d0W * x + d0b) := by
      dsimp [witnessProtoMargin, witnessReadoutDiff, witnessProtoZ0, d0W, d0b, d1W0, d1W1, x]
      rw [(hp.1 0).1, (hp.1 1).1, (hp.1 0).2, (hp.1 1).2, hp.2.1 0 0, hp.2.1 0 1, hp.2.1 1 0, hp.2.1 1 1,
        hp.2.2 0, hp.2.2 1]; ring
    rw [hdiff_eq, hΔ_sq, abs_le]
    constructor <;> nlinarith [sq_nonneg ((d1W0 - d1W1) + (d0W * x + d0b)), sq_nonneg ((d1W0 - d1W1) - (d0W * x + d0b)),
      sq_nonneg (d1W0 + d1W1), sq_nonneg (d0W * x - d0b), mul_nonneg (sq_nonneg d0W) (by linarith : 0 ≤ 1 - x ^ 2)]
  have hq_diff : |witnessProtoSignedQ θ p - witnessProtoSignedQ θ_sym p| ≤ (1 / 400 : ℝ) * ‖Δ‖ := by
    have hq_lip : |witnessProtoSignedQ θ p - witnessProtoSignedQ θ_sym p| ≤
        (1 / 4 : ℝ) * |witnessProtoMargin θ p - witnessProtoMargin θ_sym p| := by
      dsimp [witnessProtoSignedQ, witnessProtoQ, witnessProtoNoisyQ]
      split_ifs with hp2
      · have hp_eq : p = 2 := Fin.ext hp2
        rw [hp_eq]; exact (witness_logistic_quarter_lip _ _).trans_eq (by
          rw [show -witnessProtoMargin θ 2 - -witnessProtoMargin θ_sym 2 = -(witnessProtoMargin θ 2 - witnessProtoMargin θ_sym 2) by ring, abs_neg])
      · rw [show -(1 + Real.exp (witnessProtoMargin θ p))⁻¹ - -(1 + Real.exp (witnessProtoMargin θ_sym p))⁻¹ =
            (1 + Real.exp (witnessProtoMargin θ_sym p))⁻¹ - (1 + Real.exp (witnessProtoMargin θ p))⁻¹ by ring]
        exact (witness_logistic_quarter_lip _ _).trans_eq (by rw [abs_sub_comm])
    have hΔ_sq_le : ‖Δ‖ ^ 2 ≤ (1 / 100 : ℝ) * ‖Δ‖ := by rw [sq]; exact mul_le_mul_of_nonneg_right hΔ_tube (norm_nonneg _)
    linarith [hmargin_diff]
  have hlmg_diff : ‖witnessLinearMarginGrad θ x - witnessLinearMarginGrad θ_sym x‖ ≤ 2 * ‖Δ‖ := by
    rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), witness_euclid_norm_sq_eq, witness_sum_fin10]
    simp only [PiLp.sub_apply]; dsimp [witnessConeIdx, witnessLinearMarginGrad]
    have hsum_eq :
        ((witnessReadoutDiff θ 0 * x - witnessReadoutDiff θ_sym 0 * x) ^ 2 + (witnessReadoutDiff θ 1 * x - witnessReadoutDiff θ_sym 1 * x) ^ 2 +
          (witnessReadoutDiff θ 0 - witnessReadoutDiff θ_sym 0) ^ 2 + (witnessReadoutDiff θ 1 - witnessReadoutDiff θ_sym 1) ^ 2 +
          (((θ 0).W 0 0 * x + (θ 0).b 0) - ((θ_sym 0).W 0 0 * x + (θ_sym 0).b 0)) ^ 2 + (((θ 0).W 1 0 * x + (θ 0).b 1) - ((θ_sym 0).W 1 0 * x + (θ_sym 0).b 1)) ^ 2 +
          (-((θ 0).W 0 0 * x + (θ 0).b 0) - -((θ_sym 0).W 0 0 * x + (θ_sym 0).b 0)) ^ 2 + (-((θ 0).W 1 0 * x + (θ 0).b 1) - -((θ_sym 0).W 1 0 * x + (θ_sym 0).b 1)) ^ 2 +
          ((1 : ℝ) - 1) ^ 2 + ((-1 : ℝ) - -1) ^ 2) = 2 * (x ^ 2 + 1) * (d1W0 - d1W1) ^ 2 + 4 * (d0W * x + d0b) ^ 2 := by
      dsimp [witnessReadoutDiff, d0W, d0b, d1W0, d1W1]
      rw [(hp.1 0).1, (hp.1 1).1, (hp.1 0).2, (hp.1 1).2, hp.2.1 0 0, hp.2.1 0 1, hp.2.1 1 0, hp.2.1 1 1]; ring
    rw [hsum_eq, mul_pow, hΔ_sq]
    nlinarith [sq_nonneg (d1W0 + d1W1), sq_nonneg (d0W * x - d0b), sq_nonneg (d1W0 - d1W1),
      mul_nonneg (sq_nonneg d0W) (by linarith : 0 ≤ 1 - x ^ 2), mul_nonneg (sq_nonneg (d1W0 - d1W1)) (by linarith : 0 ≤ 2 - (x ^ 2 + 1))]
  have hlmg_bd : ‖witnessLinearMarginGrad θ x‖ ≤ 3 := by
    have h := witness_box_lmg_norm_le hb p; split_ifs at h <;> linarith
  rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun j => witness_box_protoZ0_pos hb j p), witness_sampleCEGrad_eq_smul_protoGrad θ_sym u (fun j => hz_sym j p),
    show witnessProtoSignedQ θ p • witnessLinearMarginGrad θ x - witnessProtoSignedQ θ_sym p • witnessLinearMarginGrad θ_sym x =
      (witnessProtoSignedQ θ p - witnessProtoSignedQ θ_sym p) • witnessLinearMarginGrad θ x + witnessProtoSignedQ θ_sym p • (witnessLinearMarginGrad θ x - witnessLinearMarginGrad θ_sym x) by module]
  refine (norm_add_le _ _).trans ?_; rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
  linarith [mul_le_mul hq_diff hlmg_bd (norm_nonneg _) (by positivity), mul_le_mul (witness_signedQ_abs_le_one θ_sym p) hlmg_diff (norm_nonneg _) zero_le_one, norm_nonneg Δ]

private lemma witness_orthCompl_grad_mul_bound :
    ∀ θ B, nonvacuousWitnessArch.StageCorridor 0 θ → 0 < nonvacuousWitnessArch.s_pos_of 0 θ →
      ‖Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U (0 : Fin 1).castSucc)
          (vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ))‖ ≤
        3 * nonvacuousWitnessArch.s_pos_of 0 θ := by
  intro θ B hcorr _
  let v_sym : VanillaParamSpace witnessSetting.model := (witnessU0.starProjection (vanillaParamsToEuclid θ) : _)
  let θ_sym := euclidToVanillaParams v_sym
  let Δ := Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid θ)
  have hzero : Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U (0 : Fin 1).castSucc)
      (vanillaEuclidMiniBatchCEGrad witnessSetting B v_sym) = 0 := by
    have h0 := nonvacuousWitnessArch.arch_orthComplProj_grad_proj_eq_zero (0 : Fin 1).castSucc B (vanillaParamsToEuclid θ)
    have hp_eq : ((nonvacuousWitnessArch.U (0 : Fin 1).castSucc).starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model) = v_sym :=
      sub_right_injective (show vanillaParamsToEuclid θ - ((nonvacuousWitnessArch.U (0 : Fin 1).castSucc).starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witnessSetting.model) = vanillaParamsToEuclid θ - v_sym from witness_orthComplProj_U0_eq (vanillaParamsToEuclid θ))
    rwa [← hp_eq]
  have hprop := Paper.Math.DynamicEoS.orthComplProj_properties (nonvacuousWitnessArch.U (0 : Fin 1).castSucc)
  rw [← sub_zero (Paper.Math.DynamicEoS.orthComplProj _ _), ← hzero, ← hprop.1]
  refine (hprop.2.2 _).trans ?_
  have hs : nonvacuousWitnessArch.s_pos_of 0 θ = ‖Δ‖ := by
    dsimp only [VanillaStageArchitecture.s_pos_of]; rw [witness_orthComplProj_U0_eq]
  have hdiff_eq : vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) -
      vanillaEuclidMiniBatchCEGrad witnessSetting B v_sym =
      (64 : ℝ)⁻¹ • ∑ m : Fin 64, (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ) -
        vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ_sym)) := by
    rw [witness_euclidMiniBatchCEGrad_eq_avg, witness_euclidMiniBatchCEGrad_eq_avg,
      show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl]
    ext idx; dsimp only [θ_sym]
    simp only [PiLp.sub_apply, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul, Finset.sum_sub_distrib, mul_sub]
  rw [hs, hdiff_eq]
  exact witness_fin64_avg_norm_le (fun m => vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ) -
    vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ_sym)) fun m => witness_orthCompl_sample_lip hcorr (B m)

lemma witness_hL_trans_bdd :
    ∀ s : Fin 1, BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, nonvacuousWitnessArch.StageCorridor s θ ∧
      0 < nonvacuousWitnessArch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (nonvacuousWitnessArch.U s.castSucc)
          (vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ))‖ /
        nonvacuousWitnessArch.s_pos_of s θ} := fun s => by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  exact nonvacuousWitnessArch.L_trans_sup_bddAbove_of_bound 0 (by norm_num) witness_orthCompl_grad_mul_bound

lemma witness_L_trans_sup_le : nonvacuousWitnessArch.L_trans_sup 0 ≤ 3 :=
  nonvacuousWitnessArch.L_trans_sup_le_of_mul 0 (by norm_num) witness_orthCompl_grad_mul_bound

lemma witness_double_supp_cap :
    ∃ M_cap : ℝ, nonvacuousWitnessArch.M_frob_sq_sup (completeGraphMatrix 256) 0 ≤ M_cap ∧
      2 * Real.sqrt (M_cap / ((256 : ℝ) ^ 2 * 64)) ≤ 41 / 50 := by
  refine ⟨380000, ?_, ?_⟩
  · let g_proto : VanillaParams witnessSetting.model → Fin 3 → EuclideanSpace ℝ (Fin 10) := fun θ p =>
      (19 / 10 : ℝ) • witnessParamToFeat (-(witnessProtoSignedQ θ p • witnessLinearMarginGrad θ (witnessProtoX p 0)))
    let cap : Fin 3 → ℝ := fun p => if p.val = 2 then (23 / 10 : ℝ) else 5 / 4
    let D : Fin 3 → Fin 3 → ℝ := fun p q => (19 / 10 : ℝ) * (cap p + cap q)
    have hle := witness_M_frob_sq_sup_completeGraph_le_of_proto_diff nonvacuousWitnessArch 0 witnessProto g_proto
      (fun θ u hcorr => by
        have hb := witness_boxBounds_of_inBoxCone hcorr.2.2
        dsimp [VanillaStageArchitecture.g_pool_of, nonvacuousWitnessArch, g_proto]
        rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun j => witness_box_protoZ0_pos hb j (witnessProto u))])
      D (fun θ p q hcorr _ => by
        have hgp : ∀ r : Fin 3, ‖g_proto θ r‖ ≤ (19 / 10 : ℝ) * cap r := fun r => by
          dsimp [g_proto, cap]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num), witnessParamToFeat_norm, norm_neg]
          exact mul_le_mul_of_nonneg_left (witness_box_protoGrad_norm_le (witness_boxBounds_of_inBoxCone hcorr.2.2) r) (by norm_num)
        exact (norm_sub_le _ _).trans (by dsimp only [D]; rw [mul_add]; exact add_le_add (hgp p) (hgp q)))
    refine hle.trans ?_; rw [Fin.sum_univ_three, Fin.sum_univ_three]
    simp only [Fin.isValue, Fin.sum_univ_three, witness_clusterCount_eq.1, witness_clusterCount_eq.2.1, witness_clusterCount_eq.2.2]
    dsimp [D, cap]; norm_num
  · rw [show (41 / 50 : ℝ) = 2 * (41 / 100) by norm_num]
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩) (by norm_num)

end
end
end Paper.CoherentFitting
