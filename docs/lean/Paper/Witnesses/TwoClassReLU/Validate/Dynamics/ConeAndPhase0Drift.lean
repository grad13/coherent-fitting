module

public import Paper.Witnesses.TwoClassReLU.Validate.Corridor.BackpropUnpacking
public import Paper.Witnesses.TwoClassReLU.Validate.Corridor.SupremumBounds
public import Paper.Witnesses.Common.TwoLayer.LinearConeDrift
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Validate.Dynamics.ConeAndPhase0Drift — Phase-0, Poincaré & Box-Cone Drift

Proves the corridor exponential/softmax bounds, `Phase0SNR` (`a_min = 3 / 25`, `ξ_bar = 0`),
unit-normalized dual direction `witnessUDir` and `hcoh_sig` (`β_s = 41 / 50`), and linear box-cone
step & affine drift bounds (`G_cone = 1`, `Δ_cone_eff = 1 / 50`) via `LinearConeDrift`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Corridor & Active Exponential / Softmax Bounds -/

lemma witness_inAllCorridors_iff (θ : VanillaParams witnessSetting.model) :
    nonvacuousWitnessArch.InAllCorridors θ ↔ nonvacuousWitnessArch.StageCorridor 0 θ :=
  ⟨fun h => h 0, fun h s => by rw [Subsingleton.elim s 0]; exact h⟩

private lemma witness_exp_taylor_lo {x c : ℝ} (hx : 0 ≤ x)
    (hc : c ≤ ∑ m ∈ Finset.range 6, x ^ m / (m.factorial : ℝ)) : c ≤ Real.exp x :=
  hc.trans (Real.sum_le_exp_of_nonneg hx 6)

private lemma witness_exp_taylor_hi {x c : ℝ} (hx : |x| ≤ 1)
    (hc : (∑ m ∈ Finset.range 7, x ^ m / (m.factorial : ℝ)) +
      |x| ^ 7 * (((7 : ℝ) + 1) / ((Nat.factorial 7 : ℝ) * 7)) ≤ c) : Real.exp x ≤ c := by
  have hb := (abs_le.mp (Real.exp_bound hx (by decide : 0 < 7))).2; linarith

lemma witness_exp_box_bounds :
    (159 / 100 : ℝ) ≤ Real.exp (1161 / 2500) ∧ (173 / 100 : ℝ) ≤ Real.exp (549 / 1000) ∧
    Real.exp 2 ≤ (2719 / 1000 : ℝ) ^ 2 ∧ Real.exp (11 / 5 : ℝ) ≤ (2719 / 1000 : ℝ) * (1823 / 1000 : ℝ) ^ 2 := by
  refine ⟨witness_exp_taylor_lo (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
    witness_exp_taylor_lo (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]), ?_, ?_⟩
  · rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) * 1 by norm_num, Real.exp_nat_mul]
    exact pow_le_pow_left₀ (Real.exp_pos 1).le witness_exp1_tight.2 2
  · rw [show (11 / 5 : ℝ) = 1 + ((2 : ℕ) : ℝ) * (3 / 5) by norm_num, Real.exp_add, Real.exp_nat_mul]
    exact mul_le_mul witness_exp1_tight.2 (pow_le_pow_left₀ (Real.exp_pos _).le witness_exp_3_5_bounds.2 2)
      (by positivity) (by positivity)

lemma witness_exp_act_bounds : Real.exp (71 / 100 : ℝ) ≤ 51 / 25 ∧ Real.exp (24 / 25 : ℝ) ≤ 131 / 50 :=
  ⟨witness_exp_taylor_hi (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
   witness_exp_taylor_hi (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩

lemma witness_box_q_bounds {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ) :
    ((1 + (2719 / 1000 : ℝ) ^ 2)⁻¹ ≤ witnessProtoQ θ 0 ∧ witnessProtoQ θ 0 ≤ (1 + 159 / 100 : ℝ)⁻¹) ∧
    ((1 + (2719 / 1000 : ℝ) * (1823 / 1000 : ℝ) ^ 2)⁻¹ ≤ witnessProtoQ θ 1 ∧ witnessProtoQ θ 1 ≤ (1 + 173 / 100 : ℝ)⁻¹) ∧
    ((1 + (159 / 100 : ℝ)⁻¹)⁻¹ ≤ witnessProtoNoisyQ θ 2 ∧
      witnessProtoNoisyQ θ 2 ≤ (2719 / 1000 : ℝ) ^ 2 / (1 + (2719 / 1000 : ℝ) ^ 2)) := by
  have hm := witness_box_protoMargin hb; have he := witness_exp_box_bounds
  have he0_lo : (159 / 100 : ℝ) ≤ Real.exp (witnessProtoMargin θ 0) := he.1.trans (Real.exp_le_exp.mpr hm.1.1)
  have he0_hi : Real.exp (witnessProtoMargin θ 0) ≤ (2719 / 1000 : ℝ) ^ 2 :=
    (Real.exp_le_exp.mpr (hm.1.2.trans (by norm_num))).trans he.2.2.1
  have he1_lo : (173 / 100 : ℝ) ≤ Real.exp (witnessProtoMargin θ 1) := he.2.1.trans (Real.exp_le_exp.mpr hm.2.1.1)
  have he1_hi : Real.exp (witnessProtoMargin θ 1) ≤ (2719 / 1000 : ℝ) * (1823 / 1000 : ℝ) ^ 2 :=
    (Real.exp_le_exp.mpr (hm.2.1.2.trans (by norm_num))).trans he.2.2.2
  refine ⟨⟨inv_anti₀ (by positivity) (by linarith), inv_anti₀ (by positivity) (by linarith)⟩,
    ⟨inv_anti₀ (by positivity) (by linarith), inv_anti₀ (by positivity) (by linarith)⟩, ?_, ?_⟩
  · dsimp [witnessProtoNoisyQ]; rw [hm.2.2.2, Real.exp_neg]
    exact inv_anti₀ (by positivity) (by linarith [inv_anti₀ (by norm_num : (0 : ℝ) < 159 / 100) he0_lo])
  · dsimp [witnessProtoNoisyQ]; rw [hm.2.2.2, Real.exp_neg]
    have h2 : (1 + ((2719 / 1000 : ℝ) ^ 2)⁻¹)⁻¹ = (2719 / 1000 : ℝ) ^ 2 / (1 + (2719 / 1000 : ℝ) ^ 2) := by field_simp; ring
    rw [← h2]
    exact inv_anti₀ (by positivity) (by linarith [inv_anti₀ (Real.exp_pos (witnessProtoMargin θ 0)) he0_hi])

lemma witness_act_q_bounds {θ : VanillaParams witnessSetting.model}
    (hb : WitnessBoxBounds θ) (hm_lt : nonvacuousWitnessArch.stageMarginObs 0 θ < 71 / 100) :
    (25 / 76 : ℝ) ≤ witnessProtoQ θ 0 ∧ (50 / 181 : ℝ) ≤ witnessProtoQ θ 1 ∧ witnessProtoNoisyQ θ 2 ≤ 51 / 76 := by
  have hm := witness_box_protoMargin hb; have he := witness_exp_act_bounds
  rw [witness_stageMarginObs_eq θ (fun j p => witness_box_protoZ0_pos hb j p)] at hm_lt
  have he0 : Real.exp (witnessProtoMargin θ 0) ≤ 51 / 25 := (Real.exp_le_exp.mpr (by linarith [hm.2.2.1])).trans he.1
  have he1 : Real.exp (witnessProtoMargin θ 1) ≤ 131 / 50 := (Real.exp_le_exp.mpr (by linarith [hm.1.1])).trans he.2
  refine ⟨?_, ?_, ?_⟩
  · calc (25 / 76 : ℝ) = (1 + 51 / 25 : ℝ)⁻¹ := by norm_num
      _ ≤ witnessProtoQ θ 0 := inv_anti₀ (by positivity) (by linarith)
  · calc (50 / 181 : ℝ) = (1 + 131 / 50 : ℝ)⁻¹ := by norm_num
      _ ≤ witnessProtoQ θ 1 := inv_anti₀ (by positivity) (by linarith)
  · calc witnessProtoNoisyQ θ 2
        = (1 + (Real.exp (witnessProtoMargin θ 0))⁻¹)⁻¹ := by dsimp [witnessProtoNoisyQ]; rw [hm.2.2.2, Real.exp_neg]
      _ ≤ (1 + (51 / 25 : ℝ)⁻¹)⁻¹ := inv_anti₀ (by positivity) (by linarith [inv_anti₀ (Real.exp_pos _) he0])
      _ = 51 / 76 := by norm_num

/-! ## Section 2: `Phase0SNR` (`a_min = 3 / 25`, `ξ_bar = 0`) & `hcoh_sig` (`β_s = 41 / 50`) -/

lemma witness_pool_linear_eq {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ)
    (L : VanillaParamSpace witnessSetting.model →ₗ[ℝ] ℝ) :
    (256 : ℝ)⁻¹ * ∑ u : Fin 256, L (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ)) =
      (-(128 : ℝ) * witnessProtoQ θ 0 * L (witnessLinearMarginGrad θ (1 / 2)) -
        127 * witnessProtoQ θ 1 * L (witnessLinearMarginGrad θ (3 / 4)) +
        witnessProtoNoisyQ θ 2 * L (witnessLinearMarginGrad θ (1 / 2))) / 256 := by
  have hpt : ∀ u : Fin 256, L (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ)) =
      witnessProtoSignedQ θ (witnessProto u) * L (witnessLinearMarginGrad θ (witnessProtoX (witnessProto u) 0)) := fun u => by
    rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun k => witness_box_protoZ0_pos hb k (witnessProto u)),
      map_smul, smul_eq_mul]
  rw [Finset.sum_congr rfl fun u _ => hpt u,
    sum_comp_proto witnessProto (fun p => witnessProtoSignedQ θ p * L (witnessLinearMarginGrad θ (witnessProtoX p 0)))]
  have hc := witness_clusterCount_eq; rw [Fin.sum_univ_three]
  change (256 : ℝ)⁻¹ * ((clusterCount witnessProto 0 : ℝ) * _ + (clusterCount witnessProto 1 : ℝ) * _ +
    (clusterCount witnessProto 2 : ℝ) * _) = _
  rw [hc.1, hc.2.1, hc.2.2]; dsimp [witnessProtoSignedQ, witnessProtoX]; norm_num; ring

private lemma witness_poolAGainLoc_eq (v : EuclideanSpace ℝ (Fin 1)) :
    inner ℝ v (EuclideanSpace.single (0 : Fin 1) (1 : ℝ)) /
      ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ ^ 2 = v.ofLp 0 := by
  rw [witness_single_norm, abs_one, one_pow, div_one, witness_inner_single_right]

lemma witness_phase0_a_gain_lb (j : Fin nonvacuousWitnessArch.k_copy)
    (θ : VanillaParams witnessSetting.model) (hcorr : nonvacuousWitnessArch.InAllCorridors θ)
    (hm : ∀ s : Fin 1, nonvacuousWitnessArch.stageMarginObs s θ < nonvacuousWitnessArch.γ₀) :
    (3 / 25 : ℝ) ≤ poolAGainLoc witnessSetting nonvacuousWitnessArch.unitIdx nonvacuousWitnessArch.b_coh j θ := by
  have hj2 : j.val < 2 := j.isLt
  set j' : Fin 2 := ⟨j.val, hj2⟩
  have hb := witness_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hq := witness_act_q_bounds hb (hm 0); have hd := witness_box_readoutDiff hb j'
  have hgoal : poolAGainLoc witnessSetting nonvacuousWitnessArch.unitIdx nonvacuousWitnessArch.b_coh j θ =
      -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
        (vanillaSampleCEGrad witnessSetting u θ 0).W (nonvacuousWitnessArch.unitIdx j) 0) := by
    dsimp only [poolAGainLoc]
    rw [show nonvacuousWitnessArch.b_coh = EuclideanSpace.single (0 : Fin 1) (1 : ℝ) from rfl,
      witness_poolAGainLoc_eq, PiLp.neg_apply]
    dsimp only [vanillaFirstLayerUnitPoolGrad]; rw [PiLp.smul_apply, smul_eq_mul, euclid_sum_apply]; rfl
  rw [hgoal]
  let L : VanillaParamSpace witnessSetting.model →ₗ[ℝ] ℝ :=
    { toFun := fun v => v ⟨0, Sum.inl (nonvacuousWitnessArch.unitIdx j, (0 : Fin (witnessSetting.model.widths 0)))⟩
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have hsum : (256 : ℝ)⁻¹ * ∑ u : Fin 256,
        (vanillaSampleCEGrad witnessSetting u θ 0).W (nonvacuousWitnessArch.unitIdx j) 0 =
      (256 : ℝ)⁻¹ * ∑ u : Fin 256, L (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ)) := rfl
  have hL_eq : ∀ x : ℝ, L (witnessLinearMarginGrad θ x) = witnessReadoutDiff θ j' * x := fun _ => rfl
  rw [hsum, witness_pool_linear_eq hb L, hL_eq, hL_eq]
  have hcomb : (47 : ℝ) ≤ 128 * witnessProtoQ θ 0 * (1 / 2) + 127 * witnessProtoQ θ 1 * (3 / 4) -
      witnessProtoNoisyQ θ 2 * (1 / 2) := by linarith [hq.1, hq.2.1, hq.2.2]
  nlinarith [hd.1]

private lemma witness_proj_single_zero (v : EuclideanSpace ℝ (Fin 1)) :
    v - (inner ℝ v (EuclideanSpace.single (0 : Fin 1) (1 : ℝ)) /
      ‖(EuclideanSpace.single (0 : Fin 1) (1 : ℝ) : EuclideanSpace ℝ (Fin 1))‖ ^ 2) •
      EuclideanSpace.single (0 : Fin 1) (1 : ℝ) = 0 := by
  ext c; obtain rfl : c = 0 := Subsingleton.elim c 0
  rw [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, witness_single_norm, abs_one, one_pow, div_one,
    witness_inner_single_right, witness_single_apply_ofLp, PiLp.zero_apply]; ring

lemma witness_phase0_xi_zero (j : Fin nonvacuousWitnessArch.k_copy)
    (θ : VanillaParams witnessSetting.model) (_ : nonvacuousWitnessArch.InAllCorridors θ) :
    ‖poolXiLoc witnessSetting nonvacuousWitnessArch.unitIdx nonvacuousWitnessArch.b_coh j θ‖ ≤ 0 := by
  have h0 : poolXiLoc witnessSetting nonvacuousWitnessArch.unitIdx nonvacuousWitnessArch.b_coh j θ = 0 :=
    witness_proj_single_zero (-vanillaFirstLayerUnitPoolGrad witnessSetting (nonvacuousWitnessArch.unitIdx j) θ)
  rw [h0, norm_zero]

/-- Unit-normalized feature direction `u_dir s θ = ‖witnessGradM θ‖⁻¹ • witnessParamToFeat (witnessGradM θ)`. -/
def witnessUDir (_ : Fin 1) (θ : VanillaParams witnessSetting.model) :
    EuclideanSpace ℝ (Fin nonvacuousWitnessArch.d_feat) :=
  ‖witnessGradM θ‖⁻¹ • witnessParamToFeat (witnessGradM θ)

lemma witness_inner_linearMarginGrad (θ : VanillaParams witnessSetting.model) (x₁ x₂ : ℝ) :
    inner ℝ (witnessLinearMarginGrad θ x₁) (witnessLinearMarginGrad θ x₂) =
      (witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2) * (x₁ * x₂ + 1) +
        2 * (((θ 0).W 0 0 * x₁ + (θ 0).b 0) * ((θ 0).W 0 0 * x₂ + (θ 0).b 0) +
          ((θ 0).W 1 0 * x₁ + (θ 0).b 1) * ((θ 0).W 1 0 * x₂ + (θ 0).b 1)) + 2 := by
  rw [PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  dsimp [witnessLinearMarginGrad]; norm_num; ring

lemma witness_gradM_norm_sq_bounds {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ) :
    (4 : ℝ) ≤ ‖witnessGradM θ‖ ^ 2 ∧ ‖witnessGradM θ‖ ^ 2 ≤ 75 / 10 := by
  rw [← real_inner_self_eq_norm_sq, witnessGradM, witness_inner_linearMarginGrad]
  have hd0 := witness_box_readoutDiff hb 0; have hd1 := witness_box_readoutDiff hb 1
  have hw0 := hb.hW0 0; have hw1 := hb.hW0 1; have hb0 := hb.hb0 0; have hb1 := hb.hb0 1
  have hxbar : witnessXBarC = 637 / 1020 := by dsimp [witnessXBarC]; norm_num
  rw [hxbar]
  have hz0 : 376 / 1000 ≤ (θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0 ∧ (θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0 ≤ 74 / 100 := by
    constructor <;> linarith
  have hz1 : 376 / 1000 ≤ (θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1 ∧ (θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1 ≤ 74 / 100 := by
    constructor <;> linarith
  have hD_sq : 2 * (18 / 25 : ℝ) ^ 2 ≤ witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2 ∧
      witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2 ≤ 2 * (27 / 25 : ℝ) ^ 2 := by
    constructor <;> nlinarith [hd0.1, hd0.2, hd1.1, hd1.2]
  have hz_sq : 2 * (376 / 1000 : ℝ) ^ 2 ≤
        ((θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0) * ((θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0) +
        ((θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1) * ((θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1) ∧
      ((θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0) * ((θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0) +
        ((θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1) * ((θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1) ≤ 2 * (74 / 100 : ℝ) ^ 2 := by
    constructor <;> nlinarith [hz0.1, hz0.2, hz1.1, hz1.2]
  have hD_prod_lo : 2 * (18 / 25 : ℝ) ^ 2 * ((637 / 1020 : ℝ) * (637 / 1020) + 1) ≤
      (witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2) * ((637 / 1020 : ℝ) * (637 / 1020) + 1) :=
    mul_le_mul_of_nonneg_right hD_sq.1 (by norm_num)
  have hD_prod_hi : (witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2) * ((637 / 1020 : ℝ) * (637 / 1020) + 1) ≤
      2 * (27 / 25 : ℝ) ^ 2 * ((637 / 1020 : ℝ) * (637 / 1020) + 1) :=
    mul_le_mul_of_nonneg_right hD_sq.2 (by norm_num)
  constructor <;> linarith [hD_prod_lo, hD_prod_hi, hz_sq.1, hz_sq.2]

lemma witness_u_dir_norm_le (s : Fin 1) (θ : VanillaParams witnessSetting.model) : ‖witnessUDir s θ‖ ≤ 1 := by
  change ‖‖witnessGradM θ‖⁻¹ • witnessParamToFeat (witnessGradM θ)‖ ≤ 1
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _)), witnessParamToFeat_norm]
  by_cases h0 : ‖witnessGradM θ‖ = 0
  · rw [h0, _root_.inv_zero, zero_mul]; exact zero_le_one
  · rw [inv_mul_cancel₀ h0]

lemma witness_gradM_pool_inner_lb {θ : VanillaParams witnessSetting.model}
    (hb : WitnessBoxBounds θ) (hm_lt : nonvacuousWitnessArch.stageMarginObs 0 θ < 71 / 100) :
    (119 / 100 : ℝ) ≤ inner ℝ (witnessGradM θ) (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)) := by
  have hq := witness_act_q_bounds hb hm_lt
  have hd0 := witness_box_readoutDiff hb 0; have hd1 := witness_box_readoutDiff hb 1
  have hz0 := witness_box_protoZ0 hb 0; have hz1 := witness_box_protoZ0 hb 1
  have hw0 := hb.hW0 0; have hw1 := hb.hW0 1; have hb0 := hb.hb0 0; have hb1 := hb.hb0 1
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  dsimp [vanillaEuclidPoolCEGrad]; rw [hθ_rt, inner_neg_right, real_inner_smul_right, inner_sum]
  have hlin : -((256 : ℝ)⁻¹ * ∑ u : Fin 256, inner ℝ (witnessGradM θ)
        (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ))) =
      ((128 : ℝ) * witnessProtoQ θ 0 * inner ℝ (witnessGradM θ) (witnessLinearMarginGrad θ (1 / 2)) +
        127 * witnessProtoQ θ 1 * inner ℝ (witnessGradM θ) (witnessLinearMarginGrad θ (3 / 4)) -
        witnessProtoNoisyQ θ 2 * inner ℝ (witnessGradM θ) (witnessLinearMarginGrad θ (1 / 2))) / 256 := by
    have h := witness_pool_linear_eq hb (innerSL ℝ (witnessGradM θ)).toLinearMap
    change (256 : ℝ)⁻¹ * ∑ u : Fin 256, inner ℝ (witnessGradM θ)
        (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ)) =
      (-(128 : ℝ) * witnessProtoQ θ 0 * inner ℝ (witnessGradM θ) (witnessLinearMarginGrad θ (1 / 2)) -
        127 * witnessProtoQ θ 1 * inner ℝ (witnessGradM θ) (witnessLinearMarginGrad θ (3 / 4)) +
        witnessProtoNoisyQ θ 2 * inner ℝ (witnessGradM θ) (witnessLinearMarginGrad θ (1 / 2))) / 256 at h
    linarith
  rw [hlin, witnessGradM, witness_inner_linearMarginGrad, witness_inner_linearMarginGrad]
  have hzp0 : ∀ j : Fin 2, (θ 0).W j 0 * (1 / 2) + (θ 0).b j = witnessProtoZ0 θ j 0 := fun _ => rfl
  have hzp1 : ∀ j : Fin 2, (θ 0).W j 0 * (3 / 4) + (θ 0).b j = witnessProtoZ0 θ j 1 := fun _ => rfl
  have hxbar : witnessXBarC = 637 / 1020 := by dsimp [witnessXBarC]; norm_num
  rw [hzp0 0, hzp0 1, hzp1 0, hzp1 1, hxbar]
  set q0 := witnessProtoQ θ 0; set q1 := witnessProtoQ θ 1; set q2 := witnessProtoNoisyQ θ 2
  set sx := (128 * q0 * (1 / 2) + 127 * q1 * (3 / 4) - q2 * (1 / 2)) / 256
  set sc := (128 * q0 + 127 * q1 - q2) / 256
  set sz0 := (128 * q0 * witnessProtoZ0 θ 0 0 + 127 * q1 * witnessProtoZ0 θ 0 1 - q2 * witnessProtoZ0 θ 0 0) / 256
  set sz1 := (128 * q0 * witnessProtoZ0 θ 1 0 + 127 * q1 * witnessProtoZ0 θ 1 1 - q2 * witnessProtoZ0 θ 1 0) / 256
  have hsx : (183 / 1000 : ℝ) ≤ sx := by dsimp only [sx]; linarith [hq.1, hq.2.1, hq.2.2]
  have hsc : (298 / 1000 : ℝ) ≤ sc := by dsimp only [sc]; linarith [hq.1, hq.2.1, hq.2.2]
  have hq0_nn : 0 ≤ q0 := (witness_q_pos_lt_one θ 0).1.1.le
  have hq1_nn : 0 ≤ q1 := (witness_q_pos_lt_one θ 1).1.1.le
  have hq2_nn : 0 ≤ q2 := (witness_q_pos_lt_one θ 2).2.1.le
  have hsz0 : (111 / 1000 : ℝ) ≤ sz0 := by
    dsimp only [sz0]
    have h00 : (139 / 400 : ℝ) * q0 ≤ q0 * witnessProtoZ0 θ 0 0 := (mul_le_mul_of_nonneg_left hz0.1.1 hq0_nn).trans_eq' (mul_comm _ _)
    have h01 : (13 / 32 : ℝ) * q1 ≤ q1 * witnessProtoZ0 θ 0 1 := (mul_le_mul_of_nonneg_left hz0.2.1.1 hq1_nn).trans_eq' (mul_comm _ _)
    have h02 : q2 * witnessProtoZ0 θ 0 0 ≤ q2 * (137 / 200) := mul_le_mul_of_nonneg_left hz0.1.2 hq2_nn
    have h02' : q2 * (137 / 200) ≤ (51 / 76) * (137 / 200) := mul_le_mul_of_nonneg_right hq.2.2 (by norm_num)
    linarith [hq.1, hq.2.1]
  have hsz1 : (111 / 1000 : ℝ) ≤ sz1 := by
    dsimp only [sz1]
    have h10 : (139 / 400 : ℝ) * q0 ≤ q0 * witnessProtoZ0 θ 1 0 := (mul_le_mul_of_nonneg_left hz1.1.1 hq0_nn).trans_eq' (mul_comm _ _)
    have h11 : (13 / 32 : ℝ) * q1 ≤ q1 * witnessProtoZ0 θ 1 1 := (mul_le_mul_of_nonneg_left hz1.2.1.1 hq1_nn).trans_eq' (mul_comm _ _)
    have h12 : q2 * witnessProtoZ0 θ 1 0 ≤ q2 * (137 / 200) := mul_le_mul_of_nonneg_left hz1.1.2 hq2_nn
    have h12' : q2 * (137 / 200) ≤ (51 / 76) * (137 / 200) := mul_le_mul_of_nonneg_right hq.2.2 (by norm_num)
    linarith [hq.1, hq.2.1]
  have hzb0 : (376 / 1000 : ℝ) ≤ (θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0 := by linarith [hw0.1, hb0.1]
  have hzb1 : (376 / 1000 : ℝ) ≤ (θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1 := by linarith [hw1.1, hb1.1]
  have hD2 : 2 * (18 / 25 : ℝ) ^ 2 ≤ witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2 := by nlinarith [hd0.1, hd1.1]
  set D2 := witnessReadoutDiff θ 0 ^ 2 + witnessReadoutDiff θ 1 ^ 2
  set zb0 := (θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0
  set zb1 := (θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1
  have hsplit : (128 * q0 * (D2 * ((637 / 1020 : ℝ) * (1 / 2) + 1) + 2 * (zb0 * witnessProtoZ0 θ 0 0 + zb1 * witnessProtoZ0 θ 1 0) + 2) +
      127 * q1 * (D2 * ((637 / 1020 : ℝ) * (3 / 4) + 1) + 2 * (zb0 * witnessProtoZ0 θ 0 1 + zb1 * witnessProtoZ0 θ 1 1) + 2) -
      q2 * (D2 * ((637 / 1020 : ℝ) * (1 / 2) + 1) + 2 * (zb0 * witnessProtoZ0 θ 0 0 + zb1 * witnessProtoZ0 θ 1 0) + 2)) / 256 =
      D2 * ((637 / 1020 : ℝ) * sx + sc) + 2 * zb0 * sz0 + 2 * zb1 * sz1 + 2 * sc := by
    dsimp only [sx, sc, sz0, sz1]; ring
  rw [hsplit]
  have htD : (2 * (18 / 25 : ℝ) ^ 2) * ((637 / 1020 : ℝ) * (183 / 1000) + (298 / 1000)) ≤
      D2 * ((637 / 1020 : ℝ) * sx + sc) := mul_le_mul hD2 (by linarith) (by norm_num) (by positivity)
  have htz0 : (376 / 1000 : ℝ) * (111 / 1000) ≤ zb0 * sz0 := mul_le_mul hzb0 hsz0 (by norm_num) (by positivity)
  have htz1 : (376 / 1000 : ℝ) * (111 / 1000) ≤ zb1 * sz1 := mul_le_mul hzb1 hsz1 (by norm_num) (by positivity)
  linarith

lemma witness_vecMean_g_pool_eq (s : Fin 1) (θ : VanillaParams witnessSetting.model) :
    vecMean (uniformPoolProb witnessSetting.data.n_samples) (nonvacuousWitnessArch.g_pool_of s θ) =
      nonvacuousWitnessArch.featProj s (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)) := by
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  unfold vecMean uniformPoolProb VanillaStageArchitecture.g_pool_of vanillaEuclidPoolCEGrad
  rw [hθ_rt, ← Finset.smul_sum, ← map_sum, ← map_smul, Finset.sum_neg_distrib, smul_neg]

lemma witness_hcoh_sig (s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (hcorr : nonvacuousWitnessArch.StageCorridor s θ) (_ : 0 < nonvacuousWitnessArch.s_pos_of s θ)
    (hm : nonvacuousWitnessArch.stageMarginObs s θ < nonvacuousWitnessArch.γ₀) :
    (41 / 50 : ℝ) ≤ inner ℝ (witnessUDir s θ)
      (vecMean (uniformPoolProb witnessSetting.data.n_samples) (nonvacuousWitnessArch.g_pool_of s θ)) := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2
  have hnorm_bds := witness_gradM_norm_sq_bounds hb; have hD_lb := witness_gradM_pool_inner_lb hb hm
  have hnorm_pos : 0 < ‖witnessGradM θ‖ := by nlinarith [norm_nonneg (witnessGradM θ)]
  have hfeat : nonvacuousWitnessArch.featProj 0 (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)) =
      (19 / 10 : ℝ) • witnessParamToFeat (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)) := rfl
  rw [witness_vecMean_g_pool_eq, hfeat]
  change (41 / 50 : ℝ) ≤ inner ℝ (‖witnessGradM θ‖⁻¹ • witnessParamToFeat (witnessGradM θ))
      ((19 / 10 : ℝ) • witnessParamToFeat (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ)))
  rw [real_inner_smul_left, real_inner_smul_right, witnessParamToFeat_inner, ← div_eq_inv_mul, le_div_iff₀ hnorm_pos]
  have hsq : ((41 / 50 : ℝ) * ‖witnessGradM θ‖) ^ 2 ≤ ((19 / 10 : ℝ) * inner ℝ (witnessGradM θ)
        (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ))) ^ 2 := by
    rw [mul_pow, mul_pow]
    calc (41 / 50 : ℝ) ^ 2 * ‖witnessGradM θ‖ ^ 2 ≤ (41 / 50 : ℝ) ^ 2 * (75 / 10) := by nlinarith [hnorm_bds.2]
      _ ≤ (19 / 10 : ℝ) ^ 2 * (119 / 100) ^ 2 := by norm_num
      _ ≤ (19 / 10 : ℝ) ^ 2 * (inner ℝ (witnessGradM θ)
            (-vanillaEuclidPoolCEGrad witnessSetting (vanillaParamsToEuclid θ))) ^ 2 := by nlinarith
  exact le_of_sq_le_sq hsq (by positivity)

/-! ## Section 3: Linear Box-Cone Drift (`G_cone = 1`, `Δ_cone_eff = 1 / 50`) -/

def witnessConeDrift (r : Fin 20) : ℝ :=
  if r.val = 1 ∨ r.val = 3 then 7 / 20
  else if r.val = 5 ∨ r.val = 7 then 21 / 50
  else if r.val = 9 ∨ r.val = 11 ∨ r.val = 12 ∨ r.val = 14 then 2 / 5
  else if r.val = 17 ∨ r.val = 18 then 43 / 100
  else 0

def witnessConeDelta (r : Fin 20) : ℝ := (1 / 50 : ℝ) + (1 / 2 : ℝ) * witnessConeDrift r

private lemma witness_signedQ_box_abs_le {θ : VanillaParams witnessSetting.model}
    (hb : WitnessBoxBounds θ) (p : Fin 3) : |witnessProtoSignedQ θ p| ≤ 881 / 1000 := by
  have hq := witness_box_q_bounds hb
  have h2719 : (2719 / 1000 : ℝ) ^ 2 / (1 + (2719 / 1000 : ℝ) ^ 2) ≤ 881 / 1000 := by norm_num
  fin_cases p <;> dsimp [witnessProtoSignedQ]
  · rw [abs_neg, abs_of_pos (witness_q_pos_lt_one θ 0).1.1]; linarith [hq.1.2]
  · rw [abs_neg, abs_of_pos (witness_q_pos_lt_one θ 1).1.1]; linarith [hq.2.1.2]
  · rw [abs_of_pos (witness_q_pos_lt_one θ 2).2.1]; exact hq.2.2.2.trans h2719

private lemma witness_sampleCEGrad_cone_abs_le {θ : VanillaParams witnessSetting.model}
    (hb : WitnessBoxBounds θ) (u : Fin 256) (r : Fin 20) :
    |inner ℝ (witnessConeVec r) (vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ))| ≤ 1 := by
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  set k : Fin 10 := ⟨r.val / 2, by omega⟩
  have hcap_all : ∀ k' : Fin 10, 0 < witnessConeGradCap k' := fun k' => by
    fin_cases k' <;> dsimp [witnessConeGradCap] <;> norm_num
  have hcap_pos : 0 < witnessConeGradCap k := hcap_all k
  dsimp [witnessConeVec, vanillaEuclidSampleCEGrad]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right, abs_mul, abs_div,
    abs_of_pos hcap_pos, show |if r.val % 2 = 0 then (1 : ℝ) else -1| = 1 by split_ifs <;> norm_num,
    mul_comm, mul_one_div, div_le_one hcap_pos,
    hθ_rt, witness_sampleCEGrad_eq_smul_protoGrad θ u (fun j => witness_box_protoZ0_pos hb j (witnessProto u)),
    PiLp.smul_apply, smul_eq_mul, abs_mul]
  have hsq := witness_signedQ_box_abs_le hb (witnessProto u)
  have hd0 := witness_box_readoutDiff hb 0; have hd1 := witness_box_readoutDiff hb 1
  have hz0 := witness_box_protoZ0 hb 0; have hz1 := witness_box_protoZ0 hb 1
  have hx : |witnessProtoX (witnessProto u) 0| ≤ 3 / 4 := by dsimp [witnessProtoX]; split_ifs <;> rw [abs_le] <;> constructor <;> norm_num
  have hd_abs : ∀ j : Fin 2, |witnessReadoutDiff θ j| ≤ 27 / 25 := fun j => by
    rcases witness_fin2_cases j with rfl | rfl
    · exact abs_le.mpr ⟨by linarith [hd0.1], by linarith [hd0.2]⟩
    · exact abs_le.mpr ⟨by linarith [hd1.1], by linarith [hd1.2]⟩
  have hz_abs : ∀ j : Fin 2, |(θ 0).W j 0 * witnessProtoX (witnessProto u) 0 + (θ 0).b j| ≤ 63 / 80 := fun j => by
    change |witnessProtoZ0 θ j (witnessProto u)| ≤ 63 / 80
    rcases witness_fin2_cases j with rfl | rfl <;>
      rcases (by omega : (witnessProto u).val = 0 ∨ (witnessProto u).val = 1 ∨ (witnessProto u).val = 2) with hp | hp | hp
    · rw [(Fin.ext hp : witnessProto u = 0)]; exact abs_le.mpr ⟨by linarith [hz0.1.1], by linarith [hz0.1.2]⟩
    · rw [(Fin.ext hp : witnessProto u = 1)]; exact abs_le.mpr ⟨by linarith [hz0.2.1.1], by linarith [hz0.2.1.2]⟩
    · rw [(Fin.ext hp : witnessProto u = 2)]; exact abs_le.mpr ⟨by linarith [hz0.1.1, hz0.2.2], by linarith [hz0.1.2, hz0.2.2]⟩
    · rw [(Fin.ext hp : witnessProto u = 0)]; exact abs_le.mpr ⟨by linarith [hz1.1.1], by linarith [hz1.1.2]⟩
    · rw [(Fin.ext hp : witnessProto u = 1)]; exact abs_le.mpr ⟨by linarith [hz1.2.1.1], by linarith [hz1.2.1.2]⟩
    · rw [(Fin.ext hp : witnessProto u = 2)]; exact abs_le.mpr ⟨by linarith [hz1.1.1, hz1.2.2], by linarith [hz1.1.2, hz1.2.2]⟩
  have hstep_k : ∀ k' : Fin 10,
      |witnessProtoSignedQ θ (witnessProto u)| *
        |witnessLinearMarginGrad θ (witnessProtoX (witnessProto u) 0) (witnessConeIdx k')| ≤ witnessConeGradCap k' := fun k' => by
    have hmul_dx : ∀ j : Fin 2,
        |witnessProtoSignedQ θ (witnessProto u)| * |witnessReadoutDiff θ j * witnessProtoX (witnessProto u) 0| ≤ 18 / 25 := fun j => by
      rw [abs_mul]
      calc |witnessProtoSignedQ θ (witnessProto u)| * (|witnessReadoutDiff θ j| * |witnessProtoX (witnessProto u) 0|)
          ≤ (881 / 1000) * ((27 / 25) * (3 / 4)) :=
            mul_le_mul hsq (mul_le_mul (hd_abs j) hx (abs_nonneg _) (by norm_num)) (by positivity) (by norm_num)
        _ ≤ 18 / 25 := by norm_num
    have hmul_z : ∀ j : Fin 2,
        |witnessProtoSignedQ θ (witnessProto u)| * |(θ 0).W j 0 * witnessProtoX (witnessProto u) 0 + (θ 0).b j| ≤ 7 / 10 := fun j =>
      (mul_le_mul hsq (hz_abs j) (abs_nonneg _) (by norm_num)).trans (by norm_num)
    fin_cases k' <;> dsimp [witnessConeIdx, witnessLinearMarginGrad, witnessConeGradCap]
    · exact hmul_dx 0
    · exact hmul_dx 1
    · exact (mul_le_mul hsq (hd_abs 0) (abs_nonneg _) (by norm_num)).trans (by norm_num)
    · exact (mul_le_mul hsq (hd_abs 1) (abs_nonneg _) (by norm_num)).trans (by norm_num)
    · exact hmul_z 0
    · exact hmul_z 1
    · rw [abs_neg]; exact hmul_z 0
    · rw [abs_neg]; exact hmul_z 1
    · simp only [abs_one, mul_one]; exact hsq
    · simp only [abs_neg, abs_one, mul_one]; exact hsq
  exact hstep_k k

lemma witness_hcone_step_bd : ∀ (r : Fin 20) (θ : VanillaParams witnessSetting.model)
      (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples),
      nonvacuousWitnessArch.InAllCorridors θ →
      |witnessConeCoord r (vanillaCESGDStep witnessSetting B θ) - witnessConeCoord r θ| ≤ witnessSetting.opt.η * 1 :=
  linear_cone_hcone_step_bd_of_eq nonvacuousWitnessArch witnessConeCoord witnessConeVec (fun _ _ => rfl)
    (by dsimp [witnessSetting, witnessOpt]; norm_num)
    fun r θ u hcorr => witness_sampleCEGrad_cone_abs_le (witness_boxBounds_of_inBoxCone (hcorr 0).2.2) u r

private lemma witness_cone_pool_drift_bound (r : Fin 20) (θ : VanillaParams witnessSetting.model)
    (hb : WitnessBoxBounds θ) :
    -witnessConeDrift r ≤
      -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
        inner ℝ (witnessConeVec r) (vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ))) := by
  have hq := witness_box_q_bounds hb
  have hd0 := witness_box_readoutDiff hb 0; have hd1 := witness_box_readoutDiff hb 1
  have hz0 := witness_box_protoZ0 hb 0; have hz1 := witness_box_protoZ0 hb 1
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have hsW0 : (0 : ℝ) ≤ (128 * witnessProtoQ θ 0 * (1 / 2) + 127 * witnessProtoQ θ 1 * (3 / 4) -
      witnessProtoNoisyQ θ 2 * (1 / 2)) / 256 ∧
      (128 * witnessProtoQ θ 0 * (1 / 2) + 127 * witnessProtoQ θ 1 * (3 / 4) - witnessProtoNoisyQ θ 2 * (1 / 2)) / 256 ≤ 232 / 1000 := by
    constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
  have hsPool : (0 : ℝ) ≤ (128 * witnessProtoQ θ 0 + 127 * witnessProtoQ θ 1 - witnessProtoNoisyQ θ 2) / 256 ∧
      (128 * witnessProtoQ θ 0 + 127 * witnessProtoQ θ 1 - witnessProtoNoisyQ θ 2) / 256 ≤ 373 / 1000 := by
    constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
  have hq0_nn : 0 ≤ witnessProtoQ θ 0 := (witness_q_pos_lt_one θ 0).1.1.le
  have hq1_nn : 0 ≤ witnessProtoQ θ 1 := (witness_q_pos_lt_one θ 1).1.1.le
  have hq2_nn : 0 ≤ witnessProtoNoisyQ θ 2 := (witness_q_pos_lt_one θ 2).2.1.le
  have hsz_bd : ∀ j : Fin 2,
      (0 : ℝ) ≤ (128 * witnessProtoQ θ 0 * witnessProtoZ0 θ j 0 + 127 * witnessProtoQ θ 1 * witnessProtoZ0 θ j 1 -
          witnessProtoNoisyQ θ 2 * witnessProtoZ0 θ j 0) / 256 ∧
      (128 * witnessProtoQ θ 0 * witnessProtoZ0 θ j 0 + 127 * witnessProtoQ θ 1 * witnessProtoZ0 θ j 1 -
          witnessProtoNoisyQ θ 2 * witnessProtoZ0 θ j 0) / 256 ≤ 275 / 1000 := fun j => by
    have hz := witness_box_protoZ0 hb j
    have h00 : witnessProtoQ θ 0 * (139 / 400 : ℝ) ≤ witnessProtoQ θ 0 * witnessProtoZ0 θ j 0 :=
      mul_le_mul_of_nonneg_left hz.1.1 hq0_nn
    have h00' : witnessProtoQ θ 0 * witnessProtoZ0 θ j 0 ≤ witnessProtoQ θ 0 * (137 / 200) :=
      mul_le_mul_of_nonneg_left hz.1.2 hq0_nn
    have h01 : witnessProtoQ θ 1 * (13 / 32 : ℝ) ≤ witnessProtoQ θ 1 * witnessProtoZ0 θ j 1 :=
      mul_le_mul_of_nonneg_left hz.2.1.1 hq1_nn
    have h01' : witnessProtoQ θ 1 * witnessProtoZ0 θ j 1 ≤ witnessProtoQ θ 1 * (63 / 80) :=
      mul_le_mul_of_nonneg_left hz.2.1.2 hq1_nn
    have h02 : witnessProtoNoisyQ θ 2 * (139 / 400 : ℝ) ≤ witnessProtoNoisyQ θ 2 * witnessProtoZ0 θ j 0 :=
      mul_le_mul_of_nonneg_left hz.1.1 hq2_nn
    have h02' : witnessProtoNoisyQ θ 2 * witnessProtoZ0 θ j 0 ≤ witnessProtoNoisyQ θ 2 * (137 / 200) :=
      mul_le_mul_of_nonneg_left hz.1.2 hq2_nn
    constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
  have hsz0 := hsz_bd 0; have hsz1 := hsz_bd 1
  set sx := (128 * witnessProtoQ θ 0 * (1 / 2) + 127 * witnessProtoQ θ 1 * (3 / 4) -
      witnessProtoNoisyQ θ 2 * (1 / 2)) / 256
  set sc := (128 * witnessProtoQ θ 0 + 127 * witnessProtoQ θ 1 - witnessProtoNoisyQ θ 2) / 256
  set sz0 := (128 * witnessProtoQ θ 0 * witnessProtoZ0 θ 0 0 + 127 * witnessProtoQ θ 1 * witnessProtoZ0 θ 0 1 -
      witnessProtoNoisyQ θ 2 * witnessProtoZ0 θ 0 0) / 256
  set sz1 := (128 * witnessProtoQ θ 0 * witnessProtoZ0 θ 1 0 + 127 * witnessProtoQ θ 1 * witnessProtoZ0 θ 1 1 -
      witnessProtoNoisyQ θ 2 * witnessProtoZ0 θ 1 0) / 256
  change (0 : ℝ) ≤ sx ∧ sx ≤ 232 / 1000 at hsW0
  change (0 : ℝ) ≤ sc ∧ sc ≤ 373 / 1000 at hsPool
  change (0 : ℝ) ≤ sz0 ∧ sz0 ≤ 275 / 1000 at hsz0
  change (0 : ℝ) ≤ sz1 ∧ sz1 ≤ 275 / 1000 at hsz1
  let Lk : Fin 10 → VanillaParamSpace witnessSetting.model →ₗ[ℝ] ℝ := fun k' =>
    { toFun := fun v => v (witnessConeIdx k'), map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  have hcoord_pool : ∀ k' : Fin 10, -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
        Lk k' (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ))) =
      if k'.val = 0 then witnessReadoutDiff θ 0 * sx
      else if k'.val = 1 then witnessReadoutDiff θ 1 * sx
      else if k'.val = 2 then witnessReadoutDiff θ 0 * sc
      else if k'.val = 3 then witnessReadoutDiff θ 1 * sc
      else if k'.val = 4 then sz0
      else if k'.val = 5 then sz1
      else if k'.val = 6 then -sz0
      else if k'.val = 7 then -sz1
      else if k'.val = 8 then sc else -sc := fun k' => by
    have hLk_eval : ∀ (m : Fin 10) (x : ℝ), Lk m (witnessLinearMarginGrad θ x) =
        if m.val = 0 then witnessReadoutDiff θ 0 * x
        else if m.val = 1 then witnessReadoutDiff θ 1 * x
        else if m.val = 2 then witnessReadoutDiff θ 0
        else if m.val = 3 then witnessReadoutDiff θ 1
        else if m.val = 4 then (θ 0).W 0 0 * x + (θ 0).b 0
        else if m.val = 5 then (θ 0).W 1 0 * x + (θ 0).b 1
        else if m.val = 6 then -((θ 0).W 0 0 * x + (θ 0).b 0)
        else if m.val = 7 then -((θ 0).W 1 0 * x + (θ 0).b 1)
        else if m.val = 8 then 1 else -1 := fun m _ => by
      fin_cases m <;> rfl
    rw [witness_pool_linear_eq hb (Lk k'), hLk_eval k' (1 / 2), hLk_eval k' (3 / 4)]
    have hp0 : ∀ j : Fin 2, (θ 0).W j 0 * (1 / 2 : ℝ) + (θ 0).b j = witnessProtoZ0 θ j 0 := fun _ => rfl
    have hp1 : ∀ j : Fin 2, (θ 0).W j 0 * (3 / 4 : ℝ) + (θ 0).b j = witnessProtoZ0 θ j 1 := fun _ => rfl
    dsimp only [sx, sc, sz0, sz1]
    fin_cases k' <;> simp only [hp0, hp1] <;> norm_num <;> ring
  have hinner_eq : -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
        inner ℝ (witnessConeVec r) (vanillaEuclidSampleCEGrad witnessSetting u (vanillaParamsToEuclid θ))) =
      ((if r.val % 2 = 0 then (1 : ℝ) else -1) / witnessConeGradCap ⟨r.val / 2, by omega⟩) *
        -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
          Lk ⟨r.val / 2, by omega⟩ (vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ))) := by
    have hLk_coe : ∀ k' v, Lk k' v = v (witnessConeIdx k') := fun _ _ => rfl
    dsimp [witnessConeVec, vanillaEuclidSampleCEGrad]
    simp_rw [hθ_rt, hLk_coe, real_inner_smul_left, real_inner_comm _ (EuclideanSpace.single _ _),
      witness_inner_single_right, ← Finset.mul_sum]; ring
  rw [hinner_eq, hcoord_pool ⟨r.val / 2, by omega⟩]
  clear hq hz0 hz1 hq0_nn hq1_nn hq2_nn hsz_bd hcoord_pool hinner_eq Lk
  fin_cases r <;> dsimp [witnessConeDrift, witnessConeGradCap] <;> norm_num <;>
    [nlinarith [hsW0.1, hd0.1]; nlinarith [hsW0.2, hd0.2]; nlinarith [hsW0.1, hd1.1]; nlinarith [hsW0.2, hd1.2];
     nlinarith [hsPool.1, hd0.1]; nlinarith [hsPool.2, hd0.2]; nlinarith [hsPool.1, hd1.1]; nlinarith [hsPool.2, hd1.2];
     linarith [hsz0.1]; linarith [hsz0.2]; linarith [hsz1.1]; linarith [hsz1.2]; linarith [hsz0.2]; linarith [hsz0.1];
     linarith [hsz1.2]; linarith [hsz1.1]; linarith [hsPool.1]; linarith [hsPool.2]; linarith [hsPool.2]; linarith [hsPool.1]]

lemma witness_hcone_affine_lb : ∀ (r : Fin 20) (θ : VanillaParams witnessSetting.model),
      nonvacuousWitnessArch.InAllCorridors θ →
      ∃ (X : Fin witnessSetting.data.n_samples → ℝ) (c_curv : ℝ),
        (∀ u : Fin witnessSetting.data.n_samples, |X u| ≤ witnessSetting.opt.η * 1) ∧
        -(witnessSetting.opt.η * witnessConeDrift r) ≤
          ((witnessSetting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witnessSetting.data.n_samples, X u) - c_curv ∧
        ∀ B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples,
          ((witnessSetting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witnessSetting.opt.batchSize, X (B i)) - c_curv ≤
            witnessConeCoord r (vanillaCESGDStep witnessSetting B θ) - witnessConeCoord r θ :=
  linear_cone_hcone_affine_lb_of_eq nonvacuousWitnessArch witnessConeCoord witnessConeVec (fun _ _ => rfl)
    (by dsimp [witnessSetting, witnessOpt]; norm_num)
    (fun r θ u hcorr => witness_sampleCEGrad_cone_abs_le (witness_boxBounds_of_inBoxCone (hcorr 0).2.2) u r)
    fun r θ hcorr => witness_cone_pool_drift_bound r θ (witness_boxBounds_of_inBoxCone (hcorr 0).2.2)

lemma witness_hcone_init : ∀ r : Fin 20, witnessConeThresh r + witnessConeDelta r ≤ witnessConeCoord r witnessTheta0 := by
  intro r
  have heps : 0 ≤ witnessSeedEps ∧ witnessSeedEps ≤ 1 / 10000 := by dsimp [witnessSeedEps]; constructor <;> norm_num
  dsimp [witnessConeCoord, witnessConeVec, witnessConeThresh]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
  fin_cases r <;> dsimp [witnessConeDelta, witnessConeDrift, witnessConeGradCap, witnessBoxBounds,
      witnessConeIdx, vanillaParamsToEuclid, witnessTheta0] <;> norm_num <;> linarith [heps.1, heps.2]

end
end
end Paper.CoherentFitting
