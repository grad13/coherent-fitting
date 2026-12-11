module

public import Paper.Witnesses.TwoClassReLU.Validate.Corridor.StageArchitecture
public import Paper.Witnesses.Common.TwoLayer.BackpropIdentities
public import Paper.Witnesses.Common.Smoothness.LogitDerivatives
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Validate.Corridor.BackpropUnpacking — Corridor Forward/Backprop & Smoothness

Unpacks `witnessInBoxCone` into `WitnessBoxBounds`, reduces `Fin 256` sums to 3 prototypes via
`ClusterPoolSums`, proves closed-form `.relu` forward logits, `stageMarginObs`, `m_noisy_of`,
`vanillaSampleCEGrad`, `corridorStageMarginGrad`, `corridorSubsetMarginGrad`, and 1-step segment
positivity / kink-avoidance (`witness_hseg_smooth`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Box-Cone Coordinate Unpacking & Derived Margin Bounds -/

/-- Explicit 10-coordinate box intervals unpacked from `witnessInBoxCone`. -/
structure WitnessBoxBounds (θ : VanillaParams witnessSetting.model) : Prop where
  hW0 : ∀ j : Fin 2, 47 / 200 ≤ (θ 0).W j 0 ∧ (θ 0).W j 0 ≤ 41 / 100
  hb0 : ∀ j : Fin 2, 23 / 100 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 12 / 25
  hW1_0 : ∀ j : Fin 2, 9 / 25 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 27 / 50
  hW1_1 : ∀ j : Fin 2, -27 / 50 ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ -9 / 25
  hb1_0 : -9 / 500 ≤ (θ 1).b 0 ∧ (θ 1).b 0 ≤ 23 / 100
  hb1_1 : -23 / 100 ≤ (θ 1).b 1 ∧ (θ 1).b 1 ≤ 9 / 500

private lemma witness_inBoxCone_coord (θ : VanillaParams witnessSetting.model)
    (hcone : witnessInBoxCone θ) (k : Fin 10) :
    (witnessBoxBounds k).1 ≤ vanillaParamsToEuclid θ (witnessConeIdx k) ∧
      vanillaParamsToEuclid θ (witnessConeIdx k) ≤ (witnessBoxBounds k).2 := by
  have hcap_pos : 0 < witnessConeGradCap k := by fin_cases k <;> dsimp [witnessConeGradCap] <;> norm_num
  have hlo := hcone ⟨2 * k.val, by omega⟩; have hhi := hcone ⟨2 * k.val + 1, by omega⟩
  dsimp [witnessConeCoord, witnessConeVec, witnessConeThresh] at hlo hhi
  rw [show (⟨(2 * k.val) / 2, by omega⟩ : Fin 10) = k from Fin.ext (by simp),
    show (2 * k.val) % 2 = 0 by omega] at hlo
  rw [show (⟨(2 * k.val + 1) / 2, by omega⟩ : Fin 10) = k from Fin.ext (by simp; omega),
    show (2 * k.val + 1) % 2 = 1 by omega] at hhi
  simp only [one_ne_zero, ↓reduceIte] at hlo hhi
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right,
    one_div, inv_mul_eq_div, div_le_div_iff_of_pos_right hcap_pos] at hlo
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right,
    show (-1 / witnessConeGradCap k) * vanillaParamsToEuclid θ (witnessConeIdx k) =
      -(vanillaParamsToEuclid θ (witnessConeIdx k)) / witnessConeGradCap k by ring,
    div_le_div_iff_of_pos_right hcap_pos] at hhi
  exact ⟨hlo, by linarith⟩

lemma witness_boxBounds_of_inBoxCone {θ : VanillaParams witnessSetting.model}
    (hcone : witnessInBoxCone θ) : WitnessBoxBounds θ := by
  have hc := witness_inBoxCone_coord θ hcone
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, hc 8, hc 9⟩ <;>
    fin_cases j <;> [exact hc 0; exact hc 1; exact hc 2; exact hc 3;
      exact hc 4; exact hc 5; exact hc 6; exact hc 7]

lemma witness_box_readoutDiff {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ)
    (j : Fin 2) : 18 / 25 ≤ witnessReadoutDiff θ j ∧ witnessReadoutDiff θ j ≤ 27 / 25 := by
  have h0 := hb.hW1_0 j; have h1 := hb.hW1_1 j; dsimp [witnessReadoutDiff]; constructor <;> linarith

lemma witness_box_protoZ0 {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ)
    (j : Fin 2) :
    (139 / 400 ≤ witnessProtoZ0 θ j 0 ∧ witnessProtoZ0 θ j 0 ≤ 137 / 200) ∧
    (13 / 32 ≤ witnessProtoZ0 θ j 1 ∧ witnessProtoZ0 θ j 1 ≤ 63 / 80) ∧
    witnessProtoZ0 θ j 2 = witnessProtoZ0 θ j 0 := by
  have hw := hb.hW0 j; have hb0 := hb.hb0 j; dsimp [witnessProtoZ0, witnessProtoX]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, rfl⟩

lemma witness_box_protoZ0_pos {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ)
    (j : Fin 2) (p : Fin 3) : 0 < witnessProtoZ0 θ j p := by
  have hz := witness_box_protoZ0 hb j
  fin_cases p <;> dsimp <;> [linarith [hz.1.1]; linarith [hz.2.1.1]; (rw [hz.2.2]; linarith [hz.1.1])]

lemma witness_box_protoMargin {θ : VanillaParams witnessSetting.model} (hb : WitnessBoxBounds θ) :
    (1161 / 2500 ≤ witnessProtoMargin θ 0 ∧ witnessProtoMargin θ 0 ≤ 4849 / 2500) ∧
    (549 / 1000 ≤ witnessProtoMargin θ 1 ∧ witnessProtoMargin θ 1 ≤ 2161 / 1000) ∧
    witnessProtoMargin θ 0 ≤ witnessProtoMargin θ 1 ∧
    witnessProtoMargin θ 2 = witnessProtoMargin θ 0 := by
  have hd0 := witness_box_readoutDiff hb 0; have hd1 := witness_box_readoutDiff hb 1
  have hz0 := witness_box_protoZ0 hb 0; have hz1 := witness_box_protoZ0 hb 1
  have hb10 := hb.hb1_0; have hb11 := hb.hb1_1; dsimp [witnessProtoMargin]
  refine ⟨⟨by nlinarith, by nlinarith⟩, ⟨by nlinarith, by nlinarith⟩, ?_, by rw [hz0.2.2, hz1.2.2]⟩
  have hz_le : ∀ j : Fin 2, witnessProtoZ0 θ j 0 ≤ witnessProtoZ0 θ j 1 := fun j => by
    have hw := hb.hW0 j; dsimp [witnessProtoZ0, witnessProtoX]; norm_num; linarith
  nlinarith [hz_le 0, hz_le 1]

/-! ## Section 2: Prototype Cluster Cardinalities (`Fin 256` → `Fin 3`) -/

lemma witness_proto_0_iff (u : Fin 256) : witnessProto u = 0 ↔ u.val < 128 := by
  unfold witnessProto; split_ifs with h1 <;>
    simp [h1, show (1 : Fin 3) ≠ 0 by decide, show (2 : Fin 3) ≠ 0 by decide]

lemma witness_proto_1_iff (u : Fin 256) : witnessProto u = 1 ↔ 128 ≤ u.val ∧ u.val < 255 := by
  unfold witnessProto; split_ifs <;>
    simp [show (0 : Fin 3) ≠ 1 by decide, show (2 : Fin 3) ≠ 1 by decide] <;> omega

lemma witness_proto_2_iff (u : Fin 256) : witnessProto u = 2 ↔ u.val = 255 := by
  unfold witnessProto; split_ifs <;>
    simp [show (0 : Fin 3) ≠ 2 by decide, show (1 : Fin 3) ≠ 2 by decide] <;> omega

private lemma witness_card_lt (k : ℕ) (hk : k ≤ 256) :
    (Finset.univ.filter (fun u : Fin 256 => u.val < k)).card = k := by
  calc (Finset.univ.filter (fun u : Fin 256 => u.val < k)).card
      = (Finset.univ : Finset (Fin k)).card := by
          refine Finset.card_bij (fun u hu => ⟨u.val, (Finset.mem_filter.mp hu).2⟩) ?_ ?_ ?_
          · intro _ _; exact Finset.mem_univ _
          · intro _ _ _ _ h; exact Fin.ext (by simpa [Fin.ext_iff] using h)
          · intro i _; exact ⟨⟨i.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.isLt⟩, Fin.ext rfl⟩
    _ = k := Finset.card_fin k

private lemma witness_card_mid :
    (Finset.univ.filter (fun u : Fin 256 => 128 ≤ u.val ∧ u.val < 255)).card = 127 := by
  calc (Finset.univ.filter (fun u : Fin 256 => 128 ≤ u.val ∧ u.val < 255)).card
      = (Finset.univ : Finset (Fin 127)).card := by
          refine Finset.card_bij (fun u hu => ⟨u.val - 128, by have := (Finset.mem_filter.mp hu).2; omega⟩) ?_ ?_ ?_
          · intro _ _; exact Finset.mem_univ _
          · intro u₁ hu₁ u₂ hu₂ h
            have h₁ := (Finset.mem_filter.mp hu₁).2; have h₂ := (Finset.mem_filter.mp hu₂).2
            have hv := congrArg Fin.val h; dsimp at hv; exact Fin.ext (by omega)
          · intro i _
            exact ⟨⟨128 + i.val, by have := i.isLt; omega⟩,
              Finset.mem_filter.mpr ⟨Finset.mem_univ _, by have := i.isLt; simp; omega⟩, Fin.ext (by simp)⟩
    _ = 127 := Finset.card_fin 127

private lemma witness_card_255 :
    (Finset.univ.filter (fun u : Fin 256 => u.val = 255)).card = 1 := by
  rw [show Finset.univ.filter (fun u : Fin 256 => u.val = 255) = {⟨255, by decide⟩} from by
    ext u; simp [Fin.ext_iff], Finset.card_singleton]

lemma witness_clusterCount_eq :
    clusterCount witnessProto 0 = 128 ∧ clusterCount witnessProto 1 = 127 ∧
    clusterCount witnessProto 2 = 1 := by
  dsimp [clusterCount]
  rw [Finset.filter_congr fun u _ => witness_proto_0_iff u,
    Finset.filter_congr fun u _ => witness_proto_1_iff u,
    Finset.filter_congr fun u _ => witness_proto_2_iff u]
  exact ⟨witness_card_lt 128 (by decide), witness_card_mid, witness_card_255⟩

lemma witness_cleanPool_counts :
    witnessCleanPool.card = 255 ∧ (witnessCleanPool.filter (fun u => witnessProto u = 0)).card = 128 ∧
    (witnessCleanPool.filter (fun u => witnessProto u = 1)).card = 127 ∧
    (witnessCleanPool.filter (fun u => witnessProto u = 2)).card = 0 := by
  have hclean : witnessCleanPool = Finset.univ.filter (fun u : Fin 256 => u.val < 255) := by
    ext u; simp only [witnessCleanPool, Finset.mem_filter, Finset.mem_univ, true_and,
      witness_proto_0_iff, witness_proto_1_iff]; omega
  rw [hclean,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => witnessProto u = 0) =
      Finset.univ.filter (fun u : Fin 256 => u.val < 128) from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, witness_proto_0_iff]; omega,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => witnessProto u = 1) =
      Finset.univ.filter (fun u : Fin 256 => 128 ≤ u.val ∧ u.val < 255) from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, witness_proto_1_iff]; omega,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => witnessProto u = 2) = ∅ from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, witness_proto_2_iff, Finset.notMem_empty, iff_false]; omega]
  exact ⟨witness_card_lt 255 (by decide), witness_card_lt 128 (by decide), witness_card_mid, rfl⟩

/-! ## Section 3: Closed-Form Forward, Margins & `vanillaSampleCEGrad` -/

/-- Clean-pool mean input `xbar = (128 * (1/2) + 127 * (3/4)) / 255 = 637 / 1020`. -/
def witnessXBarC : ℝ := ((128 : ℝ) * (1 / 2 : ℝ) + 127 * (3 / 4 : ℝ)) / 255

/-- Closed-form active-ReLU logit-margin gradient `∇_θ (z₀ - z₁)(x)` for scalar input `x : ℝ`. -/
def witnessLinearMarginGrad (θ : VanillaParams witnessSetting.model) (x : ℝ) :
    VanillaParamSpace witnessSetting.model :=
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if hi0 : i.val = 0 then
      match s with
      | Sum.inl (j, _) =>
          witnessReadoutDiff θ ⟨j.val, by have hi : i = 0 := Fin.ext hi0; subst hi; exact j.isLt⟩ * x
      | Sum.inr j =>
          witnessReadoutDiff θ ⟨j.val, by have hi : i = 0 := Fin.ext hi0; subst hi; exact j.isLt⟩
    else
      have hi1 : i.val = 1 := by have h := i.isLt; dsimp [witnessSetting, witnessModel] at h; omega
      have hi : i = 1 := Fin.ext hi1
      match s with
      | Sum.inl (c, j) =>
          let j' : Fin 2 := ⟨j.val, by subst hi; exact j.isLt⟩
          let z := (θ 0).W j' 0 * x + (θ 0).b j'
          if c.val = 0 then z else -z
      | Sum.inr c => if c.val = 0 then (1 : ℝ) else (-1 : ℝ)

/-- Closed-form active-ReLU clean-pool stage-margin gradient `∇_θ stageMarginObs 0 θ`. -/
abbrev witnessGradM (θ : VanillaParams witnessSetting.model) : VanillaParamSpace witnessSetting.model :=
  witnessLinearMarginGrad θ witnessXBarC

/-- Closed-form active-ReLU noisy-pool margin gradient `∇_θ m_noisy_of θ`. -/
abbrev witnessGradMNoisy (θ : VanillaParams witnessSetting.model) : VanillaParamSpace witnessSetting.model :=
  -witnessLinearMarginGrad θ (1 / 2)

/-- Signed wrong-class softmax probability `-q_p` for clean (`p = 0, 1`) and `+q_2` for noisy (`p = 2`). -/
def witnessProtoSignedQ (θ : VanillaParams witnessSetting.model) (p : Fin 3) : ℝ :=
  if p.val = 2 then witnessProtoNoisyQ θ 2 else -witnessProtoQ θ p

lemma witness_q_pos_lt_one (θ : VanillaParams witnessSetting.model) (p : Fin 3) :
    (0 < witnessProtoQ θ p ∧ witnessProtoQ θ p < 1) ∧
    (0 < witnessProtoNoisyQ θ p ∧ witnessProtoNoisyQ θ p < 1) := by
  refine ⟨⟨by unfold witnessProtoQ; positivity, ?_⟩, ⟨by unfold witnessProtoNoisyQ; positivity, ?_⟩⟩
  · unfold witnessProtoQ; rw [inv_lt_one_iff₀]; right; linarith [Real.exp_pos (witnessProtoMargin θ p)]
  · unfold witnessProtoNoisyQ; rw [inv_lt_one_iff₀]; right; linarith [Real.exp_pos (-witnessProtoMargin θ p)]

lemma witness_signedQ_abs_le_one (θ : VanillaParams witnessSetting.model) (p : Fin 3) :
    |witnessProtoSignedQ θ p| ≤ 1 := by
  have hq := witness_q_pos_lt_one θ p; dsimp [witnessProtoSignedQ]; split_ifs
  · have h2 := witness_q_pos_lt_one θ 2; rw [abs_of_pos h2.2.1]; exact h2.2.2.le
  · rw [abs_neg, abs_of_pos hq.1.1]; exact hq.1.2.le

lemma witness_proto_logits_diff_eq (θ : VanillaParams witnessSetting.model) (p : Fin 3)
    (hz : ∀ j : Fin 2, 0 < witnessProtoZ0 θ j p) :
    vanillaLogits witnessSetting.model θ (witnessProtoX p) 0 -
      vanillaLogits witnessSetting.model θ (witnessProtoX p) 1 = witnessProtoMargin θ p := by
  have ha1 : ∀ j : Fin 2,
      vanillaActivations witnessSetting.model θ (witnessProtoX p) 1 j = witnessProtoZ0 θ j p := fun j => by
    erw [twoLayer_activations_1 witnessSetting.model Nat.zero_lt_one θ (witnessProtoX p) j]
    have hpre : ((θ 0).W j ⬝ᵥ witnessProtoX p) + (θ 0).b j = witnessProtoZ0 θ j p := by
      dsimp [dotProduct, witnessProtoZ0]; rw [Fin.sum_univ_one]
    rw [hpre]; exact max_eq_left (hz j).le
  rw [twoLayer_activations_2, twoLayer_activations_2]
  dsimp [dotProduct, witnessProtoMargin, witnessReadoutDiff]
  rw [Fin.sum_univ_two, Fin.sum_univ_two, ha1 0, ha1 1]; ring

lemma witness_stageMarginObs_eq (θ : VanillaParams witnessSetting.model)
    (hz : ∀ (j : Fin 2) (p : Fin 3), 0 < witnessProtoZ0 θ j p) :
    nonvacuousWitnessArch.stageMarginObs 0 θ =
      ((128 : ℝ) * witnessProtoMargin θ 0 + 127 * witnessProtoMargin θ 1) / 255 := by
  dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of]
  have hpert : ∀ u : Fin 256, symmetricSplitCoarsePerturb witnessSetting.model.activation (nonvacuousWitnessArch.w_bar 0)
        (nonvacuousWitnessArch.u_coarse 0) (nonvacuousWitnessArch.v₀ 0) (nonvacuousWitnessArch.Δv 0)
        (nonvacuousWitnessArch.Δw_of 0 θ) (vanillaDatasetInputEuclid witnessSetting u) = 0 :=
    fun _ => by dsimp [symmetricSplitCoarsePerturb, nonvacuousWitnessArch]; exact inner_zero_left _
  rw [Finset.sum_eq_zero fun u _ => hpert u, zero_div, add_zero]
  change vanillaSubsetMargin witnessSetting witnessCleanPool 0 1 θ = _
  rw [vanillaSubsetMargin_comp_proto witnessSetting witnessCleanPool witnessProto witnessProtoX (fun _ _ => rfl) 0 1 θ]
  have hc := witness_cleanPool_counts
  rw [hc.1, Fin.sum_univ_three, hc.2.1, hc.2.2.1, hc.2.2.2, witness_proto_logits_diff_eq θ 0 (fun j => hz j 0), witness_proto_logits_diff_eq θ 1 (fun j => hz j 1)]
  norm_num

lemma witness_m_noisy_eq (θ : VanillaParams witnessSetting.model)
    (hz : ∀ j : Fin 2, 0 < witnessProtoZ0 θ j 2) :
    nonvacuousWitnessArch.m_noisy_of θ = -witnessProtoMargin θ 0 := by
  dsimp [VanillaStageArchitecture.m_noisy_of, nonvacuousWitnessArch, vanillaSubsetMargin, witnessNoisyPool]
  rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, div_one]
  have hp255 : witnessProto ⟨255, by decide⟩ = 2 := by rw [witness_proto_2_iff]
  change vanillaLogits witnessSetting.model θ (witnessProtoX (witnessProto ⟨255, by decide⟩)) 1 -
    vanillaLogits witnessSetting.model θ (witnessProtoX (witnessProto ⟨255, by decide⟩)) 0 = _
  rw [hp255]
  have hdiff := witness_proto_logits_diff_eq θ 2 hz
  have hm2 : witnessProtoMargin θ 2 = witnessProtoMargin θ 0 := rfl
  linarith

lemma witness_ceLogitGrad_eq (θ : VanillaParams witnessSetting.model) (p : Fin 3)
    (hz : ∀ j : Fin 2, 0 < witnessProtoZ0 θ j p) :
    vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessProtoX p)) (witnessProtoY p) =
      fun c => if c = 0 then witnessProtoSignedQ θ p else -witnessProtoSignedQ θ p := by
  set z := vanillaLogits witnessSetting.model θ (witnessProtoX p)
  have hdiff : z 0 - z 1 = witnessProtoMargin θ p := witness_proto_logits_diff_eq θ p hz
  have hsum_eq : ∑ k : Fin 2, Real.exp (z k) = Real.exp (z 0) + Real.exp (z 1) := Fin.sum_univ_two _
  funext c
  dsimp [vanillaCELogitGrad, vanillaSoftmax, witnessProtoY, witnessProtoSignedQ, witnessProtoQ, witnessProtoNoisyQ]
  rw [hsum_eq]
  by_cases hp2 : p.val = 2
  · have hp_eq : p = 2 := Fin.ext hp2; have h1 : z 1 = -witnessProtoMargin θ 2 + z 0 := by rw [← hp_eq]; linarith
    simp only [hp2, ↓reduceIte]
    rcases witness_fin2_cases c with rfl | rfl <;>
      · simp only [Fin.reduceEq, ↓reduceIte, sub_zero]; rw [h1, Real.exp_add]
        have he0 : Real.exp (z 0) ≠ 0 := Real.exp_ne_zero _; have hp1 : 1 + Real.exp (-witnessProtoMargin θ 2) ≠ 0 := by positivity
        have hden' : Real.exp (z 0) + Real.exp (-witnessProtoMargin θ 2) * Real.exp (z 0) ≠ 0 := by positivity
        field_simp [he0, hp1, hden']; try ring
  · have h0 : z 0 = witnessProtoMargin θ p + z 1 := by linarith
    simp only [hp2, ↓reduceIte]
    rcases witness_fin2_cases c with rfl | rfl <;>
      · simp only [↓reduceIte, Fin.reduceEq, sub_zero]; rw [h0, Real.exp_add]
        have he1 : Real.exp (z 1) ≠ 0 := Real.exp_ne_zero _; have hp1 : 1 + Real.exp (witnessProtoMargin θ p) ≠ 0 := by positivity
        have hden' : Real.exp (witnessProtoMargin θ p) * Real.exp (z 1) + Real.exp (z 1) ≠ 0 := by positivity
        field_simp [he1, hp1, hden']; ring

private lemma witness_backpropGrad_anti (θ : VanillaParams witnessSetting.model) (p : Fin 3)
    (hz : ∀ j : Fin 2, 0 < witnessProtoZ0 θ j p) (a : ℝ) :
    vanillaParamsToEuclid (vanillaBackpropGrad witnessSetting.model θ (witnessProtoX p)
      (fun c => if c = 0 then a else -a)) = a • witnessLinearMarginGrad θ (witnessProtoX p 0) := by
  have hpre : ∀ j, vanillaPreactivations witnessSetting.model θ (witnessProtoX p) 0 j = witnessProtoZ0 θ j p := fun j => by
    dsimp [vanillaPreactivations, dotProduct, witnessProtoZ0]; rw [Fin.sum_univ_one]; rfl
  have ha1 : ∀ j, vanillaActivations witnessSetting.model θ (witnessProtoX p) 1 j = witnessProtoZ0 θ j p := fun j => by
    erw [twoLayer_activations_1 witnessSetting.model Nat.zero_lt_one θ (witnessProtoX p) j]
    have hdot : ((θ 0).W j ⬝ᵥ witnessProtoX p) + (θ 0).b j = witnessProtoZ0 θ j p := by
      dsimp [dotProduct, witnessProtoZ0]; rw [Fin.sum_univ_one]
    rw [hdot]; exact max_eq_left (hz j).le
  have hδ1 : ∀ c, vanillaBackpropSensitivities witnessSetting.model θ (witnessProtoX p)
      (fun c => if c = 0 then a else -a) 1 c = if c = 0 then a else -a := fun c =>
    twoLayer_backprop_1 witnessSetting.model θ (witnessProtoX p) _ c
  have hδ0 : ∀ j, vanillaBackpropSensitivities witnessSetting.model θ (witnessProtoX p)
      (fun c => if c = 0 then a else -a) 0 j = a * witnessReadoutDiff θ j := fun j => by
    erw [twoLayer_backprop_0 witnessSetting.model Nat.zero_lt_one θ (witnessProtoX p) _ j, hpre j]
    have hderiv : witnessSetting.model.activation.deriv (witnessProtoZ0 θ j p) = 1 := by
      dsimp [VanillaActivation.deriv, witnessSetting, witnessModel]; simp [hz j]
    rw [hderiv, one_mul]; dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    erw [Fin.sum_univ_two, hδ1 0, hδ1 1]; dsimp [witnessReadoutDiff]; ring
  ext ⟨i, s⟩
  have hi_lt := i.isLt; dsimp [witnessSetting, witnessModel] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
    · obtain rfl : k = 0 := Fin.ext (by have hk := k.isLt; change k.val < witnessSetting.model.widths 0 at hk; dsimp [witnessSetting, witnessModel] at hk; change k.val = 0; omega)
      change vanillaBackpropSensitivities _ _ _ _ 0 j * vanillaActivations _ _ _ 0 0 = _
      rw [hδ0 j, twoLayer_activations_0, PiLp.smul_apply, smul_eq_mul]
      dsimp [witnessLinearMarginGrad]; ring
    · change vanillaBackpropSensitivities _ _ _ _ 0 j = _
      rw [hδ0 j, PiLp.smul_apply, smul_eq_mul]; dsimp [witnessLinearMarginGrad]
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · erw [PiLp.smul_apply, smul_eq_mul]
      change vanillaBackpropSensitivities _ _ _ _ 1 c * vanillaActivations _ _ _ 1 j = _
      rw [hδ1 c, ha1 j]; dsimp [witnessLinearMarginGrad, witnessProtoZ0]
      rcases witness_fin2_cases c with rfl | rfl <;> simp; ring
    · have h_lhs : (vanillaParamsToEuclid (vanillaBackpropGrad witnessSetting.model θ (witnessProtoX p)
            (fun c => if c = 0 then a else -a))) ⟨1, Sum.inr c⟩ =
          vanillaBackpropSensitivities witnessSetting.model θ (witnessProtoX p)
            (fun c => if c = 0 then a else -a) 1 c := rfl
      rw [h_lhs, hδ1 c, PiLp.smul_apply, smul_eq_mul]
      dsimp [witnessLinearMarginGrad]
      rcases witness_fin2_cases c with rfl | rfl <;> simp

lemma witness_sampleCEGrad_eq_smul_protoGrad (θ : VanillaParams witnessSetting.model) (u : Fin 256)
    (hz : ∀ j : Fin 2, 0 < witnessZ0 θ j u) :
    vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ) =
      witnessProtoSignedQ θ (witnessProto u) •
        witnessLinearMarginGrad θ (witnessProtoX (witnessProto u) 0) := by
  dsimp [vanillaSampleCEGrad]
  change vanillaParamsToEuclid (vanillaBackpropGrad witnessSetting.model θ (witnessProtoX (witnessProto u))
    (vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessProtoX (witnessProto u)))
      (witnessProtoY (witnessProto u)))) = _
  rw [witness_ceLogitGrad_eq θ (witnessProto u) hz]
  exact witness_backpropGrad_anti θ (witnessProto u) hz _

/-! ## Section 4: Closed-Form Margin Gradients & 1-Step Segment Smoothness (`hseg_smooth`) -/

lemma witness_corridorLogitGrad_diff_eq (θ : VanillaParams witnessSetting.model) (p : Fin 3)
    (hz : ∀ j : Fin 2, 0 < witnessProtoZ0 θ j p) :
    corridorLogitGrad witnessSetting.model θ (witnessProtoX p) 0 -
      corridorLogitGrad witnessSetting.model θ (witnessProtoX p) 1 =
      witnessLinearMarginGrad θ (witnessProtoX p 0) := by
  have heq := witness_backpropGrad_anti θ p hz 1
  rw [one_smul] at heq
  rw [← heq]
  have hδ1 : ∀ (δ : Fin 2 → ℝ) (c : Fin 2),
      vanillaBackpropSensitivities witnessSetting.model θ (witnessProtoX p) δ 1 c = δ c := fun δ c =>
    twoLayer_backprop_1 witnessSetting.model θ (witnessProtoX p) δ c
  have hδ0 : ∀ (δ : Fin 2 → ℝ) (j : Fin 2),
      vanillaBackpropSensitivities witnessSetting.model θ (witnessProtoX p) δ 0 j =
        (θ 1).W 0 j * δ 0 + (θ 1).W 1 j * δ 1 := fun δ j => by
    erw [twoLayer_backprop_0 witnessSetting.model Nat.zero_lt_one θ (witnessProtoX p) δ j]
    have hpre : vanillaPreactivations witnessSetting.model θ (witnessProtoX p) 0 j = witnessProtoZ0 θ j p := by
      dsimp [vanillaPreactivations, dotProduct, witnessProtoZ0]; rw [Fin.sum_univ_one]; rfl
    have hderiv : witnessSetting.model.activation.deriv (witnessProtoZ0 θ j p) = 1 := by
      dsimp [VanillaActivation.deriv, witnessSetting, witnessModel]; simp [hz j]
    erw [hpre, hderiv, one_mul]; dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    erw [Fin.sum_univ_two, hδ1 δ 0, hδ1 δ 1]
  ext ⟨i, s⟩
  have hi_lt := i.isLt; dsimp [witnessSetting, witnessModel] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
    · change vanillaBackpropSensitivities _ _ _ (Pi.single 0 1) 0 j * vanillaActivations _ _ _ 0 k -
          vanillaBackpropSensitivities _ _ _ (Pi.single 1 1) 0 j * vanillaActivations _ _ _ 0 k =
        vanillaBackpropSensitivities _ _ _ _ 0 j * vanillaActivations _ _ _ 0 k
      rw [hδ0, hδ0, hδ0]; simp; ring
    · change vanillaBackpropSensitivities _ _ _ (Pi.single 0 1) 0 j -
          vanillaBackpropSensitivities _ _ _ (Pi.single 1 1) 0 j =
        vanillaBackpropSensitivities _ _ _ _ 0 j
      rw [hδ0, hδ0, hδ0]; simp; ring
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · change vanillaBackpropSensitivities _ _ _ (Pi.single 0 1) 1 c * vanillaActivations _ _ _ 1 j -
          vanillaBackpropSensitivities _ _ _ (Pi.single 1 1) 1 c * vanillaActivations _ _ _ 1 j =
        vanillaBackpropSensitivities _ _ _ _ 1 c * vanillaActivations _ _ _ 1 j
      rw [hδ1, hδ1, hδ1]; rcases witness_fin2_cases c with rfl | rfl <;> simp
    · have h_lhs : ∀ δ : Fin 2 → ℝ,
          (vanillaParamsToEuclid (vanillaBackpropGrad witnessSetting.model θ (witnessProtoX p) δ)) ⟨1, Sum.inr c⟩ =
            vanillaBackpropSensitivities witnessSetting.model θ (witnessProtoX p) δ 1 c := fun _ => rfl
      unfold corridorLogitGrad
      rw [PiLp.sub_apply, h_lhs, h_lhs, h_lhs, hδ1, hδ1, hδ1]
      rcases witness_fin2_cases c with rfl | rfl <;> simp

lemma witness_corridorStageMarginGrad_eq (θ : VanillaParams witnessSetting.model)
    (hz : ∀ (j : Fin 2) (p : Fin 3), 0 < witnessProtoZ0 θ j p) :
    corridorStageMarginGrad nonvacuousWitnessArch 0 θ = witnessGradM θ := by
  have hpert0 : ∀ u : Fin 256, corridorCoarsePerturbGradW witnessSetting.model.activation (nonvacuousWitnessArch.w_bar 0)
        (nonvacuousWitnessArch.u_coarse 0) (nonvacuousWitnessArch.v₀ 0) (nonvacuousWitnessArch.Δv 0)
        (nonvacuousWitnessArch.Δw_of 0 θ) (vanillaDatasetInputEuclid witnessSetting u) = 0 := fun _ => by
    dsimp [corridorCoarsePerturbGradW, nonvacuousWitnessArch]; simp only [inner_zero_left, zero_mul, sub_self, zero_smul]
  dsimp [corridorStageMarginGrad]; simp only [hpert0, PiLp.zero_apply, zero_smul, Finset.sum_const_zero, smul_zero, add_zero]
  change corridorSubsetMarginGrad witnessSetting witnessCleanPool 0 1 θ = witnessGradM θ; dsimp [corridorSubsetMarginGrad]
  rw [Finset.sum_congr rfl (fun u _ => witness_corridorLogitGrad_diff_eq θ (witnessProto u) (fun j => hz j (witnessProto u))),
    sum_comp_proto_on witnessCleanPool witnessProto (fun p => witnessLinearMarginGrad θ (witnessProtoX p 0))]
  have hc := witness_cleanPool_counts
  rw [hc.1, Fin.sum_univ_three, hc.2.1, hc.2.2.1, hc.2.2.2]
  simp_rw [← Nat.cast_smul_eq_nsmul ℝ]
  ext ⟨i, s⟩
  simp only [PiLp.smul_apply, PiLp.add_apply, smul_eq_mul, Nat.cast_zero, zero_mul, add_zero]
  have hi_lt := i.isLt; dsimp [witnessSetting, witnessModel] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
    · obtain rfl : k = 0 := Fin.ext (by have hk := k.isLt; change k.val < witnessSetting.model.widths 0 at hk; dsimp [witnessSetting, witnessModel] at hk; change k.val = 0; omega)
      dsimp [witnessGradM, witnessLinearMarginGrad, witnessXBarC, witnessProtoX]; norm_num; ring
    · dsimp [witnessGradM, witnessLinearMarginGrad]; norm_num; ring
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · dsimp [witnessGradM, witnessLinearMarginGrad, witnessXBarC, witnessProtoX]
      rcases witness_fin2_cases c with rfl | rfl <;> norm_num <;> ring
    · dsimp [witnessGradM, witnessLinearMarginGrad]; rcases witness_fin2_cases c with rfl | rfl <;> norm_num

lemma witness_corridorSubsetMarginGrad_noisy_eq (θ : VanillaParams witnessSetting.model)
    (hz : ∀ j : Fin 2, 0 < witnessProtoZ0 θ j 2) :
    corridorSubsetMarginGrad witnessSetting witnessNoisyPool 1 0 θ = witnessGradMNoisy θ := by
  dsimp [corridorSubsetMarginGrad, witnessNoisyPool]
  rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, inv_one, one_smul]
  have hp255 : witnessProto ⟨255, by decide⟩ = 2 := by rw [witness_proto_2_iff]
  change corridorLogitGrad witnessSetting.model θ (witnessProtoX (witnessProto ⟨255, by decide⟩)) 1 -
      corridorLogitGrad witnessSetting.model θ (witnessProtoX (witnessProto ⟨255, by decide⟩)) 0 = _
  rw [hp255, ← neg_sub, witness_corridorLogitGrad_diff_eq θ 2 hz]
  rfl

lemma witness_seg_coords {θ : VanillaParams witnessSetting.model}
    (hcorr : nonvacuousWitnessArch.StageCorridor 0 θ)
    (B : Fin 64 → Fin 256) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    let θt := stepSegmentPoint witnessSetting θ B t
    (∀ j : Fin 2, 23 / 100 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 42 / 100) ∧
    (∀ j : Fin 2, 22 / 100 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 49 / 100) ∧
    (∀ j : Fin 2, 17 / 25 ≤ witnessReadoutDiff θt j ∧ witnessReadoutDiff θt j ≤ 11 / 10) ∧
    (∀ (j : Fin 2) (p : Fin 3), 3 / 10 ≤ witnessProtoZ0 θt j p) := by
  intro θt
  have hb := witness_boxBounds_of_inBoxCone hcorr.2.2
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have havg : ∀ {idx : VanillaParamIdx witnessSetting.model} {C : ℝ},
      (∀ u : Fin 256, |vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting u θ) idx| ≤ C) →
      |vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) idx| ≤ C := fun {idx C} hf => by
    have hmb : vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) idx =
        (64 : ℝ)⁻¹ * ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ) idx := by
      unfold vanillaEuclidMiniBatchCEGrad vanillaMiniBatchCEGrad
      rw [hθ_rt]; cases idx with | mk i s => cases s <;> rfl
    rw [hmb, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 64⁻¹)]
    calc (64 : ℝ)⁻¹ * |∑ m, vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ) idx|
        ≤ (64 : ℝ)⁻¹ * ∑ m, |vanillaParamsToEuclid (vanillaSampleCEGrad witnessSetting (B m) θ) idx| :=
          mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
      _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
      _ = C := by simp
  have hgW0 : ∀ j : Fin 2, |vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩| ≤ 81 / 100 := fun j =>
    havg (C := 81 / 100) fun u => by
      rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun k => witness_box_protoZ0_pos hb k (witnessProto u)), PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |witnessProtoSignedQ θ (witnessProto u)| * |witnessReadoutDiff θ j * witnessProtoX (witnessProto u) 0| ≤ _
      rw [abs_mul]
      have hx : |witnessProtoX (witnessProto u) 0| ≤ 3 / 4 := by dsimp [witnessProtoX]; split_ifs <;> rw [abs_le] <;> constructor <;> norm_num
      have hd := witness_box_readoutDiff hb j
      have hd_abs : |witnessReadoutDiff θ j| ≤ 27 / 25 := abs_le.mpr ⟨by linarith, by linarith⟩
      calc |witnessProtoSignedQ θ (witnessProto u)| * (|witnessReadoutDiff θ j| * |witnessProtoX (witnessProto u) 0|)
          ≤ 1 * ((27 / 25) * (3 / 4)) := mul_le_mul (witness_signedQ_abs_le_one _ _) (mul_le_mul hd_abs hx (abs_nonneg _) (by norm_num)) (by positivity) zero_le_one
        _ = 81 / 100 := by norm_num
  have hgb0 : ∀ j : Fin 2, |vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩| ≤ 27 / 25 := fun j =>
    havg (C := 27 / 25) fun u => by
      rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun k => witness_box_protoZ0_pos hb k (witnessProto u)), PiLp.smul_apply, smul_eq_mul, abs_mul]
      have hd := witness_box_readoutDiff hb j
      have hd_abs : |witnessLinearMarginGrad θ (witnessProtoX (witnessProto u) 0) ⟨0, Sum.inr j⟩| ≤ 27 / 25 := by
        dsimp [witnessLinearMarginGrad]; rw [abs_le]; constructor <;> linarith
      calc |witnessProtoSignedQ θ (witnessProto u)| * |witnessLinearMarginGrad θ (witnessProtoX (witnessProto u) 0) ⟨0, Sum.inr j⟩|
          ≤ 1 * (27 / 25) := mul_le_mul (witness_signedQ_abs_le_one _ _) hd_abs (abs_nonneg _) zero_le_one
        _ = 27 / 25 := by norm_num
  have hgW1 : ∀ c j : Fin 2, |vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩| ≤ 63 / 80 := fun c j =>
    havg (C := 63 / 80) fun u => by
      rw [witness_sampleCEGrad_eq_smul_protoGrad θ u (fun k => witness_box_protoZ0_pos hb k (witnessProto u)), PiLp.smul_apply, smul_eq_mul, abs_mul]
      have hz0 := witness_box_protoZ0 hb j
      have hz_abs : |witnessProtoZ0 θ j (witnessProto u)| ≤ 63 / 80 := by
        generalize witnessProto u = p; fin_cases p <;> dsimp <;> rw [abs_le] <;> constructor <;>
          linarith [hz0.1.1, hz0.1.2, hz0.2.1.1, hz0.2.1.2, hz0.2.2]
      have hlin : |witnessLinearMarginGrad θ (witnessProtoX (witnessProto u) 0) ⟨1, Sum.inl (c, j)⟩| ≤ 63 / 80 := by
        dsimp [witnessLinearMarginGrad, witnessProtoZ0]; split_ifs <;> [exact hz_abs; rwa [abs_neg]]
      calc |witnessProtoSignedQ θ (witnessProto u)| * |witnessLinearMarginGrad θ (witnessProtoX (witnessProto u) 0) ⟨1, Sum.inl (c, j)⟩|
          ≤ 1 * (63 / 80) := mul_le_mul (witness_signedQ_abs_le_one _ _) hlin (abs_nonneg _) zero_le_one
        _ = 63 / 80 := by norm_num
  have hstep : ∀ (x₀ g G : ℝ), |g| ≤ G →
      x₀ - (1 / 200 : ℝ) * G ≤ x₀ - t * (1 / 200 : ℝ) * g ∧ x₀ - t * (1 / 200 : ℝ) * g ≤ x₀ + (1 / 200 : ℝ) * G :=
    fun x₀ g G hG => by have h1 := (abs_le.mp hG).1; have h2 := (abs_le.mp hG).2; constructor <;> nlinarith
  have hseg_coord : ∀ (idx : VanillaParamIdx witnessSetting.model), (vanillaParamsToEuclid θt idx) =
      vanillaParamsToEuclid θ idx - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) idx :=
    fun idx => by dsimp only [θt, stepSegmentPoint]; rw [toEuclid_ofEuclid, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  have hW0 : ∀ j : Fin 2, 23 / 100 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 42 / 100 := fun j => by
    have hs := hstep ((θ 0).W j 0) _ _ (hgW0 j)
    have hc : (θt 0).W j 0 = (θ 0).W j 0 - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩ := hseg_coord ⟨0, Sum.inl (j, 0)⟩
    rw [hc]; exact ⟨by linarith [(hb.hW0 j).1, hs.1], by linarith [(hb.hW0 j).2, hs.2]⟩
  have hb0 : ∀ j : Fin 2, 22 / 100 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 49 / 100 := fun j => by
    have hs := hstep ((θ 0).b j) _ _ (hgb0 j)
    have hc : (θt 0).b j = (θ 0).b j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ := hseg_coord ⟨0, Sum.inr j⟩
    rw [hc]; exact ⟨by linarith [(hb.hb0 j).1, hs.1], by linarith [(hb.hb0 j).2, hs.2]⟩
  have hd : ∀ j : Fin 2, 17 / 25 ≤ witnessReadoutDiff θt j ∧ witnessReadoutDiff θt j ≤ 11 / 10 := fun j => by
    have hs0 := hstep ((θ 1).W 0 j) _ _ (hgW1 0 j); have hs1 := hstep ((θ 1).W 1 j) _ _ (hgW1 1 j)
    have hc0 : (θt 1).W 0 j = (θ 1).W 0 j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (0, j)⟩ := hseg_coord ⟨1, Sum.inl (0, j)⟩
    have hc1 : (θt 1).W 1 j = (θ 1).W 1 j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (1, j)⟩ := hseg_coord ⟨1, Sum.inl (1, j)⟩
    dsimp [witnessReadoutDiff]; rw [hc0, hc1]
    exact ⟨by linarith [(hb.hW1_0 j).1, (hb.hW1_1 j).2, hs0.1, hs1.2], by linarith [(hb.hW1_0 j).2, (hb.hW1_1 j).1, hs0.2, hs1.1]⟩
  exact ⟨hW0, hb0, hd, fun j p => by dsimp [witnessProtoZ0, witnessProtoX]; split_ifs <;> linarith [(hW0 j).1, (hb0 j).1]⟩

lemma witness_hseg_smooth (s : Fin 1) (θ : VanillaParams witnessSetting.model)
    (B : Fin 64 → Fin 256) (t : ℝ)
    (hcorr : nonvacuousWitnessArch.StageCorridor s θ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    (∀ u : Fin 256, VanillaSmoothAt witnessSetting.model (stepSegmentPoint witnessSetting θ B t) (witnessX u)) ∧
    (∀ u : Fin 256, witnessSetting.model.activation = .tanh ∨
      (inner ℝ (nonvacuousWitnessArch.w_bar s + nonvacuousWitnessArch.Δw_of s (stepSegmentPoint witnessSetting θ B t))
          (vanillaDatasetInputEuclid witnessSetting u) ≠ 0 ∧
        inner ℝ (nonvacuousWitnessArch.w_bar s - nonvacuousWitnessArch.Δw_of s (stepSegmentPoint witnessSetting θ B t))
          (vanillaDatasetInputEuclid witnessSetting u) ≠ 0)) := by
  have hs0 : s = 0 := Subsingleton.elim s 0; subst hs0
  have hseg := witness_seg_coords hcorr B ht0 ht1
  refine ⟨fun u => Or.inr fun i hi j => ?_, fun u => Or.inr ?_⟩
  · obtain rfl : i = 0 := Fin.ext (by change i.val = 0; dsimp [witnessSetting, witnessModel] at hi; omega)
    have hpre : vanillaPreactivations witnessSetting.model (stepSegmentPoint witnessSetting θ B t) (witnessX u) 0 j =
        witnessProtoZ0 (stepSegmentPoint witnessSetting θ B t) j (witnessProto u) := by
      dsimp [vanillaPreactivations, dotProduct, witnessProtoZ0]; rw [Fin.sum_univ_one]; rfl
    rw [hpre]; exact ne_of_gt (by linarith [hseg.2.2.2 j (witnessProto u)])
  · have hdw : |((stepSegmentPoint witnessSetting θ B t 0).W 0 0 - (stepSegmentPoint witnessSetting θ B t 0).W 1 0) / 2| ≤ 1 / 10 := by
      rw [abs_le]; constructor <;> linarith [(hseg.1 0).1, (hseg.1 0).2, (hseg.1 1).1, (hseg.1 1).2]
    have hx_ge : (1 / 2 : ℝ) ≤ witnessX u 0 := by dsimp [witnessX, witnessProtoX]; split_ifs <;> norm_num
    have hin : ∀ sgn : ℝ,
        inner ℝ (nonvacuousWitnessArch.w_bar 0 + sgn • nonvacuousWitnessArch.Δw_of 0 (stepSegmentPoint witnessSetting θ B t))
            (vanillaDatasetInputEuclid witnessSetting u) =
          (1 + sgn * ((stepSegmentPoint witnessSetting θ B t 0).W 0 0 - (stepSegmentPoint witnessSetting θ B t 0).W 1 0) / 2) * witnessX u 0 := fun sgn => by
      erw [PiLp.inner_apply, Fin.sum_univ_one]
      dsimp [nonvacuousWitnessArch, VanillaStageArchitecture.Δw_of, vanillaFirstLayerPairHalfDiff,
        vanillaFirstLayerUnitWeight, vanillaDatasetInputEuclid, witnessSetting, witnessModel]; simp; ring
    have h1 := hin 1; have h2 := hin (-1)
    rw [one_smul, one_mul] at h1; rw [neg_one_smul, ← sub_eq_add_neg, neg_one_mul] at h2
    rw [h1, h2]; have hdw_bd := abs_le.mp hdw
    constructor <;> exact mul_ne_zero (by linarith) (by linarith)

end
end
end Paper.CoherentFitting
