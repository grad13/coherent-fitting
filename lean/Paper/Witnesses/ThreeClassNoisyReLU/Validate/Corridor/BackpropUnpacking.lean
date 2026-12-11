module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.StageArchitecture
public import Paper.Witnesses.Common.TwoLayer.BackpropIdentities
public import Paper.Witnesses.Common.Smoothness.LogitDerivatives
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.BackpropUnpacking — Corridor Forward/Backprop & Smoothness

Unpacks `witness2InBoxCone` into `Witness2BoxBounds`, reduces `Fin 256` sums to 3 prototypes via
`ClusterPoolSums`, proves closed-form 3-class `.relu` forward logits, `stageMarginObs`, `m_noisy_of`,
`vanillaSampleCEGrad`, `corridorStageMarginGrad`, `corridorSubsetMarginGrad`, and 1-step segment
positivity / kink-avoidance (`witness2_hseg_smooth`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Box-Cone Coordinate Unpacking & Derived Margin Bounds -/

/-- Explicit 13-coordinate box intervals unpacked from `witness2InBoxCone`. -/
structure Witness2BoxBounds (θ : VanillaParams witness2Setting.model) : Prop where
  hW0 : ∀ j : Fin 2, 61 / 250 ≤ (θ 0).W j 0 ∧ (θ 0).W j 0 ≤ 329 / 1000
  hb0 : ∀ j : Fin 2, 243 / 1000 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 187 / 500
  hW1_0 : ∀ j : Fin 2, 493 / 1000 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 59 / 100
  hW1_1 : ∀ j : Fin 2, -309 / 1000 ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ -123 / 500
  hW1_2 : ∀ j : Fin 2, -19 / 500 ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ 1 / 100
  hb1_0 : -3 / 250 ≤ (θ 1).b 0 ∧ (θ 1).b 0 ≤ 39 / 250
  hb1_1 : -51 / 500 ≤ (θ 1).b 1 ∧ (θ 1).b 1 ≤ 3 / 500
  hb1_2 : -533 / 500 ≤ (θ 1).b 2 ∧ (θ 1).b 2 ≤ -491 / 500

lemma witness2_boxBounds_of_inBoxCone {θ : VanillaParams witness2Setting.model} (hcone : witness2InBoxCone θ) :
    Witness2BoxBounds θ := by
  have hc := witness2_inBoxCone_coord θ hcone
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, hc 10, hc 11, hc 12⟩ <;>
    fin_cases j <;> [exact hc 0; exact hc 1; exact hc 2; exact hc 3;
      exact hc 4; exact hc 5; exact hc 6; exact hc 7; exact hc 8; exact hc 9]

lemma witness2_box_readoutDiff {θ : VanillaParams witness2Setting.model} (hb : Witness2BoxBounds θ) (j : Fin 2) :
    (739 / 1000 ≤ witness2ReadoutDiff θ 0 1 j ∧ witness2ReadoutDiff θ 0 1 j ≤ 899 / 1000) ∧
    (483 / 1000 ≤ witness2ReadoutDiff θ 0 2 j ∧ witness2ReadoutDiff θ 0 2 j ≤ 157 / 250) ∧
    (-319 / 1000 ≤ witness2ReadoutDiff θ 1 2 j ∧ witness2ReadoutDiff θ 1 2 j ≤ -26 / 125) := by
  have h0 := hb.hW1_0 j; have h1 := hb.hW1_1 j; have h2 := hb.hW1_2 j; dsimp [witness2ReadoutDiff]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

lemma witness2_box_protoZ0 {θ : VanillaParams witness2Setting.model} (hb : Witness2BoxBounds θ) (j : Fin 2) :
    (73 / 200 ≤ witness2ProtoZ0 θ j 0 ∧ witness2ProtoZ0 θ j 0 ≤ 1077 / 2000) ∧
    (213 / 500 ≤ witness2ProtoZ0 θ j 1 ∧ witness2ProtoZ0 θ j 1 ≤ 2483 / 4000) ∧
    witness2ProtoZ0 θ j 2 = witness2ProtoZ0 θ j 0 := by
  have hw := hb.hW0 j; have hb0 := hb.hb0 j; dsimp [witness2ProtoZ0, witness2ProtoX]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, rfl⟩

lemma witness2_box_protoZ0_pos {θ : VanillaParams witness2Setting.model} (hb : Witness2BoxBounds θ) (j : Fin 2) (p : Fin 3) :
    0 < witness2ProtoZ0 θ j p := by
  have hz := witness2_box_protoZ0 hb j
  fin_cases p <;> dsimp <;> [linarith [hz.1.1]; linarith [hz.2.1.1]; (rw [hz.2.2]; linarith [hz.1.1])]

lemma witness2_box_protoMargin {θ : VanillaParams witness2Setting.model} (hb : Witness2BoxBounds θ) :
    (52147 / 100000 ≤ witness2ProtoMargin θ 0 1 0 ∧ witness2ProtoMargin θ 0 1 0 ≤ 1226223 / 1000000) ∧
    (152907 / 250000 ≤ witness2ProtoMargin θ 0 1 1 ∧ witness2ProtoMargin θ 0 1 1 ≤ 2748217 / 2000000) ∧
    (132259 / 100000 ≤ witness2ProtoMargin θ 0 2 0 ∧ witness2ProtoMargin θ 0 2 0 ≤ 474589 / 250000) ∧
    (345379 / 250000 ≤ witness2ProtoMargin θ 0 2 1 ∧ witness2ProtoMargin θ 0 2 1 ≤ 1000831 / 500000) ∧
    witness2ProtoMargin θ 0 1 0 ≤ witness2ProtoMargin θ 0 1 1 ∧
    witness2ProtoMargin θ 0 1 2 = witness2ProtoMargin θ 0 1 0 ∧
    witness2ProtoMargin θ 0 2 2 = witness2ProtoMargin θ 0 2 0 := by
  have hd0 := witness2_box_readoutDiff hb 0; have hd1 := witness2_box_readoutDiff hb 1
  have hz0 := witness2_box_protoZ0 hb 0; have hz1 := witness2_box_protoZ0 hb 1
  have hb10 := hb.hb1_0; have hb11 := hb.hb1_1; have hb12 := hb.hb1_2
  have hz_le : ∀ j : Fin 2, witness2ProtoZ0 θ j 0 ≤ witness2ProtoZ0 θ j 1 := fun j => by
    have hw := hb.hW0 j; dsimp [witness2ProtoZ0, witness2ProtoX]; norm_num; linarith
  dsimp [witness2ProtoMargin]
  refine ⟨⟨by nlinarith, by nlinarith⟩, ⟨by nlinarith, by nlinarith⟩, ⟨by nlinarith, by nlinarith⟩,
    ⟨by nlinarith, by nlinarith⟩, by nlinarith [hz_le 0, hz_le 1],
    by rw [hz0.2.2, hz1.2.2], by rw [hz0.2.2, hz1.2.2]⟩

/-! ## Section 2: Prototype Cluster Cardinalities (`Fin 256` → `Fin 3`) -/

lemma witness2_proto_0_iff (u : Fin 256) : witness2Proto u = 0 ↔ u.val < 128 := by
  unfold witness2Proto; split_ifs with h1 <;> simp [h1, show (1 : Fin 3) ≠ 0 by decide, show (2 : Fin 3) ≠ 0 by decide]

lemma witness2_proto_1_iff (u : Fin 256) : witness2Proto u = 1 ↔ 128 ≤ u.val ∧ u.val < 255 := by
  unfold witness2Proto; split_ifs <;> simp [show (0 : Fin 3) ≠ 1 by decide, show (2 : Fin 3) ≠ 1 by decide] <;> omega

lemma witness2_proto_2_iff (u : Fin 256) : witness2Proto u = 2 ↔ u.val = 255 := by
  unfold witness2Proto; split_ifs <;> simp [show (0 : Fin 3) ≠ 2 by decide, show (1 : Fin 3) ≠ 2 by decide] <;> omega

private lemma witness2_card_lt (k : ℕ) (hk : k ≤ 256) :
    (Finset.univ.filter (fun u : Fin 256 => u.val < k)).card = k := by
  refine (Finset.card_bij (fun u hu => ⟨u.val, (Finset.mem_filter.mp hu).2⟩) (fun _ _ => Finset.mem_univ _)
    (fun _ _ _ _ h => Fin.ext (by simpa [Fin.ext_iff] using h))
    (fun i _ => ⟨⟨i.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.isLt⟩, Fin.ext rfl⟩)).trans
    (Finset.card_fin k)

private lemma witness2_card_mid :
    (Finset.univ.filter (fun u : Fin 256 => 128 ≤ u.val ∧ u.val < 255)).card = 127 := by
  calc (Finset.univ.filter (fun u : Fin 256 => 128 ≤ u.val ∧ u.val < 255)).card
      = (Finset.univ : Finset (Fin 127)).card := by
          refine Finset.card_bij (fun u hu => ⟨u.val - 128, by have := (Finset.mem_filter.mp hu).2; omega⟩)
            (fun _ _ => Finset.mem_univ _) (fun u₁ hu₁ u₂ hu₂ h => by
              have h₁ := (Finset.mem_filter.mp hu₁).2; have h₂ := (Finset.mem_filter.mp hu₂).2
              have hv := congrArg Fin.val h; dsimp at hv; exact Fin.ext (by omega))
            (fun i _ => ⟨⟨128 + i.val, by have := i.isLt; omega⟩,
              Finset.mem_filter.mpr ⟨Finset.mem_univ _, by have := i.isLt; simp; omega⟩, Fin.ext (by simp)⟩)
    _ = 127 := Finset.card_fin 127

private lemma witness2_card_255 : (Finset.univ.filter (fun u : Fin 256 => u.val = 255)).card = 1 := by
  rw [show Finset.univ.filter (fun u : Fin 256 => u.val = 255) = {⟨255, by decide⟩} from by ext u; simp [Fin.ext_iff],
    Finset.card_singleton]

lemma witness2_clusterCount_eq :
    clusterCount witness2Proto 0 = 128 ∧ clusterCount witness2Proto 1 = 127 ∧ clusterCount witness2Proto 2 = 1 := by
  dsimp [clusterCount]
  rw [Finset.filter_congr fun u _ => witness2_proto_0_iff u,
    Finset.filter_congr fun u _ => witness2_proto_1_iff u, Finset.filter_congr fun u _ => witness2_proto_2_iff u]
  exact ⟨witness2_card_lt 128 (by decide), witness2_card_mid, witness2_card_255⟩

lemma witness2_cleanPool_counts :
    witness2CleanPool.card = 255 ∧ (witness2CleanPool.filter (fun u => witness2Proto u = 0)).card = 128 ∧
    (witness2CleanPool.filter (fun u => witness2Proto u = 1)).card = 127 ∧
    (witness2CleanPool.filter (fun u => witness2Proto u = 2)).card = 0 := by
  have hclean : witness2CleanPool = Finset.univ.filter (fun u : Fin 256 => u.val < 255) := by
    ext u; simp only [witness2CleanPool, Finset.mem_filter, Finset.mem_univ, true_and,
      witness2_proto_0_iff, witness2_proto_1_iff]; omega
  rw [hclean,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => witness2Proto u = 0) =
      Finset.univ.filter (fun u : Fin 256 => u.val < 128) from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, witness2_proto_0_iff]; omega,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => witness2Proto u = 1) =
      Finset.univ.filter (fun u : Fin 256 => 128 ≤ u.val ∧ u.val < 255) from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, witness2_proto_1_iff]; omega,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => witness2Proto u = 2) = ∅ from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, witness2_proto_2_iff,
        Finset.notMem_empty, iff_false]; omega]
  exact ⟨witness2_card_lt 255 (by decide), witness2_card_lt 128 (by decide), witness2_card_mid, rfl⟩

/-! ## Section 3: Closed-Form 3-Class Forward, Margins, Softmax & `vanillaSampleCEGrad` -/

/-- Clean-pool mean input `xbar = (128 * (1/2) + 127 * (3/4)) / 255 = 637 / 1020`. -/
def witness2XBarC : ℝ := ((128 : ℝ) * (1 / 2 : ℝ) + 127 * (3 / 4 : ℝ)) / 255

/-- Closed-form active-ReLU 3-class linear-logit gradient `∇_θ (∑ c, α c * z_c(x))`. -/
def witness2LinearComboGrad (θ : VanillaParams witness2Setting.model) (x : ℝ)
    (α : Fin 3 → ℝ) : VanillaParamSpace witness2Setting.model :=
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if hi0 : i.val = 0 then
      have hi : i = 0 := Fin.ext hi0
      match s with
      | Sum.inl (j, _) => (∑ c : Fin 3, α c * (θ 1).W c ⟨j.val, by subst hi; exact j.isLt⟩) * x
      | Sum.inr j => ∑ c : Fin 3, α c * (θ 1).W c ⟨j.val, by subst hi; exact j.isLt⟩
    else
      have hi1 : i.val = 1 := by have h := i.isLt; dsimp [witness2Setting, witness2Model] at h; omega
      have hi : i = 1 := Fin.ext hi1
      match s with
      | Sum.inl (c, j) => α ⟨c.val, by subst hi; exact c.isLt⟩ *
          ((θ 0).W ⟨j.val, by subst hi; exact j.isLt⟩ 0 * x + (θ 0).b ⟨j.val, by subst hi; exact j.isLt⟩)
      | Sum.inr c => α ⟨c.val, by subst hi; exact c.isLt⟩

/-- Closed-form active-ReLU logit-margin gradient `∇_θ (z_{c₁} - z_{c₂})(x)` for scalar `x`. -/
def witness2LinearMarginGrad (θ : VanillaParams witness2Setting.model) (c₁ c₂ : Fin 3)
    (x : ℝ) : VanillaParamSpace witness2Setting.model :=
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if hi0 : i.val = 0 then
      have hi : i = 0 := Fin.ext hi0
      match s with
      | Sum.inl (j, _) => witness2ReadoutDiff θ c₁ c₂ ⟨j.val, by subst hi; exact j.isLt⟩ * x
      | Sum.inr j => witness2ReadoutDiff θ c₁ c₂ ⟨j.val, by subst hi; exact j.isLt⟩
    else
      have hi1 : i.val = 1 := by have h := i.isLt; dsimp [witness2Setting, witness2Model] at h; omega
      have hi : i = 1 := Fin.ext hi1
      match s with
      | Sum.inl (c, j) =>
          let c' : Fin 3 := ⟨c.val, by subst hi; exact c.isLt⟩
          let j' : Fin 2 := ⟨j.val, by subst hi; exact j.isLt⟩
          ((if c' = c₁ then (1 : ℝ) else 0) - (if c' = c₂ then (1 : ℝ) else 0)) * ((θ 0).W j' 0 * x + (θ 0).b j')
      | Sum.inr c =>
          let c' : Fin 3 := ⟨c.val, by subst hi; exact c.isLt⟩
          (if c' = c₁ then (1 : ℝ) else 0) - (if c' = c₂ then (1 : ℝ) else 0)

/-- Closed-form active-ReLU clean-pool stage-margin gradient `∇_θ stageMarginObs 0 θ`. -/
abbrev witness2GradM (θ : VanillaParams witness2Setting.model) : VanillaParamSpace witness2Setting.model :=
  witness2LinearMarginGrad θ 0 1 witness2XBarC

/-- Closed-form active-ReLU noisy-pool margin gradient `∇_θ m_noisy_of θ`. -/
abbrev witness2GradMNoisy (θ : VanillaParams witness2Setting.model) : VanillaParamSpace witness2Setting.model :=
  witness2LinearMarginGrad θ 2 0 (1 / 2)

/-- Closed-form 3-class CE output logit gradient `p_c - 1_{c = y_p}` on prototype `p`. -/
def witness2ProtoCEOutGrad (θ : VanillaParams witness2Setting.model) (p c : Fin 3) : ℝ :=
  if p.val = 2 then (if c = 2 then -witness2ProtoNoisyQ θ 2 else witness2ProtoProb θ c 2)
  else (if c = 0 then -witness2ProtoQ θ p else witness2ProtoProb θ c p)

lemma witness2_prob_sum_one (θ : VanillaParams witness2Setting.model) (p : Fin 3) :
    witness2ProtoProb θ 0 p + witness2ProtoProb θ 1 p + witness2ProtoProb θ 2 p = 1 := by
  let L : Fin 3 → ℝ := fun c => (θ 1).W c 0 * witness2ProtoZ0 θ 0 p + (θ 1).W c 1 * witness2ProtoZ0 θ 1 p + (θ 1).b c
  have hprob : ∀ c : Fin 3, witness2ProtoProb θ c p = Real.exp (L c) / ∑ k : Fin 3, Real.exp (L k) := fun c => by
    have hm : ∀ k : Fin 3, witness2ProtoMargin θ k c p = L k - L c := fun k => by
      dsimp [L, witness2ProtoMargin, witness2ReadoutDiff]; ring
    dsimp [witness2ProtoProb]; simp_rw [hm, Real.exp_sub, ← Finset.sum_div, inv_div]
  rw [hprob 0, hprob 1, hprob 2]; have hden : ∑ k : Fin 3, Real.exp (L k) ≠ 0 := by positivity
  rw [← add_div, ← add_div, ← Fin.sum_univ_three (fun k => Real.exp (L k)), div_self hden]

lemma witness2_prob_pos_lt_one (θ : VanillaParams witness2Setting.model) (p : Fin 3) :
    (∀ c : Fin 3, 0 < witness2ProtoProb θ c p ∧ witness2ProtoProb θ c p < 1) ∧
    (0 < witness2ProtoQ θ p ∧ witness2ProtoQ θ p < 1) ∧ (0 < witness2ProtoNoisyQ θ p ∧ witness2ProtoNoisyQ θ p < 1) := by
  have hpos : ∀ c : Fin 3, 0 < witness2ProtoProb θ c p := fun c => by dsimp [witness2ProtoProb]; positivity
  have hsum := witness2_prob_sum_one θ p
  refine ⟨fun c => ⟨hpos c, by fin_cases c <;> dsimp <;> linarith [hpos 0, hpos 1, hpos 2]⟩,
    ⟨by unfold witness2ProtoQ; linarith [hpos 1, hpos 2], by unfold witness2ProtoQ; linarith [hpos 0]⟩,
    ⟨by unfold witness2ProtoNoisyQ; linarith [hpos 0, hpos 1], by unfold witness2ProtoNoisyQ; linarith [hpos 2]⟩⟩

lemma witness2_ceOutGrad_abs_le_one (θ : VanillaParams witness2Setting.model) (p c : Fin 3) : |witness2ProtoCEOutGrad θ p c| ≤ 1 := by
  have hp := witness2_prob_pos_lt_one θ p; have hp2 := witness2_prob_pos_lt_one θ 2
  dsimp [witness2ProtoCEOutGrad]; split_ifs
  · rw [abs_neg, abs_of_pos hp2.2.2.1]; exact hp2.2.2.2.le
  · rw [abs_of_pos (hp2.1 c).1]; exact (hp2.1 c).2.le
  · rw [abs_neg, abs_of_pos hp.2.1.1]; exact hp.2.1.2.le
  · rw [abs_of_pos (hp.1 c).1]; exact (hp.1 c).2.le

lemma witness2_proto_logits_diff_eq (θ : VanillaParams witness2Setting.model) (c₁ c₂ p : Fin 3)
    (hz : ∀ j : Fin 2, 0 < witness2ProtoZ0 θ j p) :
    vanillaLogits witness2Setting.model θ (witness2ProtoX p) c₁ -
      vanillaLogits witness2Setting.model θ (witness2ProtoX p) c₂ = witness2ProtoMargin θ c₁ c₂ p := by
  have ha1 : ∀ j : Fin 2, vanillaActivations witness2Setting.model θ (witness2ProtoX p) 1 j =
      witness2ProtoZ0 θ j p := fun j => by
    erw [twoLayer_activations_1 witness2Setting.model Nat.zero_lt_one θ (witness2ProtoX p) j]
    have hpre : ((θ 0).W j ⬝ᵥ witness2ProtoX p) + (θ 0).b j = witness2ProtoZ0 θ j p := by
      dsimp [dotProduct, witness2ProtoZ0]; rw [Fin.sum_univ_one]
    rw [hpre]; exact max_eq_left (hz j).le
  rw [twoLayer_activations_2, twoLayer_activations_2]; dsimp [dotProduct, witness2ProtoMargin, witness2ReadoutDiff]
  rw [Fin.sum_univ_two, Fin.sum_univ_two, ha1 0, ha1 1]; ring

lemma witness2_stageMarginObs_eq (θ : VanillaParams witness2Setting.model) (hz : ∀ (j : Fin 2) (p : Fin 3), 0 < witness2ProtoZ0 θ j p) :
    witness2Arch.stageMarginObs 0 θ =
      ((128 : ℝ) * witness2ProtoMargin θ 0 1 0 + 127 * witness2ProtoMargin θ 0 1 1) / 255 := by
  dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of]
  have hpert : ∀ u : Fin 256, symmetricSplitCoarsePerturb witness2Setting.model.activation (witness2Arch.w_bar 0)
      (witness2Arch.u_coarse 0) (witness2Arch.v₀ 0) (witness2Arch.Δv 0)
      (witness2Arch.Δw_of 0 θ) (vanillaDatasetInputEuclid witness2Setting u) = 0 :=
    fun _ => by dsimp [symmetricSplitCoarsePerturb, witness2Arch]; exact inner_zero_left _
  rw [Finset.sum_eq_zero fun u _ => hpert u, zero_div, add_zero]
  change vanillaSubsetMargin witness2Setting witness2CleanPool 0 1 θ = _
  rw [vanillaSubsetMargin_comp_proto witness2Setting witness2CleanPool witness2Proto witness2ProtoX (fun _ _ => rfl) 0 1 θ]
  have hc := witness2_cleanPool_counts
  rw [hc.1, Fin.sum_univ_three, hc.2.1, hc.2.2.1, hc.2.2.2,
    witness2_proto_logits_diff_eq θ 0 1 0 (fun j => hz j 0), witness2_proto_logits_diff_eq θ 0 1 1 (fun j => hz j 1)]
  norm_num

lemma witness2_m_noisy_eq (θ : VanillaParams witness2Setting.model) (hz : ∀ j : Fin 2, 0 < witness2ProtoZ0 θ j 2) :
    witness2Arch.m_noisy_of θ = -witness2ProtoMargin θ 0 2 0 := by
  dsimp [VanillaStageArchitecture.m_noisy_of, witness2Arch, vanillaSubsetMargin, witness2NoisyPool]
  rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, div_one]
  have hp255 : witness2Proto ⟨255, by decide⟩ = 2 := by rw [witness2_proto_2_iff]
  change vanillaLogits witness2Setting.model θ (witness2ProtoX (witness2Proto ⟨255, by decide⟩)) 2 -
    vanillaLogits witness2Setting.model θ (witness2ProtoX (witness2Proto ⟨255, by decide⟩)) 0 = _
  rw [hp255, witness2_proto_logits_diff_eq θ 2 0 2 hz]
  have hz20 : ∀ j : Fin 2, witness2ProtoZ0 θ j 2 = witness2ProtoZ0 θ j 0 := fun _ => rfl
  dsimp [witness2ProtoMargin, witness2ReadoutDiff]; rw [hz20 0, hz20 1]; ring

lemma witness2_softmax_eq_protoProb (θ : VanillaParams witness2Setting.model) (p : Fin 3) (hz : ∀ j : Fin 2, 0 < witness2ProtoZ0 θ j p) (c : Fin 3) :
    vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2ProtoX p)) c = witness2ProtoProb θ c p := by
  set z := vanillaLogits witness2Setting.model θ (witness2ProtoX p)
  have hm : ∀ k : Fin 3, witness2ProtoMargin θ k c p = z k - z c := fun k => (witness2_proto_logits_diff_eq θ k c p hz).symm
  dsimp [vanillaSoftmax, witness2ProtoProb]; simp_rw [hm, Real.exp_sub, ← Finset.sum_div, inv_div]

lemma witness2_ceLogitGrad_eq (θ : VanillaParams witness2Setting.model) (p : Fin 3) (hz : ∀ j : Fin 2, 0 < witness2ProtoZ0 θ j p) :
    vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2ProtoX p)) (witness2ProtoY p) =
      witness2ProtoCEOutGrad θ p := by
  funext c; dsimp [vanillaCELogitGrad, witness2ProtoCEOutGrad, witness2ProtoY]
  rw [witness2_softmax_eq_protoProb θ p hz c]
  have hsum := witness2_prob_sum_one θ p; dsimp [witness2ProtoQ, witness2ProtoNoisyQ]
  by_cases hp2 : p.val = 2
  · have hp_eq : p = 2 := Fin.ext hp2
    simp only [hp2, ↓reduceIte]; subst hp_eq
    fin_cases c <;> (simp; try linarith [hsum])
  · simp only [hp2, ↓reduceIte]
    fin_cases c <;> (simp; try linarith [hsum])

private lemma witness2_backpropGrad_eq (θ : VanillaParams witness2Setting.model) (p : Fin 3)
    (hz : ∀ j : Fin 2, 0 < witness2ProtoZ0 θ j p) (α : Fin 3 → ℝ) :
    vanillaParamsToEuclid (vanillaBackpropGrad witness2Setting.model θ (witness2ProtoX p) α) =
      witness2LinearComboGrad θ (witness2ProtoX p 0) α := by
  have hpre : ∀ j, vanillaPreactivations witness2Setting.model θ (witness2ProtoX p) 0 j = witness2ProtoZ0 θ j p :=
    fun j => by dsimp [vanillaPreactivations, dotProduct, witness2ProtoZ0]; rw [Fin.sum_univ_one, twoLayer_activations_0]
  have ha1 : ∀ j, vanillaActivations witness2Setting.model θ (witness2ProtoX p) 1 j = witness2ProtoZ0 θ j p := fun j => by
    erw [twoLayer_activations_1 witness2Setting.model Nat.zero_lt_one θ (witness2ProtoX p) j]
    have hdot : ((θ 0).W j ⬝ᵥ witness2ProtoX p) + (θ 0).b j = witness2ProtoZ0 θ j p := by
      dsimp [dotProduct, witness2ProtoZ0]; rw [Fin.sum_univ_one]
    rw [hdot]; exact max_eq_left (hz j).le
  have hδ1 : ∀ c, vanillaBackpropSensitivities witness2Setting.model θ (witness2ProtoX p) α 1 c = α c :=
    fun c => twoLayer_backprop_1 witness2Setting.model θ (witness2ProtoX p) α c
  have hδ0 : ∀ j, vanillaBackpropSensitivities witness2Setting.model θ (witness2ProtoX p) α 0 j =
      ∑ c : Fin 3, α c * (θ 1).W c j := fun j => by
    erw [twoLayer_backprop_0 witness2Setting.model Nat.zero_lt_one θ (witness2ProtoX p) α j, hpre j]
    have hderiv : witness2Setting.model.activation.deriv (witness2ProtoZ0 θ j p) = 1 := by
      dsimp [VanillaActivation.deriv, witness2Setting, witness2Model]; simp [hz j]
    rw [hderiv, one_mul]; dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    erw [Fin.sum_univ_three, hδ1 0, hδ1 1, hδ1 2, Fin.sum_univ_three]; ring
  ext ⟨i, s⟩
  have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
    · obtain rfl : k = 0 := Fin.ext (by have hk := k.isLt; change k.val < witness2Setting.model.widths 0 at hk; dsimp [witness2Setting, witness2Model] at hk; change k.val = 0; omega)
      change vanillaBackpropSensitivities _ _ _ _ 0 j * vanillaActivations _ _ _ 0 0 = _
      rw [hδ0 j, twoLayer_activations_0]; dsimp [witness2LinearComboGrad]
    · change vanillaBackpropSensitivities _ _ _ _ 0 j = _
      rw [hδ0 j]; dsimp [witness2LinearComboGrad]
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · change vanillaBackpropSensitivities _ _ _ _ 1 c * vanillaActivations _ _ _ 1 j = _
      rw [hδ1 c, ha1 j]; dsimp [witness2LinearComboGrad, witness2ProtoZ0]
    · change vanillaBackpropSensitivities witness2Setting.model θ (witness2ProtoX p) α 1 c = _
      rw [hδ1 c]; dsimp [witness2LinearComboGrad]

lemma witness2_sampleCEGrad_eq (θ : VanillaParams witness2Setting.model) (u : Fin 256) (hz : ∀ j : Fin 2, 0 < witness2Z0 θ j u) :
    vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) =
      witness2LinearComboGrad θ (witness2ProtoX (witness2Proto u) 0) (witness2ProtoCEOutGrad θ (witness2Proto u)) := by
  dsimp [vanillaSampleCEGrad]
  change vanillaParamsToEuclid (vanillaBackpropGrad witness2Setting.model θ (witness2ProtoX (witness2Proto u))
    (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2ProtoX (witness2Proto u)))
      (witness2ProtoY (witness2Proto u)))) = _
  rw [witness2_ceLogitGrad_eq θ (witness2Proto u) hz]; exact witness2_backpropGrad_eq θ (witness2Proto u) hz _

/-! ## Section 4: Closed-Form Margin Gradients & 1-Step Segment Smoothness (`hseg_smooth`) -/

private lemma witness2_linearCombo_margin_eq (θ : VanillaParams witness2Setting.model) (c₁ c₂ : Fin 3) (x : ℝ) :
    witness2LinearComboGrad θ x (fun c => (if c = c₁ then (1 : ℝ) else 0) - (if c = c₂ then (1 : ℝ) else 0)) =
      witness2LinearMarginGrad θ c₁ c₂ x := by
  have hsum : ∀ j : Fin 2, ∑ c : Fin 3, ((if c = c₁ then (1 : ℝ) else 0) -
      (if c = c₂ then (1 : ℝ) else 0)) * (θ 1).W c j = witness2ReadoutDiff θ c₁ c₂ j := fun j => by
    fin_cases c₁ <;> fin_cases c₂ <;> simp [Fin.sum_univ_three, witness2ReadoutDiff] <;> ring
  ext ⟨i, s⟩
  have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j <;>
      · dsimp [witness2LinearComboGrad, witness2LinearMarginGrad]; rw [hsum _]
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c <;>
      · dsimp [witness2LinearComboGrad, witness2LinearMarginGrad]

lemma witness2_corridorLogitGrad_diff_eq (θ : VanillaParams witness2Setting.model)
    (c₁ c₂ p : Fin 3) (hz : ∀ j : Fin 2, 0 < witness2ProtoZ0 θ j p) :
    corridorLogitGrad witness2Setting.model θ (witness2ProtoX p) c₁ -
      corridorLogitGrad witness2Setting.model θ (witness2ProtoX p) c₂ =
      witness2LinearMarginGrad θ c₁ c₂ (witness2ProtoX p 0) := by
  have heq := witness2_backpropGrad_eq θ p hz (fun c => (if c = c₁ then (1 : ℝ) else 0) - (if c = c₂ then (1 : ℝ) else 0))
  rw [witness2_linearCombo_margin_eq] at heq
  rw [← heq]
  have hδ1 : ∀ (δ : Fin 3 → ℝ) (c : Fin 3),
      vanillaBackpropSensitivities witness2Setting.model θ (witness2ProtoX p) δ 1 c = δ c := fun δ c =>
    twoLayer_backprop_1 witness2Setting.model θ (witness2ProtoX p) δ c
  have hδ0 : ∀ (δ : Fin 3 → ℝ) (j : Fin 2),
      vanillaBackpropSensitivities witness2Setting.model θ (witness2ProtoX p) δ 0 j =
        (θ 1).W 0 j * δ 0 + (θ 1).W 1 j * δ 1 + (θ 1).W 2 j * δ 2 := fun δ j => by
    erw [twoLayer_backprop_0 witness2Setting.model Nat.zero_lt_one θ (witness2ProtoX p) δ j]
    have hpre : vanillaPreactivations witness2Setting.model θ (witness2ProtoX p) 0 j = witness2ProtoZ0 θ j p := by
      dsimp [vanillaPreactivations, dotProduct, witness2ProtoZ0]; rw [Fin.sum_univ_one]; rfl
    have hderiv : witness2Setting.model.activation.deriv (witness2ProtoZ0 θ j p) = 1 := by
      dsimp [VanillaActivation.deriv, witness2Setting, witness2Model]; simp [hz j]
    erw [hpre, hderiv, one_mul]; dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    erw [Fin.sum_univ_three, hδ1 δ 0, hδ1 δ 1, hδ1 δ 2]
  ext ⟨i, s⟩
  have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
    · change vanillaBackpropSensitivities _ _ _ (Pi.single c₁ 1) 0 j * vanillaActivations _ _ _ 0 k -
          vanillaBackpropSensitivities _ _ _ (Pi.single c₂ 1) 0 j * vanillaActivations _ _ _ 0 k =
        vanillaBackpropSensitivities _ _ _ _ 0 j * vanillaActivations _ _ _ 0 k
      rw [hδ0, hδ0, hδ0]; fin_cases c₁ <;> fin_cases c₂ <;> simp <;> ring
    · change vanillaBackpropSensitivities _ _ _ (Pi.single c₁ 1) 0 j -
          vanillaBackpropSensitivities _ _ _ (Pi.single c₂ 1) 0 j =
        vanillaBackpropSensitivities _ _ _ _ 0 j
      rw [hδ0, hδ0, hδ0]; fin_cases c₁ <;> fin_cases c₂ <;> simp <;> ring
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · change vanillaBackpropSensitivities _ _ _ (Pi.single c₁ 1) 1 c * vanillaActivations _ _ _ 1 j -
          vanillaBackpropSensitivities _ _ _ (Pi.single c₂ 1) 1 c * vanillaActivations _ _ _ 1 j =
        vanillaBackpropSensitivities _ _ _ _ 1 c * vanillaActivations _ _ _ 1 j
      rw [hδ1, hδ1, hδ1]; fin_cases c₁ <;> fin_cases c₂ <;> fin_cases c <;> simp
    · have h_lhs : ∀ δ : Fin 3 → ℝ,
          (vanillaParamsToEuclid (vanillaBackpropGrad witness2Setting.model θ (witness2ProtoX p) δ)) ⟨1, Sum.inr c⟩ =
            vanillaBackpropSensitivities witness2Setting.model θ (witness2ProtoX p) δ 1 c := fun _ => rfl
      unfold corridorLogitGrad
      rw [PiLp.sub_apply, h_lhs, h_lhs, h_lhs, hδ1, hδ1, hδ1]; fin_cases c₁ <;> fin_cases c₂ <;> fin_cases c <;> simp

lemma witness2_corridorStageMarginGrad_eq (θ : VanillaParams witness2Setting.model)
    (hz : ∀ (j : Fin 2) (p : Fin 3), 0 < witness2ProtoZ0 θ j p) :
    corridorStageMarginGrad witness2Arch 0 θ = witness2GradM θ := by
  have hpert0 : ∀ u : Fin 256, corridorCoarsePerturbGradW witness2Setting.model.activation (witness2Arch.w_bar 0)
      (witness2Arch.u_coarse 0) (witness2Arch.v₀ 0) (witness2Arch.Δv 0) (witness2Arch.Δw_of 0 θ)
      (vanillaDatasetInputEuclid witness2Setting u) = 0 := fun _ => by
    dsimp [corridorCoarsePerturbGradW, witness2Arch]; simp only [inner_zero_left, zero_mul, sub_self, zero_smul]
  dsimp [corridorStageMarginGrad]
  simp only [hpert0, PiLp.zero_apply, zero_smul, Finset.sum_const_zero, smul_zero, add_zero]
  change corridorSubsetMarginGrad witness2Setting witness2CleanPool 0 1 θ = witness2GradM θ; dsimp [corridorSubsetMarginGrad]
  rw [Finset.sum_congr rfl (fun u _ =>
      witness2_corridorLogitGrad_diff_eq θ 0 1 (witness2Proto u) (fun j => hz j (witness2Proto u))),
    sum_comp_proto_on witness2CleanPool witness2Proto (fun p => witness2LinearMarginGrad θ 0 1 (witness2ProtoX p 0))]
  have hc := witness2_cleanPool_counts
  rw [hc.1, Fin.sum_univ_three, hc.2.1, hc.2.2.1, hc.2.2.2]; simp_rw [← Nat.cast_smul_eq_nsmul ℝ]; ext ⟨i, s⟩
  simp only [PiLp.smul_apply, PiLp.add_apply, smul_eq_mul, Nat.cast_zero, zero_mul, add_zero]
  have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
    · obtain rfl : k = 0 := Fin.ext (by have hk := k.isLt; change k.val < witness2Setting.model.widths 0 at hk; dsimp [witness2Setting, witness2Model] at hk; change k.val = 0; omega)
      dsimp [witness2GradM, witness2LinearMarginGrad, witness2XBarC, witness2ProtoX]; norm_num; ring
    · dsimp [witness2GradM, witness2LinearMarginGrad]; norm_num; ring
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · dsimp [witness2GradM, witness2LinearMarginGrad, witness2XBarC, witness2ProtoX]; fin_cases c <;> dsimp <;> norm_num <;> ring
    · dsimp [witness2GradM, witness2LinearMarginGrad]; fin_cases c <;> dsimp <;> norm_num

lemma witness2_corridorSubsetMarginGrad_noisy_eq (θ : VanillaParams witness2Setting.model) (hz : ∀ j : Fin 2, 0 < witness2ProtoZ0 θ j 2) :
    corridorSubsetMarginGrad witness2Setting witness2NoisyPool 2 0 θ = witness2GradMNoisy θ := by
  dsimp [corridorSubsetMarginGrad, witness2NoisyPool]
  rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, inv_one, one_smul]
  have hp255 : witness2Proto ⟨255, by decide⟩ = 2 := by rw [witness2_proto_2_iff]
  change corridorLogitGrad witness2Setting.model θ (witness2ProtoX (witness2Proto ⟨255, by decide⟩)) 2 -
      corridorLogitGrad witness2Setting.model θ (witness2ProtoX (witness2Proto ⟨255, by decide⟩)) 0 = _
  rw [hp255, witness2_corridorLogitGrad_diff_eq θ 2 0 2 hz]
  rfl

private lemma witness2_box_sampleGrad_coords {θ : VanillaParams witness2Setting.model}
    (hb : Witness2BoxBounds θ) (u : Fin 256) :
    (∀ j : Fin 2, |vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) ⟨0, Sum.inl (j, 0)⟩| ≤ 7 / 10) ∧
    (∀ j : Fin 2, |vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) ⟨0, Sum.inr j⟩| ≤ 9 / 10) ∧
    (∀ (c : Fin 3) (j : Fin 2), |vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) ⟨1, Sum.inl (c, j)⟩| ≤ 13 / 20) := by
  set p := witness2Proto u
  have hgrad := witness2_sampleCEGrad_eq θ u (fun k => witness2_box_protoZ0_pos hb k p)
  have hS : ∀ j : Fin 2, |∑ c : Fin 3, witness2ProtoCEOutGrad θ p c * (θ 1).W c j| ≤ 9 / 10 := fun j => by
    have hd := witness2_box_readoutDiff hb j; have hprob := witness2_prob_pos_lt_one θ p; have hprob2 := witness2_prob_pos_lt_one θ 2
    dsimp [witness2ProtoQ, witness2ProtoNoisyQ] at hprob hprob2
    rw [Fin.sum_univ_three]; dsimp [witness2ProtoCEOutGrad, witness2ProtoQ, witness2ProtoNoisyQ]
    by_cases hp2 : p.val = 2 <;> simp only [hp2, ↓reduceIte]
    · have hsum_eq : witness2ProtoProb θ 0 2 * (θ 1).W 0 j + witness2ProtoProb θ 1 2 * (θ 1).W 1 j +
          -(witness2ProtoProb θ 0 2 + witness2ProtoProb θ 1 2) * (θ 1).W 2 j =
          witness2ProtoProb θ 0 2 * witness2ReadoutDiff θ 0 2 j +
          witness2ProtoProb θ 1 2 * witness2ReadoutDiff θ 1 2 j := by dsimp [witness2ReadoutDiff]; ring
      rw [hsum_eq, abs_le]; constructor <;>
        nlinarith [hd.2.1.1, hd.2.1.2, hd.2.2.1, hd.2.2.2, (hprob2.1 0).1, (hprob2.1 1).1, hprob2.2.2.2]
    · have hsum_eq : -(witness2ProtoProb θ 1 p + witness2ProtoProb θ 2 p) * (θ 1).W 0 j +
          witness2ProtoProb θ 1 p * (θ 1).W 1 j + witness2ProtoProb θ 2 p * (θ 1).W 2 j =
          -(witness2ProtoProb θ 1 p * witness2ReadoutDiff θ 0 1 j +
          witness2ProtoProb θ 2 p * witness2ReadoutDiff θ 0 2 j) := by dsimp [witness2ReadoutDiff]; ring
      rw [hsum_eq, abs_neg, abs_le]; constructor <;>
        nlinarith [hd.1.1, hd.1.2, hd.2.1.1, hd.2.1.2, (hprob.1 1).1, (hprob.1 2).1, hprob.2.1.2]
  have hx : |witness2ProtoX p 0| ≤ 3 / 4 := by dsimp [witness2ProtoX]; split_ifs <;> rw [abs_le] <;> constructor <;> norm_num
  have hz : ∀ j : Fin 2, |witness2ProtoZ0 θ j p| ≤ 13 / 20 := fun j => by
    have hz0 := witness2_box_protoZ0 hb j; generalize p = q at *
    fin_cases q <;> dsimp <;> rw [abs_le] <;> constructor <;> linarith [hz0.1.1, hz0.1.2, hz0.2.1.1, hz0.2.1.2, hz0.2.2]
  rw [hgrad]; refine ⟨fun j => ?_, fun j => ?_, fun c j => ?_⟩
  · dsimp [witness2LinearComboGrad]
    rw [abs_mul]; exact (mul_le_mul (hS j) hx (abs_nonneg _) (by norm_num)).trans (by norm_num)
  · dsimp [witness2LinearComboGrad]; exact hS j
  · dsimp [witness2LinearComboGrad]; change |witness2ProtoCEOutGrad θ p c * witness2ProtoZ0 θ j p| ≤ _
    rw [abs_mul]; exact (mul_le_mul (witness2_ceOutGrad_abs_le_one θ p c) (hz j) (abs_nonneg _) zero_le_one).trans (by norm_num)

lemma witness2_seg_coords {θ : VanillaParams witness2Setting.model}
    (hcorr : witness2Arch.StageCorridor 0 θ)
    (B : Fin 64 → Fin 256) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    let θt := stepSegmentPoint witness2Setting θ B t
    (∀ j : Fin 2, 24 / 100 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 34 / 100) ∧
    (∀ j : Fin 2, 23 / 100 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 38 / 100) ∧
    (∀ j : Fin 2, 73 / 100 ≤ witness2ReadoutDiff θt 0 1 j ∧ witness2ReadoutDiff θt 0 1 j ≤ 91 / 100) ∧
    (∀ j : Fin 2, 47 / 100 ≤ witness2ReadoutDiff θt 0 2 j ∧ witness2ReadoutDiff θt 0 2 j ≤ 16 / 25) ∧
    (∀ j : Fin 2, -33 / 100 ≤ witness2ReadoutDiff θt 1 2 j ∧ witness2ReadoutDiff θt 1 2 j ≤ -1 / 5) ∧
    (∀ (j : Fin 2) (p : Fin 3), 3 / 10 ≤ witness2ProtoZ0 θt j p ∧ witness2ProtoZ0 θt j p ≤ 63 / 100) := by
  intro θt; have hb := witness2_boxBounds_of_inBoxCone hcorr.2.2
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have havg : ∀ {idx : VanillaParamIdx witness2Setting.model} {C : ℝ},
      (∀ u : Fin 256, |vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) idx| ≤ C) →
      |vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) idx| ≤ C := fun {idx C} hf => by
    have hmb : vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) idx =
        (64 : ℝ)⁻¹ * ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ) idx := by
      unfold vanillaEuclidMiniBatchCEGrad vanillaMiniBatchCEGrad
      rw [hθ_rt]; cases idx with | mk i s => cases s <;> rfl
    rw [hmb, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 64⁻¹)]
    calc (64 : ℝ)⁻¹ * |∑ m, vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ) idx|
        ≤ (64 : ℝ)⁻¹ * ∑ m, |vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ) idx| :=
          mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
      _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
      _ = C := by simp
  have hstep : ∀ (x₀ g G : ℝ), |g| ≤ G →
      x₀ - (1 / 200 : ℝ) * G ≤ x₀ - t * (1 / 200 : ℝ) * g ∧ x₀ - t * (1 / 200 : ℝ) * g ≤ x₀ + (1 / 200 : ℝ) * G :=
    fun x₀ g G hG => by have h1 := (abs_le.mp hG).1; have h2 := (abs_le.mp hG).2; constructor <;> nlinarith
  have hseg_coord : ∀ (idx : VanillaParamIdx witness2Setting.model), (vanillaParamsToEuclid θt idx) =
      vanillaParamsToEuclid θ idx - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) idx :=
    fun idx => by dsimp only [θt, stepSegmentPoint]; rw [toEuclid_ofEuclid, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  have hgW1 : ∀ (c : Fin 3) (j : Fin 2), |vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩| ≤ 13 / 20 :=
    fun c j => havg fun u => (witness2_box_sampleGrad_coords hb u).2.2 c j
  have hW0_t : ∀ j : Fin 2, 24 / 100 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 333 / 1000 := fun j => by
    have hs := hstep ((θ 0).W j 0) _ _ (havg fun u => (witness2_box_sampleGrad_coords hb u).1 j)
    have hc : (θt 0).W j 0 = (θ 0).W j 0 - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩ := hseg_coord ⟨0, Sum.inl (j, 0)⟩
    rw [hc]; exact ⟨by linarith [(hb.hW0 j).1, hs.1], by linarith [(hb.hW0 j).2, hs.2]⟩
  have hb0_t : ∀ j : Fin 2, 23 / 100 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 379 / 1000 := fun j => by
    have hs := hstep ((θ 0).b j) _ _ (havg fun u => (witness2_box_sampleGrad_coords hb u).2.1 j)
    have hc : (θt 0).b j = (θ 0).b j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ := hseg_coord ⟨0, Sum.inr j⟩
    rw [hc]; exact ⟨by linarith [(hb.hb0 j).1, hs.1], by linarith [(hb.hb0 j).2, hs.2]⟩
  have hW1 : ∀ j : Fin 2, (489 / 1000 ≤ (θt 1).W 0 j ∧ (θt 1).W 0 j ≤ 594 / 1000) ∧
      (-313 / 1000 ≤ (θt 1).W 1 j ∧ (θt 1).W 1 j ≤ -242 / 1000) ∧ (-42 / 1000 ≤ (θt 1).W 2 j ∧ (θt 1).W 2 j ≤ 14 / 1000) := fun j => by
    have hs0 := hstep ((θ 1).W 0 j) _ _ (hgW1 0 j); have hs1 := hstep ((θ 1).W 1 j) _ _ (hgW1 1 j)
    have hs2 := hstep ((θ 1).W 2 j) _ _ (hgW1 2 j)
    have hc0 : (θt 1).W 0 j = (θ 1).W 0 j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (0, j)⟩ := hseg_coord ⟨1, Sum.inl (0, j)⟩
    have hc1 : (θt 1).W 1 j = (θ 1).W 1 j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (1, j)⟩ := hseg_coord ⟨1, Sum.inl (1, j)⟩
    have hc2 : (θt 1).W 2 j = (θ 1).W 2 j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (2, j)⟩ := hseg_coord ⟨1, Sum.inl (2, j)⟩
    rw [hc0, hc1, hc2]
    exact ⟨⟨by linarith [(hb.hW1_0 j).1, hs0.1], by linarith [(hb.hW1_0 j).2, hs0.2]⟩,
      ⟨by linarith [(hb.hW1_1 j).1, hs1.1], by linarith [(hb.hW1_1 j).2, hs1.2]⟩,
      ⟨by linarith [(hb.hW1_2 j).1, hs2.1], by linarith [(hb.hW1_2 j).2, hs2.2]⟩⟩
  refine ⟨fun j => ⟨(hW0_t j).1, (hW0_t j).2.trans (by norm_num)⟩,
    fun j => ⟨(hb0_t j).1, (hb0_t j).2.trans (by norm_num)⟩,
    fun j => by dsimp [witness2ReadoutDiff]; constructor <;> linarith [(hW1 j).1.1, (hW1 j).1.2, (hW1 j).2.1.1, (hW1 j).2.1.2],
    fun j => by dsimp [witness2ReadoutDiff]; constructor <;> linarith [(hW1 j).1.1, (hW1 j).1.2, (hW1 j).2.2.1, (hW1 j).2.2.2],
    fun j => by dsimp [witness2ReadoutDiff]; constructor <;> linarith [(hW1 j).2.1.1, (hW1 j).2.1.2, (hW1 j).2.2.1, (hW1 j).2.2.2],
    fun j p => by dsimp [witness2ProtoZ0, witness2ProtoX]; split_ifs <;> constructor <;> linarith [(hW0_t j).1, (hW0_t j).2, (hb0_t j).1, (hb0_t j).2]⟩

lemma witness2_hseg_smooth (s : Fin 1) (θ : VanillaParams witness2Setting.model) (B : Fin 64 → Fin 256) (t : ℝ) (hcorr : witness2Arch.StageCorridor s θ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    (∀ u : Fin 256, VanillaSmoothAt witness2Setting.model (stepSegmentPoint witness2Setting θ B t) (witness2X u)) ∧
    (∀ u : Fin 256, witness2Setting.model.activation = .tanh ∨
      (inner ℝ (witness2Arch.w_bar s + witness2Arch.Δw_of s (stepSegmentPoint witness2Setting θ B t))
          (vanillaDatasetInputEuclid witness2Setting u) ≠ 0 ∧
        inner ℝ (witness2Arch.w_bar s - witness2Arch.Δw_of s (stepSegmentPoint witness2Setting θ B t))
          (vanillaDatasetInputEuclid witness2Setting u) ≠ 0)) := by
  have hs0 : s = 0 := Subsingleton.elim s 0; subst hs0; have hseg := witness2_seg_coords hcorr B ht0 ht1
  refine ⟨fun u => Or.inr fun i hi j => ?_, fun u => Or.inr ?_⟩
  · obtain rfl : i = 0 := Fin.ext (by change i.val = 0; dsimp [witness2Setting, witness2Model] at hi; omega)
    have hpre : vanillaPreactivations witness2Setting.model (stepSegmentPoint witness2Setting θ B t) (witness2X u) 0 j =
        witness2ProtoZ0 (stepSegmentPoint witness2Setting θ B t) j (witness2Proto u) := by
      dsimp [vanillaPreactivations, dotProduct, witness2ProtoZ0]; rw [Fin.sum_univ_one]; rfl
    rw [hpre]; exact ne_of_gt (by linarith [(hseg.2.2.2.2.2 j (witness2Proto u)).1])
  · have hdw : |((stepSegmentPoint witness2Setting θ B t 0).W 0 0 - (stepSegmentPoint witness2Setting θ B t 0).W 1 0) / 2| ≤ 1 / 20 := by
      rw [abs_le]; constructor <;> linarith [(hseg.1 0).1, (hseg.1 0).2, (hseg.1 1).1, (hseg.1 1).2]
    have hx_ge : (1 / 2 : ℝ) ≤ witness2X u 0 := by dsimp [witness2X, witness2ProtoX]; split_ifs <;> norm_num
    have hin : ∀ sgn : ℝ, inner ℝ (witness2Arch.w_bar 0 + sgn • witness2Arch.Δw_of 0 (stepSegmentPoint witness2Setting θ B t))
          (vanillaDatasetInputEuclid witness2Setting u) =
        (1 + sgn * ((stepSegmentPoint witness2Setting θ B t 0).W 0 0 -
          (stepSegmentPoint witness2Setting θ B t 0).W 1 0) / 2) * witness2X u 0 := fun sgn => by
      erw [PiLp.inner_apply, Fin.sum_univ_one]
      dsimp [witness2Arch, VanillaStageArchitecture.Δw_of, vanillaFirstLayerPairHalfDiff,
        vanillaFirstLayerUnitWeight, vanillaDatasetInputEuclid, witness2Setting, witness2Model]; simp; ring
    have h1 := hin 1; have h2 := hin (-1)
    rw [one_smul, one_mul] at h1; rw [neg_one_smul, ← sub_eq_add_neg, neg_one_mul] at h2
    rw [h1, h2]; have hdw_bd := abs_le.mp hdw; constructor <;> exact mul_ne_zero (by linarith) (by linarith)

end
end
end Paper.CoherentFitting
