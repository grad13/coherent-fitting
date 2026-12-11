module

public import Paper.Witnesses.TwoClassTanh.Validate.Corridor.StageArchitecture
public import Paper.Witnesses.Common.TwoLayer.BackpropIdentities
public import Paper.Witnesses.Common.Smoothness.LogitDerivatives
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
public import Paper.Witnesses.Common.Algebra.TanhBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Corridor.BackpropUnpacking — Corridor Forward/Backprop & Smoothness

Derives `TanhBoxBounds` preactivation/margin bounds, reduces `Fin 256` sums to 3 prototypes via
`ClusterPoolSums`, proves closed-form `.tanh` forward logits, `stageMarginObs`, `m_noisy_of`,
`vanillaSampleCEGrad`, `corridorStageMarginGrad`, `corridorSubsetMarginGrad`, segment coordinate
bounds on `StageCorridor`, and automatic `.tanh` segment smoothness (`tanh_hseg_smooth`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Derived Box-Cone Preactivation, Activation & Margin Bounds -/

lemma tanh_box_readoutDiff {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ)
    (j : Fin 2) : 15 / 16 ≤ tanhReadoutDiff θ j ∧ tanhReadoutDiff θ j ≤ 101 / 64 := by
  have h0 := hb.hW1_0 j; have h1 := hb.hW1_1 j; dsimp [tanhReadoutDiff]; constructor <;> linarith

lemma tanh_box_protoZ0 {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ)
    (j : Fin 2) :
    (415 / 4096 ≤ tanhProtoZ0 θ j 0 ∧ tanhProtoZ0 θ j 0 ≤ 5889 / 4096) ∧
    (439 / 4096 ≤ tanhProtoZ0 θ j 1 ∧ tanhProtoZ0 θ j 1 ≤ 6621 / 4096) ∧
    tanhProtoZ0 θ j 2 = tanhProtoZ0 θ j 0 := by
  have hw0 := hb.hW0_0 j; have hw1 := hb.hW0_1 j; have hb0 := hb.hb0 j
  dsimp [tanhProtoZ0, tanhProtoX]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, rfl⟩

lemma tanh_box_protoZ0_pos {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ)
    (j : Fin 2) (p : Fin 3) : 0 < tanhProtoZ0 θ j p := by
  have hz := tanh_box_protoZ0 hb j
  have hp : p.val = 0 ∨ p.val = 1 ∨ p.val = 2 := by have := p.isLt; omega
  rcases hp with hp | hp | hp
  · obtain rfl : p = 0 := Fin.ext hp; linarith [hz.1.1]
  · obtain rfl : p = 1 := Fin.ext hp; linarith [hz.2.1.1]
  · obtain rfl : p = 2 := Fin.ext hp; rw [hz.2.2]; linarith [hz.1.1]

lemma tanh_box_protoZ0_le {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ)
    (j : Fin 2) (p : Fin 3) : tanhProtoZ0 θ j p ≤ 13 / 8 := by
  have hz := tanh_box_protoZ0 hb j
  have hp : p.val = 0 ∨ p.val = 1 ∨ p.val = 2 := by have := p.isLt; omega
  rcases hp with hp | hp | hp
  · obtain rfl : p = 0 := Fin.ext hp; linarith [hz.1.2]
  · obtain rfl : p = 1 := Fin.ext hp; linarith [hz.2.1.2]
  · obtain rfl : p = 2 := Fin.ext hp; rw [hz.2.2]; linarith [hz.1.2]

lemma tanh_box_protoMargin {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ) :
    (-1 / 16 ≤ tanhProtoMargin θ 0 ∧ tanhProtoMargin θ 0 ≤ 515 / 128) ∧
    (-1 / 16 ≤ tanhProtoMargin θ 1 ∧ tanhProtoMargin θ 1 ≤ 515 / 128) ∧
    tanhProtoMargin θ 0 ≤ tanhProtoMargin θ 1 ∧
    tanhProtoMargin θ 2 = tanhProtoMargin θ 0 := by
  have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
  have hb10 := hb.hb1_0; have hb11 := hb.hb1_1; have hdiff := hb.hb1_diff
  have hh_bd : ∀ (j : Fin 2) (p : Fin 3), 0 < tanhProtoH0 θ j p ∧ tanhProtoH0 θ j p < 1 :=
    fun j p => ⟨witness_tanh_pos_of_pos (tanh_box_protoZ0_pos hb j p),
      (abs_lt.mp (witness_tanh_abs_lt_one _)).2⟩
  have hh_le : ∀ j : Fin 2, tanhProtoH0 θ j 0 ≤ tanhProtoH0 θ j 1 := fun j => by
    apply witness_tanh_mono
    have hw0 := hb.hW0_0 j; have hw1 := hb.hW0_1 j
    dsimp [tanhProtoZ0, tanhProtoX]
    linarith
  have hm2 : tanhProtoMargin θ 2 = tanhProtoMargin θ 0 := rfl
  dsimp [tanhProtoMargin]
  refine ⟨⟨by nlinarith [(hh_bd 0 0).1, (hh_bd 1 0).1],
      by nlinarith [(hh_bd 0 0).2, (hh_bd 1 0).2]⟩,
    ⟨by nlinarith [(hh_bd 0 1).1, (hh_bd 1 1).1],
      by nlinarith [(hh_bd 0 1).2, (hh_bd 1 1).2]⟩,
    by nlinarith [hh_le 0, hh_le 1], hm2⟩

/-! ## Section 2: Prototype Cluster Cardinalities (`Fin 256` → `Fin 3`) -/

lemma tanh_proto_0_iff (u : Fin 256) : tanhProto u = 0 ↔ u.val < 128 := by
  unfold tanhProto; split_ifs with h1 <;>
    simp [h1, show (1 : Fin 3) ≠ 0 by decide, show (2 : Fin 3) ≠ 0 by decide]

lemma tanh_proto_1_iff (u : Fin 256) : tanhProto u = 1 ↔ 128 ≤ u.val ∧ u.val < 255 := by
  unfold tanhProto; split_ifs <;>
    simp [show (0 : Fin 3) ≠ 1 by decide, show (2 : Fin 3) ≠ 1 by decide] <;> omega

lemma tanh_proto_2_iff (u : Fin 256) : tanhProto u = 2 ↔ u.val = 255 := by
  unfold tanhProto; split_ifs <;>
    simp [show (0 : Fin 3) ≠ 2 by decide, show (1 : Fin 3) ≠ 2 by decide] <;> omega

private lemma tanh_card_lt (k : ℕ) (hk : k ≤ 256) :
    (Finset.univ.filter (fun u : Fin 256 => u.val < k)).card = k := by
  calc (Finset.univ.filter (fun u : Fin 256 => u.val < k)).card
      = (Finset.univ : Finset (Fin k)).card := by
          refine Finset.card_bij (fun u hu => ⟨u.val, (Finset.mem_filter.mp hu).2⟩) ?_ ?_ ?_
          · intro _ _; exact Finset.mem_univ _
          · intro _ _ _ _ h; exact Fin.ext (by simpa [Fin.ext_iff] using h)
          · intro i _; exact ⟨⟨i.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.isLt⟩, Fin.ext rfl⟩
    _ = k := Finset.card_fin k

private lemma tanh_card_mid :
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

private lemma tanh_card_255 :
    (Finset.univ.filter (fun u : Fin 256 => u.val = 255)).card = 1 := by
  rw [show Finset.univ.filter (fun u : Fin 256 => u.val = 255) = {⟨255, by decide⟩} from by
    ext u; simp [Fin.ext_iff], Finset.card_singleton]

lemma tanh_clusterCount_eq :
    clusterCount tanhProto 0 = 128 ∧ clusterCount tanhProto 1 = 127 ∧
    clusterCount tanhProto 2 = 1 := by
  dsimp [clusterCount]
  rw [Finset.filter_congr fun u _ => tanh_proto_0_iff u,
    Finset.filter_congr fun u _ => tanh_proto_1_iff u,
    Finset.filter_congr fun u _ => tanh_proto_2_iff u]
  exact ⟨tanh_card_lt 128 (by decide), tanh_card_mid, tanh_card_255⟩

lemma tanh_cleanPool_counts :
    tanhCleanPool.card = 255 ∧ (tanhCleanPool.filter (fun u => tanhProto u = 0)).card = 128 ∧
    (tanhCleanPool.filter (fun u => tanhProto u = 1)).card = 127 ∧
    (tanhCleanPool.filter (fun u => tanhProto u = 2)).card = 0 := by
  have hclean : tanhCleanPool = Finset.univ.filter (fun u : Fin 256 => u.val < 255) := by
    ext u; simp only [tanhCleanPool, Finset.mem_filter, Finset.mem_univ, true_and,
      tanh_proto_0_iff, tanh_proto_1_iff]; omega
  rw [hclean,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => tanhProto u = 0) =
      Finset.univ.filter (fun u : Fin 256 => u.val < 128) from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, tanh_proto_0_iff]; omega,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => tanhProto u = 1) =
      Finset.univ.filter (fun u : Fin 256 => 128 ≤ u.val ∧ u.val < 255) from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, tanh_proto_1_iff]; omega,
    show (Finset.univ.filter (fun u : Fin 256 => u.val < 255)).filter (fun u => tanhProto u = 2) = ∅ from by
      ext u; simp only [Finset.mem_filter, Finset.mem_univ, true_and, tanh_proto_2_iff,
        Finset.notMem_empty, iff_false]; omega]
  exact ⟨tanh_card_lt 255 (by decide), tanh_card_lt 128 (by decide), tanh_card_mid, rfl⟩

/-! ## Section 3: Closed-Form Forward, Margins & `vanillaSampleCEGrad` -/

/-- Closed-form `.tanh` prototype logit-margin gradient `∇_θ (z₀(x_p) - z₁(x_p))` for `p : Fin 3`. -/
def tanhProtoMarginGrad (θ : VanillaParams tanhSetting.model) (p : Fin 3) :
    VanillaParamSpace tanhSetting.model :=
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if i.val = 0 then
      match s with
      | Sum.inl (j, k) => tanhReadoutDiff θ j * tanhProtoS0 θ j p * tanhProtoX p k
      | Sum.inr j => tanhReadoutDiff θ j * tanhProtoS0 θ j p
    else
      match s with
      | Sum.inl (c, j) =>
          if c = 0 then tanhProtoH0 θ j p else -tanhProtoH0 θ j p
      | Sum.inr c => if c = 0 then (1 : ℝ) else (-1 : ℝ)

/-- Closed-form `.tanh` clean-pool stage-margin gradient `∇_θ stageMarginObs 0 θ`. -/
abbrev tanhGradM (θ : VanillaParams tanhSetting.model) : VanillaParamSpace tanhSetting.model :=
  ((128 : ℝ) / 255) • tanhProtoMarginGrad θ 0 + ((127 : ℝ) / 255) • tanhProtoMarginGrad θ 1

/-- Closed-form `.tanh` noisy-pool margin gradient `∇_θ m_noisy_of θ`. -/
abbrev tanhGradMNoisy (θ : VanillaParams tanhSetting.model) : VanillaParamSpace tanhSetting.model :=
  -tanhProtoMarginGrad θ 2

/-- Signed wrong-class softmax probability `-q_p` for clean (`p = 0, 1`) and `+q_2` for noisy (`p = 2`). -/
def tanhProtoSignedQ (θ : VanillaParams tanhSetting.model) (p : Fin 3) : ℝ :=
  if p.val = 2 then tanhProtoQ θ 2 else -tanhProtoQ θ p

lemma tanh_q_pos_lt_one (θ : VanillaParams tanhSetting.model) (p : Fin 3) :
    0 < tanhProtoQ θ p ∧ tanhProtoQ θ p < 1 := by
  refine ⟨by unfold tanhProtoQ; positivity, ?_⟩
  unfold tanhProtoQ
  rw [inv_lt_one_iff₀]
  right
  linarith [Real.exp_pos (if tanhProtoY p = 0 then tanhProtoMargin θ p else -tanhProtoMargin θ p)]

lemma tanh_signedQ_abs_le_one (θ : VanillaParams tanhSetting.model) (p : Fin 3) :
    |tanhProtoSignedQ θ p| ≤ 1 := by
  have hq := tanh_q_pos_lt_one θ p
  dsimp [tanhProtoSignedQ]
  split_ifs
  · have h2 := tanh_q_pos_lt_one θ 2; rw [abs_of_pos h2.1]; exact h2.2.le
  · rw [abs_neg, abs_of_pos hq.1]; exact hq.2.le

lemma tanh_vanillaLogits_eq (θ : VanillaParams tanhSetting.model) (p : Fin 3) (c : Fin 2) :
    vanillaLogits tanhSetting.model θ (tanhProtoX p) c =
      (θ 1).W c 0 * tanhProtoH0 θ 0 p + (θ 1).W c 1 * tanhProtoH0 θ 1 p + (θ 1).b c := by
  have ha1 : ∀ j : Fin 2,
      vanillaActivations tanhSetting.model θ (tanhProtoX p) 1 j = tanhProtoH0 θ j p := fun j => by
    erw [twoLayer_activations_1 tanhSetting.model Nat.zero_lt_one θ (tanhProtoX p) j]
    have hpre : ((θ 0).W j ⬝ᵥ tanhProtoX p) + (θ 0).b j = tanhProtoZ0 θ j p := by
      dsimp [dotProduct, tanhProtoZ0]; rw [Fin.sum_univ_two]
    rw [hpre]; rfl
  rw [twoLayer_activations_2]
  dsimp [dotProduct]
  rw [Fin.sum_univ_two, ha1 0, ha1 1]

lemma tanh_proto_logits_diff_eq (θ : VanillaParams tanhSetting.model) (p : Fin 3) :
    vanillaLogits tanhSetting.model θ (tanhProtoX p) 0 -
      vanillaLogits tanhSetting.model θ (tanhProtoX p) 1 = tanhProtoMargin θ p := by
  rw [tanh_vanillaLogits_eq θ p 0, tanh_vanillaLogits_eq θ p 1]
  dsimp [tanhProtoMargin, tanhReadoutDiff]
  ring

lemma tanh_trueMargin_eq (θ : VanillaParams tanhSetting.model) (u : Fin 256) :
    tanhTrueMargin θ u = tanhMargin θ u :=
  tanh_proto_logits_diff_eq θ (tanhProto u)

lemma tanh_stageMarginObs_eq (θ : VanillaParams tanhSetting.model) :
    tanhArch.stageMarginObs 0 θ =
      ((128 : ℝ) * tanhProtoMargin θ 0 + 127 * tanhProtoMargin θ 1) / 255 := by
  dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of]
  have hpert : ∀ u : Fin 256,
      symmetricSplitCoarsePerturb tanhSetting.model.activation (tanhArch.w_bar 0)
        (tanhArch.u_coarse 0) (tanhArch.v₀ 0) (tanhArch.Δv 0) (tanhArch.Δw_of 0 θ)
        (vanillaDatasetInputEuclid tanhSetting u) = 0 :=
    fun _ => by dsimp [symmetricSplitCoarsePerturb, tanhArch]; exact inner_zero_left _
  rw [Finset.sum_eq_zero fun u _ => hpert u, zero_div, add_zero]
  change vanillaSubsetMargin tanhSetting tanhCleanPool 0 1 θ = _
  rw [vanillaSubsetMargin_comp_proto tanhSetting tanhCleanPool tanhProto tanhProtoX
      (fun _ _ => rfl) 0 1 θ]
  have hc := tanh_cleanPool_counts
  rw [hc.1, Fin.sum_univ_three, hc.2.1, hc.2.2.1, hc.2.2.2,
    tanh_proto_logits_diff_eq θ 0, tanh_proto_logits_diff_eq θ 1]
  norm_num

lemma tanh_m_noisy_eq (θ : VanillaParams tanhSetting.model) :
    tanhArch.m_noisy_of θ = -tanhProtoMargin θ 0 := by
  dsimp [VanillaStageArchitecture.m_noisy_of, tanhArch, vanillaSubsetMargin, tanhNoisyPool]
  rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, div_one]
  have hp255 : tanhProto ⟨255, by decide⟩ = 2 := by rw [tanh_proto_2_iff]
  change vanillaLogits tanhSetting.model θ (tanhProtoX (tanhProto ⟨255, by decide⟩)) 1 -
    vanillaLogits tanhSetting.model θ (tanhProtoX (tanhProto ⟨255, by decide⟩)) 0 = _
  rw [hp255]
  have hdiff := tanh_proto_logits_diff_eq θ 2
  have hm2 : tanhProtoMargin θ 2 = tanhProtoMargin θ 0 := rfl
  linarith

lemma tanh_ceLogitGrad_eq (θ : VanillaParams tanhSetting.model) (p : Fin 3) :
    vanillaCELogitGrad (vanillaLogits tanhSetting.model θ (tanhProtoX p)) (tanhProtoY p) =
      fun c => if c = 0 then tanhProtoSignedQ θ p else -tanhProtoSignedQ θ p := by
  set z := vanillaLogits tanhSetting.model θ (tanhProtoX p)
  have hdiff : z 0 - z 1 = tanhProtoMargin θ p := tanh_proto_logits_diff_eq θ p
  have hsum_eq : ∑ k : Fin 2, Real.exp (z k) = Real.exp (z 0) + Real.exp (z 1) := Fin.sum_univ_two _
  funext c
  dsimp [vanillaCELogitGrad, vanillaSoftmax, tanhProtoY, tanhProtoSignedQ, tanhProtoQ]
  rw [hsum_eq]
  by_cases hp2 : p.val = 2
  · have hp2_fin : p = 2 := Fin.ext hp2
    have h1 : z 1 = -tanhProtoMargin θ 2 + z 0 := by rw [← hp2_fin]; linarith
    simp only [hp2, ↓reduceIte]
    rcases witness_fin2_cases c with rfl | rfl <;>
      · simp only [Fin.reduceEq, ↓reduceIte, sub_zero]; rw [h1, Real.exp_add]
        have he0 : Real.exp (z 0) ≠ 0 := Real.exp_ne_zero _
        have hp1 : 1 + Real.exp (-tanhProtoMargin θ 2) ≠ 0 := by positivity
        have hden' : Real.exp (z 0) + Real.exp (-tanhProtoMargin θ 2) * Real.exp (z 0) ≠ 0 := by positivity
        field_simp [he0, hp1, hden']; try ring
  · have h0 : z 0 = tanhProtoMargin θ p + z 1 := by linarith
    simp only [hp2, ↓reduceIte]
    rcases witness_fin2_cases c with rfl | rfl <;>
      · simp only [↓reduceIte, Fin.reduceEq, sub_zero]; rw [h0, Real.exp_add]
        have he1 : Real.exp (z 1) ≠ 0 := Real.exp_ne_zero _
        have hp1 : 1 + Real.exp (tanhProtoMargin θ p) ≠ 0 := by positivity
        have hden' : Real.exp (tanhProtoMargin θ p) * Real.exp (z 1) + Real.exp (z 1) ≠ 0 := by positivity
        field_simp [he1, hp1, hden']; ring

private lemma tanh_backpropGrad_anti (θ : VanillaParams tanhSetting.model) (p : Fin 3) (a : ℝ) :
    vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhProtoX p)
      (fun c => if c = 0 then a else -a)) = a • tanhProtoMarginGrad θ p := by
  have hpre : ∀ j, vanillaPreactivations tanhSetting.model θ (tanhProtoX p) 0 j = tanhProtoZ0 θ j p := fun j => by
    dsimp [vanillaPreactivations, dotProduct, tanhProtoZ0]; rw [Fin.sum_univ_two]; rfl
  have ha1 : ∀ j, vanillaActivations tanhSetting.model θ (tanhProtoX p) 1 j = tanhProtoH0 θ j p := fun j => by
    erw [twoLayer_activations_1 tanhSetting.model Nat.zero_lt_one θ (tanhProtoX p) j]
    have hdot : ((θ 0).W j ⬝ᵥ tanhProtoX p) + (θ 0).b j = tanhProtoZ0 θ j p := by
      dsimp [dotProduct, tanhProtoZ0]; rw [Fin.sum_univ_two]
    rw [hdot]; rfl
  have hδ1 : ∀ c, vanillaBackpropSensitivities tanhSetting.model θ (tanhProtoX p)
      (fun c => if c = 0 then a else -a) 1 c = if c = 0 then a else -a := fun c =>
    twoLayer_backprop_1 tanhSetting.model θ (tanhProtoX p) _ c
  have hδ0 : ∀ j, vanillaBackpropSensitivities tanhSetting.model θ (tanhProtoX p)
      (fun c => if c = 0 then a else -a) 0 j =
      a * (tanhReadoutDiff θ j * tanhProtoS0 θ j p) := fun j => by
    erw [twoLayer_backprop_0 tanhSetting.model Nat.zero_lt_one θ (tanhProtoX p) _ j, hpre j]
    have hderiv : tanhSetting.model.activation.deriv (tanhProtoZ0 θ j p) = tanhProtoS0 θ j p := rfl
    rw [hderiv]; dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    erw [Fin.sum_univ_two, hδ1 0, hδ1 1]; dsimp [tanhReadoutDiff]; ring
  ext ⟨i, s⟩
  have hi_lt := i.isLt; dsimp [tanhSetting, tanhModel] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j
    · change vanillaBackpropSensitivities _ _ _ _ 0 j * vanillaActivations _ _ _ 0 k = _
      rw [hδ0 j, twoLayer_activations_0]; dsimp [tanhProtoMarginGrad]; ring
    · change vanillaBackpropSensitivities _ _ _ _ 0 j = _
      rw [hδ0 j]; dsimp [tanhProtoMarginGrad]
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · change vanillaBackpropSensitivities _ _ _ _ 1 c * vanillaActivations _ _ _ 1 j = _
      rw [hδ1 c, ha1 j]; dsimp [tanhProtoMarginGrad]; split_ifs <;> ring
    · have h_lhs : (vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhProtoX p)
            (fun c => if c = 0 then a else -a))) ⟨1, Sum.inr c⟩ =
          vanillaBackpropSensitivities tanhSetting.model θ (tanhProtoX p)
            (fun c => if c = 0 then a else -a) 1 c := rfl
      rw [h_lhs, hδ1 c, PiLp.smul_apply, smul_eq_mul]
      dsimp [tanhProtoMarginGrad]
      rcases witness_fin2_cases c with rfl | rfl <;> simp

lemma tanh_sampleCEGrad_eq_smul_protoGrad (θ : VanillaParams tanhSetting.model) (u : Fin 256) :
    vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ) =
      tanhProtoSignedQ θ (tanhProto u) • tanhProtoMarginGrad θ (tanhProto u) := by
  dsimp [vanillaSampleCEGrad]
  change vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhProtoX (tanhProto u))
    (vanillaCELogitGrad (vanillaLogits tanhSetting.model θ (tanhProtoX (tanhProto u)))
      (tanhProtoY (tanhProto u)))) = _
  rw [tanh_ceLogitGrad_eq θ (tanhProto u)]
  exact tanh_backpropGrad_anti θ (tanhProto u) _

/-! ## Section 4: Closed-Form Margin Gradients, Segment Bounds & `.tanh` Smoothness (`hseg_smooth`) -/

lemma tanh_corridorLogitGrad_diff_eq (θ : VanillaParams tanhSetting.model) (p : Fin 3) :
    corridorLogitGrad tanhSetting.model θ (tanhProtoX p) 0 -
      corridorLogitGrad tanhSetting.model θ (tanhProtoX p) 1 =
      tanhProtoMarginGrad θ p := by
  have heq := tanh_backpropGrad_anti θ p 1
  rw [one_smul] at heq
  rw [← heq]
  have hδ1 : ∀ (δ : Fin 2 → ℝ) (c : Fin 2),
      vanillaBackpropSensitivities tanhSetting.model θ (tanhProtoX p) δ 1 c = δ c := fun δ c =>
    twoLayer_backprop_1 tanhSetting.model θ (tanhProtoX p) δ c
  have hδ0 : ∀ (δ : Fin 2 → ℝ) (j : Fin 2),
      vanillaBackpropSensitivities tanhSetting.model θ (tanhProtoX p) δ 0 j =
        ((θ 1).W 0 j * δ 0 + (θ 1).W 1 j * δ 1) * tanhProtoS0 θ j p := fun δ j => by
    erw [twoLayer_backprop_0 tanhSetting.model Nat.zero_lt_one θ (tanhProtoX p) δ j]
    have hpre : vanillaPreactivations tanhSetting.model θ (tanhProtoX p) 0 j = tanhProtoZ0 θ j p := by
      dsimp [vanillaPreactivations, dotProduct, tanhProtoZ0]; rw [Fin.sum_univ_two]; rfl
    have hderiv : tanhSetting.model.activation.deriv (tanhProtoZ0 θ j p) = tanhProtoS0 θ j p := rfl
    erw [hpre, hderiv]; dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    erw [Fin.sum_univ_two, hδ1 δ 0, hδ1 δ 1]; ring
  ext ⟨i, s⟩
  have hi_lt := i.isLt; dsimp [tanhSetting, tanhModel] at hi_lt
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
          (vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhProtoX p) δ)) ⟨1, Sum.inr c⟩ =
            vanillaBackpropSensitivities tanhSetting.model θ (tanhProtoX p) δ 1 c := fun _ => rfl
      unfold corridorLogitGrad
      rw [PiLp.sub_apply, h_lhs, h_lhs, h_lhs, hδ1, hδ1, hδ1]
      rcases witness_fin2_cases c with rfl | rfl <;> simp

lemma tanh_corridorStageMarginGrad_eq (θ : VanillaParams tanhSetting.model) :
    corridorStageMarginGrad tanhArch 0 θ = tanhGradM θ := by
  have hpert0 : ∀ u : Fin 256,
      corridorCoarsePerturbGradW tanhSetting.model.activation (tanhArch.w_bar 0) (tanhArch.u_coarse 0)
        (tanhArch.v₀ 0) (tanhArch.Δv 0) (tanhArch.Δw_of 0 θ)
        (vanillaDatasetInputEuclid tanhSetting u) = 0 := fun _ => by
    dsimp [corridorCoarsePerturbGradW, tanhArch]
    simp only [inner_zero_left, zero_mul, sub_self, zero_smul]
  dsimp [corridorStageMarginGrad]
  simp only [hpert0, PiLp.zero_apply, zero_smul, Finset.sum_const_zero, smul_zero, add_zero]
  change corridorSubsetMarginGrad tanhSetting tanhCleanPool 0 1 θ = tanhGradM θ
  dsimp [corridorSubsetMarginGrad]
  rw [Finset.sum_congr rfl (fun u _ => tanh_corridorLogitGrad_diff_eq θ (tanhProto u)),
    sum_comp_proto_on tanhCleanPool tanhProto (fun p => tanhProtoMarginGrad θ p)]
  have hc := tanh_cleanPool_counts
  rw [hc.1, Fin.sum_univ_three, hc.2.1, hc.2.2.1, hc.2.2.2]
  simp_rw [← Nat.cast_smul_eq_nsmul ℝ]
  ext ⟨i, s⟩
  simp only [PiLp.smul_apply, PiLp.add_apply, smul_eq_mul, Nat.cast_zero, zero_mul, add_zero]
  dsimp [tanhGradM]
  norm_num; ring

lemma tanh_corridorSubsetMarginGrad_noisy_eq (θ : VanillaParams tanhSetting.model) :
    corridorSubsetMarginGrad tanhSetting tanhNoisyPool 1 0 θ = tanhGradMNoisy θ := by
  dsimp [corridorSubsetMarginGrad, tanhNoisyPool]
  rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, inv_one, one_smul]
  have hp255 : tanhProto ⟨255, by decide⟩ = 2 := by rw [tanh_proto_2_iff]
  change corridorLogitGrad tanhSetting.model θ (tanhProtoX (tanhProto ⟨255, by decide⟩)) 1 -
      corridorLogitGrad tanhSetting.model θ (tanhProtoX (tanhProto ⟨255, by decide⟩)) 0 = _
  rw [hp255, ← neg_sub, tanh_corridorLogitGrad_diff_eq θ 2]

lemma tanh_seg_coords {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ)
    (B : Fin 64 → Fin 256) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    let θt := stepSegmentPoint tanhSetting θ B t
    (∀ j : Fin 2, 1 / 100 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 73 / 100) ∧
    (∀ j : Fin 2, -1 / 50 ≤ (θt 0).W j 1 ∧ (θt 0).W j 1 ≤ 1 / 50) ∧
    (∀ j : Fin 2, 7 / 100 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 37 / 50) ∧
    (∀ j : Fin 2, 9 / 10 ≤ tanhReadoutDiff θt j ∧ tanhReadoutDiff θt j ≤ 8 / 5) ∧
    (∀ c : Fin 2, -11 / 25 ≤ (θt 1).b c ∧ (θt 1).b c ≤ 11 / 25) ∧
    (∀ (j : Fin 2) (p : Fin 3), 3 / 40 ≤ tanhProtoZ0 θt j p ∧ tanhProtoZ0 θt j p ≤ 83 / 50) := by
  intro θt
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have havg : ∀ {idx : VanillaParamIdx tanhSetting.model} {C : ℝ},
      (∀ u : Fin 256, |vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ) idx| ≤ C) →
      |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) idx| ≤ C := fun {idx C} hf => by
    have hid : vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) idx =
        (64 : ℝ)⁻¹ * ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ) idx := by
      rcases idx with ⟨i, ⟨r, c⟩ | r⟩
      · change (64 : ℝ)⁻¹ * ∑ m : Fin 64,
            (vanillaSampleCEGrad tanhSetting (B m) (euclidToVanillaParams (vanillaParamsToEuclid θ)) i).W r c = _
        rw [hθ_rt]; rfl
      · change (64 : ℝ)⁻¹ * ∑ m : Fin 64,
            (vanillaSampleCEGrad tanhSetting (B m) (euclidToVanillaParams (vanillaParamsToEuclid θ)) i).b r = _
        rw [hθ_rt]; rfl
    rw [hid, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
    calc (64 : ℝ)⁻¹ * |∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ) idx|
        ≤ (64 : ℝ)⁻¹ * ∑ m : Fin 64, |vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ) idx| :=
          mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
      _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
      _ = C := by simp
  have hs0_bd : ∀ (j : Fin 2) (u : Fin 256), |tanhProtoS0 θ j (tanhProto u)| ≤ 1 := fun j u => by
    have hr := witness_tanh_deriv_range (tanhProtoZ0 θ j (tanhProto u))
    dsimp [tanhProtoS0, tanhProtoH0]; rw [abs_le]; constructor <;> linarith [hr.1, hr.2]
  have hgW0_0 : ∀ j : Fin 2, |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩| ≤ 2 := fun j =>
    havg fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad θ u, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ (tanhProto u)| * |tanhReadoutDiff θ j * tanhProtoS0 θ j (tanhProto u) * tanhProtoX (tanhProto u) 0| ≤ _
      rw [abs_mul, abs_mul]
      have hd := tanh_box_readoutDiff hb j
      have hd_abs : |tanhReadoutDiff θ j| ≤ 101 / 64 := abs_le.mpr ⟨by linarith, by linarith⟩
      have hx0 : |tanhProtoX (tanhProto u) 0| ≤ 5 / 4 := by
        dsimp [tanhProtoX]; split_ifs <;> simp only [Matrix.cons_val_zero] <;> rw [abs_le] <;> constructor <;> norm_num
      have h1 : |tanhReadoutDiff θ j| * |tanhProtoS0 θ j (tanhProto u)| ≤ 101 / 64 :=
        (mul_le_mul hd_abs (hs0_bd j u) (abs_nonneg _) (by norm_num)).trans_eq (mul_one _)
      have h2 : |tanhReadoutDiff θ j| * |tanhProtoS0 θ j (tanhProto u)| * |tanhProtoX (tanhProto u) 0| ≤ 2 :=
        (mul_le_mul h1 hx0 (abs_nonneg _) (by norm_num)).trans (by norm_num)
      exact (mul_le_mul (tanh_signedQ_abs_le_one _ _) h2 (by positivity) zero_le_one).trans_eq (one_mul _)
  have hgW0_1 : ∀ j : Fin 2, |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 1)⟩| ≤ 1 / 40 := fun j =>
    havg fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad θ u, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ (tanhProto u)| * |tanhReadoutDiff θ j * tanhProtoS0 θ j (tanhProto u) * tanhProtoX (tanhProto u) 1| ≤ _
      rw [abs_mul, abs_mul]
      have hd := tanh_box_readoutDiff hb j
      have hd_abs : |tanhReadoutDiff θ j| ≤ 101 / 64 := abs_le.mpr ⟨by linarith, by linarith⟩
      have hx1 : |tanhProtoX (tanhProto u) 1| ≤ 1 / 64 := by
        dsimp [tanhProtoX]; split_ifs <;> simp only [Matrix.cons_val_one] <;> rw [abs_le] <;> constructor <;> norm_num
      have h1 : |tanhReadoutDiff θ j| * |tanhProtoS0 θ j (tanhProto u)| ≤ 101 / 64 :=
        (mul_le_mul hd_abs (hs0_bd j u) (abs_nonneg _) (by norm_num)).trans_eq (mul_one _)
      have h2 : |tanhReadoutDiff θ j| * |tanhProtoS0 θ j (tanhProto u)| * |tanhProtoX (tanhProto u) 1| ≤ 1 / 40 :=
        (mul_le_mul h1 hx1 (abs_nonneg _) (by norm_num)).trans (by norm_num)
      exact (mul_le_mul (tanh_signedQ_abs_le_one _ _) h2 (by positivity) zero_le_one).trans_eq (one_mul _)
  have hgb0 : ∀ j : Fin 2, |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩| ≤ 8 / 5 := fun j =>
    havg fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad θ u, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ (tanhProto u)| * |tanhReadoutDiff θ j * tanhProtoS0 θ j (tanhProto u)| ≤ _
      rw [abs_mul]
      have hd := tanh_box_readoutDiff hb j
      have hd_abs : |tanhReadoutDiff θ j| ≤ 101 / 64 := abs_le.mpr ⟨by linarith, by linarith⟩
      have h1 : |tanhReadoutDiff θ j| * |tanhProtoS0 θ j (tanhProto u)| ≤ 8 / 5 :=
        (mul_le_mul hd_abs (hs0_bd j u) (abs_nonneg _) (by norm_num)).trans (by norm_num)
      exact (mul_le_mul (tanh_signedQ_abs_le_one _ _) h1 (by positivity) zero_le_one).trans_eq (one_mul _)
  have hgW1 : ∀ c j : Fin 2, |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩| ≤ 1 := fun c j =>
    havg fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad θ u, PiLp.smul_apply, smul_eq_mul, abs_mul]
      have hh_abs : |tanhProtoH0 θ j (tanhProto u)| ≤ 1 := (witness_tanh_abs_lt_one _).le
      change |tanhProtoSignedQ θ (tanhProto u)| *
        |if c = 0 then tanhProtoH0 θ j (tanhProto u) else -tanhProtoH0 θ j (tanhProto u)| ≤ _
      exact (mul_le_mul (tanh_signedQ_abs_le_one _ _) (by split_ifs <;> [exact hh_abs; rwa [abs_neg]])
        (abs_nonneg _) zero_le_one).trans_eq (one_mul _)
  have hgb1 : ∀ c : Fin 2, |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inr c⟩| ≤ 1 := fun c =>
    havg fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad θ u, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ (tanhProto u)| * |(if c = 0 then (1 : ℝ) else (-1 : ℝ))| ≤ _
      have h1 : |(if c = 0 then (1 : ℝ) else (-1 : ℝ))| ≤ 1 := by split_ifs <;> norm_num
      exact (mul_le_mul (tanh_signedQ_abs_le_one _ _) h1 (abs_nonneg _) zero_le_one).trans_eq (one_mul _)
  have hstep : ∀ (x₀ g G : ℝ), |g| ≤ G →
      x₀ - (1 / 200 : ℝ) * G ≤ x₀ - t * (1 / 200 : ℝ) * g ∧
      x₀ - t * (1 / 200 : ℝ) * g ≤ x₀ + (1 / 200 : ℝ) * G := fun x₀ g G hG => by
    have h1 := (abs_le.mp hG).1; have h2 := (abs_le.mp hG).2; constructor <;> nlinarith
  have hsc : ∀ idx : VanillaParamIdx tanhSetting.model,
      vanillaParamsToEuclid θt idx =
        vanillaParamsToEuclid θ idx -
          t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) idx := fun idx => by
    dsimp [θt, stepSegmentPoint, tanhSetting, tanhOpt]; rw [toEuclid_ofEuclid, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  have hW0_0 : ∀ j : Fin 2, 1 / 100 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 73 / 100 := fun j => by
    have hs := hstep ((θ 0).W j 0) _ _ (hgW0_0 j)
    have hce := hsc ⟨0, Sum.inl (j, 0)⟩
    change (θt 0).W j 0 = (θ 0).W j 0 - t * (1 / 200 : ℝ) * _ at hce
    rw [hce]; constructor <;> linarith [(hb.hW0_0 j).1, (hb.hW0_0 j).2, hs.1, hs.2]
  have hW0_1 : ∀ j : Fin 2, -1 / 50 ≤ (θt 0).W j 1 ∧ (θt 0).W j 1 ≤ 1 / 50 := fun j => by
    have hs := hstep ((θ 0).W j 1) _ _ (hgW0_1 j)
    have hce := hsc ⟨0, Sum.inl (j, 1)⟩
    change (θt 0).W j 1 = (θ 0).W j 1 - t * (1 / 200 : ℝ) * _ at hce
    rw [hce]; constructor <;> linarith [(hb.hW0_1 j).1, (hb.hW0_1 j).2, hs.1, hs.2]
  have hb0 : ∀ j : Fin 2, 7 / 100 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 37 / 50 := fun j => by
    have hs := hstep ((θ 0).b j) _ _ (hgb0 j)
    have hce := hsc ⟨0, Sum.inr j⟩
    change (θt 0).b j = (θ 0).b j - t * (1 / 200 : ℝ) * _ at hce
    rw [hce]; constructor <;> linarith [(hb.hb0 j).1, (hb.hb0 j).2, hs.1, hs.2]
  have hd : ∀ j : Fin 2, 9 / 10 ≤ tanhReadoutDiff θt j ∧ tanhReadoutDiff θt j ≤ 8 / 5 := fun j => by
    have hs0 := hstep ((θ 1).W 0 j) _ _ (hgW1 0 j); have hs1 := hstep ((θ 1).W 1 j) _ _ (hgW1 1 j)
    have hc0 := hsc ⟨1, Sum.inl (0, j)⟩; have hc1 := hsc ⟨1, Sum.inl (1, j)⟩
    change (θt 1).W 0 j = (θ 1).W 0 j - t * (1 / 200 : ℝ) * _ at hc0
    change (θt 1).W 1 j = (θ 1).W 1 j - t * (1 / 200 : ℝ) * _ at hc1
    dsimp [tanhReadoutDiff]; rw [hc0, hc1]
    constructor <;> linarith [(hb.hW1_0 j).1, (hb.hW1_0 j).2, (hb.hW1_1 j).1, (hb.hW1_1 j).2, hs0.1, hs0.2, hs1.1, hs1.2]
  have hb1 : ∀ c : Fin 2, -11 / 25 ≤ (θt 1).b c ∧ (θt 1).b c ≤ 11 / 25 := fun c => by
    have hs := hstep ((θ 1).b c) _ _ (hgb1 c)
    have hce := hsc ⟨1, Sum.inr c⟩
    change (θt 1).b c = (θ 1).b c - t * (1 / 200 : ℝ) * _ at hce
    rw [hce]
    rcases witness_fin2_cases c with rfl | rfl <;> constructor <;>
      linarith [hb.hb1_0.1, hb.hb1_0.2, hb.hb1_1.1, hb.hb1_1.2, hs.1, hs.2]
  have hz : ∀ (j : Fin 2) (p : Fin 3), 3 / 40 ≤ tanhProtoZ0 θt j p ∧ tanhProtoZ0 θt j p ≤ 83 / 50 := fun j p => by
    dsimp [tanhProtoZ0, tanhProtoX]
    split_ifs <;> simp only [Matrix.cons_val_zero, Matrix.cons_val_one] <;>
      constructor <;> linarith [(hW0_0 j).1, (hW0_0 j).2, (hW0_1 j).1, (hW0_1 j).2, (hb0 j).1, (hb0 j).2]
  exact ⟨hW0_0, hW0_1, hb0, hd, hb1, hz⟩

lemma tanh_hseg_smooth (s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (B : Fin 64 → Fin 256) (t : ℝ)
    (_hcorr : tanhArch.StageCorridor s θ) (_ht0 : 0 ≤ t) (_ht1 : t ≤ 1) :
    (∀ u : Fin 256, VanillaSmoothAt tanhSetting.model (stepSegmentPoint tanhSetting θ B t) (tanhX u)) ∧
    (∀ u : Fin 256, tanhSetting.model.activation = .tanh ∨
      (inner ℝ (tanhArch.w_bar s + tanhArch.Δw_of s (stepSegmentPoint tanhSetting θ B t))
          (vanillaDatasetInputEuclid tanhSetting u) ≠ 0 ∧
        inner ℝ (tanhArch.w_bar s - tanhArch.Δw_of s (stepSegmentPoint tanhSetting θ B t))
          (vanillaDatasetInputEuclid tanhSetting u) ≠ 0)) :=
  ⟨fun _ => Or.inl rfl, fun _ => Or.inl rfl⟩

end
end
end Paper.CoherentFitting
