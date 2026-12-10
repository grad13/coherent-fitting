module

public import Paper.Witnesses.ThreeClassNoisyReLU.BallBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.LayoutAndCCAlloc — Layout, CC Allocation & Step Logit Differences
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

abbrev witness2Layout : StageCopyLayout witness2Setting.model 1 1 2 :=
  twoLayer_k2_layout witness2Setting.model rfl

lemma witness2Layout_ℓ0 : ∀ s : Fin 1, (witness2Layout.ℓ s).val = 0 :=
  twoLayer_k2_layout_ℓ0 witness2Setting.model rfl

lemma witness2_ccAlloc_bounds
    (θ : VanillaParams witness2Setting.model)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18) :
    let a := vanillaCCAlloc witness2Setting witness2Layout 0 θ 0
    (207 / 10 ^ 17 : ℝ) ≤ a 0 - 1 / 2 ∧ a 0 - 1 / 2 ≤ (209 / 10 ^ 17 : ℝ) := by
  intro a
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0) idx| ≤
      1 / 10 ^ 18 := witness2Param_coord_abs_le hsub
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  have hw1_20 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 0)⟩)
  have hw1_21 := abs_le.mp (hcoord ⟨1, Sum.inl (2, 1)⟩)
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 18 at hw1_00
  change -(1 / 10 ^ 18) ≤ (θ 1).W 0 1 - 1 ∧ (θ 1).W 0 1 - 1 ≤ 1 / 10 ^ 18 at hw1_01
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 0 - 1 / 20 ∧ (θ 1).W 1 0 - 1 / 20 ≤ 1 / 10 ^ 18 at hw1_10
  change -(1 / 10 ^ 18) ≤ (θ 1).W 1 1 - (-(1 / 20)) ∧ (θ 1).W 1 1 - (-(1 / 20)) ≤ 1 / 10 ^ 18 at hw1_11
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ∧
    (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ≤ 1 / 10 ^ 18 at hw1_20
  change -(1 / 10 ^ 18) ≤ (θ 1).W 2 1 - 129 / 125 ∧ (θ 1).W 2 1 - 129 / 125 ≤ 1 / 10 ^ 18 at hw1_21
  set vsum := vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0
  have hvsum_sq :
      ‖vsum‖ ^ 2 = ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 +
        ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2 + ((θ 1).W 2 0 + (θ 1).W 2 1) ^ 2 := by
    rw [witnessEuclid_norm_sq]
    change ∑ i : Fin 3, vsum.ofLp i ^ 2 = _
    rw [Fin.sum_univ_three]
    dsimp [vsum, vanillaStageBlockOutSum, vanillaLayerOutCol, witness2Layout, twoLayer_k2_layout]
    rw [Fin.sum_univ_two]
    simp only [PiLp.add_apply]
  have hvsum_sq_bd : (8260 / 1000 : ℝ) ≤ ‖vsum‖ ^ 2 ∧ ‖vsum‖ ^ 2 ≤ (8261 / 1000 : ℝ) := by
    have hs0 : ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 ∈
        Set.Icc ((2 - 2 / 10 ^ 18 : ℝ) ^ 2) ((2 + 2 / 10 ^ 18 : ℝ) ^ 2) := by
      have ha1 : (2 - 2 / 10 ^ 18 : ℝ) ≤ (θ 1).W 0 0 + (θ 1).W 0 1 := by linarith [hw1_00.1, hw1_01.1]
      have ha2 : (θ 1).W 0 0 + (θ 1).W 0 1 ≤ (2 + 2 / 10 ^ 18 : ℝ) := by linarith [hw1_00.2, hw1_01.2]
      exact ⟨pow_le_pow_left₀ (by norm_num) ha1 2,
        pow_le_pow_left₀ (by linarith [ha1]) ha2 2⟩
    have hs1 : ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2 ∈ Set.Icc (0 : ℝ) ((2 / 10 ^ 18 : ℝ) ^ 2) := by
      have ha : |(θ 1).W 1 0 + (θ 1).W 1 1| ≤ 2 / 10 ^ 18 := by
        rw [abs_le]; constructor <;> linarith [hw1_10.1, hw1_10.2, hw1_11.1, hw1_11.2]
      exact ⟨sq_nonneg _, by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) ha 2⟩
    have hs2 : ((θ 1).W 2 0 + (θ 1).W 2 1) ^ 2 ∈
        Set.Icc ((258 / 125 : ℝ) ^ 2) ((258 / 125 + 1 / 10 ^ 12 : ℝ) ^ 2) := by
      have ha1 : (258 / 125 : ℝ) ≤ (θ 1).W 2 0 + (θ 1).W 2 1 := by linarith [hw1_20.1, hw1_21.1]
      have ha2 : (θ 1).W 2 0 + (θ 1).W 2 1 ≤ (258 / 125 + 1 / 10 ^ 12 : ℝ) := by linarith [hw1_20.2, hw1_21.2]
      exact ⟨pow_le_pow_left₀ (by norm_num) ha1 2,
        pow_le_pow_left₀ (by linarith [ha1]) ha2 2⟩
    rw [hvsum_sq]
    have hnum_lo : (8260 / 1000 : ℝ) ≤ (2 - 2 / 10 ^ 18 : ℝ) ^ 2 + 0 + (258 / 125 : ℝ) ^ 2 := by norm_num
    have hnum_hi : (2 + 2 / 10 ^ 18 : ℝ) ^ 2 + (2 / 10 ^ 18 : ℝ) ^ 2 + (258 / 125 + 1 / 10 ^ 12 : ℝ) ^ 2 ≤
        (8261 / 1000 : ℝ) := by norm_num
    exact ⟨hnum_lo.trans (add_le_add (add_le_add hs0.1 hs1.1) hs2.1),
      (add_le_add (add_le_add hs0.2 hs1.2) hs2.2).trans hnum_hi⟩
  have hvsum_ne : ‖vsum‖ ≠ 0 := by
    intro h0; rw [h0, zero_pow (by norm_num)] at hvsum_sq_bd; linarith
  have ha0_eq :
      a 0 - 1 / 2 =
        (((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) +
          ((θ 1).W 2 0 ^ 2 - (θ 1).W 2 1 ^ 2)) / (2 * ‖vsum‖ ^ 2) := by
    have h := witness_k2_ccAlloc_diff_half witness2Setting witness2Layout θ hvsum_ne
    change a 0 - 1 / 2 =
      (∑ r : Fin 3, ((θ 1).W r 0 ^ 2 - (θ 1).W r 1 ^ 2)) / (2 * ‖vsum‖ ^ 2) at h
    rw [Fin.sum_univ_three] at h
    exact h
  have hdiff_sq_bd :
      (343 / 10 ^ 16 : ℝ) ≤
        ((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) +
          ((θ 1).W 2 0 ^ 2 - (θ 1).W 2 1 ^ 2) ∧
      ((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) +
          ((θ 1).W 2 0 ^ 2 - (θ 1).W 2 1 ^ 2) ≤
        (345 / 10 ^ 16 : ℝ) := by
    have h0 : |((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2)| ≤ 1 / 10 ^ 17 := by
      rw [show (θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2 =
        ((θ 1).W 0 0 - (θ 1).W 0 1) * ((θ 1).W 0 0 + (θ 1).W 0 1) by ring, abs_mul]
      have ha : |(θ 1).W 0 0 - (θ 1).W 0 1| ≤ 2 / 10 ^ 18 := by
        rw [abs_le]; constructor <;> linarith
      have hb : |(θ 1).W 0 0 + (θ 1).W 0 1| ≤ 3 := by
        rw [abs_le]; constructor <;> linarith
      exact (mul_le_mul ha hb (abs_nonneg _) (by positivity)).trans (by norm_num)
    have h1 : |((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2)| ≤ 1 / 10 ^ 18 := by
      rw [show (θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2 =
        ((θ 1).W 1 0 + (θ 1).W 1 1) * ((θ 1).W 1 0 - (θ 1).W 1 1) by ring, abs_mul]
      have ha : |(θ 1).W 1 0 + (θ 1).W 1 1| ≤ 2 / 10 ^ 18 := by
        rw [abs_le]; constructor <;> linarith
      have hb : |(θ 1).W 1 0 - (θ 1).W 1 1| ≤ 1 / 5 := by
        rw [abs_le]; constructor <;> linarith
      exact (mul_le_mul ha hb (abs_nonneg _) (by positivity)).trans (by norm_num)
    have h2 : (3439 / 10 ^ 17 : ℝ) ≤ (θ 1).W 2 0 ^ 2 - (θ 1).W 2 1 ^ 2 ∧
        (θ 1).W 2 0 ^ 2 - (θ 1).W 2 1 ^ 2 ≤ (3441 / 10 ^ 17 : ℝ) := by
      have ha : (θ 1).W 2 0 - (θ 1).W 2 1 ∈
          Set.Icc (1 / (6 * 10 ^ 13) - 2 / 10 ^ 18 : ℝ) (1 / (6 * 10 ^ 13) + 2 / 10 ^ 18) :=
        ⟨by linarith, by linarith⟩
      have hb : (θ 1).W 2 0 + (θ 1).W 2 1 ∈
          Set.Icc (258 / 125 : ℝ) (258 / 125 + 1 / 10 ^ 12) :=
        ⟨by linarith, by linarith⟩
      rw [show (θ 1).W 2 0 ^ 2 - (θ 1).W 2 1 ^ 2 =
        ((θ 1).W 2 0 - (θ 1).W 2 1) * ((θ 1).W 2 0 + (θ 1).W 2 1) by ring]
      constructor
      · exact (by norm_num : (3439 / 10 ^ 17 : ℝ) ≤ (1 / (6 * 10 ^ 13) - 2 / 10 ^ 18) * (258 / 125)).trans
          (mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1]))
      · exact (mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by norm_num)).trans (by norm_num)
    have h0' := abs_le.mp h0
    have h1' := abs_le.mp h1
    constructor <;> linarith
  constructor
  · rw [ha0_eq, le_div_iff₀ (by linarith [hvsum_sq_bd.1])]
    have hnum : (207 / 10 ^ 17 : ℝ) * (2 * (8261 / 1000)) ≤ (343 / 10 ^ 16 : ℝ) := by norm_num
    have hv : (207 / 10 ^ 17 : ℝ) * (2 * ‖vsum‖ ^ 2) ≤ (207 / 10 ^ 17 : ℝ) * (2 * (8261 / 1000)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hvsum_sq_bd.2 (by norm_num)) (by norm_num)
    exact (hv.trans hnum).trans hdiff_sq_bd.1
  · rw [ha0_eq, div_le_iff₀ (by linarith [hvsum_sq_bd.1])]
    have hnum : (345 / 10 ^ 16 : ℝ) ≤ (209 / 10 ^ 17 : ℝ) * (2 * (8260 / 1000)) := by norm_num
    have hv : (209 / 10 ^ 17 : ℝ) * (2 * (8260 / 1000)) ≤ (209 / 10 ^ 17 : ℝ) * (2 * ‖vsum‖ ^ 2) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hvsum_sq_bd.1 (by norm_num)) (by norm_num)
    exact hdiff_sq_bd.2.trans (hnum.trans hv)

lemma witness2_act_lg_at0
    (ϑ : VanillaParams witness2Setting.model) (hϑ : Witness2BallBounds ϑ) (c : Fin 3) :
    vanillaLogits witness2Setting.model ϑ (witness2X 0) c =
      (ϑ 1).W c 0 * witness2Z0 ϑ 0 0 + (ϑ 1).W c 1 * witness2Z0 ϑ 1 0 + (ϑ 1).b c := by
  rw [witness2_activations_2]
  change ∑ i : Fin 2, (ϑ 1).W c i * vanillaActivations witness2Setting.model ϑ (witness2X 0) 1 i +
    (ϑ 1).b c = _
  have hj : ∀ j : Fin 2,
      vanillaActivations witness2Setting.model ϑ (witness2X 0) 1 j = witness2Z0 ϑ j 0 := fun j => by
    rw [witness2_activations_1]
    have hz_eq : ((ϑ 0).W j ⬝ᵥ witness2X 0) + (ϑ 0).b j = witness2Z0 ϑ j 0 := by
      change ∑ i : Fin 1, (ϑ 0).W j i * witness2X 0 i + (ϑ 0).b j = _
      rw [Fin.sum_univ_one]; rfl
    rw [hz_eq]
    exact max_eq_left (lt_of_lt_of_le (by norm_num) (hϑ.hz0_bd j 0).1).le
  rw [Fin.sum_univ_two, hj 0, hj 1]

lemma witness2_step_lg_diff
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hp0 : Witness2BallBounds θ)
    (hp1 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₁ θ))
    (hp2 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₂ θ))
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3)
    (hz_th : ∀ j : Fin 2, |witness2Z0 θ j 0 - 3 / 10| ≤ 1 / 10 ^ 7)
    (c : Fin 3) :
    let η := witness2Setting.opt.η
    let θ₁ := vanillaCESGDStep witness2Setting B₁ θ
    let θ₂ := vanillaCESGDStep witness2Setting B₂ θ
    let lg1 := vanillaLogits witness2Setting.model θ₁ (witness2X 0)
    let lg2 := vanillaLogits witness2Setting.model θ₂ (witness2X 0)
    |lg2 c - lg1 c - η *
      (((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W c 0 * ((21 / 5 : ℝ) ^ 2 + 1) +
       ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W c 1 * ((21 / 5 : ℝ) ^ 2 + 1) +
       ((if c = 0 then (-1 : ℝ) else if c = 1 then 0 else 1) *
         (witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1)))| ≤ 10 * η ^ 2 := by
  intro η θ₁ θ₂ lg1 lg2
  have hx0_eq : witness2X 0 = witness2X 3 := rfl
  have hx0_val : witness2X 0 0 = 21 / 5 := rfl
  let pr : VanillaParams witness2Setting.model → Fin 3 → ℝ := fun ϑ k =>
    vanillaSoftmax (vanillaLogits witness2Setting.model ϑ (witness2X 0)) k
  set d_out0 := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 0)) (witness2Y 0)
  set d_out3 := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 3)) (witness2Y 3)
  set d0_a := Matrix.mulVec (Matrix.transpose (θ 1).W) d_out0
  set d0_b := Matrix.mulVec (Matrix.transpose (θ 1).W) d_out3
  have hg0 := hp0.hg_eq 0
  have hg3 := hp0.hg_eq 3
  have hz1 : ∀ j : Fin 2, witness2Z0 θ₁ j 0 = witness2Z0 θ j 0 - η * (d0_a j * ((21 / 5 : ℝ) ^ 2 + 1)) := fun j => by
    dsimp [θ₁, witness2Z0]
    change ((θ 0).W j 0 - η * (vanillaMiniBatchCEGrad witness2Setting B₁ θ 0).W j 0) * witness2X 0 0 +
      ((θ 0).b j - η * (vanillaMiniBatchCEGrad witness2Setting B₁ θ 0).b j) = _
    rw [witness2_mb_0W, witness2_mb_0b, hact.1,
      (hg0.1 j).1, (hg0.1 j).2, hx0_val]
    ring
  have hz2 : ∀ j : Fin 2, witness2Z0 θ₂ j 0 = witness2Z0 θ j 0 - η * (d0_b j * ((21 / 5 : ℝ) ^ 2 + 1)) := fun j => by
    dsimp [θ₂, witness2Z0]
    change ((θ 0).W j 0 - η * (vanillaMiniBatchCEGrad witness2Setting B₂ θ 0).W j 0) * witness2X 0 0 +
      ((θ 0).b j - η * (vanillaMiniBatchCEGrad witness2Setting B₂ θ 0).b j) = _
    rw [witness2_mb_0W, witness2_mb_0b, hact.2,
      (hg3.1 j).1, (hg3.1 j).2, show witness2X 3 0 = 21 / 5 from rfl, hx0_val]
    ring
  have hw1_1 : ∀ j : Fin 2, (θ₁ 1).W c j = (θ 1).W c j - η * (d_out0 c * witness2Z0 θ j 0) := fun j => by
    change (θ 1).W c j - η * (vanillaMiniBatchCEGrad witness2Setting B₁ θ 1).W c j = _
    rw [witness2_mb_1W, hact.1, hg0.2.1 c j]
  have hw1_2 : ∀ j : Fin 2, (θ₂ 1).W c j = (θ 1).W c j - η * (d_out3 c * witness2Z0 θ j 0) := fun j => by
    change (θ 1).W c j - η * (vanillaMiniBatchCEGrad witness2Setting B₂ θ 1).W c j = _
    rw [witness2_mb_1W, hact.2, hg3.2.1 c j]
    dsimp [witness2Z0]; rw [show witness2X 3 0 = witness2X 0 0 from rfl]
  have hb1_1' : (θ₁ 1).b c = (θ 1).b c - η * d_out0 c := by
    change (θ 1).b c - η * (vanillaMiniBatchCEGrad witness2Setting B₁ θ 1).b c = _
    rw [witness2_mb_1b, hact.1, hg0.2.2 c]
  have hb1_2' : (θ₂ 1).b c = (θ 1).b c - η * d_out3 c := by
    change (θ 1).b c - η * (vanillaMiniBatchCEGrad witness2Setting B₂ θ 1).b c = _
    rw [witness2_mb_1b, hact.2, hg3.2.2 c]
  have hda0 : d_out0 0 = pr θ 0 - 1 := by simp [d_out0, vanillaCELogitGrad, pr, show witness2Y 0 = 0 from rfl]
  have hda1 : d_out0 1 = pr θ 1 := by simp [d_out0, vanillaCELogitGrad, pr, show witness2Y 0 = 0 from rfl]
  have hda2 : d_out0 2 = pr θ 2 := by simp [d_out0, vanillaCELogitGrad, pr, show witness2Y 0 = 0 from rfl]
  have hdb0 : d_out3 0 = pr θ 0 := by simp [d_out3, vanillaCELogitGrad, pr, show witness2Y 3 = 2 from rfl, hx0_eq]
  have hdb1 : d_out3 1 = pr θ 1 := by simp [d_out3, vanillaCELogitGrad, pr, show witness2Y 3 = 2 from rfl, hx0_eq]
  have hdb2 : d_out3 2 = pr θ 2 - 1 := by simp [d_out3, vanillaCELogitGrad, pr, show witness2Y 3 = 2 from rfl, hx0_eq]
  have hd_diff_01 : ∀ j : Fin 2, d0_a j - d0_b j = (θ 1).W 2 j - (θ 1).W 0 j := fun j => by
    dsimp [d0_a, d0_b]
    simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_three, Matrix.transpose_apply,
      hda0, hda1, hda2, hdb0, hdb1, hdb2]
    ring
  have hdout_diff : d_out0 c - d_out3 c = if c = 0 then (-1 : ℝ) else if c = 1 then 0 else 1 := by
    fin_cases c <;> simp [hda0, hda1, hda2, hdb0, hdb1, hdb2]
  have hexact :
      lg2 c - lg1 c =
        η * (((θ 1).W 2 0 - (θ 1).W 0 0) * (θ 1).W c 0 * ((21 / 5 : ℝ) ^ 2 + 1) +
          ((θ 1).W 2 1 - (θ 1).W 0 1) * (θ 1).W c 1 * ((21 / 5 : ℝ) ^ 2 + 1) +
          (if c = 0 then (-1 : ℝ) else if c = 1 then 0 else 1) *
            (witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1)) +
        η ^ 2 * ((d_out3 c * d0_b 0 - d_out0 c * d0_a 0) * witness2Z0 θ 0 0 * ((21 / 5 : ℝ) ^ 2 + 1) +
          (d_out3 c * d0_b 1 - d_out0 c * d0_a 1) * witness2Z0 θ 1 0 * ((21 / 5 : ℝ) ^ 2 + 1)) := by
    dsimp [lg2, lg1]
    rw [witness2_act_lg_at0 θ₂ hp2 c, witness2_act_lg_at0 θ₁ hp1 c, hz1 0, hz1 1, hz2 0, hz2 1,
      hw1_1 0, hw1_1 1, hw1_2 0, hw1_2 1, hb1_1', hb1_2', ← hd_diff_01 0, ← hd_diff_01 1, ← hdout_diff]
    ring
  rw [hexact, add_sub_cancel_left, abs_mul, abs_sq]
  have ha_abs := vanillaCELogitGrad_abs_le_one (vanillaLogits witness2Setting.model θ (witness2X 0)) (witness2Y 0) c
  have hb_abs := vanillaCELogitGrad_abs_le_one (vanillaLogits witness2Setting.model θ (witness2X 3)) (witness2Y 3) c
  have hd0a_abs : ∀ j : Fin 2, |d0_a j| ≤ (1 / 5 : ℝ) := fun j => (hp0.δ0_abs 0 j).trans (by norm_num)
  have hd0b_abs : ∀ j : Fin 2, |d0_b j| ≤ (1 / 5 : ℝ) := fun j => (hp0.δ0_abs 3 j).trans (by norm_num)
  have hz_abs : ∀ j : Fin 2, |witness2Z0 θ j 0| ≤ 1 / 3 := fun j => by
    have h := abs_le.mp (hz_th j); rw [abs_le]; constructor <;> linarith
  have ht : ∀ j : Fin 2,
      |(d_out3 c * d0_b j - d_out0 c * d0_a j) * witness2Z0 θ j 0 * ((21 / 5 : ℝ) ^ 2 + 1)| ≤ 5 := fun j => by
    have h1 : |d_out3 c * d0_b j - d_out0 c * d0_a j| ≤ 2 / 5 := by
      calc |d_out3 c * d0_b j - d_out0 c * d0_a j|
          ≤ |d_out3 c * d0_b j| + |d_out0 c * d0_a j| := abs_sub _ _
        _ ≤ 1 * (1 / 5 : ℝ) + 1 * (1 / 5 : ℝ) := add_le_add
            (witness_abs_mul_le hb_abs (hd0b_abs j) (by norm_num))
            (witness_abs_mul_le ha_abs (hd0a_abs j) (by norm_num))
        _ = 2 / 5 := by ring
    have h2 := witness_abs_mul_le h1 (hz_abs j) (by norm_num)
    exact (witness_abs_mul_le h2 (by rw [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ (21 / 5 : ℝ) ^ 2 + 1)]) (by positivity)).trans (by norm_num)
  have hsum := (abs_add_le _ _).trans (add_le_add (ht 0) (ht 1))
  rw [mul_comm (η ^ 2) _]
  exact mul_le_mul_of_nonneg_right (hsum.trans (by norm_num)) (sq_nonneg η)

end
end
end Paper.CoherentFitting
