module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.Witness1.SetupAndBall
public import Paper.Witnesses.Witness1.MarginAndGrad
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness1.CommutatorSetup — Witness 1 Stage-Copy Layout & Commutator Helpers

Defines `witnessLayout` and proves the CC-allocation, margin-step, and logistic
approximation helpers (`witness_ccAlloc_bounds`, `witness_margin_step_diff`, `witness_comm_perp_q_th`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Concrete `VanillaStageArchitecture` & Four Standing Assumptions (`A1`–`A4`) -/


lemma witness_exp2_bounds :
    (738 / 100 : ℝ) ≤ Real.exp 2 ∧ Real.exp 2 ≤ (740 / 100 : ℝ) := by
  have hexp1_le : Real.exp 1 ≤ 272 / 100 := by
    have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 6) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp1_ge : (2718 / 1000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 7
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  have h2_eq : Real.exp 2 = Real.exp 1 * Real.exp 1 := by
    rw [show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
  rw [h2_eq]
  constructor
  · calc (738 / 100 : ℝ) ≤ (2718 / 1000 : ℝ) * (2718 / 1000 : ℝ) := by norm_num
      _ ≤ Real.exp 1 * Real.exp 1 :=
        mul_le_mul hexp1_ge hexp1_ge (by norm_num) (Real.exp_pos 1).le
  · calc Real.exp 1 * Real.exp 1 ≤ (272 / 100 : ℝ) * (272 / 100 : ℝ) :=
        mul_le_mul hexp1_le hexp1_le (Real.exp_pos 1).le (by norm_num)
      _ ≤ 740 / 100 := by norm_num

lemma witness_q_diff_approx {m m' : ℝ}
    (hm_lo : (738 / 100 : ℝ) ≤ Real.exp m) (_hm_hi : Real.exp m ≤ (740 / 100 : ℝ))
    (hδ : |m' - m| ≤ 1 / 10) :
    let q : ℝ → ℝ := fun x => (1 + Real.exp x)⁻¹
    |q m' - q m + q m * (1 - q m) * (m' - m)| ≤ 3 * (m' - m) ^ 2 := by
  intro q
  set E := Real.exp m
  set δ := m' - m
  have hE_pos : 0 < E := Real.exp_pos m
  have h1E_pos : 0 < 1 + E := by positivity
  have hδ_le : |δ| ≤ 1 / 2 := hδ.trans (by norm_num)
  have herr := abs_le.mp (witness_exp_linear_error hδ_le)
  have hed_lo : 1 / 2 ≤ Real.exp δ := by
    linarith [Real.add_one_le_exp δ, (abs_le.mp hδ).1]
  have hed_abs : |Real.exp δ - 1| ≤ 2 * |δ| := by
    have hsq : δ ^ 2 ≤ (1 / 10 : ℝ) * |δ| := by
      rw [← sq_abs, sq]
      exact mul_le_mul_of_nonneg_right hδ (abs_nonneg δ)
    rw [abs_le]
    constructor <;> linarith [herr.1, herr.2, neg_abs_le δ, le_abs_self δ, hsq]
  have hden_ge : (1 + E) ^ 2 * 4 ≤ (1 + E) ^ 2 * (1 + E * Real.exp δ) := by
    have h1 : 4 ≤ 1 + E * Real.exp δ := by nlinarith
    exact mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
  have hden_pos : 0 < (1 + E) ^ 2 * (1 + E * Real.exp δ) := by positivity
  have hm'_eq : Real.exp m' = E * Real.exp δ := by
    rw [show m' = m + δ by ring, Real.exp_add]
  have hid :
      q m' - q m + q m * (1 - q m) * δ =
        (-E * ((1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1))) /
          ((1 + E) ^ 2 * (1 + E * Real.exp δ)) := by
    dsimp [q]
    rw [hm'_eq]
    have hden1 : 1 + E * Real.exp δ ≠ 0 := by positivity
    field_simp [h1E_pos.ne', hden1]
    ring
  rw [hid, abs_div, abs_of_pos hden_pos]
  have hnum_bd :
      |-E * ((1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1))| ≤
        E * ((1 + E) * (2 * δ ^ 2) + E * (2 * δ ^ 2)) := by
    rw [abs_mul, abs_neg, abs_of_pos hE_pos]
    refine mul_le_mul_of_nonneg_left ?_ hE_pos.le
    calc |(1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1)|
        ≤ |(1 + E) * (Real.exp δ - (1 + δ))| + |E * δ * (Real.exp δ - 1)| := abs_sub _ _
      _ = (1 + E) * |Real.exp δ - (1 + δ)| + E * (|δ| * |Real.exp δ - 1|) := by
          rw [abs_mul, abs_mul, abs_mul, abs_of_pos h1E_pos, abs_of_pos hE_pos, mul_assoc E]
      _ ≤ (1 + E) * (2 * δ ^ 2) + E * (|δ| * (2 * |δ|)) := by
          gcongr
          exact witness_exp_linear_error hδ_le
      _ = (1 + E) * (2 * δ ^ 2) + E * (2 * δ ^ 2) := by rw [← sq_abs δ]; ring
  calc |-E * ((1 + E) * (Real.exp δ - (1 + δ)) - E * δ * (Real.exp δ - 1))| /
        ((1 + E) ^ 2 * (1 + E * Real.exp δ))
      ≤ (E * ((1 + E) * (2 * δ ^ 2) + E * (2 * δ ^ 2))) / ((1 + E) ^ 2 * 4) :=
        div_le_div₀ (by positivity) hnum_bd (by positivity) hden_ge
    _ ≤ 3 * δ ^ 2 := by
        rw [div_le_iff₀ (by positivity)]
        nlinarith [sq_nonneg δ]

def witnessLayout : StageCopyLayout witnessSetting.model 1 1 2 where
  ℓ _ := 0
  copyIdx _ _ j := j
  hinj _ _ _ h := Prod.ext (Subsingleton.elim _ _) h

lemma witnessLayout_ℓ0 : ∀ s : Fin 1, (witnessLayout.ℓ s : ℕ) = 0 := fun _ => rfl

lemma witness_ccAlloc_bounds
    (θ : VanillaParams witnessSetting.model)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22) :
    let a := vanillaCCAlloc witnessSetting witnessLayout 0 θ 0
    (54 / 10 ^ 21 : ℝ) ≤ a 0 - 1 / 2 ∧ a 0 - 1 / 2 ≤ (57 / 10 ^ 21 : ℝ) := by
  intro a
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0) idx| ≤
      1 / 10 ^ 22 := witnessParam_coord_abs_le hsub
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hw1_00
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ∧
    (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hw1_01
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧
    (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at hw1_10
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧
    (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at hw1_11
  set vsum := vanillaStageBlockOutSum witnessSetting witnessLayout 0 θ 0
  have hvsum_sq :
      ‖vsum‖ ^ 2 = ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 + ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2 := by
    rw [witnessEuclid_norm_sq]
    change ∑ i : Fin 2, vsum.ofLp i ^ 2 = _
    rw [Fin.sum_univ_two]
    dsimp [vsum, vanillaStageBlockOutSum, vanillaLayerOutCol, witnessLayout]
    rw [Fin.sum_univ_two]
    simp only [PiLp.add_apply]
  have hvsum_sq_bd : (399 / 100 : ℝ) ≤ ‖vsum‖ ^ 2 ∧ ‖vsum‖ ^ 2 ≤ (401 / 100 : ℝ) := by
    have hs0 : ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 ∈
        Set.Icc ((2 - 1 / 10 ^ 16 : ℝ) ^ 2) ((2 + 1 / 10 ^ 16 : ℝ) ^ 2) := by
      have ha : (θ 1).W 0 0 + (θ 1).W 0 1 ∈
          Set.Icc (2 - 1 / 10 ^ 16 : ℝ) (2 + 1 / 10 ^ 16) := ⟨by linarith, by linarith⟩
      constructor <;> nlinarith [ha.1, ha.2]
    have hs1 : ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2 ∈ Set.Icc (0 : ℝ) ((2 / 10 ^ 22 : ℝ) ^ 2) := by
      have ha : (θ 1).W 1 0 + (θ 1).W 1 1 ∈
          Set.Icc (-(2 / 10 ^ 22) : ℝ) (2 / 10 ^ 22) := ⟨by linarith, by linarith⟩
      constructor <;> nlinarith [ha.1, ha.2]
    rw [hvsum_sq]; constructor <;> linarith [hs0.1, hs0.2, hs1.1, hs1.2]
  have hvsum_ne : ‖vsum‖ ≠ 0 := by
    intro h0; rw [h0, zero_pow (by norm_num)] at hvsum_sq_bd; linarith
  have ha0_eq :
      a 0 - 1 / 2 =
        (((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2)) /
          (2 * ‖vsum‖ ^ 2) := by
    have h_alloc : ∀ j : Fin 2,
        a j = inner ℝ (vanillaLayerOutCol witnessSetting.model (witnessLayout.ℓ 0).succ
            (witnessLayout.copyIdx 0 0 j) θ) vsum / ‖vsum‖ ^ 2 := fun j => by
      dsimp [a, vanillaCCAlloc]
      split_ifs with h0
      · exfalso; exact absurd (norm_eq_zero.mp h0) (norm_ne_zero_iff.mp hvsum_ne)
      · rfl
    have ha_sum := vanillaCCAlloc_sum_eq_one witnessSetting (by decide) witnessLayout 0 θ 0
    rw [Fin.sum_univ_two] at ha_sum
    have hnorm0 :
        inner ℝ (vanillaLayerOutCol witnessSetting.model (witnessLayout.ℓ 0).succ
            (witnessLayout.copyIdx 0 0 0) θ) vsum -
          inner ℝ (vanillaLayerOutCol witnessSetting.model (witnessLayout.ℓ 0).succ
            (witnessLayout.copyIdx 0 0 1) θ) vsum =
          ((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) := by
      dsimp [vsum, vanillaStageBlockOutSum, vanillaLayerOutCol, witnessLayout]
      rw [Fin.sum_univ_two]
      erw [PiLp.inner_apply, PiLp.inner_apply]
      change (∑ r : Fin 2, ((θ 1).W r 0 + (θ 1).W r 1) * (θ 1).W r 0) -
        (∑ r : Fin 2, ((θ 1).W r 0 + (θ 1).W r 1) * (θ 1).W r 1) = _
      rw [Fin.sum_univ_two, Fin.sum_univ_two]
      ring
    have ha0_diff : a 0 - 1 / 2 = (a 0 - a 1) / 2 := by linarith
    rw [ha0_diff, h_alloc 0, h_alloc 1, ← sub_div, hnorm0, div_div, mul_comm (‖vsum‖ ^ 2) 2]
  have hdiff_sq_bd :
      (44 / 10 ^ 20 : ℝ) ≤
        ((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) ∧
      ((θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2) + ((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2) ≤
        (45 / 10 ^ 20 : ℝ) := by
    have h0 : (444 / 10 ^ 21 : ℝ) ≤ (θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2 ∧
        (θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2 ≤ (445 / 10 ^ 21 : ℝ) := by
      have ha : (θ 1).W 0 0 - (θ 1).W 0 1 ∈
          Set.Icc (1 / (45 * 10 ^ 17) - 2 / 10 ^ 22 : ℝ) (1 / (45 * 10 ^ 17) + 2 / 10 ^ 22) :=
        ⟨by linarith, by linarith⟩
      have hb : (θ 1).W 0 0 + (θ 1).W 0 1 ∈
          Set.Icc (2 - 1 / 10 ^ 16 : ℝ) (2 + 1 / 10 ^ 16) :=
        ⟨by linarith, by linarith⟩
      rw [show (θ 1).W 0 0 ^ 2 - (θ 1).W 0 1 ^ 2 =
        ((θ 1).W 0 0 - (θ 1).W 0 1) * ((θ 1).W 0 0 + (θ 1).W 0 1) by ring]
      constructor
      · have hlo := mul_le_mul ha.1 hb.1 (by norm_num) (by linarith [ha.1])
        have hlo_num : (444 / 10 ^ 21 : ℝ) ≤ (1 / (45 * 10 ^ 17) - 2 / 10 ^ 22) * (2 - 1 / 10 ^ 16) := by
          norm_num
        exact hlo_num.trans hlo
      · have hhi := mul_le_mul ha.2 hb.2 (by linarith [hb.1]) (by norm_num)
        have hhi_num : (1 / (45 * 10 ^ 17) + 2 / 10 ^ 22) * (2 + 1 / 10 ^ 16) ≤ (445 / 10 ^ 21 : ℝ) := by
          norm_num
        exact hhi.trans hhi_num
    have h1 : |((θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2)| ≤ 1 / 10 ^ 23 := by
      rw [show (θ 1).W 1 0 ^ 2 - (θ 1).W 1 1 ^ 2 =
        ((θ 1).W 1 0 + (θ 1).W 1 1) * ((θ 1).W 1 0 - (θ 1).W 1 1) by ring, abs_mul]
      have ha : |(θ 1).W 1 0 + (θ 1).W 1 1| ≤ 2 / 10 ^ 22 := by
        rw [abs_le]; constructor <;> linarith
      have hb : |(θ 1).W 1 0 - (θ 1).W 1 1| ≤ 3 / 100 := by
        rw [abs_le]; constructor <;> linarith
      exact (mul_le_mul ha hb (abs_nonneg _) (by positivity)).trans (by norm_num)
    have h1' := abs_le.mp h1
    constructor <;> linarith [h0.1, h0.2, h1'.1, h1'.2]
  constructor
  · rw [ha0_eq, le_div_iff₀ (by linarith [hvsum_sq_bd.1])]
    have hnum : (54 / 10 ^ 21 : ℝ) * (2 * (401 / 100)) ≤ (44 / 10 ^ 20 : ℝ) := by norm_num
    have hv : (54 / 10 ^ 21 : ℝ) * (2 * ‖vsum‖ ^ 2) ≤ (54 / 10 ^ 21 : ℝ) * (2 * (401 / 100)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hvsum_sq_bd.2 (by norm_num)) (by norm_num)
    exact (hv.trans hnum).trans hdiff_sq_bd.1
  · rw [ha0_eq, div_le_iff₀ (by linarith [hvsum_sq_bd.1])]
    have hnum : (45 / 10 ^ 20 : ℝ) ≤ (57 / 10 ^ 21 : ℝ) * (2 * (399 / 100)) := by norm_num
    have hv : (57 / 10 ^ 21 : ℝ) * (2 * (399 / 100)) ≤ (57 / 10 ^ 21 : ℝ) * (2 * ‖vsum‖ ^ 2) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hvsum_sq_bd.1 (by norm_num)) (by norm_num)
    exact hdiff_sq_bd.2.trans (hnum.trans hv)

lemma witness_margin_step_diff
    (θ : VanillaParams witnessSetting.model)
    (hp0 : WitnessBallBounds θ)
    (B : Fin 1 → Fin 2) (u : Fin 2) :
    let η := witnessSetting.opt.η
    let ϑ := vanillaCESGDStep witnessSetting B θ
    let qB := witnessQ θ (B 0)
    let xB := witnessX (B 0) 0
    let xu := witnessX u 0
    let c := (witnessReadoutDiff θ 0 ^ 2 * (xB * xu + 1) +
      witnessReadoutDiff θ 1 ^ 2 * (xB * xu + 1) +
      2 * (witnessZ0 θ 0 (B 0) * witnessZ0 θ 0 u +
        witnessZ0 θ 1 (B 0) * witnessZ0 θ 1 u + 1))
    |(witnessMargin ϑ u - witnessMargin θ u) - η * qB * c| ≤ 100 * η ^ 2 := by
  intro η ϑ qB xB xu c
  have hm_eq : witnessMargin ϑ u - witnessMargin θ u =
      η * witnessQ θ (B 0) *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B 0) 0 * witnessX u 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX (B 0) 0 * witnessX u 0 + 1) +
          2 * (witnessZ0 θ 0 (B 0) * witnessZ0 θ 0 u + witnessZ0 θ 1 (B 0) * witnessZ0 θ 1 u + 1)) +
      η ^ 2 * witnessQ θ (B 0) ^ 2 *
        (2 * (witnessReadoutDiff θ 0 * witnessZ0 θ 0 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1) +
          witnessReadoutDiff θ 1 * witnessZ0 θ 1 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1))) := by
    have hg0W0 : (ϑ 0).W 0 0 = (θ 0).W 0 0 + η * witnessQ θ (B 0) * witnessReadoutDiff θ 0 * witnessX (B 0) 0 := by
      change (θ 0).W 0 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).W 0 0 = _
      rw [witness_mb_0W B θ 0, hp0.hg0_W (B 0) 0]; ring
    have hg0W1 : (ϑ 0).W 1 0 = (θ 0).W 1 0 + η * witnessQ θ (B 0) * witnessReadoutDiff θ 1 * witnessX (B 0) 0 := by
      change (θ 0).W 1 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).W 1 0 = _
      rw [witness_mb_0W B θ 1, hp0.hg0_W (B 0) 1]; ring
    have hg0b0 : (ϑ 0).b 0 = (θ 0).b 0 + η * witnessQ θ (B 0) * witnessReadoutDiff θ 0 := by
      change (θ 0).b 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).b 0 = _
      rw [witness_mb_0b B θ 0, hp0.hg0_b (B 0) 0]; ring
    have hg0b1 : (ϑ 0).b 1 = (θ 0).b 1 + η * witnessQ θ (B 0) * witnessReadoutDiff θ 1 := by
      change (θ 0).b 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).b 1 = _
      rw [witness_mb_0b B θ 1, hp0.hg0_b (B 0) 1]; ring
    have hg1W00 : (ϑ 1).W 0 0 = (θ 1).W 0 0 + η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      change (θ 1).W 0 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 0 = _
      rw [witness_mb_1W B θ 0 0, hp0.hg1_W0 (B 0) 0]; ring
    have hg1W01 : (ϑ 1).W 0 1 = (θ 1).W 0 1 + η * witnessQ θ (B 0) * witnessZ0 θ 1 (B 0) := by
      change (θ 1).W 0 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 1 = _
      rw [witness_mb_1W B θ 0 1, hp0.hg1_W0 (B 0) 1]; ring
    have hg1W10 : (ϑ 1).W 1 0 = (θ 1).W 1 0 - η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      change (θ 1).W 1 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 1 0 = _
      rw [witness_mb_1W B θ 1 0, hp0.hg1_W1 (B 0) 0]; ring
    have hg1W11 : (ϑ 1).W 1 1 = (θ 1).W 1 1 - η * witnessQ θ (B 0) * witnessZ0 θ 1 (B 0) := by
      change (θ 1).W 1 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 1 1 = _
      rw [witness_mb_1W B θ 1 1, hp0.hg1_W1 (B 0) 1]; ring
    have hg1b0 : (ϑ 1).b 0 = (θ 1).b 0 + η * witnessQ θ (B 0) := by
      change (θ 1).b 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).b 0 = _
      rw [witness_mb_1b B θ 0, hp0.hg1_b0 (B 0)]; ring
    have hg1b1 : (ϑ 1).b 1 = (θ 1).b 1 - η * witnessQ θ (B 0) := by
      change (θ 1).b 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).b 1 = _
      rw [witness_mb_1b B θ 1, hp0.hg1_b1 (B 0)]
    dsimp [witnessMargin, witnessReadoutDiff, witnessZ0]
    rw [hg0W0, hg0W1, hg0b0, hg0b1, hg1W00, hg1W01, hg1W10, hg1W11, hg1b0, hg1b1]
    dsimp [witnessReadoutDiff, witnessZ0]
    ring
  rw [hm_eq, show (η * witnessQ θ (B 0) * c +
      η ^ 2 * witnessQ θ (B 0) ^ 2 *
        (2 * (witnessReadoutDiff θ 0 * witnessZ0 θ 0 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1) +
          witnessReadoutDiff θ 1 * witnessZ0 θ 1 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1))) -
      η * qB * c) =
    η ^ 2 * witnessQ θ (B 0) ^ 2 *
      (2 * (witnessReadoutDiff θ 0 * witnessZ0 θ 0 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1) +
        witnessReadoutDiff θ 1 * witnessZ0 θ 1 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1))) by ring]
  rw [abs_mul, abs_of_nonneg (by positivity)]
  have hq_bd := hp0.hq_bd (B 0)
  have hq_le : witnessQ θ (B 0) ^ 2 ≤ 1 := by nlinarith [hq_bd.1, hq_bd.2]
  have hd0 := hp0.hd_bd 0; have hd1 := hp0.hd_bd 1
  have hz0 := hp0.hz0_bd 0 (B 0); have hz1 := hp0.hz0_bd 1 (B 0)
  have hx1 : witnessX (B 0) 0 ≤ 11 / 10 := by
    rcases witness_fin2_cases (B 0) with hB | hB <;> rw [hB] <;> dsimp [witnessX] <;> norm_num
  have hx2 : witnessX u 0 ≤ 11 / 10 := by fin_cases u <;> dsimp [witnessX] <;> norm_num
  have hx1a : 0 ≤ witnessX (B 0) 0 := by
    rcases witness_fin2_cases (B 0) with hB | hB <;> rw [hB] <;> dsimp [witnessX] <;> norm_num
  have hx2a : 0 ≤ witnessX u 0 := by fin_cases u <;> dsimp [witnessX] <;> norm_num
  have hxx : witnessX (B 0) 0 * witnessX u 0 + 1 ≤ 3 := by nlinarith [hx1, hx2, hx1a, hx2a]
  have hx_nn : 0 ≤ witnessX (B 0) 0 * witnessX u 0 + 1 := by nlinarith [hx1a, hx2a]
  have hd0_abs : |witnessReadoutDiff θ 0| ≤ 2 := by
    rw [abs_le]; constructor <;> linarith [hd0.1, hd0.2]
  have hd1_abs : |witnessReadoutDiff θ 1| ≤ 2 := by
    rw [abs_le]; constructor <;> linarith [hd1.1, hd1.2]
  have hz0_abs : |witnessZ0 θ 0 (B 0)| ≤ 2 := by
    rw [abs_le]; constructor <;> linarith [hz0.1, hz0.2]
  have hz1_abs : |witnessZ0 θ 1 (B 0)| ≤ 2 := by
    rw [abs_le]; constructor <;> linarith [hz1.1, hz1.2]
  have hxx_abs : |witnessX (B 0) 0 * witnessX u 0 + 1| ≤ 3 := by
    rw [abs_of_nonneg hx_nn]; exact hxx
  have hp0_bd : |witnessReadoutDiff θ 0 * witnessZ0 θ 0 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1)| ≤ 12 :=
    (witness_abs_mul_le (witness_abs_mul_le hd0_abs hz0_abs (by norm_num)) hxx_abs (by norm_num)).trans (by norm_num)
  have hp1_bd : |witnessReadoutDiff θ 1 * witnessZ0 θ 1 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1)| ≤ 12 :=
    (witness_abs_mul_le (witness_abs_mul_le hd1_abs hz1_abs (by norm_num)) hxx_abs (by norm_num)).trans (by norm_num)
  have hbd_inner :
      |2 * (witnessReadoutDiff θ 0 * witnessZ0 θ 0 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1) +
        witnessReadoutDiff θ 1 * witnessZ0 θ 1 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1))| ≤ 100 := by
    rw [abs_mul, abs_of_nonneg (by norm_num)]
    calc 2 * |witnessReadoutDiff θ 0 * witnessZ0 θ 0 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1) +
          witnessReadoutDiff θ 1 * witnessZ0 θ 1 (B 0) * (witnessX (B 0) 0 * witnessX u 0 + 1)|
        ≤ 2 * (12 + 12) := mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add hp0_bd hp1_bd)) (by norm_num)
      _ ≤ 100 := by norm_num
  have hq_sq : η ^ 2 * witnessQ θ (B 0) ^ 2 ≤ η ^ 2 :=
    (mul_le_mul_of_nonneg_left hq_le (sq_nonneg η)).trans_eq (mul_one _)
  exact (mul_le_mul hq_sq hbd_inner (abs_nonneg _) (sq_nonneg η)).trans_eq (by ring)

noncomputable def witnessD (θ : VanillaParams witnessSetting.model) : ℝ :=
  witnessReadoutDiff θ 0 - witnessReadoutDiff θ 1

noncomputable def witnessC0 (θ : VanillaParams witnessSetting.model) : ℝ :=
  witnessReadoutDiff θ 0 ^ 2 * (witnessX 1 0 * witnessX 0 0 + 1) +
    witnessReadoutDiff θ 1 ^ 2 * (witnessX 1 0 * witnessX 0 0 + 1) +
    2 * (witnessZ0 θ 0 1 * witnessZ0 θ 0 0 + witnessZ0 θ 1 1 * witnessZ0 θ 1 0 + 1)

lemma witness_exp2_tight :
    (7387 / 1000 : ℝ) ≤ Real.exp 2 ∧ Real.exp 2 ≤ (7399 / 1000 : ℝ) := by
  have hexp1_le : Real.exp 1 ≤ 272 / 100 := by
    have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 6) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp1_ge : (2718 / 1000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 7
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith [hs]
  rw [show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
  exact ⟨(by norm_num : (7387 / 1000 : ℝ) ≤ (2718 / 1000) * (2718 / 1000)).trans
      (mul_le_mul hexp1_ge hexp1_ge (by norm_num) (Real.exp_pos 1).le),
    (mul_le_mul hexp1_le hexp1_le (Real.exp_pos 1).le (by norm_num)).trans (by norm_num)⟩

lemma witness_comm_perp_q_th
    (θ : VanillaParams witnessSetting.model)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22) :
    (∀ u : Fin 2, (738 / 100 : ℝ) ≤ Real.exp (witnessMargin θ u) ∧
      Real.exp (witnessMargin θ u) ≤ (740 / 100 : ℝ)) ∧
    (∀ u : Fin 2, (1 / (840 / 100) : ℝ) ≤ witnessQ θ u ∧ witnessQ θ u ≤ (1 / (838 / 100) : ℝ)) ∧
    |witnessQ θ 0 - witnessQ θ 1| ≤ 2 / 10 ^ 8 := by
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0) idx| ≤
      1 / 10 ^ 22 := witnessParam_coord_abs_le hsub
  have hw1_00 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have hw1_01 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have hw1_10 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have hw1_11 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  have hw0_0 := abs_le.mp (hcoord ⟨0, Sum.inl (0, 0)⟩)
  have hw0_1 := abs_le.mp (hcoord ⟨0, Sum.inl (1, 0)⟩)
  have hb0_0 := abs_le.mp (hcoord ⟨0, Sum.inr 0⟩)
  have hb0_1 := abs_le.mp (hcoord ⟨0, Sum.inr 1⟩)
  have hb1_0 := abs_le.mp (hcoord ⟨1, Sum.inr 0⟩)
  have hb1_1 := abs_le.mp (hcoord ⟨1, Sum.inr 1⟩)
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at hw1_00
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ∧
    (θ 1).W 0 1 - (1 - 1 / (45 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at hw1_01
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧
    (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at hw1_10
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧
    (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at hw1_11
  change -(1 / 10 ^ 22) ≤ (θ 0).W 0 0 - 3 / 1000000 ∧
    (θ 0).W 0 0 - 3 / 1000000 ≤ 1 / 10 ^ 22 at hw0_0
  change -(1 / 10 ^ 22) ≤ (θ 0).W 1 0 - 1 / 1000000 ∧
    (θ 0).W 1 0 - 1 / 1000000 ≤ 1 / 10 ^ 22 at hw0_1
  change -(1 / 10 ^ 22) ≤ (θ 0).b 0 - 1 ∧ (θ 0).b 0 - 1 ≤ 1 / 10 ^ 22 at hb0_0
  change -(1 / 10 ^ 22) ≤ (θ 0).b 1 - 1 ∧ (θ 0).b 1 - 1 ≤ 1 / 10 ^ 22 at hb0_1
  change -(1 / 10 ^ 22) ≤ (θ 1).b 0 - 0 ∧ (θ 1).b 0 - 0 ≤ 1 / 10 ^ 22 at hb1_0
  change -(1 / 10 ^ 22) ≤ (θ 1).b 1 - 0 ∧ (θ 1).b 1 - 0 ≤ 1 / 10 ^ 22 at hb1_1
  have hp0 := witness_ball_bounds θ (hsub.trans (by norm_num))
  have hz_th : ∀ j u : Fin 2, |(witnessZ0 θ j u) - 1| ≤ 4 / 10 ^ 6 := fun j u => by
    have hx : witnessX u 0 = 1 ∨ witnessX u 0 = 10001 / 10000 := by
      fin_cases u <;> simp [witnessX]
    dsimp [witnessZ0]
    rcases witness_fin2_cases j with rfl | rfl <;> rcases hx with hx | hx <;> rw [hx] <;>
    · rw [abs_le]; constructor <;> linarith [hw0_0.1, hw0_0.2, hw0_1.1, hw0_1.2, hb0_0.1, hb0_0.2, hb0_1.1, hb0_1.2]
  have hm_bd : ∀ u : Fin 2, |witnessMargin θ u - 2| ≤ 1 / 10 ^ 4 := fun u => by
    have hz0 := abs_le.mp (hz_th 0 u)
    have hz1 := abs_le.mp (hz_th 1 u)
    have hzd0 : |witnessReadoutDiff θ 0 - 99 / 100| ≤ 2 / 10 ^ 22 := by
      dsimp [witnessReadoutDiff]; rw [abs_le]
      constructor <;> linarith [hw1_00.1, hw1_00.2, hw1_10.1, hw1_10.2]
    have hzd1 : |witnessReadoutDiff θ 1 - 101 / 100| ≤ 1 / 10 ^ 16 := by
      dsimp [witnessReadoutDiff]; rw [abs_le]
      constructor <;> linarith [hw1_01.1, hw1_01.2, hw1_11.1, hw1_11.2]
    have hz0_abs : |witnessZ0 θ 0 u| ≤ 2 := by rw [abs_le]; constructor <;> linarith [hz0.1, hz0.2]
    have hz1_abs : |witnessZ0 θ 1 u| ≤ 2 := by rw [abs_le]; constructor <;> linarith [hz1.1, hz1.2]
    have ht0 := abs_le.mp (witness_abs_mul_le hzd0 hz0_abs (by norm_num))
    have ht1 := abs_le.mp (witness_abs_mul_le hzd1 hz1_abs (by norm_num))
    have heq : witnessMargin θ u - 2 =
        (witnessReadoutDiff θ 0 - 99 / 100) * witnessZ0 θ 0 u +
        (99 / 100 : ℝ) * (witnessZ0 θ 0 u - 1) +
        (witnessReadoutDiff θ 1 - 101 / 100) * witnessZ0 θ 1 u +
        (101 / 100 : ℝ) * (witnessZ0 θ 1 u - 1) +
        ((θ 1).b 0 - (θ 1).b 1) := by
      dsimp [witnessMargin]; ring
    rw [heq, abs_le]
    constructor <;> linarith [ht0.1, ht0.2, ht1.1, ht1.2, hz0.1, hz0.2, hz1.1, hz1.2,
      hb1_0.1, hb1_0.2, hb1_1.1, hb1_1.2]
  have hexp_m_bd : ∀ u : Fin 2,
      (738 / 100 : ℝ) ≤ Real.exp (witnessMargin θ u) ∧
      Real.exp (witnessMargin θ u) ≤ (740 / 100 : ℝ) := by
    intro u
    have hexp2_tight := witness_exp2_tight
    have herr := abs_le.mp (witness_exp_linear_error (show |witnessMargin θ u - 2| ≤ 1 / 2 by
      exact (hm_bd u).trans (by norm_num)))
    have hm_eq : Real.exp (witnessMargin θ u) = Real.exp 2 * Real.exp (witnessMargin θ u - 2) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [hm_eq]
    have hm := abs_le.mp (hm_bd u)
    constructor
    · have hlo : 1 - 1 / 10 ^ 4 ≤ Real.exp (witnessMargin θ u - 2) := by
        linarith [Real.add_one_le_exp (witnessMargin θ u - 2), hm.1]
      have hmul := mul_le_mul hexp2_tight.1 hlo (by norm_num) (Real.exp_pos 2).le
      exact (by norm_num : (738 / 100 : ℝ) ≤ (7387 / 1000) * (1 - 1 / 10 ^ 4)).trans hmul
    · have hsq : (witnessMargin θ u - 2) ^ 2 ≤ (1 / 10 ^ 4) ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hm_bd u) 2
      have hhi : Real.exp (witnessMargin θ u - 2) ≤ 1 + 1 / 10 ^ 4 + 2 * (1 / 10 ^ 4) ^ 2 := by
        linarith [herr.2, hm.2, hsq]
      have hmul := mul_le_mul hexp2_tight.2 hhi (Real.exp_pos _).le (by norm_num)
      exact hmul.trans (by norm_num)
  have hq_th_bd : ∀ u : Fin 2,
      (1 / (840 / 100) : ℝ) ≤ witnessQ θ u ∧ witnessQ θ u ≤ (1 / (838 / 100) : ℝ) := by
    intro u
    dsimp [witnessQ]
    have he := hexp_m_bd u
    rw [one_div, one_div]
    constructor
    · exact inv_anti₀ (show (0 : ℝ) < 1 + Real.exp (witnessMargin θ u) by linarith [he.1]) (by linarith [he.2])
    · exact inv_anti₀ (by norm_num) (by linarith [he.1])
  have hq0_q1_diff : |witnessQ θ 0 - witnessQ θ 1| ≤ 2 / 10 ^ 8 := by
    have hm01 : |witnessMargin θ 1 - witnessMargin θ 0| ≤ 1 / 10 ^ 8 := by
      have hd0 := hp0.hd_bd 0; have hd1 := hp0.hd_bd 1
      dsimp [witnessMargin]
      have hdiff :
          (witnessReadoutDiff θ 0 * witnessZ0 θ 0 1 + witnessReadoutDiff θ 1 * witnessZ0 θ 1 1 +
              ((θ 1).b 0 - (θ 1).b 1)) -
            (witnessReadoutDiff θ 0 * witnessZ0 θ 0 0 + witnessReadoutDiff θ 1 * witnessZ0 θ 1 0 +
              ((θ 1).b 0 - (θ 1).b 1)) =
            witnessReadoutDiff θ 0 * (θ 0).W 0 0 * (witnessX 1 0 - witnessX 0 0) +
            witnessReadoutDiff θ 1 * (θ 0).W 1 0 * (witnessX 1 0 - witnessX 0 0) := by
        dsimp [witnessZ0]; ring
      rw [hdiff]
      have hx : witnessX 1 0 - witnessX 0 0 = 1 / 10000 := by dsimp [witnessX]; norm_num
      rw [hx]
      have hd0_abs : |witnessReadoutDiff θ 0| ≤ 2 := by rw [abs_le]; constructor <;> linarith [hd0.1, hd0.2]
      have hd1_abs : |witnessReadoutDiff θ 1| ≤ 2 := by rw [abs_le]; constructor <;> linarith [hd1.1, hd1.2]
      have hw0_abs : |(θ 0).W 0 0| ≤ 4 / 10 ^ 6 := by rw [abs_le]; constructor <;> linarith [hw0_0.1, hw0_0.2]
      have hw1_abs : |(θ 0).W 1 0| ≤ 2 / 10 ^ 6 := by rw [abs_le]; constructor <;> linarith [hw0_1.1, hw0_1.2]
      have hp0' := witness_abs_mul_le (witness_abs_mul_le hd0_abs hw0_abs (by norm_num))
        (by norm_num : |(1 / 10000 : ℝ)| ≤ 1 / 10000) (by norm_num)
      have hp1' := witness_abs_mul_le (witness_abs_mul_le hd1_abs hw1_abs (by norm_num))
        (by norm_num : |(1 / 10000 : ℝ)| ≤ 1 / 10000) (by norm_num)
      exact (abs_add_le _ _).trans ((add_le_add hp0' hp1').trans (by norm_num))
    have hq_approx := witness_q_diff_approx (hexp_m_bd 0).1 (hexp_m_bd 0).2
      (hm01.trans (by norm_num))
    dsimp only at hq_approx
    have h0 := hq_th_bd 0
    have hq0_lt1 : witnessQ θ 0 * (1 - witnessQ θ 0) ≤ 1 := by
      have hmul := mul_le_mul h0.2 (show 1 - witnessQ θ 0 ≤ 1 - 1 / (840 / 100) by linarith [h0.1])
        (by linarith [h0.2]) (by norm_num)
      exact hmul.trans (by norm_num)
    have hq_nonneg : 0 ≤ witnessQ θ 0 * (1 - witnessQ θ 0) :=
      mul_nonneg (by linarith [h0.1]) (by linarith [h0.2])
    have hprod_le : |witnessQ θ 0 * (1 - witnessQ θ 0) * (witnessMargin θ 1 - witnessMargin θ 0)| ≤
        1 / 10 ^ 8 := by
      rw [abs_mul, abs_of_nonneg hq_nonneg]
      calc witnessQ θ 0 * (1 - witnessQ θ 0) * |witnessMargin θ 1 - witnessMargin θ 0|
          ≤ 1 * (1 / 10 ^ 8) := mul_le_mul hq0_lt1 hm01 (abs_nonneg _) (by norm_num)
        _ = 1 / 10 ^ 8 := one_mul _
    have hsq : 3 * (witnessMargin θ 1 - witnessMargin θ 0) ^ 2 ≤ 3 / 10 ^ 16 := by
      have hsq0 := pow_le_pow_left₀ (abs_nonneg _) hm01 2
      rw [sq_abs] at hsq0
      linarith [hsq0]
    have h1 := abs_le.mp hq_approx
    have h2 := abs_le.mp hprod_le
    dsimp only [witnessQ] at h2 ⊢
    rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2, hsq]
  exact ⟨hexp_m_bd, hq_th_bd, hq0_q1_diff⟩

end
end
end Paper.CoherentFitting
