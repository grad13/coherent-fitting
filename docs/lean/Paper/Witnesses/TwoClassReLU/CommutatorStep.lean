module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassReLU.Setup
public import Paper.Witnesses.TwoClassReLU.BallBounds
public import Paper.Witnesses.TwoClassReLU.MarginAndGrad
public import Paper.Witnesses.TwoClassReLU.CommutatorSetup
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.CommutatorStep — Single-Step Commutator Estimates

Proves `witness_comm_perp_step_bounds` for the concrete 2-layer ReLU witness.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

set_option maxHeartbeats 1200000 in
lemma witness_comm_perp_step_bounds
    (θ : VanillaParams witnessSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let θ₁ := vanillaCESGDStep witnessSetting B₁ θ
    let θ₂ := vanillaCESGDStep witnessSetting B₂ θ
    let η := witnessSetting.opt.η
    let c0 := witnessC0 θ
    (∀ u : Fin 2, (1 / (840 / 100) : ℝ) ≤ witnessQ θ u ∧ witnessQ θ u ≤ (1 / (838 / 100) : ℝ)) ∧
    |witnessQ θ 0 - witnessQ θ 1| ≤ 2 / 10 ^ 8 ∧
    ((999 / 100 : ℝ) ≤ c0 ∧ c0 ≤ (1001 / 100 : ℝ)) ∧
    |-witnessX 0 0 * witnessQ θ 0 * (witnessD θ₂ - witnessD θ) +
        witnessX 1 0 * witnessQ θ 1 * (witnessD θ₁ - witnessD θ)| ≤ 1 / 10 ^ 10 * η ∧
    |(witnessQ θ₂ 0 - witnessQ θ 0) + witnessQ θ 0 * (1 - witnessQ θ 0) * (η * witnessQ θ 1 * c0)| ≤
      2 / 10 ^ 8 * η ∧
    |(witnessQ θ₁ 1 - witnessQ θ 1) + witnessQ θ 1 * (1 - witnessQ θ 1) * (η * witnessQ θ 0 * c0)| ≤
      2 / 10 ^ 8 * η ∧
    witnessD θ₂ ∈ Set.Icc (-(2 / 100) - 1 / 10 ^ 9 : ℝ) (-(2 / 100) + 1 / 10 ^ 9) ∧
    witnessD θ₁ ∈ Set.Icc (-(2 / 100) - 1 / 10 ^ 9 : ℝ) (-(2 / 100) + 1 / 10 ^ 9) := by
  intro θ₁ θ₂ η c0
  have hη_pos : 0 < η := by dsimp [η, witnessSetting, witnessOpt]; norm_num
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
  have hp0 := witness_ball_bounds θ (hsub.trans (by norm_num))
  obtain ⟨hexp_m_bd, hq_th_bd, hq0_q1_diff⟩ := witness_comm_perp_q_th θ hsub
  have hD_th : witnessD θ ∈ Set.Icc (-(2 / 100) - 1 / 10 ^ 18 : ℝ) (-(2 / 100) + 1 / 10 ^ 18) := by
    dsimp [witnessD, witnessReadoutDiff]
    constructor <;> linarith [hw1_00.1, hw1_00.2, hw1_01.1, hw1_01.2, hw1_10.1, hw1_10.2, hw1_11.1, hw1_11.2]
  have hz_th : ∀ j u : Fin 2,
      |(witnessZ0 θ j u) - 1| ≤ 4 / 10 ^ 6 := fun j u => by
    have hx : witnessX u 0 = 1 ∨ witnessX u 0 = 10001 / 10000 := by
      fin_cases u <;> simp [witnessX]
    dsimp [witnessZ0]
    rcases witness_fin2_cases j with rfl | rfl <;> rcases hx with hx | hx <;> rw [hx] <;>
    · rw [abs_le]; constructor <;> linarith [hw0_0.1, hw0_0.2, hw0_1.1, hw0_1.2, hb0_0.1, hb0_0.2, hb0_1.1, hb0_1.2]
  have hz_diff_th : ∀ u : Fin 2,
      |(witnessZ0 θ 0 u - witnessZ0 θ 1 u) - (2 / 10 ^ 6 : ℝ) * witnessX u 0| ≤ 6 / 10 ^ 22 := fun u => by
    fin_cases u <;> dsimp [witnessZ0, witnessX] <;> rw [abs_le] <;>
      constructor <;> linarith [hw0_0.1, hw0_0.2, hw0_1.1, hw0_1.2, hb0_0.1, hb0_0.2, hb0_1.1, hb0_1.2]
  have hD_step : ∀ (B : Fin 1 → Fin 2),
      let ϑ := vanillaCESGDStep witnessSetting B θ
      witnessD ϑ - witnessD θ = 2 * η * witnessQ θ (B 0) * (witnessZ0 θ 0 (B 0) - witnessZ0 θ 1 (B 0)) := by
    intro B ϑ
    dsimp [witnessD, witnessReadoutDiff, ϑ]
    have h00 : (vanillaCESGDStep witnessSetting B θ 1).W 0 0 =
        (θ 1).W 0 0 + η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      change (θ 1).W 0 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 0 = _
      rw [witness_mb_1W B θ 0 0, hp0.hg1_W0 (B 0) 0]; ring
    have h10 : (vanillaCESGDStep witnessSetting B θ 1).W 1 0 =
        (θ 1).W 1 0 - η * witnessQ θ (B 0) * witnessZ0 θ 0 (B 0) := by
      change (θ 1).W 1 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 1 0 = _
      rw [witness_mb_1W B θ 1 0, hp0.hg1_W1 (B 0) 0]; ring
    have h01 : (vanillaCESGDStep witnessSetting B θ 1).W 0 1 =
        (θ 1).W 0 1 + η * witnessQ θ (B 0) * witnessZ0 θ 1 (B 0) := by
      change (θ 1).W 0 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 1 = _
      rw [witness_mb_1W B θ 0 1, hp0.hg1_W0 (B 0) 1]; ring
    have h11 : (vanillaCESGDStep witnessSetting B θ 1).W 1 1 =
        (θ 1).W 1 1 - η * witnessQ θ (B 0) * witnessZ0 θ 1 (B 0) := by
      change (θ 1).W 1 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 1 1 = _
      rw [witness_mb_1W B θ 1 1, hp0.hg1_W1 (B 0) 1]; ring
    rw [h00, h10, h01, h11]; ring
  have hm_step_diff := witness_margin_step_diff θ hp0
  have hm2_diff_bd : |witnessMargin θ₂ 0 - witnessMargin θ 0| ≤ 3 * η := by
    have hs := hm_step_diff B₂ 0
    have hc_bd : |witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
        witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
        2 * (witnessZ0 θ 0 (B₂ 0) * witnessZ0 θ 0 0 + witnessZ0 θ 1 (B₂ 0) * witnessZ0 θ 1 0 + 1)| ≤ 20 := by
      have hd0 := hp0.hd_bd 0; have hd1 := hp0.hd_bd 1
      have hz0 := hp0.hz0_bd 0 (B₂ 0); have hz1 := hp0.hz0_bd 1 (B₂ 0)
      have hz0' := hp0.hz0_bd 0 0; have hz1' := hp0.hz0_bd 1 0
      have hx : |witnessX (B₂ 0) 0 * witnessX 0 0 + 1| ≤ 21 / 10 := by
        rw [hact.2]; dsimp [witnessX]; norm_num
      have hd0a : |witnessReadoutDiff θ 0| ≤ 7 / 5 := by rw [abs_le]; constructor <;> linarith [hd0.1, hd0.2]
      have hd1a : |witnessReadoutDiff θ 1| ≤ 7 / 5 := by rw [abs_le]; constructor <;> linarith [hd1.1, hd1.2]
      have hz0a : |witnessZ0 θ 0 (B₂ 0)| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz0.1, hz0.2]
      have hz1a : |witnessZ0 θ 1 (B₂ 0)| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz1.1, hz1.2]
      have hz0'a : |witnessZ0 θ 0 0| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz0'.1, hz0'.2]
      have hz1'a : |witnessZ0 θ 1 0| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz1'.1, hz1'.2]
      have hd0_sq : |witnessReadoutDiff θ 0 ^ 2| ≤ 49 / 25 := by
        rw [sq]; exact (witness_abs_mul_le hd0a hd0a (by norm_num)).trans (by norm_num)
      have hd1_sq : |witnessReadoutDiff θ 1 ^ 2| ≤ 49 / 25 := by
        rw [sq]; exact (witness_abs_mul_le hd1a hd1a (by norm_num)).trans (by norm_num)
      have ht0 := abs_le.mp ((witness_abs_mul_le hd0_sq hx (by norm_num)).trans (by norm_num : (49 / 25 : ℝ) * (21 / 10) ≤ 9 / 2))
      have ht1 := abs_le.mp ((witness_abs_mul_le hd1_sq hx (by norm_num)).trans (by norm_num : (49 / 25 : ℝ) * (21 / 10) ≤ 9 / 2))
      have hzp0 := abs_le.mp ((witness_abs_mul_le hz0a hz0'a (by norm_num)).trans (by norm_num : (3 / 2 : ℝ) * (3 / 2) ≤ 9 / 4))
      have hzp1 := abs_le.mp ((witness_abs_mul_le hz1a hz1'a (by norm_num)).trans (by norm_num : (3 / 2 : ℝ) * (3 / 2) ≤ 9 / 4))
      rw [abs_le]; constructor <;> linarith [ht0.1, ht0.2, ht1.1, ht1.2, hzp0.1, hzp0.2, hzp1.1, hzp1.2]
    have hq_bd := hq_th_bd (B₂ 0)
    have hq_abs : |witnessQ θ (B₂ 0)| ≤ 1 / 8 := by rw [abs_le]; constructor <;> linarith [hq_bd.1, hq_bd.2]
    have hqc := (witness_abs_mul_le hq_abs hc_bd (by norm_num)).trans (by norm_num : (1 / 8 : ℝ) * 20 ≤ 5 / 2)
    have hηqc : |η * witnessQ θ (B₂ 0) * (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
        witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
        2 * (witnessZ0 θ 0 (B₂ 0) * witnessZ0 θ 0 0 + witnessZ0 θ 1 (B₂ 0) * witnessZ0 θ 1 0 + 1))| ≤ 5 / 2 * η := by
      rw [mul_assoc, abs_mul, abs_of_pos hη_pos]
      exact (mul_le_mul_of_nonneg_left hqc hη_pos.le).trans_eq (mul_comm _ _)
    have hη_le : 100 * η ^ 2 ≤ η / 2 := by dsimp [η, witnessSetting, witnessOpt]; norm_num
    change |witnessMargin θ₂ 0 - witnessMargin θ 0 - η * witnessQ θ (B₂ 0) *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
          2 * (witnessZ0 θ 0 (B₂ 0) * witnessZ0 θ 0 0 + witnessZ0 θ 1 (B₂ 0) * witnessZ0 θ 1 0 + 1))| ≤
        100 * η ^ 2 at hs
    have htri := abs_add_le
      (witnessMargin θ₂ 0 - witnessMargin θ 0 - η * witnessQ θ (B₂ 0) *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
          2 * (witnessZ0 θ 0 (B₂ 0) * witnessZ0 θ 0 0 + witnessZ0 θ 1 (B₂ 0) * witnessZ0 θ 1 0 + 1)))
      (η * witnessQ θ (B₂ 0) *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₂ 0) 0 * witnessX 0 0 + 1) +
          2 * (witnessZ0 θ 0 (B₂ 0) * witnessZ0 θ 0 0 + witnessZ0 θ 1 (B₂ 0) * witnessZ0 θ 1 0 + 1)))
    rw [sub_add_cancel] at htri
    exact htri.trans ((add_le_add hs hηqc).trans (by linarith [hη_le]))
  have hm1_diff_bd : |witnessMargin θ₁ 1 - witnessMargin θ 1| ≤ 3 * η := by
    have hs := hm_step_diff B₁ 1
    have hc_bd : |witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
        witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
        2 * (witnessZ0 θ 0 (B₁ 0) * witnessZ0 θ 0 1 + witnessZ0 θ 1 (B₁ 0) * witnessZ0 θ 1 1 + 1)| ≤ 20 := by
      have hd0 := hp0.hd_bd 0; have hd1 := hp0.hd_bd 1
      have hz0 := hp0.hz0_bd 0 (B₁ 0); have hz1 := hp0.hz0_bd 1 (B₁ 0)
      have hz0' := hp0.hz0_bd 0 1; have hz1' := hp0.hz0_bd 1 1
      have hx : |witnessX (B₁ 0) 0 * witnessX 1 0 + 1| ≤ 21 / 10 := by
        rw [hact.1]; dsimp [witnessX]; norm_num
      have hd0a : |witnessReadoutDiff θ 0| ≤ 7 / 5 := by rw [abs_le]; constructor <;> linarith [hd0.1, hd0.2]
      have hd1a : |witnessReadoutDiff θ 1| ≤ 7 / 5 := by rw [abs_le]; constructor <;> linarith [hd1.1, hd1.2]
      have hz0a : |witnessZ0 θ 0 (B₁ 0)| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz0.1, hz0.2]
      have hz1a : |witnessZ0 θ 1 (B₁ 0)| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz1.1, hz1.2]
      have hz0'a : |witnessZ0 θ 0 1| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz0'.1, hz0'.2]
      have hz1'a : |witnessZ0 θ 1 1| ≤ 3 / 2 := by rw [abs_le]; constructor <;> linarith [hz1'.1, hz1'.2]
      have hd0_sq : |witnessReadoutDiff θ 0 ^ 2| ≤ 49 / 25 := by
        rw [sq]; exact (witness_abs_mul_le hd0a hd0a (by norm_num)).trans (by norm_num)
      have hd1_sq : |witnessReadoutDiff θ 1 ^ 2| ≤ 49 / 25 := by
        rw [sq]; exact (witness_abs_mul_le hd1a hd1a (by norm_num)).trans (by norm_num)
      have ht0 := abs_le.mp ((witness_abs_mul_le hd0_sq hx (by norm_num)).trans (by norm_num : (49 / 25 : ℝ) * (21 / 10) ≤ 9 / 2))
      have ht1 := abs_le.mp ((witness_abs_mul_le hd1_sq hx (by norm_num)).trans (by norm_num : (49 / 25 : ℝ) * (21 / 10) ≤ 9 / 2))
      have hzp0 := abs_le.mp ((witness_abs_mul_le hz0a hz0'a (by norm_num)).trans (by norm_num : (3 / 2 : ℝ) * (3 / 2) ≤ 9 / 4))
      have hzp1 := abs_le.mp ((witness_abs_mul_le hz1a hz1'a (by norm_num)).trans (by norm_num : (3 / 2 : ℝ) * (3 / 2) ≤ 9 / 4))
      rw [abs_le]; constructor <;> linarith [ht0.1, ht0.2, ht1.1, ht1.2, hzp0.1, hzp0.2, hzp1.1, hzp1.2]
    have hq_bd := hq_th_bd (B₁ 0)
    have hq_abs : |witnessQ θ (B₁ 0)| ≤ 1 / 8 := by rw [abs_le]; constructor <;> linarith [hq_bd.1, hq_bd.2]
    have hqc := (witness_abs_mul_le hq_abs hc_bd (by norm_num)).trans (by norm_num : (1 / 8 : ℝ) * 20 ≤ 5 / 2)
    have hηqc : |η * witnessQ θ (B₁ 0) * (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
        witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
        2 * (witnessZ0 θ 0 (B₁ 0) * witnessZ0 θ 0 1 + witnessZ0 θ 1 (B₁ 0) * witnessZ0 θ 1 1 + 1))| ≤ 5 / 2 * η := by
      rw [mul_assoc, abs_mul, abs_of_pos hη_pos]
      exact (mul_le_mul_of_nonneg_left hqc hη_pos.le).trans_eq (mul_comm _ _)
    have hη_le : 100 * η ^ 2 ≤ η / 2 := by dsimp [η, witnessSetting, witnessOpt]; norm_num
    change |witnessMargin θ₁ 1 - witnessMargin θ 1 - η * witnessQ θ (B₁ 0) *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
          2 * (witnessZ0 θ 0 (B₁ 0) * witnessZ0 θ 0 1 + witnessZ0 θ 1 (B₁ 0) * witnessZ0 θ 1 1 + 1))| ≤
        100 * η ^ 2 at hs
    have htri := abs_add_le
      (witnessMargin θ₁ 1 - witnessMargin θ 1 - η * witnessQ θ (B₁ 0) *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
          2 * (witnessZ0 θ 0 (B₁ 0) * witnessZ0 θ 0 1 + witnessZ0 θ 1 (B₁ 0) * witnessZ0 θ 1 1 + 1)))
      (η * witnessQ θ (B₁ 0) *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX (B₁ 0) 0 * witnessX 1 0 + 1) +
          2 * (witnessZ0 θ 0 (B₁ 0) * witnessZ0 θ 0 1 + witnessZ0 θ 1 (B₁ 0) * witnessZ0 θ 1 1 + 1)))
    rw [sub_add_cancel] at htri
    exact htri.trans ((add_le_add hs hηqc).trans (by linarith [hη_le]))
  have hD_cancel :
      |-witnessX 0 0 * witnessQ θ 0 * (witnessD θ₂ - witnessD θ) +
          witnessX 1 0 * witnessQ θ 1 * (witnessD θ₁ - witnessD θ)| ≤
        1 / 10 ^ 10 * η := by
    have hD2 := hD_step B₂
    have hD1 := hD_step B₁
    dsimp only [θ₂, θ₁] at hD2 hD1 ⊢
    rw [hD2, hD1, hact.1, hact.2]
    have hcomb :
        -witnessX 0 0 * witnessQ θ 0 * (2 * η * witnessQ θ 1 * (witnessZ0 θ 0 1 - witnessZ0 θ 1 1)) +
          witnessX 1 0 * witnessQ θ 1 * (2 * η * witnessQ θ 0 * (witnessZ0 θ 0 0 - witnessZ0 θ 1 0)) =
        2 * η * witnessQ θ 0 * witnessQ θ 1 *
          (witnessX 1 0 * (witnessZ0 θ 0 0 - witnessZ0 θ 1 0) -
            witnessX 0 0 * (witnessZ0 θ 0 1 - witnessZ0 θ 1 1)) := by ring
    rw [hcomb]
    have hlin :
        |witnessX 1 0 * (witnessZ0 θ 0 0 - witnessZ0 θ 1 0) -
          witnessX 0 0 * (witnessZ0 θ 0 1 - witnessZ0 θ 1 1)| ≤ 1 / 10 ^ 20 := by
      have hx0_eq : witnessX 0 0 = 1 := rfl
      have hx1_eq : witnessX 1 0 = 10001 / 10000 := rfl
      rw [hx0_eq, hx1_eq]
      dsimp [witnessZ0]
      rw [hx0_eq, hx1_eq, abs_le]
      constructor <;> linarith [hw0_0.1, hw0_0.2, hw0_1.1, hw0_1.2, hb0_0.1, hb0_0.2, hb0_1.1, hb0_1.2]
    have hq_prod : |2 * witnessQ θ 0 * witnessQ θ 1| ≤ 1 := by
      have h0 := hq_th_bd 0; have h1 := hq_th_bd 1
      have hq01 := mul_le_mul h0.2 h1.2 (by linarith [h1.1]) (by linarith [h0.1])
      have hq01_nn : 0 ≤ witnessQ θ 0 * witnessQ θ 1 := mul_nonneg (by linarith [h0.1]) (by linarith [h1.1])
      rw [abs_le]; constructor <;> linarith [hq01, hq01_nn]
    rw [show 2 * η * witnessQ θ 0 * witnessQ θ 1 *
        (witnessX 1 0 * (witnessZ0 θ 0 0 - witnessZ0 θ 1 0) -
          witnessX 0 0 * (witnessZ0 θ 0 1 - witnessZ0 θ 1 1)) =
      η * ((2 * witnessQ θ 0 * witnessQ θ 1) *
        (witnessX 1 0 * (witnessZ0 θ 0 0 - witnessZ0 θ 1 0) -
          witnessX 0 0 * (witnessZ0 θ 0 1 - witnessZ0 θ 1 1))) by ring]
    rw [abs_mul, abs_of_pos hη_pos]
    have hinner := witness_abs_mul_le hq_prod hlin (by norm_num)
    exact (mul_le_mul_of_nonneg_left (hinner.trans (by norm_num : (1 : ℝ) * (1 / 10 ^ 20) ≤ 1 / 10 ^ 10)) hη_pos.le).trans_eq (mul_comm _ _)
  have hc0_bd : (999 / 100 : ℝ) ≤ c0 ∧ c0 ≤ (1001 / 100 : ℝ) := by
    have hz00 := abs_le.mp (hz_th 0 0); have hz01 := abs_le.mp (hz_th 0 1)
    have hz10 := abs_le.mp (hz_th 1 0); have hz11 := abs_le.mp (hz_th 1 1)
    have hx0 : witnessX 0 0 = 1 := rfl
    have hx1 : witnessX 1 0 = 10001 / 10000 := rfl
    have hd0 : (989 / 1000 : ℝ) ≤ witnessReadoutDiff θ 0 ∧ witnessReadoutDiff θ 0 ≤ 991 / 1000 := by
      dsimp [witnessReadoutDiff]
      constructor <;> linarith [hw1_00.1, hw1_00.2, hw1_10.1, hw1_10.2]
    have hd1 : (1009 / 1000 : ℝ) ≤ witnessReadoutDiff θ 1 ∧ witnessReadoutDiff θ 1 ≤ 1011 / 1000 := by
      dsimp [witnessReadoutDiff]
      constructor <;> linarith [hw1_01.1, hw1_01.2, hw1_11.1, hw1_11.2]
    have hd0_sq : (989 / 1000 : ℝ) ^ 2 ≤ witnessReadoutDiff θ 0 ^ 2 ∧
        witnessReadoutDiff θ 0 ^ 2 ≤ (991 / 1000 : ℝ) ^ 2 :=
      ⟨pow_le_pow_left₀ (by norm_num) hd0.1 2, pow_le_pow_left₀ (by linarith [hd0.1]) hd0.2 2⟩
    have hd1_sq : (1009 / 1000 : ℝ) ^ 2 ≤ witnessReadoutDiff θ 1 ^ 2 ∧
        witnessReadoutDiff θ 1 ^ 2 ≤ (1011 / 1000 : ℝ) ^ 2 :=
      ⟨pow_le_pow_left₀ (by norm_num) hd1.1 2, pow_le_pow_left₀ (by linarith [hd1.1]) hd1.2 2⟩
    have hz0_prod : (1 - 4 / 10 ^ 6 : ℝ) ^ 2 ≤ witnessZ0 θ 0 1 * witnessZ0 θ 0 0 ∧
        witnessZ0 θ 0 1 * witnessZ0 θ 0 0 ≤ (1 + 4 / 10 ^ 6 : ℝ) ^ 2 := by
      have hm1 := mul_le_mul (show (1 - 4 / 10 ^ 6 : ℝ) ≤ witnessZ0 θ 0 1 by linarith [hz01.1])
        (show (1 - 4 / 10 ^ 6 : ℝ) ≤ witnessZ0 θ 0 0 by linarith [hz00.1]) (by norm_num) (by linarith [hz01.1])
      have hm2 := mul_le_mul (show witnessZ0 θ 0 1 ≤ (1 + 4 / 10 ^ 6 : ℝ) by linarith [hz01.2])
        (show witnessZ0 θ 0 0 ≤ (1 + 4 / 10 ^ 6 : ℝ) by linarith [hz00.2]) (by linarith [hz00.1]) (by norm_num)
      exact ⟨by nlinarith [hm1], by nlinarith [hm2]⟩
    have hz1_prod : (1 - 4 / 10 ^ 6 : ℝ) ^ 2 ≤ witnessZ0 θ 1 1 * witnessZ0 θ 1 0 ∧
        witnessZ0 θ 1 1 * witnessZ0 θ 1 0 ≤ (1 + 4 / 10 ^ 6 : ℝ) ^ 2 := by
      have hm1 := mul_le_mul (show (1 - 4 / 10 ^ 6 : ℝ) ≤ witnessZ0 θ 1 1 by linarith [hz11.1])
        (show (1 - 4 / 10 ^ 6 : ℝ) ≤ witnessZ0 θ 1 0 by linarith [hz10.1]) (by norm_num) (by linarith [hz11.1])
      have hm2 := mul_le_mul (show witnessZ0 θ 1 1 ≤ (1 + 4 / 10 ^ 6 : ℝ) by linarith [hz11.2])
        (show witnessZ0 θ 1 0 ≤ (1 + 4 / 10 ^ 6 : ℝ) by linarith [hz10.2]) (by linarith [hz10.1]) (by norm_num)
      exact ⟨by nlinarith [hm1], by nlinarith [hm2]⟩
    dsimp only [c0, witnessC0]; rw [hx0, hx1]
    constructor <;> linarith [hd0_sq.1, hd0_sq.2, hd1_sq.1, hd1_sq.2,
      hz0_prod.1, hz0_prod.2, hz1_prod.1, hz1_prod.2]
  have hD_step_bd : |witnessD θ₂ - witnessD θ| ≤ η / 10 ^ 4 ∧
      |witnessD θ₁ - witnessD θ| ≤ η / 10 ^ 4 := by
    have hD2 := hD_step B₂
    have hD1 := hD_step B₁
    dsimp only [θ₂, θ₁] at hD2 hD1 ⊢
    rw [hD2, hD1, hact.1, hact.2]
    have hz1 := abs_le.mp (hz_diff_th 1); have hz0 := abs_le.mp (hz_diff_th 0)
    have hq1 := hq_th_bd 1; have hq0 := hq_th_bd 0
    have hx1 : witnessX 1 0 = 10001 / 10000 := rfl
    have hx0 : witnessX 0 0 = 1 := rfl
    rw [hx1] at hz1; rw [hx0] at hz0
    have hdz1 : |witnessZ0 θ 0 1 - witnessZ0 θ 1 1| ≤ 3 / 10 ^ 6 := by
      rw [abs_le]; constructor <;> linarith [hz1.1, hz1.2]
    have hdz0 : |witnessZ0 θ 0 0 - witnessZ0 θ 1 0| ≤ 3 / 10 ^ 6 := by
      rw [abs_le]; constructor <;> linarith [hz0.1, hz0.2]
    have hq1_abs : |2 * witnessQ θ 1| ≤ 1 := by
      rw [abs_le]; constructor <;> linarith [hq1.1, hq1.2]
    have hq0_abs : |2 * witnessQ θ 0| ≤ 1 := by
      rw [abs_le]; constructor <;> linarith [hq0.1, hq0.2]
    have hp2' := (witness_abs_mul_le hq1_abs hdz1 (by norm_num)).trans (by norm_num : (1 : ℝ) * (3 / 10 ^ 6) ≤ 1 / 10 ^ 4)
    have hp1' := (witness_abs_mul_le hq0_abs hdz0 (by norm_num)).trans (by norm_num : (1 : ℝ) * (3 / 10 ^ 6) ≤ 1 / 10 ^ 4)
    constructor
    · rw [show 2 * η * witnessQ θ 1 * (witnessZ0 θ 0 1 - witnessZ0 θ 1 1) =
        η * ((2 * witnessQ θ 1) * (witnessZ0 θ 0 1 - witnessZ0 θ 1 1)) by ring,
        abs_mul, abs_of_pos hη_pos]
      exact (mul_le_mul_of_nonneg_left hp2' hη_pos.le).trans_eq (by ring)
    · rw [show 2 * η * witnessQ θ 0 * (witnessZ0 θ 0 0 - witnessZ0 θ 1 0) =
        η * ((2 * witnessQ θ 0) * (witnessZ0 θ 0 0 - witnessZ0 θ 1 0)) by ring,
        abs_mul, abs_of_pos hη_pos]
      exact (mul_le_mul_of_nonneg_left hp1' hη_pos.le).trans_eq (by ring)
  have hq2_approx := witness_q_diff_approx (hexp_m_bd 0).1 (hexp_m_bd 0).2
    (hm2_diff_bd.trans (by dsimp [η, witnessSetting, witnessOpt]; norm_num))
  have hq1_approx := witness_q_diff_approx (hexp_m_bd 1).1 (hexp_m_bd 1).2
    (hm1_diff_bd.trans (by dsimp [η, witnessSetting, witnessOpt]; norm_num))
  dsimp only at hq2_approx hq1_approx
  have hm2_err := hm_step_diff B₂ 0
  have hm1_err := hm_step_diff B₁ 1
  rw [hact.2] at hm2_err
  rw [hact.1] at hm1_err
  have hq2_lo_hi :
      |(witnessQ θ₂ 0 - witnessQ θ 0) + witnessQ θ 0 * (1 - witnessQ θ 0) * (η * witnessQ θ 1 * c0)| ≤
        2 / 10 ^ 8 * η := by
    have h1 := abs_le.mp hq2_approx
    have h2 := abs_le.mp hm2_err
    have hq0_bd := hq_th_bd 0
    have hq0_prod : 0 ≤ witnessQ θ 0 * (1 - witnessQ θ 0) ∧ witnessQ θ 0 * (1 - witnessQ θ 0) ≤ 1 := by
      refine ⟨mul_nonneg (by linarith [hq0_bd.1]) (by linarith [hq0_bd.2]), ?_⟩
      exact (mul_le_mul hq0_bd.2 (show 1 - witnessQ θ 0 ≤ 1 - 1 / (840 / 100) by linarith [hq0_bd.1])
        (by linarith [hq0_bd.2]) (by norm_num)).trans (by norm_num)
    have hm_sq : 3 * (witnessMargin θ₂ 0 - witnessMargin θ 0) ^ 2 ≤ 5 / 10 ^ 9 * η := by
      have hsq := pow_le_pow_left₀ (abs_nonneg _) hm2_diff_bd 2
      rw [sq_abs] at hsq
      have hη_num : 3 * (3 * η) ^ 2 ≤ 5 / 10 ^ 9 * η := by
        dsimp [η, witnessSetting, witnessOpt]; norm_num
      exact (mul_le_mul_of_nonneg_left hsq (by norm_num : (0 : ℝ) ≤ 3)).trans hη_num
    have hm_err_num : 100 * η ^ 2 ≤ 1 / 10 ^ 8 * η := by
      dsimp [η, witnessSetting, witnessOpt]; norm_num
    have hsplit :
        (witnessQ θ₂ 0 - witnessQ θ 0) + witnessQ θ 0 * (1 - witnessQ θ 0) * (η * witnessQ θ 1 * c0) =
        ((witnessQ θ₂ 0 - witnessQ θ 0) +
          witnessQ θ 0 * (1 - witnessQ θ 0) * (witnessMargin θ₂ 0 - witnessMargin θ 0)) -
        witnessQ θ 0 * (1 - witnessQ θ 0) *
          ((witnessMargin θ₂ 0 - witnessMargin θ 0) - η * witnessQ θ 1 * c0) := by ring
    rw [hsplit]
    have hterm1 : |(witnessQ θ₂ 0 - witnessQ θ 0) +
        witnessQ θ 0 * (1 - witnessQ θ 0) * (witnessMargin θ₂ 0 - witnessMargin θ 0)| ≤ 5 / 10 ^ 9 * η :=
      hq2_approx.trans hm_sq
    have hterm2 : |witnessQ θ 0 * (1 - witnessQ θ 0) *
        ((witnessMargin θ₂ 0 - witnessMargin θ 0) - η * witnessQ θ 1 * c0)| ≤ 1 / 10 ^ 8 * η := by
      rw [abs_mul, abs_of_nonneg hq0_prod.1]
      exact (mul_le_mul hq0_prod.2 (hm2_err.trans hm_err_num) (abs_nonneg _) (by norm_num)).trans_eq (one_mul _)
    exact (abs_sub _ _).trans (by linarith [hterm1, hterm2, hη_pos])
  have hq1_lo_hi :
      |(witnessQ θ₁ 1 - witnessQ θ 1) + witnessQ θ 1 * (1 - witnessQ θ 1) * (η * witnessQ θ 0 * c0)| ≤
        2 / 10 ^ 8 * η := by
    have h1 := abs_le.mp hq1_approx
    have h2 := abs_le.mp hm1_err
    have hq1_bd := hq_th_bd 1
    have hq1_prod : 0 ≤ witnessQ θ 1 * (1 - witnessQ θ 1) ∧ witnessQ θ 1 * (1 - witnessQ θ 1) ≤ 1 := by
      refine ⟨mul_nonneg (by linarith [hq1_bd.1]) (by linarith [hq1_bd.2]), ?_⟩
      exact (mul_le_mul hq1_bd.2 (show 1 - witnessQ θ 1 ≤ 1 - 1 / (840 / 100) by linarith [hq1_bd.1])
        (by linarith [hq1_bd.2]) (by norm_num)).trans (by norm_num)
    have hm_sq : 3 * (witnessMargin θ₁ 1 - witnessMargin θ 1) ^ 2 ≤ 5 / 10 ^ 9 * η := by
      have hsq := pow_le_pow_left₀ (abs_nonneg _) hm1_diff_bd 2
      rw [sq_abs] at hsq
      have hη_num : 3 * (3 * η) ^ 2 ≤ 5 / 10 ^ 9 * η := by
        dsimp [η, witnessSetting, witnessOpt]; norm_num
      exact (mul_le_mul_of_nonneg_left hsq (by norm_num : (0 : ℝ) ≤ 3)).trans hη_num
    have hm_err_num : 100 * η ^ 2 ≤ 1 / 10 ^ 8 * η := by
      dsimp [η, witnessSetting, witnessOpt]; norm_num
    have hc1_eq :
        witnessReadoutDiff θ 0 ^ 2 * (witnessX 0 0 * witnessX 1 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX 0 0 * witnessX 1 0 + 1) +
          2 * (witnessZ0 θ 0 0 * witnessZ0 θ 0 1 + witnessZ0 θ 1 0 * witnessZ0 θ 1 1 + 1) = c0 := by
      dsimp [c0, witnessC0]; ring
    change |witnessMargin θ₁ 1 - witnessMargin θ 1 - η * witnessQ θ 0 *
        (witnessReadoutDiff θ 0 ^ 2 * (witnessX 0 0 * witnessX 1 0 + 1) +
          witnessReadoutDiff θ 1 ^ 2 * (witnessX 0 0 * witnessX 1 0 + 1) +
          2 * (witnessZ0 θ 0 0 * witnessZ0 θ 0 1 + witnessZ0 θ 1 0 * witnessZ0 θ 1 1 + 1))| ≤
        100 * η ^ 2 at hm1_err
    rw [hc1_eq] at hm1_err
    have hsplit :
        (witnessQ θ₁ 1 - witnessQ θ 1) + witnessQ θ 1 * (1 - witnessQ θ 1) * (η * witnessQ θ 0 * c0) =
        ((witnessQ θ₁ 1 - witnessQ θ 1) +
          witnessQ θ 1 * (1 - witnessQ θ 1) * (witnessMargin θ₁ 1 - witnessMargin θ 1)) -
        witnessQ θ 1 * (1 - witnessQ θ 1) *
          ((witnessMargin θ₁ 1 - witnessMargin θ 1) - η * witnessQ θ 0 * c0) := by ring
    rw [hsplit]
    have hterm1 : |(witnessQ θ₁ 1 - witnessQ θ 1) +
        witnessQ θ 1 * (1 - witnessQ θ 1) * (witnessMargin θ₁ 1 - witnessMargin θ 1)| ≤ 5 / 10 ^ 9 * η :=
      hq1_approx.trans hm_sq
    have hterm2 : |witnessQ θ 1 * (1 - witnessQ θ 1) *
        ((witnessMargin θ₁ 1 - witnessMargin θ 1) - η * witnessQ θ 0 * c0)| ≤ 1 / 10 ^ 8 * η := by
      rw [abs_mul, abs_of_nonneg hq1_prod.1]
      exact (mul_le_mul hq1_prod.2 (hm1_err.trans hm_err_num) (abs_nonneg _) (by norm_num)).trans_eq (one_mul _)
    exact (abs_sub _ _).trans (by linarith [hterm1, hterm2, hη_pos])
  have hD2_bd : witnessD θ₂ ∈ Set.Icc (-(2 / 100) - 1 / 10 ^ 9 : ℝ) (-(2 / 100) + 1 / 10 ^ 9) := by
    have h := abs_le.mp hD_step_bd.1
    have hη_le : η / 10 ^ 4 ≤ 1 / 10 ^ 10 := by dsimp [η, witnessSetting, witnessOpt]; norm_num
    exact ⟨by linarith [hD_th.1, h.1, hη_le], by linarith [hD_th.2, h.2, hη_le]⟩
  have hD1_bd : witnessD θ₁ ∈ Set.Icc (-(2 / 100) - 1 / 10 ^ 9 : ℝ) (-(2 / 100) + 1 / 10 ^ 9) := by
    have h := abs_le.mp hD_step_bd.2
    have hη_le : η / 10 ^ 4 ≤ 1 / 10 ^ 10 := by dsimp [η, witnessSetting, witnessOpt]; norm_num
    exact ⟨by linarith [hD_th.1, h.1, hη_le], by linarith [hD_th.2, h.2, hη_le]⟩
  exact ⟨hq_th_bd, hq0_q1_diff, hc0_bd, hD_cancel, hq2_lo_hi, hq1_lo_hi, hD2_bd, hD1_bd⟩

end
end
end Paper.CoherentFitting
