module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassReLU.Setup
public import Paper.Witnesses.TwoClassReLU.BallBounds
public import Paper.Witnesses.TwoClassReLU.MarginAndGrad
public import Paper.Witnesses.TwoClassReLU.CommutatorSetup
public import Paper.Witnesses.TwoClassReLU.CommutatorStep
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Commutator — Normal-Projected Commutator Bounds

Proves `witness_comm_perp_bounds` from `CommutatorSetup` and `CommutatorStep`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma witness_comm_perp_T_main
    (θ : VanillaParams witnessSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let θ₁ := vanillaCESGDStep witnessSetting B₁ θ
    let θ₂ := vanillaCESGDStep witnessSetting B₂ θ
    let η := witnessSetting.opt.η
    let D := witnessD
    (241 / 10 ^ 9 : ℝ) * η ≤
      -witnessX 0 0 * (witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ +
      witnessX 1 0 * (witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁ ∧
    -witnessX 0 0 * (witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ +
      witnessX 1 0 * (witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁ ≤
      (259 / 10 ^ 9 : ℝ) * η := by
  intro θ₁ θ₂ η D
  have hη_pos : 0 < η := by dsimp [η, witnessSetting, witnessOpt]; norm_num
  obtain ⟨hq_th_bd, hq0_q1_diff, hc0_bd, _, hq2_lo_hi, hq1_lo_hi, hD2_bd, hD1_bd⟩ :=
    witness_comm_perp_step_bounds θ B₁ B₂ hsub hact
  set c0 := witnessC0 θ
  have hq0 := hq_th_bd 0; have hq1 := hq_th_bd 1
  have hx0_eq : witnessX 0 0 = 1 := rfl
  have hx1_eq : witnessX 1 0 = 10001 / 10000 := rfl
  set Q2 := witnessQ θ 0 * (1 - witnessQ θ 0) * (η * witnessQ θ 1 * c0)
  set Q1 := witnessQ θ 1 * (1 - witnessQ θ 1) * (η * witnessQ θ 0 * c0)
  have hdiff_q12 : |Q2 - Q1| ≤ 1 / 10 ^ 8 * η := by
    have hsimp : Q2 - Q1 = η * ((c0 * witnessQ θ 0 * witnessQ θ 1) * (witnessQ θ 1 - witnessQ θ 0)) := by
      dsimp [Q2, Q1]; ring
    rw [hsimp]
    have h1 : |c0 * witnessQ θ 0 * witnessQ θ 1| ≤ 1 / 5 := by
      have hcq0 := mul_le_mul hc0_bd.2 hq0.2 (by linarith [hq0.1]) (by linarith [hc0_bd.1])
      have hcq01 := mul_le_mul hcq0 hq1.2 (by linarith [hq1.1]) (mul_nonneg (by linarith [hc0_bd.1]) (by linarith [hq0.1]))
      have hnn : 0 ≤ c0 * witnessQ θ 0 * witnessQ θ 1 :=
        mul_nonneg (mul_nonneg (by linarith [hc0_bd.1]) (by linarith [hq0.1])) (by linarith [hq1.1])
      rw [abs_of_nonneg hnn]; exact hcq01.trans (by norm_num)
    have h2 : |witnessQ θ 1 - witnessQ θ 0| ≤ 2 / 10 ^ 8 := by rwa [abs_sub_comm]
    rw [abs_mul, abs_of_pos hη_pos]
    exact (mul_le_mul_of_nonneg_left
      ((witness_abs_mul_le h1 h2 (by norm_num)).trans (by norm_num : (1 / 5 : ℝ) * (2 / 10 ^ 8) ≤ 1 / 10 ^ 8))
      hη_pos.le).trans_eq (mul_comm _ _)
  have hmain_coef :
      (247 / 10 ^ 9 : ℝ) * η ≤ (1 / 10000 : ℝ) * Q2 * (2 / 100) ∧
      (1 / 10000 : ℝ) * Q2 * (2 / 100) ≤ (253 / 10 ^ 9 : ℝ) * η := by
    have hq0_prod : (1 / (840 / 100) : ℝ) * (1 - 1 / (838 / 100)) ≤
          witnessQ θ 0 * (1 - witnessQ θ 0) ∧
        witnessQ θ 0 * (1 - witnessQ θ 0) ≤ (1 / (838 / 100) : ℝ) * (1 - 1 / (840 / 100)) :=
      ⟨mul_le_mul hq0.1 (show 1 - 1 / (838 / 100 : ℝ) ≤ 1 - witnessQ θ 0 by linarith [hq0.2])
        (by norm_num) (by linarith [hq0.1]),
       mul_le_mul hq0.2 (show 1 - witnessQ θ 0 ≤ 1 - 1 / (840 / 100 : ℝ) by linarith [hq0.1])
        (by linarith [hq0.2]) (by norm_num)⟩
    have hqc_lo : (124 / 1000 : ℝ) * η ≤ Q2 := by
      dsimp [Q2]
      have hηq1c := mul_le_mul (mul_le_mul_of_nonneg_left hq1.1 hη_pos.le) hc0_bd.1
        (by norm_num) (mul_nonneg hη_pos.le (by linarith [hq1.1]))
      have hfull := mul_le_mul hq0_prod.1 hηq1c
        (mul_nonneg (mul_nonneg hη_pos.le (by norm_num)) (by norm_num)) (by linarith [hq0_prod.1])
      linarith [hfull]
    have hqc_hi : Q2 ≤ (126 / 1000 : ℝ) * η := by
      dsimp [Q2]
      have hηq1c := mul_le_mul (mul_le_mul_of_nonneg_left hq1.2 hη_pos.le) hc0_bd.2
        (by linarith [hc0_bd.1]) (mul_nonneg hη_pos.le (by norm_num))
      have hfull := mul_le_mul hq0_prod.2 hηq1c
        (mul_nonneg (mul_nonneg hη_pos.le (by linarith [hq1.1])) (by linarith [hc0_bd.1])) (by norm_num)
      linarith [hfull]
    constructor <;> linarith [hqc_lo, hqc_hi]
  have hD2_abs : |D θ₂| ≤ 21 / 1000 := by rw [abs_le]; constructor <;> linarith [hD2_bd.1, hD2_bd.2]
  have hD1_abs : |D θ₁| ≤ 21 / 1000 := by rw [abs_le]; constructor <;> linarith [hD1_bd.1, hD1_bd.2]
  have hD2_err : |D θ₂ + 2 / 100| ≤ 1 / 10 ^ 9 := by rw [abs_le]; constructor <;> linarith [hD2_bd.1, hD2_bd.2]
  have hD1_err : |D θ₁ + 2 / 100| ≤ 1 / 10 ^ 9 := by rw [abs_le]; constructor <;> linarith [hD1_bd.1, hD1_bd.2]
  have hQ2_abs : |Q2| ≤ (1 / 2 : ℝ) * η := by
    dsimp [Q2]
    have h0p : 0 ≤ witnessQ θ 0 * (1 - witnessQ θ 0) ∧ witnessQ θ 0 * (1 - witnessQ θ 0) ≤ 1 / 4 :=
      ⟨mul_nonneg (by linarith [hq0.1]) (by linarith [hq0.2]),
       (mul_le_mul hq0.2 (show 1 - witnessQ θ 0 ≤ 1 - 1 / (840 / 100 : ℝ) by linarith [hq0.1])
        (show (0 : ℝ) ≤ 1 - witnessQ θ 0 by linarith [hq0.2]) (by norm_num)).trans (by norm_num)⟩
    have hq1c : 0 ≤ η * witnessQ θ 1 * c0 ∧ η * witnessQ θ 1 * c0 ≤ 2 * η := by
      refine ⟨mul_nonneg (mul_nonneg hη_pos.le (by linarith [hq1.1])) (by linarith [hc0_bd.1]), ?_⟩
      have hmul := mul_le_mul hq1.2 hc0_bd.2 (by linarith [hc0_bd.1]) (by norm_num)
      have hmul2 := mul_le_mul_of_nonneg_left (hmul.trans (by norm_num : (1 / (838 / 100) : ℝ) * (1001 / 100) ≤ 2)) hη_pos.le
      linarith [hmul2]
    rw [abs_of_nonneg (mul_nonneg h0p.1 hq1c.1)]
    exact (mul_le_mul h0p.2 hq1c.2 hq1c.1 (by norm_num)).trans_eq (by ring)
  have hQ1_abs : |Q1| ≤ (1 / 2 : ℝ) * η := by
    dsimp [Q1]
    have h1p : 0 ≤ witnessQ θ 1 * (1 - witnessQ θ 1) ∧ witnessQ θ 1 * (1 - witnessQ θ 1) ≤ 1 / 4 :=
      ⟨mul_nonneg (by linarith [hq1.1]) (by linarith [hq1.2]),
       (mul_le_mul hq1.2 (show 1 - witnessQ θ 1 ≤ 1 - 1 / (840 / 100 : ℝ) by linarith [hq1.1])
        (show (0 : ℝ) ≤ 1 - witnessQ θ 1 by linarith [hq1.2]) (by norm_num)).trans (by norm_num)⟩
    have hq0c : 0 ≤ η * witnessQ θ 0 * c0 ∧ η * witnessQ θ 0 * c0 ≤ 2 * η := by
      refine ⟨mul_nonneg (mul_nonneg hη_pos.le (by linarith [hq0.1])) (by linarith [hc0_bd.1]), ?_⟩
      have hmul := mul_le_mul hq0.2 hc0_bd.2 (by linarith [hc0_bd.1]) (by norm_num)
      have hmul2 := mul_le_mul_of_nonneg_left (hmul.trans (by norm_num : (1 / (838 / 100) : ℝ) * (1001 / 100) ≤ 2)) hη_pos.le
      linarith [hmul2]
    rw [abs_of_nonneg (mul_nonneg h1p.1 hq0c.1)]
    exact (mul_le_mul h1p.2 hq0c.2 hq0c.1 (by norm_num)).trans_eq (by ring)
  have he1 : |-(witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂| ≤ 1 / 10 ^ 9 * η := by
    rw [show -(witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂ = -((witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂) by ring, abs_neg]
    exact (witness_abs_mul_le hq2_lo_hi hD2_abs (by positivity)).trans
      (by rw [show 2 / 10 ^ 8 * η * (21 / 1000) = (2 / 10 ^ 8 * (21 / 1000)) * η by ring]
          exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have he2 : |(10001 / 10000 : ℝ) * (witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁| ≤ 1 / 10 ^ 9 * η := by
    rw [show (10001 / 10000 : ℝ) * (witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁ =
      (10001 / 10000 : ℝ) * ((witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁) by ring, abs_mul, abs_of_nonneg (by norm_num)]
    have hmul := mul_le_mul_of_nonneg_left (witness_abs_mul_le hq1_lo_hi hD1_abs (by positivity))
      (by norm_num : (0 : ℝ) ≤ 10001 / 10000)
    exact hmul.trans (by
      rw [show (10001 / 10000 : ℝ) * (2 / 10 ^ 8 * η * (21 / 1000)) =
        ((10001 / 10000 : ℝ) * (2 / 10 ^ 8 * (21 / 1000))) * η by ring]
      exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have he3 : |Q2 * (D θ₂ + 2 / 100)| ≤ 1 / 10 ^ 9 * η :=
    (witness_abs_mul_le hQ2_abs hD2_err (by positivity)).trans
      (by rw [show (1 / 2 : ℝ) * η * (1 / 10 ^ 9) = ((1 / 2 : ℝ) * (1 / 10 ^ 9)) * η by ring]
          exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have he4 : |-(10001 / 10000 : ℝ) * Q1 * (D θ₁ + 2 / 100)| ≤ 1 / 10 ^ 9 * η := by
    rw [show -(10001 / 10000 : ℝ) * Q1 * (D θ₁ + 2 / 100) = -(10001 / 10000 : ℝ) * (Q1 * (D θ₁ + 2 / 100)) by ring,
      abs_mul, abs_neg, abs_of_nonneg (by norm_num)]
    have hmul := mul_le_mul_of_nonneg_left (witness_abs_mul_le hQ1_abs hD1_err (by positivity))
      (by norm_num : (0 : ℝ) ≤ 10001 / 10000)
    exact hmul.trans (by
      rw [show (10001 / 10000 : ℝ) * ((1 / 2 : ℝ) * η * (1 / 10 ^ 9)) =
        ((10001 / 10000 : ℝ) * ((1 / 2 : ℝ) * (1 / 10 ^ 9))) * η by ring]
      exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have he5 : |-(10001 / 10000 : ℝ) * (Q2 - Q1) * (2 / 100)| ≤ 1 / 10 ^ 9 * η := by
    rw [show -(10001 / 10000 : ℝ) * (Q2 - Q1) * (2 / 100) = (-((10001 / 10000 : ℝ) * (2 / 100))) * (Q2 - Q1) by ring,
      abs_mul, abs_neg, abs_of_nonneg (by norm_num)]
    have hmul := mul_le_mul_of_nonneg_left hdiff_q12 (by norm_num : (0 : ℝ) ≤ (10001 / 10000) * (2 / 100))
    exact hmul.trans (by
      rw [show (10001 / 10000 : ℝ) * (2 / 100) * (1 / 10 ^ 8 * η) =
        ((10001 / 10000 : ℝ) * (2 / 100) * (1 / 10 ^ 8)) * η by ring]
      exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have hdecomp :
      -witnessX 0 0 * (witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ +
        witnessX 1 0 * (witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁ =
      (1 / 10000 : ℝ) * Q2 * (2 / 100) +
        (-(witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂ +
         (10001 / 10000 : ℝ) * (witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁ +
         Q2 * (D θ₂ + 2 / 100) +
         (-(10001 / 10000 : ℝ) * Q1 * (D θ₁ + 2 / 100)) +
         (-(10001 / 10000 : ℝ) * (Q2 - Q1) * (2 / 100))) := by
    rw [hx0_eq, hx1_eq]; ring
  rw [hdecomp]
  have herr_sum :
      |-(witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂ +
       (10001 / 10000 : ℝ) * (witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁ +
       Q2 * (D θ₂ + 2 / 100) +
       (-(10001 / 10000 : ℝ) * Q1 * (D θ₁ + 2 / 100)) +
       (-(10001 / 10000 : ℝ) * (Q2 - Q1) * (2 / 100))| ≤ 5 / 10 ^ 9 * η := by
    calc _ ≤ |-(witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂ +
              (10001 / 10000 : ℝ) * (witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁ +
              Q2 * (D θ₂ + 2 / 100) +
              (-(10001 / 10000 : ℝ) * Q1 * (D θ₁ + 2 / 100))| +
            |-(10001 / 10000 : ℝ) * (Q2 - Q1) * (2 / 100)| := abs_add_le _ _
      _ ≤ (|-(witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂ +
              (10001 / 10000 : ℝ) * (witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁ +
              Q2 * (D θ₂ + 2 / 100)| +
            |-(10001 / 10000 : ℝ) * Q1 * (D θ₁ + 2 / 100)|) +
            1 / 10 ^ 9 * η := add_le_add (abs_add_le _ _) he5
      _ ≤ ((|-(witnessQ θ₂ 0 - witnessQ θ 0 + Q2) * D θ₂ +
              (10001 / 10000 : ℝ) * (witnessQ θ₁ 1 - witnessQ θ 1 + Q1) * D θ₁| +
            |Q2 * (D θ₂ + 2 / 100)|) + 1 / 10 ^ 9 * η) + 1 / 10 ^ 9 * η :=
          add_le_add (add_le_add (abs_add_le _ _) he4) le_rfl
      _ ≤ (((1 / 10 ^ 9 * η + 1 / 10 ^ 9 * η) + 1 / 10 ^ 9 * η) + 1 / 10 ^ 9 * η) + 1 / 10 ^ 9 * η :=
          add_le_add (add_le_add (add_le_add ((abs_add_le _ _).trans (add_le_add he1 he2)) he3) le_rfl) le_rfl
      _ = 5 / 10 ^ 9 * η := by ring
  have herr := abs_le.mp herr_sum
  constructor <;> linarith [hmain_coef.1, hmain_coef.2, herr.1, herr.2]

private lemma witness_comm_perp_p0_bounds
    (θ : VanillaParams witnessSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let p0 := (vanillaCommPerp witnessSetting
      (witnessLayout.layer0CopyIdx witnessLayout_ℓ0) 0 θ B₁ B₂ 0 0) 0
    let η := witnessSetting.opt.η
    (120 / 10 ^ 9 : ℝ) * η ^ 2 ≤ p0 ∧ p0 ≤ (130 / 10 ^ 9 : ℝ) * η ^ 2 := by
  intro p0 η
  have hη_pos : 0 < η := by dsimp [η, witnessSetting, witnessOpt]; norm_num
  set θ₁ := vanillaCESGDStep witnessSetting B₁ θ
  set θ₂ := vanillaCESGDStep witnessSetting B₂ θ
  have hball0 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 :=
    hsub.trans (by norm_num)
  have hball1 : ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 6 :=
    witness_step_stays_in_larger_ball θ B₁ hball0
  have hball2 : ‖vanillaParamsToEuclid θ₂ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 6 :=
    witness_step_stays_in_larger_ball θ B₂ hball0
  have hp0 := witness_ball_bounds θ (hball0.trans (by norm_num))
  have hp1 := witness_ball_bounds θ₁ hball1
  have hp2 := witness_ball_bounds θ₂ hball2
  have hcomm_eq :
      sgdComm (vanillaEuclidMiniBatchCEGrad witnessSetting B₁)
        (vanillaEuclidMiniBatchCEGrad witnessSetting B₂) η (vanillaParamsToEuclid θ) =
      η • ((vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ₂) -
          vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) -
        (vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ₁) -
          vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ))) := by
    have hθ1_eu :
        vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ) =
          vanillaParamsToEuclid θ₁ := by ext ⟨i, idx⟩; cases idx <;> rfl
    have hθ2_eu :
        vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad witnessSetting B₂ (vanillaParamsToEuclid θ) =
          vanillaParamsToEuclid θ₂ := by ext ⟨i, idx⟩; cases idx <;> rfl
    rw [Paper.Math.DynamicEoS.sgdComm_eq_eta_sub_diff, hθ1_eu, hθ2_eu, ← smul_sub]
  have hrow : ∀ (ϑ : VanillaParams witnessSetting.model) (hϑ : WitnessBallBounds ϑ)
      (B : Fin 1 → Fin 2) (j : Fin 2),
      vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid ϑ) ⟨0, Sum.inl (j, 0)⟩ =
        -(witnessQ ϑ (B 0)) * witnessReadoutDiff ϑ j * witnessX (B 0) 0 := by
    intro ϑ hϑ B j
    have hrt : euclidToVanillaParams (vanillaParamsToEuclid ϑ) = ϑ := by ext i; rfl
    change (vanillaMiniBatchCEGrad witnessSetting B (euclidToVanillaParams (vanillaParamsToEuclid ϑ)) 0).W j 0 = _
    rw [hrt, witness_mb_0W B ϑ j]
    exact hϑ.hg0_W (B 0) j
  let D : VanillaParams witnessSetting.model → ℝ := witnessD
  have hp0_eq :
      p0 = (η / 2 : ℝ) *
        (-witnessX 0 0 * ((witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ + witnessQ θ 0 * (D θ₂ - D θ)) +
          witnessX 1 0 * ((witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁ + witnessQ θ 1 * (D θ₁ - D θ))) := by
    have hraw : ∀ j : Fin 2,
        (euclidLayerRowSlice witnessSetting.model 0
          (witnessLayout.layer0CopyIdx (fun _ => rfl) 0 0 j)
          (sgdComm (vanillaEuclidMiniBatchCEGrad witnessSetting B₁)
            (vanillaEuclidMiniBatchCEGrad witnessSetting B₂) η (vanillaParamsToEuclid θ))) 0 =
        (sgdComm (vanillaEuclidMiniBatchCEGrad witnessSetting B₁)
          (vanillaEuclidMiniBatchCEGrad witnessSetting B₂) η (vanillaParamsToEuclid θ))
          ⟨0, Sum.inl (j, 0)⟩ := fun _ => rfl
    have hp0_raw :
        p0 = ((sgdComm (vanillaEuclidMiniBatchCEGrad witnessSetting B₁)
            (vanillaEuclidMiniBatchCEGrad witnessSetting B₂) η (vanillaParamsToEuclid θ))
            ⟨0, Sum.inl (0, 0)⟩ -
          (sgdComm (vanillaEuclidMiniBatchCEGrad witnessSetting B₁)
            (vanillaEuclidMiniBatchCEGrad witnessSetting B₂) η (vanillaParamsToEuclid θ))
            ⟨0, Sum.inl (1, 0)⟩) / 2 := by
      dsimp only [p0, vanillaCommPerp]
      erw [Fin.sum_univ_two, PiLp.sub_apply, PiLp.smul_apply, PiLp.add_apply]
      simp only [smul_eq_mul]
      erw [hraw 0, hraw 1]
      rw [show (1 / ((2 : ℕ) : ℝ)) = 1 / 2 by norm_num]
      ring
    rw [hp0_raw, hcomm_eq]
    simp only [PiLp.smul_apply, PiLp.sub_apply, smul_eq_mul]
    rw [hrow θ₂ hp2 B₁ 0, hrow θ hp0 B₁ 0, hrow θ₁ hp1 B₂ 0, hrow θ hp0 B₂ 0,
      hrow θ₂ hp2 B₁ 1, hrow θ hp0 B₁ 1, hrow θ₁ hp1 B₂ 1, hrow θ hp0 B₂ 1, hact.1, hact.2]
    dsimp [D, witnessD]
    ring
  obtain ⟨_, _, _, hD_cancel, _, _, _, _⟩ :=
    witness_comm_perp_step_bounds θ B₁ B₂ hsub hact
  have hT_main := witness_comm_perp_T_main θ B₁ B₂ hsub hact
  have hcancel := abs_le.mp hD_cancel
  rw [hp0_eq]
  have hsum_bd :
      (240 / 10 ^ 9 : ℝ) * η ≤
        -witnessX 0 0 * ((witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ + witnessQ θ 0 * (D θ₂ - D θ)) +
          witnessX 1 0 * ((witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁ + witnessQ θ 1 * (D θ₁ - D θ)) ∧
      -witnessX 0 0 * ((witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ + witnessQ θ 0 * (D θ₂ - D θ)) +
          witnessX 1 0 * ((witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁ + witnessQ θ 1 * (D θ₁ - D θ)) ≤
        (260 / 10 ^ 9 : ℝ) * η := by
    have hsplit :
        -witnessX 0 0 * ((witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ + witnessQ θ 0 * (D θ₂ - D θ)) +
          witnessX 1 0 * ((witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁ + witnessQ θ 1 * (D θ₁ - D θ)) =
        (-witnessX 0 0 * (witnessQ θ₂ 0 - witnessQ θ 0) * D θ₂ +
          witnessX 1 0 * (witnessQ θ₁ 1 - witnessQ θ 1) * D θ₁) +
        (-witnessX 0 0 * witnessQ θ 0 * (D θ₂ - D θ) +
          witnessX 1 0 * witnessQ θ 1 * (D θ₁ - D θ)) := by ring
    rw [hsplit]
    constructor <;> linarith [hT_main.1, hT_main.2, hcancel.1, hcancel.2, hη_pos]
  constructor
  · exact (mul_le_mul_of_nonneg_left hsum_bd.1 (by linarith [hη_pos] : (0 : ℝ) ≤ η / 2)).trans_eq' (by ring)
  · exact (mul_le_mul_of_nonneg_left hsum_bd.2 (by linarith [hη_pos] : (0 : ℝ) ≤ η / 2)).trans_eq (by ring)

lemma witness_comm_perp_bounds
    (θ : VanillaParams witnessSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let a := vanillaCCAlloc witnessSetting witnessLayout 0 θ 0
    let p0 := (vanillaCommPerp witnessSetting
      (witnessLayout.layer0CopyIdx witnessLayout_ℓ0) 0 θ B₁ B₂ 0 0) 0
    let η := witnessSetting.opt.η
    (54 / 10 ^ 21 : ℝ) ≤ a 0 - 1 / 2 ∧ a 0 - 1 / 2 ≤ (57 / 10 ^ 21 : ℝ) ∧
    (120 / 10 ^ 9 : ℝ) * η ^ 2 ≤ p0 ∧ p0 ≤ (130 / 10 ^ 9 : ℝ) * η ^ 2 :=
  ⟨(witness_ccAlloc_bounds θ hsub).1, (witness_ccAlloc_bounds θ hsub).2,
    (witness_comm_perp_p0_bounds θ B₁ B₂ hsub hact).1,
    (witness_comm_perp_p0_bounds θ B₁ B₂ hsub hact).2⟩

end
end
end Paper.CoherentFitting
