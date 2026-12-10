module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.CommutatorStep
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.CommutatorTerms — `.tanh` `term_q` and `term_Df` Bounds

Proves `tanh_term_q_bounds` and `tanh_term_Df_bounds` using symbolic `(x₁ - x₀)` cancellation
and 2nd-order Taylor estimates for `Real.tanh` and `1 - Real.tanh^2`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma tanh_Df_step_diff_le
    (θ : VanillaParams tanhSetting.model)
    (B : Fin 1 → Fin 2)
    (u : Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22) :
    let ϑ := vanillaCESGDStep tanhSetting B θ
    |tanhDf ϑ u - tanhDf θ u| ≤ 1 / 10 ^ 8 := by
  intro ϑ
  let η := tanhSetting.opt.η
  have hη_pos : 0 < η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  have hp := tanh_ball_bounds θ (hsub.trans (by norm_num))
  have hp' := tanh_ball_bounds ϑ (tanh_step_stays_in_larger_ball θ B (hsub.trans (by norm_num)))
  obtain ⟨_, hst, _, _, _, _, _, _⟩ := tanh_step_prox_bounds θ B hsub
  have hd_step : ∀ j : Fin 2, |tanhReadoutDiff ϑ j - tanhReadoutDiff θ j| ≤ 2 * η := fun j => by
    rw [(hst j u).2.2]
    have hq : |tanhQ θ (B 0)| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp.hq_bd (B 0)).1], (hp.hq_bd (B 0)).2⟩
    have hh : |tanhH0 θ j (B 0)| ≤ 1 :=
      abs_le.mpr ⟨by linarith only [(hp.hh0_bd j (B 0)).1], (hp.hh0_bd j (B 0)).2⟩
    rw [show 2 * η * tanhQ θ (B 0) * tanhH0 θ j (B 0) =
      2 * η * (tanhQ θ (B 0) * tanhH0 θ j (B 0)) by ring,
      abs_mul, abs_of_pos (mul_pos (by norm_num) hη_pos)]
    exact (mul_le_mul_of_nonneg_left ((witness_abs_mul_le hq hh (by norm_num)).trans_eq (one_mul _))
      (by positivity)).trans_eq (mul_one _)
  have hs_step : ∀ j : Fin 2, |tanhS0 ϑ j u - tanhS0 θ j u| ≤ 8 * η := fun j =>
    (tanh_deriv_lipschitz _ _).trans (by have h : |tanhZ0 ϑ j u - tanhZ0 θ j u| ≤ 4 * η := (hst j u).2.1; linarith only [h])
  have hterm : ∀ j : Fin 2,
      |tanhReadoutDiff ϑ j * tanhS0 ϑ j u - tanhReadoutDiff θ j * tanhS0 θ j u| ≤ 18 * η := fun j => by
    have hd_a : |tanhReadoutDiff θ j| ≤ 2 :=
      abs_le.mpr ⟨by linarith only [(hp.hd_bd j).1], by linarith only [(hp.hd_bd j).2]⟩
    have hs_a : |tanhS0 ϑ j u| ≤ 1 :=
      abs_le.mpr ⟨by linarith only [(hp'.hs0_bd j u).1], (hp'.hs0_bd j u).2⟩
    have hid : tanhReadoutDiff ϑ j * tanhS0 ϑ j u - tanhReadoutDiff θ j * tanhS0 θ j u =
        (tanhReadoutDiff ϑ j - tanhReadoutDiff θ j) * tanhS0 ϑ j u +
          tanhReadoutDiff θ j * (tanhS0 ϑ j u - tanhS0 θ j u) := by ring
    rw [hid]
    exact (abs_add_le _ _).trans ((add_le_add
      (witness_abs_mul_le (hd_step j) hs_a (by positivity))
      (witness_abs_mul_le hd_a (hs_step j) (by norm_num))).trans_eq (by ring))
  have hid : tanhDf ϑ u - tanhDf θ u =
      (tanhReadoutDiff ϑ 0 * tanhS0 ϑ 0 u - tanhReadoutDiff θ 0 * tanhS0 θ 0 u) -
        (tanhReadoutDiff ϑ 1 * tanhS0 ϑ 1 u - tanhReadoutDiff θ 1 * tanhS0 θ 1 u) := by
    dsimp [tanhDf]; ring
  rw [hid]
  have h36 : 36 * η ≤ 1 / 10 ^ 8 := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  exact ((abs_sub _ _).trans (add_le_add (hterm 0) (hterm 1))).trans (by linarith only [h36])

set_option maxHeartbeats 800000 in
lemma tanh_term_q_bounds
    (θ : VanillaParams tanhSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let θ₁ := vanillaCESGDStep tanhSetting B₁ θ
    let θ₂ := vanillaCESGDStep tanhSetting B₂ θ
    let η := tanhSetting.opt.η
    (380 / 10 ^ 9 : ℝ) * η ≤
      -tanhX 0 0 * (tanhQ θ₂ 0 - tanhQ θ 0) * tanhDf θ₂ 0 +
      tanhX 1 0 * (tanhQ θ₁ 1 - tanhQ θ 1) * tanhDf θ₁ 1 ∧
    -tanhX 0 0 * (tanhQ θ₂ 0 - tanhQ θ 0) * tanhDf θ₂ 0 +
      tanhX 1 0 * (tanhQ θ₁ 1 - tanhQ θ 1) * tanhDf θ₁ 1 ≤
      (580 / 10 ^ 9 : ℝ) * η := by
  intro θ₁ θ₂ η
  have hη_pos : 0 < η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  obtain ⟨hexp_m_bd, hq_th_bd, hq0_q1_diff⟩ := tanh_comm_perp_q_th θ hsub
  obtain ⟨_, _, hDf_th_diff, _, hDf_lo, hDf_hi, hDf1_lo, hDf1_hi⟩ := tanh_step_prox_bounds θ B₁ hsub
  obtain ⟨hm1_lo, hm1_hi, hm2_abs, hm1_abs, hm2_m1_bd⟩ :=
    tanh_margin_step_diff_bounds θ B₁ B₂ hsub hact
  have hm_th : ∀ u : Fin 2, (2 : ℝ) ≤ Real.exp (tanhMargin θ u) := fun u =>
    (by norm_num : (2 : ℝ) ≤ 247 / 100).trans (hexp_m_bd u).1
  have hη_3 : 3 * η ≤ 1 / 10 := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  have hq2_ap := tanh_q_diff_approx (hm_th 0) (hm2_abs.trans hη_3)
  have hq1_ap := tanh_q_diff_approx (hm_th 1) (hm1_abs.trans hη_3)
  dsimp only at hq2_ap hq1_ap
  set m₂ := tanhMargin θ₂ 0 - tanhMargin θ 0
  set m₁ := tanhMargin θ₁ 1 - tanhMargin θ 1
  set Q2 := tanhQ θ 0 * (1 - tanhQ θ 0) * m₂
  set Q1 := tanhQ θ 1 * (1 - tanhQ θ 1) * m₁
  have hm_sq : ∀ {m : ℝ}, |m| ≤ 3 * η → 5 * m ^ 2 ≤ 1 / 10 ^ 8 * η := fun {m} hm => by
    have hsq : m ^ 2 ≤ (3 * η) ^ 2 := by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hm 2
    have hnum : 5 * (3 * η) ^ 2 ≤ 1 / 10 ^ 8 * η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
    exact (mul_le_mul_of_nonneg_left hsq (by norm_num)).trans hnum
  have hq2_err : |(tanhQ θ₂ 0 - tanhQ θ 0) + Q2| ≤ 1 / 10 ^ 8 * η := hq2_ap.trans (hm_sq hm2_abs)
  have hq1_err : |(tanhQ θ₁ 1 - tanhQ θ 1) + Q1| ≤ 1 / 10 ^ 8 * η := hq1_ap.trans (hm_sq hm1_abs)
  have hDf20 : |tanhDf θ₂ 0 - tanhDf θ 0| ≤ 1 / 10 ^ 8 := tanh_Df_step_diff_le θ B₂ 0 hsub
  have hDf11 : |tanhDf θ₁ 1 - tanhDf θ 1| ≤ 1 / 10 ^ 8 := tanh_Df_step_diff_le θ B₁ 1 hsub
  have hDf2_bd : |tanhDf θ₂ 0| ≤ 17 / 1000 := by
    have h := abs_le.mp hDf20; rw [abs_le]; constructor <;> linarith only [h.1, h.2, hDf_lo, hDf_hi]
  have hDf1_bd : |tanhDf θ₁ 1| ≤ 17 / 1000 := by
    have h := abs_le.mp hDf11; rw [abs_le]; constructor <;> linarith only [h.1, h.2, hDf1_lo, hDf1_hi]
  have hDf21_diff : |tanhDf θ₂ 0 - tanhDf θ₁ 1| ≤ 3 / 10 ^ 8 := by
    have hsplit : tanhDf θ₂ 0 - tanhDf θ₁ 1 =
        (tanhDf θ₂ 0 - tanhDf θ 0) + (tanhDf θ 0 - tanhDf θ 1) - (tanhDf θ₁ 1 - tanhDf θ 1) := by ring
    rw [hsplit]
    exact ((abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add hDf20 hDf_th_diff)) hDf11)).trans
      (by norm_num)
  have he1 : |-tanhX 0 0 * ((tanhQ θ₂ 0 - tanhQ θ 0) + Q2) * tanhDf θ₂ 0| ≤ 1 / 10 ^ 9 * η := by
    rw [show -tanhX 0 0 * ((tanhQ θ₂ 0 - tanhQ θ 0) + Q2) * tanhDf θ₂ 0 =
      -(((tanhQ θ₂ 0 - tanhQ θ 0) + Q2) * (tanhX 0 0 * tanhDf θ₂ 0)) by ring, abs_neg]
    have hx0D : |tanhX 0 0 * tanhDf θ₂ 0| ≤ 1 / 50 := by
      dsimp [tanhX]; rw [one_mul]; exact hDf2_bd.trans (by norm_num)
    exact (witness_abs_mul_le hq2_err hx0D (by positivity)).trans
      (by rw [show 1 / 10 ^ 8 * η * (1 / 50) = (1 / 10 ^ 8 * (1 / 50)) * η by ring]
          exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have he2 : |tanhX 1 0 * ((tanhQ θ₁ 1 - tanhQ θ 1) + Q1) * tanhDf θ₁ 1| ≤ 1 / 10 ^ 9 * η := by
    rw [show tanhX 1 0 * ((tanhQ θ₁ 1 - tanhQ θ 1) + Q1) * tanhDf θ₁ 1 =
      ((tanhQ θ₁ 1 - tanhQ θ 1) + Q1) * (tanhX 1 0 * tanhDf θ₁ 1) by ring]
    have hx1D : |tanhX 1 0 * tanhDf θ₁ 1| ≤ 1 / 40 := by
      dsimp [tanhX]; rw [abs_mul, abs_of_pos (by norm_num)]
      exact (mul_le_mul_of_nonneg_left hDf1_bd (by norm_num : (0 : ℝ) ≤ 10001 / 10000)).trans (by norm_num)
    exact (witness_abs_mul_le hq1_err hx1D (by positivity)).trans
      (by rw [show 1 / 10 ^ 8 * η * (1 / 40) = (1 / 10 ^ 8 * (1 / 40)) * η by ring]
          exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have hq1 := hq_th_bd 1
  have hq1_p : (201 / 1000 : ℝ) ≤ tanhQ θ 1 * (1 - tanhQ θ 1) ∧
      tanhQ θ 1 * (1 - tanhQ θ 1) ≤ (206 / 1000 : ℝ) := by constructor <;> nlinarith only [hq1.1, hq1.2]
  have hQ_cancel : |Q2 * tanhDf θ₂ 0 - Q1 * tanhDf θ₁ 1| ≤ 25 / 10 ^ 9 * η := by
    have hq0 := hq_th_bd 0
    have hqq_diff : |tanhQ θ 0 * (1 - tanhQ θ 0) - tanhQ θ 1 * (1 - tanhQ θ 1)| ≤ 2 / 10 ^ 8 := by
      have hid : tanhQ θ 0 * (1 - tanhQ θ 0) - tanhQ θ 1 * (1 - tanhQ θ 1) =
          (1 - tanhQ θ 0 - tanhQ θ 1) * (tanhQ θ 0 - tanhQ θ 1) := by ring
      rw [hid, abs_mul]
      have h1m : |1 - tanhQ θ 0 - tanhQ θ 1| ≤ 1 := by rw [abs_le]; constructor <;> linarith only [hq0.1, hq0.2, hq1.1, hq1.2]
      exact (mul_le_mul h1m hq0_q1_diff (abs_nonneg _) (by norm_num)).trans (by norm_num)
    have hQ_diff : |Q2 - Q1| ≤ 7 / 10 ^ 7 * η := by
      have hid : Q2 - Q1 = (tanhQ θ 0 * (1 - tanhQ θ 0) - tanhQ θ 1 * (1 - tanhQ θ 1)) * m₂ +
          (tanhQ θ 1 * (1 - tanhQ θ 1)) * (m₂ - m₁) := by dsimp [Q2, Q1]; ring
      rw [hid]
      have hq1_a : |tanhQ θ 1 * (1 - tanhQ θ 1)| ≤ 206 / 1000 := by rw [abs_of_nonneg (by linarith only [hq1_p.1])]; exact hq1_p.2
      have ht1 := witness_abs_mul_le hqq_diff hm2_abs (by norm_num)
      have ht2 := witness_abs_mul_le hq1_a hm2_m1_bd (by norm_num)
      exact (abs_add_le _ _).trans ((add_le_add ht1 ht2).trans (by rw [show 2 / 10 ^ 8 * (3 * tanhSetting.opt.η) + 206 / 1000 * (3 / 10 ^ 6 * tanhSetting.opt.η) = (678 / 10 ^ 9) * η by dsimp only [η]; ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le))
    have hm1_165 : |m₁| ≤ 165 / 100 * η := abs_le.mpr
      ⟨le_trans (by rw [show -(165 / 100 * η) = -(165 / 100 : ℝ) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) hm1_lo, hm1_hi⟩
    have hQ1_abs : |Q1| ≤ 35 / 100 * η := by
      dsimp [Q1]; rw [abs_mul, abs_of_nonneg (by linarith only [hq1_p.1])]
      exact (mul_le_mul hq1_p.2 hm1_165 (abs_nonneg _) (by norm_num)).trans (by rw [show (206 / 1000 : ℝ) * (165 / 100 * η) = (3399 / 10000) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
    have hid : Q2 * tanhDf θ₂ 0 - Q1 * tanhDf θ₁ 1 = (Q2 - Q1) * tanhDf θ₂ 0 + Q1 * (tanhDf θ₂ 0 - tanhDf θ₁ 1) := by ring
    rw [hid]
    have ht1 := witness_abs_mul_le hQ_diff hDf2_bd (by positivity)
    have ht2 := witness_abs_mul_le hQ1_abs hDf21_diff (by positivity)
    exact (abs_add_le _ _).trans ((add_le_add ht1 ht2).trans (by rw [show 7 / 10 ^ 7 * η * (17 / 1000) + 35 / 100 * η * (3 / 10 ^ 8) = (224 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le))
  have hlead_bd : (420 / 10 ^ 9 : ℝ) * η ≤ (1 / 10000 : ℝ) * Q1 * (-tanhDf θ₁ 1) ∧
      (1 / 10000 : ℝ) * Q1 * (-tanhDf θ₁ 1) ≤ (550 / 10 ^ 9 : ℝ) * η := by
    have hQ1_lo : (280 / 1000 : ℝ) * η ≤ Q1 := by
      dsimp [Q1]
      have h := mul_le_mul hq1_p.1 hm1_lo (mul_nonneg (by norm_num) hη_pos.le) (by linarith only [hq1_p.1])
      exact le_trans (by rw [show (201 / 1000 : ℝ) * (140 / 100 * tanhSetting.opt.η) = (2814 / 10000) * η by dsimp only [η]; ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) h
    have hQ1_hi : Q1 ≤ (340 / 1000 : ℝ) * η := by
      dsimp [Q1]
      have h := mul_le_mul hq1_p.2 hm1_hi (le_trans (mul_nonneg (by norm_num) hη_pos.le) hm1_lo) (by norm_num)
      exact h.trans (by rw [show (206 / 1000 : ℝ) * (165 / 100 * tanhSetting.opt.η) = (3399 / 10000) * η by dsimp only [η]; ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
    have hD1n : (154 / 10000 : ℝ) ≤ -tanhDf θ₁ 1 ∧ -tanhDf θ₁ 1 ≤ (161 / 10000 : ℝ) := by
      have h := abs_le.mp hDf11; constructor <;> linarith only [h.1, h.2, hDf1_lo, hDf1_hi]
    have h1 := mul_le_mul (mul_le_mul_of_nonneg_left hQ1_lo (by norm_num : (0 : ℝ) ≤ 1 / 10000)) hD1n.1 (by norm_num) (mul_nonneg (by norm_num) (by linarith only [hQ1_lo, hη_pos]))
    have h2 := mul_le_mul (mul_le_mul_of_nonneg_left hQ1_hi (by norm_num : (0 : ℝ) ≤ 1 / 10000)) hD1n.2 (by linarith only [hD1n.1]) (by positivity)
    exact ⟨le_trans (by rw [show 1 / 10000 * (280 / 1000 * η) * (154 / 10000) = (4312 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) h1,
      h2.trans (by rw [show 1 / 10000 * (340 / 1000 * η) * (161 / 10000) = (5474 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)⟩
  have hx0_eq : tanhX 0 0 = 1 := rfl
  have hx1_eq : tanhX 1 0 = 10001 / 10000 := rfl
  have hsplit :
      -tanhX 0 0 * (tanhQ θ₂ 0 - tanhQ θ 0) * tanhDf θ₂ 0 +
        tanhX 1 0 * (tanhQ θ₁ 1 - tanhQ θ 1) * tanhDf θ₁ 1 =
      (1 / 10000 : ℝ) * Q1 * (-tanhDf θ₁ 1) +
        (-tanhX 0 0 * ((tanhQ θ₂ 0 - tanhQ θ 0) + Q2) * tanhDf θ₂ 0 +
         tanhX 1 0 * ((tanhQ θ₁ 1 - tanhQ θ 1) + Q1) * tanhDf θ₁ 1 +
         (Q2 * tanhDf θ₂ 0 - Q1 * tanhDf θ₁ 1)) := by
    rw [hx0_eq, hx1_eq]; ring
  rw [hsplit]
  have herr_sum :
      |-tanhX 0 0 * ((tanhQ θ₂ 0 - tanhQ θ 0) + Q2) * tanhDf θ₂ 0 +
        tanhX 1 0 * ((tanhQ θ₁ 1 - tanhQ θ 1) + Q1) * tanhDf θ₁ 1 +
        (Q2 * tanhDf θ₂ 0 - Q1 * tanhDf θ₁ 1)| ≤ 28 / 10 ^ 9 * η :=
    ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add he1 he2)) hQ_cancel)).trans
      (by rw [show 1 / 10 ^ 9 * η + 1 / 10 ^ 9 * η + 25 / 10 ^ 9 * η = (27 / 10 ^ 9) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have herr := abs_le.mp herr_sum
  exact ⟨le_trans (by rw [show 420 / 10 ^ 9 * η + -(28 / 10 ^ 9 * η) = (392 / 10 ^ 9) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) (add_le_add hlead_bd.1 herr.1),
    (add_le_add hlead_bd.2 herr.2).trans (by rw [show 550 / 10 ^ 9 * η + 28 / 10 ^ 9 * η = (578 / 10 ^ 9) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)⟩


end
end
end Paper.CoherentFitting
