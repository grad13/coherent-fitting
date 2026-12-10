module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.CommutatorStep
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.CommutatorDfTerm — `.tanh` `term_Df` Bounds

Proves `tanh_term_Df_bounds` using symbolic `(x₁ - x₀)` cancellation and 2nd-order Taylor
estimates for `1 - Real.tanh^2`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

set_option maxHeartbeats 800000 in
lemma tanh_term_Df_bounds
    (θ : VanillaParams tanhSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let θ₁ := vanillaCESGDStep tanhSetting B₁ θ
    let θ₂ := vanillaCESGDStep tanhSetting B₂ θ
    let η := tanhSetting.opt.η
    (280 / 10 ^ 9 : ℝ) * η ≤
      -tanhX 0 0 * tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0) +
      tanhX 1 0 * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) ∧
    -tanhX 0 0 * tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0) +
      tanhX 1 0 * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) ≤
      (460 / 10 ^ 9 : ℝ) * η := by
  intro θ₁ θ₂ η
  have hη_pos : 0 < η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  obtain ⟨_, hq_th_bd, _⟩ := tanh_comm_perp_q_th θ hsub
  obtain ⟨hs1, hst1, _, _, _, _, _, _⟩ := tanh_step_prox_bounds θ B₁ hsub
  obtain ⟨hs2, hst2, _, _, _, _, _, _⟩ := tanh_step_prox_bounds θ B₂ hsub
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) idx| ≤
      1 / 10 ^ 22 := tanhParam_coord_abs_le hsub
  have h100 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
  have h110 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
  have h101 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
  have h111 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at h100
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧ (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at h110
  change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
    (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at h101
  change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧ (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at h111
  have hd0 : (989 / 1000 : ℝ) ≤ tanhReadoutDiff θ 0 ∧ tanhReadoutDiff θ 0 ≤ (991 / 1000 : ℝ) := by
    dsimp [tanhReadoutDiff]; constructor <;> linarith only [h100.1, h100.2, h110.1, h110.2]
  have hd1 : (1009 / 1000 : ℝ) ≤ tanhReadoutDiff θ 1 ∧ tanhReadoutDiff θ 1 ≤ (1011 / 1000 : ℝ) := by
    dsimp [tanhReadoutDiff]; constructor <;> linarith only [h101.1, h101.2, h111.1, h111.2]
  have hq0 := hq_th_bd 0; have hq1 := hq_th_bd 1
  have hhref := tanh_href_bounds
  have hp1 := tanh_ball_bounds θ₁ (tanh_step_stays_in_larger_ball θ B₁ (hsub.trans (by norm_num)))
  have hp2 := tanh_ball_bounds θ₂ (tanh_step_stays_in_larger_ball θ B₂ (hsub.trans (by norm_num)))
  have hp0 := tanh_ball_bounds θ (hsub.trans (by norm_num))
  have hdecomp : ∀ (B : Fin 1 → Fin 2) (u : Fin 2),
      let ϑ := vanillaCESGDStep tanhSetting B θ
      tanhDf ϑ u - tanhDf θ u =
        ((tanhReadoutDiff ϑ 0 - tanhReadoutDiff θ 0) * tanhS0 ϑ 0 u -
          (tanhReadoutDiff ϑ 1 - tanhReadoutDiff θ 1) * tanhS0 ϑ 1 u) +
        (tanhReadoutDiff θ 0 * (tanhS0 ϑ 0 u - tanhS0 θ 0 u) -
          tanhReadoutDiff θ 1 * (tanhS0 ϑ 1 u - tanhS0 θ 1 u)) := fun B u => by
    dsimp [tanhDf]; ring
  have hds_sec : ∀ (ϑ : VanillaParams tanhSetting.model) (j u : Fin 2)
      (hz : |tanhZ0 ϑ j u - tanhZ0 θ j u| ≤ 4 * η),
      |(tanhS0 ϑ j u - tanhS0 θ j u) +
        2 * tanhH0 θ j u * tanhS0 θ j u * (tanhZ0 ϑ j u - tanhZ0 θ j u)| ≤ 96 * η ^ 2 := fun ϑ j u hz => by
    have hsq : (tanhZ0 ϑ j u - tanhZ0 θ j u) ^ 2 ≤ (4 * η) ^ 2 := by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hz 2
    exact (tanh_deriv_second_order (tanhZ0 θ j u) (tanhZ0 ϑ j u)).trans
      (by linarith only [hsq, show (4 * η) ^ 2 = 16 * η ^ 2 by ring])
  have hη_sq : 96 * η ^ 2 ≤ 1 / 10 ^ 8 * η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  have hlead_Df1 : (124 / 10000 : ℝ) * η ≤ tanhDf θ₁ 1 - tanhDf θ 1 ∧
      tanhDf θ₁ 1 - tanhDf θ 1 ≤ (136 / 10000 : ℝ) * η := by
    rw [hdecomp B₁ 1, (hst1 0 1).2.2, (hst1 1 1).2.2, hact.1]
    have hd_part : |(2 * η * tanhQ θ 0 * tanhH0 θ 0 0) * tanhS0 θ₁ 0 1 -
        (2 * η * tanhQ θ 0 * tanhH0 θ 1 0) * tanhS0 θ₁ 1 1| ≤ 1 / 10 ^ 4 * η := by
      have hh00 := abs_le.mp (hs1 0 0).2.2.2.1; have hh10 := abs_le.mp (hs1 1 0).2.2.2.1
      have hs01 := abs_le.mp (hs1 0 1).2.2.2.2.1; have hs11 := abs_le.mp (hs1 1 1).2.2.2.2.1
      have hh_d : |tanhH0 θ 0 0 - tanhH0 θ 1 0| ≤ 2 / 10 ^ 5 := by rw [abs_le]; constructor <;> linarith only [hh00.1, hh00.2, hh10.1, hh10.2]
      have hs_d : |tanhS0 θ₁ 0 1 - tanhS0 θ₁ 1 1| ≤ 4 / 10 ^ 5 := by rw [abs_le]; constructor <;> linarith only [hs01.1, hs01.2, hs11.1, hs11.2]
      have hH_le : |tanhH0 θ 1 0| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp0.hh0_bd 1 0).1], (hp0.hh0_bd 1 0).2⟩
      have hS_le : |tanhS0 θ₁ 0 1| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp1.hs0_bd 0 1).1], (hp1.hs0_bd 0 1).2⟩
      have hq0a : |2 * tanhQ θ 0| ≤ 1 := by rw [abs_le]; constructor <;> linarith only [hq0.1, hq0.2]
      have hrew : (2 * η * tanhQ θ 0 * tanhH0 θ 0 0) * tanhS0 θ₁ 0 1 -
          (2 * η * tanhQ θ 0 * tanhH0 θ 1 0) * tanhS0 θ₁ 1 1 =
        η * (2 * tanhQ θ 0 * ((tanhH0 θ 0 0 - tanhH0 θ 1 0) * tanhS0 θ₁ 0 1 +
          tanhH0 θ 1 0 * (tanhS0 θ₁ 0 1 - tanhS0 θ₁ 1 1))) := by ring
      rw [hrew, abs_mul, abs_of_pos hη_pos]
      have hsum : |(tanhH0 θ 0 0 - tanhH0 θ 1 0) * tanhS0 θ₁ 0 1 +
          tanhH0 θ 1 0 * (tanhS0 θ₁ 0 1 - tanhS0 θ₁ 1 1)| ≤ 6 / 10 ^ 5 :=
        (abs_add_le _ _).trans ((add_le_add
          (witness_abs_mul_le hh_d hS_le (by norm_num))
          (witness_abs_mul_le hH_le hs_d (by norm_num))).trans (by norm_num))
      exact (mul_le_mul_of_nonneg_left ((witness_abs_mul_le hq0a hsum (by norm_num)).trans
        (by norm_num)) hη_pos.le).trans_eq (mul_comm _ _)
    have hs100 := abs_le.mp (hs1 0 0).2.2.2.2.2; have hs110 := abs_le.mp (hs1 1 0).2.2.2.2.2
    have hs101 := abs_le.mp (hs1 0 1).2.2.2.2.2; have hs111 := abs_le.mp (hs1 1 1).2.2.2.2.2
    have hh01 := abs_le.mp (hs1 0 1).2.2.2.1; have hh11 := abs_le.mp (hs1 1 1).2.2.2.1
    have hxx : tanhX 0 0 * tanhX 1 0 + 1 = 20001 / 10000 := by dsimp [tanhX]; norm_num
    have hz0_eq : tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1 =
        η * tanhQ θ 0 * tanhReadoutDiff θ 0 * tanhS0 θ 0 0 * (20001 / 10000) := by
      rw [(hst1 0 1).1, hact.1, hxx]
    have hz1_eq : tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1 =
        η * tanhQ θ 0 * tanhReadoutDiff θ 1 * tanhS0 θ 1 0 * (20001 / 10000) := by
      rw [(hst1 1 1).1, hact.1, hxx]
    have hH01 : (46210 / 100000 : ℝ) ≤ tanhH0 θ 0 1 ∧ tanhH0 θ 0 1 ≤ 46213 / 100000 :=
      ⟨by linarith only [hhref.1, hh01.1], by linarith only [hhref.2.1, hh01.2]⟩
    have hH11 : (46210 / 100000 : ℝ) ≤ tanhH0 θ 1 1 ∧ tanhH0 θ 1 1 ≤ 46213 / 100000 :=
      ⟨by linarith only [hhref.1, hh11.1], by linarith only [hhref.2.1, hh11.2]⟩
    have hS01 : (78642 / 100000 : ℝ) ≤ tanhS0 θ 0 1 ∧ tanhS0 θ 0 1 ≤ 78647 / 100000 :=
      ⟨by linarith only [hhref.2.2.1, hs101.1], by linarith only [hhref.2.2.2, hs101.2]⟩
    have hS11 : (78642 / 100000 : ℝ) ≤ tanhS0 θ 1 1 ∧ tanhS0 θ 1 1 ≤ 78647 / 100000 :=
      ⟨by linarith only [hhref.2.2.1, hs111.1], by linarith only [hhref.2.2.2, hs111.2]⟩
    have hS00 : (78642 / 100000 : ℝ) ≤ tanhS0 θ 0 0 ∧ tanhS0 θ 0 0 ≤ 78647 / 100000 :=
      ⟨by linarith only [hhref.2.2.1, hs100.1], by linarith only [hhref.2.2.2, hs100.2]⟩
    have hS10 : (78642 / 100000 : ℝ) ≤ tanhS0 θ 1 0 ∧ tanhS0 θ 1 0 ≤ 78647 / 100000 :=
      ⟨by linarith only [hhref.2.2.1, hs110.1], by linarith only [hhref.2.2.2, hs110.2]⟩
    set P0 := tanhH0 θ 0 1 * tanhS0 θ 0 1 * tanhS0 θ 0 0
    set P1 := tanhH0 θ 1 1 * tanhS0 θ 1 1 * tanhS0 θ 1 0
    have hP0_bd : (46210 / 100000 : ℝ) * (78642 / 100000) ^ 2 ≤ P0 ∧ P0 ≤ (46213 / 100000) * (78647 / 100000) ^ 2 := by
      have hm1 := mul_le_mul hH01.1 hS01.1 (by norm_num) (by linarith only [hH01.1])
      have hm2 := mul_le_mul hH01.2 hS01.2 (by linarith only [hS01.1]) (by norm_num)
      have hm3 := mul_le_mul hm1 hS00.1 (by norm_num) (by linarith only [hm1])
      have hm4 := mul_le_mul hm2 hS00.2 (by linarith only [hS00.1]) (by positivity)
      dsimp [P0]; exact ⟨by linarith only [hm3], by linarith only [hm4]⟩
    have hP1_bd : (46210 / 100000 : ℝ) * (78642 / 100000) ^ 2 ≤ P1 ∧ P1 ≤ (46213 / 100000) * (78647 / 100000) ^ 2 := by
      have hm1 := mul_le_mul hH11.1 hS11.1 (by norm_num) (by linarith only [hH11.1])
      have hm2 := mul_le_mul hH11.2 hS11.2 (by linarith only [hS11.1]) (by norm_num)
      have hm3 := mul_le_mul hm1 hS10.1 (by norm_num) (by linarith only [hm1])
      have hm4 := mul_le_mul hm2 hS10.2 (by linarith only [hS10.1]) (by positivity)
      dsimp [P1]; exact ⟨by linarith only [hm3], by linarith only [hm4]⟩
    norm_num at hP0_bd hP1_bd
    have hP_diff : |P1 - P0| ≤ 1 / 10000 := by
      rw [abs_le]; constructor <;> linarith only [hP0_bd.1, hP0_bd.2, hP1_bd.1, hP1_bd.2]
    have hd_sq_diff : (399 / 10000 : ℝ) ≤ tanhReadoutDiff θ 1 ^ 2 - tanhReadoutDiff θ 0 ^ 2 ∧
        tanhReadoutDiff θ 1 ^ 2 - tanhReadoutDiff θ 0 ^ 2 ≤ (401 / 10000 : ℝ) := by
      have h0 := abs_le.mp (show |tanhReadoutDiff θ 0 - 99 / 100| ≤ 1 / 10 ^ 16 by
        dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith only [h100.1, h100.2, h110.1, h110.2])
      have h1 := abs_le.mp (show |tanhReadoutDiff θ 1 - 101 / 100| ≤ 1 / 10 ^ 16 by
        dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith only [h101.1, h101.2, h111.1, h111.2])
      constructor <;> nlinarith only [h0.1, h0.2, h1.1, h1.2]
    have hd0_sq_le : tanhReadoutDiff θ 0 ^ 2 ≤ 1 := by nlinarith only [hd0.1, hd0.2]
    have hlead_diff :
        2 * tanhReadoutDiff θ 1 * tanhH0 θ 1 1 * tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1) -
          2 * tanhReadoutDiff θ 0 * tanhH0 θ 0 1 * tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1) =
        2 * (20001 / 10000) * η * tanhQ θ 0 *
          ((tanhReadoutDiff θ 1 ^ 2 - tanhReadoutDiff θ 0 ^ 2) * P1 + tanhReadoutDiff θ 0 ^ 2 * (P1 - P0)) := by
      rw [hz0_eq, hz1_eq]; dsimp [P0, P1]; ring
    have hT_bd : (126 / 10000 : ℝ) * η ≤ 2 * (20001 / 10000) * η * tanhQ θ 0 *
          ((tanhReadoutDiff θ 1 ^ 2 - tanhReadoutDiff θ 0 ^ 2) * P1 + tanhReadoutDiff θ 0 ^ 2 * (P1 - P0)) ∧
        2 * (20001 / 10000) * η * tanhQ θ 0 *
          ((tanhReadoutDiff θ 1 ^ 2 - tanhReadoutDiff θ 0 ^ 2) * P1 + tanhReadoutDiff θ 0 ^ 2 * (P1 - P0)) ≤ (134 / 10000 : ℝ) * η := by
      have hdm_lo : (113 / 10000 : ℝ) ≤ (tanhReadoutDiff θ 1 ^ 2 - tanhReadoutDiff θ 0 ^ 2) * P1 + tanhReadoutDiff θ 0 ^ 2 * (P1 - P0) := by
        have hp1 := mul_le_mul hd_sq_diff.1 hP1_bd.1 (by norm_num) (by linarith only [hd_sq_diff.1])
        have hp2 : -(1 / 10000 : ℝ) ≤ tanhReadoutDiff θ 0 ^ 2 * (P1 - P0) := by
          nlinarith only [sq_nonneg (tanhReadoutDiff θ 0), hd0_sq_le, (abs_le.mp hP_diff).1]
        linarith only [hp1, hp2]
      have hdm_hi : (tanhReadoutDiff θ 1 ^ 2 - tanhReadoutDiff θ 0 ^ 2) * P1 + tanhReadoutDiff θ 0 ^ 2 * (P1 - P0) ≤ (1157 / 100000 : ℝ) := by
        have hp1 := mul_le_mul hd_sq_diff.2 hP1_bd.2 (by linarith only [hP1_bd.1]) (by norm_num)
        have hp2 : tanhReadoutDiff θ 0 ^ 2 * (P1 - P0) ≤ 1 / 10000 := by
          nlinarith only [sq_nonneg (tanhReadoutDiff θ 0), hd0_sq_le, (abs_le.mp hP_diff).2]
        linarith only [hp1, hp2]
      have hq_lo : 2 * (20001 / 10000) * η * (280 / 1000) ≤ 2 * (20001 / 10000) * η * tanhQ θ 0 :=
        mul_le_mul_of_nonneg_left hq0.1 (by positivity)
      have hq_hi : 2 * (20001 / 10000) * η * tanhQ θ 0 ≤ 2 * (20001 / 10000) * η * (289 / 1000) :=
        mul_le_mul_of_nonneg_left hq0.2 (by positivity)
      have hmul1 := mul_le_mul hq_lo hdm_lo (by norm_num) (mul_nonneg (by positivity) (by linarith only [hq0.1]))
      have hmul2 := mul_le_mul hq_hi hdm_hi (by linarith only [hdm_lo]) (by positivity)
      exact ⟨le_trans (by rw [show 2 * (20001 / 10000) * η * (280 / 1000) * (113 / 10000) = (2 * (20001 / 10000) * (280 / 1000) * (113 / 10000)) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) hmul1,
        hmul2.trans (by rw [show 2 * (20001 / 10000) * η * (289 / 1000) * (1157 / 100000) = (2 * (20001 / 10000) * (289 / 1000) * (1157 / 100000)) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)⟩
    have hd_part' := abs_le.mp hd_part
    have herr_s0 : |tanhReadoutDiff θ 0 * ((tanhS0 θ₁ 0 1 - tanhS0 θ 0 1) +
        2 * tanhH0 θ 0 1 * tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1))| ≤ 2 / 10 ^ 8 * η := by
      have ha : |tanhReadoutDiff θ 0| ≤ 2 := by rw [abs_le]; constructor <;> linarith only [hd0.1, hd0.2]
      exact (witness_abs_mul_le ha ((hds_sec θ₁ 0 1 (hst1 0 1).2.1).trans hη_sq) (by norm_num)).trans_eq (by ring)
    have herr_s1 : |tanhReadoutDiff θ 1 * ((tanhS0 θ₁ 1 1 - tanhS0 θ 1 1) +
        2 * tanhH0 θ 1 1 * tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1))| ≤ 2 / 10 ^ 8 * η := by
      have ha : |tanhReadoutDiff θ 1| ≤ 2 := by rw [abs_le]; constructor <;> linarith only [hd1.1, hd1.2]
      exact (witness_abs_mul_le ha ((hds_sec θ₁ 1 1 (hst1 1 1).2.1).trans hη_sq) (by norm_num)).trans_eq (by ring)
    have hid_full :
        tanhReadoutDiff θ 0 * (tanhS0 θ₁ 0 1 - tanhS0 θ 0 1) -
          tanhReadoutDiff θ 1 * (tanhS0 θ₁ 1 1 - tanhS0 θ 1 1) =
        (2 * tanhReadoutDiff θ 1 * tanhH0 θ 1 1 * tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1) -
          2 * tanhReadoutDiff θ 0 * tanhH0 θ 0 1 * tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1)) +
        tanhReadoutDiff θ 0 * ((tanhS0 θ₁ 0 1 - tanhS0 θ 0 1) +
          2 * tanhH0 θ 0 1 * tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1)) -
        tanhReadoutDiff θ 1 * ((tanhS0 θ₁ 1 1 - tanhS0 θ 1 1) +
          2 * tanhH0 θ 1 1 * tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1)) := by ring
    rw [hid_full, hlead_diff]
    have hes0 := abs_le.mp herr_s0; have hes1 := abs_le.mp herr_s1
    have hlo : (124 / 10000 : ℝ) * η ≤ 126 / 10000 * η + -(1 / 10 ^ 4 * η) + -(2 / 10 ^ 8 * η) - 2 / 10 ^ 8 * η := by
      rw [show (126 / 10000 : ℝ) * η + -(1 / 10 ^ 4 * η) + -(2 / 10 ^ 8 * η) - 2 / 10 ^ 8 * η = (1249996 / 10 ^ 8) * η by ring]
      exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le
    have hhi : (134 / 10000 : ℝ) * η + 1 / 10 ^ 4 * η + 2 / 10 ^ 8 * η - -(2 / 10 ^ 8 * η) ≤ (136 / 10000 : ℝ) * η := by
      rw [show (134 / 10000 : ℝ) * η + 1 / 10 ^ 4 * η + 2 / 10 ^ 8 * η - -(2 / 10 ^ 8 * η) = (1350004 / 10 ^ 8) * η by ring]
      exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le
    exact ⟨hlo.trans ((sub_le_sub (add_le_add (add_le_add hT_bd.1 hd_part'.1) hes0.1) hes1.2).trans_eq (by dsimp only [η, θ₁]; ring)),
      ((sub_le_sub (add_le_add (add_le_add hT_bd.2 hd_part'.2) hes0.2) hes1.1).trans_eq' (by dsimp only [η, θ₁]; ring)).trans hhi⟩
  have hqDf_cancel :
      |tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) - tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0)| ≤
        6 / 10 ^ 8 * η := by
    have hz_x01 : ∀ j : Fin 2, |tanhZ0 θ j 1 - tanhZ0 θ j 0| ≤ 1 / 10 ^ 9 := fun j => by
      have hw0 := abs_le.mp (hcoord ⟨0, Sum.inl (0, 0)⟩)
      have hw1 := abs_le.mp (hcoord ⟨0, Sum.inl (1, 0)⟩)
      change -(1 / 10 ^ 22) ≤ (θ 0).W 0 0 - 3 / 10 ^ 27 ∧ (θ 0).W 0 0 - 3 / 10 ^ 27 ≤ 1 / 10 ^ 22 at hw0
      change -(1 / 10 ^ 22) ≤ (θ 0).W 1 0 - 1 / 10 ^ 27 ∧ (θ 0).W 1 0 - 1 / 10 ^ 27 ≤ 1 / 10 ^ 22 at hw1
      fin_cases j <;> dsimp [tanhZ0, tanhX] <;> rw [abs_le] <;> constructor <;> linarith only [hw0.1, hw0.2, hw1.1, hw1.2]
    have hh_x01 : ∀ j : Fin 2, |tanhH0 θ j 1 - tanhH0 θ j 0| ≤ 1 / 10 ^ 9 := fun j =>
      (vanillaActivation_eval_one_lipschitz .tanh _ _).trans (hz_x01 j)
    have hs_12 : ∀ j : Fin 2, |tanhS0 θ₁ j 1 - tanhS0 θ₂ j 0| ≤ 1 / 10 ^ 8 := fun j => by
      refine (tanh_deriv_lipschitz _ _).trans ?_
      have h1 : |tanhZ0 θ₁ j 1 - tanhZ0 θ j 1| ≤ 4 * η := (hst1 j 1).2.1
      have h2 : |tanhZ0 θ₂ j 0 - tanhZ0 θ j 0| ≤ 4 * η := (hst2 j 0).2.1
      have hη8 : 4 * η ≤ 1 / 10 ^ 9 := by dsimp [η, tanhSetting, tanhOpt]; norm_num
      have hrew : tanhZ0 θ₁ j 1 - tanhZ0 θ₂ j 0 =
          (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1) + (tanhZ0 θ j 1 - tanhZ0 θ j 0) - (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0) := by ring
      rw [hrew]
      have := (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add h1 (hz_x01 j))) h2)
      linarith only [this, h1, h2, hη8]
    have hq_prod_a : |2 * (tanhQ θ 0 * tanhQ θ 1)| ≤ 1 / 4 := by
      have hpos : 0 ≤ 2 * (tanhQ θ 0 * tanhQ θ 1) := by nlinarith only [hq0.1, hq1.1]
      rw [abs_of_nonneg hpos]; nlinarith only [hq0.1, hq0.2, hq1.1, hq1.2]
    have hd_j_cancel : ∀ j : Fin 2,
        |tanhQ θ 1 * ((tanhReadoutDiff θ₁ j - tanhReadoutDiff θ j) * tanhS0 θ₁ j 1) -
          tanhQ θ 0 * ((tanhReadoutDiff θ₂ j - tanhReadoutDiff θ j) * tanhS0 θ₂ j 0)| ≤
          1 / 10 ^ 8 * η := fun j => by
      rw [(hst1 j 1).2.2, (hst2 j 0).2.2, hact.1, hact.2]
      have hrew :
          tanhQ θ 1 * (2 * η * tanhQ θ 0 * tanhH0 θ j 0 * tanhS0 θ₁ j 1) -
            tanhQ θ 0 * (2 * η * tanhQ θ 1 * tanhH0 θ j 1 * tanhS0 θ₂ j 0) =
          η * (2 * (tanhQ θ 0 * tanhQ θ 1) * ((tanhH0 θ j 0 - tanhH0 θ j 1) * tanhS0 θ₁ j 1 +
            tanhH0 θ j 1 * (tanhS0 θ₁ j 1 - tanhS0 θ₂ j 0))) := by ring
      rw [hrew, abs_mul, abs_of_pos hη_pos]
      have hH_le : |tanhH0 θ j 1| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp0.hh0_bd j 1).1], (hp0.hh0_bd j 1).2⟩
      have hS_le : |tanhS0 θ₁ j 1| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp1.hs0_bd j 1).1], (hp1.hs0_bd j 1).2⟩
      have hh01 := hh_x01 j; rw [abs_sub_comm] at hh01
      have hsum : |(tanhH0 θ j 0 - tanhH0 θ j 1) * tanhS0 θ₁ j 1 +
          tanhH0 θ j 1 * (tanhS0 θ₁ j 1 - tanhS0 θ₂ j 0)| ≤ 2 / 10 ^ 8 :=
        (abs_add_le _ _).trans ((add_le_add
          (witness_abs_mul_le hh01 hS_le (by norm_num))
          (witness_abs_mul_le hH_le (hs_12 j) (by norm_num))).trans (by norm_num))
      exact (mul_le_mul_of_nonneg_left ((witness_abs_mul_le hq_prod_a hsum (by norm_num)).trans
        (by norm_num)) hη_pos.le).trans_eq (mul_comm _ _)
    have hs_j_cancel : ∀ j : Fin 2,
        |tanhQ θ 1 * (tanhReadoutDiff θ j * (tanhS0 θ₁ j 1 - tanhS0 θ j 1)) -
          tanhQ θ 0 * (tanhReadoutDiff θ j * (tanhS0 θ₂ j 0 - tanhS0 θ j 0))| ≤
          1 / 10 ^ 8 * η := fun j => by
      have hd_a : |tanhReadoutDiff θ j| ≤ 11 / 10 := by
        rcases witness_fin2_cases j with rfl | rfl <;> rw [abs_le] <;> constructor <;>
          linarith only [hd0.1, hd0.2, hd1.1, hd1.2]
      have hq1_a : |tanhQ θ 1| ≤ 3 / 10 := by rw [abs_le]; constructor <;> linarith only [hq1.1, hq1.2]
      have hq0_a : |tanhQ θ 0| ≤ 3 / 10 := by rw [abs_le]; constructor <;> linarith only [hq0.1, hq0.2]
      have hxx : tanhX 0 0 * tanhX 1 0 + 1 = tanhX 1 0 * tanhX 0 0 + 1 := by ring
      have hxx_a : |tanhX 0 0 * tanhX 1 0 + 1| ≤ 3 := by dsimp [tanhX]; rw [abs_le]; norm_num
      have hS1_a : |tanhS0 θ j 1| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp0.hs0_bd j 1).1], (hp0.hs0_bd j 1).2⟩
      have hS0_a : |tanhS0 θ j 0| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp0.hs0_bd j 0).1], (hp0.hs0_bd j 0).2⟩
      have hqd_a1 : |tanhQ θ 1 * tanhReadoutDiff θ j| ≤ 33 / 100 :=
        (witness_abs_mul_le hq1_a hd_a (by norm_num)).trans (by norm_num)
      have hqd_a0 : |tanhQ θ 0 * tanhReadoutDiff θ j| ≤ 33 / 100 :=
        (witness_abs_mul_le hq0_a hd_a (by norm_num)).trans (by norm_num)
      have he1 : |tanhQ θ 1 * (tanhReadoutDiff θ j *
          ((tanhS0 θ₁ j 1 - tanhS0 θ j 1) +
            2 * tanhH0 θ j 1 * tanhS0 θ j 1 * (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1)))| ≤ 34 / 10 ^ 10 * η := by
        rw [← mul_assoc]
        exact (witness_abs_mul_le hqd_a1 ((hds_sec θ₁ j 1 (hst1 j 1).2.1).trans hη_sq) (by norm_num)).trans
          (by rw [show 33 / 100 * (1 / 10 ^ 8 * η) = (33 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
      have he2 : |tanhQ θ 0 * (tanhReadoutDiff θ j *
          ((tanhS0 θ₂ j 0 - tanhS0 θ j 0) +
            2 * tanhH0 θ j 0 * tanhS0 θ j 0 * (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0)))| ≤ 34 / 10 ^ 10 * η := by
        rw [← mul_assoc]
        exact (witness_abs_mul_le hqd_a0 ((hds_sec θ₂ j 0 (hst2 j 0).2.1).trans hη_sq) (by norm_num)).trans
          (by rw [show 33 / 100 * (1 / 10 ^ 8 * η) = (33 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
      have hmain :
          |tanhQ θ 1 * (tanhReadoutDiff θ j * (-2 * tanhH0 θ j 1 * tanhS0 θ j 1 * (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1))) -
            tanhQ θ 0 * (tanhReadoutDiff θ j * (-2 * tanhH0 θ j 0 * tanhS0 θ j 0 * (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0)))| ≤
            3 / 10 ^ 9 * η := by
        rw [(hst1 j 1).1, (hst2 j 0).1, hact.1, hact.2, hxx]
        have hrew :
            tanhQ θ 1 * (tanhReadoutDiff θ j * (-2 * tanhH0 θ j 1 * tanhS0 θ j 1 *
                (η * tanhQ θ 0 * tanhReadoutDiff θ j * tanhS0 θ j 0 * (tanhX 1 0 * tanhX 0 0 + 1)))) -
              tanhQ θ 0 * (tanhReadoutDiff θ j * (-2 * tanhH0 θ j 0 * tanhS0 θ j 0 *
                (η * tanhQ θ 1 * tanhReadoutDiff θ j * tanhS0 θ j 1 * (tanhX 1 0 * tanhX 0 0 + 1)))) =
            η * ((-(2 * (tanhQ θ 0 * tanhQ θ 1)) * tanhReadoutDiff θ j ^ 2 *
              (tanhX 0 0 * tanhX 1 0 + 1) * tanhS0 θ j 0 * tanhS0 θ j 1) *
              (tanhH0 θ j 1 - tanhH0 θ j 0)) := by ring
        rw [hrew, abs_mul, abs_of_pos hη_pos]
        have hd_sq : |tanhReadoutDiff θ j ^ 2| ≤ 2 := by
          rw [sq]; exact (witness_abs_mul_le hd_a hd_a (by norm_num)).trans (by norm_num)
        have hcoef : |-(2 * (tanhQ θ 0 * tanhQ θ 1)) * tanhReadoutDiff θ j ^ 2 *
            (tanhX 0 0 * tanhX 1 0 + 1) * tanhS0 θ j 0 * tanhS0 θ j 1| ≤ 3 := by
          have ha1 : |-(2 * (tanhQ θ 0 * tanhQ θ 1))| ≤ 1 / 4 := by rwa [abs_neg]
          have ha2 := witness_abs_mul_le ha1 hd_sq (by norm_num)
          have ha3 := witness_abs_mul_le ha2 hxx_a (by norm_num)
          have ha4 := witness_abs_mul_le ha3 hS0_a (by norm_num)
          exact (witness_abs_mul_le ha4 hS1_a (by norm_num)).trans (by norm_num)
        exact (mul_le_mul_of_nonneg_left
          ((witness_abs_mul_le hcoef (hh_x01 j) (by norm_num)).trans (by norm_num))
          hη_pos.le).trans_eq (mul_comm _ _)
      have hsplit :
          tanhQ θ 1 * (tanhReadoutDiff θ j * (tanhS0 θ₁ j 1 - tanhS0 θ j 1)) -
            tanhQ θ 0 * (tanhReadoutDiff θ j * (tanhS0 θ₂ j 0 - tanhS0 θ j 0)) =
          tanhQ θ 1 * (tanhReadoutDiff θ j * ((tanhS0 θ₁ j 1 - tanhS0 θ j 1) +
            2 * tanhH0 θ j 1 * tanhS0 θ j 1 * (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1))) -
          tanhQ θ 0 * (tanhReadoutDiff θ j * ((tanhS0 θ₂ j 0 - tanhS0 θ j 0) +
            2 * tanhH0 θ j 0 * tanhS0 θ j 0 * (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0))) +
          (tanhQ θ 1 * (tanhReadoutDiff θ j * (-2 * tanhH0 θ j 1 * tanhS0 θ j 1 * (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1))) -
            tanhQ θ 0 * (tanhReadoutDiff θ j * (-2 * tanhH0 θ j 0 * tanhS0 θ j 0 * (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0)))) := by
        ring
      rw [hsplit]
      exact ((abs_add_le _ _).trans (add_le_add ((abs_sub _ _).trans (add_le_add he1 he2)) hmain)).trans
        (by rw [show 34 / 10 ^ 10 * η + 34 / 10 ^ 10 * η + 3 / 10 ^ 9 * η = (98 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
    rw [hdecomp B₁ 1, hdecomp B₂ 0]
    have hsplit :
        tanhQ θ 1 *
            (((tanhReadoutDiff θ₁ 0 - tanhReadoutDiff θ 0) * tanhS0 θ₁ 0 1 -
                (tanhReadoutDiff θ₁ 1 - tanhReadoutDiff θ 1) * tanhS0 θ₁ 1 1) +
              (tanhReadoutDiff θ 0 * (tanhS0 θ₁ 0 1 - tanhS0 θ 0 1) -
                tanhReadoutDiff θ 1 * (tanhS0 θ₁ 1 1 - tanhS0 θ 1 1))) -
          tanhQ θ 0 *
            (((tanhReadoutDiff θ₂ 0 - tanhReadoutDiff θ 0) * tanhS0 θ₂ 0 0 -
                (tanhReadoutDiff θ₂ 1 - tanhReadoutDiff θ 1) * tanhS0 θ₂ 1 0) +
              (tanhReadoutDiff θ 0 * (tanhS0 θ₂ 0 0 - tanhS0 θ 0 0) -
                tanhReadoutDiff θ 1 * (tanhS0 θ₂ 1 0 - tanhS0 θ 1 0))) =
        (tanhQ θ 1 * ((tanhReadoutDiff θ₁ 0 - tanhReadoutDiff θ 0) * tanhS0 θ₁ 0 1) -
          tanhQ θ 0 * ((tanhReadoutDiff θ₂ 0 - tanhReadoutDiff θ 0) * tanhS0 θ₂ 0 0)) -
        (tanhQ θ 1 * ((tanhReadoutDiff θ₁ 1 - tanhReadoutDiff θ 1) * tanhS0 θ₁ 1 1) -
          tanhQ θ 0 * ((tanhReadoutDiff θ₂ 1 - tanhReadoutDiff θ 1) * tanhS0 θ₂ 1 0)) +
        (tanhQ θ 1 * (tanhReadoutDiff θ 0 * (tanhS0 θ₁ 0 1 - tanhS0 θ 0 1)) -
          tanhQ θ 0 * (tanhReadoutDiff θ 0 * (tanhS0 θ₂ 0 0 - tanhS0 θ 0 0))) -
        (tanhQ θ 1 * (tanhReadoutDiff θ 1 * (tanhS0 θ₁ 1 1 - tanhS0 θ 1 1)) -
          tanhQ θ 0 * (tanhReadoutDiff θ 1 * (tanhS0 θ₂ 1 0 - tanhS0 θ 1 0))) := by ring
    rw [hsplit]
    exact ((abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add
      ((abs_sub _ _).trans (add_le_add (hd_j_cancel 0) (hd_j_cancel 1))) (hs_j_cancel 0)))
      (hs_j_cancel 1))).trans (by rw [show 1 / 10 ^ 8 * η + 1 / 10 ^ 8 * η + 1 / 10 ^ 8 * η + 1 / 10 ^ 8 * η = (4 / 10 ^ 8) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have hx0_eq : tanhX 0 0 = 1 := rfl
  have hx1_eq : tanhX 1 0 = 10001 / 10000 := rfl
  have hsplit :
      -tanhX 0 0 * tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0) +
        tanhX 1 0 * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) =
      (1 / 10000 : ℝ) * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) +
        (tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) - tanhQ θ 0 * (tanhDf θ₂ 0 - tanhDf θ 0)) := by
    rw [hx0_eq, hx1_eq]; ring
  rw [hsplit]
  have hqDf_c := abs_le.mp hqDf_cancel
  have hlead_lo : (345 / 10 ^ 9 : ℝ) * η ≤ (1 / 10000 : ℝ) * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) := by
    have h1 := mul_le_mul (mul_le_mul_of_nonneg_left hq1.1 (by norm_num : (0 : ℝ) ≤ 1 / 10000)) hlead_Df1.1 (by positivity) (mul_nonneg (by norm_num) (by linarith only [hq1.1]))
    exact le_trans (by rw [show 1 / 10000 * (280 / 1000) * (124 / 10000 * η) = (3472 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) h1
  have hlead_hi : (1 / 10000 : ℝ) * tanhQ θ 1 * (tanhDf θ₁ 1 - tanhDf θ 1) ≤ (400 / 10 ^ 9 : ℝ) * η := by
    have h1 := mul_le_mul (mul_le_mul_of_nonneg_left hq1.2 (by norm_num : (0 : ℝ) ≤ 1 / 10000)) hlead_Df1.2 (le_trans (mul_nonneg (by norm_num) hη_pos.le) hlead_Df1.1) (by norm_num)
    exact h1.trans (by rw [show 1 / 10000 * (289 / 1000) * (136 / 10000 * η) = (39304 / 10 ^ 11) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  exact ⟨le_trans (by rw [show (345 / 10 ^ 9 : ℝ) * η + -(6 / 10 ^ 8 * η) = (285 / 10 ^ 9) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) (add_le_add hlead_lo hqDf_c.1),
    (add_le_add hlead_hi hqDf_c.2).trans_eq (by ring)⟩

end
end
end Paper.CoherentFitting
