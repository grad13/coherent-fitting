module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.CommutatorSetup
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.CommutatorStep — `.tanh` Single-Step Margin & Proximal Bounds

Proves `tanh_step_prox_bounds` and `tanh_margin_step_diff_bounds` using 2nd-order `Real.tanh`
Taylor estimates and symbolic `(x₁ - x₀)` cancellation.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

noncomputable def tanhDf (θ : VanillaParams tanhSetting.model) (u : Fin 2) : ℝ :=
  tanhReadoutDiff θ 0 * tanhS0 θ 0 u - tanhReadoutDiff θ 1 * tanhS0 θ 1 u

lemma tanh_step_prox_bounds
    (θ : VanillaParams tanhSetting.model)
    (B : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22) :
    let ϑ := vanillaCESGDStep tanhSetting B θ
    let η := tanhSetting.opt.η
    (∀ j u : Fin 2, |tanhZ0 ϑ j u - 1 / 2| ≤ 1 / 10 ^ 5 ∧ |tanhZ0 θ j u - 1 / 2| ≤ 1 / 10 ^ 5 ∧
      |tanhH0 ϑ j u - tanhHref| ≤ 1 / 10 ^ 5 ∧ |tanhH0 θ j u - tanhHref| ≤ 1 / 10 ^ 5 ∧
      |tanhS0 ϑ j u - tanhSref| ≤ 2 / 10 ^ 5 ∧ |tanhS0 θ j u - tanhSref| ≤ 2 / 10 ^ 5) ∧
    (∀ j u : Fin 2,
      tanhZ0 ϑ j u - tanhZ0 θ j u =
        η * tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) * (tanhX (B 0) 0 * tanhX u 0 + 1) ∧
      |tanhZ0 ϑ j u - tanhZ0 θ j u| ≤ 4 * η ∧
      tanhReadoutDiff ϑ j - tanhReadoutDiff θ j = 2 * η * tanhQ θ (B 0) * tanhH0 θ j (B 0)) ∧
    |tanhDf θ 0 - tanhDf θ 1| ≤ 1 / 10 ^ 8 ∧
    |tanhDf ϑ 0 - tanhDf ϑ 1| ≤ 1 / 10 ^ 8 ∧
    (155 / 10000 : ℝ) ≤ -tanhDf θ 0 ∧ -tanhDf θ 0 ≤ (160 / 10000 : ℝ) ∧
    (155 / 10000 : ℝ) ≤ -tanhDf θ 1 ∧ -tanhDf θ 1 ≤ (160 / 10000 : ℝ) := by
  intro ϑ η
  have hη_pos : 0 < η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  have hball0 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 :=
    hsub.trans (by norm_num)
  have hball1 : ‖vanillaParamsToEuclid ϑ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6 :=
    tanh_step_stays_in_larger_ball θ B hball0
  have hp := tanh_ball_bounds θ (hball0.trans (by norm_num))
  have hϑ_dist : ‖vanillaParamsToEuclid ϑ - vanillaParamsToEuclid tanhTheta0‖ ≤ 2 / 10 ^ 9 := by
    have hg := hp.hgnorm B
    have hstep_eq : vanillaParamsToEuclid ϑ = vanillaParamsToEuclid θ -
        η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) := by
      ext ⟨i, s⟩; cases s <;> rfl
    calc ‖vanillaParamsToEuclid ϑ - vanillaParamsToEuclid tanhTheta0‖
        ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ +
            ‖η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)‖ := by
          rw [hstep_eq, sub_right_comm]; exact norm_sub_le _ _
      _ ≤ 1 / 10 ^ 22 + η * 10 := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη_pos]
          exact add_le_add hsub (mul_le_mul_of_nonneg_left hg hη_pos.le)
      _ ≤ 2 / 10 ^ 9 := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) idx| ≤
      1 / 10 ^ 22 := tanhParam_coord_abs_le hsub
  have hcoord' : ∀ idx, |(vanillaParamsToEuclid ϑ - vanillaParamsToEuclid tanhTheta0) idx| ≤
      2 / 10 ^ 9 := tanhParam_coord_abs_le hϑ_dist
  have hz_both : ∀ j u : Fin 2,
      |tanhZ0 ϑ j u - 1 / 2| ≤ 1 / 10 ^ 5 ∧ |tanhZ0 θ j u - 1 / 2| ≤ 1 / 10 ^ 5 := by
    intro j u
    have hx : tanhX u 0 = 1 ∨ tanhX u 0 = 10001 / 10000 := by fin_cases u <;> simp [tanhX]
    have hw_θ := abs_le.mp (hcoord ⟨0, Sum.inl (j, 0)⟩)
    have hb_θ := abs_le.mp (hcoord ⟨0, Sum.inr j⟩)
    have hw_ϑ := abs_le.mp (hcoord' ⟨0, Sum.inl (j, 0)⟩)
    have hb_ϑ := abs_le.mp (hcoord' ⟨0, Sum.inr j⟩)
    change -(1 / 10 ^ 22) ≤ (θ 0).W j 0 - (tanhTheta0 0).W j 0 ∧
      (θ 0).W j 0 - (tanhTheta0 0).W j 0 ≤ 1 / 10 ^ 22 at hw_θ
    change -(1 / 10 ^ 22) ≤ (θ 0).b j - 1 / 2 ∧ (θ 0).b j - 1 / 2 ≤ 1 / 10 ^ 22 at hb_θ
    change -(2 / 10 ^ 9) ≤ (ϑ 0).W j 0 - (tanhTheta0 0).W j 0 ∧
      (ϑ 0).W j 0 - (tanhTheta0 0).W j 0 ≤ 2 / 10 ^ 9 at hw_ϑ
    change -(2 / 10 ^ 9) ≤ (ϑ 0).b j - 1 / 2 ∧ (ϑ 0).b j - 1 / 2 ≤ 2 / 10 ^ 9 at hb_ϑ
    dsimp [tanhZ0]
    rcases witness_fin2_cases j with rfl | rfl <;> rcases hx with hx | hx <;>
      (dsimp [tanhTheta0] at hw_θ hw_ϑ; rw [hx]; constructor <;> rw [abs_le] <;>
        constructor <;> linarith only [hw_θ.1, hw_θ.2, hb_θ.1, hb_θ.2, hw_ϑ.1, hw_ϑ.2, hb_ϑ.1, hb_ϑ.2])
  have hh_s_both : ∀ j u : Fin 2,
      |tanhZ0 ϑ j u - 1 / 2| ≤ 1 / 10 ^ 5 ∧ |tanhZ0 θ j u - 1 / 2| ≤ 1 / 10 ^ 5 ∧
      |tanhH0 ϑ j u - tanhHref| ≤ 1 / 10 ^ 5 ∧ |tanhH0 θ j u - tanhHref| ≤ 1 / 10 ^ 5 ∧
      |tanhS0 ϑ j u - tanhSref| ≤ 2 / 10 ^ 5 ∧ |tanhS0 θ j u - tanhSref| ≤ 2 / 10 ^ 5 := by
    intro j u
    have hz := hz_both j u
    exact ⟨hz.1, hz.2,
      (vanillaActivation_eval_one_lipschitz .tanh (tanhZ0 ϑ j u) (1 / 2)).trans hz.1,
      (vanillaActivation_eval_one_lipschitz .tanh (tanhZ0 θ j u) (1 / 2)).trans hz.2,
      (tanh_deriv_lipschitz (tanhZ0 ϑ j u) (1 / 2)).trans (mul_le_mul_of_nonneg_left (hz.1.trans_eq (by norm_num)) (by norm_num)),
      (tanh_deriv_lipschitz (tanhZ0 θ j u) (1 / 2)).trans (mul_le_mul_of_nonneg_left (hz.2.trans_eq (by norm_num)) (by norm_num))⟩
  have hstep_all : ∀ j u : Fin 2,
      tanhZ0 ϑ j u - tanhZ0 θ j u =
        η * tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) * (tanhX (B 0) 0 * tanhX u 0 + 1) ∧
      |tanhZ0 ϑ j u - tanhZ0 θ j u| ≤ 4 * η ∧
      tanhReadoutDiff ϑ j - tanhReadoutDiff θ j = 2 * η * tanhQ θ (B 0) * tanhH0 θ j (B 0) := by
    intro j u
    have hw0 : (ϑ 0).W j 0 = (θ 0).W j 0 +
        η * tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) * tanhX (B 0) 0 := by
      change (θ 0).W j 0 - η * (vanillaMiniBatchCEGrad tanhSetting B θ 0).W j 0 = _
      rw [tanh_mb_0W B θ j, hp.hg0_W (B 0) j]; ring
    have hb0 : (ϑ 0).b j = (θ 0).b j +
        η * tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) := by
      change (θ 0).b j - η * (vanillaMiniBatchCEGrad tanhSetting B θ 0).b j = _
      rw [tanh_mb_0b B θ j, hp.hg0_b (B 0) j]; ring
    have hw10 : (ϑ 1).W 0 j = (θ 1).W 0 j + η * tanhQ θ (B 0) * tanhH0 θ j (B 0) := by
      change (θ 1).W 0 j - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).W 0 j = _
      rw [tanh_mb_1W B θ 0 j, hp.hg1_W0 (B 0) j]; ring
    have hw11 : (ϑ 1).W 1 j = (θ 1).W 1 j - η * tanhQ θ (B 0) * tanhH0 θ j (B 0) := by
      change (θ 1).W 1 j - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).W 1 j = _
      rw [tanh_mb_1W B θ 1 j, hp.hg1_W1 (B 0) j]; ring
    have hz_eq : tanhZ0 ϑ j u - tanhZ0 θ j u =
        η * tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) *
          (tanhX (B 0) 0 * tanhX u 0 + 1) := by
      dsimp [tanhZ0]; rw [hw0, hb0]; ring
    have hd_eq : tanhReadoutDiff ϑ j - tanhReadoutDiff θ j =
        2 * η * tanhQ θ (B 0) * tanhH0 θ j (B 0) := by
      dsimp [tanhReadoutDiff]; rw [hw10, hw11]; ring
    have hz_abs : |tanhZ0 ϑ j u - tanhZ0 θ j u| ≤ 4 * η := by
      rw [hz_eq]
      have hq : |tanhQ θ (B 0)| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp.hq_bd (B 0)).1], (hp.hq_bd (B 0)).2⟩
      have hd : |tanhReadoutDiff θ j| ≤ 7 / 5 := abs_le.mpr ⟨by linarith only [(hp.hd_bd j).1], (hp.hd_bd j).2⟩
      have hs : |tanhS0 θ j (B 0)| ≤ 1 := abs_le.mpr ⟨by linarith only [(hp.hs0_bd j (B 0)).1], (hp.hs0_bd j (B 0)).2⟩
      have hxx : |tanhX (B 0) 0 * tanhX u 0 + 1| ≤ 21 / 10 := by
        rcases witness_fin2_cases (B 0) with hB | hB <;> fin_cases u <;> rw [hB] <;>
          dsimp [tanhX] <;> rw [abs_le] <;> norm_num
      have hqds := witness_abs_mul_le (witness_abs_mul_le hq hd (by norm_num)) hs (by norm_num)
      have hqdsx := (witness_abs_mul_le hqds hxx (by norm_num)).trans
        (by norm_num : (1 : ℝ) * (7 / 5) * 1 * (21 / 10) ≤ 4)
      rw [show η * tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) *
          (tanhX (B 0) 0 * tanhX u 0 + 1) =
        η * (tanhQ θ (B 0) * tanhReadoutDiff θ j * tanhS0 θ j (B 0) *
          (tanhX (B 0) 0 * tanhX u 0 + 1)) by ring, abs_mul, abs_of_pos hη_pos]
      exact (mul_le_mul_of_nonneg_left hqdsx hη_pos.le).trans_eq (mul_comm _ _)
    exact ⟨hz_eq, hz_abs, hd_eq⟩
  have hDf_diff : ∀ (ϕ : VanillaParams tanhSetting.model),
      (∀ idx, |(vanillaParamsToEuclid ϕ - vanillaParamsToEuclid tanhTheta0) idx| ≤ 2 / 10 ^ 9) →
      |tanhDf ϕ 0 - tanhDf ϕ 1| ≤ 1 / 10 ^ 8 := fun ϕ hϕ => by
    have hw0 := abs_le.mp (hϕ ⟨0, Sum.inl (0, 0)⟩)
    have hw1 := abs_le.mp (hϕ ⟨0, Sum.inl (1, 0)⟩)
    have h100 := abs_le.mp (hϕ ⟨1, Sum.inl (0, 0)⟩)
    have h110 := abs_le.mp (hϕ ⟨1, Sum.inl (1, 0)⟩)
    have h101 := abs_le.mp (hϕ ⟨1, Sum.inl (0, 1)⟩)
    have h111 := abs_le.mp (hϕ ⟨1, Sum.inl (1, 1)⟩)
    change -(2 / 10 ^ 9) ≤ (ϕ 0).W 0 0 - 3 / 1000000 ∧ (ϕ 0).W 0 0 - 3 / 1000000 ≤ 2 / 10 ^ 9 at hw0
    change -(2 / 10 ^ 9) ≤ (ϕ 0).W 1 0 - 1 / 1000000 ∧ (ϕ 0).W 1 0 - 1 / 1000000 ≤ 2 / 10 ^ 9 at hw1
    change -(2 / 10 ^ 9) ≤ (ϕ 1).W 0 0 - 1 ∧ (ϕ 1).W 0 0 - 1 ≤ 2 / 10 ^ 9 at h100
    change -(2 / 10 ^ 9) ≤ (ϕ 1).W 1 0 - 1 / 100 ∧ (ϕ 1).W 1 0 - 1 / 100 ≤ 2 / 10 ^ 9 at h110
    change -(2 / 10 ^ 9) ≤ (ϕ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
      (ϕ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 2 / 10 ^ 9 at h101
    change -(2 / 10 ^ 9) ≤ (ϕ 1).W 1 1 - (-1 / 100) ∧ (ϕ 1).W 1 1 - (-1 / 100) ≤ 2 / 10 ^ 9 at h111
    have hd0 : |tanhReadoutDiff ϕ 0| ≤ 2 := by dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith only [h100.1, h100.2, h110.1, h110.2]
    have hd1 : |tanhReadoutDiff ϕ 1| ≤ 2 := by dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith only [h101.1, h101.2, h111.1, h111.2]
    have hs0 : |tanhS0 ϕ 0 0 - tanhS0 ϕ 0 1| ≤ 1 / 10 ^ 9 := by
      refine (tanh_deriv_lipschitz _ _).trans ?_
      have hze : tanhZ0 ϕ 0 0 - tanhZ0 ϕ 0 1 = (ϕ 0).W 0 0 * (-(1 / 10000)) := by
        dsimp [tanhZ0, tanhX]; ring
      rw [hze, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 10000)]
      have hw : |(ϕ 0).W 0 0| ≤ 4 / 10 ^ 6 := by rw [abs_le]; constructor <;> linarith only [hw0.1, hw0.2]
      exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hw (by norm_num : (0 : ℝ) ≤ 1 / 10000))
        (by norm_num : (0 : ℝ) ≤ 2)).trans (by norm_num)
    have hs1 : |tanhS0 ϕ 1 0 - tanhS0 ϕ 1 1| ≤ 1 / 10 ^ 9 := by
      refine (tanh_deriv_lipschitz _ _).trans ?_
      have hze : tanhZ0 ϕ 1 0 - tanhZ0 ϕ 1 1 = (ϕ 0).W 1 0 * (-(1 / 10000)) := by
        dsimp [tanhZ0, tanhX]; ring
      rw [hze, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 10000)]
      have hw : |(ϕ 0).W 1 0| ≤ 2 / 10 ^ 6 := by rw [abs_le]; constructor <;> linarith only [hw1.1, hw1.2]
      exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hw (by norm_num : (0 : ℝ) ≤ 1 / 10000))
        (by norm_num : (0 : ℝ) ≤ 2)).trans (by norm_num)
    have hid : tanhDf ϕ 0 - tanhDf ϕ 1 =
        tanhReadoutDiff ϕ 0 * (tanhS0 ϕ 0 0 - tanhS0 ϕ 0 1) -
          tanhReadoutDiff ϕ 1 * (tanhS0 ϕ 1 0 - tanhS0 ϕ 1 1) := by
      dsimp [tanhDf]; ring
    rw [hid]
    exact (abs_sub _ _).trans ((add_le_add (witness_abs_mul_le hd0 hs0 (by norm_num))
      (witness_abs_mul_le hd1 hs1 (by norm_num))).trans (by norm_num))
  have hDf_val : ∀ u : Fin 2, (155 / 10000 : ℝ) ≤ -tanhDf θ u ∧ -tanhDf θ u ≤ (160 / 10000 : ℝ) := by
    intro u
    have hhref := tanh_href_bounds
    have hs0 := abs_le.mp (hh_s_both 0 u).2.2.2.2.2
    have hs1 := abs_le.mp (hh_s_both 1 u).2.2.2.2.2
    have h100 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 0)⟩)
    have h110 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 0)⟩)
    have h101 := abs_le.mp (hcoord ⟨1, Sum.inl (0, 1)⟩)
    have h111 := abs_le.mp (hcoord ⟨1, Sum.inl (1, 1)⟩)
    change -(1 / 10 ^ 22) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 22 at h100
    change -(1 / 10 ^ 22) ≤ (θ 1).W 1 0 - 1 / 100 ∧ (θ 1).W 1 0 - 1 / 100 ≤ 1 / 10 ^ 22 at h110
    change -(1 / 10 ^ 22) ≤ (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ∧
      (θ 1).W 0 1 - (1 - 1 / (12 * 10 ^ 17)) ≤ 1 / 10 ^ 22 at h101
    change -(1 / 10 ^ 22) ≤ (θ 1).W 1 1 - (-1 / 100) ∧ (θ 1).W 1 1 - (-1 / 100) ≤ 1 / 10 ^ 22 at h111
    have hd0 : |tanhReadoutDiff θ 0 - 99 / 100| ≤ 1 / 10 ^ 16 := by
      dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith only [h100.1, h100.2, h110.1, h110.2]
    have hd1 : |tanhReadoutDiff θ 1 - 101 / 100| ≤ 1 / 10 ^ 16 := by
      dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith only [h101.1, h101.2, h111.1, h111.2]
    have hd0' := abs_le.mp hd0; have hd1' := abs_le.mp hd1
    dsimp [tanhDf]
    constructor <;> nlinarith only [hhref.2.2.1, hhref.2.2.2, hs0.1, hs0.2, hs1.1, hs1.2,
      hd0'.1, hd0'.2, hd1'.1, hd1'.2]
  exact ⟨hh_s_both, hstep_all,
    hDf_diff θ (fun idx => (hcoord idx).trans (by norm_num)),
    hDf_diff ϑ hcoord',
    (hDf_val 0).1, (hDf_val 0).2, (hDf_val 1).1, (hDf_val 1).2⟩

set_option maxHeartbeats 800000 in
lemma tanh_margin_step_diff_bounds
    (θ : VanillaParams tanhSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let θ₁ := vanillaCESGDStep tanhSetting B₁ θ
    let θ₂ := vanillaCESGDStep tanhSetting B₂ θ
    let η := tanhSetting.opt.η
    let m₂ := tanhMargin θ₂ 0 - tanhMargin θ 0
    let m₁ := tanhMargin θ₁ 1 - tanhMargin θ 1
    (140 / 100 : ℝ) * η ≤ m₁ ∧ m₁ ≤ (165 / 100 : ℝ) * η ∧
    |m₂| ≤ 3 * η ∧ |m₁| ≤ 3 * η ∧
    |m₂ - m₁| ≤ 3 / 10 ^ 6 * η := by
  intro θ₁ θ₂ η m₂ m₁
  have hη_pos : 0 < η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  obtain ⟨_, hq_th_bd, hq0_q1_diff⟩ := tanh_comm_perp_q_th θ hsub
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
  have hb1_diff : ∀ (B : Fin 1 → Fin 2),
      let ϑ := vanillaCESGDStep tanhSetting B θ
      ((ϑ 1).b 0 - (ϑ 1).b 1) - ((θ 1).b 0 - (θ 1).b 1) = 2 * η * tanhQ θ (B 0) := fun B => by
    have hb0 : (vanillaCESGDStep tanhSetting B θ 1).b 0 = (θ 1).b 0 + η * tanhQ θ (B 0) := by
      change (θ 1).b 0 - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).b 0 = _
      rw [tanh_mb_1b B θ 0, (tanh_ball_bounds θ (hsub.trans (by norm_num))).hg1_b0 (B 0)]; ring
    have hb1 : (vanillaCESGDStep tanhSetting B θ 1).b 1 = (θ 1).b 1 - η * tanhQ θ (B 0) := by
      change (θ 1).b 1 - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).b 1 = _
      rw [tanh_mb_1b B θ 1, (tanh_ball_bounds θ (hsub.trans (by norm_num))).hg1_b1 (B 0)]
    dsimp only; rw [hb0, hb1]; ring
  have hdecomp : ∀ (B : Fin 1 → Fin 2) (u : Fin 2),
      let ϑ := vanillaCESGDStep tanhSetting B θ
      tanhMargin ϑ u - tanhMargin θ u =
        (tanhReadoutDiff ϑ 0 - tanhReadoutDiff θ 0) * tanhH0 ϑ 0 u +
        (tanhReadoutDiff ϑ 1 - tanhReadoutDiff θ 1) * tanhH0 ϑ 1 u +
        tanhReadoutDiff θ 0 * (tanhH0 ϑ 0 u - tanhH0 θ 0 u) +
        tanhReadoutDiff θ 1 * (tanhH0 ϑ 1 u - tanhH0 θ 1 u) +
        (((ϑ 1).b 0 - (ϑ 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)) := fun B u => by
    dsimp [tanhMargin]; ring
  have hm1_bd : (140 / 100 : ℝ) * η ≤ m₁ ∧ m₁ ≤ (165 / 100 : ℝ) * η := by
    have hdz0_bd : |(tanhH0 θ₁ 0 1 - tanhH0 θ 0 1) -
        tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1)| ≤ 32 * η ^ 2 := by
      have hsq : (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1) ^ 2 ≤ (4 * η) ^ 2 := by
        simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hst1 0 1).2.1 2
      exact (tanh_second_order (tanhZ0 θ 0 1) (tanhZ0 θ₁ 0 1)).trans
        (by linarith only [hsq, show (4 * η) ^ 2 = 16 * η ^ 2 by ring])
    have hdz1_bd : |(tanhH0 θ₁ 1 1 - tanhH0 θ 1 1) -
        tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1)| ≤ 32 * η ^ 2 := by
      have hsq : (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1) ^ 2 ≤ (4 * η) ^ 2 := by
        simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hst1 1 1).2.1 2
      exact (tanh_second_order (tanhZ0 θ 1 1) (tanhZ0 θ₁ 1 1)).trans
        (by linarith only [hsq, show (4 * η) ^ 2 = 16 * η ^ 2 by ring])
    have hxx : tanhX (B₁ 0) 0 * tanhX 1 0 + 1 = 20001 / 10000 := by
      rw [hact.1]; dsimp [tanhX]; norm_num
    have hη_sq : η ^ 2 ≤ 1 / 10 ^ 10 * η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
    dsimp only [m₁]
    rw [hdecomp B₁ 1, (hst1 0 1).2.2, (hst1 1 1).2.2, hb1_diff B₁, hact.1]
    have ht_z0 : tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1 = η * tanhQ θ 0 * tanhReadoutDiff θ 0 * tanhS0 θ 0 0 * (20001 / 10000) := by rw [(hst1 0 1).1, hxx, hact.1]
    have ht_z1 : tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1 = η * tanhQ θ 0 * tanhReadoutDiff θ 1 * tanhS0 θ 1 0 * (20001 / 10000) := by rw [(hst1 1 1).1, hxx, hact.1]
    have hH_bd : ∀ (ϑ : VanillaParams tanhSetting.model) (j u : Fin 2),
        |tanhH0 ϑ j u - tanhHref| ≤ 1 / 10 ^ 5 →
        (462 / 1000 : ℝ) ≤ tanhH0 ϑ j u ∧ tanhH0 ϑ j u ≤ 463 / 1000 := fun _ _ _ h =>
      ⟨by linarith only [hhref.1, (abs_le.mp h).1], by linarith only [hhref.2.1, (abs_le.mp h).2]⟩
    have hS_bd : ∀ (j u : Fin 2), (786 / 1000 : ℝ) ≤ tanhS0 θ j u ∧ tanhS0 θ j u ≤ 787 / 1000 := fun j u =>
      ⟨by linarith only [hhref.2.2.1, (abs_le.mp (hs1 j u).2.2.2.2.2).1],
       by linarith only [hhref.2.2.2, (abs_le.mp (hs1 j u).2.2.2.2.2).2]⟩
    have hH00 := hH_bd θ 0 0 (hs1 0 0).2.2.2.1; have hH10 := hH_bd θ 1 0 (hs1 1 0).2.2.2.1
    have hH01' := hH_bd θ₁ 0 1 (hs1 0 1).2.2.1; have hH11' := hH_bd θ₁ 1 1 (hs1 1 1).2.2.1
    have hS00 := hS_bd 0 0; have hS10 := hS_bd 1 0; have hS01 := hS_bd 0 1; have hS11 := hS_bd 1 1
    set Kcoef :=
      2 * tanhH0 θ 0 0 * tanhH0 θ₁ 0 1 + 2 * tanhH0 θ 1 0 * tanhH0 θ₁ 1 1 +
      tanhReadoutDiff θ 0 ^ 2 * (tanhS0 θ 0 1 * tanhS0 θ 0 0) * (20001 / 10000) +
      tanhReadoutDiff θ 1 ^ 2 * (tanhS0 θ 1 1 * tanhS0 θ 1 0) * (20001 / 10000) + 2
    have hK_bd : (53 / 10 : ℝ) ≤ Kcoef ∧ Kcoef ≤ 54 / 10 := by
      have hh0 : (2134 / 10000 : ℝ) ≤ tanhH0 θ 0 0 * tanhH0 θ₁ 0 1 ∧ tanhH0 θ 0 0 * tanhH0 θ₁ 0 1 ≤ 2144 / 10000 := by constructor <;> nlinarith only [hH00.1, hH00.2, hH01'.1, hH01'.2]
      have hh1 : (2134 / 10000 : ℝ) ≤ tanhH0 θ 1 0 * tanhH0 θ₁ 1 1 ∧ tanhH0 θ 1 0 * tanhH0 θ₁ 1 1 ≤ 2144 / 10000 := by constructor <;> nlinarith only [hH10.1, hH10.2, hH11'.1, hH11'.2]
      have hs0p : (6177 / 10000 : ℝ) ≤ tanhS0 θ 0 1 * tanhS0 θ 0 0 ∧ tanhS0 θ 0 1 * tanhS0 θ 0 0 ≤ 6194 / 10000 := by constructor <;> nlinarith only [hS01.1, hS01.2, hS00.1, hS00.2]
      have hs1p : (6177 / 10000 : ℝ) ≤ tanhS0 θ 1 1 * tanhS0 θ 1 0 ∧ tanhS0 θ 1 1 * tanhS0 θ 1 0 ≤ 6194 / 10000 := by constructor <;> nlinarith only [hS11.1, hS11.2, hS10.1, hS10.2]
      have hd0sq : (978 / 1000 : ℝ) ≤ tanhReadoutDiff θ 0 ^ 2 ∧ tanhReadoutDiff θ 0 ^ 2 ≤ 983 / 1000 := by constructor <;> nlinarith only [hd0.1, hd0.2]
      have hd1sq : (1018 / 1000 : ℝ) ≤ tanhReadoutDiff θ 1 ^ 2 ∧ tanhReadoutDiff θ 1 ^ 2 ≤ 1023 / 1000 := by constructor <;> nlinarith only [hd1.1, hd1.2]
      have hT0 : (6 / 10 : ℝ) ≤ tanhReadoutDiff θ 0 ^ 2 * (tanhS0 θ 0 1 * tanhS0 θ 0 0) ∧ tanhReadoutDiff θ 0 ^ 2 * (tanhS0 θ 0 1 * tanhS0 θ 0 0) ≤ 62 / 100 := by constructor <;> nlinarith only [hd0sq.1, hd0sq.2, hs0p.1, hs0p.2]
      have hT1 : (628 / 1000 : ℝ) ≤ tanhReadoutDiff θ 1 ^ 2 * (tanhS0 θ 1 1 * tanhS0 θ 1 0) ∧ tanhReadoutDiff θ 1 ^ 2 * (tanhS0 θ 1 1 * tanhS0 θ 1 0) ≤ 64 / 100 := by constructor <;> nlinarith only [hd1sq.1, hd1sq.2, hs1p.1, hs1p.2]
      dsimp only [Kcoef]; constructor <;> linarith only [hh0.1, hh0.2, hh1.1, hh1.2, hT0.1, hT0.2, hT1.1, hT1.2]
    let Lsum :=
      2 * η * tanhQ θ 0 * tanhH0 θ 0 0 * tanhH0 θ₁ 0 1 +
      2 * η * tanhQ θ 0 * tanhH0 θ 1 0 * tanhH0 θ₁ 1 1 +
      tanhReadoutDiff θ 0 * (tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1)) +
      tanhReadoutDiff θ 1 * (tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1)) +
      2 * η * tanhQ θ 0
    have hlead_bd : (142 / 100 : ℝ) * η ≤ Lsum ∧ Lsum ≤ (162 / 100 : ℝ) * η := by
      rw [show Lsum = η * tanhQ θ 0 * Kcoef by dsimp only [Lsum, Kcoef]; rw [ht_z0, ht_z1]; ring]
      have hm1 := mul_le_mul (mul_le_mul_of_nonneg_left hq0.1 hη_pos.le) hK_bd.1 (by norm_num) (mul_nonneg hη_pos.le (by linarith only [hq0.1]))
      have hm2 := mul_le_mul (mul_le_mul_of_nonneg_left hq0.2 hη_pos.le) hK_bd.2 (by linarith only [hK_bd.1]) (mul_nonneg hη_pos.le (by norm_num))
      have hlo : (142 / 100 : ℝ) * η ≤ η * (280 / 1000) * (53 / 10) := by rw [show η * (280 / 1000) * (53 / 10) = ((280 / 1000) * (53 / 10)) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le
      have hhi : η * (289 / 1000) * (54 / 10) ≤ (162 / 100 : ℝ) * η := by rw [show η * (289 / 1000) * (54 / 10) = (289 / 1000 * (54 / 10)) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le
      exact ⟨hlo.trans hm1, hm2.trans hhi⟩
    have hm1_eq :
        2 * tanhSetting.opt.η * tanhQ θ 0 * tanhH0 θ 0 0 * tanhH0 θ₁ 0 1 +
        2 * tanhSetting.opt.η * tanhQ θ 0 * tanhH0 θ 1 0 * tanhH0 θ₁ 1 1 +
        tanhReadoutDiff θ 0 * (tanhH0 θ₁ 0 1 - tanhH0 θ 0 1) +
        tanhReadoutDiff θ 1 * (tanhH0 θ₁ 1 1 - tanhH0 θ 1 1) + 2 * η * tanhQ θ 0 =
        Lsum + tanhReadoutDiff θ 0 * (tanhH0 θ₁ 0 1 - tanhH0 θ 0 1 - tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1)) +
          tanhReadoutDiff θ 1 * (tanhH0 θ₁ 1 1 - tanhH0 θ 1 1 - tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1)) := by
      dsimp only [Lsum, η]; ring
    have hrem0_abs : |tanhReadoutDiff θ 0 * (tanhH0 θ₁ 0 1 - tanhH0 θ 0 1 - tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1))| ≤ 64 * η ^ 2 :=
      (witness_abs_mul_le (abs_le.mpr ⟨by linarith only [hd0.1], by linarith only [hd0.2]⟩ : |tanhReadoutDiff θ 0| ≤ 2) hdz0_bd (by norm_num)).trans_eq (by ring)
    have hrem1_abs : |tanhReadoutDiff θ 1 * (tanhH0 θ₁ 1 1 - tanhH0 θ 1 1 - tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1))| ≤ 64 * η ^ 2 :=
      (witness_abs_mul_le (abs_le.mpr ⟨by linarith only [hd1.1], by linarith only [hd1.2]⟩ : |tanhReadoutDiff θ 1| ≤ 2) hdz1_bd (by norm_num)).trans_eq (by ring)
    have h128 : 128 * η ^ 2 ≤ (1 / 100 : ℝ) * η := (mul_le_mul_of_nonneg_left hη_sq (by norm_num)).trans (by rw [show 128 * (1 / 10 ^ 10 * η) = (128 / 10 ^ 10) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
    have hrem_lo : -(1 / 100 * η) ≤ tanhReadoutDiff θ 0 * (tanhH0 θ₁ 0 1 - tanhH0 θ 0 1 - tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1)) + tanhReadoutDiff θ 1 * (tanhH0 θ₁ 1 1 - tanhH0 θ 1 1 - tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1)) :=
      (neg_le_neg h128).trans ((add_le_add (abs_le.mp hrem0_abs).1 (abs_le.mp hrem1_abs).1).trans_eq' (by ring))
    have hrem_hi : tanhReadoutDiff θ 0 * (tanhH0 θ₁ 0 1 - tanhH0 θ 0 1 - tanhS0 θ 0 1 * (tanhZ0 θ₁ 0 1 - tanhZ0 θ 0 1)) + tanhReadoutDiff θ 1 * (tanhH0 θ₁ 1 1 - tanhH0 θ 1 1 - tanhS0 θ 1 1 * (tanhZ0 θ₁ 1 1 - tanhZ0 θ 1 1)) ≤ 1 / 100 * η :=
      ((add_le_add (abs_le.mp hrem0_abs).2 (abs_le.mp hrem1_abs).2).trans_eq (by ring)).trans h128
    rw [hm1_eq]
    exact ⟨le_trans (by rw [show 142 / 100 * η + -(1 / 100 * η) = (141 / 100 : ℝ) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) ((add_le_add hlead_bd.1 hrem_lo).trans_eq (add_assoc _ _ _).symm),
      by rw [add_assoc]; exact (add_le_add hlead_bd.2 hrem_hi).trans (by rw [show 162 / 100 * η + 1 / 100 * η = (163 / 100 : ℝ) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)⟩
  have hm2_m1_bd : |m₂ - m₁| ≤ 3 / 10 ^ 6 * η := by
    have hs2_sum : ∀ (u v : Fin 2) (ϑ : VanillaParams tanhSetting.model)
        (hz : |tanhZ0 ϑ v u - tanhZ0 θ v u| ≤ 4 * η),
        |(tanhH0 ϑ v u - tanhH0 θ v u) - tanhS0 θ v u * (tanhZ0 ϑ v u - tanhZ0 θ v u)| ≤
          32 * η ^ 2 := fun u v ϑ hz => by
      have hsq : (tanhZ0 ϑ v u - tanhZ0 θ v u) ^ 2 ≤ (4 * η) ^ 2 := by
        simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hz 2
      exact (tanh_second_order (tanhZ0 θ v u) (tanhZ0 ϑ v u)).trans
        (by linarith only [hsq, show (4 * η) ^ 2 = 16 * η ^ 2 by ring])
    have hz_x01 :
        |tanhZ0 θ 0 0 - tanhZ0 θ 0 1| ≤ 1 / 10 ^ 8 ∧ |tanhZ0 θ 1 0 - tanhZ0 θ 1 1| ≤ 1 / 10 ^ 8 := by
      have hw0 := abs_le.mp (hcoord ⟨0, Sum.inl (0, 0)⟩)
      have hw1 := abs_le.mp (hcoord ⟨0, Sum.inl (1, 0)⟩)
      change -(1 / 10 ^ 22) ≤ (θ 0).W 0 0 - 3 / 1000000 ∧ (θ 0).W 0 0 - 3 / 1000000 ≤ 1 / 10 ^ 22 at hw0
      change -(1 / 10 ^ 22) ≤ (θ 0).W 1 0 - 1 / 1000000 ∧ (θ 0).W 1 0 - 1 / 1000000 ≤ 1 / 10 ^ 22 at hw1
      dsimp [tanhZ0, tanhX]; constructor <;> rw [abs_le] <;> constructor <;> linarith only [hw0.1, hw0.2, hw1.1, hw1.2]
    have hz_step_diff : ∀ j : Fin 2,
        |(tanhZ0 θ₂ j 0 - tanhZ0 θ j 0) - (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1)| ≤ 5 / 10 ^ 7 * η := by
      intro j
      rw [(hst2 j 0).1, (hst1 j 1).1, hact.1, hact.2]
      have hxx : tanhX 1 0 * tanhX 0 0 + 1 = tanhX 0 0 * tanhX 1 0 + 1 := by ring
      rw [hxx]
      have hq_d : |tanhQ θ 1 - tanhQ θ 0| ≤ 2 / 10 ^ 8 := by rwa [abs_sub_comm]
      have hs_d : |tanhS0 θ j 1 - tanhS0 θ j 0| ≤ 2 / 10 ^ 8 := by
        refine (tanh_deriv_lipschitz _ _).trans ?_
        have h : |tanhZ0 θ j 1 - tanhZ0 θ j 0| ≤ 1 / 10 ^ 8 := by
          rw [abs_sub_comm]; rcases witness_fin2_cases j with rfl | rfl <;> [exact hz_x01.1; exact hz_x01.2]
        linarith only [h]
      have hrew :
          η * tanhQ θ 1 * tanhReadoutDiff θ j * tanhS0 θ j 1 * (tanhX 0 0 * tanhX 1 0 + 1) -
            η * tanhQ θ 0 * tanhReadoutDiff θ j * tanhS0 θ j 0 * (tanhX 0 0 * tanhX 1 0 + 1) =
          η * (tanhReadoutDiff θ j * (tanhX 0 0 * tanhX 1 0 + 1) *
            ((tanhQ θ 1 - tanhQ θ 0) * tanhS0 θ j 1 + tanhQ θ 0 * (tanhS0 θ j 1 - tanhS0 θ j 0))) := by ring
      rw [hrew, abs_mul, abs_of_pos hη_pos]
      have hd_abs : |tanhReadoutDiff θ j| ≤ 2 := by
        rcases witness_fin2_cases j with rfl | rfl <;> rw [abs_le] <;> constructor <;>
          linarith only [hd0.1, hd0.2, hd1.1, hd1.2]
      have hxx_abs : |tanhX 0 0 * tanhX 1 0 + 1| ≤ 3 := by dsimp [tanhX]; rw [abs_le]; norm_num
      have hsj1 : |tanhS0 θ j 1| ≤ 1 := by dsimp [tanhS0, tanhH0]; exact abs_le.mpr ⟨(by norm_num : (-1 : ℝ) ≤ 0).trans (tanh_deriv_range (tanhZ0 θ j 1)).1.le, (tanh_deriv_range _).2⟩
      have hq0a : |tanhQ θ 0| ≤ 1 := abs_le.mpr ⟨by linarith only [hq0.1], by linarith only [hq0.2]⟩
      have hsum : |(tanhQ θ 1 - tanhQ θ 0) * tanhS0 θ j 1 + tanhQ θ 0 * (tanhS0 θ j 1 - tanhS0 θ j 0)| ≤ 4 / 10 ^ 8 :=
        (abs_add_le _ _).trans ((add_le_add (witness_abs_mul_le hq_d hsj1 (by norm_num)) (witness_abs_mul_le hq0a hs_d (by norm_num))).trans (by norm_num))
      have hfull : |tanhReadoutDiff θ j * (tanhX 0 0 * tanhX 1 0 + 1) * ((tanhQ θ 1 - tanhQ θ 0) * tanhS0 θ j 1 + tanhQ θ 0 * (tanhS0 θ j 1 - tanhS0 θ j 0))| ≤ 5 / 10 ^ 7 :=
        (witness_abs_mul_le (witness_abs_mul_le hd_abs hxx_abs (by norm_num)) hsum (by norm_num)).trans (by norm_num)
      exact (mul_le_mul_of_nonneg_left hfull hη_pos.le).trans_eq (by ring)
    have hη_sq_bd : 32 * η ^ 2 ≤ 1 / 10 ^ 8 * η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
    have hb_diff :
        |(((θ₂ 1).b 0 - (θ₂ 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)) -
          (((θ₁ 1).b 0 - (θ₁ 1).b 1) - ((θ 1).b 0 - (θ 1).b 1))| ≤ 4 / 10 ^ 8 * η := by
      rw [hb1_diff B₂, hb1_diff B₁, hact.1, hact.2]
      rw [show 2 * η * tanhQ θ 1 - 2 * η * tanhQ θ 0 = η * (2 * (tanhQ θ 1 - tanhQ θ 0)) by ring,
        abs_mul, abs_of_pos hη_pos, abs_mul, abs_of_pos (by norm_num)]
      have hq_d : |tanhQ θ 1 - tanhQ θ 0| ≤ 2 / 10 ^ 8 := by rwa [abs_sub_comm]
      exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hq_d (by norm_num : (0 : ℝ) ≤ 2)) hη_pos.le).trans_eq
        (by ring)
    have hdw_term : ∀ j : Fin 2,
        |(tanhReadoutDiff θ₂ j - tanhReadoutDiff θ j) * tanhH0 θ₂ j 0 -
          (tanhReadoutDiff θ₁ j - tanhReadoutDiff θ j) * tanhH0 θ₁ j 1| ≤ 1 / 10 ^ 7 * η := by
      intro j
      rw [(hst2 j 0).2.2, (hst1 j 1).2.2, hact.1, hact.2]
      have hq_d : |tanhQ θ 1 - tanhQ θ 0| ≤ 2 / 10 ^ 8 := by rwa [abs_sub_comm]
      have hh_z : |tanhH0 θ j 1 - tanhH0 θ j 0| ≤ 1 / 10 ^ 8 := by
        refine (vanillaActivation_eval_one_lipschitz .tanh _ _).trans ?_
        rw [abs_sub_comm]; rcases witness_fin2_cases j with rfl | rfl <;> [exact hz_x01.1; exact hz_x01.2]
      have hh_t : |tanhH0 θ₂ j 0 - tanhH0 θ₁ j 1| ≤ 2 / 10 ^ 8 := by
        have h1 : |tanhH0 θ₂ j 0 - tanhH0 θ j 0| ≤ 4 * η :=
          (vanillaActivation_eval_one_lipschitz .tanh _ _).trans (hst2 j 0).2.1
        have h2 : |tanhH0 θ₁ j 1 - tanhH0 θ j 1| ≤ 4 * η :=
          (vanillaActivation_eval_one_lipschitz .tanh _ _).trans (hst1 j 1).2.1
        have hη4 : 4 * η ≤ 1 / 10 ^ 9 := by dsimp [η, tanhSetting, tanhOpt]; norm_num
        have h01 := hh_z; rw [abs_sub_comm] at h01
        calc |tanhH0 θ₂ j 0 - tanhH0 θ₁ j 1|
            = |(tanhH0 θ₂ j 0 - tanhH0 θ j 0) + (tanhH0 θ j 0 - tanhH0 θ j 1) -
                (tanhH0 θ₁ j 1 - tanhH0 θ j 1)| := by ring_nf
          _ ≤ |tanhH0 θ₂ j 0 - tanhH0 θ j 0| + |tanhH0 θ j 0 - tanhH0 θ j 1| +
                |tanhH0 θ₁ j 1 - tanhH0 θ j 1| :=
              (abs_sub _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
          _ ≤ 1 / 10 ^ 9 + 1 / 10 ^ 8 + 1 / 10 ^ 9 := add_le_add (add_le_add (h1.trans hη4) h01) (h2.trans hη4)
          _ ≤ 2 / 10 ^ 8 := by norm_num
      have hrew :
          2 * η * tanhQ θ 1 * tanhH0 θ j 1 * tanhH0 θ₂ j 0 -
            2 * η * tanhQ θ 0 * tanhH0 θ j 0 * tanhH0 θ₁ j 1 =
          η * (2 * ((tanhQ θ 1 - tanhQ θ 0) * (tanhH0 θ j 1 * tanhH0 θ₂ j 0) +
            tanhQ θ 0 * ((tanhH0 θ j 1 - tanhH0 θ j 0) * tanhH0 θ₂ j 0 +
              tanhH0 θ j 0 * (tanhH0 θ₂ j 0 - tanhH0 θ₁ j 1)))) := by ring
      rw [hrew, abs_mul, abs_of_pos hη_pos, abs_mul, abs_of_pos (by norm_num)]
      have hH_le : ∀ a : ℝ, |Real.tanh a| ≤ 1 := fun a =>
        abs_le.mpr ⟨(abs_lt.mp (tanh_abs_lt_one a)).1.le, (abs_lt.mp (tanh_abs_lt_one a)).2.le⟩
      have hq0a : |tanhQ θ 0| ≤ 1 := abs_le.mpr ⟨by linarith only [hq0.1], by linarith only [hq0.2]⟩
      have hprod1 : |(tanhQ θ 1 - tanhQ θ 0) * (tanhH0 θ j 1 * tanhH0 θ₂ j 0)| ≤ 2 / 10 ^ 8 :=
        (witness_abs_mul_le hq_d ((witness_abs_mul_le (hH_le _) (hH_le _) (by norm_num)).trans_eq (one_mul _))
          (by norm_num)).trans (by norm_num)
      have hprod2 : |tanhQ θ 0 * ((tanhH0 θ j 1 - tanhH0 θ j 0) * tanhH0 θ₂ j 0 +
          tanhH0 θ j 0 * (tanhH0 θ₂ j 0 - tanhH0 θ₁ j 1))| ≤ 3 / 10 ^ 8 := by
        have ha : |(tanhH0 θ j 1 - tanhH0 θ j 0) * tanhH0 θ₂ j 0| ≤ 1 / 10 ^ 8 :=
          (witness_abs_mul_le hh_z (hH_le _) (by norm_num)).trans (by norm_num)
        have hb : |tanhH0 θ j 0 * (tanhH0 θ₂ j 0 - tanhH0 θ₁ j 1)| ≤ 2 / 10 ^ 8 :=
          (witness_abs_mul_le (hH_le _) hh_t (by norm_num)).trans (by norm_num)
        exact (witness_abs_mul_le hq0a ((abs_add_le _ _).trans (add_le_add ha hb)) (by norm_num)).trans
          (by norm_num)
      have htot : 2 * |(tanhQ θ 1 - tanhQ θ 0) * (tanhH0 θ j 1 * tanhH0 θ₂ j 0) +
          tanhQ θ 0 * ((tanhH0 θ j 1 - tanhH0 θ j 0) * tanhH0 θ₂ j 0 +
            tanhH0 θ j 0 * (tanhH0 θ₂ j 0 - tanhH0 θ₁ j 1))| ≤ 1 / 10 ^ 7 := by
        have := (abs_add_le _ _).trans (add_le_add hprod1 hprod2)
        linarith only [this]
      exact (mul_le_mul_of_nonneg_left htot hη_pos.le).trans_eq (mul_comm _ _)
    have hdh_term : ∀ j : Fin 2,
        |tanhReadoutDiff θ j * ((tanhH0 θ₂ j 0 - tanhH0 θ j 0) -
          (tanhH0 θ₁ j 1 - tanhH0 θ j 1))| ≤ 12 / 10 ^ 7 * η := fun j => by
      have hd_abs : |tanhReadoutDiff θ j| ≤ 2 := by
        rcases witness_fin2_cases j with rfl | rfl <;> rw [abs_le] <;> constructor <;>
          linarith only [hd0.1, hd0.2, hd1.1, hd1.2]
      have hs_d : |tanhS0 θ j 0 - tanhS0 θ j 1| ≤ 2 / 10 ^ 8 := by
        refine (tanh_deriv_lipschitz _ _).trans ?_
        have h : |tanhZ0 θ j 0 - tanhZ0 θ j 1| ≤ 1 / 10 ^ 8 := by
          rcases witness_fin2_cases j with rfl | rfl <;> [exact hz_x01.1; exact hz_x01.2]
        linarith only [h]
      have hrew :
          (tanhH0 θ₂ j 0 - tanhH0 θ j 0) - (tanhH0 θ₁ j 1 - tanhH0 θ j 1) =
            ((tanhH0 θ₂ j 0 - tanhH0 θ j 0) - tanhS0 θ j 0 * (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0)) -
            ((tanhH0 θ₁ j 1 - tanhH0 θ j 1) - tanhS0 θ j 1 * (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1)) +
            (tanhS0 θ j 0 - tanhS0 θ j 1) * (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0) +
            tanhS0 θ j 1 * ((tanhZ0 θ₂ j 0 - tanhZ0 θ j 0) - (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1)) := by ring
      have he1 := (hs2_sum 0 j θ₂ (hst2 j 0).2.1).trans hη_sq_bd
      have he2 := (hs2_sum 1 j θ₁ (hst1 j 1).2.1).trans hη_sq_bd
      have he3 : |(tanhS0 θ j 0 - tanhS0 θ j 1) * (tanhZ0 θ₂ j 0 - tanhZ0 θ j 0)| ≤ 8 / 10 ^ 8 * η :=
        (witness_abs_mul_le hs_d (hst2 j 0).2.1 (by norm_num)).trans_eq (by dsimp only [η]; ring)
      have hs1_le : |tanhS0 θ j 1| ≤ 1 := by dsimp [tanhS0, tanhH0]; exact abs_le.mpr ⟨(by norm_num : (-1 : ℝ) ≤ 0).trans (tanh_deriv_range (tanhZ0 θ j 1)).1.le, (tanh_deriv_range _).2⟩
      have he4 : |tanhS0 θ j 1 * ((tanhZ0 θ₂ j 0 - tanhZ0 θ j 0) - (tanhZ0 θ₁ j 1 - tanhZ0 θ j 1))| ≤ 5 / 10 ^ 7 * η :=
        (witness_abs_mul_le hs1_le (hz_step_diff j) (by norm_num)).trans_eq (by ring)
      have hsub_bd : |(tanhH0 θ₂ j 0 - tanhH0 θ j 0) - (tanhH0 θ₁ j 1 - tanhH0 θ j 1)| ≤ 6 / 10 ^ 7 * η := by
        rw [hrew]
        exact ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_sub _ _).trans (add_le_add he1 he2)) he3)) he4)).trans_eq (by ring)
      exact (witness_abs_mul_le hd_abs hsub_bd (by norm_num)).trans_eq (by ring)
    dsimp only [m₂, m₁]
    rw [hdecomp B₂ 0, hdecomp B₁ 1]
    have hsplit : ∀ a0 a1 b0 b1 c0 c1 d0 d1 e0 e1 : ℝ,
        (a0 + a1 + b0 + b1 + e0) - (c0 + c1 + d0 + d1 + e1) =
          (a0 - c0) + (a1 - c1) + (b0 - d0) + (b1 - d1) + (e0 - e1) := fun _ _ _ _ _ _ _ _ _ _ => by ring
    rw [hsplit]
    simp only [← mul_sub]
    have ht := (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add
      ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (hdw_term 0) (hdw_term 1)))
        (hdh_term 0))) (hdh_term 1))) hb_diff)
    exact ht.trans (by linarith only [hη_pos])
  have hm1_165 : |m₁| ≤ 165 / 100 * η := abs_le.mpr ⟨le_trans (by rw [show -(165 / 100 * η) = -(165 / 100 : ℝ) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le) hm1_bd.1, hm1_bd.2⟩
  have hm1_abs : |m₁| ≤ 3 * η := hm1_165.trans (mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le)
  have hm2_abs : |m₂| ≤ 3 * η := calc |m₂| = |(m₂ - m₁) + m₁| := by ring_nf
    _ ≤ |m₂ - m₁| + |m₁| := abs_add_le _ _
    _ ≤ 3 / 10 ^ 6 * η + 165 / 100 * η := add_le_add hm2_m1_bd hm1_165
    _ ≤ 3 * η := by rw [show 3 / 10 ^ 6 * η + 165 / 100 * η = (3 / 10 ^ 6 + 165 / 100) * η by ring]; exact mul_le_mul_of_nonneg_right (by norm_num) hη_pos.le
  exact ⟨hm1_bd.1, hm1_bd.2, hm2_abs, hm1_abs, hm2_m1_bd⟩

end
end
end Paper.CoherentFitting
