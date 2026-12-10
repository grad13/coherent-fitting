module

public import Paper.Witnesses.ThreeClassNoisyReLU.BallBounds
public import Paper.Witnesses.ThreeClassNoisyReLU.MarginAndGrad
public import Paper.Witnesses.ThreeClassNoisyReLU.Comm1
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.SoftmaxDiffBounds — Step Softmax Difference Bounds
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

set_option maxHeartbeats 1200000 in
lemma witness2_softmax_diff_bounds
    (θ : VanillaParams witness2Setting.model)
    (B₁ B₂ : Fin 1 → Fin 4)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 3)
    (hp0 : Witness2BallBounds θ)
    (hp1 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₁ θ))
    (hp2 : Witness2BallBounds (vanillaCESGDStep witness2Setting B₂ θ))
    (hz_th : ∀ j : Fin 2, |witness2Z0 θ j 0 - 3 / 10| ≤ 1 / 10 ^ 7)
    (hzz_th : witness2Z0 θ 0 0 ^ 2 + witness2Z0 θ 1 0 ^ 2 + 1 ∈
      Set.Icc (11799 / 10000 : ℝ) (11801 / 10000)) :
    let θ₁ := vanillaCESGDStep witness2Setting B₁ θ
    let θ₂ := vanillaCESGDStep witness2Setting B₂ θ
    let pr : VanillaParams witness2Setting.model → Fin 3 → ℝ := fun ϑ c =>
      vanillaSoftmax (vanillaLogits witness2Setting.model ϑ (witness2X 0)) c
    let η := witness2Setting.opt.η
    |pr θ₂ 0 - pr θ₁ 0| ≤ (1 / 5 : ℝ) * η ∧
    ((-216 / 10 ^ 5 : ℝ) * η ≤ pr θ₂ 1 - pr θ₁ 1 ∧
      pr θ₂ 1 - pr θ₁ 1 ≤ (-211 / 10 ^ 5 : ℝ) * η) ∧
    |pr θ₂ 2 - pr θ₁ 2| ≤ (1 / 4 : ℝ) * η := by
  intro θ₁ θ₂ pr η
  have hη_pos : 0 < η := by dsimp [η, witness2Setting, witness2Opt]; norm_num
  set lg1 := vanillaLogits witness2Setting.model θ₁ (witness2X 0)
  set lg2 := vanillaLogits witness2Setting.model θ₂ (witness2X 0)
  set a1 := Real.exp (lg1 1 - lg1 0)
  set a1' := Real.exp (lg2 1 - lg2 0)
  set a2 := Real.exp (lg1 2 - lg1 0)
  set a2' := Real.exp (lg2 2 - lg2 0)
  set D := 1 + a1 + a2
  set D' := 1 + a1' + a2'
  obtain ⟨ha1_bd, ha2_bd, hlg_012_diff⟩ :=
    witness2_softmax_a_bounds θ B₁ B₂ hsub hact hp0 hp1 hp2 hz_th hzz_th
  set dx := (lg2 1 - lg2 0) - (lg1 1 - lg1 0)
  set dy := (lg2 2 - lg2 0) - (lg1 2 - lg1 0)
  have hdx_bd : (-132 / 10 ^ 4 : ℝ) * η ≤ dx ∧ dx ≤ (-127 / 10 ^ 4 : ℝ) * η := by
    have h0 := hlg_012_diff
    have h1 := abs_le.mp h0.2.2.1
    rw [show dx = (lg2 1 - lg1 1) - (lg2 0 - lg1 0) by dsimp [dx]; ring]
    constructor <;> linarith [h0.1, h0.2.1, h1.1, h1.2]
  have hdy_bd : (2395 / 10 ^ 3 : ℝ) * η ≤ dy ∧ dy ≤ (2402 / 10 ^ 3 : ℝ) * η := by
    have h0 := hlg_012_diff
    rw [show dy = (lg2 2 - lg1 2) - (lg2 0 - lg1 0) by dsimp [dy]; ring]
    constructor <;> linarith [h0.1, h0.2.1, h0.2.2.2.1, h0.2.2.2.2]
  have hda1_approx : |a1' - a1 - a1 * dx| ≤ (1 / 10 ^ 6 : ℝ) * η := by
    have hη_le : η ≤ 1 / (4 * 10 ^ 9) := by dsimp [η, witness2Setting, witness2Opt]; norm_num
    have hdx_abs : |dx| ≤ 1 / 10 ^ 11 := by
      have h1 := mul_le_mul_of_nonneg_left hη_le (by norm_num : (0 : ℝ) ≤ 132 / 10 ^ 4)
      rw [abs_le]; constructor <;> linarith [hdx_bd.1, hdx_bd.2, hη_pos, h1]
    have herr := abs_le.mp (witness_exp_linear_error (hdx_abs.trans (by norm_num)))
    have heq : a1' - a1 - a1 * dx = a1 * (Real.exp dx - (1 + dx)) := by
      have h : a1' = a1 * Real.exp dx := by dsimp [a1', a1, dx]; rw [← Real.exp_add]; congr 1; ring
      rw [h]; ring
    rw [heq, abs_mul, abs_of_pos (Real.exp_pos _)]
    have hdx2 : dx ^ 2 ≤ (1 / 10 ^ 6 : ℝ) * η := by
      have hsq : dx ^ 2 ≤ (1 / 10 ^ 11 : ℝ) ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hdx_abs 2
      have hη_num : (1 / 10 ^ 11 : ℝ) ^ 2 ≤ (1 / 10 ^ 6 : ℝ) * η := by
        dsimp [η, witness2Setting, witness2Opt]; norm_num
      linarith [hsq, hη_num]
    calc a1 * |Real.exp dx - (1 + dx)| ≤ (1834 / 10 ^ 5 : ℝ) * (2 * dx ^ 2) :=
          mul_le_mul ha1_bd.2 (abs_le.mpr herr) (abs_nonneg _) (by norm_num)
      _ ≤ (1834 / 10 ^ 5 : ℝ) * (2 * ((1 / 10 ^ 6 : ℝ) * η)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdx2 (by norm_num)) (by norm_num)
      _ ≤ (1 / 10 ^ 6 : ℝ) * η := by linarith [hη_pos]
  have hda2_approx : |a2' - a2 - a2 * dy| ≤ (1 / 10 ^ 6 : ℝ) * η := by
    have hη_le : η ≤ 1 / (4 * 10 ^ 9) := by dsimp [η, witness2Setting, witness2Opt]; norm_num
    have hdy_abs : |dy| ≤ 1 / 10 ^ 9 := by
      have h1 := mul_le_mul_of_nonneg_left hη_le (by norm_num : (0 : ℝ) ≤ 2402 / 10 ^ 3)
      rw [abs_le]; constructor <;> linarith [hdy_bd.1, hdy_bd.2, hη_pos, h1]
    have herr := abs_le.mp (witness_exp_linear_error (hdy_abs.trans (by norm_num)))
    have heq : a2' - a2 - a2 * dy = a2 * (Real.exp dy - (1 + dy)) := by
      have h : a2' = a2 * Real.exp dy := by dsimp [a2', a2, dy]; rw [← Real.exp_add]; congr 1; ring
      rw [h]; ring
    rw [heq, abs_mul, abs_of_pos (Real.exp_pos _)]
    have hdy2 : dy ^ 2 ≤ (1 / 10 ^ 6 : ℝ) * η := by
      have hsq : dy ^ 2 ≤ (1 / 10 ^ 9 : ℝ) ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hdy_abs 2
      have hη_num : (1 / 10 ^ 9 : ℝ) ^ 2 ≤ (1 / 10 ^ 6 : ℝ) * η := by
        dsimp [η, witness2Setting, witness2Opt]; norm_num
      linarith [hsq, hη_num]
    calc a2 * |Real.exp dy - (1 + dy)| ≤ (4982 / 10 ^ 5 : ℝ) * (2 * dy ^ 2) :=
          mul_le_mul ha2_bd.2 (abs_le.mpr herr) (abs_nonneg _) (by norm_num)
      _ ≤ (4982 / 10 ^ 5 : ℝ) * (2 * ((1 / 10 ^ 6 : ℝ) * η)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdy2 (by norm_num)) (by norm_num)
      _ ≤ (1 / 10 ^ 6 : ℝ) * η := by linarith [hη_pos]
  have hda1_bd : (-244 / 10 ^ 6 : ℝ) * η ≤ a1' - a1 ∧ a1' - a1 ≤ (-231 / 10 ^ 6 : ℝ) * η := by
    have ha := abs_le.mp hda1_approx
    have hm1 : (-132 / 10 ^ 4 : ℝ) * η * (1834 / 10 ^ 5) ≤ a1 * dx := by
      have hpos : (-dx) * a1 ≤ (132 / 10 ^ 4 * η) * (1834 / 10 ^ 5) :=
        mul_le_mul (by linarith [hdx_bd.1]) ha1_bd.2 (by linarith [ha1_bd.1]) (by positivity)
      linarith [hpos]
    have hm2 : a1 * dx ≤ (-127 / 10 ^ 4 : ℝ) * η * (1828 / 10 ^ 5) := by
      have hpos : (127 / 10 ^ 4 * η) * (1828 / 10 ^ 5) ≤ (-dx) * a1 :=
        mul_le_mul (by linarith [hdx_bd.2]) ha1_bd.1 (by norm_num) (by linarith [hdx_bd.2, hη_pos])
      linarith [hpos]
    exact ⟨by linarith [ha.1, hm1], by linarith [ha.2, hm2]⟩
  have hda2_bd : (1190 / 10 ^ 4 : ℝ) * η ≤ a2' - a2 ∧ a2' - a2 ≤ (1197 / 10 ^ 4 : ℝ) * η := by
    have ha := abs_le.mp hda2_approx
    have hm1 : (2395 / 10 ^ 3 : ℝ) * η * (4973 / 10 ^ 5) ≤ a2 * dy := by
      rw [mul_comm a2 dy]
      exact mul_le_mul hdy_bd.1 ha2_bd.1 (by norm_num) (by linarith [hdy_bd.1, hη_pos])
    have hm2 : a2 * dy ≤ (2402 / 10 ^ 3 : ℝ) * η * (4982 / 10 ^ 5) := by
      rw [mul_comm a2 dy]
      exact mul_le_mul hdy_bd.2 ha2_bd.2 (by linarith [ha2_bd.1]) (by linarith [hη_pos])
    exact ⟨by linarith [ha.1, hm1], by linarith [ha.2, hm2]⟩
  have hD_bd : (1068 / 10 ^ 3 : ℝ) ≤ D ∧ D ≤ (1069 / 10 ^ 3 : ℝ) := by
    dsimp [D]; constructor <;> linarith [ha1_bd.1, ha1_bd.2, ha2_bd.1, ha2_bd.2]
  have hD'_bd : (1068 / 10 ^ 3 : ℝ) ≤ D' ∧ D' ≤ (1069 / 10 ^ 3 : ℝ) := by
    have hη_le : η ≤ 1 / 10 ^ 8 := by dsimp [η, witness2Setting, witness2Opt]; norm_num
    have hda1' : |a1' - a1| ≤ 1 / 10 ^ 10 := by
      have h1 := mul_le_mul_of_nonneg_left hη_le (by norm_num : (0 : ℝ) ≤ 244 / 10 ^ 6)
      rw [abs_le]; constructor <;> linarith [hda1_bd.1, hda1_bd.2, hη_pos, h1]
    have hda2' : |a2' - a2| ≤ 1 / 10 ^ 8 := by
      have h1 := mul_le_mul_of_nonneg_left hη_le (by norm_num : (0 : ℝ) ≤ 1197 / 10 ^ 4)
      rw [abs_le]; constructor <;> linarith [hda2_bd.1, hda2_bd.2, hη_pos, h1]
    have ha1'_bd := abs_le.mp hda1'; have ha2'_bd := abs_le.mp hda2'
    dsimp [D']; constructor <;> linarith [ha1_bd.1, ha1_bd.2, ha2_bd.1, ha2_bd.2,
      ha1'_bd.1, ha1'_bd.2, ha2'_bd.1, ha2'_bd.2]
  have hP1_eq : pr θ₁ 1 = a1 / D := by
    dsimp [pr, vanillaSoftmax, D, a1, a2, lg1]
    rw [Fin.sum_univ_three]
    have he0 : Real.exp (lg1 0) ≠ 0 := (Real.exp_pos (lg1 0)).ne'
    have h1 : Real.exp (lg1 1) = Real.exp (lg1 0) * Real.exp (lg1 1 - lg1 0) := by rw [← Real.exp_add]; congr 1; ring
    have h2 : Real.exp (lg1 2) = Real.exp (lg1 0) * Real.exp (lg1 2 - lg1 0) := by rw [← Real.exp_add]; congr 1; ring
    have hden : Real.exp (lg1 0) + Real.exp (lg1 1) + Real.exp (lg1 2) =
        Real.exp (lg1 0) * (1 + Real.exp (lg1 1 - lg1 0) + Real.exp (lg1 2 - lg1 0)) := by rw [h1, h2]; ring
    rw [hden, h1]; exact mul_div_mul_left _ _ he0
  have hP2_eq : pr θ₂ 1 = a1' / D' := by
    dsimp [pr, vanillaSoftmax, D', a1', a2', lg2]
    rw [Fin.sum_univ_three]
    have he0 : Real.exp (lg2 0) ≠ 0 := (Real.exp_pos (lg2 0)).ne'
    have h1 : Real.exp (lg2 1) = Real.exp (lg2 0) * Real.exp (lg2 1 - lg2 0) := by rw [← Real.exp_add]; congr 1; ring
    have h2 : Real.exp (lg2 2) = Real.exp (lg2 0) * Real.exp (lg2 2 - lg2 0) := by rw [← Real.exp_add]; congr 1; ring
    have hden : Real.exp (lg2 0) + Real.exp (lg2 1) + Real.exp (lg2 2) =
        Real.exp (lg2 0) * (1 + Real.exp (lg2 1 - lg2 0) + Real.exp (lg2 2 - lg2 0)) := by rw [h1, h2]; ring
    rw [hden, h1]; exact mul_div_mul_left _ _ he0
  have hP1_bd : (1710 / 10 ^ 5 : ℝ) ≤ pr θ₁ 1 ∧ pr θ₁ 1 ≤ (1718 / 10 ^ 5 : ℝ) := by
    have hD_pos : 0 < D := by linarith [hD_bd.1]
    rw [hP1_eq]
    constructor
    · rw [le_div_iff₀ hD_pos]
      have hmul := mul_le_mul_of_nonneg_left hD_bd.2 (by norm_num : (0 : ℝ) ≤ 1710 / 10 ^ 5)
      linarith [hmul, ha1_bd.1]
    · rw [div_le_iff₀ hD_pos]
      have hmul := mul_le_mul_of_nonneg_left hD_bd.1 (by norm_num : (0 : ℝ) ≤ 1718 / 10 ^ 5)
      linarith [hmul, ha1_bd.2]
  have hP_diff_id : pr θ₂ 1 - pr θ₁ 1 =
      ((1 - pr θ₁ 1) * (a1' - a1) - pr θ₁ 1 * (a2' - a2)) / D' := by
    have hD'_ne : D' ≠ 0 := by linarith [hD'_bd.1]
    rw [hP2_eq, eq_div_iff hD'_ne]
    have h1 : pr θ₁ 1 * D = a1 := by rw [hP1_eq]; exact div_mul_cancel₀ a1 (by linarith [hD_bd.1])
    have h2 : (a1' / D') * D' = a1' := div_mul_cancel₀ a1' hD'_ne
    have h3 : (a1' / D' - pr θ₁ 1) * D' = (a1' / D') * D' - pr θ₁ 1 * D' := by ring
    rw [h3, h2]
    have hD_sub : D' - D = (a1' - a1) + (a2' - a2) := by dsimp [D', D]; ring
    have hmul : pr θ₁ 1 * (D' - D) = pr θ₁ 1 * D' - pr θ₁ 1 * D := by ring
    linarith [h1, hD_sub, hmul]
  have hdp1_bd : (-216 / 10 ^ 5 : ℝ) * η ≤ pr θ₂ 1 - pr θ₁ 1 ∧
      pr θ₂ 1 - pr θ₁ 1 ≤ (-211 / 10 ^ 5 : ℝ) * η := by
    set num := (1 - pr θ₁ 1) * (a1' - a1) - pr θ₁ 1 * (a2' - a2)
    have hnum_bd : (-2300 / 10 ^ 6 : ℝ) * η ≤ num ∧ num ≤ (-2260 / 10 ^ 6 : ℝ) * η := by
      have ht1_lo : (1 - 1710 / 10 ^ 5 : ℝ) * (-244 / 10 ^ 6 * η) ≤ (1 - pr θ₁ 1) * (a1' - a1) := by
        have hpos : (1 - pr θ₁ 1) * (-(a1' - a1)) ≤ (1 - 1710 / 10 ^ 5) * (244 / 10 ^ 6 * η) :=
          mul_le_mul (by linarith [hP1_bd.1]) (by linarith [hda1_bd.1]) (by linarith [hda1_bd.2, hη_pos]) (by norm_num)
        linarith [hpos]
      have ht1_hi : (1 - pr θ₁ 1) * (a1' - a1) ≤ (1 - 1718 / 10 ^ 5 : ℝ) * (-231 / 10 ^ 6 * η) := by
        have hpos : (1 - 1718 / 10 ^ 5) * (231 / 10 ^ 6 * η) ≤ (1 - pr θ₁ 1) * (-(a1' - a1)) :=
          mul_le_mul (by linarith [hP1_bd.2]) (by linarith [hda1_bd.2]) (by linarith [hη_pos]) (by linarith [hP1_bd.2])
        linarith [hpos]
      have ht2_lo : (1710 / 10 ^ 5 : ℝ) * (1190 / 10 ^ 4 * η) ≤ pr θ₁ 1 * (a2' - a2) :=
        mul_le_mul hP1_bd.1 hda2_bd.1 (by positivity) (by linarith [hP1_bd.1])
      have ht2_hi : pr θ₁ 1 * (a2' - a2) ≤ (1718 / 10 ^ 5 : ℝ) * (1197 / 10 ^ 4 * η) :=
        mul_le_mul hP1_bd.2 hda2_bd.2 (by linarith [hda2_bd.1, hη_pos]) (by norm_num)
      dsimp [num]; constructor <;> linarith [ht1_lo, ht1_hi, ht2_lo, ht2_hi]
    have hD'_pos : 0 < D' := by linarith [hD'_bd.1]
    rw [hP_diff_id]
    constructor
    · rw [le_div_iff₀ hD'_pos]
      have hpos : (-216 / 10 ^ 5 * η) * D' ≤ (-216 / 10 ^ 5 * η) * (1068 / 10 ^ 3) := by
        have hmul := mul_le_mul_of_nonneg_left hD'_bd.1 (by positivity : (0 : ℝ) ≤ 216 / 10 ^ 5 * η)
        linarith [hmul]
      linarith [hpos, hnum_bd.1]
    · rw [div_le_iff₀ hD'_pos]
      have hpos : (-211 / 10 ^ 5 * η) * (1069 / 10 ^ 3) ≤ (-211 / 10 ^ 5 * η) * D' := by
        have hmul := mul_le_mul_of_nonneg_left hD'_bd.2 (by positivity : (0 : ℝ) ≤ 211 / 10 ^ 5 * η)
        linarith [hmul]
      linarith [hpos, hnum_bd.2]
  have hdp0_bd : |pr θ₂ 0 - pr θ₁ 0| ≤ (1 / 5 : ℝ) * η := by
    have hP0_1 : pr θ₁ 0 = 1 / D := by
      dsimp [pr, vanillaSoftmax, D, a1, a2, lg1]
      rw [Fin.sum_univ_three]
      have he0 : Real.exp (lg1 0) ≠ 0 := (Real.exp_pos (lg1 0)).ne'
      have h1 : Real.exp (lg1 1) = Real.exp (lg1 0) * Real.exp (lg1 1 - lg1 0) := by rw [← Real.exp_add]; congr 1; ring
      have h2 : Real.exp (lg1 2) = Real.exp (lg1 0) * Real.exp (lg1 2 - lg1 0) := by rw [← Real.exp_add]; congr 1; ring
      have hden : Real.exp (lg1 0) + Real.exp (lg1 1) + Real.exp (lg1 2) =
          Real.exp (lg1 0) * (1 + Real.exp (lg1 1 - lg1 0) + Real.exp (lg1 2 - lg1 0)) := by rw [h1, h2]; ring
      rw [hden]; simpa [div_eq_mul_inv] using mul_div_mul_left (1 : ℝ) (1 + a1 + a2) he0
    have hP0_2 : pr θ₂ 0 = 1 / D' := by
      dsimp [pr, vanillaSoftmax, D', a1', a2', lg2]
      rw [Fin.sum_univ_three]
      have he0 : Real.exp (lg2 0) ≠ 0 := (Real.exp_pos (lg2 0)).ne'
      have h1 : Real.exp (lg2 1) = Real.exp (lg2 0) * Real.exp (lg2 1 - lg2 0) := by rw [← Real.exp_add]; congr 1; ring
      have h2 : Real.exp (lg2 2) = Real.exp (lg2 0) * Real.exp (lg2 2 - lg2 0) := by rw [← Real.exp_add]; congr 1; ring
      have hden : Real.exp (lg2 0) + Real.exp (lg2 1) + Real.exp (lg2 2) =
          Real.exp (lg2 0) * (1 + Real.exp (lg2 1 - lg2 0) + Real.exp (lg2 2 - lg2 0)) := by rw [h1, h2]; ring
      rw [hden]; simpa [div_eq_mul_inv] using mul_div_mul_left (1 : ℝ) (1 + a1' + a2') he0
    have hD_diff : |D' - D| ≤ (1 / 5 : ℝ) * η := by
      rw [show D' - D = (a1' - a1) + (a2' - a2) by dsimp [D', D]; ring, abs_le]
      constructor <;> linarith [hda1_bd.1, hda1_bd.2, hda2_bd.1, hda2_bd.2, hη_pos]
    have hDD'_pos : 0 < D' * D := mul_pos (by linarith [hD'_bd.1]) (by linarith [hD_bd.1])
    have hDD'_ge1 : 1 ≤ D' * D := (by norm_num : (1 : ℝ) ≤ (1068 / 10 ^ 3) * (1068 / 10 ^ 3)).trans
      (mul_le_mul hD'_bd.1 hD_bd.1 (by norm_num) (by linarith [hD'_bd.1]))
    have hsub_inv : 1 / D' - 1 / D = (D - D') / (D' * D) := by
      have h1 : D' ≠ 0 := by linarith [hD'_bd.1]
      have h2 : D ≠ 0 := by linarith [hD_bd.1]
      field_simp
    rw [hP0_2, hP0_1, hsub_inv, abs_div, abs_of_pos hDD'_pos, div_le_iff₀ hDD'_pos, abs_sub_comm]
    exact hD_diff.trans ((le_mul_of_one_le_right (by positivity) hDD'_ge1))
  have hdp2_bd : |pr θ₂ 2 - pr θ₁ 2| ≤ (1 / 4 : ℝ) * η := by
    have hsum1 : pr θ₁ 0 + pr θ₁ 1 + pr θ₁ 2 = 1 := by
      have h := (vanillaCELoss_properties (vanillaLogits witness2Setting.model θ₁ (witness2X 0)) 0).2.1.2
      change ∑ c : Fin 3, pr θ₁ c = 1 at h; rwa [Fin.sum_univ_three] at h
    have hsum2 : pr θ₂ 0 + pr θ₂ 1 + pr θ₂ 2 = 1 := by
      have h := (vanillaCELoss_properties (vanillaLogits witness2Setting.model θ₂ (witness2X 0)) 0).2.1.2
      change ∑ c : Fin 3, pr θ₂ c = 1 at h; rwa [Fin.sum_univ_three] at h
    have heq : pr θ₂ 2 - pr θ₁ 2 = -(pr θ₂ 0 - pr θ₁ 0) - (pr θ₂ 1 - pr θ₁ 1) := by linarith [hsum1, hsum2]
    rw [heq, abs_le]
    have h0 := abs_le.mp hdp0_bd
    constructor <;> linarith [h0.1, h0.2, hdp1_bd.1, hdp1_bd.2, hη_pos]
  exact ⟨hdp0_bd, hdp1_bd, hdp2_bd⟩

end
end
end Paper.CoherentFitting
