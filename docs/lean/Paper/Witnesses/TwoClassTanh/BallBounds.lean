module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.Setup
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.BallBounds — `.tanh` Analytic Bounds & Local Ball Structure

Establishes elementary `Real.tanh` / `Real.exp 1` bounds (`tanh_abs_lt_one`, `tanh_mono`,
`tanh_deriv_quarter_on_unit`, `tanh_exp1_tight_10`, `tanh_href_bounds`) and proves
`TanhBallBounds` on `B(tanhTheta0, 1/6)`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Elementary `Real.tanh` & `Real.exp 1` Bounds -/

lemma tanh_abs_lt_one (z : ℝ) : |Real.tanh z| < 1 := by
  have hsq : Real.tanh z ^ 2 < 1 := by
    rw [Real.tanh_eq_sinh_div_cosh, div_pow,
      div_lt_one (pow_pos (Real.cosh_pos z) 2)]
    linarith [Real.cosh_sq_sub_sinh_sq z]
  by_contra h
  rw [not_lt] at h
  have h1 : (1 : ℝ) ≤ |Real.tanh z| ^ 2 := by nlinarith
  rw [sq_abs] at h1
  linarith

lemma tanh_eq_exp2 (x : ℝ) :
    Real.tanh x = (Real.exp (2 * x) - 1) / (Real.exp (2 * x) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.exp_neg]
  have hexp_pos : 0 < Real.exp x := Real.exp_pos x
  have h2x : Real.exp (2 * x) = Real.exp x * Real.exp x := by
    rw [show (2 : ℝ) * x = x + x by ring, Real.exp_add]
  have hden2 : (Real.exp x + (Real.exp x)⁻¹) / 2 ≠ 0 := by positivity
  rw [h2x]
  field_simp [hexp_pos.ne', hden2]

lemma tanh_mono {a b : ℝ} (hab : a ≤ b) : Real.tanh a ≤ Real.tanh b := by
  rw [tanh_eq_exp2 a, tanh_eq_exp2 b]
  have hda : 0 < Real.exp (2 * a) + 1 := by positivity
  have hdb : 0 < Real.exp (2 * b) + 1 := by positivity
  rw [div_le_div_iff₀ hda hdb]
  have hexp : Real.exp (2 * a) ≤ Real.exp (2 * b) := Real.exp_le_exp.mpr (by linarith)
  nlinarith

lemma tanh_pos_of_pos {z : ℝ} (hz : 0 < z) : 0 < Real.tanh z := by
  rw [tanh_eq_exp2 z]
  have hexp : 1 < Real.exp (2 * z) := Real.one_lt_exp_iff.mpr (by linarith)
  exact div_pos (by linarith) (by linarith)

lemma tanh_deriv_range (z : ℝ) : 0 < 1 - Real.tanh z ^ 2 ∧ 1 - Real.tanh z ^ 2 ≤ 1 := by
  have hlt := abs_lt.mp (tanh_abs_lt_one z)
  exact ⟨by nlinarith, by linarith [sq_nonneg (Real.tanh z)]⟩

lemma tanh_deriv_quarter_on_unit {z : ℝ} (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    (1 / 4 : ℝ) ≤ 1 - Real.tanh z ^ 2 := by
  have hdef : 1 - Real.tanh z ^ 2 = 1 / (Real.cosh z) ^ 2 := by
    have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
    rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]
    congr 1
    linarith [Real.cosh_sq_sub_sinh_sq z]
  have hcosh_le : Real.cosh z ≤ 2 := by
    rw [Real.cosh_eq]
    have h1 : Real.exp z ≤ Real.exp 1 := Real.exp_le_exp.mpr hz1
    have h2 : Real.exp (-z) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    linarith [tanh_exp_one_lt_three]
  have hcosh_sq : (Real.cosh z) ^ 2 ≤ 4 := by
    have hpos := (Real.cosh_pos z).le
    nlinarith
  rw [hdef, one_div, one_div]
  exact inv_anti₀ (pow_pos (Real.cosh_pos z) 2) hcosh_sq

lemma tanh_exp1_tight_10 :
    (2718281 / 1000000 : ℝ) ≤ Real.exp 1 ∧ Real.exp 1 ≤ (2718282 / 1000000 : ℝ) := by
  have hexp1_le : Real.exp 1 ≤ 2718282 / 1000000 := by
    have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 10) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp1_ge : (2718281 / 1000000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 10
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  exact ⟨hexp1_ge, hexp1_le⟩

noncomputable def tanhHref : ℝ := Real.tanh (1 / 2)
noncomputable def tanhSref : ℝ := 1 - tanhHref ^ 2

lemma tanh_href_bounds :
    (462117 / 1000000 : ℝ) ≤ tanhHref ∧ tanhHref ≤ (462118 / 1000000 : ℝ) ∧
    (786446 / 1000000 : ℝ) ≤ tanhSref ∧ tanhSref ≤ (786448 / 1000000 : ℝ) := by
  have he := tanh_exp1_tight_10
  have hdef : tanhHref = (Real.exp 1 - 1) / (Real.exp 1 + 1) := by
    dsimp [tanhHref]
    rw [tanh_eq_exp2, show (2 : ℝ) * (1 / 2) = 1 by norm_num]
  have hpos : 0 < Real.exp 1 + 1 := by linarith [he.1]
  have hh_lo : (462117 / 1000000 : ℝ) ≤ tanhHref := by
    rw [hdef, le_div_iff₀ hpos]
    nlinarith [he.1]
  have hh_hi : tanhHref ≤ (462118 / 1000000 : ℝ) := by
    rw [hdef, div_le_iff₀ hpos]
    nlinarith [he.2]
  have hs_lo : (786446 / 1000000 : ℝ) ≤ tanhSref := by
    dsimp [tanhSref]
    nlinarith [hh_lo, hh_hi]
  have hs_hi : tanhSref ≤ (786448 / 1000000 : ℝ) := by
    dsimp [tanhSref]
    nlinarith [hh_lo, hh_hi]
  exact ⟨hh_lo, hh_hi, hs_lo, hs_hi⟩

/-! ## Section 2: Closed-Form `.tanh` Local Ball Bounds on `B(tanhTheta0, 1/6)` -/

structure TanhBallBounds (θ : VanillaParams tanhSetting.model) : Prop where
  hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 4
  hb0_bd : ∀ j : Fin 2, 1 / 3 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 2 / 3
  hw1_0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 6 / 5
  hw1_1_bd : ∀ j : Fin 2, |(θ 1).W 1 j| ≤ 1 / 5
  hb1_diff : |(θ 1).b 0 - (θ 1).b 1| ≤ 2 / 5
  hd_bd : ∀ j : Fin 2, 3 / 5 ≤ tanhReadoutDiff θ j ∧ tanhReadoutDiff θ j ≤ 7 / 5
  hz0_bd : ∀ j u : Fin 2, 1 / 16 ≤ tanhZ0 θ j u ∧ tanhZ0 θ j u ≤ 15 / 16
  hh0_bd : ∀ j u : Fin 2, 0 < tanhH0 θ j u ∧ tanhH0 θ j u ≤ 1
  hs0_bd : ∀ j u : Fin 2, 1 / 4 ≤ tanhS0 θ j u ∧ tanhS0 θ j u ≤ 1
  hM_lt4 : ∀ u : Fin 2, tanhMargin θ u < 4
  hq_bd : ∀ u : Fin 2, 1 / 82 ≤ tanhQ θ u ∧ tanhQ θ u ≤ 1
  htrue_eq : ∀ u : Fin 2, tanhTrueMargin θ u = tanhMargin θ u
  hsoft1 : ∀ u : Fin 2,
    vanillaSoftmax (vanillaLogits tanhSetting.model θ (tanhX u)) 1 = tanhQ θ u
  hsoft0 : ∀ u : Fin 2,
    vanillaSoftmax (vanillaLogits tanhSetting.model θ (tanhX u)) 0 = 1 - tanhQ θ u
  hg0_W : ∀ u j : Fin 2,
    (vanillaSampleCEGrad tanhSetting u θ 0).W j 0 =
      -(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u * tanhX u 0
  hg0_b : ∀ u j : Fin 2,
    (vanillaSampleCEGrad tanhSetting u θ 0).b j =
      -(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u
  hg1_W0 : ∀ u j : Fin 2,
    (vanillaSampleCEGrad tanhSetting u θ 1).W 0 j = -(tanhQ θ u) * tanhH0 θ j u
  hg1_W1 : ∀ u j : Fin 2,
    (vanillaSampleCEGrad tanhSetting u θ 1).W 1 j = tanhQ θ u * tanhH0 θ j u
  hg1_b0 : ∀ u : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 1).b 0 = -(tanhQ θ u)
  hg1_b1 : ∀ u : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 1).b 1 = tanhQ θ u
  hgnorm : ∀ B : Fin 1 → Fin 2,
    ‖vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)‖ ≤ 10

lemma tanh_ball_bounds (θ : VanillaParams tanhSetting.model)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6) :
    TanhBallBounds θ := by
  have hw0_coord : ∀ j : Fin 2, |(θ 0).W j 0 - (tanhTheta0 0).W j 0| ≤ 1 / 6 := fun j =>
    tanhParam_coord_abs_le hball ⟨0, Sum.inl (j, 0)⟩
  have hb0_coord : ∀ j : Fin 2, |(θ 0).b j - (tanhTheta0 0).b j| ≤ 1 / 6 := fun j =>
    tanhParam_coord_abs_le hball ⟨0, Sum.inr j⟩
  have hw1_coord : ∀ c j : Fin 2, |(θ 1).W c j - (tanhTheta0 1).W c j| ≤ 1 / 6 := fun c j =>
    tanhParam_coord_abs_le hball ⟨1, Sum.inl (c, j)⟩
  have hb1_coord : ∀ c : Fin 2, |(θ 1).b c - (tanhTheta0 1).b c| ≤ 1 / 6 := fun c =>
    tanhParam_coord_abs_le hball ⟨1, Sum.inr c⟩
  have hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 4 := by
    intro j
    have hj := abs_le.mp (hw0_coord j)
    change -(1 / 6) ≤ (θ 0).W j 0 - (tanhTheta0 0).W j 0 ∧
      (θ 0).W j 0 - (tanhTheta0 0).W j 0 ≤ 1 / 6 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [tanhTheta0] at hj; norm_num at hj; rw [abs_le]; constructor <;> linarith
  have hb0_bd : ∀ j : Fin 2, 1 / 3 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 2 / 3 := by
    intro j
    have h0j : (tanhTheta0 0).b j = 1 / 2 := rfl
    have hj := abs_le.mp (hb0_coord j)
    change -(1 / 6) ≤ (θ 0).b j - (tanhTheta0 0).b j ∧
      (θ 0).b j - (tanhTheta0 0).b j ≤ 1 / 6 at hj
    rw [h0j] at hj
    constructor <;> linarith
  have hw1_0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 6 / 5 := by
    intro j
    have hj := abs_le.mp (hw1_coord 0 j)
    change -(1 / 6) ≤ (θ 1).W 0 j - (tanhTheta0 1).W 0 j ∧
      (θ 1).W 0 j - (tanhTheta0 1).W 0 j ≤ 1 / 6 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [tanhTheta0] at hj; norm_num at hj; constructor <;> linarith
  have hw1_1_bd : ∀ j : Fin 2, |(θ 1).W 1 j| ≤ 1 / 5 := by
    intro j
    have hj := abs_le.mp (hw1_coord 1 j)
    change -(1 / 6) ≤ (θ 1).W 1 j - (tanhTheta0 1).W 1 j ∧
      (θ 1).W 1 j - (tanhTheta0 1).W 1 j ≤ 1 / 6 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [tanhTheta0] at hj; norm_num at hj; rw [abs_le]; constructor <;> linarith
  have hb1_diff : |(θ 1).b 0 - (θ 1).b 1| ≤ 2 / 5 := by
    have h10 : (tanhTheta0 1).b 0 = 0 := rfl
    have h11 : (tanhTheta0 1).b 1 = 0 := rfl
    have h0 := abs_le.mp (hb1_coord 0)
    have h1 := abs_le.mp (hb1_coord 1)
    change -(1 / 6) ≤ (θ 1).b 0 - (tanhTheta0 1).b 0 ∧ (θ 1).b 0 - (tanhTheta0 1).b 0 ≤ 1 / 6 at h0
    change -(1 / 6) ≤ (θ 1).b 1 - (tanhTheta0 1).b 1 ∧ (θ 1).b 1 - (tanhTheta0 1).b 1 ≤ 1 / 6 at h1
    rw [h10, sub_zero] at h0
    rw [h11, sub_zero] at h1
    rw [abs_le]; constructor <;> linarith
  have hd_bd : ∀ j : Fin 2, 3 / 5 ≤ tanhReadoutDiff θ j ∧ tanhReadoutDiff θ j ≤ 7 / 5 := by
    intro j
    obtain ⟨h0a, h0b⟩ := hw1_0_bd j
    obtain ⟨h1a, h1b⟩ := abs_le.mp (hw1_1_bd j)
    dsimp [tanhReadoutDiff]; constructor <;> linarith
  have hx_bd : ∀ u : Fin 2, 1 ≤ tanhX u 0 ∧ tanhX u 0 ≤ 10001 / 10000 := by
    intro u; fin_cases u <;> dsimp [tanhX] <;> norm_num
  have hz0_bd : ∀ j u : Fin 2, 1 / 16 ≤ tanhZ0 θ j u ∧ tanhZ0 θ j u ≤ 15 / 16 := by
    intro j u
    obtain ⟨hwa, hwb⟩ := abs_le.mp (hw0_abs j)
    obtain ⟨hba, hbb⟩ := hb0_bd j
    obtain ⟨hxa, hxb⟩ := hx_bd u
    dsimp [tanhZ0]; constructor <;> nlinarith
  have hh0_bd : ∀ j u : Fin 2, 0 < tanhH0 θ j u ∧ tanhH0 θ j u ≤ 1 := fun j u =>
    ⟨tanh_pos_of_pos (lt_of_lt_of_le (by norm_num) (hz0_bd j u).1),
     (abs_lt.mp (tanh_abs_lt_one (tanhZ0 θ j u))).2.le⟩
  have hs0_bd : ∀ j u : Fin 2, 1 / 4 ≤ tanhS0 θ j u ∧ tanhS0 θ j u ≤ 1 := fun j u =>
    ⟨tanh_deriv_quarter_on_unit (le_trans (by norm_num) (hz0_bd j u).1)
       ((hz0_bd j u).2.trans (by norm_num)),
     (tanh_deriv_range (tanhZ0 θ j u)).2⟩
  have hM_lt4 : ∀ u : Fin 2, tanhMargin θ u < 4 := by
    intro u
    obtain ⟨hd0a, hd0b⟩ := hd_bd 0
    obtain ⟨hd1a, hd1b⟩ := hd_bd 1
    obtain ⟨hh0a, hh0b⟩ := hh0_bd 0 u
    obtain ⟨hh1a, hh1b⟩ := hh0_bd 1 u
    obtain ⟨_, hbb⟩ := abs_le.mp hb1_diff
    dsimp [tanhMargin]; nlinarith
  have hq_bd : ∀ u : Fin 2, 1 / 82 ≤ tanhQ θ u ∧ tanhQ θ u ≤ 1 := by
    intro u
    have hden_pos : (0 : ℝ) < 1 + Real.exp (tanhMargin θ u) := by positivity
    have hden_le : 1 + Real.exp (tanhMargin θ u) ≤ 82 := by
      have h1 : Real.exp (tanhMargin θ u) < Real.exp 4 := Real.exp_lt_exp.mpr (hM_lt4 u)
      linarith [tanh_exp_four_lt]
    dsimp [tanhQ]
    refine ⟨?_, ?_⟩
    · exact (by norm_num : (1 / 82 : ℝ) = (82 : ℝ)⁻¹).trans_le (inv_anti₀ hden_pos hden_le)
    · rw [inv_le_one₀ hden_pos]; linarith [Real.exp_pos (tanhMargin θ u)]
  have hpre0 : ∀ j u : Fin 2,
      vanillaPreactivations tanhSetting.model θ (tanhX u) 0 j = tanhZ0 θ j u := by
    intro j u
    dsimp [vanillaPreactivations, tanhZ0]
    change ∑ i : Fin 1, (θ 0).W j i * vanillaActivations tanhSetting.model θ (tanhX u) 0 i +
      (θ 0).b j = _
    rw [Fin.sum_univ_one, tanh_activations_0]
  have hact1 : ∀ j u : Fin 2,
      vanillaActivations tanhSetting.model θ (tanhX u) 1 j = tanhH0 θ j u := by
    intro j u
    rw [tanh_activations_1]
    have hz_eq : ((θ 0).W j ⬝ᵥ tanhX u) + (θ 0).b j = tanhZ0 θ j u := by
      change ∑ i : Fin 1, (θ 0).W j i * tanhX u i + (θ 0).b j = _
      rw [Fin.sum_univ_one]; rfl
    rw [hz_eq]; rfl
  have hlogits : ∀ u c : Fin 2,
      vanillaLogits tanhSetting.model θ (tanhX u) c =
        (θ 1).W c 0 * tanhH0 θ 0 u + (θ 1).W c 1 * tanhH0 θ 1 u + (θ 1).b c := by
    intro u c
    rw [tanh_activations_2]
    change ∑ i : Fin 2, (θ 1).W c i * vanillaActivations tanhSetting.model θ (tanhX u) 1 i +
      (θ 1).b c = _
    rw [Fin.sum_univ_two, hact1 0 u, hact1 1 u]
  have htrue_eq : ∀ u : Fin 2, tanhTrueMargin θ u = tanhMargin θ u := by
    intro u; dsimp [tanhTrueMargin, tanhMargin, tanhReadoutDiff]; rw [hlogits u 0, hlogits u 1]; ring
  have hsoft1 : ∀ u : Fin 2,
      vanillaSoftmax (vanillaLogits tanhSetting.model θ (tanhX u)) 1 = tanhQ θ u := by
    intro u
    set z0 := vanillaLogits tanhSetting.model θ (tanhX u) 0
    set z1 := vanillaLogits tanhSetting.model θ (tanhX u) 1
    have hdiff : z0 - z1 = tanhMargin θ u := htrue_eq u
    have hz0_eq : z0 = z1 + tanhMargin θ u := by linarith
    have he1_pos : 0 < Real.exp z1 := Real.exp_pos z1
    dsimp [vanillaSoftmax, tanhQ]
    change Real.exp z1 / ∑ k : Fin 2, Real.exp (vanillaLogits tanhSetting.model θ (tanhX u) k) = _
    rw [Fin.sum_univ_two]
    change Real.exp z1 / (Real.exp z0 + Real.exp z1) = (1 + Real.exp (tanhMargin θ u))⁻¹
    rw [hz0_eq, Real.exp_add]
    have hden_pos : (0 : ℝ) < 1 + Real.exp (tanhMargin θ u) := by positivity
    field_simp [he1_pos.ne', hden_pos.ne']; ring
  have hsoft0 : ∀ u : Fin 2,
      vanillaSoftmax (vanillaLogits tanhSetting.model θ (tanhX u)) 0 = 1 - tanhQ θ u := by
    intro u
    have hprops :=
      (vanillaCELoss_properties (vanillaLogits tanhSetting.model θ (tanhX u)) 0).2.1.2
    change ∑ c : Fin 2, vanillaSoftmax (vanillaLogits tanhSetting.model θ (tanhX u)) c = 1 at hprops
    rw [Fin.sum_univ_two, hsoft1 u] at hprops
    linarith
  have hgrad_all : ∀ (u j : Fin 2),
      (vanillaSampleCEGrad tanhSetting u θ 0).W j 0 =
        -(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u * tanhX u 0 ∧
      (vanillaSampleCEGrad tanhSetting u θ 0).b j =
        -(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u ∧
      (vanillaSampleCEGrad tanhSetting u θ 1).W 0 j = -(tanhQ θ u) * tanhH0 θ j u ∧
      (vanillaSampleCEGrad tanhSetting u θ 1).W 1 j = tanhQ θ u * tanhH0 θ j u := by
    intro u j
    let δ_out : Fin 2 → ℝ := vanillaCELogitGrad (vanillaLogits tanhSetting.model θ (tanhX u)) 0
    have hδ_out0 : δ_out 0 = -(tanhQ θ u) := by
      dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft0 u]; simp
    have hδ_out1 : δ_out 1 = tanhQ θ u := by
      dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft1 u]; simp
    have hsens1 : ∀ c : Fin 2,
        vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 1 c = δ_out c :=
      tanh_backprop_1 θ (tanhX u) δ_out
    have hsens0_j :
        vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 0 j =
          -(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u := by
      rw [tanh_backprop_0, hpre0 j u]
      have hderiv : tanhSetting.model.activation.deriv (tanhZ0 θ j u) = tanhS0 θ j u := rfl
      rw [hderiv, Matrix.mulVec_apply]
      dsimp [dotProduct]
      rw [Fin.sum_univ_two]
      simp only [hsens1 0, hsens1 1, hδ_out0, hδ_out1]
      dsimp [tanhReadoutDiff]; ring
    have hact0_0 : vanillaActivations tanhSetting.model θ (tanhX u) 0 0 = tanhX u 0 :=
      tanh_activations_0 θ (tanhX u) 0
    change vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 0 j *
        vanillaActivations tanhSetting.model θ (tanhX u) 0 0 = _ ∧
      vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 0 j = _ ∧
      vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 1 0 *
        vanillaActivations tanhSetting.model θ (tanhX u) 1 j = _ ∧
      vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 1 1 *
        vanillaActivations tanhSetting.model θ (tanhX u) 1 j = _
    rw [hsens0_j, hsens1 0, hsens1 1, hδ_out0, hδ_out1, hact0_0, hact1 j u]
    exact ⟨rfl, rfl, rfl, rfl⟩
  have hg1_b0 : ∀ u : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 1).b 0 = -(tanhQ θ u) := by
    intro u
    let δ_out : Fin 2 → ℝ := vanillaCELogitGrad (vanillaLogits tanhSetting.model θ (tanhX u)) 0
    change vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 1 0 = _
    rw [tanh_backprop_1]
    dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft0 u]; simp
  have hg1_b1 : ∀ u : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 1).b 1 = tanhQ θ u := by
    intro u
    let δ_out : Fin 2 → ℝ := vanillaCELogitGrad (vanillaLogits tanhSetting.model θ (tanhX u)) 0
    change vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) δ_out 1 1 = _
    rw [tanh_backprop_1]
    dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft1 u]; simp
  have hgnorm : ∀ B : Fin 1 → Fin 2,
      ‖vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)‖ ≤ 10 := by
    intro B
    set u := B 0
    have hq_abs : |tanhQ θ u| ≤ 1 := abs_le.mpr ⟨by linarith [(hq_bd u).1], (hq_bd u).2⟩
    have hq_neg_abs : |-(tanhQ θ u)| ≤ 1 := by rwa [abs_neg]
    have hx_abs : |tanhX u 0| ≤ 11 / 10 :=
      abs_le.mpr ⟨by linarith [(hx_bd u).1], by linarith [(hx_bd u).2]⟩
    have hd_abs : ∀ j : Fin 2, |tanhReadoutDiff θ j| ≤ 7 / 5 := fun j =>
      abs_le.mpr ⟨by linarith [(hd_bd j).1], by linarith [(hd_bd j).2]⟩
    have hh_abs : ∀ j : Fin 2, |tanhH0 θ j u| ≤ 1 := fun j =>
      abs_le.mpr ⟨by linarith [(hh0_bd j u).1], (hh0_bd j u).2⟩
    have hs_abs : ∀ j : Fin 2, |tanhS0 θ j u| ≤ 1 := fun j =>
      abs_le.mpr ⟨by linarith [(hs0_bd j u).1], (hs0_bd j u).2⟩
    have hw0_sq : ∀ j : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 0).W j 0 ^ 2 ≤ 9 := by
      intro j; rw [(hgrad_all u j).1]; refine witness_sq_le_nine ?_
      have hqd := witness_abs_mul_le hq_neg_abs (hd_abs j) (by norm_num)
      have hqds := witness_abs_mul_le hqd (hs_abs j) (by norm_num)
      exact (witness_abs_mul_le hqds hx_abs (by norm_num)).trans (by norm_num)
    have hb0_sq : ∀ j : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 0).b j ^ 2 ≤ 9 := by
      intro j; rw [(hgrad_all u j).2.1]; refine witness_sq_le_nine ?_
      have hqd := witness_abs_mul_le hq_neg_abs (hd_abs j) (by norm_num)
      exact (witness_abs_mul_le hqd (hs_abs j) (by norm_num)).trans (by norm_num)
    have hw10_sq : ∀ j : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 1).W 0 j ^ 2 ≤ 9 := by
      intro j; rw [(hgrad_all u j).2.2.1]; refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_neg_abs (hh_abs j) (by norm_num)).trans (by norm_num)
    have hw11_sq : ∀ j : Fin 2, (vanillaSampleCEGrad tanhSetting u θ 1).W 1 j ^ 2 ≤ 9 := by
      intro j; rw [(hgrad_all u j).2.2.2]; refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_abs (hh_abs j) (by norm_num)).trans (by norm_num)
    have hb10_sq : (vanillaSampleCEGrad tanhSetting u θ 1).b 0 ^ 2 ≤ 9 := by
      rw [hg1_b0 u]; exact witness_sq_le_nine (by rw [abs_neg]; exact hq_abs.trans (by norm_num))
    have hb11_sq : (vanillaSampleCEGrad tanhSetting u θ 1).b 1 ^ 2 ≤ 9 := by
      rw [hg1_b1 u]; exact witness_sq_le_nine (hq_abs.trans (by norm_num))
    have hnorm_sq :
        ‖vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)‖ ^ 2 ≤ 10 ^ 2 := by
      rw [tanh_euclid_norm_sq_eq, tanh_euclid_mb_0W B θ 0, tanh_euclid_mb_0W B θ 1,
        tanh_euclid_mb_0b B θ 0, tanh_euclid_mb_0b B θ 1,
        tanh_euclid_mb_1W B θ 0 0, tanh_euclid_mb_1W B θ 0 1,
        tanh_euclid_mb_1W B θ 1 0, tanh_euclid_mb_1W B θ 1 1,
        tanh_euclid_mb_1b B θ 0, tanh_euclid_mb_1b B θ 1]
      linarith [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
        hw10_sq 0, hw10_sq 1, hw11_sq 0, hw11_sq 1, hb10_sq, hb11_sq]
    exact le_of_sq_le_sq hnorm_sq (by norm_num)
  exact
    { hw0_abs, hb0_bd, hw1_0_bd, hw1_1_bd, hb1_diff, hd_bd, hz0_bd, hh0_bd, hs0_bd, hM_lt4,
      hq_bd, htrue_eq, hsoft1, hsoft0, hg0_W := fun u j => (hgrad_all u j).1,
      hg0_b := fun u j => (hgrad_all u j).2.1, hg1_W0 := fun u j => (hgrad_all u j).2.2.1,
      hg1_W1 := fun u j => (hgrad_all u j).2.2.2, hg1_b0, hg1_b1, hgnorm }

end
end
end Paper.CoherentFitting
