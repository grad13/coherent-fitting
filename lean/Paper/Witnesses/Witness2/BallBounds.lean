module

public import Paper.Witnesses.Witness2.Setup
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.BallBounds — Witness 2 Local Euclidean Ball Bounds (`Witness2BallBounds`)
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false
structure Witness2BallBounds (θ : VanillaParams witness2Setting.model) : Prop where
  hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 500
  hb0_bd : ∀ j : Fin 2, 149 / 500 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 151 / 500
  hw1_bd : ∀ (c : Fin 3) (j : Fin 2), |(θ 1).W c j - (witness2Theta0 1).W c j| ≤ 1 / 1000
  hb1_bd : ∀ c : Fin 3, |(θ 1).b c - (witness2Theta0 1).b c| ≤ 1 / 1000
  hz0_bd : ∀ (j : Fin 2) (u : Fin 4), 289 / 1000 ≤ witness2Z0 θ j u ∧ witness2Z0 θ j u ≤ 311 / 1000
  hlog_0 : ∀ u : Fin 4,
    976 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 0 ∧
    vanillaLogits witness2Setting.model θ (witness2X u) 0 ≤ 1024 / 1000
  hlog_1 : ∀ u : Fin 4,
    -3003 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 1 ∧
    vanillaLogits witness2Setting.model θ (witness2X u) 1 ≤ -2997 / 1000
  hlog_2 : ∀ u : Fin 4,
    -2025 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 2 ∧
    vanillaLogits witness2Setting.model θ (witness2X u) 2 ≤ -1975 / 1000
  hp1_bd : ∀ u : Fin 4,
    let p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
    16 / 1000 ≤ p 1 ∧ p 1 ≤ 19 / 1000
  hp2_bd : ∀ u : Fin 4,
    let p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
    42 / 1000 ≤ p 2 ∧ p 2 ≤ 50 / 1000
  hp0_bd : ∀ u : Fin 4,
    let p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
    932 / 1000 ≤ p 0 ∧ p 0 ≤ 942 / 1000
  hd0_neg_bd : ∀ (u : Fin 4) (j : Fin 2),
    let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
    let δ0 := (Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out) j
    if u = 3 then
      (if j = 0 then (43 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 51 / 1000
       else (45 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 53 / 1000)
    else
      (if j = 0 then (13 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 17 / 1000
       else (15 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 19 / 1000)
  hg_eq : ∀ (u : Fin 4),
    let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
    let δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
    (∀ j : Fin 2,
      (vanillaSampleCEGrad witness2Setting u θ 0).W j 0 = δ0 j * witness2X u 0 ∧
      (vanillaSampleCEGrad witness2Setting u θ 0).b j = δ0 j) ∧
    (∀ (c : Fin 3) (j : Fin 2),
      (vanillaSampleCEGrad witness2Setting u θ 1).W c j = δ_out c * witness2Z0 θ j u) ∧
    (∀ c : Fin 3, (vanillaSampleCEGrad witness2Setting u θ 1).b c = δ_out c)
  hgnorm : ∀ B : Fin 1 → Fin 4,
    ‖vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖ ≤ 3

private structure Witness2BallCore (θ : VanillaParams witness2Setting.model) : Prop where
  hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 500
  hb0_bd : ∀ j : Fin 2, 149 / 500 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 151 / 500
  hw1_bd : ∀ (c : Fin 3) (j : Fin 2), |(θ 1).W c j - (witness2Theta0 1).W c j| ≤ 1 / 1000
  hb1_bd : ∀ c : Fin 3, |(θ 1).b c - (witness2Theta0 1).b c| ≤ 1 / 1000
  hz0_bd : ∀ (j : Fin 2) (u : Fin 4), 289 / 1000 ≤ witness2Z0 θ j u ∧ witness2Z0 θ j u ≤ 311 / 1000
  hlog_0 : ∀ u : Fin 4,
    976 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 0 ∧
    vanillaLogits witness2Setting.model θ (witness2X u) 0 ≤ 1024 / 1000
  hlog_1 : ∀ u : Fin 4,
    -3003 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 1 ∧
    vanillaLogits witness2Setting.model θ (witness2X u) 1 ≤ -2997 / 1000
  hlog_2 : ∀ u : Fin 4,
    -2025 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 2 ∧
    vanillaLogits witness2Setting.model θ (witness2X u) 2 ≤ -1975 / 1000
  hp1_bd : ∀ u : Fin 4,
    let p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
    16 / 1000 ≤ p 1 ∧ p 1 ≤ 19 / 1000
  hp2_bd : ∀ u : Fin 4,
    let p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
    42 / 1000 ≤ p 2 ∧ p 2 ≤ 50 / 1000
  hp0_bd : ∀ u : Fin 4,
    let p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
    932 / 1000 ≤ p 0 ∧ p 0 ≤ 942 / 1000
  hd0_neg_bd : ∀ (u : Fin 4) (j : Fin 2),
    let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
    let δ0 := (Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out) j
    if u = 3 then
      (if j = 0 then (43 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 51 / 1000
       else (45 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 53 / 1000)
    else
      (if j = 0 then (13 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 17 / 1000
       else (15 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 19 / 1000)
  hg_eq : ∀ (u : Fin 4),
    let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
    let δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
    (∀ j : Fin 2,
      (vanillaSampleCEGrad witness2Setting u θ 0).W j 0 = δ0 j * witness2X u 0 ∧
      (vanillaSampleCEGrad witness2Setting u θ 0).b j = δ0 j) ∧
    (∀ (c : Fin 3) (j : Fin 2),
      (vanillaSampleCEGrad witness2Setting u θ 1).W c j = δ_out c * witness2Z0 θ j u) ∧
    (∀ c : Fin 3, (vanillaSampleCEGrad witness2Setting u θ 1).b c = δ_out c)

private lemma witness2_ball_core (θ : VanillaParams witness2Setting.model)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000) :
    Witness2BallCore θ := by
  have hcoord : ∀ idx : VanillaParamIdx witness2Setting.model,
      |(vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0) idx| ≤ 1 / 1000 :=
    witness2Param_coord_abs_le hball
  have hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 500 := by
    intro j
    have hj := abs_le.mp (hcoord ⟨0, Sum.inl (j, 0)⟩)
    change -(1 / 1000) ≤ (θ 0).W j 0 - (witness2Theta0 0).W j 0 ∧
      (θ 0).W j 0 - (witness2Theta0 0).W j 0 ≤ 1 / 1000 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witness2Theta0] at hj
      rw [abs_le]; constructor <;> linarith
  have hb0_bd : ∀ j : Fin 2, 149 / 500 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 151 / 500 := by
    intro j
    have hb0 : (witness2Theta0 0).b j = 3 / 10 := rfl
    have hj := abs_le.mp (hcoord ⟨0, Sum.inr j⟩)
    change -(1 / 1000) ≤ (θ 0).b j - (witness2Theta0 0).b j ∧
      (θ 0).b j - (witness2Theta0 0).b j ≤ 1 / 1000 at hj
    rw [hb0] at hj
    constructor <;> linarith
  have hw1_bd : ∀ (c : Fin 3) (j : Fin 2), |(θ 1).W c j - (witness2Theta0 1).W c j| ≤ 1 / 1000 :=
    fun c j => hcoord ⟨1, Sum.inl (c, j)⟩
  have hb1_bd : ∀ c : Fin 3, |(θ 1).b c - (witness2Theta0 1).b c| ≤ 1 / 1000 :=
    fun c => hcoord ⟨1, Sum.inr c⟩
  have hx_bd : ∀ u : Fin 4, 21 / 5 ≤ witness2X u 0 ∧ witness2X u 0 ≤ 21 / 5 + 2 / 10000 := by
    intro u
    fin_cases u <;> dsimp [witness2X] <;> norm_num
  have hz0_bd : ∀ (j : Fin 2) (u : Fin 4),
      289 / 1000 ≤ witness2Z0 θ j u ∧ witness2Z0 θ j u ≤ 311 / 1000 := by
    intro j u
    obtain ⟨hwa, hwb⟩ := abs_le.mp (hw0_abs j)
    obtain ⟨hba, hbb⟩ := hb0_bd j
    obtain ⟨hxa, hxb⟩ := hx_bd u
    dsimp [witness2Z0]
    constructor <;> nlinarith
  have hpre0 : ∀ (j : Fin 2) (u : Fin 4),
      vanillaPreactivations witness2Setting.model θ (witness2X u) 0 j = witness2Z0 θ j u := by
    intro j u
    dsimp [vanillaPreactivations, witness2Z0]
    change ∑ i : Fin 1, (θ 0).W j i * vanillaActivations witness2Setting.model θ (witness2X u) 0 i +
      (θ 0).b j = _
    rw [Fin.sum_univ_one, witness2_activations_0]
  have hact1 : ∀ (j : Fin 2) (u : Fin 4),
      vanillaActivations witness2Setting.model θ (witness2X u) 1 j = witness2Z0 θ j u := by
    intro j u
    rw [witness2_activations_1]
    have hz_eq : ((θ 0).W j ⬝ᵥ witness2X u) + (θ 0).b j = witness2Z0 θ j u := by
      change ∑ i : Fin 1, (θ 0).W j i * witness2X u i + (θ 0).b j = _
      rw [Fin.sum_univ_one]; rfl
    have hz_pos : 0 < witness2Z0 θ j u := lt_of_lt_of_le (by norm_num) (hz0_bd j u).1
    rw [hz_eq]
    exact max_eq_left hz_pos.le
  have hlogits_eq : ∀ (u : Fin 4) (c : Fin 3),
      vanillaLogits witness2Setting.model θ (witness2X u) c =
        (θ 1).W c 0 * witness2Z0 θ 0 u + (θ 1).W c 1 * witness2Z0 θ 1 u + (θ 1).b c := by
    intro u c
    rw [witness2_activations_2]
    change ∑ i : Fin 2, (θ 1).W c i * vanillaActivations witness2Setting.model θ (witness2X u) 1 i +
      (θ 1).b c = _
    rw [Fin.sum_univ_two, hact1 0 u, hact1 1 u]
  have hw1_box : ∀ (c : Fin 3) (j : Fin 2),
      |(θ 1).W c j - (witness2Theta0 1).W c j| ≤ 1 / 1000 := hw1_bd
  have hlog_0 : ∀ u : Fin 4,
      976 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 0 ∧
      vanillaLogits witness2Setting.model θ (witness2X u) 0 ≤ 1024 / 1000 := by
    intro u
    rw [hlogits_eq u 0]
    obtain ⟨w0a, w0b⟩ := abs_le.mp (hw1_box 0 0)
    obtain ⟨w1a, w1b⟩ := abs_le.mp (hw1_box 0 1)
    obtain ⟨b0a, b0b⟩ := abs_le.mp (hb1_bd 0)
    have h00 : (witness2Theta0 1).W 0 0 = 1 := rfl
    have h01 : (witness2Theta0 1).W 0 1 = 1 := rfl
    have hb0' : (witness2Theta0 1).b 0 = 2 / 5 := rfl
    rw [h00] at w0a w0b; rw [h01] at w1a w1b; rw [hb0'] at b0a b0b
    obtain ⟨z0a, z0b⟩ := hz0_bd 0 u
    obtain ⟨z1a, z1b⟩ := hz0_bd 1 u
    constructor <;> nlinarith
  have hlog_1 : ∀ u : Fin 4,
      -3003 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 1 ∧
      vanillaLogits witness2Setting.model θ (witness2X u) 1 ≤ -2997 / 1000 := by
    intro u
    rw [hlogits_eq u 1]
    obtain ⟨w0a, w0b⟩ := abs_le.mp (hw1_box 1 0)
    obtain ⟨w1a, w1b⟩ := abs_le.mp (hw1_box 1 1)
    obtain ⟨b1a, b1b⟩ := abs_le.mp (hb1_bd 1)
    have h10 : (witness2Theta0 1).W 1 0 = 1 / 20 := rfl
    have h11 : (witness2Theta0 1).W 1 1 = -(1 / 20) := rfl
    have hb1' : (witness2Theta0 1).b 1 = -3 := rfl
    rw [h10] at w0a w0b; rw [h11] at w1a w1b; rw [hb1'] at b1a b1b
    obtain ⟨z0a, z0b⟩ := hz0_bd 0 u
    obtain ⟨z1a, z1b⟩ := hz0_bd 1 u
    constructor <;> nlinarith
  have hlog_2 : ∀ u : Fin 4,
      -2025 / 1000 ≤ vanillaLogits witness2Setting.model θ (witness2X u) 2 ∧
      vanillaLogits witness2Setting.model θ (witness2X u) 2 ≤ -1975 / 1000 := by
    intro u
    rw [hlogits_eq u 2]
    obtain ⟨w0a, w0b⟩ := abs_le.mp (hw1_box 2 0)
    obtain ⟨w1a, w1b⟩ := abs_le.mp (hw1_box 2 1)
    obtain ⟨b2a, b2b⟩ := abs_le.mp (hb1_bd 2)
    have h20 : (witness2Theta0 1).W 2 0 = 129 / 125 + 1 / (6 * 10 ^ 13) := rfl
    have h21 : (witness2Theta0 1).W 2 1 = 129 / 125 := rfl
    have hb2' : (witness2Theta0 1).b 2 = -1637 / 625 := rfl
    rw [h20] at w0a w0b; rw [h21] at w1a w1b; rw [hb2'] at b2a b2b
    obtain ⟨z0a, z0b⟩ := hz0_bd 0 u
    obtain ⟨z1a, z1b⟩ := hz0_bd 1 u
    constructor <;> nlinarith
  have hexp := witness2_exp_bounds
  have hp_box : ∀ u : Fin 4,
      let p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
      (16 / 1000 ≤ p 1 ∧ p 1 ≤ 19 / 1000) ∧
      (42 / 1000 ≤ p 2 ∧ p 2 ≤ 50 / 1000) ∧
      (932 / 1000 ≤ p 0 ∧ p 0 ≤ 942 / 1000) := by
    intro u
    set z := vanillaLogits witness2Setting.model θ (witness2X u)
    set p := vanillaSoftmax z
    have he0_pos : 0 < Real.exp (z 0) := Real.exp_pos (z 0)
    have h1m0 : -4.05 ≤ z 1 - z 0 ∧ z 1 - z 0 ≤ -3.95 := by
      constructor <;> linarith [(hlog_0 u).1, (hlog_0 u).2, (hlog_1 u).1, (hlog_1 u).2]
    have h2m0 : -3.05 ≤ z 2 - z 0 ∧ z 2 - z 0 ≤ -2.95 := by
      constructor <;> linarith [(hlog_0 u).1, (hlog_0 u).2, (hlog_2 u).1, (hlog_2 u).2]
    set a1 := Real.exp (z 1 - z 0)
    set a2 := Real.exp (z 2 - z 0)
    have ha1_bd : (1 / 58 : ℝ) ≤ a1 ∧ a1 ≤ 1 / 51 :=
      ⟨hexp.1.trans (Real.exp_le_exp.mpr h1m0.1), (Real.exp_le_exp.mpr h1m0.2).trans hexp.2.1⟩
    have ha2_bd : (1 / 22 : ℝ) ≤ a2 ∧ a2 ≤ 1 / 19 :=
      ⟨hexp.2.2.1.trans (Real.exp_le_exp.mpr h2m0.1), (Real.exp_le_exp.mpr h2m0.2).trans hexp.2.2.2⟩
    set D : ℝ := 1 + a1 + a2
    have hD_bd : (1062 / 1000 : ℝ) ≤ D ∧ D ≤ 1073 / 1000 := by
      constructor <;> linarith [ha1_bd.1, ha1_bd.2, ha2_bd.1, ha2_bd.2]
    have hp0_eq : p 0 = 1 / D := by
      dsimp [p, vanillaSoftmax, D, a1, a2]
      rw [Fin.sum_univ_three]
      have hz1 : Real.exp (z 1) = Real.exp (z 0) * Real.exp (z 1 - z 0) := by
        rw [← Real.exp_add]; congr 1; ring
      have hz2 : Real.exp (z 2) = Real.exp (z 0) * Real.exp (z 2 - z 0) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [hz1, hz2]
      have hden_pos : 0 < 1 + Real.exp (z 1 - z 0) + Real.exp (z 2 - z 0) := by positivity
      field_simp [he0_pos.ne', hden_pos.ne']
    have hp1_eq : p 1 = a1 / D := by
      dsimp [p, vanillaSoftmax, D, a1, a2]
      rw [Fin.sum_univ_three]
      have hz1 : Real.exp (z 1) = Real.exp (z 0) * Real.exp (z 1 - z 0) := by
        rw [← Real.exp_add]; congr 1; ring
      have hz2 : Real.exp (z 2) = Real.exp (z 0) * Real.exp (z 2 - z 0) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [hz1, hz2]
      have hden_pos : 0 < 1 + Real.exp (z 1 - z 0) + Real.exp (z 2 - z 0) := by positivity
      field_simp [he0_pos.ne', hden_pos.ne']
    have hp2_eq : p 2 = a2 / D := by
      dsimp [p, vanillaSoftmax, D, a1, a2]
      rw [Fin.sum_univ_three]
      have hz1 : Real.exp (z 1) = Real.exp (z 0) * Real.exp (z 1 - z 0) := by
        rw [← Real.exp_add]; congr 1; ring
      have hz2 : Real.exp (z 2) = Real.exp (z 0) * Real.exp (z 2 - z 0) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [hz1, hz2]
      have hden_pos : 0 < 1 + Real.exp (z 1 - z 0) + Real.exp (z 2 - z 0) := by positivity
      field_simp [he0_pos.ne', hden_pos.ne']
    have hD_pos : 0 < D := by linarith [hD_bd.1]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
    · rw [hp1_eq, le_div_iff₀ hD_pos]; nlinarith [ha1_bd.1, hD_bd.2]
    · rw [hp1_eq, div_le_iff₀ hD_pos]; nlinarith [ha1_bd.2, hD_bd.1]
    · rw [hp2_eq, le_div_iff₀ hD_pos]; nlinarith [ha2_bd.1, hD_bd.2]
    · rw [hp2_eq, div_le_iff₀ hD_pos]; nlinarith [ha2_bd.2, hD_bd.1]
    · rw [hp0_eq, le_div_iff₀ hD_pos]; nlinarith [hD_bd.2]
    · rw [hp0_eq, div_le_iff₀ hD_pos]; nlinarith [hD_bd.1]
  have hd0_neg_bd : ∀ (u : Fin 4) (j : Fin 2),
      let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
      let δ0 := (Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out) j
      if u = 3 then
        (if j = 0 then (43 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 51 / 1000
         else (45 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 53 / 1000)
      else
        (if j = 0 then (13 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 17 / 1000
         else (15 / 1000 : ℝ) ≤ -δ0 ∧ -δ0 ≤ 19 / 1000) := by
    intro u j
    set p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X u))
    have hp_sum : p 0 + p 1 + p 2 = 1 := by
      have hp1 := (vanillaCELoss_properties (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)).2.1.2
      change ∑ c : Fin 3, p c = 1 at hp1
      rwa [Fin.sum_univ_three] at hp1
    obtain ⟨hp1a, hp1b⟩ := (hp_box u).1
    obtain ⟨hp2a, hp2b⟩ := (hp_box u).2.1
    obtain ⟨hp0a, hp0b⟩ := (hp_box u).2.2
    obtain ⟨w00a, w00b⟩ := abs_le.mp (hw1_box 0 j)
    obtain ⟨w10a, w10b⟩ := abs_le.mp (hw1_box 1 j)
    obtain ⟨w20a, w20b⟩ := abs_le.mp (hw1_box 2 j)
    have h0_eq : (witness2Theta0 1).W 0 j = 1 := rfl
    rw [h0_eq] at w00a w00b
    have h1_bd :
        (if j = 0 then (49 / 1000 : ℝ) else -51 / 1000) ≤ (θ 1).W 1 j ∧
        (θ 1).W 1 j ≤ (if j = 0 then (51 / 1000 : ℝ) else -49 / 1000) := by
      rcases witness_fin2_cases j with rfl | rfl
      · have h10 : (witness2Theta0 1).W 1 0 = 1 / 20 := rfl
        rw [h10] at w10a w10b
        simp only [↓reduceIte]
        constructor <;> linarith
      · have h11 : (witness2Theta0 1).W 1 1 = -(1 / 20) := rfl
        rw [h11] at w10a w10b
        simp only [Fin.reduceEq, ↓reduceIte]
        constructor <;> linarith
    have h2_bd : (1031 / 1000 : ℝ) ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ 103301 / 100000 := by
      rcases witness_fin2_cases j with rfl | rfl
      · have h20 : (witness2Theta0 1).W 2 0 = 129 / 125 + 1 / (6 * 10 ^ 13) := rfl
        rw [h20] at w20a w20b
        constructor <;> linarith
      · have h21 : (witness2Theta0 1).W 2 1 = 129 / 125 := rfl
        rw [h21] at w20a w20b
        constructor <;> linarith
    have hd0_expand :
        -(Matrix.mulVec (Matrix.transpose (θ 1).W)
            (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)) j) =
          -(vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u) 0 * (θ 1).W 0 j +
            vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u) 1 * (θ 1).W 1 j +
            vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u) 2 * (θ 1).W 2 j) := by
      rw [Matrix.mulVec_apply]
      dsimp [dotProduct]
      rw [Fin.sum_univ_three]
      ring
    dsimp only
    rw [hd0_expand]
    have hbox3 : ∀ (q0 q1 w0 w1 w2 w1lo w1hi : ℝ),
        932 / 1000 ≤ q0 → q0 ≤ 942 / 1000 →
        16 / 1000 ≤ q1 → q1 ≤ 19 / 1000 →
        -(1 / 1000) ≤ w0 - 1 → w0 - 1 ≤ 1 / 1000 →
        w1lo ≤ w1 → w1 ≤ w1hi →
        1031 / 1000 ≤ w2 → w2 ≤ 103301 / 100000 →
        ((w1lo = 49 / 1000 ∧ w1hi = 51 / 1000) →
          43 / 1000 ≤ -(q0 * w0 + q1 * w1 + -(q0 + q1) * w2) ∧
          -(q0 * w0 + q1 * w1 + -(q0 + q1) * w2) ≤ 51 / 1000) ∧
        ((w1lo = -51 / 1000 ∧ w1hi = -49 / 1000) →
          45 / 1000 ≤ -(q0 * w0 + q1 * w1 + -(q0 + q1) * w2) ∧
          -(q0 * w0 + q1 * w1 + -(q0 + q1) * w2) ≤ 53 / 1000) := by
      intro q0 q1 w0 w1 w2 w1lo w1hi hq0a hq0b hq1a hq1b hw0a hw0b hw1a hw1b hw2a hw2b
      refine ⟨fun ⟨hl, hh⟩ => ?_, fun ⟨hl, hh⟩ => ?_⟩ <;> subst hl hh <;>
        constructor <;> nlinarith only [hq0a, hq0b, hq1a, hq1b, hw0a, hw0b, hw1a, hw1b, hw2a, hw2b]
    have hbox0 : ∀ (q1 q2 w0 w1 w2 w1lo w1hi : ℝ),
        16 / 1000 ≤ q1 → q1 ≤ 19 / 1000 →
        42 / 1000 ≤ q2 → q2 ≤ 50 / 1000 →
        -(1 / 1000) ≤ w0 - 1 → w0 - 1 ≤ 1 / 1000 →
        w1lo ≤ w1 → w1 ≤ w1hi →
        1031 / 1000 ≤ w2 → w2 ≤ 103301 / 100000 →
        ((w1lo = 49 / 1000 ∧ w1hi = 51 / 1000) →
          13 / 1000 ≤ -(-(q1 + q2) * w0 + q1 * w1 + q2 * w2) ∧
          -(-(q1 + q2) * w0 + q1 * w1 + q2 * w2) ≤ 17 / 1000) ∧
        ((w1lo = -51 / 1000 ∧ w1hi = -49 / 1000) →
          15 / 1000 ≤ -(-(q1 + q2) * w0 + q1 * w1 + q2 * w2) ∧
          -(-(q1 + q2) * w0 + q1 * w1 + q2 * w2) ≤ 19 / 1000) := by
      intro q1 q2 w0 w1 w2 w1lo w1hi hq1a hq1b hq2a hq2b hw0a hw0b hw1a hw1b hw2a hw2b
      refine ⟨fun ⟨hl, hh⟩ => ?_, fun ⟨hl, hh⟩ => ?_⟩ <;> subst hl hh <;>
        constructor <;> nlinarith only [hq1a, hq1b, hq2a, hq2b, hw0a, hw0b, hw1a, hw1b, hw2a, hw2b]
    by_cases hu3 : u = 3
    · subst hu3
      simp only [↓reduceIte]
      have hy3 : witness2Y 3 = 2 := rfl
      rw [hy3]
      rw [show vanillaLogits witness2Model θ (witness2X 3) =
          vanillaLogits witness2Setting.model θ (witness2X 3) from rfl]
      dsimp only [p] at hp_sum
      have hd0 : vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 3)) 2 0 = p 0 := by
        simp [vanillaCELogitGrad, p]
      have hd1 : vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 3)) 2 1 = p 1 := by
        simp [vanillaCELogitGrad, p]
      have hd2 : vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X 3)) 2 2 = p 2 - 1 := by
        simp [vanillaCELogitGrad, p]
      rw [hd0, hd1, hd2]
      have h2mp2 : p 2 - 1 = -(p 0 + p 1) := by linarith only [hp_sum]
      rw [h2mp2]
      rcases witness_fin2_cases j with rfl | rfl
      · simp only [↓reduceIte] at h1_bd ⊢
        exact (hbox3 (p 0) (p 1) ((θ 1).W 0 0) ((θ 1).W 1 0) ((θ 1).W 2 0)
          (49 / 1000) (51 / 1000) hp0a hp0b hp1a hp1b w00a w00b h1_bd.1 h1_bd.2
          h2_bd.1 h2_bd.2).1 ⟨rfl, rfl⟩
      · simp only [Fin.reduceEq, ↓reduceIte] at h1_bd ⊢
        exact (hbox3 (p 0) (p 1) ((θ 1).W 0 1) ((θ 1).W 1 1) ((θ 1).W 2 1)
          (-51 / 1000) (-49 / 1000) hp0a hp0b hp1a hp1b w00a w00b h1_bd.1 h1_bd.2
          h2_bd.1 h2_bd.2).2 ⟨rfl, rfl⟩
    · simp only [hu3, ↓reduceIte]
      have hy : witness2Y u = 0 := by dsimp [witness2Y]; simp [hu3]
      rw [hy]
      rw [show vanillaLogits witness2Model θ (witness2X u) =
          vanillaLogits witness2Setting.model θ (witness2X u) from rfl]
      dsimp only [p] at hp_sum
      have hd0 : vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) 0 0 = p 0 - 1 := by
        simp [vanillaCELogitGrad, p]
      have hd1 : vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) 0 1 = p 1 := by
        simp [vanillaCELogitGrad, p]
      have hd2 : vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) 0 2 = p 2 := by
        simp [vanillaCELogitGrad, p]
      rw [hd0, hd1, hd2]
      have h1mp0 : p 0 - 1 = -(p 1 + p 2) := by linarith only [hp_sum]
      rw [h1mp0]
      rcases witness_fin2_cases j with rfl | rfl
      · simp only [↓reduceIte] at h1_bd ⊢
        exact (hbox0 (p 1) (p 2) ((θ 1).W 0 0) ((θ 1).W 1 0) ((θ 1).W 2 0)
          (49 / 1000) (51 / 1000) hp1a hp1b hp2a hp2b w00a w00b h1_bd.1 h1_bd.2
          h2_bd.1 h2_bd.2).1 ⟨rfl, rfl⟩
      · simp only [Fin.reduceEq, ↓reduceIte] at h1_bd ⊢
        exact (hbox0 (p 1) (p 2) ((θ 1).W 0 1) ((θ 1).W 1 1) ((θ 1).W 2 1)
          (-51 / 1000) (-49 / 1000) hp1a hp1b hp2a hp2b w00a w00b h1_bd.1 h1_bd.2
          h2_bd.1 h2_bd.2).2 ⟨rfl, rfl⟩
  have hg_eq : ∀ u : Fin 4,
      let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
      let δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
      (∀ j : Fin 2,
        (vanillaSampleCEGrad witness2Setting u θ 0).W j 0 = δ0 j * witness2X u 0 ∧
        (vanillaSampleCEGrad witness2Setting u θ 0).b j = δ0 j) ∧
      (∀ (c : Fin 3) (j : Fin 2),
        (vanillaSampleCEGrad witness2Setting u θ 1).W c j = δ_out c * witness2Z0 θ j u) ∧
      (∀ c : Fin 3, (vanillaSampleCEGrad witness2Setting u θ 1).b c = δ_out c) := by
    intro u
    let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
    have hsens1 : ∀ c : Fin 3,
        vanillaBackpropSensitivities witness2Setting.model θ (witness2X u) δ_out 1 c = δ_out c :=
      witness2_backprop_1 θ (witness2X u) δ_out
    have hsens0 : ∀ j : Fin 2,
        vanillaBackpropSensitivities witness2Setting.model θ (witness2X u) δ_out 0 j =
          (Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out) j := by
      intro j
      rw [witness2_backprop_0, hpre0 j u]
      have hz_pos : 0 < witness2Z0 θ j u := lt_of_lt_of_le (by norm_num) (hz0_bd j u).1
      have hderiv : witness2Setting.model.activation.deriv (witness2Z0 θ j u) = 1 := by
        change (if 0 < witness2Z0 θ j u then (1 : ℝ) else 0) = 1
        simp only [hz_pos, ↓reduceIte]
      rw [hderiv, one_mul]
      have hvec : vanillaBackpropSensitivities witness2Setting.model θ (witness2X u) δ_out 1 = δ_out := by
        ext c; exact hsens1 c
      rw [hvec]
    have hact0 : vanillaActivations witness2Setting.model θ (witness2X u) 0 0 = witness2X u 0 :=
      witness2_activations_0 θ (witness2X u) 0
    refine ⟨fun j => ⟨?_, ?_⟩, fun c j => ?_, fun c => ?_⟩
    · change vanillaBackpropSensitivities witness2Setting.model θ (witness2X u) δ_out 0 j *
        vanillaActivations witness2Setting.model θ (witness2X u) 0 0 = _
      rw [hsens0 j, hact0]
    · change vanillaBackpropSensitivities witness2Setting.model θ (witness2X u) δ_out 0 j = _
      exact hsens0 j
    · change vanillaBackpropSensitivities witness2Setting.model θ (witness2X u) δ_out 1 c *
        vanillaActivations witness2Setting.model θ (witness2X u) 1 j = _
      rw [hsens1 c, hact1 j u]
    · change vanillaBackpropSensitivities witness2Setting.model θ (witness2X u) δ_out 1 c = _
      exact hsens1 c
  exact ⟨hw0_abs, hb0_bd, hw1_bd, hb1_bd, hz0_bd, hlog_0, hlog_1, hlog_2,
    fun u => (hp_box u).1, fun u => (hp_box u).2.1, fun u => (hp_box u).2.2,
    hd0_neg_bd, hg_eq⟩

lemma witness2_ball_bounds (θ : VanillaParams witness2Setting.model)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000) :
    Witness2BallBounds θ := by
  have hc := witness2_ball_core θ hball
  have hx_bd : ∀ u : Fin 4, 21 / 5 ≤ witness2X u 0 ∧ witness2X u 0 ≤ 21 / 5 + 2 / 10000 :=
    witness2X_bounds
  have hgnorm : ∀ B : Fin 1 → Fin 4,
      ‖vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖ ≤ 3 := by
    intro B
    set u := B 0
    have hg := hc.hg_eq u
    set δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
    set δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
    have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
    have hmb_0W : ∀ j : Fin 2,
        vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩ =
          (vanillaSampleCEGrad witness2Setting u θ 0).W j 0 := fun j => by
      change (vanillaMiniBatchCEGrad witness2Setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).W j 0 = _
      rw [hθ_rt]; exact witness2_mb_0W B θ j
    have hmb_0b : ∀ j : Fin 2,
        vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ =
          (vanillaSampleCEGrad witness2Setting u θ 0).b j := fun j => by
      change (vanillaMiniBatchCEGrad witness2Setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).b j = _
      rw [hθ_rt]; exact witness2_mb_0b B θ j
    have hmb_1W : ∀ (c : Fin 3) (j : Fin 2),
        vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩ =
          (vanillaSampleCEGrad witness2Setting u θ 1).W c j := fun c j => by
      change (vanillaMiniBatchCEGrad witness2Setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) 1).W c j = _
      rw [hθ_rt]; exact witness2_mb_1W B θ c j
    have hmb_1b : ∀ c : Fin 3,
        vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨1, Sum.inr c⟩ =
          (vanillaSampleCEGrad witness2Setting u θ 1).b c := fun c => by
      change (vanillaMiniBatchCEGrad witness2Setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) 1).b c = _
      rw [hθ_rt]; exact witness2_mb_1b B θ c
    have hd0_abs : ∀ j : Fin 2, |δ0 j| ≤ 1 / 5 := fun j => by
      have h := hc.hd0_neg_bd u j
      dsimp only at h
      dsimp only [δ0, δ_out]
      by_cases hu3 : u = 3
      · rw [hu3] at h ⊢
        simp only [↓reduceIte] at h
        rcases witness_fin2_cases j with rfl | rfl
        · simp only [↓reduceIte] at h; rw [abs_le]; constructor <;> linarith only [h.1, h.2]
        · simp only [Fin.reduceEq, ↓reduceIte] at h; rw [abs_le]; constructor <;> linarith only [h.1, h.2]
      · have hy : witness2Y u = 0 := by dsimp [witness2Y]; simp [hu3]
        simp only [hu3, ↓reduceIte] at h
        rw [hy] at h ⊢
        rcases witness_fin2_cases j with rfl | rfl
        · simp only [↓reduceIte] at h; rw [abs_le]; constructor <;> linarith only [h.1, h.2]
        · simp only [Fin.reduceEq, ↓reduceIte] at h; rw [abs_le]; constructor <;> linarith only [h.1, h.2]
    have hx_abs : |witness2X u 0| ≤ 9 / 2 := by
      have h := hx_bd u; rw [abs_le]; constructor <;> linarith only [h.1, h.2]
    have hz_abs : ∀ j : Fin 2, |witness2Z0 θ j u| ≤ 1 / 2 := fun j => by
      have h := hc.hz0_bd j u; rw [abs_le]; constructor <;> linarith only [h.1, h.2]
    have hdout_abs : ∀ c : Fin 3, |δ_out c| ≤ 1 := fun c =>
      vanillaCELogitGrad_abs_le_one
        (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u) c
    have hdout_sq : δ_out 0 ^ 2 + δ_out 1 ^ 2 + δ_out 2 ^ 2 ≤ 2 := by
      have h : ∑ c : Fin 3, δ_out c ^ 2 ≤ 2 := vanillaCELogitGrad_sq_sum_le_two
        (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u)
      rwa [Fin.sum_univ_three] at h
    have hw0_sq : ∀ j : Fin 2, (δ0 j * witness2X u 0) ^ 2 ≤ 1 := by
      intro j
      have habs : |δ0 j * witness2X u 0| ≤ 1 :=
        (witness_abs_mul_le (hd0_abs j) hx_abs (by norm_num)).trans (by norm_num)
      simpa only [sq_abs] using (pow_le_pow_left₀ (abs_nonneg _) habs 2).trans_eq (by norm_num)
    have hb0_sq : ∀ j : Fin 2, (δ0 j) ^ 2 ≤ 1 / 25 := fun j => by
      simpa only [sq_abs] using (pow_le_pow_left₀ (abs_nonneg _) (hd0_abs j) 2).trans_eq (by norm_num)
    have hw1_sq : ∀ (c : Fin 3) (j : Fin 2), (δ_out c * witness2Z0 θ j u) ^ 2 ≤ 1 / 4 := by
      intro c j
      have habs : |δ_out c * witness2Z0 θ j u| ≤ 1 / 2 :=
        (witness_abs_mul_le (hdout_abs c) (hz_abs j) (by norm_num)).trans (by norm_num)
      simpa only [sq_abs] using (pow_le_pow_left₀ (abs_nonneg _) habs 2).trans_eq (by norm_num)
    have hnorm_sq :
        ‖vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖ ^ 2 ≤ 9 := by
      rw [witness2_euclid_norm_sq_eq]
      rw [hmb_0W 0, hmb_0W 1, hmb_0b 0, hmb_0b 1,
        hmb_1W 0 0, hmb_1W 0 1, hmb_1W 1 0, hmb_1W 1 1, hmb_1W 2 0, hmb_1W 2 1,
        hmb_1b 0, hmb_1b 1, hmb_1b 2]
      rw [(hg.1 0).1, (hg.1 1).1, (hg.1 0).2, (hg.1 1).2,
        hg.2.1 0 0, hg.2.1 0 1, hg.2.1 1 0, hg.2.1 1 1, hg.2.1 2 0, hg.2.1 2 1,
        hg.2.2 0, hg.2.2 1, hg.2.2 2]
      linarith only [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
        hw1_sq 0 0, hw1_sq 0 1, hw1_sq 1 0, hw1_sq 1 1, hw1_sq 2 0, hw1_sq 2 1, hdout_sq]
    exact le_of_sq_le_sq (hnorm_sq.trans_eq (by norm_num)) (by norm_num)
  exact ⟨hc.hw0_abs, hc.hb0_bd, hc.hw1_bd, hc.hb1_bd, hc.hz0_bd, hc.hlog_0, hc.hlog_1, hc.hlog_2,
    hc.hp1_bd, hc.hp2_bd, hc.hp0_bd, hc.hd0_neg_bd, hc.hg_eq, hgnorm⟩

lemma Witness2BallBounds.δ0_abs {θ : VanillaParams witness2Setting.model}
    (hp : Witness2BallBounds θ) (u : Fin 4) (j : Fin 2) :
    |(Matrix.mulVec (Matrix.transpose (θ 1).W)
        (vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X u)) (witness2Y u))) j| ≤
      if u = 3 then 80 / 1000 else 1 / 50 := by
  have h := hp.hd0_neg_bd u j
  dsimp only at h
  by_cases hu3 : u = 3
  · subst hu3
    simp only [↓reduceIte] at h ⊢
    rcases witness_fin2_cases j with rfl | rfl
    · simp only [↓reduceIte] at h; rw [abs_le]; constructor <;> linarith
    · simp only [Fin.reduceEq, ↓reduceIte] at h; rw [abs_le]; constructor <;> linarith
  · have hy : witness2Y u = 0 := by dsimp [witness2Y]; simp [hu3]
    simp only [hu3, ↓reduceIte] at h ⊢
    rw [hy] at h ⊢
    rcases witness_fin2_cases j with rfl | rfl
    · simp only [↓reduceIte] at h; rw [abs_le]; constructor <;> linarith
    · simp only [Fin.reduceEq, ↓reduceIte] at h; rw [abs_le]; constructor <;> linarith

end
end
end Paper.CoherentFitting
