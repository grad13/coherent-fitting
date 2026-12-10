module

public import Paper.Witnesses.ThreeClassNoisyReLU.BallBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.StepMarginCases — Step Invariance & Case-3 Margin Helpers
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness2_step_stays_in_larger_ball
    (θ : VanillaParams witness2Setting.model)
    (B : Fin 1 → Fin 4)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000) :
    ‖vanillaParamsToEuclid (vanillaCESGDStep witness2Setting B θ) -
      vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000 := by
  have hgnorm := (witness2_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
  have hstep_eq :
      vanillaParamsToEuclid (vanillaCESGDStep witness2Setting B θ) =
        vanillaParamsToEuclid θ -
          witness2Setting.opt.η •
            vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) := by
    ext ⟨i, idx⟩; cases idx <;> rfl
  rw [hstep_eq, sub_right_comm]
  calc ‖(vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0) -
        witness2Setting.opt.η •
          vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖
      ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ +
          ‖witness2Setting.opt.η •
            vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖ :=
        norm_sub_le _ _
    _ = ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ +
          witness2Setting.opt.η *
            ‖vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖ := by
        rw [norm_smul, Real.norm_eq_abs,
          abs_of_pos (by dsimp [witness2Setting, witness2Opt]; norm_num)]
    _ ≤ 1 / 2000 + witness2Setting.opt.η * 3 := by
        gcongr
    _ ≤ 1 / 1000 := by
        dsimp [witness2Setting, witness2Opt]; norm_num

structure Witness2StepDiffSetup
    (θ : VanillaParams witness2Setting.model) (B : Fin 1 → Fin 4) : Prop where
  hxx_bd : ∀ u : Fin 4,
    1864 / 100 ≤ witness2X (B 0) 0 * witness2X u 0 + 1 ∧
    witness2X (B 0) 0 * witness2X u 0 + 1 ≤ 1865 / 100
  hzz_bd : ∀ u : Fin 4,
    116 / 100 ≤ witness2Z0 θ 0 (B 0) * witness2Z0 θ 0 u + witness2Z0 θ 1 (B 0) * witness2Z0 θ 1 u + 1 ∧
    witness2Z0 θ 0 (B 0) * witness2Z0 θ 0 u + witness2Z0 θ 1 (B 0) * witness2Z0 θ 1 u + 1 ≤ 120 / 100
  hdiff_pt : ∀ (c₁ c₂ : Fin 3) (u : Fin 4),
    let θ' := vanillaCESGDStep witness2Setting B θ
    let η := witness2Setting.opt.η
    let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0))
    let δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
    (vanillaLogits witness2Setting.model θ' (witness2X u) c₁ -
      vanillaLogits witness2Setting.model θ' (witness2X u) c₂) -
    (vanillaLogits witness2Setting.model θ (witness2X u) c₁ -
      vanillaLogits witness2Setting.model θ (witness2X u) c₂) =
    η * (-(δ0 0) * ((θ 1).W c₁ 0 - (θ 1).W c₂ 0) * (witness2X (B 0) 0 * witness2X u 0 + 1) +
      -(δ0 1) * ((θ 1).W c₁ 1 - (θ 1).W c₂ 1) * (witness2X (B 0) 0 * witness2X u 0 + 1) +
      (δ_out c₂ - δ_out c₁) *
        (witness2Z0 θ 0 (B 0) * witness2Z0 θ 0 u + witness2Z0 θ 1 (B 0) * witness2Z0 θ 1 u + 1)) +
    η ^ 2 * ((δ_out c₁ - δ_out c₂) *
      (δ0 0 * witness2Z0 θ 0 (B 0) * (witness2X (B 0) 0 * witness2X u 0 + 1) +
        δ0 1 * witness2Z0 θ 1 (B 0) * (witness2X (B 0) 0 * witness2X u 0 + 1)))
  hη2_bd : ∀ (u : Fin 4) (c₁ c₂ : Fin 3),
    let η := witness2Setting.opt.η
    let δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0))
    let δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
    |η * ((δ_out c₁ - δ_out c₂) *
      (δ0 0 * witness2Z0 θ 0 (B 0) * (witness2X (B 0) 0 * witness2X u 0 + 1) +
        δ0 1 * witness2Z0 θ 1 (B 0) * (witness2X (B 0) 0 * witness2X u 0 + 1)))| ≤ 1 / 1000
  hw01_bd : ∀ j : Fin 2,
    (if j = 0 then (948 / 1000 : ℝ) else 1048 / 1000) ≤ (θ 1).W 0 j - (θ 1).W 1 j ∧
    (θ 1).W 0 j - (θ 1).W 1 j ≤ (if j = 0 then (952 / 1000 : ℝ) else 1052 / 1000)
  hw20_0 : (30 / 1000 : ℝ) ≤ (θ 1).W 2 0 - (θ 1).W 0 0 ∧ (θ 1).W 2 0 - (θ 1).W 0 0 ≤ 35 / 1000
  hw20_1 : (30 / 1000 : ℝ) ≤ (θ 1).W 2 1 - (θ 1).W 0 1 ∧ (θ 1).W 2 1 - (θ 1).W 0 1 ≤ 34 / 1000

lemma witness2_step_diff_setup
    (θ : VanillaParams witness2Setting.model)
    (B : Fin 1 → Fin 4)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000) :
    Witness2StepDiffSetup θ B := by
  set θ' := vanillaCESGDStep witness2Setting B θ
  set η := witness2Setting.opt.η
  set uB := B 0
  have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
  have hp' := witness2_ball_bounds θ' (witness2_step_stays_in_larger_ball θ B hball)
  set δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X uB)) (witness2Y uB)
  set δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
  have hg := hp.hg_eq uB
  have hstep_w0 : ∀ j : Fin 2, (θ' 0).W j 0 = (θ 0).W j 0 - η * (δ0 j * witness2X uB 0) := fun j => by
    change (θ 0).W j 0 - η * (vanillaMiniBatchCEGrad witness2Setting B θ 0).W j 0 = _
    rw [witness2_mb_0W B θ j, (hg.1 j).1]
  have hstep_b0 : ∀ j : Fin 2, (θ' 0).b j = (θ 0).b j - η * δ0 j := fun j => by
    change (θ 0).b j - η * (vanillaMiniBatchCEGrad witness2Setting B θ 0).b j = _
    rw [witness2_mb_0b B θ j, (hg.1 j).2]
  have hstep_w1 : ∀ (c : Fin 3) (j : Fin 2),
      (θ' 1).W c j = (θ 1).W c j - η * (δ_out c * witness2Z0 θ j uB) := fun c j => by
    change (θ 1).W c j - η * (vanillaMiniBatchCEGrad witness2Setting B θ 1).W c j = _
    rw [witness2_mb_1W B θ c j, hg.2.1 c j]
  have hstep_b1 : ∀ c : Fin 3, (θ' 1).b c = (θ 1).b c - η * δ_out c := fun c => by
    change (θ 1).b c - η * (vanillaMiniBatchCEGrad witness2Setting B θ 1).b c = _
    rw [witness2_mb_1b B θ c, hg.2.2 c]
  have hact1 : ∀ (ϑ : VanillaParams witness2Setting.model) (hϑ : Witness2BallBounds ϑ)
      (u : Fin 4) (c : Fin 3),
      vanillaLogits witness2Setting.model ϑ (witness2X u) c =
        (ϑ 1).W c 0 * witness2Z0 ϑ 0 u + (ϑ 1).W c 1 * witness2Z0 ϑ 1 u + (ϑ 1).b c := by
    intro ϑ hϑ u c
    rw [witness2_activations_2]
    change ∑ i : Fin 2, (ϑ 1).W c i * vanillaActivations witness2Setting.model ϑ (witness2X u) 1 i +
      (ϑ 1).b c = _
    have hact_j : ∀ j : Fin 2,
        vanillaActivations witness2Setting.model ϑ (witness2X u) 1 j = witness2Z0 ϑ j u := fun j => by
      rw [witness2_activations_1]
      have hz_eq : ((ϑ 0).W j ⬝ᵥ witness2X u) + (ϑ 0).b j = witness2Z0 ϑ j u := by
        change ∑ i : Fin 1, (ϑ 0).W j i * witness2X u i + (ϑ 0).b j = _
        rw [Fin.sum_univ_one]; rfl
      rw [hz_eq]
      exact max_eq_left (lt_of_lt_of_le (by norm_num) (hϑ.hz0_bd j u).1).le
    rw [Fin.sum_univ_two, hact_j 0, hact_j 1]
  have hdiff_pt : ∀ (c₁ c₂ : Fin 3) (u : Fin 4),
      (vanillaLogits witness2Setting.model θ' (witness2X u) c₁ -
        vanillaLogits witness2Setting.model θ' (witness2X u) c₂) -
      (vanillaLogits witness2Setting.model θ (witness2X u) c₁ -
        vanillaLogits witness2Setting.model θ (witness2X u) c₂) =
      η * (-(δ0 0) * ((θ 1).W c₁ 0 - (θ 1).W c₂ 0) * (witness2X uB 0 * witness2X u 0 + 1) +
        -(δ0 1) * ((θ 1).W c₁ 1 - (θ 1).W c₂ 1) * (witness2X uB 0 * witness2X u 0 + 1) +
        (δ_out c₂ - δ_out c₁) *
          (witness2Z0 θ 0 uB * witness2Z0 θ 0 u + witness2Z0 θ 1 uB * witness2Z0 θ 1 u + 1)) +
      η ^ 2 * ((δ_out c₁ - δ_out c₂) *
        (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
          δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1))) := by
    intro c₁ c₂ u
    rw [hact1 θ' hp' u c₁, hact1 θ' hp' u c₂, hact1 θ hp u c₁, hact1 θ hp u c₂]
    have hz' : ∀ j : Fin 2, witness2Z0 θ' j u =
        witness2Z0 θ j u - η * (δ0 j * (witness2X uB 0 * witness2X u 0 + 1)) := fun j => by
      dsimp [witness2Z0]
      rw [hstep_w0 j, hstep_b0 j]
      ring
    rw [hz' 0, hz' 1, hstep_w1 c₁ 0, hstep_w1 c₁ 1, hstep_w1 c₂ 0, hstep_w1 c₂ 1,
      hstep_b1 c₁, hstep_b1 c₂]
    ring
  have hx_bd := witness2X_bounds
  have hxx_bd : ∀ u : Fin 4,
      1864 / 100 ≤ witness2X uB 0 * witness2X u 0 + 1 ∧
      witness2X uB 0 * witness2X u 0 + 1 ≤ 1865 / 100 := fun u => by
    obtain ⟨ha1, hb1⟩ := hx_bd uB
    obtain ⟨ha2, hb2⟩ := hx_bd u
    constructor
    · have hm := mul_le_mul ha1 ha2 (by norm_num) (by linarith only [ha1])
      linarith only [hm]
    · have hm := mul_le_mul hb1 hb2 (by linarith only [ha2]) (by norm_num)
      linarith only [hm]
  have hzz_bd : ∀ u : Fin 4,
      116 / 100 ≤ witness2Z0 θ 0 uB * witness2Z0 θ 0 u + witness2Z0 θ 1 uB * witness2Z0 θ 1 u + 1 ∧
      witness2Z0 θ 0 uB * witness2Z0 θ 0 u + witness2Z0 θ 1 uB * witness2Z0 θ 1 u + 1 ≤ 120 / 100 := fun u => by
    obtain ⟨a0, b0⟩ := hp.hz0_bd 0 uB; obtain ⟨c0, d0⟩ := hp.hz0_bd 0 u
    obtain ⟨a1, b1⟩ := hp.hz0_bd 1 uB; obtain ⟨c1, d1⟩ := hp.hz0_bd 1 u
    constructor
    · have hm0 := mul_le_mul a0 c0 (by norm_num) (by linarith only [a0])
      have hm1 := mul_le_mul a1 c1 (by norm_num) (by linarith only [a1])
      linarith only [hm0, hm1]
    · have hm0 := mul_le_mul b0 d0 (by linarith only [c0]) (by norm_num)
      have hm1 := mul_le_mul b1 d1 (by linarith only [c1]) (by norm_num)
      linarith only [hm0, hm1]
  have hη2_bd : ∀ (u : Fin 4) (c₁ c₂ : Fin 3),
      |η * ((δ_out c₁ - δ_out c₂) *
        (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
          δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1)))| ≤ 1 / 1000 := by
    intro u c₁ c₂
    have hd_abs : |δ_out c₁ - δ_out c₂| ≤ 2 := by
      have ha := abs_le.mp (vanillaCELogitGrad_abs_le_one
        (vanillaLogits witness2Setting.model θ (witness2X uB)) (witness2Y uB) c₁)
      have hb := abs_le.mp (vanillaCELogitGrad_abs_le_one
        (vanillaLogits witness2Setting.model θ (witness2X uB)) (witness2Y uB) c₂)
      rw [abs_le]; constructor <;> linarith only [ha.1, ha.2, hb.1, hb.2]
    have hδ0_abs : ∀ j : Fin 2, |δ0 j| ≤ 1 / 5 := fun j =>
      (hp.δ0_abs uB j).trans (by split_ifs <;> norm_num)
    have hη_le : η ≤ 1 / 10 ^ 9 := by dsimp [η, witness2Setting, witness2Opt]; norm_num
    have hη_pos : 0 < η := by dsimp [η, witness2Setting, witness2Opt]; norm_num
    obtain ⟨hz0a, hz0b⟩ := hp.hz0_bd 0 uB
    obtain ⟨hz1a, hz1b⟩ := hp.hz0_bd 1 uB
    obtain ⟨hxa, hxb⟩ := hxx_bd u
    have hxx_abs : |witness2X uB 0 * witness2X u 0 + 1| ≤ 19 := by
      rw [abs_le]; constructor <;> linarith only [hxa, hxb]
    have hz0_abs' : |witness2Z0 θ 0 uB| ≤ 1 / 2 := by rw [abs_le]; constructor <;> linarith only [hz0a, hz0b]
    have hz1_abs' : |witness2Z0 θ 1 uB| ≤ 1 / 2 := by rw [abs_le]; constructor <;> linarith only [hz1a, hz1b]
    have ht0 : |δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1)| ≤ 2 := by
      have h1 := witness_abs_mul_le (hδ0_abs 0) hz0_abs' (by norm_num)
      exact (witness_abs_mul_le h1 hxx_abs (by positivity)).trans (by norm_num)
    have ht1 : |δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1)| ≤ 2 := by
      have h1 := witness_abs_mul_le (hδ0_abs 1) hz1_abs' (by norm_num)
      exact (witness_abs_mul_le h1 hxx_abs (by positivity)).trans (by norm_num)
    have hsum_abs : |δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
        δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1)| ≤ 4 :=
      (abs_add_le _ _).trans (by linarith only [ht0, ht1])
    have hprod_abs : |(δ_out c₁ - δ_out c₂) *
        (δ0 0 * witness2Z0 θ 0 uB * (witness2X uB 0 * witness2X u 0 + 1) +
          δ0 1 * witness2Z0 θ 1 uB * (witness2X uB 0 * witness2X u 0 + 1))| ≤ 8 :=
      (witness_abs_mul_le hd_abs hsum_abs (by norm_num)).trans (by norm_num)
    exact (witness_abs_mul_le (abs_le.mpr ⟨by linarith only [hη_pos], hη_le⟩) hprod_abs (by positivity)).trans
      (by norm_num)
  have hw01_bd : ∀ j : Fin 2,
      (if j = 0 then (948 / 1000 : ℝ) else 1048 / 1000) ≤ (θ 1).W 0 j - (θ 1).W 1 j ∧
      (θ 1).W 0 j - (θ 1).W 1 j ≤ (if j = 0 then (952 / 1000 : ℝ) else 1052 / 1000) := fun j => by
    have h0 := abs_le.mp (hp.hw1_bd 0 j)
    have h1 := abs_le.mp (hp.hw1_bd 1 j)
    have w0j : (witness2Theta0 1).W 0 j = 1 := rfl
    rw [w0j] at h0
    rcases witness_fin2_cases j with rfl | rfl
    · have w10 : (witness2Theta0 1).W 1 0 = 1 / 20 := rfl
      rw [w10] at h1
      simp only [↓reduceIte]
      constructor <;> linarith only [h0.1, h0.2, h1.1, h1.2]
    · have w11 : (witness2Theta0 1).W 1 1 = -(1 / 20) := rfl
      rw [w11] at h1
      simp only [Fin.reduceEq, ↓reduceIte]
      constructor <;> linarith only [h0.1, h0.2, h1.1, h1.2]
  have hw20_0 : (30 / 1000 : ℝ) ≤ (θ 1).W 2 0 - (θ 1).W 0 0 ∧
      (θ 1).W 2 0 - (θ 1).W 0 0 ≤ 35 / 1000 := by
    have h2 := abs_le.mp (hp.hw1_bd 2 0)
    have h0 := abs_le.mp (hp.hw1_bd 0 0)
    have w20 : (witness2Theta0 1).W 2 0 = 129 / 125 + 1 / (6 * 10 ^ 13) := rfl
    have w00 : (witness2Theta0 1).W 0 0 = 1 := rfl
    rw [w20] at h2; rw [w00] at h0
    constructor <;> linarith only [h2.1, h2.2, h0.1, h0.2]
  have hw20_1 : (30 / 1000 : ℝ) ≤ (θ 1).W 2 1 - (θ 1).W 0 1 ∧
      (θ 1).W 2 1 - (θ 1).W 0 1 ≤ 34 / 1000 := by
    have h2 := abs_le.mp (hp.hw1_bd 2 1)
    have h0 := abs_le.mp (hp.hw1_bd 0 1)
    have w21 : (witness2Theta0 1).W 2 1 = 129 / 125 := rfl
    have w01 : (witness2Theta0 1).W 0 1 = 1 := rfl
    rw [w21] at h2; rw [w01] at h0
    constructor <;> linarith only [h2.1, h2.2, h0.1, h0.2]
  exact ⟨hxx_bd, hzz_bd, hdiff_pt, hη2_bd, hw01_bd, hw20_0, hw20_1⟩

private lemma witness2_case3_pt_combine
    (η d0 d1 w01_0 w01_1 xx p0 p1 zz err : ℝ)
    (hη_pos : 0 < η)
    (hd0 : 43 / 1000 ≤ -d0 ∧ -d0 ≤ 51 / 1000)
    (hd1 : 45 / 1000 ≤ -d1 ∧ -d1 ≤ 53 / 1000)
    (hw0 : 948 / 1000 ≤ w01_0 ∧ w01_0 ≤ 952 / 1000)
    (hw1 : 1048 / 1000 ≤ w01_1 ∧ w01_1 ≤ 1052 / 1000)
    (hxx : 1864 / 100 ≤ xx ∧ xx ≤ 1865 / 100)
    (hp0 : 932 / 1000 ≤ p0 ∧ p0 ≤ 942 / 1000)
    (hp1 : 16 / 1000 ≤ p1 ∧ p1 ≤ 19 / 1000)
    (hzz : 116 / 100 ≤ zz ∧ zz ≤ 120 / 100)
    (herr : -(1 / 1000 : ℝ) ≤ η * err ∧ η * err ≤ 1 / 1000) :
    η * (45 / 100 : ℝ) ≤
      η * (-d0 * w01_0 * xx + -d1 * w01_1 * xx + (p1 - p0) * zz) + η ^ 2 * err ∧
    η * (-d0 * w01_0 * xx + -d1 * w01_1 * xx + (p1 - p0) * zz) + η ^ 2 * err ≤ η * (90 / 100) := by
  have herr_eq :
      η * (-d0 * w01_0 * xx + -d1 * w01_1 * xx + (p1 - p0) * zz) + η ^ 2 * err =
      η * (-d0 * w01_0 * xx + -d1 * w01_1 * xx + (p1 - p0) * zz + η * err) := by ring
  rw [herr_eq]
  have h_a : (1864 / 100 : ℝ) * (43 / 1000 * (948 / 1000)) ≤ -d0 * w01_0 * xx := by
    have hm1 := mul_le_mul hd0.1 hw0.1 (by norm_num) (by linarith only [hd0.1])
    have hm2 := mul_le_mul hm1 hxx.1 (by norm_num) (by linarith only [hm1])
    exact hm2.trans_eq' (by ring)
  have h_b : (1864 / 100 : ℝ) * (45 / 1000 * (1048 / 1000)) ≤ -d1 * w01_1 * xx := by
    have hm1 := mul_le_mul hd1.1 hw1.1 (by norm_num) (by linarith only [hd1.1])
    have hm2 := mul_le_mul hm1 hxx.1 (by norm_num) (by linarith only [hm1])
    exact hm2.trans_eq' (by ring)
  have h_c : -(926 / 1000 : ℝ) * (120 / 100) ≤ (p1 - p0) * zz := by
    have hneg : -(p1 - p0) ≤ 926 / 1000 := by linarith only [hp0.2, hp1.1]
    have hm := mul_le_mul hneg hzz.2 (by linarith only [hzz.1]) (by norm_num)
    linarith only [hm]
  have h_a_hi : -d0 * w01_0 * xx ≤ (1865 / 100 : ℝ) * (51 / 1000 * (952 / 1000)) := by
    have hm1 := mul_le_mul hd0.2 hw0.2 (by linarith only [hw0.1]) (by norm_num)
    have hm2 := mul_le_mul hm1 hxx.2 (by linarith only [hxx.1]) (by norm_num)
    exact hm2.trans_eq (by ring)
  have h_b_hi : -d1 * w01_1 * xx ≤ (1865 / 100 : ℝ) * (53 / 1000 * (1052 / 1000)) := by
    have hm1 := mul_le_mul hd1.2 hw1.2 (by linarith only [hw1.1]) (by norm_num)
    have hm2 := mul_le_mul hm1 hxx.2 (by linarith only [hxx.1]) (by norm_num)
    exact hm2.trans_eq (by ring)
  have h_c_hi : (p1 - p0) * zz ≤ -(913 / 1000 : ℝ) * (116 / 100) := by
    have hpos : (913 / 1000 : ℝ) ≤ -(p1 - p0) := by linarith only [hp0.1, hp1.2]
    have hm := mul_le_mul hpos hzz.1 (by norm_num) (by linarith only [hpos])
    linarith only [hm]
  have hlo : (45 / 100 : ℝ) ≤ -d0 * w01_0 * xx + -d1 * w01_1 * xx + (p1 - p0) * zz + η * err :=
    le_trans (by norm_num) (add_le_add (add_le_add (add_le_add h_a h_b) h_c) herr.1)
  have hhi : -d0 * w01_0 * xx + -d1 * w01_1 * xx + (p1 - p0) * zz + η * err ≤ 90 / 100 :=
    le_trans (add_le_add (add_le_add (add_le_add h_a_hi h_b_hi) h_c_hi) herr.2) (by norm_num)
  exact ⟨mul_le_mul_of_nonneg_left hlo hη_pos.le, mul_le_mul_of_nonneg_left hhi hη_pos.le⟩

private lemma witness2_case3_noisy_combine
    (η d0 d1 w20_0 w20_1 xx p0 p2 zz err : ℝ)
    (hη_pos : 0 < η)
    (hd0 : 43 / 1000 ≤ -d0 ∧ -d0 ≤ 51 / 1000)
    (hd1 : 45 / 1000 ≤ -d1 ∧ -d1 ≤ 53 / 1000)
    (hw0 : 30 / 1000 ≤ w20_0 ∧ w20_0 ≤ 35 / 1000)
    (hw1 : 30 / 1000 ≤ w20_1 ∧ w20_1 ≤ 34 / 1000)
    (hxx : 1864 / 100 ≤ xx ∧ xx ≤ 1865 / 100)
    (hp0 : 932 / 1000 ≤ p0 ∧ p0 ≤ 942 / 1000)
    (hp2 : 42 / 1000 ≤ p2 ∧ p2 ≤ 50 / 1000)
    (hzz : 116 / 100 ≤ zz ∧ zz ≤ 120 / 100)
    (herr : -(1 / 1000 : ℝ) ≤ η * err ∧ η * err ≤ 1 / 1000) :
    -(η * 5) ≤
      η * (-d0 * w20_0 * xx + -d1 * w20_1 * xx + (p0 - (p2 - 1)) * zz) + η ^ 2 * err ∧
    η * (-d0 * w20_0 * xx + -d1 * w20_1 * xx + (p0 - (p2 - 1)) * zz) + η ^ 2 * err ≤ η * 5 := by
  have herr_eq :
      η * (-d0 * w20_0 * xx + -d1 * w20_1 * xx + (p0 - (p2 - 1)) * zz) + η ^ 2 * err =
      η * (-d0 * w20_0 * xx + -d1 * w20_1 * xx + (p0 - (p2 - 1)) * zz + η * err) := by ring
  rw [herr_eq]
  have ha_lo : -(1865 / 100 : ℝ) * (51 / 1000 * (35 / 1000)) ≤ -d0 * w20_0 * xx := by
    have hpos : 0 ≤ -d0 * w20_0 * xx :=
      mul_nonneg (mul_nonneg (by linarith only [hd0.1]) (by linarith only [hw0.1]))
        (by linarith only [hxx.1])
    linarith only [hpos]
  have hb_lo : -(1865 / 100 : ℝ) * (53 / 1000 * (34 / 1000)) ≤ -d1 * w20_1 * xx := by
    have hpos : 0 ≤ -d1 * w20_1 * xx :=
      mul_nonneg (mul_nonneg (by linarith only [hd1.1]) (by linarith only [hw1.1]))
        (by linarith only [hxx.1])
    linarith only [hpos]
  have ha_hi : -d0 * w20_0 * xx ≤ (1865 / 100 : ℝ) * (51 / 1000 * (35 / 1000)) := by
    have hm1 := mul_le_mul hd0.2 hw0.2 (by linarith only [hw0.1]) (by norm_num)
    have hm2 := mul_le_mul hm1 hxx.2 (by linarith only [hxx.1]) (by norm_num)
    exact hm2.trans_eq (by ring)
  have hb_hi : -d1 * w20_1 * xx ≤ (1865 / 100 : ℝ) * (53 / 1000 * (34 / 1000)) := by
    have hm1 := mul_le_mul hd1.2 hw1.2 (by linarith only [hw1.1]) (by norm_num)
    have hm2 := mul_le_mul hm1 hxx.2 (by linarith only [hxx.1]) (by norm_num)
    exact hm2.trans_eq (by ring)
  have hc_lo : (180 / 100 : ℝ) * (116 / 100) ≤ (p0 - (p2 - 1)) * zz := by
    have hp1 : (180 / 100 : ℝ) ≤ p0 - (p2 - 1) := by linarith only [hp0.1, hp2.2]
    exact mul_le_mul hp1 hzz.1 (by norm_num) (by linarith only [hp1])
  have hc_hi : (p0 - (p2 - 1)) * zz ≤ (2 : ℝ) * (120 / 100) := by
    have hp2' : p0 - (p2 - 1) ≤ 2 := by linarith only [hp0.2, hp2.1]
    exact mul_le_mul hp2' hzz.2 (by linarith only [hzz.1]) (by norm_num)
  have hlo : (-5 : ℝ) ≤ -d0 * w20_0 * xx + -d1 * w20_1 * xx + (p0 - (p2 - 1)) * zz + η * err :=
    le_trans (by norm_num) (add_le_add (add_le_add (add_le_add ha_lo hb_lo) hc_lo) herr.1)
  have hhi : -d0 * w20_0 * xx + -d1 * w20_1 * xx + (p0 - (p2 - 1)) * zz + η * err ≤ 5 :=
    le_trans (add_le_add (add_le_add (add_le_add ha_hi hb_hi) hc_hi) herr.2) (by norm_num)
  exact ⟨(by ring : -(η * 5) = η * (-5)).trans_le (mul_le_mul_of_nonneg_left hlo hη_pos.le),
    mul_le_mul_of_nonneg_left hhi hη_pos.le⟩

private lemma witness2_step_margin_case3_pt
    (θ : VanillaParams witness2Setting.model)
    (B : Fin 1 → Fin 4)
    (hs : Witness2StepDiffSetup θ B)
    (hp : Witness2BallBounds θ)
    (hu3 : B 0 = 3) (u : Fin 4) :
    let θ' := vanillaCESGDStep witness2Setting B θ
    let η := witness2Setting.opt.η;
    η * (45 / 100 : ℝ) ≤
      (vanillaLogits witness2Setting.model θ' (witness2X u) 0 -
        vanillaLogits witness2Setting.model θ' (witness2X u) 1) -
      (vanillaLogits witness2Setting.model θ (witness2X u) 0 -
        vanillaLogits witness2Setting.model θ (witness2X u) 1) ∧
    (vanillaLogits witness2Setting.model θ' (witness2X u) 0 -
        vanillaLogits witness2Setting.model θ' (witness2X u) 1) -
      (vanillaLogits witness2Setting.model θ (witness2X u) 0 -
        vanillaLogits witness2Setting.model θ (witness2X u) 1) ≤ η * (90 / 100) := by
  have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  have hdiff := hs.hdiff_pt 0 1 u
  have herr := abs_le.mp (hs.hη2_bd u 0 1)
  have hp0 := hp.hp0_bd (B 0)
  have hp1 := hp.hp1_bd (B 0)
  have hd_neg0 := hp.hd0_neg_bd (B 0) 0
  have hd_neg1 := hp.hd0_neg_bd (B 0) 1
  simp only [hu3, ↓reduceIte] at hd_neg0 hd_neg1
  dsimp only at hdiff herr hp0 hp1 hd_neg0 hd_neg1
  change witness2Setting.opt.η * (45 / 100 : ℝ) ≤ _ ∧ _ ≤ witness2Setting.opt.η * (90 / 100)
  rw [hdiff]
  set δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0))
  set δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
  set p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
  have hy : witness2Y (B 0) = 2 := by rw [hu3]; rfl
  have hd_0 : δ_out 0 = p 0 := by dsimp [δ_out]; rw [hy]; simp [vanillaCELogitGrad, p]
  have hd_1 : δ_out 1 = p 1 := by dsimp [δ_out]; rw [hy]; simp [vanillaCELogitGrad, p]
  rw [← hu3] at hd_neg0 hd_neg1
  change (43 / 1000 : ℝ) ≤ -(δ0 0) ∧ -(δ0 0) ≤ 51 / 1000 at hd_neg0
  change (45 / 1000 : ℝ) ≤ -(δ0 1) ∧ -(δ0 1) ≤ 53 / 1000 at hd_neg1
  rw [hd_0, hd_1] at herr ⊢
  dsimp only [witness2Setting, witness2Opt] at hη_pos herr ⊢
  generalize (1 / (4 * 10 ^ 9) : ℝ) = η_v at hη_pos herr ⊢
  generalize δ0 0 = vd0 at herr hd_neg0 ⊢
  generalize δ0 1 = vd1 at herr hd_neg1 ⊢
  generalize p 0 = vp0 at herr hp0 ⊢
  generalize p 1 = vp1 at herr hp1 ⊢
  exact witness2_case3_pt_combine
    η_v vd0 vd1 ((θ 1).W 0 0 - (θ 1).W 1 0) ((θ 1).W 0 1 - (θ 1).W 1 1)
    (witness2X (B 0) 0 * witness2X u 0 + 1) vp0 vp1
    (witness2Z0 θ 0 (B 0) * witness2Z0 θ 0 u + witness2Z0 θ 1 (B 0) * witness2Z0 θ 1 u + 1)
    ((vp0 - vp1) *
      (vd0 * witness2Z0 θ 0 (B 0) * (witness2X (B 0) 0 * witness2X u 0 + 1) +
        vd1 * witness2Z0 θ 1 (B 0) * (witness2X (B 0) 0 * witness2X u 0 + 1)))
    hη_pos hd_neg0 hd_neg1 (hs.hw01_bd 0) (hs.hw01_bd 1) (hs.hxx_bd u)
    hp0 hp1 (hs.hzz_bd u) herr

private lemma witness2_step_margin_case3_noisy
    (θ : VanillaParams witness2Setting.model)
    (B : Fin 1 → Fin 4)
    (hs : Witness2StepDiffSetup θ B)
    (hp : Witness2BallBounds θ)
    (hu3 : B 0 = 3) :
    let θ' := vanillaCESGDStep witness2Setting B θ
    let η := witness2Setting.opt.η;
    -(η * 5) ≤ witness2NoisyMargin θ' - witness2NoisyMargin θ ∧
    witness2NoisyMargin θ' - witness2NoisyMargin θ ≤ η * 5 := by
  have hη_pos : 0 < witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
  have hdiff := hs.hdiff_pt 2 0 3
  have herr := abs_le.mp (hs.hη2_bd 3 2 0)
  have hp0 := hp.hp0_bd (B 0)
  have hp2 := hp.hp2_bd (B 0)
  have hd_neg0 := hp.hd0_neg_bd (B 0) 0
  have hd_neg1 := hp.hd0_neg_bd (B 0) 1
  simp only [hu3, ↓reduceIte] at hd_neg0 hd_neg1
  dsimp only at hdiff herr hp0 hp2 hd_neg0 hd_neg1
  dsimp only [witness2NoisyMargin]
  rw [hdiff]
  set δ_out := vanillaCELogitGrad (vanillaLogits witness2Setting.model θ (witness2X (B 0))) (witness2Y (B 0))
  set δ0 := Matrix.mulVec (Matrix.transpose (θ 1).W) δ_out
  set p := vanillaSoftmax (vanillaLogits witness2Setting.model θ (witness2X (B 0)))
  have hy : witness2Y (B 0) = 2 := by rw [hu3]; rfl
  have hd_0 : δ_out 0 = p 0 := by dsimp [δ_out]; rw [hy]; simp [vanillaCELogitGrad, p]
  have hd_2 : δ_out 2 = p 2 - 1 := by dsimp [δ_out]; rw [hy]; simp [vanillaCELogitGrad, p]
  rw [← hu3] at hd_neg0 hd_neg1
  change (43 / 1000 : ℝ) ≤ -(δ0 0) ∧ -(δ0 0) ≤ 51 / 1000 at hd_neg0
  change (45 / 1000 : ℝ) ≤ -(δ0 1) ∧ -(δ0 1) ≤ 53 / 1000 at hd_neg1
  rw [hd_0, hd_2] at herr ⊢
  dsimp only [witness2Setting, witness2Opt] at hη_pos herr ⊢
  generalize (1 / (4 * 10 ^ 9) : ℝ) = η_v at hη_pos herr ⊢
  generalize δ0 0 = vd0 at herr hd_neg0 ⊢
  generalize δ0 1 = vd1 at herr hd_neg1 ⊢
  generalize p 0 = vp0 at herr hp0 ⊢
  generalize p 2 = vp2 at herr hp2 ⊢
  exact witness2_case3_noisy_combine
    η_v vd0 vd1 ((θ 1).W 2 0 - (θ 1).W 0 0) ((θ 1).W 2 1 - (θ 1).W 0 1)
    (witness2X (B 0) 0 * witness2X 3 0 + 1) vp0 vp2
    (witness2Z0 θ 0 (B 0) * witness2Z0 θ 0 3 + witness2Z0 θ 1 (B 0) * witness2Z0 θ 1 3 + 1)
    (((vp2 - 1) - vp0) *
      (vd0 * witness2Z0 θ 0 (B 0) * (witness2X (B 0) 0 * witness2X 3 0 + 1) +
        vd1 * witness2Z0 θ 1 (B 0) * (witness2X (B 0) 0 * witness2X 3 0 + 1)))
    hη_pos hd_neg0 hd_neg1 hs.hw20_0 hs.hw20_1 (hs.hxx_bd 3)
    hp0 hp2 (hs.hzz_bd 3) herr

lemma witness2_step_margin_case3
    (θ : VanillaParams witness2Setting.model)
    (B : Fin 1 → Fin 4)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 2000)
    (hu3 : B 0 = 3) :
    let θ' := vanillaCESGDStep witness2Setting B θ
    let η := witness2Setting.opt.η
    η * (45 / 100 : ℝ) ≤ witness2CleanMargin θ' - witness2CleanMargin θ ∧
    witness2CleanMargin θ' - witness2CleanMargin θ ≤ η * (90 / 100) ∧
    -(η * 5) ≤ witness2NoisyMargin θ' - witness2NoisyMargin θ ∧
    witness2NoisyMargin θ' - witness2NoisyMargin θ ≤ η * 5 := by
  have hp := witness2_ball_bounds θ (hball.trans (by norm_num))
  have hs := witness2_step_diff_setup θ B hball
  have h0 := witness2_step_margin_case3_pt θ B hs hp hu3 0
  have h1 := witness2_step_margin_case3_pt θ B hs hp hu3 1
  have h2 := witness2_step_margin_case3_pt θ B hs hp hu3 2
  have hn := witness2_step_margin_case3_noisy θ B hs hp hu3
  dsimp only [witness2CleanMargin]
  refine ⟨?_, ?_, hn.1, hn.2⟩ <;> linarith only [h0.1, h0.2, h1.1, h1.2, h2.1, h2.2]

end
end
end Paper.CoherentFitting
