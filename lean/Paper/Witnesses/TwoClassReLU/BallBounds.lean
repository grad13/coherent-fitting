module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassReLU.Setup
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.BallBounds — Closed-Form Local Ball Bounds on `B(θ₀, 1/6)`

Defines `WitnessBallBounds` and proves `witness_ball_bounds` on `B(θ₀, 1/6)`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

structure WitnessBallBounds (θ : VanillaParams witnessSetting.model) : Prop where
  hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 4
  hb0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 6 / 5
  hw1_0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 6 / 5
  hw1_1_bd : ∀ j : Fin 2, |(θ 1).W 1 j| ≤ 1 / 5
  hb1_diff : |(θ 1).b 0 - (θ 1).b 1| ≤ 2 / 5
  hd_bd : ∀ j : Fin 2, 3 / 5 ≤ witnessReadoutDiff θ j ∧ witnessReadoutDiff θ j ≤ 7 / 5
  hz0_bd : ∀ j u : Fin 2, 1 / 2 ≤ witnessZ0 θ j u ∧ witnessZ0 θ j u ≤ 3 / 2
  hM_lt5 : ∀ u : Fin 2, witnessMargin θ u < 5
  hq_bd : ∀ u : Fin 2, 1 / 250 ≤ witnessQ θ u ∧ witnessQ θ u ≤ 1
  htrue_eq : ∀ u : Fin 2, witnessTrueMargin θ u = witnessMargin θ u
  hsoft1 : ∀ u : Fin 2,
    vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 1 = witnessQ θ u
  hsoft0 : ∀ u : Fin 2,
    vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 0 = 1 - witnessQ θ u
  hg0_W : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 =
      -(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0
  hg0_b : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 0).b j =
      -(witnessQ θ u) * witnessReadoutDiff θ j
  hg1_W0 : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j = -(witnessQ θ u) * witnessZ0 θ j u
  hg1_W1 : ∀ u j : Fin 2,
    (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j = witnessQ θ u * witnessZ0 θ j u
  hg1_b0 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 0 = -(witnessQ θ u)
  hg1_b1 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 1 = witnessQ θ u
  hgnorm : ∀ B : Fin 1 → Fin 2,
    ‖vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ 10

lemma witness_ball_bounds (θ : VanillaParams witnessSetting.model)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 6) :
    WitnessBallBounds θ := by
  have hw0_coord : ∀ j : Fin 2, |(θ 0).W j 0 - (witnessTheta0 0).W j 0| ≤ 1 / 6 := fun j =>
    witnessParam_coord_abs_le hball ⟨0, Sum.inl (j, 0)⟩
  have hb0_coord : ∀ j : Fin 2, |(θ 0).b j - (witnessTheta0 0).b j| ≤ 1 / 6 := fun j =>
    witnessParam_coord_abs_le hball ⟨0, Sum.inr j⟩
  have hw1_coord : ∀ c j : Fin 2, |(θ 1).W c j - (witnessTheta0 1).W c j| ≤ 1 / 6 := fun c j =>
    witnessParam_coord_abs_le hball ⟨1, Sum.inl (c, j)⟩
  have hb1_coord : ∀ c : Fin 2, |(θ 1).b c - (witnessTheta0 1).b c| ≤ 1 / 6 := fun c =>
    witnessParam_coord_abs_le hball ⟨1, Sum.inr c⟩
  have hw0_abs : ∀ j : Fin 2, |(θ 0).W j 0| ≤ 1 / 4 := by
    intro j
    have hj := abs_le.mp (hw0_coord j)
    change -(1 / 6) ≤ (θ 0).W j 0 - (witnessTheta0 0).W j 0 ∧
      (θ 0).W j 0 - (witnessTheta0 0).W j 0 ≤ 1 / 6 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witnessTheta0] at hj
      norm_num at hj
      rw [abs_le]
      constructor <;> linarith
  have hb0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 6 / 5 := by
    intro j
    have h0j : (witnessTheta0 0).b j = 1 := rfl
    have hj := abs_le.mp (hb0_coord j)
    change -(1 / 6) ≤ (θ 0).b j - (witnessTheta0 0).b j ∧
      (θ 0).b j - (witnessTheta0 0).b j ≤ 1 / 6 at hj
    rw [h0j] at hj
    constructor <;> linarith
  have hw1_0_bd : ∀ j : Fin 2, 4 / 5 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 6 / 5 := by
    intro j
    have hj := abs_le.mp (hw1_coord 0 j)
    change -(1 / 6) ≤ (θ 1).W 0 j - (witnessTheta0 1).W 0 j ∧
      (θ 1).W 0 j - (witnessTheta0 1).W 0 j ≤ 1 / 6 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witnessTheta0] at hj
      norm_num at hj
      constructor <;> linarith
  have hw1_1_bd : ∀ j : Fin 2, |(θ 1).W 1 j| ≤ 1 / 5 := by
    intro j
    have hj := abs_le.mp (hw1_coord 1 j)
    change -(1 / 6) ≤ (θ 1).W 1 j - (witnessTheta0 1).W 1 j ∧
      (θ 1).W 1 j - (witnessTheta0 1).W 1 j ≤ 1 / 6 at hj
    rcases witness_fin2_cases j with rfl | rfl <;>
    · dsimp [witnessTheta0] at hj
      norm_num at hj
      rw [abs_le]
      constructor <;> linarith
  have hb1_diff : |(θ 1).b 0 - (θ 1).b 1| ≤ 2 / 5 := by
    have h10 : (witnessTheta0 1).b 0 = 0 := rfl
    have h11 : (witnessTheta0 1).b 1 = 0 := rfl
    have h0 := abs_le.mp (hb1_coord 0)
    have h1 := abs_le.mp (hb1_coord 1)
    change -(1 / 6) ≤ (θ 1).b 0 - (witnessTheta0 1).b 0 ∧
      (θ 1).b 0 - (witnessTheta0 1).b 0 ≤ 1 / 6 at h0
    change -(1 / 6) ≤ (θ 1).b 1 - (witnessTheta0 1).b 1 ∧
      (θ 1).b 1 - (witnessTheta0 1).b 1 ≤ 1 / 6 at h1
    rw [h10, sub_zero] at h0
    rw [h11, sub_zero] at h1
    rw [abs_le]
    constructor <;> linarith
  have hd_bd : ∀ j : Fin 2, 3 / 5 ≤ witnessReadoutDiff θ j ∧ witnessReadoutDiff θ j ≤ 7 / 5 := by
    intro j
    obtain ⟨h0a, h0b⟩ := hw1_0_bd j
    obtain ⟨h1a, h1b⟩ := abs_le.mp (hw1_1_bd j)
    dsimp [witnessReadoutDiff]
    constructor <;> linarith
  have hx_bd : ∀ u : Fin 2, 1 ≤ witnessX u 0 ∧ witnessX u 0 ≤ 10001 / 10000 := by
    intro u
    fin_cases u <;> dsimp [witnessX] <;> norm_num
  have hz0_bd : ∀ j u : Fin 2, 1 / 2 ≤ witnessZ0 θ j u ∧ witnessZ0 θ j u ≤ 3 / 2 := by
    intro j u
    obtain ⟨hwa, hwb⟩ := abs_le.mp (hw0_abs j)
    obtain ⟨hba, hbb⟩ := hb0_bd j
    obtain ⟨hxa, hxb⟩ := hx_bd u
    dsimp [witnessZ0]
    constructor <;> nlinarith
  have hM_lt5 : ∀ u : Fin 2, witnessMargin θ u < 5 := by
    intro u
    obtain ⟨hd0a, hd0b⟩ := hd_bd 0
    obtain ⟨hd1a, hd1b⟩ := hd_bd 1
    obtain ⟨hz0a, hz0b⟩ := hz0_bd 0 u
    obtain ⟨hz1a, hz1b⟩ := hz0_bd 1 u
    obtain ⟨hba, hbb⟩ := abs_le.mp hb1_diff
    dsimp [witnessMargin]
    nlinarith
  have hq_bd : ∀ u : Fin 2, 1 / 250 ≤ witnessQ θ u ∧ witnessQ θ u ≤ 1 := by
    intro u
    have hexp_pos := Real.exp_pos (witnessMargin θ u)
    have hden_pos : (0 : ℝ) < 1 + Real.exp (witnessMargin θ u) := by positivity
    have hden_le : 1 + Real.exp (witnessMargin θ u) ≤ 250 := by
      have h1 : Real.exp (witnessMargin θ u) < Real.exp 5 :=
        Real.exp_lt_exp.mpr (hM_lt5 u)
      linarith [witness_exp_five_lt]
    dsimp [witnessQ]
    refine ⟨?_, ?_⟩
    · exact (by norm_num : (1 / 250 : ℝ) = (250 : ℝ)⁻¹).trans_le (inv_anti₀ hden_pos hden_le)
    · rw [inv_le_one₀ hden_pos]
      linarith
  have hpre0 : ∀ j u : Fin 2,
      vanillaPreactivations witnessSetting.model θ (witnessX u) 0 j = witnessZ0 θ j u := by
    intro j u
    dsimp [vanillaPreactivations, witnessZ0]
    change ∑ i : Fin 1, (θ 0).W j i * vanillaActivations witnessSetting.model θ (witnessX u) 0 i +
      (θ 0).b j = _
    rw [Fin.sum_univ_one, witness_activations_0]
  have hact1 : ∀ j u : Fin 2,
      vanillaActivations witnessSetting.model θ (witnessX u) 1 j = witnessZ0 θ j u := by
    intro j u
    rw [witness_activations_1]
    have hz_eq : ((θ 0).W j ⬝ᵥ witnessX u) + (θ 0).b j = witnessZ0 θ j u := by
      change ∑ i : Fin 1, (θ 0).W j i * witnessX u i + (θ 0).b j = _
      rw [Fin.sum_univ_one]
      rfl
    have hz_pos : 0 < witnessZ0 θ j u := lt_of_lt_of_le (by norm_num) (hz0_bd j u).1
    rw [hz_eq]
    change Paper.Vanilla.relu (witnessZ0 θ j u) = witnessZ0 θ j u
    exact max_eq_left hz_pos.le
  have hlogits : ∀ u c : Fin 2,
      vanillaLogits witnessSetting.model θ (witnessX u) c =
        (θ 1).W c 0 * witnessZ0 θ 0 u + (θ 1).W c 1 * witnessZ0 θ 1 u + (θ 1).b c := by
    intro u c
    rw [witness_activations_2]
    change ∑ i : Fin 2, (θ 1).W c i * vanillaActivations witnessSetting.model θ (witnessX u) 1 i +
      (θ 1).b c = _
    rw [Fin.sum_univ_two, hact1 0 u, hact1 1 u]
  have htrue_eq : ∀ u : Fin 2, witnessTrueMargin θ u = witnessMargin θ u := by
    intro u
    dsimp [witnessTrueMargin, witnessMargin, witnessReadoutDiff]
    rw [hlogits u 0, hlogits u 1]
    ring
  have hsoft1 : ∀ u : Fin 2,
      vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 1 = witnessQ θ u := by
    intro u
    set z0 := vanillaLogits witnessSetting.model θ (witnessX u) 0
    set z1 := vanillaLogits witnessSetting.model θ (witnessX u) 1
    have hz_diff : z0 - z1 = witnessMargin θ u := htrue_eq u
    have hz0_eq : z0 = z1 + witnessMargin θ u := by linarith
    have he1_pos : 0 < Real.exp z1 := Real.exp_pos z1
    dsimp [vanillaSoftmax, witnessQ]
    change Real.exp z1 / ∑ k : Fin 2, Real.exp (vanillaLogits witnessSetting.model θ (witnessX u) k) =
      (1 + Real.exp (witnessMargin θ u))⁻¹
    rw [Fin.sum_univ_two]
    change Real.exp z1 / (Real.exp z0 + Real.exp z1) = (1 + Real.exp (witnessMargin θ u))⁻¹
    rw [hz0_eq, Real.exp_add]
    have hden_pos : (0 : ℝ) < 1 + Real.exp (witnessMargin θ u) := by positivity
    field_simp [he1_pos.ne', hden_pos.ne']
    ring
  have hsoft0 : ∀ u : Fin 2,
      vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 0 = 1 - witnessQ θ u := by
    intro u
    have hsum1 :
        vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 0 +
          vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) 1 = 1 := by
      have hprops :=
        (vanillaCELoss_properties (vanillaLogits witnessSetting.model θ (witnessX u)) 0).2.1.2
      change ∑ c : Fin 2, vanillaSoftmax (vanillaLogits witnessSetting.model θ (witnessX u)) c = 1 at hprops
      rwa [Fin.sum_univ_two] at hprops
    rw [hsoft1 u] at hsum1
    linarith
  have hgrad_all : ∀ (u j : Fin 2),
      (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 =
        -(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0 ∧
      (vanillaSampleCEGrad witnessSetting u θ 0).b j =
        -(witnessQ θ u) * witnessReadoutDiff θ j ∧
      (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j = -(witnessQ θ u) * witnessZ0 θ j u ∧
      (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j = witnessQ θ u * witnessZ0 θ j u := by
    intro u j
    let δ_out : Fin 2 → ℝ :=
      vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessX u)) 0
    have hδ_out0 : δ_out 0 = -(witnessQ θ u) := by
      dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft0 u]; simp
    have hδ_out1 : δ_out 1 = witnessQ θ u := by
      dsimp [δ_out, vanillaCELogitGrad]; rw [hsoft1 u]; simp
    have hsens1 : ∀ c : Fin 2,
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 c = δ_out c :=
      witness_backprop_1 θ (witnessX u) δ_out
    have hsens0_j :
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 0 j =
          -(witnessQ θ u) * witnessReadoutDiff θ j := by
      rw [witness_backprop_0, hpre0 j u]
      have hz_pos : 0 < witnessZ0 θ j u := lt_of_lt_of_le (by norm_num) (hz0_bd j u).1
      have hderiv : witnessSetting.model.activation.deriv (witnessZ0 θ j u) = 1 := by
        change (if 0 < witnessZ0 θ j u then (1 : ℝ) else 0) = 1
        simp only [hz_pos, ↓reduceIte]
      rw [hderiv, one_mul, Matrix.mulVec_apply]
      dsimp [dotProduct]
      rw [Fin.sum_univ_two]
      simp only [hsens1 0, hsens1 1, hδ_out0, hδ_out1]
      dsimp [witnessReadoutDiff]
      ring
    have hact0_0 : vanillaActivations witnessSetting.model θ (witnessX u) 0 0 = witnessX u 0 :=
      witness_activations_0 θ (witnessX u) 0
    have hg0w : (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 0 j *
          vanillaActivations witnessSetting.model θ (witnessX u) 0 0 := rfl
    have hg0b : (vanillaSampleCEGrad witnessSetting u θ 0).b j =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 0 j := rfl
    have hg10 : (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 0 *
          vanillaActivations witnessSetting.model θ (witnessX u) 1 j := rfl
    have hg11 : (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 1 *
          vanillaActivations witnessSetting.model θ (witnessX u) 1 j := rfl
    rw [hg0w, hg0b, hg10, hg11, hsens0_j, hsens1 0, hsens1 1, hδ_out0, hδ_out1, hact0_0, hact1 j u]
    exact ⟨rfl, rfl, rfl, rfl⟩
  have hg1_b0 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 0 = -(witnessQ θ u) := by
    intro u
    let δ_out : Fin 2 → ℝ :=
      vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessX u)) 0
    have h : (vanillaSampleCEGrad witnessSetting u θ 1).b 0 =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 0 := rfl
    rw [h, witness_backprop_1]
    dsimp [δ_out, vanillaCELogitGrad]
    rw [hsoft0 u]
    simp
  have hg1_b1 : ∀ u : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).b 1 = witnessQ θ u := by
    intro u
    let δ_out : Fin 2 → ℝ :=
      vanillaCELogitGrad (vanillaLogits witnessSetting.model θ (witnessX u)) 0
    have h : (vanillaSampleCEGrad witnessSetting u θ 1).b 1 =
        vanillaBackpropSensitivities witnessSetting.model θ (witnessX u) δ_out 1 1 := rfl
    rw [h, witness_backprop_1]
    dsimp [δ_out, vanillaCELogitGrad]
    rw [hsoft1 u]
    simp
  have hgnorm : ∀ B : Fin 1 → Fin 2,
      ‖vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ≤ 10 := by
    intro B
    set u := B 0
    have hq_abs : |witnessQ θ u| ≤ 1 := abs_le.mpr ⟨by linarith [(hq_bd u).1], (hq_bd u).2⟩
    have hq_neg_abs : |-(witnessQ θ u)| ≤ 1 := by rwa [abs_neg]
    have hx_abs : |witnessX u 0| ≤ 11 / 10 :=
      abs_le.mpr ⟨by linarith [(hx_bd u).1], by linarith [(hx_bd u).2]⟩
    have hd_abs : ∀ j : Fin 2, |witnessReadoutDiff θ j| ≤ 7 / 5 := fun j =>
      abs_le.mpr ⟨by linarith [(hd_bd j).1], by linarith [(hd_bd j).2]⟩
    have hz_abs : ∀ j : Fin 2, |witnessZ0 θ j u| ≤ 3 / 2 := fun j =>
      abs_le.mpr ⟨by linarith [(hz0_bd j u).1], by linarith [(hz0_bd j u).2]⟩
    have hw0_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).1]
      refine witness_sq_le_nine ?_
      rw [show -(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0 =
        (-(witnessQ θ u) * witnessReadoutDiff θ j) * witnessX u 0 by ring]
      have hqd := witness_abs_mul_le hq_neg_abs (hd_abs j) (by norm_num)
      exact (witness_abs_mul_le hqd hx_abs (by norm_num)).trans (by norm_num)
    have hb0_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 0).b j ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).2.1]
      refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_neg_abs (hd_abs j) (by norm_num)).trans (by norm_num)
    have hw10_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).2.2.1]
      refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_neg_abs (hz_abs j) (by norm_num)).trans (by norm_num)
    have hw11_sq : ∀ j : Fin 2, (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j ^ 2 ≤ 9 := by
      intro j
      rw [(hgrad_all u j).2.2.2]
      refine witness_sq_le_nine ?_
      exact (witness_abs_mul_le hq_abs (hz_abs j) (by norm_num)).trans (by norm_num)
    have hb10_sq : (vanillaSampleCEGrad witnessSetting u θ 1).b 0 ^ 2 ≤ 9 := by
      rw [hg1_b0 u]
      exact witness_sq_le_nine (by rw [abs_neg]; exact hq_abs.trans (by norm_num))
    have hb11_sq : (vanillaSampleCEGrad witnessSetting u θ 1).b 1 ^ 2 ≤ 9 := by
      rw [hg1_b1 u]
      exact witness_sq_le_nine (hq_abs.trans (by norm_num))
    have hnorm_sq :
        ‖vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ ^ 2 ≤ 10 ^ 2 := by
      rw [witness_euclid_norm_sq_eq, witness_euclid_mb_0W B θ 0, witness_euclid_mb_0W B θ 1,
        witness_euclid_mb_0b B θ 0, witness_euclid_mb_0b B θ 1,
        witness_euclid_mb_1W B θ 0 0, witness_euclid_mb_1W B θ 0 1,
        witness_euclid_mb_1W B θ 1 0, witness_euclid_mb_1W B θ 1 1,
        witness_euclid_mb_1b B θ 0, witness_euclid_mb_1b B θ 1]
      linarith [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
        hw10_sq 0, hw10_sq 1, hw11_sq 0, hw11_sq 1, hb10_sq, hb11_sq]
    exact le_of_sq_le_sq hnorm_sq (by norm_num)
  exact
    { hw0_abs, hb0_bd, hw1_0_bd, hw1_1_bd, hb1_diff, hd_bd, hz0_bd, hM_lt5, hq_bd, htrue_eq,
      hsoft1, hsoft0, hg0_W := fun u j => (hgrad_all u j).1, hg0_b := fun u j => (hgrad_all u j).2.1,
      hg1_W0 := fun u j => (hgrad_all u j).2.2.1, hg1_W1 := fun u j => (hgrad_all u j).2.2.2,
      hg1_b0, hg1_b1, hgnorm }

end
end
end Paper.CoherentFitting
