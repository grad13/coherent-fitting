module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.Witness1.SetupAndBall
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness1.MarginAndGrad — Witness 1 Margin Stability & Gradient Lipschitz Bounds

Proves `witness_theta0_orthCompl_le`, `witness_step_stays_in_larger_ball`,
`witness_step_margin_lower_bound`, and `witness_grad_diff_lip`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness_theta0_orthCompl_le :
    ‖Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid witnessTheta0)‖ ≤ 1 / 50 := by
  have hmem : vanillaParamsToEuclid witnessThetaSym ∈ witnessU0 := by
    refine ⟨?_, ?_, ?_, ?_⟩ <;> dsimp [vanillaParamsToEuclid, witnessThetaSym] <;> norm_num
  have hsub_eq :
      Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid witnessTheta0) =
        Paper.Math.DynamicEoS.orthComplProj witnessU0
          (vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym) := by
    rw [(Paper.Math.DynamicEoS.orthComplProj_properties witnessU0).1]
    have hzero : Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid witnessThetaSym) = 0 := by
      unfold Paper.Math.DynamicEoS.orthComplProj
      rw [Submodule.starProjection_eq_self_iff.mpr hmem, sub_self]
    rw [hzero, sub_zero]
  have hproj_le :
      ‖Paper.Math.DynamicEoS.orthComplProj witnessU0 (vanillaParamsToEuclid witnessTheta0)‖ ≤
        ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym‖ := by
    rw [hsub_eq]
    exact (Paper.Math.DynamicEoS.orthComplProj_properties witnessU0).2.2 _
  have hdist_sq :
      ‖vanillaParamsToEuclid witnessTheta0 - vanillaParamsToEuclid witnessThetaSym‖ ^ 2 ≤
        (1 / 50 : ℝ) ^ 2 := by
    rw [witness_euclid_norm_sq_eq]
    simp only [PiLp.sub_apply]
    change ((witnessTheta0 0).W 0 0 - (witnessThetaSym 0).W 0 0) ^ 2 +
        ((witnessTheta0 0).W 1 0 - (witnessThetaSym 0).W 1 0) ^ 2 +
        ((witnessTheta0 0).b 0 - (witnessThetaSym 0).b 0) ^ 2 +
        ((witnessTheta0 0).b 1 - (witnessThetaSym 0).b 1) ^ 2 +
        (((witnessTheta0 1).W 0 0 - (witnessThetaSym 1).W 0 0) ^ 2 +
          ((witnessTheta0 1).W 0 1 - (witnessThetaSym 1).W 0 1) ^ 2 +
          ((witnessTheta0 1).W 1 0 - (witnessThetaSym 1).W 1 0) ^ 2 +
          ((witnessTheta0 1).W 1 1 - (witnessThetaSym 1).W 1 1) ^ 2 +
          ((witnessTheta0 1).b 0 - (witnessThetaSym 1).b 0) ^ 2 +
          ((witnessTheta0 1).b 1 - (witnessThetaSym 1).b 1) ^ 2) ≤ (1 / 50 : ℝ) ^ 2
    dsimp [witnessTheta0, witnessThetaSym]
    norm_num
  exact hproj_le.trans (le_of_sq_le_sq hdist_sq (by norm_num))

lemma witness_step_stays_in_larger_ball
    (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10) :
    ‖vanillaParamsToEuclid (vanillaCESGDStep witnessSetting B θ) -
      vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 6 := by
  have hg_bd := (witness_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
  have hstep_eq :
      vanillaParamsToEuclid (vanillaCESGDStep witnessSetting B θ) =
        vanillaParamsToEuclid θ -
          witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ) := by
    ext ⟨i, s⟩; cases s <;> rfl
  rw [hstep_eq, sub_right_comm]
  calc ‖(vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0) -
        witnessSetting.opt.η •
          vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖
      ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ +
          ‖witnessSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad witnessSetting B (vanillaParamsToEuclid θ)‖ :=
        norm_sub_le _ _
    _ ≤ 1 / 10 + witnessSetting.opt.η * 10 := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by dsimp [witnessSetting, witnessOpt]; norm_num)]
        exact add_le_add hball (mul_le_mul_of_nonneg_left hg_bd
          (by dsimp [witnessSetting, witnessOpt]; norm_num))
    _ ≤ 1 / 6 := by dsimp [witnessSetting, witnessOpt]; norm_num

lemma witness_step_margin_lower_bound
    (θ : VanillaParams witnessSetting.model)
    (B : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 10) :
    ∀ u : Fin 2,
      witnessTrueMargin θ u + 2 * witnessSetting.opt.η * witnessQ θ (B 0) ≤
        witnessTrueMargin (vanillaCESGDStep witnessSetting B θ) u := by
  intro u
  set θ' := vanillaCESGDStep witnessSetting B θ
  set uB := B 0
  set η := witnessSetting.opt.η
  have hη_pos : 0 < η := by dsimp [η, witnessSetting, witnessOpt]; norm_num
  have hp := witness_ball_bounds θ (hball.trans (by norm_num))
  have hp' := witness_ball_bounds θ' (witness_step_stays_in_larger_ball θ B hball)
  rw [hp.htrue_eq u, hp'.htrue_eq u]
  have hq_nn : 0 ≤ witnessQ θ uB := by linarith [(hp.hq_bd uB).1]
  have hd_nn : ∀ j : Fin 2, 0 ≤ witnessReadoutDiff θ j := fun j => by linarith [(hp.hd_bd j).1]
  have hz_nn : ∀ j v : Fin 2, 0 ≤ witnessZ0 θ j v := fun j v => by linarith [(hp.hz0_bd j v).1]
  have hx_nn : ∀ v : Fin 2, 0 ≤ witnessX v 0 := fun v => by
    fin_cases v <;> dsimp [witnessX] <;> norm_num
  have hstep_coord : ∀ j : Fin 2,
      (θ' 0).W j 0 = (θ 0).W j 0 + η * witnessQ θ uB * witnessReadoutDiff θ j * witnessX uB 0 ∧
      (θ' 0).b j = (θ 0).b j + η * witnessQ θ uB * witnessReadoutDiff θ j ∧
      (θ' 1).W 0 j = (θ 1).W 0 j + η * witnessQ θ uB * witnessZ0 θ j uB ∧
      (θ' 1).W 1 j = (θ 1).W 1 j - η * witnessQ θ uB * witnessZ0 θ j uB := by
    intro j
    have hg0 := witness_mb_0W B θ j
    have hgb0 := witness_mb_0b B θ j
    have hg10 := witness_mb_1W B θ 0 j
    have hg11 := witness_mb_1W B θ 1 j
    refine ⟨?_, ?_, ?_, ?_⟩
    · change (θ 0).W j 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).W j 0 = _
      rw [hg0, hp.hg0_W uB j]; ring
    · change (θ 0).b j - η * (vanillaMiniBatchCEGrad witnessSetting B θ 0).b j = _
      rw [hgb0, hp.hg0_b uB j]; ring
    · change (θ 1).W 0 j - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 0 j = _
      rw [hg10, hp.hg1_W0 uB j]; ring
    · change (θ 1).W 1 j - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).W 1 j = _
      rw [hg11, hp.hg1_W1 uB j]; ring
  have hstep_b1 :
      (θ' 1).b 0 = (θ 1).b 0 + η * witnessQ θ uB ∧
      (θ' 1).b 1 = (θ 1).b 1 - η * witnessQ θ uB := by
    have hgb10 := witness_mb_1b B θ 0
    have hgb11 := witness_mb_1b B θ 1
    refine ⟨?_, ?_⟩
    · change (θ 1).b 0 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).b 0 = _
      rw [hgb10, hp.hg1_b0 uB]; ring
    · change (θ 1).b 1 - η * (vanillaMiniBatchCEGrad witnessSetting B θ 1).b 1 = _
      rw [hgb11, hp.hg1_b1 uB]
  have hprod_ge : ∀ j : Fin 2,
      witnessReadoutDiff θ j * witnessZ0 θ j u ≤
        witnessReadoutDiff θ' j * witnessZ0 θ' j u := by
    intro j
    obtain ⟨hw0, hb0, hw10, hw11⟩ := hstep_coord j
    have hd_ge : witnessReadoutDiff θ j ≤ witnessReadoutDiff θ' j := by
      dsimp [witnessReadoutDiff]
      rw [hw10, hw11]
      have : 0 ≤ 2 * η * witnessQ θ uB * witnessZ0 θ j uB := by
        have := hz_nn j uB; positivity
      linarith
    have hz_ge : witnessZ0 θ j u ≤ witnessZ0 θ' j u := by
      dsimp [witnessZ0]
      rw [hw0, hb0]
      have : 0 ≤ η * witnessQ θ uB * witnessReadoutDiff θ j * (witnessX uB 0 * witnessX u 0 + 1) := by
        have := hd_nn j; have := hx_nn uB; have := hx_nn u; positivity
      linarith
    exact mul_le_mul hd_ge hz_ge (hz_nn j u) ((hd_nn j).trans hd_ge)
  dsimp [witnessMargin]
  rw [hstep_b1.1, hstep_b1.2]
  have h0 := hprod_ge 0
  have h1 := hprod_ge 1
  linarith

lemma witness_grad_diff_lip
    (θ θ' : VanillaParams witnessSetting.model)
    (B₁ : Fin witnessSetting.opt.batchSize → Fin witnessSetting.data.n_samples)
    (h1 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 6)
    (h2 : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid witnessTheta0‖ ≤ 1 / 6) :
    ‖vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
      vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)‖ ≤
      1000 * ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ := by
  set u := B₁ 0
  set r := ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖
  have hr_nn : 0 ≤ r := norm_nonneg _
  have p1 := witness_ball_bounds θ h1
  have p2 := witness_ball_bounds θ' h2
  have hcoord : ∀ idx : VanillaParamIdx witnessSetting.model,
      |(vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ) idx| ≤ r :=
    witnessParam_coord_abs_le le_rfl
  have hw0_diff : ∀ j : Fin 2, |(θ' 0).W j 0 - (θ 0).W j 0| ≤ r := fun j =>
    hcoord ⟨0, Sum.inl (j, 0)⟩
  have hb0_diff : ∀ j : Fin 2, |(θ' 0).b j - (θ 0).b j| ≤ r := fun j =>
    hcoord ⟨0, Sum.inr j⟩
  have hw1_diff : ∀ c j : Fin 2, |(θ' 1).W c j - (θ 1).W c j| ≤ r := fun c j =>
    hcoord ⟨1, Sum.inl (c, j)⟩
  have hb1_diff_c : ∀ c : Fin 2, |(θ' 1).b c - (θ 1).b c| ≤ r := fun c =>
    hcoord ⟨1, Sum.inr c⟩
  have hd_diff : ∀ j : Fin 2, |witnessReadoutDiff θ' j - witnessReadoutDiff θ j| ≤ 2 * r := by
    intro j
    have h0 := abs_le.mp (hw1_diff 0 j)
    have h1j := abs_le.mp (hw1_diff 1 j)
    dsimp [witnessReadoutDiff]
    rw [abs_le]
    constructor <;> linarith
  have hz_diff : ∀ j : Fin 2, |witnessZ0 θ' j u - witnessZ0 θ j u| ≤ 3 * r := by
    intro j
    have hx_pos : 1 ≤ witnessX u 0 ∧ witnessX u 0 ≤ 2 := by
      rcases witness_fin2_cases (B₁ 0) with hB | hB <;> dsimp [u] <;> rw [hB] <;>
        dsimp [witnessX] <;> norm_num
    dsimp [witnessZ0]
    have hx_abs_le : |witnessX u 0| ≤ 2 :=
      abs_le.mpr ⟨by linarith [hx_pos.1], hx_pos.2⟩
    have hmul : |((θ' 0).W j 0 - (θ 0).W j 0) * witnessX u 0| ≤ 2 * r :=
      (witness_abs_mul_le (hw0_diff j) hx_abs_le hr_nn).trans (by ring_nf; exact le_rfl)
    calc |(θ' 0).W j 0 * witnessX u 0 + (θ' 0).b j - ((θ 0).W j 0 * witnessX u 0 + (θ 0).b j)|
        = |((θ' 0).W j 0 - (θ 0).W j 0) * witnessX u 0 + ((θ' 0).b j - (θ 0).b j)| := by ring_nf
      _ ≤ |((θ' 0).W j 0 - (θ 0).W j 0) * witnessX u 0| + |(θ' 0).b j - (θ 0).b j| := abs_add_le _ _
      _ ≤ 2 * r + r := add_le_add hmul (hb0_diff j)
      _ = 3 * r := by ring
  have hprod_lip : ∀ (a' a b' b Ma Mb Ca Cb : ℝ),
      0 ≤ Ca → |a| ≤ Ma → |b'| ≤ Mb → |a' - a| ≤ Ca * r → |b' - b| ≤ Cb * r →
      |a' * b' - a * b| ≤ (Ma * Cb + Mb * Ca) * r := by
    intro a' a b' b Ma Mb Ca Cb hCa ha hb' hda hdb
    calc |a' * b' - a * b|
        = |(a' - a) * b' + a * (b' - b)| := by ring_nf
      _ ≤ |(a' - a) * b'| + |a * (b' - b)| := abs_add_le _ _
      _ = |a' - a| * |b'| + |a| * |b' - b| := by rw [abs_mul, abs_mul]
      _ ≤ (Ca * r) * Mb + Ma * (Cb * r) :=
          add_le_add
            (mul_le_mul hda hb' (abs_nonneg b') (mul_nonneg hCa hr_nn))
            (mul_le_mul ha hdb (abs_nonneg (b' - b)) (ha.trans' (abs_nonneg a)))
      _ = (Ma * Cb + Mb * Ca) * r := by ring
  have hM_diff : |witnessMargin θ' u - witnessMargin θ u| ≤ 22 * r := by
    have hp0 := hprod_lip
      (witnessReadoutDiff θ' 0) (witnessReadoutDiff θ 0)
      (witnessZ0 θ' 0 u) (witnessZ0 θ 0 u) 2 2 2 3 (by norm_num)
      (abs_le.mpr ⟨by linarith [(p1.hd_bd 0).1], by linarith [(p1.hd_bd 0).2]⟩)
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd 0 u).1], by linarith [(p2.hz0_bd 0 u).2]⟩)
      (by simpa using hd_diff 0) (by simpa using hz_diff 0)
    have hp1 := hprod_lip
      (witnessReadoutDiff θ' 1) (witnessReadoutDiff θ 1)
      (witnessZ0 θ' 1 u) (witnessZ0 θ 1 u) 2 2 2 3 (by norm_num)
      (abs_le.mpr ⟨by linarith [(p1.hd_bd 1).1], by linarith [(p1.hd_bd 1).2]⟩)
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd 1 u).1], by linarith [(p2.hz0_bd 1 u).2]⟩)
      (by simpa using hd_diff 1) (by simpa using hz_diff 1)
    have hb1_diff : |((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)| ≤ 2 * r := by
      have ha := abs_le.mp (hb1_diff_c 0)
      have hb := abs_le.mp (hb1_diff_c 1)
      rw [abs_le]; constructor <;> linarith
    calc |witnessMargin θ' u - witnessMargin θ u|
        = |(witnessReadoutDiff θ' 0 * witnessZ0 θ' 0 u - witnessReadoutDiff θ 0 * witnessZ0 θ 0 u) +
            (witnessReadoutDiff θ' 1 * witnessZ0 θ' 1 u - witnessReadoutDiff θ 1 * witnessZ0 θ 1 u) +
            (((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1))| := by
          dsimp [witnessMargin]; ring_nf
      _ ≤ |witnessReadoutDiff θ' 0 * witnessZ0 θ' 0 u - witnessReadoutDiff θ 0 * witnessZ0 θ 0 u| +
            |witnessReadoutDiff θ' 1 * witnessZ0 θ' 1 u - witnessReadoutDiff θ 1 * witnessZ0 θ 1 u| +
            |((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)| :=
          (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
      _ ≤ (2 * 3 + 2 * 2) * r + (2 * 3 + 2 * 2) * r + 2 * r :=
          add_le_add (add_le_add hp0 hp1) hb1_diff
      _ ≤ 22 * r := by linarith
  have hq_diff : |witnessQ θ' u - witnessQ θ u| ≤ 22 * r :=
    (witness_logistic_lipschitz (witnessMargin θ' u) (witnessMargin θ u)).trans hM_diff
  have hq1_abs : |witnessQ θ u| ≤ 1 :=
    abs_le.mpr ⟨by linarith [(p1.hq_bd u).1], (p1.hq_bd u).2⟩
  have hx_abs : |witnessX u 0| ≤ 2 := by
    rcases witness_fin2_cases (B₁ 0) with hB | hB <;> dsimp [u] <;> rw [hB] <;>
      dsimp [witnessX] <;> rw [abs_le] <;> norm_num
  have hmb_sub_0W : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inl (j, 0)⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 0).W j 0 -
          (vanillaSampleCEGrad witnessSetting u θ 0).W j 0 := fun j => by
    rw [PiLp.sub_apply, witness_euclid_mb_0W B₁ θ' j, witness_euclid_mb_0W B₁ θ j]
  have hmb_sub_0b : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inr j⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 0).b j -
          (vanillaSampleCEGrad witnessSetting u θ 0).b j := fun j => by
    rw [PiLp.sub_apply, witness_euclid_mb_0b B₁ θ' j, witness_euclid_mb_0b B₁ θ j]
  have hmb_sub_1W : ∀ c j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inl (c, j)⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 1).W c j -
          (vanillaSampleCEGrad witnessSetting u θ 1).W c j := fun c j => by
    rw [PiLp.sub_apply, witness_euclid_mb_1W B₁ θ' c j, witness_euclid_mb_1W B₁ θ c j]
  have hmb_sub_1b : ∀ c : Fin 2,
      (vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inr c⟩ =
        (vanillaSampleCEGrad witnessSetting u θ' 1).b c -
          (vanillaSampleCEGrad witnessSetting u θ 1).b c := fun c => by
    rw [PiLp.sub_apply, witness_euclid_mb_1b B₁ θ' c, witness_euclid_mb_1b B₁ θ c]
  have hw0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 0).W j 0 -
        (vanillaSampleCEGrad witnessSetting u θ 0).W j 0) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg0_W u j, p2.hg0_W u j]
    have hqd := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessReadoutDiff θ' j) (witnessReadoutDiff θ j) 1 2 22 2 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hd_bd j).1], by linarith [(p2.hd_bd j).2]⟩)
      hq_diff (hd_diff j)
    have habs :
        |-(witnessQ θ' u) * witnessReadoutDiff θ' j * witnessX u 0 -
          (-(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0)| ≤ 100 * r := by
      rw [show -(witnessQ θ' u) * witnessReadoutDiff θ' j * witnessX u 0 -
            (-(witnessQ θ u) * witnessReadoutDiff θ j * witnessX u 0) =
            -((witnessQ θ' u * witnessReadoutDiff θ' j -
              witnessQ θ u * witnessReadoutDiff θ j) * witnessX u 0) by ring, abs_neg]
      exact (witness_abs_mul_le hqd hx_abs (by positivity)).trans (by linarith [hr_nn])
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 0).b j -
        (vanillaSampleCEGrad witnessSetting u θ 0).b j) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg0_b u j, p2.hg0_b u j]
    have hqd := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessReadoutDiff θ' j) (witnessReadoutDiff θ j) 1 2 22 2 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hd_bd j).1], by linarith [(p2.hd_bd j).2]⟩)
      hq_diff (hd_diff j)
    have habs :
        |-(witnessQ θ' u) * witnessReadoutDiff θ' j -
          (-(witnessQ θ u) * witnessReadoutDiff θ j)| ≤ 100 * r := by
      calc |-(witnessQ θ' u) * witnessReadoutDiff θ' j -
            (-(witnessQ θ u) * witnessReadoutDiff θ j)|
          = |witnessQ θ' u * witnessReadoutDiff θ' j -
              witnessQ θ u * witnessReadoutDiff θ j| := by
            rw [show -(witnessQ θ' u) * witnessReadoutDiff θ' j -
              (-(witnessQ θ u) * witnessReadoutDiff θ j) =
              -(witnessQ θ' u * witnessReadoutDiff θ' j -
                witnessQ θ u * witnessReadoutDiff θ j) by ring, abs_neg]
        _ ≤ (1 * 2 + 2 * 22) * r := hqd
        _ ≤ 100 * r := by linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hw10_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 1).W 0 j -
        (vanillaSampleCEGrad witnessSetting u θ 1).W 0 j) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg1_W0 u j, p2.hg1_W0 u j]
    have hqz := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessZ0 θ' j u) (witnessZ0 θ j u) 1 2 22 3 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd j u).1], by linarith [(p2.hz0_bd j u).2]⟩)
      hq_diff (hz_diff j)
    have habs :
        |-(witnessQ θ' u) * witnessZ0 θ' j u - (-(witnessQ θ u) * witnessZ0 θ j u)| ≤ 100 * r := by
      calc |-(witnessQ θ' u) * witnessZ0 θ' j u - (-(witnessQ θ u) * witnessZ0 θ j u)|
          = |witnessQ θ' u * witnessZ0 θ' j u - witnessQ θ u * witnessZ0 θ j u| := by
            rw [show -(witnessQ θ' u) * witnessZ0 θ' j u - (-(witnessQ θ u) * witnessZ0 θ j u) =
              -(witnessQ θ' u * witnessZ0 θ' j u - witnessQ θ u * witnessZ0 θ j u) by ring, abs_neg]
        _ ≤ (1 * 3 + 2 * 22) * r := hqz
        _ ≤ 100 * r := by linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hw11_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad witnessSetting u θ' 1).W 1 j -
        (vanillaSampleCEGrad witnessSetting u θ 1).W 1 j) ^ 2 ≤ (100 * r) ^ 2 := by
    intro j
    rw [p1.hg1_W1 u j, p2.hg1_W1 u j]
    have hqz := hprod_lip (witnessQ θ' u) (witnessQ θ u)
      (witnessZ0 θ' j u) (witnessZ0 θ j u) 1 2 22 3 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hz0_bd j u).1], by linarith [(p2.hz0_bd j u).2]⟩)
      hq_diff (hz_diff j)
    have habs : |witnessQ θ' u * witnessZ0 θ' j u - witnessQ θ u * witnessZ0 θ j u| ≤ 100 * r :=
      hqz.trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb10_sq :
      ((vanillaSampleCEGrad witnessSetting u θ' 1).b 0 -
        (vanillaSampleCEGrad witnessSetting u θ 1).b 0) ^ 2 ≤ (100 * r) ^ 2 := by
    rw [p1.hg1_b0 u, p2.hg1_b0 u]
    have habs : |-(witnessQ θ' u) - -(witnessQ θ u)| ≤ 100 * r := by
      calc |-(witnessQ θ' u) - -(witnessQ θ u)| = |witnessQ θ' u - witnessQ θ u| := by
            rw [show -(witnessQ θ' u) - -(witnessQ θ u) = -(witnessQ θ' u - witnessQ θ u) by ring,
              abs_neg]
        _ ≤ 22 * r := hq_diff
        _ ≤ 100 * r := by linarith
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb11_sq :
      ((vanillaSampleCEGrad witnessSetting u θ' 1).b 1 -
        (vanillaSampleCEGrad witnessSetting u θ 1).b 1) ^ 2 ≤ (100 * r) ^ 2 := by
    rw [p1.hg1_b1 u, p2.hg1_b1 u]
    have habs : |witnessQ θ' u - witnessQ θ u| ≤ 100 * r := hq_diff.trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hnorm_sq :
      ‖vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad witnessSetting B₁ (vanillaParamsToEuclid θ)‖ ^ 2 ≤
        (1000 * r) ^ 2 := by
    rw [witness_euclid_norm_sq_eq, hmb_sub_0W 0, hmb_sub_0W 1, hmb_sub_0b 0, hmb_sub_0b 1,
      hmb_sub_1W 0 0, hmb_sub_1W 0 1, hmb_sub_1W 1 0, hmb_sub_1W 1 1,
      hmb_sub_1b 0, hmb_sub_1b 1]
    have hsum10 :
        10 * (100 * r) ^ 2 ≤ (1000 * r) ^ 2 := by nlinarith [sq_nonneg r]
    linarith [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
      hw10_sq 0, hw10_sq 1, hw11_sq 0, hw11_sq 1, hb10_sq, hb11_sq]
  exact le_of_sq_le_sq hnorm_sq (by positivity)

end
end
end Paper.CoherentFitting
