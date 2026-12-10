module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.BallBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.MarginAndGrad — `.tanh` Margin Stability & Gradient Lipschitz Bounds

Proves `tanh_theta0_orthCompl_le`, `tanh_step_stays_in_larger_ball`,
`tanh_step_margin_lower_bound` (via `tanh_mono`), `tanh_margin_lip`, and `tanh_grad_diff_lip`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma tanh_theta0_orthCompl_le :
    ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhTheta0)‖ ≤ 1 / 50 := by
  have hmem : vanillaParamsToEuclid tanhThetaSym ∈ tanhU0 := by
    refine ⟨fun c => ?_, rfl, fun c => ?_⟩
    · fin_cases c; rfl
    · fin_cases c <;> rfl
  have hsub_eq :
      Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhTheta0) =
        Paper.Math.DynamicEoS.orthComplProj tanhU0
          (vanillaParamsToEuclid tanhTheta0 - vanillaParamsToEuclid tanhThetaSym) := by
    rw [(Paper.Math.DynamicEoS.orthComplProj_properties tanhU0).1]
    have hzero : Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhThetaSym) = 0 := by
      unfold Paper.Math.DynamicEoS.orthComplProj
      rw [Submodule.starProjection_eq_self_iff.mpr hmem, sub_self]
    rw [hzero, sub_zero]
  have hproj_le :
      ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhTheta0)‖ ≤
        ‖vanillaParamsToEuclid tanhTheta0 - vanillaParamsToEuclid tanhThetaSym‖ := by
    rw [hsub_eq]
    exact (Paper.Math.DynamicEoS.orthComplProj_properties tanhU0).2.2 _
  have hdist_sq :
      ‖vanillaParamsToEuclid tanhTheta0 - vanillaParamsToEuclid tanhThetaSym‖ ^ 2 ≤
        (1 / 50 : ℝ) ^ 2 := by
    rw [tanh_euclid_norm_sq_eq]
    simp only [PiLp.sub_apply]
    change ((tanhTheta0 0).W 0 0 - (tanhThetaSym 0).W 0 0) ^ 2 +
        ((tanhTheta0 0).W 1 0 - (tanhThetaSym 0).W 1 0) ^ 2 +
        ((tanhTheta0 0).b 0 - (tanhThetaSym 0).b 0) ^ 2 +
        ((tanhTheta0 0).b 1 - (tanhThetaSym 0).b 1) ^ 2 +
        (((tanhTheta0 1).W 0 0 - (tanhThetaSym 1).W 0 0) ^ 2 +
          ((tanhTheta0 1).W 0 1 - (tanhThetaSym 1).W 0 1) ^ 2 +
          ((tanhTheta0 1).W 1 0 - (tanhThetaSym 1).W 1 0) ^ 2 +
          ((tanhTheta0 1).W 1 1 - (tanhThetaSym 1).W 1 1) ^ 2 +
          ((tanhTheta0 1).b 0 - (tanhThetaSym 1).b 0) ^ 2 +
          ((tanhTheta0 1).b 1 - (tanhThetaSym 1).b 1) ^ 2) ≤ (1 / 50 : ℝ) ^ 2
    dsimp [tanhTheta0, tanhThetaSym]
    norm_num
  exact hproj_le.trans (le_of_sq_le_sq hdist_sq (by norm_num))

lemma tanh_step_stays_in_larger_ball
    (θ : VanillaParams tanhSetting.model)
    (B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10) :
    ‖vanillaParamsToEuclid (vanillaCESGDStep tanhSetting B θ) -
      vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6 := by
  have hg_bd := (tanh_ball_bounds θ (hball.trans (by norm_num))).hgnorm B
  have hstep_eq :
      vanillaParamsToEuclid (vanillaCESGDStep tanhSetting B θ) =
        vanillaParamsToEuclid θ -
          tanhSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) := by
    ext ⟨i, s⟩; cases s <;> rfl
  rw [hstep_eq, sub_right_comm]
  calc ‖(vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) -
        tanhSetting.opt.η •
          vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)‖
      ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ +
          ‖tanhSetting.opt.η •
            vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)‖ :=
        norm_sub_le _ _
    _ ≤ 1 / 10 + tanhSetting.opt.η * 10 := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by dsimp [tanhSetting, tanhOpt]; norm_num)]
        exact add_le_add hball (mul_le_mul_of_nonneg_left hg_bd
          (by dsimp [tanhSetting, tanhOpt]; norm_num))
    _ ≤ 1 / 6 := by dsimp [tanhSetting, tanhOpt]; norm_num

lemma tanh_step_margin_lower_bound
    (θ : VanillaParams tanhSetting.model)
    (B : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10) :
    ∀ u : Fin 2,
      tanhTrueMargin θ u + 2 * tanhSetting.opt.η * tanhQ θ (B 0) ≤
        tanhTrueMargin (vanillaCESGDStep tanhSetting B θ) u := by
  intro u
  set θ' := vanillaCESGDStep tanhSetting B θ
  set uB := B 0
  set η := tanhSetting.opt.η
  have hη_pos : 0 < η := by dsimp [η, tanhSetting, tanhOpt]; norm_num
  have hp := tanh_ball_bounds θ (hball.trans (by norm_num))
  have hp' := tanh_ball_bounds θ' (tanh_step_stays_in_larger_ball θ B hball)
  rw [hp.htrue_eq u, hp'.htrue_eq u]
  have hq_nn : 0 ≤ tanhQ θ uB := by linarith [(hp.hq_bd uB).1]
  have hd_nn : ∀ j : Fin 2, 0 ≤ tanhReadoutDiff θ j := fun j => by linarith [(hp.hd_bd j).1]
  have hh_nn : ∀ j v : Fin 2, 0 ≤ tanhH0 θ j v := fun j v => (hp.hh0_bd j v).1.le
  have hs_nn : ∀ j v : Fin 2, 0 ≤ tanhS0 θ j v := fun j v => by linarith [(hp.hs0_bd j v).1]
  have hx_nn : ∀ v : Fin 2, 0 ≤ tanhX v 0 := fun v => by
    fin_cases v <;> dsimp [tanhX] <;> norm_num
  have hstep_coord : ∀ j : Fin 2,
      (θ' 0).W j 0 = (θ 0).W j 0 + η * tanhQ θ uB * tanhReadoutDiff θ j * tanhS0 θ j uB * tanhX uB 0 ∧
      (θ' 0).b j = (θ 0).b j + η * tanhQ θ uB * tanhReadoutDiff θ j * tanhS0 θ j uB ∧
      (θ' 1).W 0 j = (θ 1).W 0 j + η * tanhQ θ uB * tanhH0 θ j uB ∧
      (θ' 1).W 1 j = (θ 1).W 1 j - η * tanhQ θ uB * tanhH0 θ j uB := by
    intro j
    refine ⟨?_, ?_, ?_, ?_⟩
    · change (θ 0).W j 0 - η * (vanillaMiniBatchCEGrad tanhSetting B θ 0).W j 0 = _
      rw [tanh_mb_0W B θ j, hp.hg0_W uB j]; ring
    · change (θ 0).b j - η * (vanillaMiniBatchCEGrad tanhSetting B θ 0).b j = _
      rw [tanh_mb_0b B θ j, hp.hg0_b uB j]; ring
    · change (θ 1).W 0 j - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).W 0 j = _
      rw [tanh_mb_1W B θ 0 j, hp.hg1_W0 uB j]; ring
    · change (θ 1).W 1 j - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).W 1 j = _
      rw [tanh_mb_1W B θ 1 j, hp.hg1_W1 uB j]; ring
  have hstep_b1 :
      (θ' 1).b 0 = (θ 1).b 0 + η * tanhQ θ uB ∧
      (θ' 1).b 1 = (θ 1).b 1 - η * tanhQ θ uB := by
    refine ⟨?_, ?_⟩
    · change (θ 1).b 0 - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).b 0 = _
      rw [tanh_mb_1b B θ 0, hp.hg1_b0 uB]; ring
    · change (θ 1).b 1 - η * (vanillaMiniBatchCEGrad tanhSetting B θ 1).b 1 = _
      rw [tanh_mb_1b B θ 1, hp.hg1_b1 uB]
  have hprod_ge : ∀ j : Fin 2,
      tanhReadoutDiff θ j * tanhH0 θ j u ≤ tanhReadoutDiff θ' j * tanhH0 θ' j u := by
    intro j
    obtain ⟨hw0, hb0, hw10, hw11⟩ := hstep_coord j
    have hd_ge : tanhReadoutDiff θ j ≤ tanhReadoutDiff θ' j := by
      dsimp [tanhReadoutDiff]; rw [hw10, hw11]
      have : 0 ≤ 2 * η * tanhQ θ uB * tanhH0 θ j uB := by
        have := hh_nn j uB; positivity
      linarith
    have hz_ge : tanhZ0 θ j u ≤ tanhZ0 θ' j u := by
      dsimp [tanhZ0]; rw [hw0, hb0]
      have : 0 ≤ η * tanhQ θ uB * tanhReadoutDiff θ j * tanhS0 θ j uB *
          (tanhX uB 0 * tanhX u 0 + 1) := by
        have := hd_nn j; have := hs_nn j uB; have := hx_nn uB; have := hx_nn u; positivity
      linarith
    have hh_ge : tanhH0 θ j u ≤ tanhH0 θ' j u := tanh_mono hz_ge
    exact mul_le_mul hd_ge hh_ge (hh_nn j u) ((hd_nn j).trans hd_ge)
  dsimp [tanhMargin]
  rw [hstep_b1.1, hstep_b1.2]
  linarith [hprod_ge 0, hprod_ge 1]

lemma tanh_margin_lip
    (θ θ' : VanillaParams tanhSetting.model) (u : Fin 2)
    (h1 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6)
    (h2 : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6) :
    |tanhMargin θ' u - tanhMargin θ u| ≤ 22 * ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ := by
  set r := ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖
  have hr_nn : 0 ≤ r := norm_nonneg _
  have p1 := tanh_ball_bounds θ h1
  have p2 := tanh_ball_bounds θ' h2
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ) idx| ≤ r :=
    tanhParam_coord_abs_le le_rfl
  have hd_diff : ∀ j : Fin 2, |tanhReadoutDiff θ' j - tanhReadoutDiff θ j| ≤ 2 * r := fun j => by
    have h0 : -r ≤ (θ' 1).W 0 j - (θ 1).W 0 j ∧ (θ' 1).W 0 j - (θ 1).W 0 j ≤ r :=
      abs_le.mp (hcoord ⟨1, Sum.inl (0, j)⟩)
    have h1j : -r ≤ (θ' 1).W 1 j - (θ 1).W 1 j ∧ (θ' 1).W 1 j - (θ 1).W 1 j ≤ r :=
      abs_le.mp (hcoord ⟨1, Sum.inl (1, j)⟩)
    dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith
  have hx_abs : |tanhX u 0| ≤ 2 := by
    fin_cases u <;> dsimp [tanhX] <;> rw [abs_le] <;> norm_num
  have hh_diff : ∀ j : Fin 2, |tanhH0 θ' j u - tanhH0 θ j u| ≤ 3 * r := fun j => by
    have hw := hcoord ⟨0, Sum.inl (j, 0)⟩
    have hb := hcoord ⟨0, Sum.inr j⟩
    have hz : |tanhZ0 θ' j u - tanhZ0 θ j u| ≤ 3 * r := by
      calc |tanhZ0 θ' j u - tanhZ0 θ j u|
          = |((θ' 0).W j 0 - (θ 0).W j 0) * tanhX u 0 + ((θ' 0).b j - (θ 0).b j)| := by
            dsimp [tanhZ0]; ring_nf
        _ ≤ |((θ' 0).W j 0 - (θ 0).W j 0) * tanhX u 0| + |(θ' 0).b j - (θ 0).b j| := abs_add_le _ _
        _ ≤ r * 2 + r := add_le_add ((witness_abs_mul_le hw hx_abs hr_nn)) hb
        _ = 3 * r := by ring
    exact (vanillaActivation_eval_one_lipschitz .tanh (tanhZ0 θ' j u) (tanhZ0 θ j u)).trans hz
  have hp0 := witness_prod_lip hr_nn (tanhReadoutDiff θ' 0) (tanhReadoutDiff θ 0)
    (tanhH0 θ' 0 u) (tanhH0 θ 0 u) 2 1 2 3 (by norm_num)
    (abs_le.mpr ⟨by linarith [(p1.hd_bd 0).1], by linarith [(p1.hd_bd 0).2]⟩)
    (abs_le.mpr ⟨by linarith [(p2.hh0_bd 0 u).1], (p2.hh0_bd 0 u).2⟩)
    (hd_diff 0) (hh_diff 0)
  have hp1 := witness_prod_lip hr_nn (tanhReadoutDiff θ' 1) (tanhReadoutDiff θ 1)
    (tanhH0 θ' 1 u) (tanhH0 θ 1 u) 2 1 2 3 (by norm_num)
    (abs_le.mpr ⟨by linarith [(p1.hd_bd 1).1], by linarith [(p1.hd_bd 1).2]⟩)
    (abs_le.mpr ⟨by linarith [(p2.hh0_bd 1 u).1], (p2.hh0_bd 1 u).2⟩)
    (hd_diff 1) (hh_diff 1)
  have hb1_diff : |((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)| ≤ 2 * r := by
    have ha : -r ≤ (θ' 1).b 0 - (θ 1).b 0 ∧ (θ' 1).b 0 - (θ 1).b 0 ≤ r :=
      abs_le.mp (hcoord ⟨1, Sum.inr 0⟩)
    have hb : -r ≤ (θ' 1).b 1 - (θ 1).b 1 ∧ (θ' 1).b 1 - (θ 1).b 1 ≤ r :=
      abs_le.mp (hcoord ⟨1, Sum.inr 1⟩)
    rw [abs_le]; constructor <;> linarith
  calc |tanhMargin θ' u - tanhMargin θ u|
      = |(tanhReadoutDiff θ' 0 * tanhH0 θ' 0 u - tanhReadoutDiff θ 0 * tanhH0 θ 0 u) +
          (tanhReadoutDiff θ' 1 * tanhH0 θ' 1 u - tanhReadoutDiff θ 1 * tanhH0 θ 1 u) +
          (((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1))| := by
        dsimp [tanhMargin]; ring_nf
    _ ≤ |tanhReadoutDiff θ' 0 * tanhH0 θ' 0 u - tanhReadoutDiff θ 0 * tanhH0 θ 0 u| +
          |tanhReadoutDiff θ' 1 * tanhH0 θ' 1 u - tanhReadoutDiff θ 1 * tanhH0 θ 1 u| +
          |((θ' 1).b 0 - (θ' 1).b 1) - ((θ 1).b 0 - (θ 1).b 1)| :=
        (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
    _ ≤ (2 * 3 + 1 * 2) * r + (2 * 3 + 1 * 2) * r + 2 * r :=
        add_le_add (add_le_add hp0 hp1) hb1_diff
    _ ≤ 22 * r := by linarith

lemma tanh_grad_diff_lip
    (θ θ' : VanillaParams tanhSetting.model)
    (B₁ : Fin tanhSetting.opt.batchSize → Fin tanhSetting.data.n_samples)
    (h1 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6)
    (h2 : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6) :
    ‖vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ') -
      vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)‖ ≤
      1000 * ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ := by
  set u := B₁ 0
  set r := ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖
  have hr_nn : 0 ≤ r := norm_nonneg _
  have p1 := tanh_ball_bounds θ h1
  have p2 := tanh_ball_bounds θ' h2
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ) idx| ≤ r :=
    tanhParam_coord_abs_le le_rfl
  have hd_diff : ∀ j : Fin 2, |tanhReadoutDiff θ' j - tanhReadoutDiff θ j| ≤ 2 * r := fun j => by
    have h0 : -r ≤ (θ' 1).W 0 j - (θ 1).W 0 j ∧ (θ' 1).W 0 j - (θ 1).W 0 j ≤ r :=
      abs_le.mp (hcoord ⟨1, Sum.inl (0, j)⟩)
    have h1j : -r ≤ (θ' 1).W 1 j - (θ 1).W 1 j ∧ (θ' 1).W 1 j - (θ 1).W 1 j ≤ r :=
      abs_le.mp (hcoord ⟨1, Sum.inl (1, j)⟩)
    dsimp [tanhReadoutDiff]; rw [abs_le]; constructor <;> linarith
  have hx_abs : |tanhX u 0| ≤ 2 := by
    rcases witness_fin2_cases (B₁ 0) with hB | hB <;> dsimp [u] <;> rw [hB] <;>
      dsimp [tanhX] <;> rw [abs_le] <;> norm_num
  have hh_diff : ∀ j : Fin 2, |tanhH0 θ' j u - tanhH0 θ j u| ≤ 3 * r := fun j => by
    have hz : |tanhZ0 θ' j u - tanhZ0 θ j u| ≤ 3 * r := by
      calc |tanhZ0 θ' j u - tanhZ0 θ j u|
          = |((θ' 0).W j 0 - (θ 0).W j 0) * tanhX u 0 + ((θ' 0).b j - (θ 0).b j)| := by
            dsimp [tanhZ0]; ring_nf
        _ ≤ |((θ' 0).W j 0 - (θ 0).W j 0) * tanhX u 0| + |(θ' 0).b j - (θ 0).b j| := abs_add_le _ _
        _ ≤ r * 2 + r := add_le_add
            (witness_abs_mul_le (hcoord ⟨0, Sum.inl (j, 0)⟩) hx_abs hr_nn) (hcoord ⟨0, Sum.inr j⟩)
        _ = 3 * r := by ring
    exact (vanillaActivation_eval_one_lipschitz .tanh (tanhZ0 θ' j u) (tanhZ0 θ j u)).trans hz
  have hs_diff : ∀ j : Fin 2, |tanhS0 θ' j u - tanhS0 θ j u| ≤ 6 * r := fun j => by
    have hsum : |tanhH0 θ' j u + tanhH0 θ j u| ≤ 2 := by
      rw [abs_le]; constructor <;> linarith [(p1.hh0_bd j u).1, (p1.hh0_bd j u).2,
        (p2.hh0_bd j u).1, (p2.hh0_bd j u).2]
    calc |tanhS0 θ' j u - tanhS0 θ j u|
        = |-(tanhH0 θ' j u + tanhH0 θ j u) * (tanhH0 θ' j u - tanhH0 θ j u)| := by
          dsimp [tanhS0]; ring_nf
      _ = |tanhH0 θ' j u + tanhH0 θ j u| * |tanhH0 θ' j u - tanhH0 θ j u| := by
          rw [abs_mul, abs_neg]
      _ ≤ 2 * (3 * r) := mul_le_mul hsum (hh_diff j) (abs_nonneg _) (by norm_num)
      _ = 6 * r := by ring
  have hq_diff : |tanhQ θ' u - tanhQ θ u| ≤ 22 * r :=
    (tanh_logistic_lipschitz (tanhMargin θ' u) (tanhMargin θ u)).trans (tanh_margin_lip θ θ' u h1 h2)
  have hq1_abs : |tanhQ θ u| ≤ 1 := abs_le.mpr ⟨by linarith [(p1.hq_bd u).1], (p1.hq_bd u).2⟩
  have hq2_abs : |tanhQ θ' u| ≤ 1 := abs_le.mpr ⟨by linarith [(p2.hq_bd u).1], (p2.hq_bd u).2⟩
  have hds_diff : ∀ j : Fin 2,
      |tanhQ θ' u * tanhReadoutDiff θ' j * tanhS0 θ' j u -
        tanhQ θ u * tanhReadoutDiff θ j * tanhS0 θ j u| ≤ 100 * r := fun j => by
    have hqd := witness_prod_lip hr_nn (tanhQ θ' u) (tanhQ θ u)
      (tanhReadoutDiff θ' j) (tanhReadoutDiff θ j) 1 2 22 2 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hd_bd j).1], by linarith [(p2.hd_bd j).2]⟩) hq_diff (hd_diff j)
    have hqd1 : |tanhQ θ u * tanhReadoutDiff θ j| ≤ 2 :=
      (witness_abs_mul_le hq1_abs
        (abs_le.mpr ⟨by linarith [(p1.hd_bd j).1], by linarith [(p1.hd_bd j).2]⟩ :
          |tanhReadoutDiff θ j| ≤ 2)
        (by norm_num)).trans_eq (by norm_num)
    have hs2 : |tanhS0 θ' j u| ≤ 1 :=
      abs_le.mpr ⟨by linarith [(p2.hs0_bd j u).1], (p2.hs0_bd j u).2⟩
    have hfull := witness_prod_lip hr_nn
      (tanhQ θ' u * tanhReadoutDiff θ' j) (tanhQ θ u * tanhReadoutDiff θ j)
      (tanhS0 θ' j u) (tanhS0 θ j u) 2 1 46 6 (by norm_num) hqd1 hs2
      (hqd.trans_eq (by ring)) (hs_diff j)
    exact hfull.trans (by linarith)
  have hw0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad tanhSetting u θ' 0).W j 0 -
        (vanillaSampleCEGrad tanhSetting u θ 0).W j 0) ^ 2 ≤ (200 * r) ^ 2 := fun j => by
    rw [p1.hg0_W u j, p2.hg0_W u j]
    have habs :
        |-(tanhQ θ' u) * tanhReadoutDiff θ' j * tanhS0 θ' j u * tanhX u 0 -
          (-(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u * tanhX u 0)| ≤ 200 * r := by
      rw [show -(tanhQ θ' u) * tanhReadoutDiff θ' j * tanhS0 θ' j u * tanhX u 0 -
          (-(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u * tanhX u 0) =
        -((tanhQ θ' u * tanhReadoutDiff θ' j * tanhS0 θ' j u -
          tanhQ θ u * tanhReadoutDiff θ j * tanhS0 θ j u) * tanhX u 0) by ring, abs_neg]
      exact (witness_abs_mul_le (hds_diff j) hx_abs (by positivity)).trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb0_sq : ∀ j : Fin 2,
      ((vanillaSampleCEGrad tanhSetting u θ' 0).b j -
        (vanillaSampleCEGrad tanhSetting u θ 0).b j) ^ 2 ≤ (200 * r) ^ 2 := fun j => by
    rw [p1.hg0_b u j, p2.hg0_b u j]
    have habs :
        |-(tanhQ θ' u) * tanhReadoutDiff θ' j * tanhS0 θ' j u -
          (-(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u)| ≤ 200 * r := by
      rw [show -(tanhQ θ' u) * tanhReadoutDiff θ' j * tanhS0 θ' j u -
          (-(tanhQ θ u) * tanhReadoutDiff θ j * tanhS0 θ j u) =
        -(tanhQ θ' u * tanhReadoutDiff θ' j * tanhS0 θ' j u -
          tanhQ θ u * tanhReadoutDiff θ j * tanhS0 θ j u) by ring, abs_neg]
      exact (hds_diff j).trans (by linarith)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hw1_sq : ∀ c j : Fin 2,
      ((vanillaSampleCEGrad tanhSetting u θ' 1).W c j -
        (vanillaSampleCEGrad tanhSetting u θ 1).W c j) ^ 2 ≤ (200 * r) ^ 2 := fun c j => by
    have hqh := witness_prod_lip hr_nn (tanhQ θ' u) (tanhQ θ u)
      (tanhH0 θ' j u) (tanhH0 θ j u) 1 1 22 3 (by norm_num) hq1_abs
      (abs_le.mpr ⟨by linarith [(p2.hh0_bd j u).1], (p2.hh0_bd j u).2⟩) hq_diff (hh_diff j)
    rcases witness_fin2_cases c with rfl | rfl
    · rw [p1.hg1_W0 u j, p2.hg1_W0 u j]
      have habs : |-(tanhQ θ' u) * tanhH0 θ' j u - -(tanhQ θ u) * tanhH0 θ j u| ≤ 200 * r := by
        rw [show -(tanhQ θ' u) * tanhH0 θ' j u - -(tanhQ θ u) * tanhH0 θ j u =
          -(tanhQ θ' u * tanhH0 θ' j u - tanhQ θ u * tanhH0 θ j u) by ring, abs_neg]
        exact hqh.trans (by linarith)
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
    · rw [p1.hg1_W1 u j, p2.hg1_W1 u j]
      have habs : |tanhQ θ' u * tanhH0 θ' j u - tanhQ θ u * tanhH0 θ j u| ≤ 200 * r :=
        hqh.trans (by linarith)
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb1_sq : ∀ c : Fin 2,
      ((vanillaSampleCEGrad tanhSetting u θ' 1).b c -
        (vanillaSampleCEGrad tanhSetting u θ 1).b c) ^ 2 ≤ (200 * r) ^ 2 := fun c => by
    rcases witness_fin2_cases c with rfl | rfl
    · rw [p1.hg1_b0 u, p2.hg1_b0 u]
      have habs : |-(tanhQ θ' u) - -(tanhQ θ u)| ≤ 200 * r := by
        rw [show -(tanhQ θ' u) - -(tanhQ θ u) = -(tanhQ θ' u - tanhQ θ u) by ring, abs_neg]
        exact hq_diff.trans (by linarith)
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
    · rw [p1.hg1_b1 u, p2.hg1_b1 u]
      have habs : |tanhQ θ' u - tanhQ θ u| ≤ 200 * r := hq_diff.trans (by linarith)
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hmb_sub_0W : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inl (j, 0)⟩ =
        (vanillaSampleCEGrad tanhSetting u θ' 0).W j 0 -
          (vanillaSampleCEGrad tanhSetting u θ 0).W j 0 := fun j => by
    rw [PiLp.sub_apply, tanh_euclid_mb_0W B₁ θ' j, tanh_euclid_mb_0W B₁ θ j]
  have hmb_sub_0b : ∀ j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)) ⟨0, Sum.inr j⟩ =
        (vanillaSampleCEGrad tanhSetting u θ' 0).b j -
          (vanillaSampleCEGrad tanhSetting u θ 0).b j := fun j => by
    rw [PiLp.sub_apply, tanh_euclid_mb_0b B₁ θ' j, tanh_euclid_mb_0b B₁ θ j]
  have hmb_sub_1W : ∀ c j : Fin 2,
      (vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inl (c, j)⟩ =
        (vanillaSampleCEGrad tanhSetting u θ' 1).W c j -
          (vanillaSampleCEGrad tanhSetting u θ 1).W c j := fun c j => by
    rw [PiLp.sub_apply, tanh_euclid_mb_1W B₁ θ' c j, tanh_euclid_mb_1W B₁ θ c j]
  have hmb_sub_1b : ∀ c : Fin 2,
      (vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)) ⟨1, Sum.inr c⟩ =
        (vanillaSampleCEGrad tanhSetting u θ' 1).b c -
          (vanillaSampleCEGrad tanhSetting u θ 1).b c := fun c => by
    rw [PiLp.sub_apply, tanh_euclid_mb_1b B₁ θ' c, tanh_euclid_mb_1b B₁ θ c]
  have hnorm_sq :
      ‖vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ') -
        vanillaEuclidMiniBatchCEGrad tanhSetting B₁ (vanillaParamsToEuclid θ)‖ ^ 2 ≤
        (1000 * r) ^ 2 := by
    rw [tanh_euclid_norm_sq_eq, hmb_sub_0W 0, hmb_sub_0W 1, hmb_sub_0b 0, hmb_sub_0b 1,
      hmb_sub_1W 0 0, hmb_sub_1W 0 1, hmb_sub_1W 1 0, hmb_sub_1W 1 1,
      hmb_sub_1b 0, hmb_sub_1b 1]
    have hsum10 : 10 * (200 * r) ^ 2 ≤ (1000 * r) ^ 2 := by nlinarith [sq_nonneg r]
    linarith [hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
      hw1_sq 0 0, hw1_sq 0 1, hw1_sq 1 0, hw1_sq 1 1, hb1_sq 0, hb1_sq 1]
  exact le_of_sq_le_sq hnorm_sq (by positivity)

end
end
end Paper.CoherentFitting
