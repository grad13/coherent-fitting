module

public import Paper.Witnesses.SharedStageReLU.Validate.BoxSignalBounds
public import Paper.Witnesses.Common.NonDegenerateWitnessGateV2
public import Paper.Witnesses.Common.TwoLayer.ValleyGraphPoincare
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Validate.StandingInstantiation — Layer 4: `(A1)–(A4)` & `NonDegenerateWitnessGate_v2`

Constructs complete, explicit instances of:
- `StandingAssumption2_DistinctMiniBatch` (`sharedStandingA2`),
- `StandingAssumption1_StepSize` (`sharedStandingA1`),
- `StandingAssumption3_SmallFullRankInit` (`sharedStandingA3`) + `FullRankFirstLayer` (`shared_fullRankFirstLayer`),
- `StandingAssumption4_DataLaplacian` (`sharedStandingA4` via `witness_mkDataGraphPoincare_valleyGraph`),
- `NonDegenerateWitnessGate_v2` (`sharedNonDegenerateGateV2`) + positive-measure corridor box (`sharedOpenBox_in_corridor`),
for any `P : SharedTwoStageParams` satisfying `SharedStageValid P`.
-/

namespace Paper.Witnesses.SharedStageReLU

open Matrix Paper.Vanilla Paper.CoherentFitting Paper.Witnesses.Common
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Standing Assumptions `(A2)` and `(A1)` -/

def sharedStandingA2 (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    StandingAssumption2_DistinctMiniBatch P.setting (sharedStageArch P hV) where
  E₀ := fun _ _ => 1
  hE₀_pos := fun _ _ => one_pos
  ActiveHolonomyPair := fun _ b₁ b₂ =>
    vanillaMiniBatchCEGrad P.setting b₁ P.initParams ≠ vanillaMiniBatchCEGrad P.setting b₂ P.initParams
  b₁ := fun _ _ => ⟨0, P.hn_pos⟩
  b₂ := fun _ _ => ⟨P.k_sib * P.q_clean, by
    have := P.hk_half; have := P.hq_clean
    dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C, SharedTwoStageParams.k_sib]
    nlinarith⟩
  hb_distinct _ h := by
    have h0 := congrArg (fun b => (b ⟨0, P.hm_b⟩).val) h
    have hq : 0 < P.q_clean := by have := P.hq_clean; omega
    have hk : 0 < P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
    dsimp at h0; nlinarith
  hb_active _s hgrad := by
    let j0 : Fin P.m := ⟨0, P.hm_pos⟩
    let col0 : Fin P.d := ⟨0, P.hd_pos⟩
    let u0 : Fin P.n := ⟨0, P.hn_pos⟩
    let u1 : Fin P.n := ⟨P.k_sib * P.q_clean, by
      have := P.hk_half; have := P.hq_clean
      dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C, SharedTwoStageParams.k_sib]
      nlinarith⟩
    have hconst : ∀ u : Fin P.n,
        (vanillaMiniBatchCEGrad P.setting (fun _ : Fin P.m_b => u) P.initParams 0).W j0 col0 =
          (vanillaSampleCEGrad P.setting u P.initParams 0).W j0 col0 := fun u => by
      have hm_b : (0 : ℝ) < (P.m_b : ℝ) := Nat.cast_pos.mpr P.hm_b
      change (P.m_b : ℝ)⁻¹ * ∑ _r : Fin P.m_b, (vanillaSampleCEGrad P.setting u P.initParams 0).W j0 col0 = _
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      exact inv_mul_cancel_left₀ hm_b.ne' _
    have hneg : (vanillaMiniBatchCEGrad P.setting (fun _ : Fin P.m_b => u0) P.initParams 0).W j0 col0 < 0 := by
      rw [hconst u0]; exact box_init_sample0_grad00_neg P hV
    have hzero : (vanillaMiniBatchCEGrad P.setting (fun _ : Fin P.m_b => u1) P.initParams 0).W j0 col0 = 0 := by
      rw [hconst u1, shared_vanillaSampleCEGrad_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt u1 P.initParams j0 col0]
      have hq : 0 < P.q_clean := by have := P.hq_clean; omega
      have hk : 0 < P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
      have hu1_cl : u1.val < P.n_clean := by
        dsimp [u1, SharedTwoStageParams.n_clean, SharedTwoStageParams.C, SharedTwoStageParams.k_sib]; nlinarith
      have hpu1 : P.isPlusSample u1 = false := by
        change (if u1.val < P.n_clean then decide (u1.val / P.q_clean < P.k_sib) else _) = false
        rw [ite_eq_left hu1_cl, decide_eq_false_iff_not]
        change ¬ (P.k_sib * P.q_clean) / P.q_clean < P.k_sib
        rw [Nat.mul_div_left _ hq]; exact lt_irrefl _
      have hpj0 : P.isPlusUnit j0 = true := by
        change decide (0 / P.q_rep < P.k_sib) = true
        rw [Nat.zero_div, decide_eq_true_eq]; exact hk
      have hpre := (initPre_bounds P hV j0 u1).2 (by rw [hpj0, hpu1]; decide)
      exact ite_eq_right (not_lt.mpr (le_trans hpre (by linarith [hV.hσ_pos])))
    have hcoord := congrArg (fun g => (g 0).W j0 col0) hgrad
    exact lt_irrefl 0 (lt_of_eq_of_lt (hcoord.trans hzero).symm hneg)

def sharedStandingA1 (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    StandingAssumption1_StepSize P.setting (sharedStageArch P hV) (sharedStandingA2 P hV) where
  InSubEoSRegion := fun s θ => (sharedStageArch P hV).StageCorridor s θ
  lam_w := fun _ => 1
  hlam_w_pos := fun _ => one_pos
  C_ov := 0
  hC_ov_nn := le_rfl
  R_taylor := fun _ => 0
  hR_taylor_nn := fun _ => le_rfl
  η_cat := 2
  hη_pos := hV.hη_pos
  hη_lt_cat := hV.hη_lt
  hcat_subEoS := fun _ => by norm_num

/-! ## Section 2: Corridor Residence, Positive Seeds, `(A3)`, and `FullRankFirstLayer` -/

lemma box_in_StageCorridor (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (s : Fin 2) :
    (sharedStageArch P hV).StageCorridor s θ := by
  have hball : (sharedStageArch P hV).InParamBall θ := by
    unfold VanillaStageArchitecture.InParamBall; dsimp [sharedStageArch]
    have htri := norm_add_le (vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams) (vanillaParamsToEuclid P.initParams)
    rw [sub_add_cancel] at htri
    linarith [valid_span_le_one P hV]
  have htube : (sharedStageArch P hV).InStageTube s θ := by
    unfold VanillaStageArchitecture.InStageTube
    have hle := (Paper.Math.DynamicEoS.orthComplProj_properties ((sharedStageArch P hV).U s.castSucc)).2.2
      (vanillaParamsToEuclid θ)
    have hr : (sharedStageArch P hV).R_par = (sharedStageArch P hV).δ_tube s.castSucc := rfl
    exact hle.trans (le_trans hball (le_of_eq hr))
  exact ⟨hball, htube, hθ⟩

lemma box_s_pos_bounds (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (s : Fin 2) :
    P.ε_span / 4 < (sharedStageArch P hV).s_pos_of s θ ∧
    P.ε_span / 2 ≤ (sharedStageArch P hV).s_pos_of s P.initParams := by
  let j0 := sharedUnitIdx P 0; let j1 := sharedUnitIdx P 1
  let col2 : Fin P.d := ⟨2, by have := P.hk_half; dsimp [SharedTwoStageParams.d, SharedTwoStageParams.k_sib]; omega⟩
  have hk_ge4 : 4 ≤ P.k_sib * P.q_rep := by
    have := P.hk_half; have := P.hq_rep; dsimp [SharedTwoStageParams.k_sib]; nlinarith
  have hsp : P.spanUnitIdx (col2.val - 2) = 1 := by
    dsimp [SharedTwoStageParams.spanUnitIdx, col2]; exact ite_eq_left (by omega)
  have hj0_w : (P.initParams 0).W j0 col2 = 0 := by
    change (if col2.val = 0 then (if P.isPlusUnit j0 then 3 * P.σ_w else -3 * P.σ_w) else if col2.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col2.val - 2) = j0.val then P.ε_span else 0) = 0
    rw [ite_eq_right (by dsimp [col2]; omega), ite_eq_right (by dsimp [col2]; omega), ite_eq_right (by rw [hsp]; change (1 : ℕ) ≠ 0; decide)]
  have hj1_w : (P.initParams 0).W j1 col2 = P.ε_span := by
    change (if col2.val = 0 then (if P.isPlusUnit j1 then 3 * P.σ_w else -3 * P.σ_w) else if col2.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col2.val - 2) = j1.val then P.ε_span else 0) = P.ε_span
    rw [ite_eq_right (by dsimp [col2]; omega), ite_eq_right (by dsimp [col2]; omega), ite_eq_left (by rw [hsp]; change (1 : ℕ) = 1; rfl)]
  have hcoord_le : ∀ (ϑ : VanillaParams P.setting.model),
      (((ϑ 0).W j0 col2 - (ϑ 0).W j1 col2) / 2) ^ 2 ≤ ‖(sharedStageArch P hV).Δw_of s ϑ‖ ^ 2 := fun ϑ => by
    rw [euclidSpace_norm_sq_eq_sum]
    change (((ϑ 0).W j0 col2 - (ϑ 0).W j1 col2) / 2) ^ 2 ≤ ∑ col : Fin P.d, (((sharedStageArch P hV).Δw_of s ϑ) col) ^ 2
    have hpt : (((sharedStageArch P hV).Δw_of s ϑ) col2) ^ 2 = (((ϑ 0).W j0 col2 - (ϑ 0).W j1 col2) / 2) ^ 2 := by
      change ((1 / 2 : ℝ) * ((ϑ 0).W j0 col2 - (ϑ 0).W j1 col2)) ^ 2 = _; ring
    rw [← hpt]
    exact Finset.single_le_sum (f := fun col => (((sharedStageArch P hV).Δw_of s ϑ) col) ^ 2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ col2)
  have horth : ∀ ϑ : VanillaParams P.setting.model,
      2 * ‖(sharedStageArch P hV).Δw_of s ϑ‖ ^ 2 ≤ ((sharedStageArch P hV).s_pos_of s ϑ) ^ 2 := fun ϑ => by
    change 2 * ‖vanillaFirstLayerPairHalfDiff P.setting ((sharedStageArch P hV).splitPair s).1
      ((sharedStageArch P hV).splitPair s).2 ϑ‖ ^ 2 ≤
      ‖Paper.Math.DynamicEoS.orthComplProj ((sharedStageArch P hV).U s.castSucc) (vanillaParamsToEuclid ϑ)‖ ^ 2
    exact vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl P.setting ((sharedStageArch P hV).U s.castSucc)
      ((sharedStageArch P hV).splitPair s).1 ((sharedStageArch P hV).splitPair s).2
      ((sharedStageArch P hV).hsplitPair_sym s) ϑ
  have hs_nn : ∀ ϑ, 0 ≤ (sharedStageArch P hV).s_pos_of s ϑ := fun _ => norm_nonneg _
  have hs0 : P.ε_span / 2 ≤ (sharedStageArch P hV).s_pos_of s P.initParams := by
    have h1 := hcoord_le P.initParams
    rw [hj0_w, hj1_w] at h1
    have h2 : (P.ε_span / 2) ^ 2 ≤ ((sharedStageArch P hV).s_pos_of s P.initParams) ^ 2 := by
      nlinarith [horth P.initParams]
    exact le_of_sq_le_sq h2 (hs_nn P.initParams)
  have hd_coord : ∀ j : Fin P.m, |(θ 0).W j col2 - (P.initParams 0).W j col2| ≤ P.ε_span / 4 := fun j => by
    have hsq : ((θ 0).W j col2 - (P.initParams 0).W j col2) ^ 2 ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ^ 2 := by
      rw [euclidSpace_norm_sq_eq_sum]
      exact Finset.single_le_sum (f := fun idx => ((vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams) idx) ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ ⟨0, Sum.inl (j, col2)⟩)
    exact le_of_sq_le_sq (by simpa [sq_abs] using hsq.trans (pow_le_pow_left₀ (norm_nonneg _) hθ 2))
      (by linarith [hV.hspan_pos])
  have hθ_gap : P.ε_span / 4 ≤ |((θ 0).W j0 col2 - (θ 0).W j1 col2) / 2| := by
    have h0 := abs_le.mp (hd_coord j0); have h1 := abs_le.mp (hd_coord j1)
    rw [hj0_w] at h0; rw [hj1_w] at h1
    have hle : ((θ 0).W j0 col2 - (θ 0).W j1 col2) / 2 ≤ -(P.ε_span / 4) := by linarith
    exact le_trans (by linarith) (neg_le_abs _)
  have hsq_gap : 2 * (P.ε_span / 4) ^ 2 ≤ ((sharedStageArch P hV).s_pos_of s θ) ^ 2 := by
    have h1 : (P.ε_span / 4) ^ 2 ≤ (((θ 0).W j0 col2 - (θ 0).W j1 col2) / 2) ^ 2 :=
      (pow_le_pow_left₀ (by linarith [hV.hspan_pos]) hθ_gap 2).trans_eq (sq_abs _)
    nlinarith [hcoord_le θ, horth θ]
  have hlt_sq : (P.ε_span / 4) ^ 2 < ((sharedStageArch P hV).s_pos_of s θ) ^ 2 := by
    have hpos_sq : 0 < (P.ε_span / 4) ^ 2 := sq_pos_of_pos (by linarith [hV.hspan_pos])
    linarith
  exact ⟨lt_of_pow_lt_pow_left₀ 2 (hs_nn θ) hlt_sq, hs0⟩

lemma box_subsetMargin_abs_le (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (S : Finset (Fin P.n)) (c_pos c_neg : Fin P.C) :
    |vanillaSubsetMargin P.setting S c_pos c_neg θ| ≤ (1 / 32 : ℝ) := by
  unfold vanillaSubsetMargin
  by_cases hS : S = ∅
  · subst hS; rw [Finset.sum_empty, zero_div, abs_zero]; norm_num
  · have hc_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hS))
    rw [abs_div, abs_of_pos hc_pos, div_le_iff₀ hc_pos]
    calc |∑ u ∈ S, (vanillaLogits P.modelConfig θ (P.datasetX u) c_pos - vanillaLogits P.modelConfig θ (P.datasetX u) c_neg)|
        ≤ ∑ u ∈ S, |vanillaLogits P.modelConfig θ (P.datasetX u) c_pos - vanillaLogits P.modelConfig θ (P.datasetX u) c_neg| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _u ∈ S, (1 / 32 : ℝ) := Finset.sum_le_sum fun u _ =>
          (abs_sub _ _).trans (by linarith [shared_box_logits_abs_le P hV hθ u c_pos, shared_box_logits_abs_le P hV hθ u c_neg])
      _ = (1 / 32 : ℝ) * (S.card : ℝ) := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]

def sharedStandingA3 (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    StandingAssumption3_SmallFullRankInit P.setting (sharedStageArch P hV) (sharedStandingA1 P hV) P.initParams :=
  let hθ0 : ‖vanillaParamsToEuclid P.initParams - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4 := by
    rw [sub_self, norm_zero]; linarith [hV.hspan_pos]
  { r_EoS := (sharedStageArch P hV).r_loc P.initParams + 1
    hr0_lt_EoS := by linarith
    hθ0_subEoS := fun s => box_in_StageCorridor P hV hθ0 s
    lam_w0 := 1
    M_unpinched := 0
    r_act := 1
    γ_target := 4 / 5
    γ_warm := 1 / 2
    hM_unpinched_nn := le_rfl
    hr_act_pos := one_pos
    hγ_target_pos := by norm_num
    hγ_target_lt1 := by norm_num
    hlam0_pos := one_pos
    hsmall_eos := by dsimp [sharedStageArch]; linarith [hV.hη_pos, hV.hη_lt]
    κ₀ := 1 / 10
    hκ0_nn := by norm_num
    hκ0_lt_γ0 := by dsimp [sharedStageArch]; norm_num
    hinit_output_scale := fun u c c' =>
      (abs_sub _ _).trans (by linarith [shared_box_logits_abs_le P hV hθ0 u c, shared_box_logits_abs_le P hV hθ0 u c'])
    hm_noisy0_lt := by
      have hm := (abs_le.mp (box_subsetMargin_abs_le P hV hθ0 (sharedStageArch P hV).noisyPool
        (sharedStageArch P hV).noisyPosClass (sharedStageArch P hV).noisyNegClass)).2
      dsimp [VanillaStageArchitecture.m_noisy_of, sharedStageArch] at hm ⊢; linarith
    δ_init := fun _ => P.ε_span / 2
    hδ_init_pos := fun _ => by linarith [hV.hspan_pos]
    hseed0 := fun s => (box_s_pos_bounds P hV hθ0 s).2
    hθ0_corridor := fun s => box_in_StageCorridor P hV hθ0 s }

theorem shared_fullRankFirstLayer (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    FullRankFirstLayer P.setting P.initParams :=
  sharedInitParams_fullRankFirstLayer P hV.hσ_pos hV.hspan_pos

/-! ## Section 3: Standing Assumption `(A4)` via Label-Free Two-Scale Valley-Graph Poincaré -/

def sharedStandingA4 (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    StandingAssumption4_DataLaplacian P.setting (sharedStageArch P hV) (sharedStandingA1 P hV) (sharedStandingA3 P hV) :=
  let μ₀ : ℝ := P.A0_t / (P.q_rep : ℝ)
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  have hμ₀_pos : 0 < μ₀ := div_pos hV.hA0_pos hq
  let dgSpec : ValleyGraphPoincareSpec P.setting (sharedStageArch P hV) :=
    { r_val := 2 * P.ε_cl
      ε_br := 1 / 16
      hε_pos := by norm_num
      hε_le := by norm_num
      u_dir := fun _ _ => WithLp.toLp 2 (fun _ : Fin 1 => (1 : ℝ))
      hu_dir_bd := fun _ _ _ => by
        let v1 : EuclideanSpace ℝ (Fin 1) := WithLp.toLp 2 (fun _ : Fin 1 => (1 : ℝ))
        change ‖v1‖ ≤ 1
        rw [← Real.sqrt_sq (norm_nonneg v1), ← Real.sqrt_one, euclidSpace_norm_sq_eq_sum, Fin.sum_univ_one]
        exact Real.sqrt_le_sqrt (by change (1 : ℝ) ^ 2 ≤ 1; norm_num)
      β_s := fun _ => (2 / 5 : ℝ) * μ₀
      hβ_s_pos := fun _ => by positivity
      hcoh_sig := fun s _ hcorr _ _ => box_gpool_mean_inner_ge P hV hcorr.2.2 s
      M_cap := fun _ => 2 * (P.n : ℝ) * ((P.n : ℝ) - 1) * (5 * μ₀) ^ 2
      hM_frob_le := fun s => witness_M_frob_sq_sup_valleyGraph_le_of_norm (sharedStageArch P hV) s
        (2 * P.ε_cl) (by norm_num) fun θ u hcorr => box_gpool_ub P hV hcorr.2.2 s u
      hdouble_supp_cap := fun _ => by
        have hn_ge2 : (2 : ℝ) ≤ (P.n : ℝ) := by exact_mod_cast P.hn_ge_two
        have hn_pos : (0 : ℝ) < (P.n : ℝ) := by linarith
        have hmb_ge : (20000 : ℝ) ≤ (P.m_b : ℝ) := by exact_mod_cast hV.hm_b_large
        have hmb_pos : (0 : ℝ) < (P.m_b : ℝ) := by linarith
        have hden_pos : 0 < ((1 / 16 : ℝ) * (P.n : ℝ) ^ 2) * (P.m_b : ℝ) :=
          mul_pos (mul_pos (by norm_num) (sq_pos_of_pos hn_pos)) hmb_pos
        have hnum_nn : 0 ≤ 2 * (P.n : ℝ) * ((P.n : ℝ) - 1) * (5 * μ₀) ^ 2 := by
          have : (0 : ℝ) ≤ (P.n : ℝ) - 1 := by linarith
          positivity
        have hsq : (2 * Real.sqrt (2 * (P.n : ℝ) * ((P.n : ℝ) - 1) * (5 * μ₀) ^ 2 /
              (((1 / 16 : ℝ) * (P.n : ℝ) ^ 2) * (P.m_b : ℝ)))) ^ 2 ≤
            ((2 / 5 : ℝ) * μ₀) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt (div_nonneg hnum_nn hden_pos.le)]
          rw [show (2 : ℝ) ^ 2 * (2 * (P.n : ℝ) * ((P.n : ℝ) - 1) * (5 * μ₀) ^ 2 /
                (((1 / 16 : ℝ) * (P.n : ℝ) ^ 2) * (P.m_b : ℝ))) =
              (200 * μ₀ ^ 2 * ((P.n : ℝ) * ((P.n : ℝ) - 1))) /
                (((1 / 16 : ℝ) * (P.n : ℝ) ^ 2) * (P.m_b : ℝ)) by ring,
            div_le_iff₀ hden_pos]
          have hnn1 : (P.n : ℝ) * ((P.n : ℝ) - 1) ≤ (P.n : ℝ) ^ 2 := by nlinarith
          have h200 : 200 * μ₀ ^ 2 * ((P.n : ℝ) * ((P.n : ℝ) - 1)) ≤ 200 * μ₀ ^ 2 * (P.n : ℝ) ^ 2 :=
            mul_le_mul_of_nonneg_left hnn1 (by positivity)
          have h425 : 200 * μ₀ ^ 2 * (P.n : ℝ) ^ 2 ≤
              (4 / 25 : ℝ) * μ₀ ^ 2 * (((1 / 16 : ℝ) * (P.n : ℝ) ^ 2) * (P.m_b : ℝ)) := by
            have hcmp : (200 : ℝ) ≤ (4 / 25 : ℝ) * ((1 / 16 : ℝ) * (P.m_b : ℝ)) := by linarith
            nlinarith [mul_nonneg (sq_nonneg μ₀) (sq_nonneg (P.n : ℝ))]
          rw [show ((2 / 5 : ℝ) * μ₀) ^ 2 = (4 / 25 : ℝ) * μ₀ ^ 2 by ring]
          linarith
        exact le_of_sq_le_sq hsq (by positivity) }
  let dg := witness_mkDataGraphPoincare_valleyGraph dgSpec
  { a_min := (2 / 5 : ℝ) * μ₀
    ξ_bar := (1 / 5 : ℝ) * μ₀
    ha_min_pos := by positivity
    hphase0_snr := by
      dsimp [sharedStandingA3, sharedStageArch]
      have hsq : ((1 / 5 : ℝ) * μ₀) ^ 2 < ((4 / 5 : ℝ) * ((2 / 5 : ℝ) * μ₀) * ‖sharedBCoh P‖) ^ 2 := by
        simp only [mul_pow, sharedBCoh_norm_sq P]
        nlinarith [sq_pos_of_pos hμ₀_pos]
      exact lt_of_pow_lt_pow_left₀ 2 (by positivity) hsq
    ha_gain_lb := fun j θ hall _ => box_poolAGain_lb P hV (hall 0).2.2 j
    hξ_ub := fun j θ hall => box_poolXi_ub P hV (hall 0).2.2 j
    W_graph := dg.W_graph
    hW_sym := dg.hW_sym
    lam_in := dg.lam_in
    hlam_in_pos := dg.hlam_in_pos
    hpoincare_gap := dg.hpoincare_gap
    u_dir := dg.u_dir
    hu_dir_bd := dg.hu_dir_bd
    β_s := dg.β_s
    hβ_s_pos := dg.hβ_s_pos
    hcoh_sig := dg.hcoh_sig
    hdouble_supp_snr := dg.hdouble_supp_snr }

/-- **Non-Complete Two-Scale Valley Geometry (`sharedStandingA4_valleyGraph_noncomplete`)**:
The `(A4)` valley graph `W := (sharedStandingA4 P hV).W_graph` (`valleyAffinityMatrix P.setting.data.X (2 * P.ε_cl) (1 / 16)`)
assigns weight `1` to every distinct intra-class clean pair `u ≠ v`, and bridge weight `1 / 16 ≠ 1`
between clean sample `0` and noisy sample `n_clean` whenever `2 * P.ε_cl < P.r_id`. -/
theorem sharedStandingA4_valleyGraph_noncomplete (P : SharedTwoStageParams) (hV : SharedStageValid P)
    (hsep : 2 * P.ε_cl < P.r_id) :
    let W := (sharedStandingA4 P hV).W_graph
    (∀ u v : Fin P.n, u ≠ v → u.val < P.n_clean → v.val < P.n_clean →
      u.val / P.q_clean = v.val / P.q_clean →
      ‖P.setting.data.X u - P.setting.data.X v‖ ≤ 2 * P.ε_cl ∧ W u v = 1) ∧
    (let u0 : Fin P.n := ⟨0, P.hn_pos⟩
     let un : Fin P.n := ⟨P.n_clean, by dsimp [SharedTwoStageParams.n]; omega⟩
     u0 ≠ un ∧ 2 * P.ε_cl < ‖P.setting.data.X u0 - P.setting.data.X un‖ ∧
     W u0 un = (1 / 16 : ℝ) ∧ W u0 un ≠ 1) := by
  intro W
  have hW_eq : W = valleyAffinityMatrix P.setting.data.X (2 * P.ε_cl) (1 / 16) := rfl
  refine ⟨fun u v huv hu_cl hv_cl hcls => ?_, ?_⟩
  · have hnorm : ‖P.setting.data.X u - P.setting.data.X v‖ ≤ 2 * P.ε_cl := by
      rw [pi_norm_le_iff_of_nonneg (by linarith [hV.hε0])]
      intro col
      change |P.datasetX u col - P.datasetX v col| ≤ 2 * P.ε_cl
      have hplus : P.isPlusSample u = P.isPlusSample v := by
        simp only [SharedTwoStageParams.isPlusSample, hu_cl, hv_cl, ↓reduceIte, hcls]
      dsimp [SharedTwoStageParams.datasetX]
      by_cases hc0 : col.val = 0
      · simp [hc0, hplus]; linarith [hV.hε0]
      · by_cases hc1 : col.val = 1
        · simp [hc1]; linarith [hV.hε0]
        · by_cases hck : col.val < 2 + P.k_sib
          · simp [hc0, hc1, hck, hu_cl, hv_cl, hcls]; linarith [hV.hε0]
          · have hbd : ∀ w : Fin P.n, w.val < P.n_clean →
                |if col.val = 2 + P.k_sib + w.val then P.ε_cl else 0| ≤ P.ε_cl := fun w _ => by
              split_ifs <;> [exact (abs_of_pos hV.hε0).le; (rw [abs_zero]; exact hV.hε0.le)]
            simp only [hc0, hc1, hck, ↓reduceIte, hu_cl, hv_cl]
            exact (abs_sub _ _).trans (by linarith [hbd u hu_cl, hbd v hv_cl])
    refine ⟨hnorm, ?_⟩
    rw [hW_eq]
    unfold valleyAffinityMatrix
    rw [Matrix.of_apply, ite_eq_right huv, ite_eq_left hnorm]
  · let u0 : Fin P.n := ⟨0, P.hn_pos⟩
    let un : Fin P.n := ⟨P.n_clean, by dsimp [SharedTwoStageParams.n]; omega⟩
    have hn_cl_pos : 0 < P.n_clean := by
      have := P.hk_half; have := P.hq_clean
      dsimp [SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; nlinarith
    have hne : u0 ≠ un := fun h => by
      have hv := congrArg Fin.val h; dsimp [u0, un] at hv; omega
    let coln : Fin P.d := ⟨2 + P.k_sib + P.n_clean, by
      dsimp [SharedTwoStageParams.d, SharedTwoStageParams.n]; omega⟩
    have hX0 : P.datasetX u0 coln = 0 := by
      unfold SharedTwoStageParams.datasetX
      have hcol : coln.val = 2 + P.k_sib + P.n_clean := rfl
      have hu0 : u0.val = 0 := rfl
      split_ifs <;> first | rfl | omega
    have hXn : P.datasetX un coln = P.r_id := by
      unfold SharedTwoStageParams.datasetX
      have hcol : coln.val = 2 + P.k_sib + P.n_clean := rfl
      have hun : un.val = P.n_clean := rfl
      split_ifs <;> first | rfl | omega
    have hgt : 2 * P.ε_cl < ‖P.setting.data.X u0 - P.setting.data.X un‖ := by
      have hcoord : P.r_id ≤ ‖(P.setting.data.X u0 - P.setting.data.X un) coln‖ := by
        change P.r_id ≤ |P.datasetX u0 coln - P.datasetX un coln|
        rw [hX0, hXn, zero_sub, abs_neg, abs_of_pos hV.hr0]
      exact lt_of_lt_of_le hsep (hcoord.trans (norm_le_pi_norm _ coln))
    have hW_un : W u0 un = (1 / 16 : ℝ) := by
      rw [hW_eq]
      unfold valleyAffinityMatrix
      rw [Matrix.of_apply, ite_eq_right hne, ite_eq_right (not_le.mpr hgt)]
    exact ⟨hne, hgt, hW_un, by rw [hW_un]; norm_num⟩

/-! ## Section 4: `NonDegenerateWitnessGate_v2` & Positive-Measure Open Corridor Box -/

theorem sharedNonDegenerateGateV2 (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    NonDegenerateWitnessGate_v2 2 P.C P.n P.m_b
      (fun s => (sharedStageArch P hV).stageMarginObs s P.initParams)
      ((P.q_clean : ℝ) / (P.n : ℝ))
      ((2 : ℝ) / (P.n : ℝ))
      (sharedStageArch P hV).γ₀
      (P.ε_span / 4) := by
  have hθ0 : ‖vanillaParamsToEuclid P.initParams - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4 := by
    rw [sub_self, norm_zero]; linarith [hV.hspan_pos]
  have hm_bd : ∀ s : Fin 2, |(sharedStageArch P hV).stageMarginObs s P.initParams| ≤ (1 / 32 : ℝ) := fun s => by
    unfold VanillaStageArchitecture.stageMarginObs
    have hpert : ∀ dw x, symmetricSplitCoarsePerturb P.setting.model.activation ((sharedStageArch P hV).w_bar s)
        ((sharedStageArch P hV).u_coarse s) ((sharedStageArch P hV).v₀ s) ((sharedStageArch P hV).Δv s) dw x = 0 := by
      intro dw x; dsimp [symmetricSplitCoarsePerturb, sharedStageArch]; exact inner_zero_left _
    simp_rw [hpert, Finset.sum_const_zero, zero_div, add_zero]
    exact box_subsetMargin_abs_le P hV hθ0 _ _ _
  have hn_pos : (0 : ℝ) < (P.n : ℝ) := Nat.cast_pos.mpr P.hn_pos
  have hC_pos : (0 : ℝ) < (P.C : ℝ) := Nat.cast_pos.mpr P.hC_pos
  refine
    { hC_ge_two := by have := P.hk_half; dsimp [SharedTwoStageParams.C]; omega
      hInitMarginSmall := fun s => (hm_bd s).trans (by norm_num)
      hClassBalance := ?_
      hMiniBatch := ⟨P.hm_b, hV.hm_b_le⟩
      hPositiveMeasureBox := by linarith [hV.hspan_pos]
      hMarginGap := fun s => by
        have := (abs_le.mp (hm_bd s)).2
        change (7 / 8 : ℝ) ≤ 1 - (sharedStageArch P hV).stageMarginObs s P.initParams
        linarith
      hNonemptyNoisy := div_pos (by norm_num) hn_pos }
  rw [div_le_div_iff₀ (by positivity) hn_pos, one_mul]
  have hn_le : (P.n : ℝ) ≤ 2 * (P.C : ℝ) * (P.q_clean : ℝ) := by
    have hCq : 2 ≤ P.C * P.q_clean := by
      have := P.hk_half; have := P.hq_clean; dsimp [SharedTwoStageParams.C]; nlinarith
    exact_mod_cast (by dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean]; nlinarith : P.n ≤ 2 * P.C * P.q_clean)
  exact hn_le.trans_eq (by ring)

theorem sharedOpenBox_in_corridor (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4) :
    (sharedStageArch P hV).InAllCorridors θ ∧
    (∀ s : Fin 2, 0 < (sharedStageArch P hV).s_pos_of s θ) ∧
    (∀ s : Fin 2, (sharedStageArch P hV).stageMarginObs s θ < (sharedStageArch P hV).γ₀) := by
  refine ⟨fun s => box_in_StageCorridor P hV hθ s,
    fun s => lt_trans (by linarith [hV.hspan_pos]) (box_s_pos_bounds P hV hθ s).1, fun s => ?_⟩
  unfold VanillaStageArchitecture.stageMarginObs
  have hpert : ∀ dw x, symmetricSplitCoarsePerturb P.setting.model.activation ((sharedStageArch P hV).w_bar s)
      ((sharedStageArch P hV).u_coarse s) ((sharedStageArch P hV).v₀ s) ((sharedStageArch P hV).Δv s) dw x = 0 := by
    intro dw x; dsimp [symmetricSplitCoarsePerturb, sharedStageArch]; exact inner_zero_left _
  simp_rw [hpert, Finset.sum_const_zero, zero_div, add_zero]
  have hm := (abs_le.mp (box_subsetMargin_abs_le P hV hθ
    ((sharedStageArch P hV).cleanPool s) ((sharedStageArch P hV).posClass s) ((sharedStageArch P hV).negClass s))).2
  change vanillaSubsetMargin P.setting ((sharedStageArch P hV).cleanPool s)
    ((sharedStageArch P hV).posClass s) ((sharedStageArch P hV).negClass s) θ < 1
  linarith

end
end
end Paper.Witnesses.SharedStageReLU
