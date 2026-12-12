module

public import Paper.Witnesses.SharedStageReLU.Validate.BoxLogitBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Validate.BoxSignalBounds — Layer 4: Open-Ball Phase-0 SNR & Gradient Bounds

Derives the Phase-0 coherent gain lower bound (`2/5 * A0_t / q_rep ≤ poolAGainLoc`),
orthogonal residual ceiling (`‖poolXiLoc‖ ≤ 1/5 * A0_t / q_rep`), and per-sample stage-gradient
feature cap (`‖g_pool_of s θ u‖ ≤ 5 * A0_t / q_rep`) uniformly on the open ball
`‖θ_E - θ₀_E‖ ≤ P.ε_span / 4`.
-/

namespace Paper.Witnesses.SharedStageReLU

open Matrix Paper.Vanilla Paper.CoherentFitting
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private def unitCoeff (P : SharedTwoStageParams) (θ : VanillaParams P.setting.model)
    (j₀ : Fin P.m) (u : Fin P.n) : ℝ :=
  -(∑ c : Fin P.C, vanillaCELogitGrad (vanillaLogits P.modelConfig θ (P.datasetX u)) (P.datasetY u) c * (θ 1).W c j₀)

private lemma box_unitCoeff_err_bd (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (k : Fin 2) (u : Fin P.n) :
    |unitCoeff P θ (sharedUnitIdx P k) u - (P.initParams 1).W (P.datasetY u) (sharedUnitIdx P k)| ≤
      (5 / 32 : ℝ) * (P.A0_t / (P.q_rep : ℝ)) ∧
    |unitCoeff P θ (sharedUnitIdx P k) u| ≤ (69 / 32 : ℝ) * (P.A0_t / (P.q_rep : ℝ)) := by
  let j₀ := sharedUnitIdx P k; let μ₀ := P.A0_t / (P.q_rep : ℝ)
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  have hΔW1 : ∀ c : Fin P.C, |(θ 1).W c j₀ - (P.initParams 1).W c j₀| ≤ P.ε_span / 4 := fun c => by
    have hcoord : ((θ 1).W c j₀ - (P.initParams 1).W c j₀) ^ 2 ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ^ 2 := by
      rw [euclidSpace_norm_sq_eq_sum]
      exact Finset.single_le_sum (f := fun idx => ((vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams) idx) ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ ⟨1, Sum.inl (c, j₀)⟩)
    exact le_of_sq_le_sq (by simpa [sq_abs] using hcoord.trans (pow_le_pow_left₀ (norm_nonneg _) hθ 2)) (by linarith [hV.hspan_pos])
  let z : Fin P.C → ℝ := vanillaLogits P.modelConfig θ (P.datasetX u); let y := P.datasetY u
  have hsm_prop := (vanillaCELoss_properties z y).2.1
  have hcoeff_eq : unitCoeff P θ j₀ u = (θ 1).W y j₀ - ∑ c : Fin P.C, vanillaSoftmax z c * (θ 1).W c j₀ := by
    dsimp [unitCoeff, vanillaCELogitGrad]; simp_rw [sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul]
    rw [Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ y)]; ring
  have hsum0 : ∑ c : Fin P.C, (P.C : ℝ)⁻¹ * (P.initParams 1).W c j₀ = 0 := by
    rw [← Finset.mul_sum, initW1_sum_eq_zero_unit0 P (sharedUnitIdx_unitClass P k), mul_zero]
  have hsplit : unitCoeff P θ j₀ u - (P.initParams 1).W y j₀ =
      ((θ 1).W y j₀ - (P.initParams 1).W y j₀) -
      ∑ c : Fin P.C, vanillaSoftmax z c * ((θ 1).W c j₀ - (P.initParams 1).W c j₀) -
      ∑ c : Fin P.C, (vanillaSoftmax z c - (P.C : ℝ)⁻¹) * (P.initParams 1).W c j₀ := by
    rw [hcoeff_eq]; simp_rw [mul_sub, sub_mul, Finset.sum_sub_distrib, hsum0]; ring
  have hT2 : |∑ c : Fin P.C, vanillaSoftmax z c * ((θ 1).W c j₀ - (P.initParams 1).W c j₀)| ≤ P.ε_span / 4 := by
    calc |∑ c, _| ≤ ∑ c, vanillaSoftmax z c * |(θ 1).W c j₀ - (P.initParams 1).W c j₀| :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun c _ => by rw [abs_mul, abs_of_pos (hsm_prop.1 c)])
      _ ≤ ∑ c, vanillaSoftmax z c * (P.ε_span / 4) := Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hΔW1 c) (hsm_prop.1 c).le
      _ = P.ε_span / 4 := by rw [← Finset.sum_mul, hsm_prop.2, one_mul]
  have hT3 : |∑ c : Fin P.C, (vanillaSoftmax z c - (P.C : ℝ)⁻¹) * (P.initParams 1).W c j₀| ≤ (3 / 32 : ℝ) * μ₀ := by
    have hC_pos : (0 : ℝ) < (P.C : ℝ) := Nat.cast_pos.mpr P.hC_pos
    have hsm_u : ∀ c : Fin P.C, |vanillaSoftmax z c - (P.C : ℝ)⁻¹| ≤ (3 / 64 : ℝ) * (P.C : ℝ)⁻¹ := fun c => by
      have h := origin_softmax_expansion (C := P.C) z c (by norm_num : (0 : ℝ) ≤ 1 / 64)
        (by norm_num : (1 / 64 : ℝ) ≤ 1 / 4) (shared_box_logits_abs_le P hV hθ u)
      rw [← one_div]; exact h.trans_eq (by ring)
    calc |∑ c, _| ≤ ∑ c, |vanillaSoftmax z c - (P.C : ℝ)⁻¹| * |(P.initParams 1).W c j₀| :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun c _ => by rw [abs_mul])
      _ ≤ ∑ _c : Fin P.C, ((3 / 64 : ℝ) * (P.C : ℝ)⁻¹ * (2 * μ₀)) :=
          Finset.sum_le_sum fun c _ => mul_le_mul (hsm_u c)
            ((initW1_abs_le P hV c j₀).trans (by dsimp [μ₀]; rw [add_div]; linarith [div_le_div_of_nonneg_right hV.hB0_le hq.le]))
            (abs_nonneg _) (by positivity)
      _ = (3 / 32 : ℝ) * μ₀ := by
          have hsum : (P.C : ℝ) * ((3 / 64 : ℝ) * (P.C : ℝ)⁻¹ * (2 * μ₀)) = (3 / 32 : ℝ) * μ₀ * ((P.C : ℝ) * (P.C : ℝ)⁻¹) := by ring
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hsum, mul_inv_cancel₀ hC_pos.ne', mul_one]
  have hsp_bd : P.ε_span / 4 ≤ (1 / 32 : ℝ) * μ₀ := hV.hspan_A0.trans_eq (by dsimp [μ₀]; rw [div_eq_mul_inv, _root_.mul_inv_rev, div_eq_mul_inv]; ring)
  have herr : |unitCoeff P θ j₀ u - (P.initParams 1).W y j₀| ≤ (5 / 32 : ℝ) * μ₀ := by
    rw [hsplit]; have := (abs_sub _ _).trans (add_le_add ((abs_sub _ _).trans (add_le_add (hΔW1 y) hT2)) hT3); linarith [hsp_bd]
  have hw : |(P.initParams 1).W y j₀| ≤ 2 * μ₀ :=
    (initW1_abs_le P hV y j₀).trans (by dsimp [μ₀]; rw [add_div]; linarith [div_le_div_of_nonneg_right hV.hB0_le hq.le])
  exact ⟨herr, by linarith [abs_sub_abs_le_abs_sub (unitCoeff P θ j₀ u) ((P.initParams 1).W y j₀)]⟩

private lemma box_grad_col_eq (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (k : Fin 2) (u : Fin P.n) (col : Fin P.d) :
    -(vanillaSampleCEGrad P.setting u θ 0).W (sharedUnitIdx P k) col =
      if P.isPlusSample u = true then unitCoeff P θ (sharedUnitIdx P k) u * P.datasetX u col else 0 := by
  have hj₀p : P.isPlusUnit (sharedUnitIdx P k) = true := by
    simp [SharedTwoStageParams.isPlusUnit, sharedUnitIdx_unitClass,
      (by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega : 0 < P.k_sib)]
  rw [shared_vanillaSampleCEGrad_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt u θ (sharedUnitIdx P k) col]
  by_cases hu : P.isPlusSample u = true
  · rw [ite_eq_left hu, ite_eq_left ((box_pre_bounds P hV hθ (sharedUnitIdx P k) u).1 (hj₀p.trans hu.symm)).1]
    dsimp [unitCoeff]; ring
  · rw [ite_eq_right hu, ite_eq_right (not_lt.mpr ((box_pre_bounds P hV hθ (sharedUnitIdx P k) u).2 (fun h => hu (hj₀p ▸ h.symm))).le), neg_zero]

private lemma initW1_class_formula (P : SharedTwoStageParams) (k : Fin 2) (c : Fin P.k_sib) :
    (P.initParams 1).W ⟨c.val, by have := c.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩ (sharedUnitIdx P k) =
      P.A0_t / (P.q_rep : ℝ) + (if c.val = 0 then P.B0_t / (P.q_rep : ℝ) else if c.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) := by
  change P.initW1Entry ⟨c.val, by have := c.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩ (sharedUnitIdx P k) = _
  unfold SharedTwoStageParams.initW1Entry
  have hj0 := sharedUnitIdx_unitClass P k; have hk_pos : 0 < P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
  have hsib : P.siblingPartner ⟨0, P.hC_pos⟩ = ⟨1, by have := P.hk_half; dsimp [SharedTwoStageParams.C]; omega⟩ := by ext; simp [SharedTwoStageParams.siblingPartner]
  simp only [hj0, hk_pos, c.isLt, hsib, ite_true]
  by_cases hc0 : c.val = 0
  · rw [ite_eq_left (Fin.ext hc0), ite_eq_left hc0]
  · rw [ite_eq_right (fun h => hc0 (congrArg Fin.val h)), ite_eq_right hc0]
    by_cases hc1 : c.val = 1
    · rw [ite_eq_left (Fin.ext hc1), ite_eq_left hc1]; ring
    · rw [ite_eq_right (fun h => hc1 (congrArg Fin.val h)), ite_eq_right hc1]; ring

private lemma poolGrad_coord_eq (P : SharedTwoStageParams) (θ : VanillaParams P.setting.model)
    (k : Fin 2) (col : Fin P.d) :
    (-vanillaFirstLayerUnitPoolGrad P.setting (sharedUnitIdx P k) θ) col =
      (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, -(vanillaSampleCEGrad P.setting u θ 0).W (sharedUnitIdx P k) col := by
  let j₀ : Fin (P.setting.model.widths 1) := sharedUnitIdx P k; let col₀ : Fin (P.setting.model.widths 0) := col
  unfold vanillaFirstLayerUnitPoolGrad
  change -((P.n : ℝ)⁻¹ * (∑ u : Fin P.n, (WithLp.toLp 2 fun c : Fin (P.setting.model.widths 0) => (vanillaSampleCEGrad P.setting u θ 0).W j₀ c)).ofLp col₀) = _
  rw [WithLp.ofLp_sum, Finset.sum_apply]
  change -((P.n : ℝ)⁻¹ * ∑ u : Fin P.n, (vanillaSampleCEGrad P.setting u θ 0).W j₀ col₀) = (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, -(vanillaSampleCEGrad P.setting u θ 0).W j₀ col₀
  rw [Finset.sum_neg_distrib]; ring

private lemma box_gpool_col_01 (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (k : Fin 2) (col : Fin P.d) (hc : col.val = 0 ∨ col.val = 1) :
    (-vanillaFirstLayerUnitPoolGrad P.setting (sharedUnitIdx P k) θ) col =
      (1 / 2 : ℝ) * ((P.n : ℝ)⁻¹ * ∑ u : Fin P.n, if P.isPlusSample u = true then unitCoeff P θ (sharedUnitIdx P k) u else 0) := by
  rw [poolGrad_coord_eq]
  simp_rw [box_grad_col_eq P hV hθ k _ col]
  have hpt : ∀ u : Fin P.n, (if P.isPlusSample u = true then unitCoeff P θ (sharedUnitIdx P k) u * P.datasetX u col else 0) =
      (1 / 2 : ℝ) * (if P.isPlusSample u = true then unitCoeff P θ (sharedUnitIdx P k) u else 0) := fun u => by
    by_cases hu : P.isPlusSample u = true
    · rw [ite_eq_left hu, ite_eq_left hu]
      have hX : P.datasetX u col = 1 / 2 := by
        dsimp [SharedTwoStageParams.datasetX]; rcases hc with h0 | h1
        · rw [ite_eq_left h0, ite_eq_left hu]
        · rw [ite_eq_right (by omega : col.val ≠ 0), ite_eq_left h1]
      rw [hX]; ring
    · rw [ite_eq_right hu, ite_eq_right hu, mul_zero]
  simp_rw [hpt, ← Finset.mul_sum]; ring

private lemma box_poolAGain_eq (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (k : Fin 2) :
    poolAGainLoc P.setting (sharedUnitIdx P) (sharedBCoh P) k θ =
      (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, if P.isPlusSample u = true then unitCoeff P θ (sharedUnitIdx P k) u else 0 := by
  unfold poolAGainLoc; rw [sharedBCoh_norm_sq, PiLp.inner_apply]; simp only [RCLike.inner_apply, conj_trivial]
  let c0 : Fin P.d := ⟨0, P.hd_pos⟩; let c1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  have hsum : ∑ col : Fin P.d, (sharedBCoh P) col * (-vanillaFirstLayerUnitPoolGrad P.setting (sharedUnitIdx P k) θ) col =
      ∑ col ∈ ({c0, c1} : Finset (Fin P.d)), (sharedBCoh P) col * (-vanillaFirstLayerUnitPoolGrad P.setting (sharedUnitIdx P k) θ) col := by
    symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
    simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff, c0, c1] at hnot
    rw [show (sharedBCoh P) col = 0 from by change (if col.val = 0 ∨ col.val = 1 then (1 / 2 : ℝ) else 0) = 0; exact ite_eq_right (by omega), zero_mul]
  change (∑ col : Fin P.d, (sharedBCoh P) col * (-vanillaFirstLayerUnitPoolGrad P.setting (sharedUnitIdx P k) θ) col) / (1 / 2) = _
  rw [hsum, Finset.sum_pair (by simp [c0, c1]), box_gpool_col_01 P hV hθ k c0 (Or.inl rfl), box_gpool_col_01 P hV hθ k c1 (Or.inr rfl)]
  have hc0 : (sharedBCoh P) c0 = 1 / 2 := by change (if (0 : ℕ) = 0 ∨ (0 : ℕ) = 1 then (1 / 2 : ℝ) else 0) = 1 / 2; simp
  have hc1 : (sharedBCoh P) c1 = 1 / 2 := by change (if (1 : ℕ) = 0 ∨ (1 : ℕ) = 1 then (1 / 2 : ℝ) else 0) = 1 / 2; simp
  rw [hc0, hc1]; ring

lemma box_poolAGain_lb (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (k : Fin 2) :
    (2 / 5 : ℝ) * (P.A0_t / (P.q_rep : ℝ)) ≤ poolAGainLoc P.setting (sharedUnitIdx P) (sharedBCoh P) k θ := by
  let j₀ := sharedUnitIdx P k; let μ₀ := P.A0_t / (P.q_rep : ℝ)
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  have hμ₀_pos : 0 < μ₀ := div_pos hV.hA0_pos hq
  have hn_pos : (0 : ℝ) < (P.n : ℝ) := Nat.cast_pos.mpr P.hn_pos
  rw [box_poolAGain_eq P hV hθ k, mul_comm (P.n : ℝ)⁻¹, ← div_eq_mul_inv, le_div_iff₀ hn_pos]
  let S_cl : Fin P.k_sib → Finset (Fin P.n) := fun c =>
    Finset.univ.filter fun u : Fin P.n => u.val < P.n_clean ∧ u.val / P.q_clean = c.val
  let S_plus_cl := Finset.univ.filter fun u : Fin P.n => u.val < P.n_clean ∧ u.val / P.q_clean < P.k_sib
  have hpart : S_plus_cl = Finset.univ.biUnion S_cl := by
    ext u; simp only [S_plus_cl, S_cl, Finset.mem_filter, Finset.mem_biUnion, Finset.mem_univ, true_and]
    exact ⟨fun ⟨h1, h2⟩ => ⟨⟨u.val / P.q_clean, h2⟩, h1, rfl⟩, fun ⟨c, h1, h2⟩ => ⟨h1, h2 ▸ c.isLt⟩⟩
  have hdisj : ∀ a ∈ (Finset.univ : Finset (Fin P.k_sib)), ∀ b ∈ (Finset.univ : Finset (Fin P.k_sib)),
      a ≠ b → Disjoint (S_cl a) (S_cl b) := fun a _ b _ hab => Finset.disjoint_left.mpr fun u ha hb =>
    hab (Fin.ext ((Finset.mem_filter.mp ha).2.2.symm.trans (Finset.mem_filter.mp hb).2.2))
  have hcl_sum : (P.k_sib : ℝ) * (P.q_clean : ℝ) * (27 / 32 : ℝ) * μ₀ ≤
      ∑ u ∈ S_plus_cl, (if P.isPlusSample u = true then unitCoeff P θ j₀ u else 0) := by
    rw [hpart, Finset.sum_biUnion hdisj]
    have hterm : ∀ c : Fin P.k_sib,
        let cC : Fin P.C := ⟨c.val, by have := c.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩
        (P.q_clean : ℝ) * (P.initParams 1).W cC j₀ - (P.q_clean : ℝ) * (5 / 32 : ℝ) * μ₀ ≤
          ∑ u ∈ S_cl c, (if P.isPlusSample u = true then unitCoeff P θ j₀ u else 0) := fun c => by
      dsimp only
      let cC : Fin P.C := ⟨c.val, by have := c.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩
      have hle : ∑ _u ∈ S_cl c, ((P.initParams 1).W cC j₀ - (5 / 32 : ℝ) * μ₀) ≤
          ∑ u ∈ S_cl c, (if P.isPlusSample u = true then unitCoeff P θ j₀ u else 0) := Finset.sum_le_sum fun u hu => by
        have ⟨hu1, hu2⟩ := (Finset.mem_filter.mp hu).2
        rw [ite_eq_left (by simp [SharedTwoStageParams.isPlusSample, hu1, hu2, c.isLt] : P.isPlusSample u = true)]
        have hyu : P.datasetY u = cC := Fin.ext (by simp [SharedTwoStageParams.datasetY, hu1, hu2, cC])
        have := (abs_le.mp (box_unitCoeff_err_bd P hV hθ k u).1).1; rw [hyu] at this; linarith
      rwa [Finset.sum_const, card_cleanClass P c.val (by have := c.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega),
        nsmul_eq_mul, mul_sub, ← mul_assoc] at hle
    have hsum_k : ∑ c : Fin P.k_sib, (P.initParams 1).W ⟨c.val, by have := c.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩ j₀ = (P.k_sib : ℝ) * μ₀ := by
      rw [Finset.sum_congr rfl fun c _ => initW1_class_formula P k c, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hk2 : 2 ≤ P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
      let k0 : Fin P.k_sib := ⟨0, by omega⟩; let k1 : Fin P.k_sib := ⟨1, by omega⟩
      rw [show ∑ c : Fin P.k_sib, (if c.val = 0 then P.B0_t / (P.q_rep : ℝ) else if c.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) =
          ∑ c ∈ ({k0, k1} : Finset (Fin P.k_sib)), _ from by
        symm; refine Finset.sum_subset (Finset.subset_univ _) fun c _ hnot => ?_
        simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff, k0, k1] at hnot
        rw [ite_eq_right hnot.1, ite_eq_right hnot.2], Finset.sum_pair (by simp [k0, k1])]
      dsimp [k0, k1, μ₀]; ring
    calc (P.k_sib : ℝ) * (P.q_clean : ℝ) * (27 / 32 : ℝ) * μ₀
        = ∑ c : Fin P.k_sib, ((P.q_clean : ℝ) * (P.initParams 1).W ⟨c.val, by have := c.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩ j₀ - (P.q_clean : ℝ) * (5 / 32 : ℝ) * μ₀) := by
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hsum_k, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
      _ ≤ ∑ c : Fin P.k_sib, ∑ u ∈ S_cl c, _ := Finset.sum_le_sum fun c _ => hterm c
  have hcompl : -(69 / 32 : ℝ) * μ₀ ≤ ∑ u ∈ S_plus_clᶜ, (if P.isPlusSample u = true then unitCoeff P θ j₀ u else 0) := by
    let u_nc : Fin P.n := ⟨P.n_clean, by dsimp [SharedTwoStageParams.n]; omega⟩
    rw [show ∑ u ∈ S_plus_clᶜ, (if P.isPlusSample u = true then unitCoeff P θ j₀ u else 0) =
        (if P.isPlusSample u_nc = true then unitCoeff P θ j₀ u_nc else 0) from by
      rw [← Finset.sum_singleton (f := fun u => if P.isPlusSample u = true then unitCoeff P θ j₀ u else 0) u_nc]
      symm; refine Finset.sum_subset (fun u hu => by rw [Finset.mem_singleton.mp hu]; simp [S_plus_cl, u_nc]) fun u hu hne => ?_
      have hnot : u ∉ S_plus_cl := by simpa using hu
      have hpf : P.isPlusSample u = false := by
        dsimp [SharedTwoStageParams.isPlusSample]; by_cases hucl : u.val < P.n_clean
        · rw [ite_eq_left hucl, decide_eq_false fun h => hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hucl, h⟩)]
        · rw [ite_eq_right hucl, decide_eq_false fun h => hne (Finset.mem_singleton.mpr (Fin.ext h))]
      rw [ite_eq_right (by simp [hpf])]]
    split_ifs <;> linarith [(abs_le.mp (box_unitCoeff_err_bd P hV hθ k u_nc).2).1]
  have hkq_ge : (8192 : ℝ) ≤ (P.k_sib : ℝ) * (P.q_clean : ℝ) := by
    have hk2 : 2 ≤ P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
    exact_mod_cast (by nlinarith [hV.hq_clean_large] : 8192 ≤ P.k_sib * P.q_clean)
  have hn_eq : (P.n : ℝ) = 2 * (P.k_sib : ℝ) * (P.q_clean : ℝ) + 2 :=
    by exact_mod_cast (by dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C, SharedTwoStageParams.k_sib]; ring : P.n = 2 * P.k_sib * P.q_clean + 2)
  rw [← Finset.sum_add_sum_compl S_plus_cl, hn_eq]; nlinarith

lemma box_poolXi_ub (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (k : Fin 2) :
    ‖poolXiLoc P.setting (sharedUnitIdx P) (sharedBCoh P) k θ‖ ≤ (1 / 5 : ℝ) * (P.A0_t / (P.q_rep : ℝ)) := by
  let j₀ := sharedUnitIdx P k; let μ₀ := P.A0_t / (P.q_rep : ℝ)
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  have hμ₀_pos : 0 < μ₀ := div_pos hV.hA0_pos hq
  have hn_pos : (0 : ℝ) < (P.n : ℝ) := Nat.cast_pos.mpr P.hn_pos
  let g_pool := -vanillaFirstLayerUnitPoolGrad P.setting j₀ θ
  let ξ := poolXiLoc P.setting (sharedUnitIdx P) (sharedBCoh P) k θ
  have hg_coord : ∀ col : Fin P.d, g_pool col =
      (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col else 0 := fun col => by
    change (-vanillaFirstLayerUnitPoolGrad P.setting (sharedUnitIdx P k) θ) col = _
    rw [poolGrad_coord_eq]; congr 1
    exact Finset.sum_congr rfl fun u _ => box_grad_col_eq P hV hθ k u col
  have hξ_01 : ∀ col : Fin P.d, col.val < 2 → ξ col = 0 := fun col hc => by
    have h01' := box_gpool_col_01 P hV hθ k col (by omega)
    have hb : (sharedBCoh P) col = 1 / 2 := by change (if col.val = 0 ∨ col.val = 1 then (1 / 2 : ℝ) else 0) = 1 / 2; exact ite_eq_left (by omega)
    change g_pool col - poolAGainLoc _ _ _ _ _ * (sharedBCoh P) col = 0
    rw [h01', ← box_poolAGain_eq P hV hθ k, hb]; ring
  let S_cl : Fin P.k_sib → Finset (Fin P.n) := fun c =>
    Finset.univ.filter fun u : Fin P.n => u.val < P.n_clean ∧ u.val / P.q_clean = c.val
  have hξ_mid : ∀ col : Fin P.d, 2 ≤ col.val → col.val < 2 + P.k_sib →
      (col.val = 2 → |ξ col| ≤ (37 / 256 : ℝ) * μ₀) ∧
      (3 ≤ col.val → col.val < 2 + P.k_half → |ξ col| ≤ (5 / (128 * (P.k_half : ℝ))) * μ₀) ∧
      (2 + P.k_half ≤ col.val → ξ col = 0) := fun col h2 hlt => by
    have hb0 : (sharedBCoh P) col = 0 := by change (if col.val = 0 ∨ col.val = 1 then (1 / 2 : ℝ) else 0) = 0; exact ite_eq_right (by omega)
    have hξ_eq : ξ col = g_pool col := by change g_pool col - _ * (sharedBCoh P) col = _; rw [hb0, mul_zero, sub_zero]
    rw [hξ_eq, hg_coord col]
    have hn_ge : 2 * (P.k_sib : ℝ) * (P.q_clean : ℝ) ≤ (P.n : ℝ) :=
      by exact_mod_cast (by dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C, SharedTwoStageParams.k_sib]; nlinarith : 2 * P.k_sib * P.q_clean ≤ P.n)
    have hpair_aux : ∀ (p : ℕ) (hp : p < P.k_half), col.val = 2 + p →
        |((P.n : ℝ)⁻¹ * ∑ u : Fin P.n, if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col else 0)| ≤
          ((P.q_clean : ℝ) / (P.n : ℝ)) * (P.α / 2) *
            ((if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) + (5 / 16 : ℝ) * μ₀) := fun p hp hcol_p => by
      let cA : Fin P.k_sib := ⟨2 * p, by dsimp [SharedTwoStageParams.k_sib]; omega⟩
      let cB : Fin P.k_sib := ⟨2 * p + 1, by dsimp [SharedTwoStageParams.k_sib]; omega⟩
      have hdisjAB : Disjoint (S_cl cA) (S_cl cB) := Finset.disjoint_left.mpr fun u ha hb =>
        (by intro h; have := congrArg Fin.val h; dsimp [cA, cB] at this; omega : cA ≠ cB)
          (Fin.ext ((Finset.mem_filter.mp ha).2.2.symm.trans (Finset.mem_filter.mp hb).2.2))
      have hsub : ∑ u : Fin P.n, (if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col else 0) =
          ∑ u ∈ S_cl cA ∪ S_cl cB, (if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col else 0) := by
        symm; refine Finset.sum_subset (Finset.subset_univ _) fun u _ hnot => ?_
        by_cases hu : P.isPlusSample u = true
        · rw [ite_eq_left hu]
          have hx0 : P.datasetX u col = 0 := by
            dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right (by omega : col.val ≠ 0), ite_eq_right (by omega : col.val ≠ 1), ite_eq_left hlt]
            by_cases hucl : u.val < P.n_clean
            · rw [ite_eq_left hucl]
              have huc : u.val / P.q_clean < P.k_sib := by simpa [SharedTwoStageParams.isPlusSample, hucl] using hu
              rw [ite_eq_left huc, ite_eq_right (fun heq => hnot (Finset.mem_union.mpr (by
                rcases (by omega : u.val / P.q_clean = 2 * p ∨ u.val / P.q_clean = 2 * p + 1) with h | h <;>
                  [exact Or.inl (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hucl, h⟩);
                   exact Or.inr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hucl, h⟩)])))]
            · rw [ite_eq_right hucl]
          rw [hx0, mul_zero]
        · exact ite_eq_right hu
      let err_u : Fin P.n → ℝ := fun u => unitCoeff P θ j₀ u - (P.initParams 1).W (P.datasetY u) j₀
      let cA_C : Fin P.C := ⟨cA.val, by have := cA.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩
      let cB_C : Fin P.C := ⟨cB.val, by have := cB.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩
      have hA_eq : ∑ u ∈ S_cl cA, (if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col else 0) =
          (P.α / 2) * ∑ u ∈ S_cl cA, ((P.initParams 1).W cA_C j₀ + err_u u) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun u hu => ?_
        have ⟨hu1, hu2⟩ := (Finset.mem_filter.mp hu).2
        have hpu : P.isPlusSample u = true := by simp [SharedTwoStageParams.isPlusSample, hu1, hu2, cA.isLt]
        have hxA : P.datasetX u col = P.α / 2 := by
          dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left hlt, ite_eq_left hu1]
          have huc : u.val / P.q_clean = 2 * p := hu2
          rw [ite_eq_left (by dsimp [SharedTwoStageParams.k_sib]; omega : u.val / P.q_clean < P.k_sib), ite_eq_left (by omega : col.val = 2 + (u.val / P.q_clean) / 2),
            ite_eq_left (by omega : (u.val / P.q_clean) % 2 = 0)]
        rw [ite_eq_left hpu, hxA]; dsimp [err_u]; rw [show P.datasetY u = cA_C from Fin.ext (by simp [SharedTwoStageParams.datasetY, hu1, hu2, cA_C])]; ring
      have hB_eq : ∑ u ∈ S_cl cB, (if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col else 0) =
          -(P.α / 2) * ∑ u ∈ S_cl cB, ((P.initParams 1).W cB_C j₀ + err_u u) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun u hu => ?_
        have ⟨hu1, hu2⟩ := (Finset.mem_filter.mp hu).2
        have hpu : P.isPlusSample u = true := by simp [SharedTwoStageParams.isPlusSample, hu1, hu2, cB.isLt]
        have hxB : P.datasetX u col = -(P.α / 2) := by
          dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left hlt, ite_eq_left hu1]
          have huc : u.val / P.q_clean = 2 * p + 1 := hu2
          rw [ite_eq_left (by dsimp [SharedTwoStageParams.k_sib]; omega : u.val / P.q_clean < P.k_sib), ite_eq_left (by omega : col.val = 2 + (u.val / P.q_clean) / 2),
            ite_eq_right (by omega : (u.val / P.q_clean) % 2 ≠ 0)]
        rw [ite_eq_left hpu, hxB]; dsimp [err_u]; rw [show P.datasetY u = cB_C from Fin.ext (by simp [SharedTwoStageParams.datasetY, hu1, hu2, cB_C])]; ring
      have hWA : (P.initParams 1).W cA_C j₀ = P.A0_t / (P.q_rep : ℝ) + (if cA.val = 0 then P.B0_t / (P.q_rep : ℝ) else if cA.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) := initW1_class_formula P k cA
      have hWB : (P.initParams 1).W cB_C j₀ = P.A0_t / (P.q_rep : ℝ) + (if cB.val = 0 then P.B0_t / (P.q_rep : ℝ) else if cB.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) := initW1_class_formula P k cB
      rw [hsub, Finset.sum_union hdisjAB, hA_eq, hB_eq, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.sum_const,
        card_cleanClass P cA.val (by have := cA.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega),
        card_cleanClass P cB.val (by have := cB.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega),
        nsmul_eq_mul, nsmul_eq_mul, hWA, hWB]
      have hdiff_W : (P.q_clean : ℝ) * (μ₀ + if cA.val = 0 then P.B0_t / (P.q_rep : ℝ) else if cA.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) -
          (P.q_clean : ℝ) * (μ₀ + if cB.val = 0 then P.B0_t / (P.q_rep : ℝ) else if cB.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) =
          (P.q_clean : ℝ) * (if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) := by
        by_cases hp0 : p = 0
        · subst hp0; simp [cA, cB]; ring
        · rw [ite_eq_right hp0, ite_eq_right (by dsimp [cA]; omega : cA.val ≠ 0), ite_eq_right (by dsimp [cA]; omega : cA.val ≠ 1),
            ite_eq_right (by dsimp [cB]; omega : cB.val ≠ 0), ite_eq_right (by dsimp [cB]; omega : cB.val ≠ 1)]; ring
      have herrA : |∑ u ∈ S_cl cA, err_u u| ≤ (P.q_clean : ℝ) * (5 / 32 : ℝ) * μ₀ :=
        (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun u _ => (box_unitCoeff_err_bd P hV hθ k u).1).trans_eq
          (by rw [Finset.sum_const, card_cleanClass P cA.val (by have := cA.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega), nsmul_eq_mul]; ring))
      have herrB : |∑ u ∈ S_cl cB, err_u u| ≤ (P.q_clean : ℝ) * (5 / 32 : ℝ) * μ₀ :=
        (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun u _ => (box_unitCoeff_err_bd P hV hθ k u).1).trans_eq
          (by rw [Finset.sum_const, card_cleanClass P cB.val (by have := cB.isLt; have := P.hk_half; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega), nsmul_eq_mul]; ring))
      rw [abs_mul, abs_of_pos (inv_pos.mpr hn_pos), show (P.α / 2) * ((P.q_clean : ℝ) * _ + ∑ u ∈ S_cl cA, err_u u) + -(P.α / 2) * ((P.q_clean : ℝ) * _ + ∑ u ∈ S_cl cB, err_u u) =
          (P.α / 2) * ((P.q_clean : ℝ) * (if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) + (∑ u ∈ S_cl cA, err_u u - ∑ u ∈ S_cl cB, err_u u)) by rw [← hdiff_W]; ring,
        abs_mul, abs_of_nonneg (by linarith [hV.hα0])]
      have hinner_bd : |(P.q_clean : ℝ) * (if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) + (∑ u ∈ S_cl cA, err_u u - ∑ u ∈ S_cl cB, err_u u)| ≤
          (P.q_clean : ℝ) * ((if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) + (5 / 16 : ℝ) * μ₀) := by
        have hpos_if : 0 ≤ (if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) := by
          split_ifs; exact mul_nonneg (by norm_num) (div_nonneg hV.hB0_nn hq.le); exact le_rfl
        have h1 : |(P.q_clean : ℝ) * (if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) + (∑ u ∈ S_cl cA, err_u u - ∑ u ∈ S_cl cB, err_u u)| ≤
            (P.q_clean : ℝ) * (if p = 0 then 2 * (P.B0_t / (P.q_rep : ℝ)) else 0) + |∑ u ∈ S_cl cA, err_u u - ∑ u ∈ S_cl cB, err_u u| :=
          (abs_add_le _ _).trans_eq (by rw [abs_of_nonneg (mul_nonneg (Nat.cast_nonneg P.q_clean) hpos_if)])
        have h2 := abs_sub (∑ u ∈ S_cl cA, err_u u) (∑ u ∈ S_cl cB, err_u u)
        linarith
      exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hinner_bd (by linarith [hV.hα0])) (inv_pos.mpr hn_pos).le).trans_eq (by ring)
    refine ⟨fun hc2 => ?_, fun h3 hk_h => ?_, fun hge => ?_⟩
    · have h1 := hpair_aux 0 P.hk_half hc2; simp only [↓reduceIte] at h1
      have hα_div : ((P.q_clean : ℝ) / (P.n : ℝ)) * (P.α / 2) ≤ 1 / 16 := by
        rw [div_mul_div_comm, div_le_iff₀ (by positivity)]
        have h1' : P.α * (P.q_clean : ℝ) ≤ ((P.k_sib : ℝ) / 4) * (P.q_clean : ℝ) := mul_le_mul_of_nonneg_right hV.hα_sib (Nat.cast_nonneg _)
        nlinarith [hn_ge]
      have hB_nn : 0 ≤ 2 * (P.B0_t / (P.q_rep : ℝ)) + (5 / 16 : ℝ) * μ₀ :=
        add_nonneg (mul_nonneg (by norm_num) (div_nonneg hV.hB0_nn hq.le)) (mul_nonneg (by norm_num) hμ₀_pos.le)
      have hB_le : 2 * (P.B0_t / (P.q_rep : ℝ)) + (5 / 16 : ℝ) * μ₀ ≤ (37 / 16 : ℝ) * μ₀ := by linarith [div_le_div_of_nonneg_right hV.hB0_le hq.le]
      exact h1.trans ((mul_le_mul hα_div hB_le hB_nn (by norm_num)).trans_eq (by ring))
    · have h1 := hpair_aux (col.val - 2) (by omega) (by omega); rw [ite_eq_right (by omega : col.val - 2 ≠ 0), zero_add] at h1
      have hα_div : ((P.q_clean : ℝ) / (P.n : ℝ)) * (P.α / 2) ≤ 1 / (8 * (P.k_half : ℝ)) := by
        rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) (by have := P.hk_half; positivity)]
        have hks : (P.k_sib : ℝ) = 2 * (P.k_half : ℝ) := by exact_mod_cast (rfl : P.k_sib = 2 * P.k_half)
        have h1' : P.α * (P.q_clean : ℝ) ≤ 1 * (P.q_clean : ℝ) := mul_le_mul_of_nonneg_right hV.hα1 (Nat.cast_nonneg _)
        nlinarith [hn_ge, show (0 : ℝ) ≤ (P.q_clean : ℝ) from Nat.cast_nonneg _, show (0 : ℝ) ≤ (P.k_half : ℝ) from Nat.cast_nonneg _]
      exact h1.trans ((mul_le_mul hα_div le_rfl (by positivity) (by positivity)).trans_eq (by ring))
    · suffices ∑ u : Fin P.n, (if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col else 0) = 0 by rw [this, mul_zero]
      refine Finset.sum_eq_zero fun u _ => ?_; by_cases hu : P.isPlusSample u = true
      · rw [ite_eq_left hu]; dsimp [SharedTwoStageParams.datasetX]
        rw [ite_eq_right (by omega : col.val ≠ 0), ite_eq_right (by omega : col.val ≠ 1), ite_eq_left hlt]
        by_cases hucl : u.val < P.n_clean
        · have huc : u.val / P.q_clean < P.k_sib := by simpa [SharedTwoStageParams.isPlusSample, hucl] using hu
          rw [ite_eq_left hucl, ite_eq_left huc, ite_eq_right (by dsimp [SharedTwoStageParams.k_sib] at huc; omega : col.val ≠ 2 + (u.val / P.q_clean) / 2), mul_zero]
        · rw [ite_eq_right hucl, mul_zero]
      · exact ite_eq_right hu
  have hξ_tail : ∀ u : Fin P.n, (ξ ⟨2 + P.k_sib + u.val, by have := u.isLt; dsimp [SharedTwoStageParams.d]; omega⟩) ^ 2 ≤
      ((P.n : ℝ)⁻¹ * ((69 / 64 : ℝ) * μ₀)) ^ 2 := fun u => by
    let col_u : Fin P.d := ⟨2 + P.k_sib + u.val, by have := u.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
    have hb0 : (sharedBCoh P) col_u = 0 := by change (if col_u.val = 0 ∨ col_u.val = 1 then (1 / 2 : ℝ) else 0) = 0; exact ite_eq_right (by dsimp [col_u]; omega)
    have hξ_eq : ξ col_u = g_pool col_u := by change g_pool col_u - _ * (sharedBCoh P) col_u = _; rw [hb0, mul_zero, sub_zero]
    change (ξ col_u) ^ 2 ≤ _; rw [hξ_eq, hg_coord col_u]
    have hsum_u : ∑ u' : Fin P.n, (if P.isPlusSample u' = true then unitCoeff P θ j₀ u' * P.datasetX u' col_u else 0) =
        if P.isPlusSample u = true then unitCoeff P θ j₀ u * P.datasetX u col_u else 0 := by
      rw [← Finset.sum_singleton (f := fun u' => if P.isPlusSample u' = true then unitCoeff P θ j₀ u' * P.datasetX u' col_u else 0) u]
      symm; refine Finset.sum_subset (Finset.subset_univ _) fun u' _ hne => ?_
      by_cases hu' : P.isPlusSample u' = true
      · rw [ite_eq_left hu']; dsimp [SharedTwoStageParams.datasetX, col_u]
        rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
          ite_eq_right (fun h => hne (Finset.mem_singleton.mpr (Fin.ext (by omega)))), mul_zero]
      · exact ite_eq_right hu'
    rw [hsum_u, ← sq_abs, abs_mul, abs_of_pos (inv_pos.mpr hn_pos)]
    refine pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left ?_ (inv_pos.mpr hn_pos).le) 2
    split_ifs
    · have hXu : |P.datasetX u col_u| ≤ 1 / 2 := by
        dsimp [SharedTwoStageParams.datasetX, col_u]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl]
        split_ifs <;> rw [abs_le] <;> constructor <;> linarith [hV.hε0, hV.hε1, hV.hr0, hV.hr1]
      rw [abs_mul]; exact (mul_le_mul (box_unitCoeff_err_bd P hV hθ k u).2 hXu (abs_nonneg _) (by positivity)).trans_eq (by ring)
    · rw [abs_zero]; positivity
  have hnorm_sq : ‖ξ‖ ^ 2 ≤ (1 / 25 : ℝ) * μ₀ ^ 2 := by
    rw [euclidSpace_norm_sq_eq_sum]
    let S2 : Finset (Fin P.d) := {⟨2, by have := P.hk_half; dsimp [SharedTwoStageParams.d, SharedTwoStageParams.k_sib]; omega⟩}
    let Sm : Finset (Fin P.d) := Finset.univ.filter fun col : Fin P.d => 3 ≤ col.val ∧ col.val < 2 + P.k_half
    let St : Finset (Fin P.d) := Finset.univ.filter fun col : Fin P.d => 2 + P.k_sib ≤ col.val
    have hsplit : ∑ col : Fin P.d, (ξ col) ^ 2 = ∑ col ∈ S2, (ξ col) ^ 2 + ∑ col ∈ Sm, (ξ col) ^ 2 + ∑ col ∈ St, (ξ col) ^ 2 := by
      have hd1 : Disjoint S2 Sm := Finset.disjoint_left.mpr fun col h1 h2 => by
        rw [Finset.mem_singleton.mp h1] at h2; have := (Finset.mem_filter.mp h2).2.1; change 3 ≤ 2 at this; omega
      have hd2 : Disjoint (S2 ∪ Sm) St := Finset.disjoint_left.mpr fun col h1 h2 => by
        have := (Finset.mem_filter.mp h2).2; rcases Finset.mem_union.mp h1 with h1' | h1'
        · rw [Finset.mem_singleton.mp h1'] at this; change 2 + P.k_sib ≤ 2 at this; have := P.hk_half; dsimp [SharedTwoStageParams.k_sib] at *; omega
        · have := (Finset.mem_filter.mp h1').2.2; dsimp [SharedTwoStageParams.k_sib] at *; omega
      rw [← Finset.sum_union hd1, ← Finset.sum_union hd2]
      symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
      simp only [S2, Sm, St, Finset.mem_union, Finset.mem_singleton, Finset.mem_filter, Finset.mem_univ, true_and, not_or, Fin.ext_iff] at hnot
      rcases (by omega : col.val < 2 ∨ (2 + P.k_half ≤ col.val ∧ col.val < 2 + P.k_sib)) with hlt2 | ⟨hge, hlt⟩
      · rw [hξ_01 col hlt2, sq, mul_zero]
      · rw [(hξ_mid col (by omega) hlt).2.2 hge, sq, mul_zero]
    have hS2_le : ∑ col ∈ S2, (ξ col) ^ 2 ≤ (1369 / 65536 : ℝ) * μ₀ ^ 2 := by
      rw [Finset.sum_singleton, ← sq_abs]
      have h1 := (hξ_mid ⟨2, by have := P.hk_half; dsimp [SharedTwoStageParams.d, SharedTwoStageParams.k_sib]; omega⟩ (le_refl 2) (by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega)).1 rfl
      exact (pow_le_pow_left₀ (abs_nonneg _) h1 2).trans_eq (by ring)
    have hSm_card : Sm.card ≤ P.k_half := by
      have hsub : Sm.image Fin.val ⊆ Finset.Ico 3 (2 + P.k_half) := fun v hv => by
        rcases Finset.mem_image.mp hv with ⟨col, hc, rfl⟩; exact Finset.mem_Ico.mpr (Finset.mem_filter.mp hc).2
      have h1 := Finset.card_le_card hsub; rw [Finset.card_image_of_injective _ Fin.val_injective, Nat.card_Ico] at h1; omega
    have hSm_le : ∑ col ∈ Sm, (ξ col) ^ 2 ≤ (25 / 16384 : ℝ) * μ₀ ^ 2 := by
      have hk_pos : (0 : ℝ) < (P.k_half : ℝ) := Nat.cast_pos.mpr P.hk_half
      calc ∑ col ∈ Sm, (ξ col) ^ 2 ≤ ∑ _col ∈ Sm, ((5 / (128 * (P.k_half : ℝ))) * μ₀) ^ 2 :=
            Finset.sum_le_sum fun col hc => by
              have hc' := (Finset.mem_filter.mp hc).2
              rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) ((hξ_mid col (by omega) (by dsimp [SharedTwoStageParams.k_sib]; omega)).2.1 hc'.1 hc'.2) 2
        _ = (Sm.card : ℝ) * (((5 / (128 * (P.k_half : ℝ))) * μ₀) ^ 2) := by rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ (P.k_half : ℝ) * (((5 / (128 * (P.k_half : ℝ))) * μ₀) ^ 2) := mul_le_mul_of_nonneg_right (by exact_mod_cast hSm_card) (sq_nonneg _)
        _ = (25 / (16384 * (P.k_half : ℝ))) * μ₀ ^ 2 := by
            have h16 : (128 : ℝ) ^ 2 = 16384 := by norm_num
            have hmul : (P.k_half : ℝ) * (((5 / (128 * (P.k_half : ℝ))) * μ₀) ^ 2) = (25 / (16384 * (P.k_half : ℝ))) * μ₀ ^ 2 * ((P.k_half : ℝ) * (P.k_half : ℝ)⁻¹) := by
              rw [mul_pow, div_pow, mul_pow, h16, div_eq_mul_inv, div_eq_mul_inv, _root_.mul_inv_rev, _root_.mul_inv_rev]; ring
            rw [hmul, mul_inv_cancel₀ hk_pos.ne', mul_one]
        _ ≤ (25 / 16384 : ℝ) * μ₀ ^ 2 := by
            have hk1 : (1 : ℝ) ≤ (P.k_half : ℝ) := by exact_mod_cast P.hk_half
            exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith : (16384 : ℝ) ≤ 16384 * (P.k_half : ℝ))) (sq_nonneg _)
    have hSt_le : ∑ col ∈ St, (ξ col) ^ 2 ≤ (1 / 4096 : ℝ) * μ₀ ^ 2 := by
      let f_bij : Fin P.n → Fin P.d := fun u => ⟨2 + P.k_sib + u.val, by have := u.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
      have hSt_img : St = Finset.univ.image f_bij := by
        ext col; simp only [St, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image]
        exact ⟨fun hge => ⟨⟨col.val - (2 + P.k_sib), by have := col.isLt; dsimp [SharedTwoStageParams.d] at *; omega⟩, Fin.ext (by dsimp [f_bij]; omega)⟩,
          fun ⟨u, hu⟩ => by rw [← hu]; dsimp [f_bij]; omega⟩
      have hSt_eq : ∑ col ∈ St, (ξ col) ^ 2 = ∑ u : Fin P.n, (ξ (f_bij u)) ^ 2 := by
        rw [hSt_img]; exact Finset.sum_image fun _ _ _ _ h => Fin.ext (by have := congrArg Fin.val h; dsimp [f_bij] at this; omega)
      have hn_ge : (16386 : ℝ) ≤ (P.n : ℝ) := by
        have := P.hk_half; have := hV.hq_clean_large
        exact_mod_cast (by dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; nlinarith : 16386 ≤ P.n)
      calc ∑ col ∈ St, (ξ col) ^ 2 = ∑ u : Fin P.n, (ξ (f_bij u)) ^ 2 := hSt_eq
        _ ≤ ∑ _u : Fin P.n, ((P.n : ℝ)⁻¹ * ((69 / 64 : ℝ) * μ₀)) ^ 2 := Finset.sum_le_sum fun u _ => hξ_tail u
        _ = (P.n : ℝ) * ((P.n : ℝ)⁻¹ * ((69 / 64 : ℝ) * μ₀)) ^ 2 := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ = ((4761 / 4096 : ℝ) * (P.n : ℝ)⁻¹) * μ₀ ^ 2 := by
            have h69 : (69 / 64 : ℝ) ^ 2 = 4761 / 4096 := by norm_num
            have hmul : (P.n : ℝ) * ((P.n : ℝ)⁻¹ * ((69 / 64 : ℝ) * μ₀)) ^ 2 = ((4761 / 4096 : ℝ) * (P.n : ℝ)⁻¹) * μ₀ ^ 2 * ((P.n : ℝ) * (P.n : ℝ)⁻¹) := by rw [mul_pow, mul_pow, h69]; ring
            rw [hmul, mul_inv_cancel₀ hn_pos.ne', mul_one]
        _ ≤ (1 / 4096 : ℝ) * μ₀ ^ 2 := by
            have hinv : (P.n : ℝ)⁻¹ ≤ (16386 : ℝ)⁻¹ := inv_anti₀ (by norm_num) hn_ge
            exact mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left hinv (by norm_num)).trans (by norm_num)) (sq_nonneg _)
    change ∑ col : Fin P.d, (ξ col) ^ 2 ≤ _; rw [hsplit]; linarith [sq_nonneg μ₀]
  exact le_of_sq_le_sq (hnorm_sq.trans_eq (by ring)) (by positivity)

lemma box_gpool_ub (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (s : Fin 2) (u : Fin P.n) :
    ‖(sharedStageArch P hV).g_pool_of s θ u‖ ≤ 5 * (P.A0_t / (P.q_rep : ℝ)) := by
  let j₀ := sharedUnitIdx P 0; let μ₀ := P.A0_t / (P.q_rep : ℝ)
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  have hμ₀_pos : 0 < μ₀ := div_pos hV.hA0_pos hq
  let v : EuclideanSpace ℝ (Fin 1) := (sharedStageArch P hV).g_pool_of s θ u
  change ‖v‖ ≤ 5 * μ₀
  rw [← Real.sqrt_sq (norm_nonneg v), euclidSpace_norm_sq_eq_sum, Fin.sum_univ_one]
  let col1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  have hsum_u : -(vanillaSampleCEGrad P.setting u θ 0).W j₀ ⟨0, P.hd_pos⟩ + -(vanillaSampleCEGrad P.setting u θ 0).W j₀ col1 = if P.isPlusSample u = true then unitCoeff P θ j₀ u else 0 := by
    refine (congrArg₂ (· + ·) (box_grad_col_eq P hV hθ 0 u ⟨0, P.hd_pos⟩) (box_grad_col_eq P hV hθ 0 u col1)).trans ?_
    by_cases hu : P.isPlusSample u = true
    · rw [ite_eq_left hu, ite_eq_left hu, ite_eq_left hu]
      have hX0 : P.datasetX u ⟨0, P.hd_pos⟩ = 1 / 2 := by dsimp [SharedTwoStageParams.datasetX]; simp [hu]
      have hX1 : P.datasetX u col1 = 1 / 2 := by
        have hval1 : col1.val = 1 := rfl
        dsimp [SharedTwoStageParams.datasetX]; simp only [hval1]; norm_num
      rw [hX0, hX1]; ring
    · rw [ite_eq_right hu, ite_eq_right hu, ite_eq_right hu, add_zero]
  have hsq : (v 0) ^ 2 ≤ (5 * μ₀) ^ 2 := by
    change (-(vanillaSampleCEGrad P.setting u θ 0).W j₀ ⟨0, P.hd_pos⟩ + -(vanillaSampleCEGrad P.setting u θ 0).W j₀ col1) ^ 2 ≤ (5 * μ₀) ^ 2
    refine le_trans (le_of_eq (congrArg (· ^ 2) hsum_u)) ?_; split_ifs
    · calc unitCoeff P θ j₀ u ^ 2 = |unitCoeff P θ j₀ u| ^ 2 := (sq_abs _).symm
        _ ≤ ((69 / 32 : ℝ) * μ₀) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (box_unitCoeff_err_bd P hV hθ 0 u).2 2
        _ ≤ (5 * μ₀) ^ 2 := by nlinarith
    · norm_num; positivity
  exact (Real.sqrt_le_sqrt hsq).trans_eq (Real.sqrt_sq (by positivity))

lemma box_gpool_mean_inner_ge (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (s : Fin 2) :
    (2 / 5 : ℝ) * (P.A0_t / (P.q_rep : ℝ)) ≤
      inner ℝ (WithLp.toLp 2 (fun _ : Fin 1 => (1 : ℝ)))
        (vecMean (uniformPoolProb P.n) ((sharedStageArch P hV).g_pool_of s θ)) := by
  let col1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  have hpool : inner ℝ (WithLp.toLp 2 (fun _ : Fin 1 => (1 : ℝ)))
      (vecMean (uniformPoolProb P.n) ((sharedStageArch P hV).g_pool_of s θ)) =
      poolAGainLoc P.setting (sharedUnitIdx P) (sharedBCoh P) 0 θ := by
    let vm : EuclideanSpace ℝ (Fin 1) := vecMean (uniformPoolProb P.n) ((sharedStageArch P hV).g_pool_of s θ)
    change inner ℝ (WithLp.toLp 2 (fun _ : Fin 1 => (1 : ℝ))) vm = _; rw [PiLp.inner_apply, Fin.sum_univ_one]; change vm.ofLp 0 * (1 : ℝ) = _; rw [mul_one]
    change (∑ u : Fin P.n, (P.n : ℝ)⁻¹ • sharedFeatProj P s (-vanillaParamsToEuclid (vanillaSampleCEGrad P.setting u θ))).ofLp 0 = _; rw [WithLp.ofLp_sum, Finset.sum_apply]
    have hpt : ∀ u : Fin P.n,
        ((P.n : ℝ)⁻¹ • sharedFeatProj P s (-vanillaParamsToEuclid (vanillaSampleCEGrad P.setting u θ))).ofLp 0 =
        (P.n : ℝ)⁻¹ * (-(vanillaSampleCEGrad P.setting u θ 0).W (sharedUnitIdx P 0) ⟨0, P.hd_pos⟩ +
          -(vanillaSampleCEGrad P.setting u θ 0).W (sharedUnitIdx P 0) col1) := fun _ => rfl
    simp_rw [hpt, ← Finset.mul_sum, Finset.sum_add_distrib, mul_add]
    have h0 := (poolGrad_coord_eq P θ 0 ⟨0, P.hd_pos⟩).symm.trans (box_gpool_col_01 P hV hθ 0 ⟨0, P.hd_pos⟩ (Or.inl rfl))
    have h1 := (poolGrad_coord_eq P θ 0 col1).symm.trans (box_gpool_col_01 P hV hθ 0 col1 (Or.inr rfl))
    refine (congrArg₂ (· + ·) h0 h1).trans ?_
    rw [box_poolAGain_eq P hV hθ 0]; ring
  rw [hpool]; exact box_poolAGain_lb P hV hθ 0

lemma box_init_sample0_grad00_neg (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    (vanillaSampleCEGrad P.setting ⟨0, P.hn_pos⟩ P.initParams 0).W ⟨0, P.hm_pos⟩ ⟨0, P.hd_pos⟩ < 0 := by
  have hθ : ‖vanillaParamsToEuclid P.initParams - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4 := by
    rw [sub_self, norm_zero]; linarith [hV.hspan_pos]
  let u₀ : Fin P.n := ⟨0, P.hn_pos⟩
  have hpu : P.isPlusSample u₀ = true := by
    have := P.hk_half; have := P.hq_clean; simp [SharedTwoStageParams.isPlusSample, u₀, (by dsimp [SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; nlinarith : 0 < P.n_clean), (by dsimp [SharedTwoStageParams.k_sib]; omega : 0 < P.k_sib)]
  have hcol := congrArg Neg.neg (box_grad_col_eq P hV hθ 0 u₀ ⟨0, P.hd_pos⟩)
  rw [neg_neg, ite_eq_left hpu] at hcol
  have hX : P.datasetX u₀ ⟨0, P.hd_pos⟩ = 1 / 2 := by dsimp [SharedTwoStageParams.datasetX]; simp [hpu]
  have hy : P.datasetY u₀ = ⟨0, P.hC_pos⟩ := Fin.ext (by have := P.hk_half; have := P.hq_clean; simp [SharedTwoStageParams.datasetY, u₀, (by dsimp [SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; nlinarith : 0 < P.n_clean)])
  have hw1 : (P.initParams 1).W (P.datasetY u₀) (sharedUnitIdx P 0) =
      P.A0_t / (P.q_rep : ℝ) + P.B0_t / (P.q_rep : ℝ) := by
    rw [hy]; have hk_pos : 0 < P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
    simpa using initW1_class_formula P 0 ⟨0, hk_pos⟩
  have herr := (abs_le.mp (box_unitCoeff_err_bd P hV hθ 0 u₀).1).1
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  have hpos_coeff : 0 < unitCoeff P P.initParams (sharedUnitIdx P 0) u₀ := by rw [hw1] at herr; have hA : 0 < P.A0_t / (P.q_rep : ℝ) := div_pos hV.hA0_pos hq; have hB : 0 ≤ P.B0_t / (P.q_rep : ℝ) := div_nonneg hV.hB0_nn hq.le; linarith
  have hneg_rhs : -(unitCoeff P P.initParams (sharedUnitIdx P 0) u₀ * P.datasetX u₀ ⟨0, P.hd_pos⟩) < 0 := by rw [hX]; linarith
  exact lt_of_eq_of_lt hcol hneg_rhs

end
end
end Paper.Witnesses.SharedStageReLU
