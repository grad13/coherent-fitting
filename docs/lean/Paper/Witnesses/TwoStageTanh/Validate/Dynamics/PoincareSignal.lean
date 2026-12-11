module
public import Paper.Witnesses.TwoStageTanh.Validate.Dynamics.CorridorBoxBounds
import Mathlib.Tactic
/-!
# Paper.Witnesses.TwoStageTanh.Validate.Dynamics.PoincareSignal
Constructs the normalized Poincaré dual direction `tsUDir` (`‖tsUDir s θ‖ ≤ 1`),
proves the pre-saturation margin-gradient norm caps `ts_sat_marginGrad_norm_le`
(`29469 / 5000` for `s = 0`, `29461 / 5000` for `s = 1`), the correlated margin
drift lower bound `ts_corr_margin_drift_lb` (`22563 / 5000` for `s = 0`, `5651 / 1250`
for `s = 1`), and the Poincaré coherent signal bound `ts_hcoh_sig` (`β_s 0 = 5639 / 2500`,
`β_s 1 = 22603 / 10000`).
-/
namespace Paper.CoherentFitting
open Matrix Paper.Vanilla
open scoped BigOperators
@[expose] public section
noncomputable section
set_option autoImplicit false
/-! ## Section 1: Normalized Poincaré Dual Direction (`tsUDir`, `ts_uDir_norm_le`) -/
/-- Normalized Poincaré dual direction `u_dir` (`bound = 29469 / 5000` for `s = 0`,
`29461 / 5000` for `s = 1`), clamped unconditionally so `‖tsUDir s θ‖ ≤ 1` while remaining
linear on `stageMarginObs s θ < 39 / 40`. -/
def tsUDir (s : Fin 2) (θ : VanillaParams tsSetting.model) : EuclideanSpace ℝ (Fin 27) :=
  let raw := tsParamToFeat (corridorStageMarginGrad tsArch s θ); let bound : ℝ := if s.val = 0 then 29469 / 5000 else 29461 / 5000
  if ‖raw‖ ≤ bound then bound⁻¹ • raw else ‖raw‖⁻¹ • raw
lemma ts_uDir_norm_le (s : Fin 2) (θ : VanillaParams tsSetting.model) : ‖tsUDir s θ‖ ≤ 1 := by
  dsimp [tsUDir]; set raw := tsParamToFeat (corridorStageMarginGrad tsArch s θ); set bound : ℝ := if s.val = 0 then 29469 / 5000 else 29461 / 5000
  have hbd_pos : 0 < bound := by dsimp [bound]; split_ifs <;> norm_num
  split_ifs with hraw
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hbd_pos)]
    calc bound⁻¹ * ‖raw‖ ≤ bound⁻¹ * bound := mul_le_mul_of_nonneg_left hraw (inv_pos.mpr hbd_pos).le
      _ = 1 := inv_mul_cancel₀ hbd_pos.ne'
  · have hpos : 0 < ‖raw‖ := lt_of_le_of_lt hbd_pos.le (lt_of_not_ge hraw)
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos), inv_mul_cancel₀ hpos.ne']
private lemma ts_ps_vecMean_g_pool_eq (s : Fin 2) (θ : VanillaParams tsSetting.model) : vecMean (uniformPoolProb 1024) (tsArch.g_pool_of s θ) = (1473 / 500 : ℝ) • tsParamToFeat (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)) := by
  dsimp [vecMean, uniformPoolProb, VanillaStageArchitecture.g_pool_of, tsArch, vanillaEuclidPoolCEGrad]
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  simp_rw [fun u : Fin 1024 => show (1024 : ℝ)⁻¹ • ((1473 / 500 : ℝ) • tsParamToFeat (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))) =
      (-((1024 : ℝ)⁻¹ * (1473 / 500 : ℝ))) • tsParamToFeat (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) by
    rw [map_neg, smul_neg, smul_neg, smul_smul, neg_smul], ← Finset.smul_sum]
  rw [hrt, map_neg, map_smul, map_sum, smul_neg, smul_smul, ← neg_smul, mul_comm]
/-! ## Section 2: Pre-Saturation Margin Gradient Norm Bound (`ts_sat_marginGrad_norm_le`) -/
private def tsCoarseAvg (θ : VanillaParams tsSetting.model) : VanillaParamSpace tsSetting.model := (1024 : ℝ)⁻¹ • ((1021 : ℝ) • tsCoarseGradProto θ 0 + tsCoarseGradProto θ 1 + tsCoarseGradProto θ 2 + tsCoarseGradProto θ 3)
private lemma ts_ps_coarseAvg_apply (θ : VanillaParams tsSetting.model) (idx : VanillaParamIdx tsSetting.model) : tsCoarseAvg θ idx = (1024 : ℝ)⁻¹ * ((1021 : ℝ) * tsCoarseGradProto θ 0 idx +
      tsCoarseGradProto θ 1 idx + tsCoarseGradProto θ 2 idx + tsCoarseGradProto θ 3 idx) := rfl
private lemma ts_ps_coarseGradProto_zero (θ : VanillaParams tsSetting.model) (p : Fin 4) : (∀ (j : Fin 4) (c : Fin 2), 2 ≤ j.val → tsCoarseGradProto θ p ⟨0, Sum.inl (j, c)⟩ = 0) ∧ (∀ j : Fin 4, tsCoarseGradProto θ p ⟨0, Sum.inr j⟩ = 0) ∧
    (∀ idx, tsCoarseGradProto θ p ⟨1, idx⟩ = 0) := by
  refine ⟨fun j c hj => ?_, fun j => rfl, fun idx => rfl⟩
  have hj23 : j = 2 ∨ j = 3 := by fin_cases j <;> first | exact absurd hj (by decide) | exact Or.inl rfl | exact Or.inr rfl
  rcases hj23 with rfl | rfl <;> rfl
private lemma ts_ps_coarseAvg_w0_le {θ : VanillaParams tsSetting.model} (htube : tsArch.InStageTube 0 θ) (j : Fin 4) (c : Fin 2) (hj : j.val < 2) :
    |tsCoarseAvg θ ⟨0, Sum.inl (j, c)⟩| ≤ (3 / 32 : ℝ) * (71 / 10000) * (12501 / 10000) * |tsProtoX 0 c| := by
  have hc : ∀ p : Fin 4, |tsCoarseGradScalar θ p| ≤ (3 / 32 : ℝ) * (71 / 10000) * (12501 / 10000) := fun p => by
    have hsqrt2 : (1 / 100 : ℝ) / Real.sqrt 2 ≤ 71 / 10000 := by
      rw [div_le_iff₀ (Real.sqrt_pos.mpr (by norm_num))]; linarith [Real.le_sqrt_of_sq_le (by norm_num : (100 / 71 : ℝ) ^ 2 ≤ 2)]
    exact (ts_coarseGradScalar_abs_le htube p).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsqrt2 (by norm_num)) (by norm_num))
  have hj01 : j = 0 ∨ j = 1 := by fin_cases j <;> first | exact Or.inl rfl | exact Or.inr rfl | exact absurd hj (by decide)
  have hx : ∀ p : Fin 4, |tsProtoX p c| ≤ |tsProtoX 0 c| := fun p => by
    fin_cases p <;> rcases witness_fin2_cases c with rfl | rfl <;> dsimp [tsProtoX] <;> norm_num
  have h1 : ∀ p : Fin 4, |tsCoarseGradProto θ p ⟨0, Sum.inl (j, c)⟩| ≤ (3 / 32 : ℝ) * (71 / 10000) * (12501 / 10000) * |tsProtoX 0 c| := fun p => by
    rcases hj01 with rfl | rfl
    · change |tsCoarseGradScalar θ p * tsProtoX p c| ≤ _; rw [abs_mul]; exact mul_le_mul (hc p) (hx p) (abs_nonneg _) (by norm_num)
    · change |-(tsCoarseGradScalar θ p * tsProtoX p c)| ≤ _; rw [abs_neg, abs_mul]; exact mul_le_mul (hc p) (hx p) (abs_nonneg _) (by norm_num)
  rw [ts_ps_coarseAvg_apply, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < (1024 : ℝ)⁻¹)]
  have h1021 : |(1021 : ℝ) * tsCoarseGradProto θ 0 ⟨0, Sum.inl (j, c)⟩| ≤ 1021 * ((3 / 32 : ℝ) * (71 / 10000) * (12501 / 10000) * |tsProtoX 0 c|) := by
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1021)]; exact mul_le_mul_of_nonneg_left (h1 0) (by norm_num)
  have htri := (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add h1021 (h1 1))) (h1 2))) (h1 3)); linarith [mul_le_mul_of_nonneg_left htri (by norm_num : (0 : ℝ) ≤ (1024 : ℝ)⁻¹)]
private lemma ts_ps_coarseAvg_norm_le {θ : VanillaParams tsSetting.model} (htube : tsArch.InStageTube 0 θ) : ‖tsCoarseAvg θ‖ ≤ (3 / 32 : ℝ) * (1 / 100) * (12501 / 10000) ^ 2 := by
  have hpt : ∀ p : Fin 4, ‖tsCoarseGradProto θ p‖ ≤ (3 / 32 : ℝ) * (1 / 100) * (12501 / 10000) ^ 2 := fun p => by
    have hsq := pow_le_pow_left₀ (abs_nonneg _) (ts_coarseGradScalar_abs_le htube p) 2; rw [sq_abs] at hsq
    have h2 : tsCoarseGradScalar θ p ^ 2 * 2 ≤ ((3 / 32 : ℝ) * (1 / 100) * (12501 / 10000)) ^ 2 := by
      have hdiv : ((3 / 32 : ℝ) * (1 / 100 / Real.sqrt 2) * (12501 / 10000)) ^ 2 * 2 = ((3 / 32 : ℝ) * (1 / 100) * (12501 / 10000)) ^ 2 := by
        rw [mul_pow, mul_pow, div_pow, div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]; ring
      linarith [mul_le_mul_of_nonneg_right hsq (by norm_num : (0 : ℝ) ≤ 2)]
    have hx : tsProtoX p 0 ^ 2 + tsProtoX p 1 ^ 2 ≤ (12501 / 10000 : ℝ) ^ 2 := by fin_cases p <;> dsimp [tsProtoX] <;> norm_num
    rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), PiLp.norm_sq_eq_of_L2]; simp_rw [Real.norm_eq_abs, sq_abs]; rw [Fintype.sum_sigma, Fin.sum_univ_two]; simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
    have h0 : (∑ j : Fin (tsSetting.model.widths (Fin.succ 0)), ∑ c : Fin (tsSetting.model.widths (Fin.castSucc 0)),
        (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (j, c)⟩ ^ 2) ≤ (tsCoarseGradScalar θ p ^ 2 * 2) * (tsProtoX p 0 ^ 2 + tsProtoX p 1 ^ 2) := by
      have hw : ∀ j : Fin 4, ∀ c : Fin 2, (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (j, c)⟩ ^ 2 = if j.val < 2 then (tsCoarseGradScalar θ p * tsProtoX p c) ^ 2 else 0 := fun j c => by fin_cases j <;> dsimp [tsCoarseGradProto] <;> simp
      change (∑ j : Fin 4, ∑ c : Fin 2, (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (j, c)⟩ ^ 2) ≤ _; simp_rw [hw, Fin.sum_univ_four, Fin.sum_univ_two]; norm_num; ring_nf; rfl
    have h0r : (∑ j : Fin (tsSetting.model.widths (Fin.succ 0)), (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inr j⟩ ^ 2) = 0 :=
      Finset.sum_eq_zero fun j _ => by rw [show (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inr j⟩ = 0 from (ts_ps_coarseGradProto_zero θ p).2.1 j, sq_eq_zero_iff]
    have h1l : (∑ c : Fin (tsSetting.model.widths (Fin.succ 1)), ∑ j : Fin (tsSetting.model.widths (Fin.castSucc 1)), (tsCoarseGradProto θ p).ofLp ⟨1, Sum.inl (c, j)⟩ ^ 2) = 0 := Finset.sum_eq_zero fun c _ => Finset.sum_eq_zero fun j _ => by
        rw [show (tsCoarseGradProto θ p).ofLp ⟨1, Sum.inl (c, j)⟩ = 0 from (ts_ps_coarseGradProto_zero θ p).2.2 _, sq_eq_zero_iff]
    have h1r : (∑ c : Fin (tsSetting.model.widths (Fin.succ 1)), (tsCoarseGradProto θ p).ofLp ⟨1, Sum.inr c⟩ ^ 2) = 0 :=
      Finset.sum_eq_zero fun c _ => by rw [show (tsCoarseGradProto θ p).ofLp ⟨1, Sum.inr c⟩ = 0 from (ts_ps_coarseGradProto_zero θ p).2.2 _, sq_eq_zero_iff]
    rw [h0r, h1l, h1r, add_zero, add_zero, add_zero]
    calc ∑ j, ∑ c, (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (j, c)⟩ ^ 2 ≤ (tsCoarseGradScalar θ p ^ 2 * 2) * (tsProtoX p 0 ^ 2 + tsProtoX p 1 ^ 2) := h0
      _ ≤ ((3 / 32 : ℝ) * (1 / 100) * (12501 / 10000)) ^ 2 * (12501 / 10000) ^ 2 := mul_le_mul h2 hx (by positivity) (by positivity)
      _ = ((3 / 32 : ℝ) * (1 / 100) * (12501 / 10000) ^ 2) ^ 2 := by ring
  dsimp [tsCoarseAvg]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (1024 : ℝ)⁻¹)]
  have h0 : ‖(1021 : ℝ) • tsCoarseGradProto θ 0‖ ≤ 1021 * ((3 / 32 : ℝ) * (1 / 100) * (12501 / 10000) ^ 2) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num)]; exact mul_le_mul_of_nonneg_left (hpt 0) (by norm_num)
  have htri := (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add h0 (hpt 1))) (hpt 2))) (hpt 3)); linarith [mul_le_mul_of_nonneg_left htri (by norm_num : (0 : ℝ) ≤ (1024 : ℝ)⁻¹)]
private lemma ts_ps_pmg_norm_sq_le {θ : VanillaParams tsSetting.model} (neg : Fin 3) (hne0 : (0 : Fin 3) ≠ neg) {ds01 ds23 h01 h23 c0 c1 : ℝ} (hds01 : ∀ j : Fin 4, j.val < 2 → |tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0| ≤ ds01)
    (hds23 : ∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0| ≤ ds23)
    (hh01 : ∀ j : Fin 4, j.val < 2 → |tsProtoH0 θ j 0| ≤ h01)
    (hh23 : ∀ j : Fin 4, 2 ≤ j.val → |tsProtoH0 θ j 0| ≤ h23)
    (hc0 : ∀ (j : Fin 4) (c : Fin 2), j.val < 2 →
      |(tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * tsProtoX 0 c) + c0 * tsCoarseAvg θ ⟨0, Sum.inl (j, c)⟩| ≤ ds01 * |tsProtoX 0 c| + c1 * |tsProtoX 0 c|)
    (hc1 : c0 = 0 ∨ c0 = 1) :
    ‖tsProtoMarginGrad θ 0 neg 0 + c0 • tsCoarseAvg θ‖ ^ 2 ≤ 2 * ((ds01 * (5 / 4) + c1 * (5 / 4)) ^ 2 + (ds01 * (1 / 64) + c1 * (1 / 64)) ^ 2 + ds01 ^ 2) + 2 * (ds23 ^ 2 * ((5 / 4 : ℝ) ^ 2 + (1 / 64) ^ 2 + 1)) + 4 * h01 ^ 2 + 4 * h23 ^ 2 + 2 := by
  have hsq : ∀ {x M : ℝ}, |x| ≤ M → x ^ 2 ≤ M ^ 2 := fun h => by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [PiLp.norm_sq_eq_of_L2]; simp_rw [Real.norm_eq_abs, sq_abs]; rw [Fintype.sum_sigma, Fin.sum_univ_two]; simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  have hcz_w0 : ∀ (j : Fin 4) (c : Fin 2), 2 ≤ j.val → tsCoarseAvg θ ⟨0, Sum.inl (j, c)⟩ = 0 := fun j c hj => by
    rw [ts_ps_coarseAvg_apply, (ts_ps_coarseGradProto_zero θ 0).1 j c hj, (ts_ps_coarseGradProto_zero θ 1).1 j c hj, (ts_ps_coarseGradProto_zero θ 2).1 j c hj, (ts_ps_coarseGradProto_zero θ 3).1 j c hj]; ring
  have hw0 : ∀ (j : Fin 4) (c : Fin 2), ((tsProtoMarginGrad θ 0 neg 0).ofLp + c0 • (tsCoarseAvg θ).ofLp) ⟨0, Sum.inl (j, c)⟩ ^ 2 ≤ if j.val < 2 then (ds01 * |tsProtoX 0 c| + c1 * |tsProtoX 0 c|) ^ 2 else ds23 ^ 2 * (tsProtoX 0 c) ^ 2 := fun j c => by
    change ((tsProtoMarginGrad θ 0 neg 0).ofLp ⟨0, Sum.inl (j, c)⟩ + c0 * (tsCoarseAvg θ).ofLp ⟨0, Sum.inl (j, c)⟩) ^ 2 ≤ _
    by_cases hj : j.val < 2
    · simp only [hj, ↓reduceIte]; exact hsq (hc0 j c hj)
    · simp only [hj, ↓reduceIte]
      have hcz : c0 * (tsCoarseAvg θ).ofLp ⟨0, Sum.inl (j, c)⟩ = 0 := by
        rcases hc1 with rfl | rfl; · simp
        · rw [one_mul]; exact hcz_w0 j c (by omega)
      change (tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * tsProtoX 0 c + c0 * (tsCoarseAvg θ).ofLp ⟨0, Sum.inl (j, c)⟩) ^ 2 ≤ _; rw [hcz, add_zero, mul_pow]; exact mul_le_mul_of_nonneg_right (hsq (hds23 j (by omega))) (sq_nonneg _)
  have hb0 : ∀ j : Fin 4, ((tsProtoMarginGrad θ 0 neg 0).ofLp + c0 • (tsCoarseAvg θ).ofLp) ⟨0, Sum.inr j⟩ ^ 2 ≤ if j.val < 2 then ds01 ^ 2 else ds23 ^ 2 := fun j => by
    have hcz : (tsCoarseAvg θ).ofLp ⟨0, Sum.inr j⟩ = 0 := by
      rw [ts_ps_coarseAvg_apply, (ts_ps_coarseGradProto_zero θ 0).2.1 j, (ts_ps_coarseGradProto_zero θ 1).2.1 j, (ts_ps_coarseGradProto_zero θ 2).2.1 j, (ts_ps_coarseGradProto_zero θ 3).2.1 j]; ring
    change (tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 + c0 * (tsCoarseAvg θ).ofLp ⟨0, Sum.inr j⟩) ^ 2 ≤ _; rw [hcz, mul_zero, add_zero]; by_cases hj : j.val < 2 <;> simp only [hj, ↓reduceIte]
    exact hsq (hds01 j hj); exact hsq (hds23 j (by omega))
  have hw1 : ∀ (c : Fin 3) (j : Fin 4), ((tsProtoMarginGrad θ 0 neg 0).ofLp + c0 • (tsCoarseAvg θ).ofLp) ⟨1, Sum.inl (c, j)⟩ ^ 2 ≤
      ((if c = 0 then (1 : ℝ) else 0) - (if c = neg then (1 : ℝ) else 0)) ^ 2 * (if j.val < 2 then h01 ^ 2 else h23 ^ 2) := fun c j => by
    have hcz : (tsCoarseAvg θ).ofLp ⟨1, Sum.inl (c, j)⟩ = 0 := by
      rw [ts_ps_coarseAvg_apply, (ts_ps_coarseGradProto_zero θ 0).2.2 _, (ts_ps_coarseGradProto_zero θ 1).2.2 _, (ts_ps_coarseGradProto_zero θ 2).2.2 _, (ts_ps_coarseGradProto_zero θ 3).2.2 _]; ring
    change (((if c = 0 then (1 : ℝ) else 0) - (if c = neg then (1 : ℝ) else 0)) * tsProtoH0 θ j 0 + c0 * (tsCoarseAvg θ).ofLp ⟨1, Sum.inl (c, j)⟩) ^ 2 ≤ _; rw [hcz, mul_zero, add_zero, mul_pow]; refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
    by_cases hj : j.val < 2 <;> simp only [hj, ↓reduceIte]
    exact hsq (hh01 j hj); exact hsq (hh23 j (by omega))
  have hsel : ∑ c : Fin 3, ((if c = 0 then (1 : ℝ) else 0) - (if c = neg then (1 : ℝ) else 0)) ^ 2 = 2 := by
    fin_cases neg <;> first | exact absurd rfl hne0 | (rw [Fin.sum_univ_three]; norm_num)
  have hb1 : ∑ c : Fin 3, ((tsProtoMarginGrad θ 0 neg 0).ofLp + c0 • (tsCoarseAvg θ).ofLp) ⟨1, Sum.inr c⟩ ^ 2 = 2 := by
    have hpt : ∀ c : Fin 3, ((tsProtoMarginGrad θ 0 neg 0).ofLp + c0 • (tsCoarseAvg θ).ofLp) ⟨1, Sum.inr c⟩ ^ 2 = ((if c = 0 then (1 : ℝ) else 0) - (if c = neg then (1 : ℝ) else 0)) ^ 2 := fun c => by
      have hcz : (tsCoarseAvg θ).ofLp ⟨1, Sum.inr c⟩ = 0 := by
        rw [ts_ps_coarseAvg_apply, (ts_ps_coarseGradProto_zero θ 0).2.2 _, (ts_ps_coarseGradProto_zero θ 1).2.2 _, (ts_ps_coarseGradProto_zero θ 2).2.2 _, (ts_ps_coarseGradProto_zero θ 3).2.2 _]; ring
      change (((if c = 0 then (1 : ℝ) else 0) - (if c = neg then (1 : ℝ) else 0)) + c0 * (tsCoarseAvg θ).ofLp ⟨1, Sum.inr c⟩) ^ 2 = _; rw [hcz, mul_zero, add_zero]
    simp_rw [hpt, hsel]
  have sw0 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => Finset.sum_le_sum fun c (_ : c ∈ Finset.univ) => hw0 j c; have sb0 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hb0 j
  have sw1 := Finset.sum_le_sum fun c (_ : c ∈ Finset.univ) => Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hw1 c j; dsimp [tsSetting, tsModel] at sw0 sb0 sw1 hb1 ⊢; refine (add_le_add (add_le_add sw0 sb0) (add_le_add sw1 hb1.le)).trans ?_
  simp_rw [← Finset.mul_sum]; rw [← Finset.sum_mul, hsel]; simp only [Fin.sum_univ_four, Fin.sum_univ_two]; dsimp [tsProtoX]; norm_num; linarith
lemma ts_sat_marginGrad_norm_le (s : Fin 2) {θ : VanillaParams tsSetting.model} (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40) :
    ‖corridorStageMarginGrad tsArch s θ‖ ≤ if s.val = 0 then (29469 / 5000 : ℝ) else 29461 / 5000 := by
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; have hh01 := fun j hj => ts_sat_h01_s01_bounds s hcorr hm j hj
  have hs01 : ∀ j : Fin 4, j.val < 2 → 0 ≤ tsProtoS0 θ j 0 ∧ tsProtoS0 θ j 0 ≤ 4859687 / 5000000 := fun j hj => ⟨(hs.hs01_0 j hj).1.trans' (by norm_num), (hs.hs01_0 j hj).2⟩
  have hh23 : ∀ j : Fin 4, 2 ≤ j.val → |tsProtoH0 θ j 0| ≤ 611329 / 1250000 := fun j hj => abs_le.mpr ⟨(hs.hh23_0 j hj).1.trans' (by norm_num), (hs.hh23_0 j hj).2⟩
  have hs23 : ∀ j : Fin 4, 2 ≤ j.val → 0 ≤ tsProtoS0 θ j 0 ∧ tsProtoS0 θ j 0 ≤ 2390349 / 2500000 := fun j hj => ⟨(hs.hs23_0 j hj).1.trans' (by norm_num), (hs.hs23_0 j hj).2⟩
  have hds_01 : ∀ (neg : Fin 3) (d01_hi : ℝ), (∀ j : Fin 4, j.val < 2 → 0 ≤ tsReadoutDiff θ 0 neg j ∧ tsReadoutDiff θ 0 neg j ≤ d01_hi) → ∀ j : Fin 4, j.val < 2 →
      |tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0| ≤ d01_hi * (4859687 / 5000000) := fun _ _ hd j hj => by
    rw [abs_mul, abs_of_nonneg (hd j hj).1, abs_of_nonneg (hs01 j hj).1]; exact mul_le_mul (hd j hj).2 (hs01 j hj).2 (hs01 j hj).1 (by linarith [(hd j hj).1, (hd j hj).2])
  have hds_23 : ∀ (neg : Fin 3) (d23_hi : ℝ), (∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θ 0 neg j| ≤ d23_hi) → ∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0| ≤ d23_hi * (2390349 / 2500000) := fun neg _ hd j hj => by
      rw [abs_mul, abs_of_nonneg (hs23 j hj).1]; exact mul_le_mul (hd j hj) (hs23 j hj).2 (hs23 j hj).1 (by linarith [abs_nonneg (tsReadoutDiff θ 0 neg j), hd j hj])
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte] at hh01 ⊢
    rw [ts_corridorStageMarginGrad_0_eq, ← sq_le_sq₀ (norm_nonneg _) (by norm_num), show tsGradM0 θ = tsProtoMarginGrad θ 0 2 0 + (1 : ℝ) • tsCoarseAvg θ from by dsimp [tsGradM0, tsCoarseAvg]; rw [one_smul]]
    have hds01 := hds_01 2 (10323 / 4096) (fun j hj => by
      have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; exact ⟨hd.2.1.1.trans' (by norm_num), hd.2.1.2⟩)
    have hds23 := hds_23 2 (1275 / 4096) (fun j hj => by
      have hd := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hd
      rw [abs_le]; exact ⟨by linarith [hd.2.1.1], hd.2.1.2⟩)
    exact (ts_ps_pmg_norm_sq_le 2 (by decide) hds01 hds23 (fun j hj => abs_le.mpr ⟨by linarith [(hh01 j hj).1], (hh01 j hj).2.1⟩) hh23 (fun j c hj => by
        rw [one_mul]; refine (abs_add_le _ _).trans (add_le_add ?_ (ts_ps_coarseAvg_w0_le hcorr.2.1 j c hj)); rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hds01 j hj) (abs_nonneg _)) (Or.inr rfl)).trans (by norm_num)
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte] at hh01 ⊢
    rw [ts_corridorStageMarginGrad_1_eq, ← sq_le_sq₀ (norm_nonneg _) (by norm_num), show tsGradM1 θ = tsProtoMarginGrad θ 0 1 0 + (0 : ℝ) • tsCoarseAvg θ from by dsimp [tsGradM1]; rw [zero_smul, add_zero]]
    have hds01 := hds_01 1 (5161 / 2048) (fun j hj => by
      have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; exact ⟨hd.1.1.trans' (by norm_num), hd.1.2⟩)
    have hds23 := hds_23 1 (637 / 2048) (fun j hj => by
      have hd := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hd
      rw [abs_le]; exact ⟨by linarith [hd.1.1], hd.1.2⟩)
    exact (ts_ps_pmg_norm_sq_le 1 (by decide) hds01 hds23 (fun j hj => abs_le.mpr ⟨by linarith [(hh01 j hj).1], (hh01 j hj).2.1⟩) hh23
      (fun j c hj => by rw [zero_mul, add_zero, zero_mul, add_zero, abs_mul]; exact mul_le_mul_of_nonneg_right (hds01 j hj) (abs_nonneg _)) (Or.inl rfl)).trans (by norm_num)
/-! ## Section 3: Correlated Margin Drift & Coherent Signal (`ts_corr_margin_drift_lb`, `ts_hcoh_sig`) -/
private lemma ts_ps_pmg_combo_inner_eq (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (q : Fin 4) (r : Fin 3 → ℝ) :
    inner ℝ (tsProtoMarginGrad θ cp cn 0) (tsProtoComboGrad θ q r) = (1 + tsProtoX 0 0 * tsProtoX q 0 + tsProtoX 0 1 * tsProtoX q 1) * ∑ j : Fin 4, tsReadoutDiff θ cp cn j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, r c * (θ 1).W c j) * tsProtoS0 θ j q) +
      (r cp - r cn) * (1 + ∑ j : Fin 4, tsProtoH0 θ j 0 * tsProtoH0 θ j q) := by
  rw [PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]; simp only [RCLike.inner_apply, conj_trivial, Fintype.sum_sum_type, Fintype.sum_prod_type]
  have h0 : (∑ j : Fin 4, ∑ c : Fin 2, tsProtoComboGrad θ q r ⟨0, Sum.inl (j, c)⟩ * tsProtoMarginGrad θ cp cn 0 ⟨0, Sum.inl (j, c)⟩) + (∑ j : Fin 4, tsProtoComboGrad θ q r ⟨0, Sum.inr j⟩ * tsProtoMarginGrad θ cp cn 0 ⟨0, Sum.inr j⟩) =
      (1 + tsProtoX 0 0 * tsProtoX q 0 + tsProtoX 0 1 * tsProtoX q 1) * ∑ j : Fin 4, tsReadoutDiff θ cp cn j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, r c * (θ 1).W c j) * tsProtoS0 θ j q) := by
    rw [← Finset.sum_add_distrib, Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_; rw [Fin.sum_univ_two]
    change ((∑ c : Fin 3, r c * (θ 1).W c j) * tsProtoS0 θ j q * tsProtoX q 0) * (tsReadoutDiff θ cp cn j * tsProtoS0 θ j 0 * tsProtoX 0 0) +
      ((∑ c : Fin 3, r c * (θ 1).W c j) * tsProtoS0 θ j q * tsProtoX q 1) * (tsReadoutDiff θ cp cn j * tsProtoS0 θ j 0 * tsProtoX 0 1) +
      ((∑ c : Fin 3, r c * (θ 1).W c j) * tsProtoS0 θ j q) * (tsReadoutDiff θ cp cn j * tsProtoS0 θ j 0) = _; ring
  have hsel : ∀ f : Fin 3 → ℝ, ∑ c : Fin 3, f c * ((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) = f cp - f cn := fun f => by fin_cases cp <;> fin_cases cn <;> simp [Fin.sum_univ_three] <;> ring
  have h1 : (∑ c : Fin 3, ∑ j : Fin 4, tsProtoComboGrad θ q r ⟨1, Sum.inl (c, j)⟩ * tsProtoMarginGrad θ cp cn 0 ⟨1, Sum.inl (c, j)⟩) + (∑ c : Fin 3, tsProtoComboGrad θ q r ⟨1, Sum.inr c⟩ * tsProtoMarginGrad θ cp cn 0 ⟨1, Sum.inr c⟩) =
      (r cp - r cn) * (1 + ∑ j : Fin 4, tsProtoH0 θ j 0 * tsProtoH0 θ j q) := by
    rw [Finset.sum_comm]
    have h1l : ∀ j : Fin 4, ∑ c : Fin 3, tsProtoComboGrad θ q r ⟨1, Sum.inl (c, j)⟩ * tsProtoMarginGrad θ cp cn 0 ⟨1, Sum.inl (c, j)⟩ = (r cp - r cn) * (tsProtoH0 θ j 0 * tsProtoH0 θ j q) := fun j => by
      have hpt : ∀ c : Fin 3, tsProtoComboGrad θ q r ⟨1, Sum.inl (c, j)⟩ * tsProtoMarginGrad θ cp cn 0 ⟨1, Sum.inl (c, j)⟩ =
          (r c * tsProtoH0 θ j q * tsProtoH0 θ j 0) * ((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) := fun c => by
        change (r c * tsProtoH0 θ j q) * (((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) * tsProtoH0 θ j 0) = _; ring
      simp_rw [hpt, hsel]; ring
    have h1r : ∑ c : Fin 3, tsProtoComboGrad θ q r ⟨1, Sum.inr c⟩ * tsProtoMarginGrad θ cp cn 0 ⟨1, Sum.inr c⟩ = r cp - r cn := by
      have hpt : ∀ c : Fin 3, tsProtoComboGrad θ q r ⟨1, Sum.inr c⟩ * tsProtoMarginGrad θ cp cn 0 ⟨1, Sum.inr c⟩ = r c * ((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) := fun c => rfl; simp_rw [hpt, hsel]
    simp_rw [h1l, h1r, ← Finset.mul_sum]; ring
  change _ = _; erw [h0, h1]
private lemma ts_ps_pmg_inner_lb (s : Fin 2) {θ : VanillaParams tsSetting.model} (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40) :
    (s = 0 → (1416615 / 100000 : ℝ) ≤ inner ℝ (tsProtoMarginGrad θ 0 2 0) (tsProtoMarginGrad θ 0 1 0) ∧ (1532632 / 100000 : ℝ) ≤ inner ℝ (tsProtoMarginGrad θ 0 2 0) (tsProtoMarginGrad θ 0 2 0)) ∧
    (s = 1 → (1531842 / 100000 : ℝ) ≤ inner ℝ (tsProtoMarginGrad θ 0 1 0) (tsProtoMarginGrad θ 0 1 0) ∧ (1416169 / 100000 : ℝ) ≤ inner ℝ (tsProtoMarginGrad θ 0 1 0) (tsProtoMarginGrad θ 0 2 0)) := by
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; have hh01 := fun j hj => (ts_sat_h01_s01_bounds s hcorr hm j hj).1; have hs01 := fun j hj => (ts_sat_h01_s01_bounds s hcorr hm j hj).2.2
  have hd02 : ∀ j : Fin 4, j.val < 2 → (3797 / 2048 : ℝ) ≤ tsReadoutDiff θ 0 2 j := fun j hj => by
    have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; exact hd.2.1.1
  have hd01 : ∀ j : Fin 4, j.val < 2 → (7593 / 4096 : ℝ) ≤ tsReadoutDiff θ 0 1 j := fun j hj => by
    have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; exact hd.1.1
  have h23_cross : ∀ j : Fin 4, 2 ≤ j.val → -(1275 / 4096 : ℝ) * (41 / 4096) * (2390349 / 2500000) ^ 2 ≤ tsReadoutDiff θ 0 2 j * tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0 ^ 2 := fun j hj => by
    have hd := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hd
    have hprod : -(1275 / 4096 : ℝ) * (41 / 4096) ≤ tsReadoutDiff θ 0 2 j * tsReadoutDiff θ 0 1 j := by nlinarith [hd.1.1, hd.1.2, hd.2.1.1, hd.2.1.2]
    have hsq := pow_le_pow_left₀ ((hs.hs23_0 j hj).1.trans' (by norm_num)) (hs.hs23_0 j hj).2 2; nlinarith [sq_nonneg (tsProtoS0 θ j 0)]
  have hh_lb : 1 + 2 * (8375961 / 50000000 : ℝ) ^ 2 + 2 * (2094289 / 10000000 : ℝ) ^ 2 ≤ 1 + ∑ j : Fin 4, tsProtoH0 θ j 0 ^ 2 := by
    rw [Fin.sum_univ_four]; linarith [pow_le_pow_left₀ (by norm_num) (hh01 0 (by decide)) 2, pow_le_pow_left₀ (by norm_num) (hh01 1 (by decide)) 2,
      pow_le_pow_left₀ (by norm_num) (hs.hh23_0 2 (by decide)).1 2, pow_le_pow_left₀ (by norm_num) (hs.hh23_0 3 (by decide)).1 2]
  have hcore : ∀ (neg c_oth : Fin 3) {d_neg_lo d_oth_lo s_lo t23_lo M_lb : ℝ} (sel_c : ℝ), (∀ j : Fin 4, j.val < 2 → d_neg_lo ≤ tsReadoutDiff θ 0 neg j) → 0 ≤ d_neg_lo →
      (∀ j : Fin 4, j.val < 2 → d_oth_lo ≤ tsReadoutDiff θ 0 c_oth j) → 0 ≤ d_oth_lo → (∀ j : Fin 4, j.val < 2 → s_lo ≤ tsProtoS0 θ j 0) → 0 ≤ s_lo →
      (∀ j : Fin 4, 2 ≤ j.val → t23_lo ≤ tsReadoutDiff θ 0 neg j * tsReadoutDiff θ 0 c_oth j * tsProtoS0 θ j 0 ^ 2) →
      (∑ c : Fin 3, ((if c = 0 then (1 : ℝ) else 0) - (if c = neg then (1 : ℝ) else 0)) * ((if c = 0 then (1 : ℝ) else 0) - (if c = c_oth then (1 : ℝ) else 0))) = sel_c → 0 ≤ sel_c →
      M_lb ≤ (10497 / 4096 : ℝ) * (2 * (d_neg_lo * d_oth_lo * s_lo ^ 2) + 2 * t23_lo) + sel_c * (1 + 2 * (8375961 / 50000000 : ℝ) ^ 2 + 2 * (2094289 / 10000000 : ℝ) ^ 2) →
      M_lb ≤ inner ℝ (tsProtoMarginGrad θ 0 neg 0) (tsProtoMarginGrad θ 0 c_oth 0) := by
    intro neg c_oth d_neg_lo d_oth_lo s_lo t23_lo M_lb sel_c hdn hdn0 hdo hdo0 hsl hsl0 ht23 hsel hsel0 hnum
    have hcomb := ts_ps_pmg_combo_inner_eq θ 0 neg 0 (fun c => (if c = 0 then (1 : ℝ) else 0) - (if c = c_oth then (1 : ℝ) else 0))
    have hc_cases : c_oth = 0 ∨ c_oth = 1 ∨ c_oth = 2 := by fin_cases c_oth <;> simp
    have hsum_rd : ∀ j : Fin 4, (∑ c : Fin 3, ((if c = 0 then (1 : ℝ) else 0) - (if c = c_oth then (1 : ℝ) else 0)) * (θ 1).W c j) = tsReadoutDiff θ 0 c_oth j := fun j => by
      dsimp [tsReadoutDiff]; rcases hc_cases with rfl | rfl | rfl <;> simp [Fin.sum_univ_three] <;> ring
    have hcmb_eq : tsProtoComboGrad θ 0 (fun c => (if c = 0 then (1 : ℝ) else 0) - (if c = c_oth then (1 : ℝ) else 0)) = tsProtoMarginGrad θ 0 c_oth 0 := by
      ext ⟨i, s'⟩; rcases witness_fin2_cases i with rfl | rfl
      · rcases s' with ⟨j, c⟩ | j <;> (dsimp [tsProtoComboGrad, tsProtoMarginGrad]; rw [hsum_rd])
      · rcases s' with ⟨c, j⟩ | c <;> rfl
    have hsel_eq : (if (0 : Fin 3) = 0 then (1 : ℝ) else 0) - (if (0 : Fin 3) = c_oth then (1 : ℝ) else 0) - ((if neg = 0 then (1 : ℝ) else 0) - (if neg = c_oth then (1 : ℝ) else 0)) = sel_c := by
      rw [← hsel, Fin.sum_univ_three]; fin_cases neg <;> rcases hc_cases with rfl | rfl | rfl <;> norm_num
    rw [hcmb_eq, hsel_eq] at hcomb; simp_rw [hsum_rd, ← sq (tsProtoH0 θ _ 0)] at hcomb; dsimp [tsProtoX] at hcomb; norm_num at hcomb
    have t01 : ∀ j : Fin 4, j.val < 2 → d_neg_lo * d_oth_lo * s_lo ^ 2 ≤ tsReadoutDiff θ 0 neg j * tsReadoutDiff θ 0 c_oth j * tsProtoS0 θ j 0 ^ 2 := fun j hj => mul_le_mul (mul_le_mul (hdn j hj) (hdo j hj) hdo0 (hdn0.trans (hdn j hj)))
        (pow_le_pow_left₀ hsl0 (hsl j hj) 2) (sq_nonneg _) (mul_nonneg (hdn0.trans (hdn j hj)) (hdo0.trans (hdo j hj)))
    have hr01 : ∀ j : Fin 4, tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * (tsReadoutDiff θ 0 c_oth j * tsProtoS0 θ j 0) = tsReadoutDiff θ 0 neg j * tsReadoutDiff θ 0 c_oth j * tsProtoS0 θ j 0 ^ 2 := fun _ => by ring
    simp_rw [hr01] at hcomb; rw [hcomb, Fin.sum_univ_four]; linarith [t01 0 (by decide), t01 1 (by decide), ht23 2 (by decide), ht23 3 (by decide), mul_le_mul_of_nonneg_left hh_lb hsel0]
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte] at hs01
    refine ⟨fun _ => ⟨hcore 2 1 1 hd02 (by norm_num) hd01 (by norm_num) hs01 (by norm_num) h23_cross (by rw [Fin.sum_univ_three]; norm_num) (by norm_num) (by norm_num),
      hcore 2 2 2 hd02 (by norm_num) hd02 (by norm_num) hs01 (by norm_num) (fun _ _ => by rw [← sq]; positivity) (by rw [Fin.sum_univ_three]; norm_num) (by norm_num) (by norm_num)⟩,
      fun h => absurd h (by decide)⟩
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte] at hs01
    refine ⟨fun h => absurd h (by decide), fun _ => ⟨hcore 1 1 2 hd01 (by norm_num) hd01 (by norm_num) hs01 (by norm_num) (fun _ _ => by rw [← sq]; positivity) (by rw [Fin.sum_univ_three]; norm_num) (by norm_num) (by norm_num),
      hcore 1 2 1 hd01 (by norm_num) hd02 (by norm_num) hs01 (by norm_num) (fun j hj => by simpa [mul_comm (tsReadoutDiff θ 0 1 j)] using h23_cross j hj) (by rw [Fin.sum_univ_three]; norm_num) (by norm_num) (by norm_num)⟩⟩
private lemma ts_ps_p0_bounds (s : Fin 2) {θ : VanillaParams tsSetting.model} (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40) {a1 a2 : ℝ} :
    let e1_lo : ℝ := if s.val = 0 then (341077207 / 20000000 : ℝ)⁻¹ else (265116741 / 100000000 : ℝ)⁻¹; let e2_lo : ℝ := if s.val = 0 then (265118697 / 100000000 : ℝ)⁻¹ else (853066407 / 50000000 : ℝ)⁻¹
    (0 ≤ a1 * (1 + e2_lo) - a2 * e2_lo) → (0 ≤ a2 * (1 + e1_lo) - a1 * e1_lo) →
    (a1 * e1_lo + a2 * e2_lo) / (1 + e1_lo + e2_lo) ≤ tsProtoSoftmax θ 1 0 * a1 + tsProtoSoftmax θ 2 0 * a2 ∧
    tsProtoSoftmax θ 0 0 ≤ (1 + e1_lo + e2_lo)⁻¹ := by
  intro e1_lo e2_lo hpos1 hpos2
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; set e1 : ℝ := Real.exp (-tsProtoMargin θ 0 1 0); set e2 : ℝ := Real.exp (-tsProtoMargin θ 0 2 0)
  have hden : (∑ k : Fin 3, Real.exp (tsProtoLogit θ k 0)) = Real.exp (tsProtoLogit θ 0 0) * (1 + e1 + e2) := by
    rw [Fin.sum_univ_three, mul_add, mul_add, mul_one, ← Real.exp_add, ← Real.exp_add]
    have h1 : tsProtoLogit θ 0 0 + -tsProtoMargin θ 0 1 0 = tsProtoLogit θ 1 0 := by rw [← ts_protoLogit_sub_eq_margin θ 0 1 0]; ring
    have h2 : tsProtoLogit θ 0 0 + -tsProtoMargin θ 0 2 0 = tsProtoLogit θ 2 0 := by rw [← ts_protoLogit_sub_eq_margin θ 0 2 0]; ring
    rw [h1, h2]
  have hp0 : tsProtoSoftmax θ 0 0 = (1 + e1 + e2)⁻¹ := by dsimp [tsProtoSoftmax]; rw [hden, div_mul_cancel_left₀ (by positivity)]
  have hp1 : tsProtoSoftmax θ 1 0 = e1 / (1 + e1 + e2) := by
    dsimp [tsProtoSoftmax]; rw [hden, show Real.exp (tsProtoLogit θ 1 0) = Real.exp (tsProtoLogit θ 0 0) * e1 by
      rw [← Real.exp_add, show tsProtoLogit θ 0 0 + -tsProtoMargin θ 0 1 0 = tsProtoLogit θ 1 0 by rw [← ts_protoLogit_sub_eq_margin θ 0 1 0]; ring]]
    exact mul_div_mul_left _ _ (by positivity)
  have hp2 : tsProtoSoftmax θ 2 0 = e2 / (1 + e1 + e2) := by
    dsimp [tsProtoSoftmax]; rw [hden, show Real.exp (tsProtoLogit θ 2 0) = Real.exp (tsProtoLogit θ 0 0) * e2 by
      rw [← Real.exp_add, show tsProtoLogit θ 0 0 + -tsProtoMargin θ 0 2 0 = tsProtoLogit θ 2 0 by rw [← ts_protoLogit_sub_eq_margin θ 0 2 0]; ring]]
    exact mul_div_mul_left _ _ (by positivity)
  have hm_ub : ∀ {neg : Fin 3} {h01_hi d01_hi d23_hi b0_hi bneg_lo : ℝ}, (∀ j : Fin 4, j.val < 2 → 0 ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ h01_hi) →
      (∀ j : Fin 4, j.val < 2 → tsReadoutDiff θ 0 neg j ≤ d01_hi) → 0 ≤ d01_hi → (∀ j : Fin 4, 2 ≤ j.val → tsReadoutDiff θ 0 neg j ≤ d23_hi) → 0 ≤ d23_hi →
      (θ 1).b 0 - (θ 1).b neg ≤ b0_hi - bneg_lo →
      tsProtoMargin θ 0 neg 0 ≤ 2 * d01_hi * h01_hi + 2 * d23_hi * (611329 / 1250000) + (b0_hi - bneg_lo) := fun hh hd01 hd01_nn hd23 hd23_nn _ => by
    have t01 := fun j hj => mul_le_mul (hd01 j hj) (hh j hj).2 (hh j hj).1 hd01_nn; have t23 := fun j hj => mul_le_mul (hd23 j hj) (hs.hh23_0 j hj).2 ((hs.hh23_0 j hj).1.trans' (by norm_num)) hd23_nn
    dsimp [tsProtoMargin]; rw [Fin.sum_univ_four]; linarith [t01 0 (by decide), t01 1 (by decide), t23 2 (by decide), t23 3 (by decide)]
  have hexp_inv : ∀ {m cap mid : ℝ}, m ≤ (16 : ℝ) → 0 ≤ m → (1 + m / 16 + (m / 16) ^ 2 / 2 + (m / 16) ^ 3 / 6 + (m / 16) ^ 4 / 24 + (m / 16) ^ 5 / 120 + (m / 16) ^ 6 / 720 + (m / 16) ^ 7 / 5040 + (m / 16) ^ 8 / 35840 ≤ mid) →
      mid ^ 16 ≤ cap → ∀ {x : ℝ}, x ≤ m → cap⁻¹ ≤ Real.exp (-x) := fun {m cap mid} hm16 hm0 hmid hcap {x} hx => by
    rw [Real.exp_neg]; exact inv_anti₀ (Real.exp_pos _) ((Real.exp_le_exp.mpr hx).trans (ts_dyn_exp_ub16 hm0 (div_le_one_of_le₀ hm16 (by norm_num)) hmid hcap))
  have he12 : e1_lo ≤ e1 ∧ e2_lo ≤ e2 := by
    rcases witness_fin2_cases s with rfl | rfl
    · simp only [Fin.val_zero, ↓reduceIte, e1_lo, e2_lo]
      have hm2 : tsProtoMargin θ 0 2 0 ≤ 39 / 40 + 3663 / 500000000 := by have hobs := (abs_le.mp (ts_stageMarginObs_0_sub_abs_le hcorr.2.1)).1; linarith [hm]
      have hm1 : tsProtoMargin θ 0 1 0 ≤ 14522247877 / 5120000000 := by
        have hh01 := fun j hj => ts_sat_h01_s01_bounds 0 hcorr hm j hj
        exact (hm_ub (neg := 1) (h01_hi := 373797 / 1000000) (d01_hi := 5161 / 2048) (d23_hi := 637 / 2048) (b0_hi := 411 / 1024) (bneg_lo := -1011 / 4096) (fun j hj => ⟨(hh01 j hj).1.trans' (by norm_num), by simpa using (hh01 j hj).2.1⟩)
          (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; exact hd.1.2) (by norm_num)
          (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hd; exact hd.1.2) (by norm_num)
          (by linarith [hb.hb1_0.2, hb.hb1_1.1])).trans (by norm_num)
      exact ⟨hexp_inv (by norm_num) (by norm_num) (by norm_num : _ ≤ (29848941 / 25000000 : ℝ)) (by norm_num : _ ≤ (341077207 / 20000000 : ℝ)) hm1,
        hexp_inv (by norm_num) (by norm_num) (by norm_num : _ ≤ (53141649 / 50000000 : ℝ)) (by norm_num : _ ≤ (265118697 / 100000000 : ℝ)) hm2⟩
    · simp only [Fin.val_one, one_ne_zero, ↓reduceIte, e1_lo, e2_lo]
      have hm1 : tsProtoMargin θ 0 1 0 ≤ 39 / 40 := by rw [← ts_stageMarginObs_1_eq θ]; exact hm.le
      have hm2 : tsProtoMargin θ 0 2 0 ≤ 2904897821 / 1024000000 := by
        have hh01 := fun j hj => ts_sat_h01_s01_bounds 1 hcorr hm j hj
        exact (hm_ub (neg := 2) (h01_hi := 186997 / 500000) (d01_hi := 10323 / 4096) (d23_hi := 1275 / 4096) (b0_hi := 411 / 1024) (bneg_lo := -1007 / 4096) (fun j hj => ⟨(hh01 j hj).1.trans' (by norm_num), by simpa using (hh01 j hj).2.1⟩)
          (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; exact hd.2.1.2) (by norm_num)
          (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hd; exact hd.2.1.2) (by norm_num)
          (by linarith [hb.hb1_0.2, hb.hb1_2.1])).trans (by norm_num)
      exact ⟨hexp_inv (by norm_num) (by norm_num) (by norm_num : _ ≤ (106283249 / 100000000 : ℝ)) (by norm_num : _ ≤ (265116741 / 100000000 : ℝ)) hm1,
        hexp_inv (by norm_num) (by norm_num) (by norm_num : _ ≤ (119399031 / 100000000 : ℝ)) (by norm_num : _ ≤ (853066407 / 50000000 : ℝ)) hm2⟩
  have he_pos : 0 < 1 + e1_lo + e2_lo := by dsimp [e1_lo, e2_lo]; split_ifs <;> norm_num
  refine ⟨?_, ?_⟩
  · rw [hp1, hp2, show e1 / (1 + e1 + e2) * a1 + e2 / (1 + e1 + e2) * a2 = (a1 * e1 + a2 * e2) / (1 + e1 + e2) by ring, div_le_div_iff₀ he_pos (by positivity)]
    have hid : (a1 * e1 + a2 * e2) * (1 + e1_lo + e2_lo) - (a1 * e1_lo + a2 * e2_lo) * (1 + e1 + e2) = (a1 * (1 + e2_lo) - a2 * e2_lo) * (e1 - e1_lo) + (a2 * (1 + e1_lo) - a1 * e1_lo) * (e2 - e2_lo) := by ring
    linarith [add_nonneg (mul_nonneg hpos1 (sub_nonneg.mpr he12.1)) (mul_nonneg hpos2 (sub_nonneg.mpr he12.2))]
  · rw [hp0]; exact inv_anti₀ he_pos (by linarith [he12.1, he12.2])
private lemma ts_ps_neg_sampleCEGrad_p0 (θ : VanillaParams tsSetting.model) {u : Fin 1024} (hp0 : tsProto u = 0) : -vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) =
      tsProtoSoftmax θ 1 0 • tsProtoMarginGrad θ 0 1 0 + tsProtoSoftmax θ 2 0 • tsProtoMarginGrad θ 0 2 0 := by
  rw [ts_sampleCEGrad_eq, hp0]; have hsum := ts_protoSoftmax_sum_one θ 0
  have hce0 : tsProtoCEOutGrad θ 0 0 = -(tsProtoSoftmax θ 1 0 + tsProtoSoftmax θ 2 0) := by dsimp [tsProtoCEOutGrad, tsProtoY]; norm_num; linarith
  have hce1 : tsProtoCEOutGrad θ 0 1 = tsProtoSoftmax θ 1 0 := by dsimp [tsProtoCEOutGrad, tsProtoY]; norm_num
  have hce2 : tsProtoCEOutGrad θ 0 2 = tsProtoSoftmax θ 2 0 := by dsimp [tsProtoCEOutGrad, tsProtoY]; norm_num
  ext ⟨i, s'⟩; rcases witness_fin2_cases i with rfl | rfl
  · rcases s' with ⟨j, c⟩ | j <;>
      · simp only [PiLp.neg_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
        dsimp [tsProtoComboGrad, tsProtoMarginGrad, tsReadoutDiff]; rw [Fin.sum_univ_three, hce0, hce1, hce2]; ring
  · rcases s' with ⟨c, j⟩ | c <;>
      · simp only [PiLp.neg_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
        dsimp [tsProtoComboGrad, tsProtoMarginGrad]; fin_cases c <;> (dsimp; simp only [hce0, hce1, hce2]; ring)
private lemma ts_ps_sum_norm_le (f : Fin 1024 → VanillaParamSpace tsSetting.model) : ∀ s : Finset (Fin 1024), ‖∑ u ∈ s, f u‖ ≤ ∑ u ∈ s, ‖f u‖ := fun s => Finset.induction_on s (by simp) fun a s hns ih => by
    rw [Finset.sum_insert hns, Finset.sum_insert hns]; exact (norm_add_le _ _).trans (add_le_add le_rfl ih)
private lemma ts_ps_noisy_drift_bd {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ) {neg : Fin 3} {d01_hi d23_hi h01_hi p0_ub r_sec3 b1 b2 b3 : ℝ}
    (hd01 : ∀ j : Fin 4, j.val < 2 → |tsReadoutDiff θ 0 neg j| ≤ d01_hi) (hd01_nn : 0 ≤ d01_hi)
    (hd23 : ∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θ 0 neg j| ≤ d23_hi) (hd23_nn : 0 ≤ d23_hi)
    (hh01 : ∀ j : Fin 4, j.val < 2 → |tsProtoH0 θ j 0| ≤ h01_hi) (hh01_nn : 0 ≤ h01_hi)
    (hp0_ub : tsProtoSoftmax θ 0 0 ≤ p0_ub) (hp0_nn : 0 ≤ p0_ub)
    (hr1 : |tsProtoCEOutGrad θ 1 0 - tsProtoCEOutGrad θ 1 neg| ≤ (if neg = 2 then (99231 / 100000 : ℝ) else 1992311 / 1000000))
    (hr2 : |tsProtoCEOutGrad θ 2 0 - tsProtoCEOutGrad θ 2 neg| ≤ (if neg = 2 then (1950103 / 1000000 : ℝ) else 950117 / 1000000))
    (hr3 : |tsProtoCEOutGrad θ 3 0 - tsProtoCEOutGrad θ 3 neg| ≤ r_sec3) (hr3_nn : 0 ≤ r_sec3)
    (hb1 : (10495 / 4096 : ℝ) * (2 * d01_hi * ((5161 / 2048 : ℝ) * (1947781 / 2000000) * (4859687 / 5000000)) + 2 * d23_hi * ((3039 / 10000 : ℝ) * (2390349 / 2500000))) +
        (if neg = 2 then (99231 / 100000 : ℝ) else 1992311 / 1000000) * (1 + 2 * h01_hi * (4965201 / 5000000) + 2 * (611329 / 1250000) * (4934881 / 10000000)) ≤ b1)
    (hb2 : (9 / 16 : ℝ) * (2 * d01_hi * ((24423 / 10000 : ℝ) * (4859687 / 5000000)) + 2 * d23_hi * ((3039 / 10000 : ℝ) * (2390349 / 2500000))) +
        (if neg = 2 then (1950103 / 1000000 : ℝ) else 950117 / 1000000) * (1 + 2 * h01_hi * (2378523 / 2500000) + 2 * (611329 / 1250000) * (2013553 / 5000000)) ≤ b2)
    (hb3 : (10497 / 4096 : ℝ) * (2 * d01_hi * ((p0_ub * (10323 / 4096) + (310463 / 1000000) * (131 / 512)) * (4859687 / 5000000) ^ 2) + 2 * d23_hi * ((3039 / 10000 : ℝ) * (2390349 / 2500000))) +
        r_sec3 * (1 + 2 * h01_hi * (9931243 / 10000000) + 2 * (611329 / 1250000) * (611329 / 1250000)) ≤ b3) :
    -(b1 + b2 + b3) ≤ inner ℝ (tsProtoMarginGrad θ 0 neg 0) (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting ⟨1021, by decide⟩ θ)) +
      inner ℝ (tsProtoMarginGrad θ 0 neg 0) (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting ⟨1022, by decide⟩ θ)) +
      inner ℝ (tsProtoMarginGrad θ 0 neg 0) (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting ⟨1023, by decide⟩ θ)) := by
  have hpt : ∀ (u : Fin 1024) (q : Fin 4), tsProto u = q → ∀ {K_x ds01_cap ds23_cap r_cap h01_q h23_q B : ℝ},
      |1 + tsProtoX 0 0 * tsProtoX q 0 + tsProtoX 0 1 * tsProtoX q 1| ≤ K_x → 0 ≤ K_x →
      (∀ j : Fin 4, j.val < 2 → |(∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q * tsProtoS0 θ j 0| ≤ ds01_cap) →
      (∀ j : Fin 4, 2 ≤ j.val → |(∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q * tsProtoS0 θ j 0| ≤ ds23_cap) →
      |tsProtoCEOutGrad θ q 0 - tsProtoCEOutGrad θ q neg| ≤ r_cap → 0 ≤ r_cap → (∀ j : Fin 4, j.val < 2 → |tsProtoH0 θ j q| ≤ h01_q) → 0 ≤ h01_q →
      (∀ j : Fin 4, 2 ≤ j.val → |tsProtoH0 θ j q| ≤ h23_q) → 0 ≤ h23_q →
      K_x * (2 * d01_hi * ds01_cap + 2 * d23_hi * ds23_cap) + r_cap * (1 + 2 * h01_hi * h01_q + 2 * (611329 / 1250000) * h23_q) ≤ B →
      -B ≤ inner ℝ (tsProtoMarginGrad θ 0 neg 0) (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) := by
    intro u q hq K_x ds01_cap ds23_cap r_cap h01_q h23_q B hK hK0 hds1 hds2 hrc hrc0 hq1 _ hq2 _ hB
    rw [inner_neg_right, ts_sampleCEGrad_eq, hq, ts_ps_pmg_combo_inner_eq]
    have hterm0 : ∀ j : Fin 4, j.val < 2 → |tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q)| ≤ d01_hi * ds01_cap := fun j hj => by
      rw [show tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q) =
        tsReadoutDiff θ 0 neg j * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q * tsProtoS0 θ j 0) by ring, abs_mul]
      exact mul_le_mul (hd01 j hj) (hds1 j hj) (abs_nonneg _) hd01_nn
    have hterm2 : ∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q)| ≤ d23_hi * ds23_cap := fun j hj => by
      rw [show tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q) =
        tsReadoutDiff θ 0 neg j * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q * tsProtoS0 θ j 0) by ring, abs_mul]
      exact mul_le_mul (hd23 j hj) (hds2 j hj) (abs_nonneg _) hd23_nn
    have hsum0 : |∑ j : Fin 4, tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q)| ≤ 2 * d01_hi * ds01_cap + 2 * d23_hi * ds23_cap := by
      rw [Fin.sum_univ_four]; exact ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add
        ((abs_add_le _ _).trans (add_le_add (hterm0 0 (by decide)) (hterm0 1 (by decide)))) (hterm2 2 (by decide)))) (hterm2 3 (by decide)))).trans (by linarith)
    have hhh : |1 + ∑ j : Fin 4, tsProtoH0 θ j 0 * tsProtoH0 θ j q| ≤ 1 + 2 * h01_hi * h01_q + 2 * (611329 / 1250000) * h23_q := by
      have h1 : ∀ j : Fin 4, j.val < 2 → |tsProtoH0 θ j 0 * tsProtoH0 θ j q| ≤ h01_hi * h01_q := fun j hj => by
        rw [abs_mul]; exact mul_le_mul (hh01 j hj) (hq1 j hj) (abs_nonneg _) hh01_nn
      have h2 : ∀ j : Fin 4, 2 ≤ j.val → |tsProtoH0 θ j 0 * tsProtoH0 θ j q| ≤ (611329 / 1250000) * h23_q := fun j hj => by
        rw [abs_mul]; exact mul_le_mul (abs_le.mpr ⟨(hs.hh23_0 j hj).1.trans' (by norm_num), (hs.hh23_0 j hj).2⟩) (hq2 j hj) (abs_nonneg _) (by norm_num)
      have hsum_h : |∑ j : Fin 4, tsProtoH0 θ j 0 * tsProtoH0 θ j q| ≤ 2 * h01_hi * h01_q + 2 * (611329 / 1250000) * h23_q := by
        rw [Fin.sum_univ_four]; exact ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (h1 0 (by decide)) (h1 1 (by decide)))) (h2 2 (by decide)))) (h2 3 (by decide)))).trans (by linarith)
      exact (abs_add_le _ _).trans (by rw [abs_one]; linarith)
    have htot : |(1 + tsProtoX 0 0 * tsProtoX q 0 + tsProtoX 0 1 * tsProtoX q 1) * ∑ j : Fin 4, tsReadoutDiff θ 0 neg j * tsProtoS0 θ j 0 * ((∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q) +
        (tsProtoCEOutGrad θ q 0 - tsProtoCEOutGrad θ q neg) * (1 + ∑ j : Fin 4, tsProtoH0 θ j 0 * tsProtoH0 θ j q)| ≤ B :=
      ((abs_add_le _ _).trans (add_le_add (by rw [abs_mul]; exact mul_le_mul hK hsum0 (abs_nonneg _) hK0) (by rw [abs_mul]; exact mul_le_mul hrc hhh (abs_nonneg _) hrc0))).trans hB
    rw [← neg_le, neg_neg]; exact (abs_le.mp htot).2
  have hds23_cap : ∀ (q j : Fin 4), 2 ≤ j.val →
      |(∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q * tsProtoS0 θ j 0| ≤ (3039 / 10000 : ℝ) * (2390349 / 2500000) := fun q j hj => by
    obtain ⟨u_q, hu_q⟩ : ∃ u_q : Fin 1024, tsProto u_q = q := by
      fin_cases q
      · exact ⟨0, (ts_proto_0_iff 0).mpr (by decide)⟩
      · exact ⟨⟨1021, by decide⟩, (ts_proto_1_iff _).mpr rfl⟩
      · exact ⟨⟨1022, by decide⟩, (ts_proto_2_iff _).mpr rfl⟩
      · exact ⟨⟨1023, by decide⟩, (ts_proto_3_iff _).mpr rfl⟩
    have hj23 : j = 2 ∨ j = 3 := by fin_cases j <;> first | exact absurd hj (by decide) | exact Or.inl rfl | exact Or.inr rfl
    have hcap_q : |(∑ c : Fin 3, tsProtoCEOutGrad θ q c * (θ 1).W c j) * tsProtoS0 θ j q| ≤ 3039 / 10000 := by
      rcases hj23 with rfl | rfl
      · have hc := ts_box_sampleGrad_coord_le hb hs hp u_q 10; rw [ts_sampleCEGrad_eq, hu_q] at hc; exact hc
      · have hc := ts_box_sampleGrad_coord_le hb hs hp u_q 11; rw [ts_sampleCEGrad_eq, hu_q] at hc; exact hc
    rw [abs_mul, abs_of_nonneg ((hs.hs23_0 j hj).1.trans' (by norm_num))]; exact mul_le_mul hcap_q (hs.hs23_0 j hj).2 ((hs.hs23_0 j hj).1.trans' (by norm_num)) (by norm_num)
  have h1 := hpt ⟨1021, by decide⟩ 1 ((ts_proto_1_iff _).mpr rfl) (K_x := 10495 / 4096) (ds01_cap := (5161 / 2048 : ℝ) * (1947781 / 2000000) * (4859687 / 5000000))
    (ds23_cap := (3039 / 10000 : ℝ) * (2390349 / 2500000)) (r_cap := if neg = 2 then (99231 / 100000 : ℝ) else 1992311 / 1000000)
    (h01_q := 4965201 / 5000000) (h23_q := 4934881 / 10000000) (B := b1) (by dsimp [tsProtoX]; norm_num) (by norm_num)
    (fun j hj => by
      have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd
      have hdz : |∑ c : Fin 3, tsProtoCEOutGrad θ 1 c * (θ 1).W c j| ≤ 5161 / 2048 := by
        rw [Fin.sum_univ_three]
        have hsum_z : tsProtoCEOutGrad θ 1 0 * (θ 1).W 0 j + tsProtoCEOutGrad θ 1 1 * (θ 1).W 1 j + tsProtoCEOutGrad θ 1 2 * (θ 1).W 2 j = tsProtoSoftmax θ 0 1 * tsReadoutDiff θ 0 1 j + tsProtoSoftmax θ 2 1 * tsReadoutDiff θ 2 1 j := by
          have hsm := ts_protoSoftmax_sum_one θ 1
          have h11 : tsProtoCEOutGrad θ 1 1 = -(tsProtoSoftmax θ 0 1 + tsProtoSoftmax θ 2 1) := by dsimp [tsProtoCEOutGrad, tsProtoY]; norm_num; linarith
          dsimp [tsProtoCEOutGrad, tsProtoY, tsReadoutDiff] at h11 ⊢; rw [h11]; norm_num; ring
        rw [hsum_z]; have hp_s := (ts_protoSoftmax_pos_lt_one θ 0 1).1.le; have hp_s2 := (ts_protoSoftmax_pos_lt_one θ 2 1).1.le
        have hd21 : |tsReadoutDiff θ 2 1 j| ≤ 5161 / 2048 := by dsimp [tsReadoutDiff] at hd ⊢; rw [abs_le]; constructor <;> linarith [hd.2.2.1, hd.2.2.2]
        exact (abs_add_le _ _).trans (by
          rw [abs_mul, abs_mul, abs_of_nonneg hp_s, abs_of_nonneg hp_s2]; have ha1 := mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith [hd.1.1], hd.1.2⟩) hp_s
          have ha2 := mul_le_mul_of_nonneg_left hd21 hp_s2; linarith [ts_protoSoftmax_sum_one θ 1, (ts_protoSoftmax_pos_lt_one θ 1 1).1])
      rw [abs_mul, abs_mul, abs_of_nonneg ((hs.hs01_1 j hj).1.trans' (by norm_num)), abs_of_nonneg ((hs.hs01_0 j hj).1.trans' (by norm_num))]
      exact mul_le_mul (mul_le_mul hdz (hs.hs01_1 j hj).2 ((hs.hs01_1 j hj).1.trans' (by norm_num)) (by norm_num)) (hs.hs01_0 j hj).2 ((hs.hs01_0 j hj).1.trans' (by norm_num)) (by positivity))
    (hds23_cap 1) hr1 (by split_ifs <;> norm_num) (fun j hj => abs_le.mpr ⟨(hs.hh01_1 j hj).1.trans' (by norm_num), (hs.hh01_1 j hj).2⟩) (by norm_num)
    (fun j hj => abs_le.mpr ⟨(hs.hh23_1 j hj).1.trans' (by norm_num), (hs.hh23_1 j hj).2⟩) (by norm_num) hb1
  have h2 := hpt ⟨1022, by decide⟩ 2 ((ts_proto_2_iff _).mpr rfl) (K_x := 9 / 16) (ds01_cap := (24423 / 10000 : ℝ) * (4859687 / 5000000))
    (ds23_cap := (3039 / 10000 : ℝ) * (2390349 / 2500000)) (r_cap := if neg = 2 then (1950103 / 1000000 : ℝ) else 950117 / 1000000)
    (h01_q := 2378523 / 2500000) (h23_q := 2013553 / 5000000) (B := b2) (by dsimp [tsProtoX]; norm_num) (by norm_num)
    (fun j hj => by
      have hj01 : j = 0 ∨ j = 1 := by fin_cases j <;> first | exact Or.inl rfl | exact Or.inr rfl | exact absurd hj (by decide)
      have hcap_2 : |(∑ c : Fin 3, tsProtoCEOutGrad θ 2 c * (θ 1).W c j) * tsProtoS0 θ j 2| ≤ 24423 / 10000 := by
        rcases hj01 with rfl | rfl
        · have hc := ts_box_sampleGrad_coord_le hb hs hp ⟨1022, by decide⟩ 8; rw [ts_sampleCEGrad_eq, (ts_proto_2_iff _).mpr rfl] at hc; exact hc
        · have hc := ts_box_sampleGrad_coord_le hb hs hp ⟨1022, by decide⟩ 9; rw [ts_sampleCEGrad_eq, (ts_proto_2_iff _).mpr rfl] at hc; exact hc
      rw [abs_mul, abs_of_nonneg ((hs.hs01_0 j hj).1.trans' (by norm_num))]; exact mul_le_mul hcap_2 (hs.hs01_0 j hj).2 ((hs.hs01_0 j hj).1.trans' (by norm_num)) (by norm_num))
    (hds23_cap 2) hr2 (by split_ifs <;> norm_num) (fun j hj => abs_le.mpr ⟨(hs.hh01_2 j hj).1.trans' (by norm_num), (hs.hh01_2 j hj).2.trans (by norm_num)⟩) (by norm_num)
    (fun j hj => abs_le.mpr ⟨(hs.hh23_2 j hj).1.trans' (by norm_num), (hs.hh23_2 j hj).2.trans (by norm_num)⟩) (by norm_num) hb2
  have h3 := hpt ⟨1023, by decide⟩ 3 ((ts_proto_3_iff _).mpr rfl) (K_x := 10497 / 4096) (ds01_cap := (p0_ub * (10323 / 4096) + (310463 / 1000000) * (131 / 512)) * (4859687 / 5000000) ^ 2)
    (ds23_cap := (3039 / 10000 : ℝ) * (2390349 / 2500000)) (r_cap := r_sec3)
    (h01_q := 9931243 / 10000000) (h23_q := 611329 / 1250000) (B := b3) (by dsimp [tsProtoX]; norm_num) (by norm_num)
    (fun j hj => by
      have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; have hp1 := hp.hp0.2.1.2; have hp0_s := (ts_protoSoftmax_pos_lt_one θ 0 0).1.le; have hp1_s := (ts_protoSoftmax_pos_lt_one θ 1 0).1.le
      have hdz : |∑ c : Fin 3, tsProtoCEOutGrad θ 3 c * (θ 1).W c j| ≤ p0_ub * (10323 / 4096) + (310463 / 1000000) * (131 / 512) := by
        rw [Fin.sum_univ_three]
        have hsum_z : tsProtoCEOutGrad θ 3 0 * (θ 1).W 0 j + tsProtoCEOutGrad θ 3 1 * (θ 1).W 1 j + tsProtoCEOutGrad θ 3 2 * (θ 1).W 2 j = tsProtoSoftmax θ 0 0 * tsReadoutDiff θ 0 2 j + tsProtoSoftmax θ 1 0 * tsReadoutDiff θ 1 2 j := by
          have hsm := ts_protoSoftmax_sum_one θ 0
          have h32 : tsProtoCEOutGrad θ 3 2 = -(tsProtoSoftmax θ 0 0 + tsProtoSoftmax θ 1 0) := by
            dsimp [tsProtoCEOutGrad, tsProtoY]; rw [hp.hp3 2]; norm_num; linarith
          dsimp [tsProtoCEOutGrad, tsProtoY, tsReadoutDiff] at h32 ⊢; rw [h32, hp.hp3 0, hp.hp3 1]; norm_num; ring
        rw [hsum_z]; have hd02_a : |tsReadoutDiff θ 0 2 j| ≤ 10323 / 4096 := abs_le.mpr ⟨by linarith [hd.2.1.1], hd.2.1.2⟩; have hd12_a : |tsReadoutDiff θ 1 2 j| ≤ 131 / 512 := abs_le.mpr ⟨by linarith [hd.2.2.1], hd.2.2.2⟩
        exact (abs_add_le _ _).trans (by
          rw [abs_mul, abs_mul, abs_of_nonneg hp0_s, abs_of_nonneg hp1_s]; exact add_le_add (mul_le_mul hp0_ub hd02_a (abs_nonneg _) hp0_nn) (mul_le_mul hp1 hd12_a (abs_nonneg _) (by norm_num)))
      rw [show tsProtoS0 θ j 3 = tsProtoS0 θ j 0 from rfl, abs_mul, abs_mul, abs_of_nonneg ((hs.hs01_0 j hj).1.trans' (by norm_num)), mul_assoc, ← sq]
      exact mul_le_mul hdz (pow_le_pow_left₀ ((hs.hs01_0 j hj).1.trans' (by norm_num)) (hs.hs01_0 j hj).2 2) (sq_nonneg _) (by positivity))
    (hds23_cap 3) hr3 hr3_nn (fun j hj => abs_le.mpr ⟨(hs.hh01_0 j hj).1.trans' (by norm_num), (hs.hh01_0 j hj).2⟩) (by norm_num)
    (fun j hj => abs_le.mpr ⟨(hs.hh23_0 j hj).1.trans' (by norm_num), (hs.hh23_0 j hj).2⟩) (by norm_num) hb3
  linarith
lemma ts_corr_margin_drift_lb (s : Fin 2) {θ : VanillaParams tsSetting.model} (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40) : (if s.val = 0 then (22563 / 5000 : ℝ) else 5651 / 1250) ≤
      inner ℝ (corridorStageMarginGrad tsArch s θ) (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)) := by
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have hpool_eq : -vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ) = (1024 : ℝ)⁻¹ • ∑ u : Fin 1024, -vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) := by
    dsimp [vanillaEuclidPoolCEGrad]; rw [hrt, ← smul_neg, ← Finset.sum_neg_distrib]
  have hpool_norm : ‖-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)‖ ≤ 6251573 / 1000000 := by
    rw [hpool_eq, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (1024 : ℝ)⁻¹)]; have hns : ‖∑ u : Fin 1024, -vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)‖ ≤ ∑ _u : Fin 1024, (6251573 / 1000000 : ℝ) :=
      (ts_ps_sum_norm_le _ Finset.univ).trans (Finset.sum_le_sum fun u _ => by rw [norm_neg]; exact ts_box_sampleGrad_norm_le hb hs hp u)
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hns; linarith [mul_le_mul_of_nonneg_left hns (by norm_num : (0 : ℝ) ≤ (1024 : ℝ)⁻¹)]
  have hclean_sum : ∀ {neg : Fin 3} {a1 a2 M : ℝ}, (M ≤ a1 * tsProtoSoftmax θ 1 0 + a2 * tsProtoSoftmax θ 2 0) →
      (a1 ≤ inner ℝ (tsProtoMarginGrad θ 0 neg 0) (tsProtoMarginGrad θ 0 1 0)) → (a2 ≤ inner ℝ (tsProtoMarginGrad θ 0 neg 0) (tsProtoMarginGrad θ 0 2 0)) →
      ∀ u ∈ tsCleanPool, M ≤ inner ℝ (tsProtoMarginGrad θ 0 neg 0) (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) := by
    intro neg a1 a2 M hM ha1 ha2 u hu
    rw [ts_ps_neg_sampleCEGrad_p0 θ (Finset.mem_filter.mp hu).2, inner_add_right, real_inner_smul_right, real_inner_smul_right]
    linarith [mul_le_mul_of_nonneg_left ha1 (ts_protoSoftmax_pos_lt_one θ 1 0).1.le, mul_le_mul_of_nonneg_left ha2 (ts_protoSoftmax_pos_lt_one θ 2 0).1.le]
  have hsplit_u : ∀ f : Fin 1024 → ℝ, ∑ u : Fin 1024, f u = (∑ u ∈ tsCleanPool, f u) + f ⟨1021, by decide⟩ + f ⟨1022, by decide⟩ + f ⟨1023, by decide⟩ := fun f => by
    rw [← Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin 1024)) (fun u => tsProto u = 0)]; change (∑ u ∈ tsCleanPool, f u) + (∑ u ∈ tsNoisySupport, f u) = _
    rw [ts_noisySupport_eq, Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_singleton]; ring
  have hinner_lb := ts_ps_pmg_inner_lb s hcorr hm
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte]
    have hp0_bd := ts_ps_p0_bounds 0 hcorr hm (a1 := 1416615 / 100000) (a2 := 1532632 / 100000) (by simp only [Fin.val_zero, ↓reduceIte]; norm_num) (by simp only [Fin.val_zero, ↓reduceIte]; norm_num); simp only [Fin.val_zero, ↓reduceIte] at hp0_bd
    have hcl := Finset.sum_le_sum (hclean_sum (neg := 2) (by simpa only [mul_comm] using hp0_bd.1) (hinner_lb.1 rfl).1 (hinner_lb.1 rfl).2); rw [Finset.sum_const, ts_cleanPool_counts.1, nsmul_eq_mul] at hcl
    let p0_cap0 : ℝ := (1 + (341077207 / 20000000 : ℝ)⁻¹ + (265118697 / 100000000 : ℝ)⁻¹)⁻¹
    have hns := ts_ps_noisy_drift_bd hb hs hp (neg := 2) (d01_hi := 10323 / 4096) (d23_hi := 1275 / 4096) (h01_hi := 373797 / 1000000) (p0_ub := p0_cap0) (r_sec3 := 2 * p0_cap0 + 310463 / 1000000)
      (b1 := 3349 / 100) (b2 := 1095 / 100) (b3 := 2664 / 100)
      (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; rw [abs_le]; exact ⟨by linarith [hd.2.1.1], hd.2.1.2⟩) (by norm_num)
      (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hd; rw [abs_le]; exact ⟨by linarith [hd.2.1.1], hd.2.1.2⟩) (by norm_num)
      (fun j hj => abs_le.mpr ⟨by linarith [(ts_sat_h01_s01_bounds 0 hcorr hm j hj).1], by simpa using (ts_sat_h01_s01_bounds 0 hcorr hm j hj).2.1⟩) (by norm_num)
      hp0_bd.2 (by dsimp [p0_cap0]; norm_num)
      (by simp only [↓reduceIte]; dsimp [tsProtoCEOutGrad, tsProtoY]; rw [abs_le]; constructor <;> linarith [hp.hp1.1.1, hp.hp1.1.2, hp.hp1.2.2.1, hp.hp1.2.2.2])
      (by simp only [↓reduceIte]; dsimp [tsProtoCEOutGrad, tsProtoY]; rw [abs_le]; constructor <;> linarith [hp.hp2.1.1, hp.hp2.1.2, hp.hp2.2.2.1, hp.hp2.2.2.2])
      (by dsimp [tsProtoCEOutGrad, tsProtoY, p0_cap0]; rw [hp.hp3 0, hp.hp3 2]; have hsm := ts_protoSoftmax_sum_one θ 0; rw [abs_le]; constructor <;> linarith [hp0_bd.2, hp.hp0.2.1.2, (ts_protoSoftmax_pos_lt_one θ 0 0).1, (ts_protoSoftmax_pos_lt_one θ 1 0).1, (ts_protoSoftmax_pos_lt_one θ 2 0).1])
      (by dsimp [p0_cap0]; norm_num) (by norm_num) (by norm_num) (by dsimp [p0_cap0]; norm_num)
    have hcoarse_in : -(((3 / 32 : ℝ) * (1 / 100) * (12501 / 10000) ^ 2) * (6251573 / 1000000)) ≤ inner ℝ (tsCoarseAvg θ) (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)) :=
      (abs_le.mp ((abs_real_inner_le_norm _ _).trans (mul_le_mul (ts_ps_coarseAvg_norm_le hcorr.2.1) hpool_norm (norm_nonneg _) (by positivity)))).1
    rw [ts_corridorStageMarginGrad_0_eq, show tsGradM0 θ = tsProtoMarginGrad θ 0 2 0 + tsCoarseAvg θ from rfl, inner_add_left]
    have hp_tot : (1024 : ℝ)⁻¹ * ((1021 : ℝ) * (((1416615 / 100000 : ℝ) * (341077207 / 20000000 : ℝ)⁻¹ + (1532632 / 100000 : ℝ) * (265118697 / 100000000 : ℝ)⁻¹) /
        (1 + (341077207 / 20000000 : ℝ)⁻¹ + (265118697 / 100000000 : ℝ)⁻¹)) - (3349 / 100 + 1095 / 100 + 2664 / 100)) ≤
        inner ℝ (tsProtoMarginGrad θ 0 2 0) (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)) := by
      rw [hpool_eq, real_inner_smul_right, inner_sum, hsplit_u]; linarith
    norm_num at hp_tot hcoarse_in ⊢; linarith
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte]
    have hp0_bd := ts_ps_p0_bounds 1 hcorr hm (a1 := 1531842 / 100000) (a2 := 1416169 / 100000) (by simp only [Fin.val_one, one_ne_zero, ↓reduceIte]; norm_num) (by simp only [Fin.val_one, one_ne_zero, ↓reduceIte]; norm_num)
    simp only [Fin.val_one, one_ne_zero, ↓reduceIte] at hp0_bd; have hcl := Finset.sum_le_sum (hclean_sum (neg := 1) (by simpa only [mul_comm] using hp0_bd.1) (hinner_lb.2 rfl).1 (hinner_lb.2 rfl).2)
    rw [Finset.sum_const, ts_cleanPool_counts.1, nsmul_eq_mul] at hcl; let p0_cap1 : ℝ := (1 + (265116741 / 100000000 : ℝ)⁻¹ + (853066407 / 50000000 : ℝ)⁻¹)⁻¹
    have hns := ts_ps_noisy_drift_bd hb hs hp (neg := 1) (d01_hi := 5161 / 2048) (d23_hi := 637 / 2048) (h01_hi := 186997 / 500000) (p0_ub := p0_cap1) (r_sec3 := p0_cap1 + 310463 / 1000000) (b1 := 3571 / 100) (b2 := 884 / 100) (b3 := 2509 / 100)
      (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [hj, ↓reduceIte] at hd; rw [abs_le]; exact ⟨by linarith [hd.1.1], hd.1.2⟩) (by norm_num)
      (fun j hj => by have hd := ts_box_readoutDiff hb j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hd; rw [abs_le]; exact ⟨by linarith [hd.1.1], hd.1.2⟩) (by norm_num)
      (fun j hj => abs_le.mpr ⟨by linarith [(ts_sat_h01_s01_bounds 1 hcorr hm j hj).1], by simpa using (ts_sat_h01_s01_bounds 1 hcorr hm j hj).2.1⟩) (by norm_num)
      hp0_bd.2 (by dsimp [p0_cap1]; norm_num)
      (by simp only [show (1 : Fin 3) ≠ 2 by decide, ↓reduceIte]; dsimp [tsProtoCEOutGrad, tsProtoY]; rw [abs_le]; constructor <;> linarith [hp.hp1.1.1, hp.hp1.1.2, hp.hp1.2.1.1, hp.hp1.2.1.2])
      (by simp only [show (1 : Fin 3) ≠ 2 by decide, ↓reduceIte]; dsimp [tsProtoCEOutGrad, tsProtoY]; rw [abs_le]; constructor <;> linarith [hp.hp2.1.1, hp.hp2.1.2, hp.hp2.2.1.1, hp.hp2.2.1.2])
      (by dsimp [tsProtoCEOutGrad, tsProtoY, p0_cap1]; rw [hp.hp3 0, hp.hp3 1]; rw [abs_le]; constructor <;> linarith [hp0_bd.2, hp.hp0.2.1.2, (ts_protoSoftmax_pos_lt_one θ 0 0).1, (ts_protoSoftmax_pos_lt_one θ 1 0).1])
      (by dsimp [p0_cap1]; norm_num) (by norm_num) (by norm_num) (by dsimp [p0_cap1]; norm_num)
    rw [ts_corridorStageMarginGrad_1_eq]; change _ ≤ inner ℝ (tsProtoMarginGrad θ 0 1 0) _; have hp_tot : (1024 : ℝ)⁻¹ * ((1021 : ℝ) * (((1531842 / 100000 : ℝ) * (265116741 / 100000000 : ℝ)⁻¹ + (1416169 / 100000 : ℝ) * (853066407 / 50000000 : ℝ)⁻¹) /
        (1 + (265116741 / 100000000 : ℝ)⁻¹ + (853066407 / 50000000 : ℝ)⁻¹)) - (3571 / 100 + 884 / 100 + 2509 / 100)) ≤
        inner ℝ (tsProtoMarginGrad θ 0 1 0) (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)) := by
      rw [hpool_eq, real_inner_smul_right, inner_sum, hsplit_u]; linarith
    norm_num at hp_tot ⊢; linarith
lemma ts_hcoh_sig (s : Fin 2) (θ : VanillaParams tsSetting.model) (hcorr : tsArch.StageCorridor s θ) (_hs_pos : 0 < tsArch.s_pos_of s θ) (hm : tsArch.stageMarginObs s θ < tsArch.γ₀) :
    (if s.val = 0 then (5639 / 2500 : ℝ) else 22603 / 10000) ≤ inner ℝ (tsUDir s θ) (vecMean (uniformPoolProb 1024) (tsArch.g_pool_of s θ)) := by
  erw [ts_ps_vecMean_g_pool_eq]; have hgn := ts_sat_marginGrad_norm_le s hcorr hm; have hlb := ts_corr_margin_drift_lb s hcorr hm
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte] at hgn hlb ⊢
    rw [ts_corridorStageMarginGrad_0_eq] at hgn hlb
    have hu : tsUDir 0 θ = (5000 / 29469 : ℝ) • tsParamToFeat (tsGradM0 θ) := by
      dsimp [tsUDir]; rw [ts_corridorStageMarginGrad_0_eq]
      split_ifs with h
      · norm_num
      · exact False.elim (h (by rw [tsParamToFeat_norm]; exact hgn))
    rw [hu, real_inner_smul_left, real_inner_smul_right, tsParamToFeat_inner]; linarith
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte] at hgn hlb ⊢
    rw [ts_corridorStageMarginGrad_1_eq] at hgn hlb
    have hu : tsUDir 1 θ = (5000 / 29461 : ℝ) • tsParamToFeat (tsGradM1 θ) := by
      dsimp [tsUDir]; rw [ts_corridorStageMarginGrad_1_eq]
      split_ifs with h
      · norm_num
      · exact False.elim (h (by rw [tsParamToFeat_norm]; exact hgn))
    rw [hu, real_inner_smul_left, real_inner_smul_right, tsParamToFeat_inner]; linarith
end
end
end Paper.CoherentFitting
