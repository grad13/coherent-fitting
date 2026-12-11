module

public import Paper.Witnesses.TwoStageTanh.Validate.Corridor.CorridorAnalyticBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Corridor.SupremumBounds — Tight Corridor Supremum Bounds

Proves the 5 locked corridor supremum bounds for `tsArch`:
`ts_G_corridor_sup_le`, `ts_kappa_pre_sup_le`, `ts_kappa_hit_sup_le`,
`ts_L_noisy_sup_le`, and `ts_G_Delta_sup_0_le`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: `G_corridor_sup` & Split-Pair Gradient Bound `G_Δ_sup 0` -/

private lemma tsSup_avg_param_norm_le
    (f : Fin 1024 → VanillaParamSpace tsSetting.model) (B : Fin 512 → Fin 1024) {C : ℝ} (hf : ∀ u, ‖f u‖ ≤ C) :
    ‖(512 : ℝ)⁻¹ • ∑ m : Fin 512, f (B m)‖ ≤ C := by
  have hsum : ∀ s : Finset (Fin 512), ‖∑ m ∈ s, f (B m)‖ ≤ ∑ m ∈ s, ‖f (B m)‖ := fun s =>
    Finset.induction_on s (by simp) fun a s hns ih => by
      rw [Finset.sum_insert hns, Finset.sum_insert hns]
      exact (norm_add_le _ _).trans (add_le_add le_rfl ih)
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (512 : ℝ)⁻¹)]
  calc (512 : ℝ)⁻¹ * ‖∑ m : Fin 512, f (B m)‖
      ≤ (512 : ℝ)⁻¹ * ∑ m : Fin 512, ‖f (B m)‖ := mul_le_mul_of_nonneg_left (hsum Finset.univ) (by norm_num)
    _ ≤ (512 : ℝ)⁻¹ * ∑ _m : Fin 512, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
    _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

lemma ts_G_corridor_sup_le : tsArch.G_corridor_sup ≤ 6251573 / 1000000 :=
  tsArch.G_corridor_sup_le (by norm_num) fun θ B hcorr => by
    let B' : Fin 512 → Fin 1024 := B
    have hb := ts_boxBounds_of_inBoxCone (hcorr 0).2.2
    have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
    change ‖vanillaEuclidMiniBatchCEGrad tsSetting B' (vanillaParamsToEuclid θ)‖ ≤ _
    rw [ts_euclidMiniBatchCEGrad_eq_avg]
    exact tsSup_avg_param_norm_le (fun u => vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) B'
      (fun u => ts_box_sampleGrad_norm_le hb hs hp u)

private def tsMulLo (x₀ x₁ y₀ y₁ : ℝ) : ℝ := min (min (x₀ * y₀) (x₀ * y₁)) (min (x₁ * y₀) (x₁ * y₁))
private def tsMulHi (x₀ x₁ y₀ y₁ : ℝ) : ℝ := max (max (x₀ * y₀) (x₀ * y₁)) (max (x₁ * y₀) (x₁ * y₁))

private lemma tsSup_mul_const_iv {a y y₀ y₁ lo hi : ℝ} (hy : y₀ ≤ y ∧ y ≤ y₁)
    (h0 : lo ≤ a * y₀ ∧ a * y₀ ≤ hi) (h1 : lo ≤ a * y₁ ∧ a * y₁ ≤ hi) : lo ≤ a * y ∧ a * y ≤ hi := by
  by_cases ha : 0 ≤ a
  · exact ⟨h0.1.trans (mul_le_mul_of_nonneg_left hy.1 ha), (mul_le_mul_of_nonneg_left hy.2 ha).trans h1.2⟩
  · have ha' : a ≤ 0 := le_of_not_ge ha
    exact ⟨h1.1.trans (mul_le_mul_of_nonpos_left hy.2 ha'), (mul_le_mul_of_nonpos_left hy.1 ha').trans h0.2⟩

private lemma tsSup_mul_iv {x y x₀ x₁ y₀ y₁ : ℝ} (hx : x₀ ≤ x ∧ x ≤ x₁) (hy : y₀ ≤ y ∧ y ≤ y₁) :
    tsMulLo x₀ x₁ y₀ y₁ ≤ x * y ∧ x * y ≤ tsMulHi x₀ x₁ y₀ y₁ := by
  dsimp [tsMulLo, tsMulHi]
  refine tsSup_mul_const_iv hy ?_ ?_
  · rw [mul_comm x y₀]
    exact tsSup_mul_const_iv hx
      ⟨by rw [mul_comm y₀ x₀]; exact (min_le_left _ _).trans (min_le_left _ _),
       by rw [mul_comm y₀ x₀]; exact (le_max_left _ _).trans (le_max_left _ _)⟩
      ⟨by rw [mul_comm y₀ x₁]; exact (min_le_right _ _).trans (min_le_left _ _),
       by rw [mul_comm y₀ x₁]; exact (le_max_left _ _).trans (le_max_right _ _)⟩
  · rw [mul_comm x y₁]
    exact tsSup_mul_const_iv hx
      ⟨by rw [mul_comm y₁ x₀]; exact (min_le_left _ _).trans (min_le_right _ _),
       by rw [mul_comm y₁ x₀]; exact (le_max_right _ _).trans (le_max_left _ _)⟩
      ⟨by rw [mul_comm y₁ x₁]; exact (min_le_right _ _).trans (min_le_right _ _),
       by rw [mul_comm y₁ x₁]; exact (le_max_right _ _).trans (le_max_right _ _)⟩

private def tsDs01DzMax (r0l r0h r1l r1h r2l r2h : ℝ) : ℝ :=
  max (|tsMulLo r0l r0h (1781 / 1024) (4403 / 2048) + tsMulLo r1l r1h (-379 / 1024) (-469 / 4096) +
        tsMulLo r2l r2h (-1517 / 4096) (-235 / 2048)|)
      (|tsMulHi r0l r0h (1781 / 1024) (4403 / 2048) + tsMulHi r1l r1h (-379 / 1024) (-469 / 4096) +
        tsMulHi r2l r2h (-1517 / 4096) (-235 / 2048)|)

private lemma tsSup_ds01_le {θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ) (p j : Fin 4) (hj : j.val < 2) :
    |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤ 244227 / 100000 := by
  have hr := ts_box_ceOutGrad hp
  have hdz : ∀ {r0l r0h r1l r1h r2l r2h sl sh : ℝ},
      (r0l ≤ tsProtoCEOutGrad θ p 0 ∧ tsProtoCEOutGrad θ p 0 ≤ r0h) →
      (r1l ≤ tsProtoCEOutGrad θ p 1 ∧ tsProtoCEOutGrad θ p 1 ≤ r1h) →
      (r2l ≤ tsProtoCEOutGrad θ p 2 ∧ tsProtoCEOutGrad θ p 2 ≤ r2h) →
      (sl ≤ tsProtoS0 θ j p ∧ tsProtoS0 θ j p ≤ sh) → 0 ≤ sl →
      sh * tsDs01DzMax r0l r0h r1l r1h r2l r2h ≤ 244227 / 100000 →
      |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤ 244227 / 100000 := by
    intro r0l r0h r1l r1h r2l r2h sl sh h0 h1 h2 hsj hsl hcap
    have m0 := tsSup_mul_iv h0 (hb.hW1_0_01 j hj); have m1 := tsSup_mul_iv h1 (hb.hW1_1_01 j hj)
    have m2 := tsSup_mul_iv h2 (hb.hW1_2_01 j hj); have hs_nn : 0 ≤ tsProtoS0 θ j p := hsl.trans hsj.1
    set L := tsMulLo r0l r0h (1781 / 1024) (4403 / 2048) + tsMulLo r1l r1h (-379 / 1024) (-469 / 4096) +
      tsMulLo r2l r2h (-1517 / 4096) (-235 / 2048)
    set U := tsMulHi r0l r0h (1781 / 1024) (4403 / 2048) + tsMulHi r1l r1h (-379 / 1024) (-469 / 4096) +
      tsMulHi r2l r2h (-1517 / 4096) (-235 / 2048)
    have hL : L ≤ ∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j := by
      dsimp [L]; rw [Fin.sum_univ_three]; linarith [m0.1, m1.1, m2.1]
    have hU : ∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j ≤ U := by
      dsimp [U]; rw [Fin.sum_univ_three]; linarith [m0.2, m1.2, m2.2]
    have hdz_abs : |∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j| ≤ tsDs01DzMax r0l r0h r1l r1h r2l r2h := by
      rw [abs_le]; dsimp [tsDs01DzMax]
      exact ⟨(neg_le_neg (le_max_left |L| |U|)).trans ((neg_abs_le L).trans hL),
        hU.trans ((le_abs_self U).trans (le_max_right |L| |U|))⟩
    rw [abs_mul, abs_of_nonneg hs_nn]
    exact (mul_le_mul hdz_abs hsj.2 hs_nn (le_max_of_le_left (abs_nonneg _))).trans (by rw [mul_comm]; exact hcap)
  rcases witness_fin4_cases p with rfl | rfl | rfl | rfl
  · exact hdz hr.1.1 hr.1.2.1 hr.1.2.2 (hs.hs01_0 j hj) (by norm_num) (by norm_num [tsDs01DzMax, tsMulLo, tsMulHi])
  · exact hdz hr.2.1.1 hr.2.1.2.1 hr.2.1.2.2 (hs.hs01_1 j hj) (by norm_num) (by norm_num [tsDs01DzMax, tsMulLo, tsMulHi])
  · exact hdz hr.2.2.1.1 hr.2.2.1.2.1 hr.2.2.1.2.2 (hs.hs01_2 j hj) (by norm_num) (by norm_num [tsDs01DzMax, tsMulLo, tsMulHi])
  · exact hdz hr.2.2.2.1 hr.2.2.2.2.1 hr.2.2.2.2.2 (hs.hs01_0 j hj) (by norm_num) (by norm_num [tsDs01DzMax, tsMulLo, tsMulHi])

private lemma tsSup_avg_unit_norm_le
    (f : Fin 1024 → VanillaInputEuclid tsSetting) (B : Fin 512 → Fin 1024) {C : ℝ} (hf : ∀ u, ‖f u‖ ≤ C) :
    ‖(512 : ℝ)⁻¹ • ∑ m : Fin 512, f (B m)‖ ≤ C := by
  have hsum : ∀ s : Finset (Fin 512), ‖∑ m ∈ s, f (B m)‖ ≤ ∑ m ∈ s, ‖f (B m)‖ := fun s =>
    Finset.induction_on s (by simp) fun a s hns ih => by
      rw [Finset.sum_insert hns, Finset.sum_insert hns]
      exact (norm_add_le _ _).trans (add_le_add le_rfl ih)
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (512 : ℝ)⁻¹)]
  calc (512 : ℝ)⁻¹ * ‖∑ m : Fin 512, f (B m)‖
      ≤ (512 : ℝ)⁻¹ * ∑ m : Fin 512, ‖f (B m)‖ := mul_le_mul_of_nonneg_left (hsum Finset.univ) (by norm_num)
    _ ≤ (512 : ℝ)⁻¹ * ∑ _m : Fin 512, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
    _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

private lemma tsSup_unitGrad01_norm_le {θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ)
    (B : Fin 512 → Fin 1024) (j : Fin 4) (hj : j.val < 2) :
    ‖vanillaFirstLayerUnitGrad tsSetting j B θ‖ ≤ 30531 / 10000 := by
  let f : Fin 1024 → VanillaInputEuclid tsSetting :=
    fun u => WithLp.toLp 2 (fun c : Fin 2 => (vanillaSampleCEGrad tsSetting u θ 0).W j c)
  have havg : vanillaFirstLayerUnitGrad tsSetting j B θ = (512 : ℝ)⁻¹ • ∑ m : Fin 512, f (B m) := by
    ext c; simp only [f, vanillaFirstLayerUnitGrad, vanillaMiniBatchCEGrad, PiLp.smul_apply,
      euclid_sum_apply, smul_eq_mul]; rfl
  rw [havg]; refine tsSup_avg_unit_norm_le f B fun u => ?_
  rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 30531 / 10000), witnessEuclid_norm_sq]; erw [Fin.sum_univ_two]
  have hc : ∀ c : Fin 2, (vanillaSampleCEGrad tsSetting u θ 0).W j c =
      (∑ q : Fin 3, tsProtoCEOutGrad θ (tsProto u) q * (θ 1).W q j) *
        tsProtoS0 θ j (tsProto u) * tsProtoX (tsProto u) c := fun c => by
    rw [show (vanillaSampleCEGrad tsSetting u θ 0).W j c =
        vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) ⟨0, Sum.inl (j, c)⟩ from rfl, ts_sampleCEGrad_eq]
    rcases witness_fin4_cases j with rfl | rfl | rfl | rfl <;>
      first | omega | (rcases witness_fin2_cases c with rfl | rfl <;> rfl)
  change (f u 0) ^ 2 + (f u 1) ^ 2 ≤ _; dsimp [f]
  rw [hc 0, hc 1, mul_pow, mul_pow]
  have hds_sq : ((∑ q : Fin 3, tsProtoCEOutGrad θ (tsProto u) q * (θ 1).W q j) *
      tsProtoS0 θ j (tsProto u)) ^ 2 ≤ (244227 / 100000 : ℝ) ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (tsSup_ds01_le hb hs hp (tsProto u) j hj) 2
  have hx_sq : (tsProtoX (tsProto u) 0) ^ 2 + (tsProtoX (tsProto u) 1) ^ 2 ≤ 6401 / 4096 := by
    dsimp [tsProtoX]; split_ifs <;> norm_num
  calc _ = ((∑ q : Fin 3, tsProtoCEOutGrad θ (tsProto u) q * (θ 1).W q j) *
            tsProtoS0 θ j (tsProto u)) ^ 2 * ((tsProtoX (tsProto u) 0) ^ 2 + (tsProtoX (tsProto u) 1) ^ 2) := by ring
    _ ≤ (244227 / 100000 : ℝ) ^ 2 * (6401 / 4096) :=
        mul_le_mul hds_sq hx_sq (add_nonneg (sq_nonneg _) (sq_nonneg _)) (by positivity)
    _ ≤ (30531 / 10000 : ℝ) ^ 2 := by norm_num

private lemma tsSup_g_Delta_0_norm_le {θ : VanillaParams tsSetting.model}
    (hcone : tsInBoxCone θ) (B : Fin 512 → Fin 1024) :
    ‖tsArch.g_Δw_of 0 θ B‖ ≤ 30531 / 10000 := by
  have hb := ts_boxBounds_of_inBoxCone hcone; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  dsimp [VanillaStageArchitecture.g_Δw_of, tsArch]
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
  have h0 := tsSup_unitGrad01_norm_le hb hs hp B 0 (by decide)
  have h1 := tsSup_unitGrad01_norm_le hb hs hp B 1 (by decide)
  linarith [norm_sub_le (vanillaFirstLayerUnitGrad tsSetting 0 B θ) (vanillaFirstLayerUnitGrad tsSetting 1 B θ)]

lemma ts_G_Delta_sup_0_le : tsArch.G_Δ_sup 0 ≤ 30531 / 10000 :=
  tsArch.G_Δ_sup_le 0 (by norm_num) fun _ B hcorr => tsSup_g_Delta_0_norm_le hcorr.2.2 B

/-! ## Section 2: `κ_pre_sup`, `κ_hit_sup` & `L_noisy_sup` -/

private lemma tsSup_sum_fin27 (f : Fin 27 → ℝ) :
    ∑ k : Fin 27, f k = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 +
      f 12 + f 13 + f 14 + f 15 + f 16 + f 17 + f 18 + f 19 + f 20 + f 21 + f 22 + f 23 + f 24 + f 25 + f 26 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.isValue]; norm_num; ring

private lemma tsSup_avg_inner_grad_le (v : VanillaParamSpace tsSetting.model)
    (θ : VanillaParams tsSetting.model) (B : Fin 512 → Fin 1024) {C : ℝ}
    (hsamp : ∀ u : Fin 1024, |inner ℝ v (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))| ≤ C) :
    |inner ℝ v (-vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))| ≤ C := by
  rw [inner_neg_right, abs_neg, ts_euclidMiniBatchCEGrad_eq_avg, real_inner_smul_right, inner_sum]
  exact ts_avg_abs_le (fun u => inner ℝ v (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))) B hsamp

private lemma tsSup_coupled_tanh_le {A B h : ℝ} (hA : 0 < A) :
    A * (1 - h ^ 2) + B * |h| ≤ A + B ^ 2 / (4 * A) := by
  have h1 : 0 ≤ A * (|h| - B / (2 * A)) ^ 2 := mul_nonneg hA.le (sq_nonneg _)
  have h2 : A * (|h| - B / (2 * A)) ^ 2 = A + B ^ 2 / (4 * A) - (A * (1 - h ^ 2) + B * |h|) := by
    rw [← sq_abs h]; field_simp [hA.ne']; ring
  linarith

private lemma tsSup_fin3_cases (c : Fin 3) : c = 0 ∨ c = 1 ∨ c = 2 := by
  have hc := c.isLt
  rcases (by omega : c.val = 0 ∨ c.val = 1 ∨ c.val = 2) with h | h | h
  · exact Or.inl (Fin.ext h)
  · exact Or.inr (Or.inl (Fin.ext h))
  · exact Or.inr (Or.inr (Fin.ext h))

private lemma tsSup_marginGrad_inner_combo_eq
    (θt θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (p0 q : Fin 4) (r : Fin 3 → ℝ) :
    inner ℝ (tsProtoMarginGrad θt cp cn p0) (tsProtoComboGrad θ q r) =
      (1 + tsProtoX p0 0 * tsProtoX q 0 + tsProtoX p0 1 * tsProtoX q 1) *
        ∑ j : Fin 4, tsReadoutDiff θt cp cn j * tsProtoS0 θt j p0 *
          ((∑ c : Fin 3, r c * (θ 1).W c j) * tsProtoS0 θ j q) +
      (r cp - r cn) * (1 + ∑ j : Fin 4, tsProtoH0 θt j p0 * tsProtoH0 θ j q) := by
  have hpt : ∀ (v : VanillaParamSpace tsSetting.model) (k : Fin 27), (tsParamToFeat v).ofLp k = v (tsConeIdx k) := fun _ _ => rfl
  rw [← tsParamToFeat_inner, PiLp.inner_apply, tsSup_sum_fin27]
  simp only [RCLike.inner_apply, conj_trivial, hpt]
  dsimp [tsConeIdx, tsProtoMarginGrad, tsProtoComboGrad, tsReadoutDiff]
  rw [Fin.sum_univ_four, Fin.sum_univ_four]
  rcases tsSup_fin3_cases cp with rfl | rfl | rfl <;> rcases tsSup_fin3_cases cn with rfl | rfl | rfl <;>
    simp only [Fin.isValue, Fin.sum_univ_three] <;> norm_num <;> ring

private lemma tsSup_coarseGradProto_inner_combo_eq
    (θt θ : VanillaParams tsSetting.model) (p q : Fin 4) (r : Fin 3 → ℝ) :
    inner ℝ (tsCoarseGradProto θt p) (tsProtoComboGrad θ q r) =
      tsCoarseGradScalar θt p *
        ((∑ c : Fin 3, r c * (θ 1).W c 0) * tsProtoS0 θ 0 q -
         (∑ c : Fin 3, r c * (θ 1).W c 1) * tsProtoS0 θ 1 q) *
        (tsProtoX p 0 * tsProtoX q 0 + tsProtoX p 1 * tsProtoX q 1) := by
  have hpt : ∀ (v : VanillaParamSpace tsSetting.model) (k : Fin 27), (tsParamToFeat v).ofLp k = v (tsConeIdx k) := fun _ _ => rfl
  rw [← tsParamToFeat_inner, PiLp.inner_apply, tsSup_sum_fin27]
  simp only [RCLike.inner_apply, conj_trivial, hpt]
  dsimp [tsConeIdx, tsCoarseGradProto, tsProtoComboGrad]
  norm_num; ring

private lemma tsSup_ds23_cap {θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ)
    (u : Fin 1024) (j : Fin 4) (hj : 2 ≤ j.val) :
    |(∑ c : Fin 3, tsProtoCEOutGrad θ (tsProto u) c * (θ 1).W c j) *
        tsProtoS0 θ j (tsProto u)| ≤ 3039 / 10000 := by
  rcases witness_fin4_cases j with rfl | rfl | rfl | rfl
  · exact absurd hj (by decide)
  · exact absurd hj (by decide)
  · have hc := ts_box_sampleGrad_coord_le hb hs hp u 10
    rw [ts_sampleCEGrad_coord_eq] at hc; dsimp [tsConeGradCap] at hc; norm_num at hc; rw [abs_mul]; exact hc
  · have hc := ts_box_sampleGrad_coord_le hb hs hp u 11
    rw [ts_sampleCEGrad_coord_eq] at hc; dsimp [tsConeGradCap] at hc; norm_num at hc; rw [abs_mul]; exact hc

private lemma tsSup_marginGrad_sample_le {θt θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ)
    (cp cn : Fin 3) (p0 : Fin 4) {d01 d23 C : ℝ} (hd01_pos : 0 < d01) (hd23_nn : 0 ≤ d23)
    (hd01 : ∀ j : Fin 4, j.val < 2 → |tsReadoutDiff θt cp cn j| ≤ d01)
    (hd23 : ∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θt cp cn j| ≤ d23)
    (hC : 2 * ((10497 / 4096 : ℝ) * d01 * (244227 / 100000) +
        1 / ((10497 / 4096 : ℝ) * d01 * (244227 / 100000))) +
      2 * ((10497 / 4096 : ℝ) * d23 * (3039 / 10000) + 2) + 2 ≤ C)
    (u : Fin 1024) :
    |inner ℝ (tsProtoMarginGrad θt cp cn p0) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))| ≤ C := by
  rw [ts_sampleCEGrad_eq, tsSup_marginGrad_inner_combo_eq]
  set q := tsProto u; set r := tsProtoCEOutGrad θ q
  set ds : Fin 4 → ℝ := fun j => (∑ c : Fin 3, r c * (θ 1).W c j) * tsProtoS0 θ j q
  set xdot : ℝ := 1 + tsProtoX p0 0 * tsProtoX q 0 + tsProtoX p0 1 * tsProtoX q 1
  have hxdot : |xdot| ≤ 10497 / 4096 := by
    dsimp [xdot]
    rcases witness_fin4_cases p0 with hp0 | hp0 | hp0 | hp0 <;>
      rcases witness_fin4_cases q with hq | hq | hq | hq <;>
      simp only [hp0, hq, tsProtoX] <;> norm_num
  have hrc : |r cp - r cn| ≤ 2 := (abs_sub _ _).trans (by linarith [ts_ceOutGrad_abs_le_one θ q cp, ts_ceOutGrad_abs_le_one θ q cn])
  have h01 : ∀ j : Fin 4, j.val < 2 →
      |xdot * tsReadoutDiff θt cp cn j * ds j * (1 - tsProtoH0 θt j p0 ^ 2) +
        (r cp - r cn) * tsProtoH0 θ j q * tsProtoH0 θt j p0| ≤
      (10497 / 4096 : ℝ) * d01 * (244227 / 100000) + 1 / ((10497 / 4096 : ℝ) * d01 * (244227 / 100000)) := fun j hj => by
    set A : ℝ := (10497 / 4096 : ℝ) * d01 * (244227 / 100000); have hA : 0 < A := by positivity
    have hs_nn : 0 ≤ 1 - tsProtoH0 θt j p0 ^ 2 := (witness_tanh_deriv_range _).1.le
    have hp1 : |xdot * tsReadoutDiff θt cp cn j * ds j| ≤ A := by
      rw [abs_mul, abs_mul]; exact mul_le_mul (mul_le_mul hxdot (hd01 j hj) (abs_nonneg _) (by norm_num))
        (tsSup_ds01_le hb hs hp q j hj) (abs_nonneg _) (by positivity)
    have hp2 : |(r cp - r cn) * tsProtoH0 θ j q| ≤ 2 := by
      rw [abs_mul]; exact (mul_le_mul hrc (witness_tanh_abs_lt_one _).le (abs_nonneg _) (by norm_num)).trans (by norm_num)
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul _ (1 - _), abs_mul _ (tsProtoH0 θt j p0), abs_of_nonneg hs_nn]
    have hcp := tsSup_coupled_tanh_le (A := A) (B := 2) (h := tsProtoH0 θt j p0) hA
    rw [show (2 : ℝ) ^ 2 / (4 * A) = 1 / A by ring] at hcp
    linarith [mul_le_mul_of_nonneg_right hp1 hs_nn, mul_le_mul_of_nonneg_right hp2 (abs_nonneg (tsProtoH0 θt j p0))]
  have h23 : ∀ j : Fin 4, 2 ≤ j.val →
      |xdot * tsReadoutDiff θt cp cn j * tsProtoS0 θt j p0 * ds j +
        (r cp - r cn) * (tsProtoH0 θt j p0 * tsProtoH0 θ j q)| ≤ (10497 / 4096 : ℝ) * d23 * (3039 / 10000) + 2 := fun j hj => by
    have hs_rg := witness_tanh_deriv_range (tsProtoZ0 θt j p0)
    have hs_abs : |tsProtoS0 θt j p0| ≤ 1 := by
      change |1 - Real.tanh (tsProtoZ0 θt j p0) ^ 2| ≤ 1; rw [abs_of_nonneg hs_rg.1.le]; exact hs_rg.2
    have hxd : |xdot * tsReadoutDiff θt cp cn j| ≤ (10497 / 4096 : ℝ) * d23 := by
      rw [abs_mul]; exact mul_le_mul hxdot (hd23 j hj) (abs_nonneg _) (by norm_num)
    have hxds : |xdot * tsReadoutDiff θt cp cn j * tsProtoS0 θt j p0| ≤ (10497 / 4096 : ℝ) * d23 := by
      rw [abs_mul]; exact (mul_le_mul hxd hs_abs (abs_nonneg _) (by positivity)).trans_eq (mul_one _)
    have hp1 : |xdot * tsReadoutDiff θt cp cn j * tsProtoS0 θt j p0 * ds j| ≤ (10497 / 4096 : ℝ) * d23 * (3039 / 10000) := by
      rw [abs_mul]; exact mul_le_mul hxds (tsSup_ds23_cap hb hs hp u j hj) (abs_nonneg _) (by positivity)
    have hh_bd : |tsProtoH0 θt j p0 * tsProtoH0 θ j q| ≤ 1 := by
      rw [abs_mul]; exact (mul_le_mul (witness_tanh_abs_lt_one _).le (witness_tanh_abs_lt_one _).le
        (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 1)).trans_eq (one_mul 1)
    have hp2 : |(r cp - r cn) * (tsProtoH0 θt j p0 * tsProtoH0 θ j q)| ≤ 2 := by
      rw [abs_mul]; exact (mul_le_mul hrc hh_bd (abs_nonneg _) (by norm_num)).trans (by norm_num)
    exact (abs_add_le _ _).trans (add_le_add hp1 hp2)
  have hsplit : xdot * ∑ j : Fin 4, tsReadoutDiff θt cp cn j * tsProtoS0 θt j p0 * ds j +
      (r cp - r cn) * (1 + ∑ j : Fin 4, tsProtoH0 θt j p0 * tsProtoH0 θ j q) =
      (xdot * tsReadoutDiff θt cp cn 0 * ds 0 * (1 - tsProtoH0 θt 0 p0 ^ 2) + (r cp - r cn) * tsProtoH0 θ 0 q * tsProtoH0 θt 0 p0) +
      (xdot * tsReadoutDiff θt cp cn 1 * ds 1 * (1 - tsProtoH0 θt 1 p0 ^ 2) + (r cp - r cn) * tsProtoH0 θ 1 q * tsProtoH0 θt 1 p0) +
      (xdot * tsReadoutDiff θt cp cn 2 * tsProtoS0 θt 2 p0 * ds 2 + (r cp - r cn) * (tsProtoH0 θt 2 p0 * tsProtoH0 θ 2 q)) +
      (xdot * tsReadoutDiff θt cp cn 3 * tsProtoS0 θt 3 p0 * ds 3 + (r cp - r cn) * (tsProtoH0 θt 3 p0 * tsProtoH0 θ 3 q)) +
      (r cp - r cn) := by rw [Fin.sum_univ_four, Fin.sum_univ_four]; simp only [tsProtoS0]; ring
  rw [hsplit]
  have ht0 := h01 0 (by decide); have ht1 := h01 1 (by decide); have ht2 := h23 2 (by decide); have ht3 := h23 3 (by decide)
  have htri : ∀ a b c d e : ℝ, |a + b + c + d + e| ≤ |a| + |b| + |c| + |d| + |e| := fun a b c d e =>
    (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans
      (add_le_add (abs_add_le _ _) le_rfl)) le_rfl)) le_rfl)
  refine (htri _ _ _ _ _).trans ?_
  linarith [ht0, ht1, ht2, ht3, hrc, hC]

private lemma tsSup_coarseGradScalar_abs_le {θ : VanillaParams tsSetting.model}
    (hcorr : tsArch.StageCorridor 0 θ) (B : Fin 512 → Fin 1024) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (p : Fin 4) :
    |tsCoarseGradScalar (stepSegmentPoint tsSetting θ B t) p| ≤ (3 / 32 : ℝ) * (23 / 1000) * (12501 / 10000) := by
  set θt := stepSegmentPoint tsSetting θ B t
  have hdw0 : ‖tsArch.Δw_of 0 θ‖ ≤ 71 / 10000 := le_of_sq_le_sq (by
    have hsq := (vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl tsSetting (tsArch.U 0)
      (tsArch.splitPair 0).1 (tsArch.splitPair 0).2 (tsArch.hsplitPair_sym 0) θ).trans
      (pow_le_pow_left₀ (norm_nonneg _) hcorr.2.1 2)
    have hnum : tsArch.δ_tube (Fin.castSucc 0) ^ 2 ≤ 2 * (71 / 10000 : ℝ) ^ 2 := by dsimp [tsArch]; norm_num
    change 2 * ‖tsArch.Δw_of 0 θ‖ ^ 2 ≤ _ at hsq; linarith) (by norm_num)
  have hΔ_eq : tsArch.Δw_of 0 θt = tsArch.Δw_of 0 θ - (t * (1 / 200 : ℝ)) • tsArch.g_Δw_of 0 θ B := by
    ext c; have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
    have hw : ∀ j : Fin 4, (θt 0).W j c = (θ 0).W j c - (t * (1 / 200 : ℝ)) * (vanillaMiniBatchCEGrad tsSetting B θ 0).W j c := fun j => by
      dsimp [θt, stepSegmentPoint, tsSetting, tsOpt]
      change (vanillaParamsToEuclid θ - (t * (1 / 200 : ℝ)) • vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ)) ⟨0, Sum.inl (j, c)⟩ = _
      rw [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, show vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, c)⟩ =
        (vanillaMiniBatchCEGrad tsSetting B θ 0).W j c by unfold vanillaEuclidMiniBatchCEGrad; rw [hrt]; rfl]; rfl
    change (1 / 2 : ℝ) * ((θt 0).W 0 c - (θt 0).W 1 c) = (1 / 2 : ℝ) * ((θ 0).W 0 c - (θ 0).W 1 c) -
      t * (1 / 200 : ℝ) * ((1 / 2 : ℝ) * ((vanillaMiniBatchCEGrad tsSetting B θ 0).W 0 c - (vanillaMiniBatchCEGrad tsSetting B θ 0).W 1 c))
    rw [hw 0, hw 1]; ring
  have hdwt : ‖tsArch.Δw_of 0 θt‖ ≤ 23 / 1000 := by
    rw [hΔ_eq]
    have hstep : ‖(t * (1 / 200 : ℝ)) • tsArch.g_Δw_of 0 θ B‖ ≤ (1 / 200 : ℝ) * (30531 / 10000) := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg ht0 (by norm_num))]
      have ht_le : t * (1 / 200 : ℝ) ≤ 1 / 200 := by linarith
      exact mul_le_mul ht_le (tsSup_g_Delta_0_norm_le hcorr.2.2 B) (norm_nonneg _) (by norm_num)
    exact (norm_sub_le _ _).trans (by linarith)
  have hx : ‖(WithLp.toLp 2 (tsProtoX p) : VanillaInputEuclid tsSetting)‖ ≤ 12501 / 10000 := by
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), witnessEuclid_norm_sq]; erw [Fin.sum_univ_two]
    dsimp [tsProtoX]; split_ifs <;> simp only [Matrix.cons_val_zero, Matrix.cons_val_one] <;> norm_num
  have hlip := Paper.Math.Splitting.Multistage.tanh_deriv_one_lipschitz
    (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θt) (WithLp.toLp 2 (tsProtoX p)))
    (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θt) (WithLp.toLp 2 (tsProtoX p)))
  rw [show inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θt) (WithLp.toLp 2 (tsProtoX p)) -
      inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θt) (WithLp.toLp 2 (tsProtoX p)) =
      2 * inner ℝ (tsArch.Δw_of 0 θt) (WithLp.toLp 2 (tsProtoX p)) by rw [inner_add_left, inner_sub_left]; ring,
    abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at hlip
  have hcs := (abs_real_inner_le_norm (tsArch.Δw_of 0 θt) (WithLp.toLp 2 (tsProtoX p))).trans (mul_le_mul hdwt hx (norm_nonneg _) (by positivity))
  dsimp [tsCoarseGradScalar]; rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 64)]
  exact (mul_le_mul_of_nonneg_left (hlip.trans (mul_le_mul_of_nonneg_left hcs (by norm_num))) (by norm_num)).trans_eq (by ring)

private lemma tsSup_readoutDiff_seg_le {θ : VanillaParams tsSetting.model}
    (hcone : tsInBoxCone θ) (B : Fin 512 → Fin 1024) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    let θt := stepSegmentPoint tsSetting θ B t
    (∀ j : Fin 4, j.val < 2 → |tsReadoutDiff θt 0 2 j| ≤ 161930059 / 64000000) ∧
    (∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θt 0 2 j| ≤ 20235123 / 64000000) ∧
    (∀ j : Fin 4, j.val < 2 → |tsReadoutDiff θt 0 1 j| ≤ 80957217 / 32000000) ∧
    (∀ j : Fin 4, 2 ≤ j.val → |tsReadoutDiff θt 0 1 j| ≤ 10110453 / 32000000) := by
  intro θt
  have hc := (ts_seg_boxBounds hcone B ht0 ht1).hcoord; dsimp [tsReadoutDiff]
  have get_w : ∀ (k : Fin 27) (c : Fin 3) (j : Fin 4),
      tsConeIdx k = ⟨1, Sum.inl (c, j)⟩ →
      (tsBoxBounds k).1 - (1 / 200 : ℝ) * tsConeGradCap k ≤ (θt 1).W c j ∧
        (θt 1).W c j ≤ (tsBoxBounds k).2 + (1 / 200 : ℝ) * tsConeGradCap k :=
    fun k c j hk => by have h := hc k; rw [hk] at h; exact h
  have hw0 := get_w 12 0 0 rfl; have hw1 := get_w 13 0 1 rfl; have hw2 := get_w 14 0 2 rfl; have hw3 := get_w 15 0 3 rfl
  have hv0 := get_w 16 1 0 rfl; have hv1 := get_w 17 1 1 rfl; have hv2 := get_w 18 1 2 rfl; have hv3 := get_w 19 1 3 rfl
  have hu0 := get_w 20 2 0 rfl; have hu1 := get_w 21 2 1 rfl; have hu2 := get_w 22 2 2 rfl; have hu3 := get_w 23 2 3 rfl
  dsimp [tsBoxBounds, tsConeGradCap] at hw0 hw1 hw2 hw3 hv0 hv1 hv2 hv3 hu0 hu1 hu2 hu3
  refine ⟨fun j hj => ?_, fun j hj => ?_, fun j hj => ?_, fun j hj => ?_⟩ <;>
    rcases witness_fin4_cases j with rfl | rfl | rfl | rfl <;> first | omega | (rw [abs_le]; constructor <;> linarith)

private lemma tsSup_stage0_inner_le {θ : VanillaParams tsSetting.model}
    (hcorr : tsArch.StageCorridor 0 θ) (B : Fin 512 → Fin 1024) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    |inner ℝ (corridorStageMarginGrad tsArch 0 (stepSegmentPoint tsSetting θ B t))
      (-vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))| ≤ 383699 / 10000 := by
  set θt := stepSegmentPoint tsSetting θ B t
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  have hrd := tsSup_readoutDiff_seg_le hcorr.2.2 B ht0 ht1
  have hm := tsSup_avg_inner_grad_le (tsProtoMarginGrad θt 0 2 0) θ B
    (tsSup_marginGrad_sample_le hb hs hp 0 2 0 (C := 382915 / 10000) (by norm_num) (by norm_num) hrd.1 hrd.2.1 (by norm_num))
  set K_c : ℝ := (3 / 32 : ℝ) * (23 / 1000) * (12501 / 10000) * (2 * (244227 / 100000)) * (6401 / 4096)
  have hc_pt : ∀ (p : Fin 4) (u : Fin 1024),
      |inner ℝ (tsCoarseGradProto θt p) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))| ≤ K_c := by
    intro p u; rw [ts_sampleCEGrad_eq, tsSup_coarseGradProto_inner_combo_eq]
    have hcs := tsSup_coarseGradScalar_abs_le hcorr B ht0 ht1 p
    have hds0 := tsSup_ds01_le hb hs hp (tsProto u) 0 (by decide); have hds1 := tsSup_ds01_le hb hs hp (tsProto u) 1 (by decide)
    have hdiff : |(∑ c : Fin 3, tsProtoCEOutGrad θ (tsProto u) c * (θ 1).W c 0) * tsProtoS0 θ 0 (tsProto u) -
        (∑ c : Fin 3, tsProtoCEOutGrad θ (tsProto u) c * (θ 1).W c 1) * tsProtoS0 θ 1 (tsProto u)| ≤ 2 * (244227 / 100000) :=
      (abs_sub _ _).trans (by linarith [hds0, hds1])
    have hxx : |tsProtoX p 0 * tsProtoX (tsProto u) 0 + tsProtoX p 1 * tsProtoX (tsProto u) 1| ≤ 6401 / 4096 := by
      rcases witness_fin4_cases p with rfl | rfl | rfl | rfl <;>
        rcases witness_fin4_cases (tsProto u) with hq | hq | hq | hq <;>
        simp only [hq, tsProtoX] <;> norm_num
    rw [abs_mul, abs_mul]; exact mul_le_mul (mul_le_mul hcs hdiff (abs_nonneg _) (by positivity)) hxx (abs_nonneg _) (by positivity)
  have hc_avg := tsSup_avg_inner_grad_le ((1024 : ℝ)⁻¹ • ((1021 : ℝ) • tsCoarseGradProto θt 0 +
      tsCoarseGradProto θt 1 + tsCoarseGradProto θt 2 + tsCoarseGradProto θt 3)) θ B (C := K_c) fun u => by
    rw [real_inner_smul_left, inner_add_left, inner_add_left, inner_add_left, real_inner_smul_left,
      abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < (1024 : ℝ)⁻¹)]
    have h0 : |(1021 : ℝ) * inner ℝ (tsCoarseGradProto θt 0) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))| ≤ 1021 * K_c := by
      rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1021)]; exact mul_le_mul_of_nonneg_left (hc_pt 0 u) (by norm_num)
    have htri : |(1021 : ℝ) * inner ℝ (tsCoarseGradProto θt 0) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) +
        inner ℝ (tsCoarseGradProto θt 1) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) +
        inner ℝ (tsCoarseGradProto θt 2) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) +
        inner ℝ (tsCoarseGradProto θt 3) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))| ≤ 1024 * K_c :=
      (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans
        (add_le_add h0 (hc_pt 1 u))) (hc_pt 2 u))) (hc_pt 3 u)) |>.trans (by norm_num)
    exact (mul_le_mul_of_nonneg_left htri (by norm_num)).trans_eq (by ring)
  rw [ts_corridorStageMarginGrad_0_eq]; dsimp [tsGradM0]; rw [inner_add_left]
  exact (abs_add_le _ _).trans (by dsimp [K_c] at hc_avg; linarith [hm, hc_avg])

private lemma tsSup_stage1_inner_le {θ : VanillaParams tsSetting.model}
    (hcorr : tsArch.StageCorridor 1 θ) (B : Fin 512 → Fin 1024) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    |inner ℝ (corridorStageMarginGrad tsArch 1 (stepSegmentPoint tsSetting θ B t))
      (-vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))| ≤ 384237 / 10000 := by
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  have hrd := tsSup_readoutDiff_seg_le hcorr.2.2 B ht0 ht1
  rw [ts_corridorStageMarginGrad_1_eq]
  exact tsSup_avg_inner_grad_le (tsGradM1 (stepSegmentPoint tsSetting θ B t)) θ B
    (tsSup_marginGrad_sample_le hb hs hp 0 1 0 (C := 384237 / 10000) (by norm_num) (by norm_num) hrd.2.2.1 hrd.2.2.2 (by norm_num))

lemma ts_kappa_pre_sup_le : tsArch.κ_pre_sup 0 ≤ 383699 / 10000 ∧ tsArch.κ_pre_sup 1 ≤ 384237 / 10000 :=
  ⟨tsArch.κ_pre_sup_le 0 (by norm_num) fun _ _ _ hc ht0 ht1 => tsSup_stage0_inner_le hc _ ht0 ht1,
   tsArch.κ_pre_sup_le 1 (by norm_num) fun _ _ _ hc ht0 ht1 => tsSup_stage1_inner_le hc _ ht0 ht1⟩

lemma ts_kappa_hit_sup_le : tsArch.κ_hit_sup 0 ≤ 383699 / 10000 ∧ tsArch.κ_hit_sup 1 ≤ 384237 / 10000 :=
  ⟨tsArch.κ_hit_sup_le 0 (by norm_num) fun _ _ _ hc _ ht0 ht1 => tsSup_stage0_inner_le hc _ ht0 ht1,
   tsArch.κ_hit_sup_le 1 (by norm_num) fun _ _ _ hc _ ht0 ht1 => tsSup_stage1_inner_le hc _ ht0 ht1⟩

lemma ts_L_noisy_sup_le : tsArch.L_noisy_sup ≤ 76727 / 2000 :=
  tsArch.L_noisy_sup_le (by norm_num) fun θ B t hcorr ht0 ht1 => by
    have hb := ts_boxBounds_of_inBoxCone (hcorr 0).2.2; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
    have hrd := tsSup_readoutDiff_seg_le (hcorr 0).2.2 B ht0 ht1
    change |inner ℝ (corridorSubsetMarginGrad tsSetting tsNoisyPool 2 0 (stepSegmentPoint tsSetting θ B t))
      (-vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))| ≤ _
    rw [ts_corridorSubsetMarginGrad_noisy_eq]
    exact tsSup_avg_inner_grad_le (tsGradMNoisy (stepSegmentPoint tsSetting θ B t)) θ B
      (tsSup_marginGrad_sample_le hb hs hp 2 0 3 (d01 := 161930059 / 64000000) (d23 := 20235123 / 64000000)
        (C := 76727 / 2000) (by norm_num) (by norm_num)
        (fun j hj => by have h := hrd.1 j hj; dsimp [tsReadoutDiff] at h ⊢; rw [abs_sub_comm]; exact h)
        (fun j hj => by have h := hrd.2.1 j hj; dsimp [tsReadoutDiff] at h ⊢; rw [abs_sub_comm]; exact h) (by norm_num))

end
end
end Paper.CoherentFitting
