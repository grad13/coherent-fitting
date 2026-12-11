module

public import Paper.Witnesses.TwoClassTanh.Validate.Dynamics.PoincareSignal
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Dynamics.MarginAndNoisyDrift

Derives explicit 2nd-order `.tanh` step curvature remainders (`c_curv_clean = 7 / 10000`,
`c_curv_noisy = 127 / 1000`), and proves `tanh_hm_dir_affine_lb`, `tanh_hm_self_affine_lb`
(`μ_ret = 36 / 25`, `M_buf = 1 / 2`), and `tanh_hnoisy_affine_ub`
(`noisy_support = {⟨255, by decide⟩}`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Second-Order `.tanh` Step Curvature Remainder -/

private lemma tanh_protoMargin_step_hid (θ : VanillaParams tanhSetting.model)
    (B : Fin 64 → Fin 256) (p : Fin 3) :
    let θ' := vanillaCESGDStep tanhSetting B θ
    let g_B := vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)
    (tanhProtoMargin θ' p - tanhProtoMargin θ p) -
        inner ℝ (tanhProtoMarginGrad θ p) (-tanhSetting.opt.η • g_B) =
      ∑ j : Fin 2,
        ((tanhReadoutDiff θ' j - tanhReadoutDiff θ j) * (tanhProtoH0 θ' j p - tanhProtoH0 θ j p) +
          tanhReadoutDiff θ j *
            ((tanhProtoH0 θ' j p - tanhProtoH0 θ j p) -
              tanhProtoS0 θ j p * (tanhProtoZ0 θ' j p - tanhProtoZ0 θ j p))) := by
  intro θ' g_B
  have hstep : vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ = -tanhSetting.opt.η • g_B := by
    rw [witness_euclid_step_eq, sub_sub_cancel_left]
    exact (neg_smul tanhSetting.opt.η g_B).symm
  have hin : inner ℝ (tanhProtoMarginGrad θ p) (-tanhSetting.opt.η • g_B) =
      ∑ k : Fin 12, tanhProtoMarginGrad θ p (tanhConeIdx k) *
        (vanillaParamsToEuclid θ' (tanhConeIdx k) - vanillaParamsToEuclid θ (tanhConeIdx k)) := by
    rw [← tanhParamToFeat_inner, PiLp.inner_apply]
    simp only [RCLike.inner_apply, conj_trivial]
    refine Finset.sum_congr rfl fun k _ => ?_
    change ((-tanhSetting.opt.η • g_B) (tanhConeIdx k)) * tanhProtoMarginGrad θ p (tanhConeIdx k) = _
    rw [← hstep, PiLp.sub_apply, mul_comm]
  have hsum_eq : ∑ k : Fin 12, tanhProtoMarginGrad θ p (tanhConeIdx k) *
        (vanillaParamsToEuclid θ' (tanhConeIdx k) - vanillaParamsToEuclid θ (tanhConeIdx k)) =
      tanhProtoMarginGrad θ p ⟨0, Sum.inl (0, 0)⟩ * (vanillaParamsToEuclid θ' ⟨0, Sum.inl (0, 0)⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inl (0, 0)⟩) +
      tanhProtoMarginGrad θ p ⟨0, Sum.inl (1, 0)⟩ * (vanillaParamsToEuclid θ' ⟨0, Sum.inl (1, 0)⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inl (1, 0)⟩) +
      tanhProtoMarginGrad θ p ⟨0, Sum.inl (0, 1)⟩ * (vanillaParamsToEuclid θ' ⟨0, Sum.inl (0, 1)⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inl (0, 1)⟩) +
      tanhProtoMarginGrad θ p ⟨0, Sum.inl (1, 1)⟩ * (vanillaParamsToEuclid θ' ⟨0, Sum.inl (1, 1)⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inl (1, 1)⟩) +
      tanhProtoMarginGrad θ p ⟨0, Sum.inr 0⟩ * (vanillaParamsToEuclid θ' ⟨0, Sum.inr 0⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inr 0⟩) +
      tanhProtoMarginGrad θ p ⟨0, Sum.inr 1⟩ * (vanillaParamsToEuclid θ' ⟨0, Sum.inr 1⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inr 1⟩) +
      tanhProtoMarginGrad θ p ⟨1, Sum.inl (0, 0)⟩ * (vanillaParamsToEuclid θ' ⟨1, Sum.inl (0, 0)⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inl (0, 0)⟩) +
      tanhProtoMarginGrad θ p ⟨1, Sum.inl (0, 1)⟩ * (vanillaParamsToEuclid θ' ⟨1, Sum.inl (0, 1)⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inl (0, 1)⟩) +
      tanhProtoMarginGrad θ p ⟨1, Sum.inl (1, 0)⟩ * (vanillaParamsToEuclid θ' ⟨1, Sum.inl (1, 0)⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inl (1, 0)⟩) +
      tanhProtoMarginGrad θ p ⟨1, Sum.inl (1, 1)⟩ * (vanillaParamsToEuclid θ' ⟨1, Sum.inl (1, 1)⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inl (1, 1)⟩) +
      tanhProtoMarginGrad θ p ⟨1, Sum.inr 0⟩ * (vanillaParamsToEuclid θ' ⟨1, Sum.inr 0⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inr 0⟩) +
      tanhProtoMarginGrad θ p ⟨1, Sum.inr 1⟩ * (vanillaParamsToEuclid θ' ⟨1, Sum.inr 1⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inr 1⟩) := by
    rw [tanh_sum_fin12]; rfl
  have hW : ∀ (θ₀ : VanillaParams tanhSetting.model) (i j c : Fin 2),
      (vanillaParamsToEuclid θ₀) ⟨i, Sum.inl (j, c)⟩ = (θ₀ i).W j c := fun _ _ _ _ => rfl
  have hb' : ∀ (θ₀ : VanillaParams tanhSetting.model) (i j : Fin 2),
      (vanillaParamsToEuclid θ₀) ⟨i, Sum.inr j⟩ = (θ₀ i).b j := fun _ _ _ => rfl
  rw [hin, hsum_eq, Fin.sum_univ_two,
    hW θ' 0 0 0, hW θ 0 0 0, hW θ' 0 1 0, hW θ 0 1 0,
    hW θ' 0 0 1, hW θ 0 0 1, hW θ' 0 1 1, hW θ 0 1 1,
    hb' θ' 0 0, hb' θ 0 0, hb' θ' 0 1, hb' θ 0 1,
    hW θ' 1 0 0, hW θ 1 0 0, hW θ' 1 0 1, hW θ 1 0 1,
    hW θ' 1 1 0, hW θ 1 1 0, hW θ' 1 1 1, hW θ 1 1 1,
    hb' θ' 1 0, hb' θ 1 0, hb' θ' 1 1, hb' θ 1 1]
  dsimp [tanhProtoMargin, tanhReadoutDiff, tanhProtoZ0, tanhProtoMarginGrad]
  ring

private lemma tanh_gB_linear_bd (θ : VanillaParams tanhSetting.model) (B : Fin 64 → Fin 256)
    (φ : VanillaParamSpace tanhSetting.model → ℝ) (C : ℝ)
    (hbd : ∀ u : Fin 256, |φ (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ))| ≤ C)
    (hadd : ∀ x y, φ (x + y) = φ x + φ y) (hsmul : ∀ c x, φ (c • x) = c * φ x) :
    |φ (vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))| ≤ C := by
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  have heq : vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) =
      (64 : ℝ)⁻¹ • ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ) := by
    rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample]
    simp only [vanillaEuclidSampleCEGrad, hrt, Nat.cast_ofNat]
  rw [heq, hsmul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
  have hsum_map : φ (∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ)) =
      ∑ m : Fin 64, φ (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ)) := by
    induction (Finset.univ : Finset (Fin 64)) using Finset.induction_on with
    | empty =>
      rw [Finset.sum_empty, Finset.sum_empty,
        ← zero_smul ℝ (0 : VanillaParamSpace tanhSetting.model), hsmul, zero_mul]
    | insert a s ha ih => rw [Finset.sum_insert ha, hadd, ih, Finset.sum_insert ha]
  rw [hsum_map]
  calc (64 : ℝ)⁻¹ * |∑ m, φ (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ))|
      ≤ (64 : ℝ)⁻¹ * ∑ m, |φ (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ))| :=
        mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
    _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hbd (B m)) (by norm_num)
    _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

private lemma tanh_readoutDiff_step_bd {θ : VanillaParams tanhSetting.model}
    (hb : TanhBoxBounds θ) (B : Fin 64 → Fin 256) (j : Fin 2) :
    |tanhReadoutDiff (vanillaCESGDStep tanhSetting B θ) j - tanhReadoutDiff θ j| ≤
      tanhSetting.opt.η * (1743 / 1000) := by
  have hq := tanh_box_protoQ_bounds hb
  have hh0 := tanh_box_protoH0_bounds hb 0; have hh1 := tanh_box_protoH0_bounds hb 1
  set η := tanhSetting.opt.η
  set θ' := vanillaCESGDStep tanhSetting B θ
  set g_B := vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)
  have hstep : vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ = -η • g_B := by
    rw [witness_euclid_step_eq, sub_sub_cancel_left]; exact (neg_smul tanhSetting.opt.η g_B).symm
  have heq : tanhReadoutDiff θ' j - tanhReadoutDiff θ j =
      -η * (g_B ⟨1, Sum.inl (0, j)⟩ - g_B ⟨1, Sum.inl (1, j)⟩) := by
    have hc0 := congrArg (fun v : VanillaParamSpace tanhSetting.model => v ⟨1, Sum.inl (0, j)⟩) hstep
    have hc1 := congrArg (fun v : VanillaParamSpace tanhSetting.model => v ⟨1, Sum.inl (1, j)⟩) hstep
    simp only [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul] at hc0 hc1
    change (θ' 1).W 0 j - (θ 1).W 0 j = -η * g_B ⟨1, Sum.inl (0, j)⟩ at hc0
    change (θ' 1).W 1 j - (θ 1).W 1 j = -η * g_B ⟨1, Sum.inl (1, j)⟩ at hc1
    dsimp [tanhReadoutDiff]; linarith
  rw [heq, abs_mul, abs_neg, abs_of_pos (by dsimp [η, tanhSetting, tanhOpt]; norm_num)]
  refine mul_le_mul_of_nonneg_left (tanh_gB_linear_bd θ B
    (fun v => v ⟨1, Sum.inl (0, j)⟩ - v ⟨1, Sum.inl (1, j)⟩) (1743 / 1000) (fun u => ?_)
    (fun _ _ => by simp only [PiLp.add_apply]; ring)
    (fun _ _ => by simp only [PiLp.smul_apply, smul_eq_mul]; ring))
    (by dsimp [η, tanhSetting, tanhOpt]; norm_num)
  rw [tanh_sampleCEGrad_eq_smul_protoGrad]; simp only [PiLp.smul_apply, smul_eq_mul]
  dsimp [tanhProtoMarginGrad]
  rw [show tanhProtoSignedQ θ (tanhProto u) * tanhProtoH0 θ j (tanhProto u) -
      tanhProtoSignedQ θ (tanhProto u) * -tanhProtoH0 θ j (tanhProto u) =
    2 * tanhProtoSignedQ θ (tanhProto u) * tanhProtoH0 θ j (tanhProto u) by ring,
    mul_assoc, abs_mul, abs_two, abs_mul]
  generalize tanhProto u = pB
  have hq_bd : |tanhProtoSignedQ θ pB| ≤
      if pB.val = 2 then (24389 / 25000 : ℝ) else 23417 / 50000 := by
    rcases tanh_fin3_cases pB with rfl | rfl | rfl <;>
      dsimp [tanhProtoSignedQ] <;> norm_num <;> rw [abs_le] <;>
      constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
  have hh_bd : |tanhProtoH0 θ j pB| ≤
      if pB.val = 1 then (92411 / 100000 : ℝ) else 3573 / 4000 := by
    rcases witness_fin2_cases j with rfl | rfl <;>
      rcases tanh_fin3_cases pB with rfl | rfl | rfl <;> rw [abs_le] <;> norm_num <;>
      constructor <;> linarith [hh0.1.1, hh0.1.2, hh0.2.1.1, hh0.2.1.2, hh0.2.2,
        hh1.1.1, hh1.1.2, hh1.2.1.1, hh1.2.1.2, hh1.2.2]
  have hmul := mul_le_mul_of_nonneg_left
    (mul_le_mul hq_bd hh_bd (abs_nonneg _) (by split_ifs <;> norm_num)) (by norm_num : (0 : ℝ) ≤ 2)
  refine hmul.trans ?_
  rcases tanh_fin3_cases pB with rfl | rfl | rfl <;> norm_num

private lemma tanh_protoZ0_step_bd {θ : VanillaParams tanhSetting.model}
    (hb : TanhBoxBounds θ) (B : Fin 64 → Fin 256) (p : Fin 3) (j : Fin 2) :
    |tanhProtoZ0 (vanillaCESGDStep tanhSetting B θ) j p - tanhProtoZ0 θ j p| ≤
      tanhSetting.opt.η * (if p.val = 1 then (343 / 100 : ℝ) else 305 / 100) := by
  have hq := tanh_box_protoQ_bounds hb
  have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
  have hs0 := tanh_box_protoS0_bounds hb 0; have hs1 := tanh_box_protoS0_bounds hb 1
  set η := tanhSetting.opt.η
  set θ' := vanillaCESGDStep tanhSetting B θ
  set g_B := vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)
  have hstep : vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ = -η • g_B := by
    rw [witness_euclid_step_eq, sub_sub_cancel_left]; exact (neg_smul tanhSetting.opt.η g_B).symm
  have heq : tanhProtoZ0 θ' j p - tanhProtoZ0 θ j p =
      -η * (g_B ⟨0, Sum.inl (j, 0)⟩ * tanhProtoX p 0 +
        g_B ⟨0, Sum.inl (j, 1)⟩ * tanhProtoX p 1 + g_B ⟨0, Sum.inr j⟩) := by
    have hw0 := congrArg (fun v : VanillaParamSpace tanhSetting.model => v ⟨0, Sum.inl (j, 0)⟩) hstep
    have hw1 := congrArg (fun v : VanillaParamSpace tanhSetting.model => v ⟨0, Sum.inl (j, 1)⟩) hstep
    have hb0 := congrArg (fun v : VanillaParamSpace tanhSetting.model => v ⟨0, Sum.inr j⟩) hstep
    simp only [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul] at hw0 hw1 hb0
    change (θ' 0).W j 0 - (θ 0).W j 0 = -η * g_B ⟨0, Sum.inl (j, 0)⟩ at hw0
    change (θ' 0).W j 1 - (θ 0).W j 1 = -η * g_B ⟨0, Sum.inl (j, 1)⟩ at hw1
    change (θ' 0).b j - (θ 0).b j = -η * g_B ⟨0, Sum.inr j⟩ at hb0
    have hw0' : (θ' 0).W j 0 = (θ 0).W j 0 - η * g_B ⟨0, Sum.inl (j, 0)⟩ := by linarith
    have hw1' : (θ' 0).W j 1 = (θ 0).W j 1 - η * g_B ⟨0, Sum.inl (j, 1)⟩ := by linarith
    have hb0' : (θ' 0).b j = (θ 0).b j - η * g_B ⟨0, Sum.inr j⟩ := by linarith
    dsimp [tanhProtoZ0]; rw [hw0', hw1', hb0']; ring
  rw [heq, abs_mul, abs_neg, abs_of_pos (by dsimp [η, tanhSetting, tanhOpt]; norm_num)]
  refine mul_le_mul_of_nonneg_left (tanh_gB_linear_bd θ B
    (fun v => v ⟨0, Sum.inl (j, 0)⟩ * tanhProtoX p 0 +
      v ⟨0, Sum.inl (j, 1)⟩ * tanhProtoX p 1 + v ⟨0, Sum.inr j⟩)
    _ (fun u => ?_)
    (fun _ _ => by simp only [PiLp.add_apply]; ring)
    (fun _ _ => by simp only [PiLp.smul_apply, smul_eq_mul]; ring))
    (by dsimp [η, tanhSetting, tanhOpt]; norm_num)
  rw [tanh_sampleCEGrad_eq_smul_protoGrad]; simp only [PiLp.smul_apply, smul_eq_mul]
  dsimp [tanhProtoMarginGrad]
  generalize tanhProto u = pB
  have hfac : tanhProtoSignedQ θ pB * (tanhReadoutDiff θ j * tanhProtoS0 θ j pB * tanhProtoX pB 0) * tanhProtoX p 0 +
      tanhProtoSignedQ θ pB * (tanhReadoutDiff θ j * tanhProtoS0 θ j pB * tanhProtoX pB 1) * tanhProtoX p 1 +
      tanhProtoSignedQ θ pB * (tanhReadoutDiff θ j * tanhProtoS0 θ j pB) =
      (tanhProtoSignedQ θ pB * (tanhReadoutDiff θ j * tanhProtoS0 θ j pB)) *
        (1 + tanhProtoX pB 0 * tanhProtoX p 0 + tanhProtoX pB 1 * tanhProtoX p 1) := by ring
  rw [hfac, abs_mul]
  have hd_bd : 0 ≤ tanhReadoutDiff θ j ∧ tanhReadoutDiff θ j ≤ 101 / 64 := by
    rcases witness_fin2_cases j with rfl | rfl <;>
      exact ⟨by linarith [hd0.1, hd1.1], by linarith [hd0.2, hd1.2]⟩
  have hs_bd : 0 ≤ tanhProtoS0 θ j pB ∧ tanhProtoS0 θ j pB ≤ 98981 / 100000 := by
    rcases witness_fin2_cases j with rfl | rfl <;>
      rcases tanh_fin3_cases pB with rfl | rfl | rfl <;>
      exact ⟨by linarith [hs0.1.1, hs0.2.1.1, hs0.2.2, hs1.1.1, hs1.2.1.1, hs1.2.2],
        by linarith [hs0.1.2, hs0.2.1.2, hs0.2.2, hs1.1.2, hs1.2.1.2, hs1.2.2]⟩
  have hds : 0 ≤ tanhReadoutDiff θ j * tanhProtoS0 θ j pB ∧
      tanhReadoutDiff θ j * tanhProtoS0 θ j pB ≤ (101 / 64 : ℝ) * (98981 / 100000) :=
    ⟨mul_nonneg hd_bd.1 hs_bd.1, mul_le_mul hd_bd.2 hs_bd.2 hs_bd.1 (by norm_num)⟩
  have hq_bd : |tanhProtoSignedQ θ pB| ≤
      if pB.val = 2 then (24389 / 25000 : ℝ) else 23417 / 50000 := by
    rcases tanh_fin3_cases pB with rfl | rfl | rfl <;>
      dsimp [tanhProtoSignedQ] <;> norm_num <;> rw [abs_le] <;>
      constructor <;> linarith [hq.1.1, hq.1.2, hq.2.1.1, hq.2.1.2, hq.2.2.1, hq.2.2.2]
  have hqds : |tanhProtoSignedQ θ pB * (tanhReadoutDiff θ j * tanhProtoS0 θ j pB)| ≤
      if pB.val = 2 then (15239 / 10000 : ℝ) else 7316 / 10000 := by
    rw [abs_mul, abs_of_nonneg hds.1]
    refine (mul_le_mul hq_bd hds.2 hds.1 (by split_ifs <;> norm_num)).trans ?_
    split_ifs <;> norm_num
  have hdot : 0 ≤ 1 + tanhProtoX pB 0 * tanhProtoX p 0 + tanhProtoX pB 1 * tanhProtoX p 1 ∧
      1 + tanhProtoX pB 0 * tanhProtoX p 0 + tanhProtoX pB 1 * tanhProtoX p 1 ≤
        (if p.val = 1 then (if pB.val = 1 then 10497 / 4096 else 9215 / 4096)
         else (if pB.val = 1 then 9215 / 4096 else 8193 / 4096)) := by
    rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
      rcases tanh_fin3_cases pB with rfl | rfl | rfl <;> dsimp [tanhProtoX] <;> norm_num
  rw [abs_of_nonneg hdot.1]
  refine (mul_le_mul hqds hdot.2 hdot.1 (by split_ifs <;> norm_num)).trans ?_
  rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
    rcases tanh_fin3_cases pB with rfl | rfl | rfl <;> norm_num

private lemma tanh_protoMargin_step_rem_le {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ) (B : Fin 64 → Fin 256) (p : Fin 3) :
    |(tanhProtoMargin (vanillaCESGDStep tanhSetting B θ) p - tanhProtoMargin θ p) -
        inner ℝ (tanhProtoMarginGrad θ p)
          (-tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))| ≤
      if p.val = 1 then (764 / 1000000 : ℝ) else 127 / 200000 := by
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2
  have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
  set η := tanhSetting.opt.η
  set θ' := vanillaCESGDStep tanhSetting B θ
  rw [tanh_protoMargin_step_hid θ B p, Fin.sum_univ_two]
  have hterm : ∀ j : Fin 2,
      |(tanhReadoutDiff θ' j - tanhReadoutDiff θ j) * (tanhProtoH0 θ' j p - tanhProtoH0 θ j p) +
        tanhReadoutDiff θ j * ((tanhProtoH0 θ' j p - tanhProtoH0 θ j p) -
          tanhProtoS0 θ j p * (tanhProtoZ0 θ' j p - tanhProtoZ0 θ j p))| ≤
      (if p.val = 1 then (382 / 1000000 : ℝ) else 127 / 400000) := fun j => by
    have hdd := tanh_readoutDiff_step_bd hb B j
    have hdz := tanh_protoZ0_step_bd hb B p j
    have h1 : |tanhProtoH0 θ' j p - tanhProtoH0 θ j p| ≤
        η * (if p.val = 1 then (343 / 100 : ℝ) else 305 / 100) :=
      (witness_tanh_one_lip _ _).trans hdz
    have h2 : |tanhProtoH0 θ' j p - tanhProtoH0 θ j p - tanhProtoS0 θ j p * (tanhProtoZ0 θ' j p - tanhProtoZ0 θ j p)| ≤
        (1 / 2 : ℝ) * (tanhProtoZ0 θ' j p - tanhProtoZ0 θ j p) ^ 2 := by
      dsimp [tanhProtoH0, tanhProtoS0]; exact tanh_second_order_half_sq _ _
    have hdj : |tanhReadoutDiff θ j| ≤ 101 / 64 := by
      rcases witness_fin2_cases j with rfl | rfl <;> rw [abs_le] <;> constructor <;>
        linarith [hd0.1, hd0.2, hd1.1, hd1.2]
    have hdz_sq : (tanhProtoZ0 θ' j p - tanhProtoZ0 θ j p) ^ 2 ≤
        (η * (if p.val = 1 then (343 / 100 : ℝ) else 305 / 100)) ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hdz 2
    refine (abs_add_le _ _).trans ?_; rw [abs_mul, abs_mul]
    have hm1 := mul_le_mul hdd h1 (abs_nonneg _) (by dsimp [η, tanhSetting, tanhOpt]; norm_num)
    have hm2 := mul_le_mul hdj (h2.trans (mul_le_mul_of_nonneg_left hdz_sq (by norm_num)))
      (abs_nonneg _) (by norm_num)
    dsimp [η, tanhSetting, tanhOpt] at hm1 hm2
    split_ifs at hm1 hm2 ⊢ <;> norm_num at hm1 hm2 <;> linarith
  refine (abs_add_le _ _).trans ?_
  have h0 := hterm 0; have h1 := hterm 1
  split_ifs at h0 h1 ⊢ <;> linarith

lemma tanh_stageMarginObs_step_rem_le {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ) (B : Fin 64 → Fin 256) :
    |(tanhArch.stageMarginObs 0 (vanillaCESGDStep tanhSetting B θ) - tanhArch.stageMarginObs 0 θ) -
        inner ℝ (tanhGradM θ)
          (-tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))| ≤
      tanhSetting.opt.η * (14 / 100) := by
  rw [tanh_stageMarginObs_eq, tanh_stageMarginObs_eq]
  dsimp [tanhGradM]
  rw [inner_add_left, real_inner_smul_left, real_inner_smul_left]
  set g := -tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)
  set r0 := (tanhProtoMargin (vanillaCESGDStep tanhSetting B θ) 0 - tanhProtoMargin θ 0) -
    inner ℝ (tanhProtoMarginGrad θ 0) g
  set r1 := (tanhProtoMargin (vanillaCESGDStep tanhSetting B θ) 1 - tanhProtoMargin θ 1) -
    inner ℝ (tanhProtoMarginGrad θ 1) g
  have hid : ((128 * tanhProtoMargin (vanillaCESGDStep tanhSetting B θ) 0 +
        127 * tanhProtoMargin (vanillaCESGDStep tanhSetting B θ) 1) / 255 -
        (128 * tanhProtoMargin θ 0 + 127 * tanhProtoMargin θ 1) / 255) -
      ((128 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θ 0) g +
        (127 / 255 : ℝ) * inner ℝ (tanhProtoMarginGrad θ 1) g) =
      (128 / 255 : ℝ) * r0 + (127 / 255 : ℝ) * r1 := by dsimp [r0, r1]; ring
  rw [hid]
  have hr0 := tanh_protoMargin_step_rem_le hcorr B 0
  have hr1 := tanh_protoMargin_step_rem_le hcorr B 1
  simp only [Fin.val_zero, zero_ne_one, ↓reduceIte] at hr0
  simp only [Fin.val_one, ↓reduceIte] at hr1
  change |r0| ≤ _ at hr0
  change |r1| ≤ _ at hr1
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 128 / 255),
    abs_of_pos (by norm_num : (0 : ℝ) < 127 / 255)]
  linarith

/-! ## Section 2: Clean Stage Drift (`hm_dir_affine_lb`, `hm_self_affine_lb`) -/

private lemma tanh_clean_X_props {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ) (hm : tanhArch.stageMarginObs 0 θ < 1 / 2) :
    let X : Fin 256 → ℝ := fun u => tanhSetting.opt.η * inner ℝ (tanhGradM θ)
      (-vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ))
    (∀ u : Fin 256, |X u| ≤ tanhSetting.opt.η * max 1 (tanhArch.κ_hit_sup 0)) ∧
    ((256 : ℝ)⁻¹ * ∑ u : Fin 256, X u = tanhSetting.opt.η *
      inner ℝ (tanhGradM θ) (-vanillaEuclidPoolCEGrad tanhSetting (vanillaParamsToEuclid θ))) ∧
    ∀ B : Fin 64 → Fin 256,
      ((64 : ℝ)⁻¹ * ∑ i : Fin 64, X (B i)) - tanhSetting.opt.η * (14 / 100) ≤
        tanhArch.stageMarginObs 0 (vanillaCESGDStep tanhSetting B θ) -
          tanhArch.stageMarginObs 0 θ := by
  intro X
  have hη : 0 ≤ tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
  refine ⟨fun u => ?_, ?_, fun B => ?_⟩
  · dsimp [X]; rw [abs_mul, abs_of_nonneg hη]; refine mul_le_mul_of_nonneg_left ?_ hη
    have hle := tanhArch.le_κ_hit_sup 0 θ (fun _ => u) 0 hcorr hm le_rfl zero_le_one
    have hseg0 : stepSegmentPoint tanhSetting θ (fun _ => u) 0 = θ := by
      dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
    have hmb : vanillaEuclidMiniBatchCEGrad tanhSetting (fun _ => u) (vanillaParamsToEuclid θ) =
        vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ) := by
      rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
        inv_mul_cancel₀ (by dsimp [tanhSetting, tanhOpt]; norm_num), one_smul]
      dsimp [vanillaEuclidSampleCEGrad]
      rw [show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl]
    rw [hseg0, tanh_corridorStageMarginGrad_eq, hmb] at hle
    exact hle.trans (le_max_right _ _)
  · have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
    dsimp [X, vanillaEuclidPoolCEGrad]; rw [hrt]
    rw [← Finset.mul_sum, inner_neg_right, real_inner_smul_right, inner_sum]
    simp_rw [inner_neg_right, Finset.sum_neg_distrib]; ring
  · have hmb : (64 : ℝ)⁻¹ * ∑ i : Fin 64, X (B i) =
        inner ℝ (tanhGradM θ)
          (-tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ)) := by
      dsimp [X]
      rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, smul_smul, real_inner_smul_right,
        inner_sum, ← Finset.mul_sum]
      have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
      have hpt : ∀ i : Fin 64,
          inner ℝ (tanhGradM θ) (vanillaEuclidSampleCEGrad tanhSetting (B i) (vanillaParamsToEuclid θ)) =
            -inner ℝ (tanhGradM θ) (-vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B i) θ)) :=
        fun i => by dsimp [vanillaEuclidSampleCEGrad]; rw [hrt, inner_neg_right, neg_neg]
      simp_rw [hpt, Finset.sum_neg_distrib]; ring
    rw [hmb]
    linarith [(abs_le.mp (tanh_stageMarginObs_step_rem_le hcorr B)).1]

lemma tanh_hm_dir_affine_lb (s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.StageCorridor s θ) (_hs_pos : 0 < tanhArch.s_pos_of s θ)
    (hm : tanhArch.stageMarginObs s θ < tanhArch.γ₀) :
    ∃ (X : Fin 256 → ℝ) (c_curv : ℝ),
      (∀ u : Fin 256, |X u| ≤ tanhSetting.opt.η * max 1 (tanhArch.κ_hit_sup s)) ∧
      tanhSetting.opt.η *
        inner ℝ (tanhUDir s θ) (vecMean (uniformPoolProb 256) (tanhArch.g_pool_of s θ)) ≤
        ((256 : ℝ)⁻¹ * ∑ u : Fin 256, X u) - c_curv ∧
      ∀ B : Fin 64 → Fin 256,
        ((64 : ℝ)⁻¹ * ∑ i : Fin 64, X (B i)) - c_curv ≤
          tanhArch.stageMarginObs s (vanillaCESGDStep tanhSetting B θ) -
            tanhArch.stageMarginObs s θ := by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  have hp := tanh_clean_X_props hcorr hm
  refine ⟨_, tanhSetting.opt.η * (14 / 100), hp.1, ?_, hp.2.2⟩
  rw [hp.2.1]; erw [tanh_vecMean_g_pool_eq]
  have hgn := tanh_gradM_norm_sat_le hcorr hm
  have hlb := tanh_gradM_pool_inner_lb hcorr hm
  have hη : 0 ≤ tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
  by_cases hD : tanhReadoutDiff θ 0 ^ 2 + tanhReadoutDiff θ 1 ^ 2 ≤ 33 / 10
  · simp only [hD, ↓reduceIte] at hgn hlb
    have hnorm : ‖tanhParamToFeat (tanhGradM θ)‖ ≤ 1 / (5 / 16 : ℝ) := hgn.trans (by norm_num)
    have hu : tanhUDir 0 θ = (5 / 16 : ℝ) • tanhParamToFeat (tanhGradM θ) := by
      dsimp [tanhUDir]; simp only [hD, ↓reduceIte, hnorm]
    rw [hu, real_inner_smul_left, real_inner_smul_right, tanhParamToFeat_inner]
    nlinarith
  · simp only [hD, ↓reduceIte] at hgn hlb
    have hnorm : ‖tanhParamToFeat (tanhGradM θ)‖ ≤ 1 / (10000 / 37033 : ℝ) := hgn.trans (by norm_num)
    have hu : tanhUDir 0 θ = (10000 / 37033 : ℝ) • tanhParamToFeat (tanhGradM θ) := by
      dsimp [tanhUDir]; simp only [hD, ↓reduceIte, hnorm]
    rw [hu, real_inner_smul_left, real_inner_smul_right, tanhParamToFeat_inner]
    nlinarith

lemma tanh_hm_self_affine_lb (s : Fin 1) (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.StageCorridor s θ) (hm : tanhArch.stageMarginObs s θ < 1 / 2) :
    ∃ (X : Fin 256 → ℝ) (c_curv : ℝ),
      (∀ u : Fin 256, |X u| ≤ tanhSetting.opt.η * max 1 (tanhArch.κ_hit_sup s)) ∧
      tanhSetting.opt.η * (36 / 25 : ℝ) ≤
        ((256 : ℝ)⁻¹ * ∑ u : Fin 256, X u) - c_curv ∧
      ∀ B : Fin 64 → Fin 256,
        ((64 : ℝ)⁻¹ * ∑ i : Fin 64, X (B i)) - c_curv ≤
          tanhArch.stageMarginObs s (vanillaCESGDStep tanhSetting B θ) -
            tanhArch.stageMarginObs s θ := by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  have hp := tanh_clean_X_props hcorr hm
  refine ⟨_, tanhSetting.opt.η * (14 / 100), hp.1, ?_, hp.2.2⟩
  rw [hp.2.1]
  have hlb := tanh_gradM_pool_inner_lb hcorr hm
  have hη : 0 ≤ tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
  have h158 : (158 / 100 : ℝ) ≤
      inner ℝ (tanhGradM θ) (-vanillaEuclidPoolCEGrad tanhSetting (vanillaParamsToEuclid θ)) := by
    split_ifs at hlb <;> linarith
  nlinarith

/-! ## Section 3: Noisy-Margin Affine Dilution (`noisy_support = {⟨255, by decide⟩}`) -/

lemma tanh_hnoisy_affine_ub (θ : VanillaParams tanhSetting.model)
    (hcorr : tanhArch.InAllCorridors θ) :
    ∃ X : Fin 256 → ℝ,
      (∀ u : Fin 256, |X u| ≤ tanhSetting.opt.η * max 1 tanhArch.L_noisy_sup) ∧
      (∀ u : Fin 256, u ∉ tanhNoisyPool → X u ≤ 0) ∧
      ∀ B : Fin 64 → Fin 256,
        tanhArch.m_noisy_of (vanillaCESGDStep tanhSetting B θ) - tanhArch.m_noisy_of θ ≤
          ((64 : ℝ)⁻¹ * ∑ i : Fin 64, X (B i)) + tanhSetting.opt.η * (127 / 1000) := by
  have hb := tanh_boxBounds_of_inBoxCone (hcorr 0).2.2
  have hη : 0 ≤ tanhSetting.opt.η := by dsimp [tanhSetting, tanhOpt]; norm_num
  refine ⟨fun u => tanhSetting.opt.η * inner ℝ (tanhGradMNoisy θ)
      (-vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ)),
    fun u => ?_, fun u hu => ?_, fun B => ?_⟩
  · rw [abs_mul, abs_of_nonneg hη]; refine mul_le_mul_of_nonneg_left ?_ hη
    have hle := tanhArch.le_L_noisy_sup Nat.zero_lt_one θ (fun _ => u) 0 hcorr le_rfl zero_le_one
    have hseg0 : stepSegmentPoint tanhSetting θ (fun _ => u) 0 = θ := by
      dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
    have hmb : vanillaEuclidMiniBatchCEGrad tanhSetting (fun _ => u) (vanillaParamsToEuclid θ) =
        vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ) := by
      rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
        inv_mul_cancel₀ (by dsimp [tanhSetting, tanhOpt]; norm_num), one_smul]
      dsimp [vanillaEuclidSampleCEGrad]
      rw [show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl]
    rw [hseg0] at hle
    change |inner ℝ (corridorSubsetMarginGrad tanhSetting tanhNoisyPool 1 0 θ)
        (-vanillaEuclidMiniBatchCEGrad tanhSetting (fun _ => u) (vanillaParamsToEuclid θ))| ≤ _ at hle
    rw [tanh_corridorSubsetMarginGrad_noisy_eq, hmb] at hle
    exact hle.trans (le_max_right _ _)
  · have hu255 : u.val ≠ 255 := fun heq => hu (Finset.mem_singleton.mpr (Fin.ext heq))
    have hp_ne : (tanhProto u).val ≠ 2 := fun hp2 => hu255 ((tanh_proto_2_iff u).mp (Fin.ext hp2))
    dsimp only
    rw [tanh_sampleCEGrad_eq_smul_protoGrad]
    dsimp [tanhGradMNoisy, tanhProtoSignedQ]
    simp only [hp_ne, ↓reduceIte, neg_smul, neg_neg, inner_neg_left, real_inner_smul_right]
    have hq_nn : 0 ≤ tanhProtoQ θ (tanhProto u) := (tanh_q_pos_lt_one θ (tanhProto u)).1.le
    have hdot_nn : 0 ≤ inner ℝ (tanhProtoMarginGrad θ 2) (tanhProtoMarginGrad θ (tanhProto u)) := by
      rw [tanh_protoMarginGrad_inner_eq]
      have hdot_x : 0 ≤ 1 + (tanhProtoX 2 0 * tanhProtoX (tanhProto u) 0 +
          tanhProtoX 2 1 * tanhProtoX (tanhProto u) 1) := by
        generalize tanhProto u = pB
        rcases tanh_fin3_cases pB with rfl | rfl | rfl <;> dsimp [tanhProtoX] <;> norm_num
      have hh_nn : ∀ j p, 0 ≤ tanhProtoH0 θ j p := fun j p => by
        have hh := tanh_box_protoH0_bounds hb j
        rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
          [linarith [hh.1.1]; linarith [hh.2.1.1]; (rw [hh.2.2]; linarith [hh.1.1])]
      have hs_nn : ∀ j p, 0 ≤ tanhProtoS0 θ j p := fun j p => by
        have hs := tanh_box_protoS0_bounds hb j
        rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
          [linarith [hs.1.1]; linarith [hs.2.1.1]; (rw [hs.2.2]; linarith [hs.1.1])]
      have hs_prod : ∀ j : Fin 2,
          0 ≤ tanhReadoutDiff θ j * tanhReadoutDiff θ j * tanhProtoS0 θ j 2 *
            tanhProtoS0 θ j (tanhProto u) := fun j =>
        mul_nonneg (mul_nonneg (mul_self_nonneg _) (hs_nn j 2)) (hs_nn j (tanhProto u))
      exact add_nonneg
        (add_nonneg (by norm_num)
          (mul_nonneg (by norm_num)
            (add_nonneg (mul_nonneg (hh_nn 0 2) (hh_nn 0 _)) (mul_nonneg (hh_nn 1 2) (hh_nn 1 _)))))
        (mul_nonneg hdot_x (add_nonneg (hs_prod 0) (hs_prod 1)))
    exact mul_nonpos_of_nonneg_of_nonpos hη (neg_nonpos.mpr (mul_nonneg hq_nn hdot_nn))
  · set I := inner ℝ (tanhProtoMarginGrad θ 0)
        (-tanhSetting.opt.η • vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))
    have hmb : (64 : ℝ)⁻¹ * ∑ i : Fin 64, tanhSetting.opt.η * inner ℝ (tanhGradMNoisy θ)
          (-vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B i) θ)) = -I := by
      dsimp [I]
      rw [vanillaEuclidMiniBatchCEGrad_eq_avg_sample, smul_smul, real_inner_smul_right,
        inner_sum]
      have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
      have hgrad20 : tanhProtoMarginGrad θ 2 = tanhProtoMarginGrad θ 0 := by
        dsimp [tanhProtoMarginGrad, tanhProtoH0, tanhProtoS0, tanhProtoZ0, tanhProtoX]
      have hpt : ∀ i : Fin 64,
          inner ℝ (tanhProtoMarginGrad θ 0) (vanillaEuclidSampleCEGrad tanhSetting (B i) (vanillaParamsToEuclid θ)) =
            inner ℝ (tanhGradMNoisy θ) (-vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B i) θ)) := fun i => by
        dsimp [vanillaEuclidSampleCEGrad, tanhGradMNoisy]
        rw [hrt, hgrad20, inner_neg_left, inner_neg_right, neg_neg]
      simp_rw [hpt, ← Finset.mul_sum]; ring
    rw [tanh_m_noisy_eq, tanh_m_noisy_eq, hmb]
    have hrem := (abs_le.mp (tanh_protoMargin_step_rem_le (hcorr 0) B 0)).1
    simp only [Fin.val_zero, zero_ne_one, ↓reduceIte] at hrem
    change -(127 / 200000 : ℝ) ≤ (tanhProtoMargin (vanillaCESGDStep tanhSetting B θ) 0 - tanhProtoMargin θ 0) - I at hrem
    have hη_eq : tanhSetting.opt.η = 1 / 200 := rfl
    rw [hη_eq]; linarith

end
end
end Paper.CoherentFitting
